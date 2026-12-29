"""Direct trot features, timing, replay and downstream gate compatibility."""

import pytest
import torch
from test_leg_trial19 import TwoLanes
from test_park_reward import GAMMA, batch
from test_precision_course20 import parent_for

from long_t1.clock_gait import WIDTH, ClockGait, stroke
from long_t1.isaac import precision_train as cli
from long_t1.isaac.foothold import trot_rate
from long_t1.isaac.park_reward import park_rate
from long_t1.isaac.precision_control import APPROACH_CONTROL, parking_control
from long_t1.isaac.precision_course import VARIANTS
from long_t1.isaac.task import goal_features
from long_t1.isaac.toy_train import build_ppo_config
from long_t1.model import mirror_obs
from long_t1.phase import PhaseClock
from long_t1.ppo import update
from long_t1.run import make_model
from long_t1.train import collect


def config(stage="park", variant=None):
    flags = ["--root", "unused", "--stage", stage, "--clock-gait"]
    if variant:
        flags.extend(["--variant", variant])
    cfg = cli.settings(cli.parse(flags))
    cfg["train"].update(hidden=32, num_envs=2, device="cpu", epochs=1, minibatches=1)
    return cfg


def test_stroke_has_continuous_position_and_velocity_at_both_exchanges():
    h = 1e-5
    for p, target in [(0.0, 0.5), (0.6, -0.5)]:
        phase = torch.tensor([p - h, p, p + h], dtype=torch.float64).remainder(1.0)
        x, z = stroke(phase)
        assert x[1] == pytest.approx(target)
        assert z[1] == pytest.approx(0.0)
        torch.testing.assert_close(
            x.diff() / h, x.new_full((2,), -1 / 0.6), rtol=1e-5, atol=0.0
        )
        assert (z.diff().abs() / h < 0.002).all()


def test_diagonal_stride_shortens_then_holds_or_turns_in_place():
    clock = PhaseClock(5)
    clock.reset(phase=0.30, activity=1.0)
    distance = torch.tensor([0.6, 0.15, 0.139, 0.05, 0.0])
    heading = torch.tensor([0.0, 0.0, 0.0, 0.24, 0.0])
    goal = goal_features(torch.stack((distance, distance * 0), -1), heading)
    gait = ClockGait(1.65, 0.14, 0.10)
    y = gait(goal, clock.observe().features)
    stop, _ = parking_control(
        goal, torch.zeros(5, dtype=torch.bool), 0.14, 0.10, APPROACH_CONTROL
    )
    assert y.shape == (5, WIDTH) and torch.equal(y[:, 3].bool(), stop)
    torch.testing.assert_close(y[0, 6::3], torch.tensor([0.0, 1.0, 1.0, 0.0]))
    assert 0 < y[1, 0] < y[0, 0] == 1.0
    assert y[stop, 4:].eq(0).all() and y[stop, :3].eq(0).all()
    assert y[3, :2].eq(0).all() and y[3, 2] == 1
    clock.reset(phase=0.0, activity=1.0)
    x = gait(goal, clock.observe().features)
    assert x[0, 4] * 0.05 == pytest.approx(0.25 * 0.6 / 1.65 / 2)
    assert 0 < x[1, 4] < x[0, 4]
    assert x[3, 4] < 0 and x[3, 5] > 0
    clock.reset([0])
    y = gait(goal, clock.observe().features)
    assert y[0, 4:].eq(0).all() and torch.isfinite(y).all()


class GaitLanes(TwoLanes):
    def observation(self):
        obs = super().observation()
        obs["goal"] = goal_features(
            torch.tensor([[0.5, 0.04], [0.15, -0.07]]), torch.tensor([0.19, -0.08])
        )
        clock = PhaseClock(2)
        clock.reset(phase=self.tick * 0.033, activity=1.0)
        obs["phase"] = clock.observe().features
        return obs


def test_mirror_uses_signed_turn_and_swapped_feet():
    obs = GaitLanes().observation()
    mirror = mirror_obs(obs)
    gait = ClockGait(1.65, 0.14, 0.10)
    y = gait(obs["goal"], obs["phase"])
    reflected = gait(mirror["goal"], mirror["phase"])
    torch.testing.assert_close(
        reflected[:, :4], y[:, :4] * torch.tensor([1, -1, -1, 1])
    )
    feet = y[:, 4:].reshape(-1, 4, 3)[:, [1, 0, 3, 2]] * torch.tensor([1, -1, 1])
    torch.testing.assert_close(reflected[:, 4:], feet.flatten(1))


def test_stationary_trot_has_no_bonus_and_approach_rewards_correct_motion():
    clock = PhaseClock(2)
    clock.reset(phase=0.3, activity=1.0)
    f = torch.tensor([[10.0, 0, 0, 10.0], [10.0, 0, 0, 0.0]])
    robot = {"trot_support_weight": 0.35, "anti_bound_pace_weight": 0.25}
    assert trot_rate(f, clock.observe(), robot)[0] > 0
    correct, missed = trot_rate(f, clock.observe(), robot, clock_gait=True)
    assert missed < correct == 0
    s = batch(
        [1.0, 1.0, 0.141, 0.141, 0.1, 0.1, 0.1, 0.1],
        [0.25, 0.0, 0.08, 0.0, 0.0, 0.0, 0.0, 0.12],
    )
    s.heading[4:6] = 0.15
    s.angular[4:6, 2] = torch.tensor([0.3, -0.3])
    walk, idle, close, stall, turn, wrong, hold, drift = park_rate(
        s, GAMMA, control=APPROACH_CONTROL, clock_gait=True
    )
    assert walk > 0 > idle and close > 0 > stall and turn > wrong and hold > drift


def test_actor_deployment_replay_and_one_real_ppo_update():
    torch.manual_seed(7)
    cfg = config()
    baseline = cli.settings(cli.parse(["--root", "unused", "--park-approach"]))
    assert cfg["park_practice"] == baseline["park_practice"]
    assert cfg["phase"] == baseline["phase"] and cfg["robot"] == baseline["robot"]
    model = make_model(cfg, "cpu")
    assert model.policy_head[0].in_features == model.hidden + 16 + 20
    env, snap = GaitLanes(), {}
    sensors = {
        k: env.observation()[k]
        for k in ("goal", "proprio", "phase", "timing", "grid", "odom_pose")
    }
    action, _ = model.act(sensors, model.initial_actor_state(2))
    args, *_ = collect(
        env,
        model,
        model.initial_state(2),
        env.observation(),
        8,
        "cpu",
        policy_snapshot=snap,
    )
    torch.testing.assert_close(action, snap["old_mean"][0])
    obs, state = args[:2]
    replay = {k: v for k, v in obs.items() if not k.startswith("_")}
    out = model.sequence(replay, state, args[7] | args[8])[0]
    torch.testing.assert_close(out.mean, snap["old_mean"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        out.dist.log_prob(args[2]), args[3], atol=1e-5, rtol=1e-5
    )
    weights = model.policy_head[0].weight
    before = weights[:, model.hidden : model.condition_start].detach().clone()
    metrics = update(
        model,
        torch.optim.Adam(model.parameters(), lr=2e-5),
        *args,
        **snap,
        cfg=build_ppo_config(cfg),
    )
    assert metrics["first_kl"] < 1e-5 and metrics["optimizer_steps"] == 1
    assert metrics["actor_phase_grad"] > 0 and metrics["actor_gait_grad"] > 0
    assert metrics["actor_command_grad"] == 0
    assert not torch.equal(before, weights[:, model.hidden : model.condition_start])


@pytest.mark.parametrize(
    "stage,variant",
    [(s, None) for s in cli.STAGES[1:-1]] + [("field", k) for k in VARIANTS],
)
def test_transfer_keeps_motion_columns(stage, variant, monkeypatch):
    import test_precision_course20 as fixture

    monkeypatch.setattr(fixture, "settings", config)
    parent = parent_for(cli.STAGES[cli.STAGES.index(stage) - 1])
    cfg = config(stage, variant)
    m = make_model(cfg, "cpu")
    cli.transfer(cfg, m, parent)
    width = m.hidden + WIDTH + 20
    torch.testing.assert_close(
        m.policy_head[0].weight[:, :width],
        parent["model"]["policy_head.0.weight"][:, :width],
    )
    assert m.policy_head[0].weight[:, width:].eq(0).all()


def test_reject_mixed_stages_and_propagate_clock_to_children(capsys):
    cfg = config("place")
    with pytest.raises(ValueError, match="clock gait mismatch"):
        cli.transfer(cfg, make_model(cfg, "cpu"), parent_for("park"))
    cli.main(
        [
            "--root",
            "unused",
            "--through",
            "field",
            "--clock-gait",
            "--gpus",
            "1,3",
            "--dry-run",
        ]
    )
    commands = capsys.readouterr().out.splitlines()
    assert len(commands) == 6 and all("--clock-gait" in c for c in commands)


def test_exact_gate_agreement_at_float32_boundary():
    l = torch.tensor(0.14).log1p()
    log = torch.stack((l.nextafter(l - 1), l, l.nextafter(l + 1)))
    goal = torch.zeros(3, 5)
    goal[:, 0] = goal[:, 3] = 1
    goal[:, 2] = log
    stop, _ = parking_control(
        goal, torch.zeros(3, dtype=torch.bool), 0.14, 0.10, APPROACH_CONTROL
    )
    features = ClockGait(1.65, 0.14, 0.10)(goal, PhaseClock(3).observe().features)
    assert torch.equal(features[:, 3].bool(), stop)


def test_field_launcher_forwards_flag(capsys):
    from scripts import train_head

    train_head.main(["--host", "4004", "--clock-gait"])
    assert all(
        "--clock-gait" in line
        for line in capsys.readouterr().out.splitlines()
        if "--variant" in line
    )


def test_flat_stroke_within_t1_actor_range():
    """Fixed body, straight gait. Verify sagittal IK against independent forward kinematics."""
    from long_t1.isaac.world import specification
    from long_t1.odometry import foot_centres

    cfg = config()
    assert cfg["park_clearance_m"] == 0.030
    assert "park_clearance_m" not in config("place")
    home = torch.tensor(specification()[1]).view(1, 4, 3)
    feet = foot_centres(home)
    a = torch.tensor([0.215, 0.215, 0.235, 0.235])
    b = torch.tensor([0.21228, 0.21228, 0.245, 0.245])
    offset = torch.tensor([-0.021555, -0.021555, 0.0, 0.0])
    length = (b.square() + offset.square()).sqrt()
    phase = torch.arange(1000) / 1000
    clock = PhaseClock(1000)
    clock.reset(phase=phase, activity=1.0)
    goal = goal_features(torch.tensor([[1.0, 0.0]]).expand(1000, 2), torch.zeros(1000))
    gait = ClockGait(cfg["phase"]["frequency_hz"], 0.14, 0.10)
    stroke_xyz = gait(goal, clock.observe().features)[:, 4:].reshape(-1, 4, 3)
    x = (
        feet[..., 0]
        - torch.tensor([0.1734, 0.1734, -0.1732, -0.1732])
        + 0.05 * stroke_xyz[..., 0]
    )
    for lift in (cfg["robot"]["clearance_m"], cfg["park_clearance_m"]):
        depth = -feet[..., 2] - lift * stroke_xyz[..., 2]
        knee = -(
            (depth.square() + x.square() - a * a - length.square()) / (2 * a * length)
        ).acos()
        pitch = torch.atan2(-x, depth) - torch.atan2(
            length * knee.sin(), a + length * knee.cos()
        )
        q = torch.stack((pitch * 0, pitch, knee + torch.atan2(offset, b)), -1)
        expected = feet + stroke_xyz * torch.tensor([0.05, 0.05, lift])
        torch.testing.assert_close(foot_centres(q), expected, atol=2e-6, rtol=0.0)
        actions = (q - home) / torch.tensor(cfg["robot"]["action_scale"])
        outside = (actions.abs() > 1).any(-1).sum(0)
        if lift == cfg["park_clearance_m"]:
            assert not outside.any() and actions.abs().max() < 0.85
        else:
            assert (outside[:2] > 150).all()
