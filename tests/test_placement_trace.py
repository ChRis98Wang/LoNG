"""CPU checks for sampled action/impact pairing at the T1 policy rate."""

import json
import math

import pytest
import torch
from long_t1.isaac.placement_trace import PlacementTrace
from long_t1.isaac.placement_tracking import TRACK_KEYS, PlacementTracker
from long_t1.isaac.world import specification
from long_t1.model import LoNG
from long_t1.odometry import foot_centres
from long_t1.placement import METHODS, PlacementHead


def observations(n):
    shapes = {
        "proprio": (47,),
        "goal": (5,),
        "phase": (8,),
        "grid": (2, 40, 30),
        "timing": (2,),
        "terrain": (1, 40, 30),
        "wide": (1, 32, 32),
        "remaining": (1,),
        "contact": (4,),
        "feet": (4, 36),
    }
    obs = {k: torch.zeros(n, *v) for k, v in shapes.items()}
    obs["phase"][:, ::2] = -1.0
    obs["phase"][:, 1::2] = 1.0
    return obs


class Scene:
    """Trace two of three lanes, keeping an independent untraced reward baseline."""

    def __init__(self, method="probability"):
        self.trace = PlacementTrace(2, "cpu")
        self.tracker = PlacementTracker(3, "cpu")
        self.baseline = PlacementTracker(3, "cpu")
        self.head = PlacementHead(32, method, (0.20, 0.28, 0.32))
        self.raw = torch.zeros(3, 4, self.head.predict.out_features // 4)
        self.obs = observations(3)
        self.obs["proprio"][:, 0] = 0.2
        self.obs["goal"][:, 0] = 1.0
        self.origin = torch.tensor([[20.0, -40.0, 0.0]]).repeat(3, 1)
        # XYZW, yaw +90 deg followed by a local roll of +30 deg.
        a = math.sin(math.pi / 12) / math.sqrt(2)
        b = math.cos(math.pi / 12) / math.sqrt(2)
        self.root = torch.tensor([[21.0, -38.0, 0.4, a, a, b, b]]).repeat(3, 1)
        self.q = torch.tensor(specification()[1]).repeat(3, 1)
        self.ticks = torch.zeros(3, dtype=torch.long)
        self.reference = torch.zeros(3, 4, 2)
        self.feet = torch.zeros(3, 4, 3)
        self.valid = torch.ones(3, 4, dtype=torch.bool)
        self.moving = torch.ones(3, dtype=torch.bool)

    def tick(self, force, load=0):
        self.trace.propose(self.head, self.obs, self.raw)
        self.trace.command(self.root, self.origin, self.q)
        self.ticks += 1
        args = (
            self.feet,
            torch.as_tensor(force).expand(3, 4),
            self.reference,
            self.valid,
            torch.as_tensor(load).expand(3, 4),
            self.moving,
        )
        reward = self.tracker.update(*args, trace=self.trace, ticks=self.ticks)
        torch.testing.assert_close(reward, self.baseline.update(*args), rtol=0, atol=0)
        assert torch.equal(self.tracker.totals(), self.baseline.totals())

    def events(self, env=0):
        rows = [{"env": i} for i in range(3)]
        self.trace.attach(rows)
        assert "placement_trace" not in rows[2]
        json.dumps(rows, allow_nan=False)
        return rows[env]["placement_trace"]


def test_lane_yaw_candidate_and_full_pose_fk_at_release_and_impact():
    s = Scene()
    s.tick(8)
    s.tick(8)
    s.raw[..., 18] = -8  # +30 mm along both heading axes
    x, y, z = foot_centres(s.q)[0, 0].tolist()
    nominal = [1 - y, 2 + x + 0.05]
    candidate = [nominal[0] - 0.03, nominal[1] + 0.03]
    fk = [1 - y * math.cos(math.pi / 6) + z * 0.5, 2 + x]
    s.reference[:, 0] = torch.tensor(nominal)
    s.tick([0, 8, 8, 8])
    s.valid.zero_()
    s.moving.zero_()
    s.reference.fill_(10)
    s.tick([0, 8, 8, 8], load=[1, 0, 0, 0])
    s.raw.zero_()
    s.raw[..., 12] = -8
    s.q[:, 0] = 0.2
    s.feet[:, 0, :2] = torch.tensor(candidate)
    s.tick(8)
    assert s.events() == []
    s.feet.fill_(10)
    s.q.zero_()
    s.tick(2)
    (event,) = s.events()
    assert event["foot"] == "FL" and event["moving"]
    assert [event[k + "_tick"] for k in ("prediction", "release", "impact", "confirmation")] == [2, 3, 5, 6]
    assert event["prediction_s"] == pytest.approx(0.04)
    assert event["reference_xy_m"] == pytest.approx(nominal)
    assert event["actual_xy_m"] == pytest.approx(candidate)
    assert event["swing_collision"] and not event["impact_collision"]
    before, last = event["at_release"], event["before_impact"]
    assert before["index"] == 18 and last["index"] == 12
    assert before["nominal_xy_m"] == pytest.approx(nominal)
    assert before["candidate_xy_m"] == pytest.approx(candidate)
    assert before["commanded_fk_xy_m"] == pytest.approx(fk)
    assert last["commanded_q_rad"][0] == pytest.approx(0.2)
    assert event["candidate_shift_m"] == pytest.approx(math.sqrt(2) * 0.03, abs=1e-6)
    assert event["candidate_error_m"] < 1e-6
    # The original error uses the geometric reference, not the actor's candidate.
    total = s.tracker.totals()[0, TRACK_KEYS.index("placement_error_sum_m")]
    assert total.item() == pytest.approx(math.dist(nominal, candidate), abs=1e-6)


def test_partial_reset_during_bounce_and_independent_feet():
    s = Scene()
    s.tick(8)
    s.tick(8)
    s.tick([8, 0, 8, 0])
    s.tick([8, 0, 8, 0])
    s.tick(8, load=[0, 1, 0, 1])
    s.tick([8, 0, 8, 8])  # FR bounced, RR confirmed
    s.feet[:, 1, 0] = 0.4
    s.tick(8)
    ids = torch.tensor([1, 2])
    for item in (s.trace, s.tracker, s.baseline):
        item.reset(ids)
    s.ticks[ids] = 0
    s.tick(8)
    assert s.events(1) == []
    rr, fr = s.events()
    assert [e["foot"] for e in (rr, fr)] == ["RR", "FR"]
    assert rr["impact_tick"] == 5 and rr["impact_collision"] and not rr["swing_collision"]
    assert fr["impact_tick"] == 7 and fr["swing_collision"] and not fr["impact_collision"]
    assert fr["actual_xy_m"] == pytest.approx([0.4, 0.0])
    for f in (8, 0, 0, 8, 8):
        s.tick([8, f, 8, 8])
    assert [e["swing"] for e in s.events()] == [1, 1, 2]
    (new,) = s.events(1)
    assert new["foot"] == "FR" and new["swing"] == 1 and new["release_tick"] == 3


@pytest.mark.parametrize("method", METHODS)
def test_abstention_does_not_report_a_fake_grid_corner_or_execution_error(method):
    s = Scene(method)
    s.valid.zero_()
    if method == "direct":
        s.raw[..., 0] = math.atanh(0.5)
    for force in (8, 8, 0, 0, 8, 8):
        s.tick(force)
    events = s.events()
    assert len(events) == 4
    for event in events:
        assert event["reference_xy_m"] is None and "candidate_error_m" not in event
        decision = event["at_release"]
        assert decision["index"] is None and decision["confidence"] == 0
        if method == "direct":
            x, y = decision["nominal_xy_m"]
            assert decision["candidate_xy_m"] == pytest.approx([x, y + 0.03])
        else:
            assert decision["candidate_xy_m"] is None


@pytest.mark.parametrize("method", METHODS)
@torch.no_grad()
def test_forward_and_act_callbacks_are_observational(method):
    model = LoNG(hidden=32, placement_method=method)
    obs = observations(3)
    init = model.initial_state(3)
    plain = model(obs, init)
    trace = PlacementTrace(2, "cpu")
    traced = model(obs, init, placement_trace=trace)
    assert torch.equal(plain.mean, traced.mean)
    assert torch.equal(plain.value, traced.value)
    assert torch.equal(plain.state, traced.state)
    assert trace.proposal is not None
    training = trace.proposal
    trace.proposal = None
    policy = {k: obs[k] for k in ("proprio", "phase", "grid", "timing", "goal")}
    mean, state = model.act(policy, init[:2], placement_trace=trace)
    assert torch.equal(plain.mean, mean) and torch.equal(plain.state[:2], state)
    for rollout, deterministic in zip(training, trace.proposal, strict=True):
        assert rollout.shape[:2] == (2, 4)
        assert torch.equal(rollout, deterministic)
