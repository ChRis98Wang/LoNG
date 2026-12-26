"""CPU suspended-leg probe. Run python -m scripts.probe_lock_response.

Fixed base, gravity, T1 XML servos, no terrain. Impose a locked point directly
to isolate the untrained feedback mapping from perception, selection and PPO.
No contact, true foot position or simulator pose is passed to the controller.
"""

import argparse
import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import torch

from long_t1.isaac.task import DT, lift_bias
from long_t1.isaac.world import ASSET, LEGS, specification
from long_t1.lock import LockedPlacementHead
from long_t1.odometry import foot_centres
from long_t1.phase import PhaseClock, PhaseConfig
from long_t1.placement import swing_gate
from long_t1.run import load_config


def fixture():
    root = ET.parse(ASSET.with_suffix(".xml")).getroot()
    base = root.find("./worldbody/body[@name='BASELINK']")
    base.remove(base.find("freejoint"))
    root.remove(root.find("keyframe"))  # free-base keyframe no longer fits
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = DT / 8  # 400 Hz physics, four interpolated targets
    return model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feedback-only", action="store_true", help="Repeat the first lock prototype"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_config()
    model = fixture()
    names, home, _ = specification()
    qids = [model.joint(name).qposadr[0] for name in names]
    scale = torch.tensor(cfg["robot"]["action_scale"]).repeat(4)
    head = LockedPlacementHead(512, "probability", scale[0:3].tolist(), spatial=False)
    phase = PhaseConfig(**cfg["phase"])
    ticks = math.floor((1 - phase.duty) / (DT * phase.frequency_hz))

    def endpoint(leg, axis, sign):
        data = mj.MjData(model)
        data.qpos[qids] = data.ctrl[:] = home
        mj.mj_step(model, data, nstep=160)  # 400 ms under gravity
        clock = PhaseClock(1, phase)
        clock.reset(phase=phase.duty - phase.leg_offsets[leg], activity=1.0)
        route = torch.zeros(1, 4, 5)
        index = 12 + sign * (5 if axis == 0 else 1)
        route[0, leg, :3] = torch.tensor([1, index, 1])
        route[0, leg, 3:] = head.grid.neutral[leg] + head.grid.offsets[index]
        proprio = torch.zeros(1, 47)
        proprio[:, 8] = -1.0  # level fixture, gravity down
        obs = {"proprio": proprio, "odom_pose": torch.zeros(1, 3)}
        for _ in range(ticks):
            proprio[0, 9:21] = torch.tensor(data.qpos[qids]) - head.home
            obs["phase"] = clock.observe().features
            swing = torch.zeros(1, 4)
            swing[:, leg] = clock.step(True).swing[:, leg]
            nominal = lift_bias(swing, 0.025) / scale
            if args.feedback_only:
                # The first prototype used measured error alone and a 0.20 cap.
                measured = foot_centres(proprio[:, 9:21] + head.home)[..., :2]
                error = (route[..., 3:] - measured).clamp(-0.08, 0.08)
                u = (0.35 * head.inverse * error.unsqueeze(-2)).sum(-1)
                gate = swing_gate(obs["phase"]) * route[..., 2]
                correction = (0.20 * (u / 0.20).tanh() * gate.unsqueeze(-1)).flatten(1)
            else:
                correction, _ = head.feedback(route, obs, nominal)
            target = (head.home + scale * (nominal + correction).clamp(-1, 1))[
                0
            ].numpy()
            start = data.ctrl.copy()
            for step in range(1, 5):
                data.ctrl[:] = start + (target - start) * (step / 4)
                mj.mj_step(model, data, nstep=2)
                if data.ncon:
                    raise RuntimeError("Unexpected contact on suspended fixture")
        mj.mj_forward(model, data)
        # Measurement only. This site is the sphere or wheel centre.
        return data.site("sole_" + LEGS[leg]).xpos[:2].copy() * 1000

    print(
        f"Suspended T1 | MuJoCo {mj.__version__} | {ticks * DT:.3f}s | "
        f"end phase {phase.duty + ticks * DT * phase.frequency_hz:.3f} | mm"
    )
    print("leg axis  minus-vs-0  plus-vs-0  separation  gain   XY errors (-,+)")
    passed = 0
    distances = []
    for leg, name in enumerate(LEGS):
        centre = endpoint(leg, 0, 0)
        for axis in (0, 1):
            pair = np.stack([endpoint(leg, axis, sign) for sign in (-1, 1)])
            minus, plus = (pair - centre)[:, axis]
            sep = plus - minus
            goals = head.grid.neutral[leg].numpy() * 1000 + np.outer(
                [-30, 30], np.eye(2)[axis]
            )
            errors = np.linalg.norm(pair - goals, axis=1)
            distances.extend(errors.tolist())
            passed += int(minus < 0 < plus)
            print(
                f"{name}   {'xy'[axis]}  {minus:10.3f} {plus:10.3f} {sep:11.3f} "
                f"{sep / 60:6.3f} {errors[0]:8.3f} {errors[1]:8.3f}"
            )
    print(f"Sign checks {passed}/8. Suspended response only, no walking or touchdown.")
    hits = sum(e <= 20 for e in distances)
    print(
        f"Within 20 mm: {hits}/16. Mean {np.mean(distances):.3f} mm, max {max(distances):.3f} mm."
    )
    if passed != 8 or (not args.feedback_only and hits != 16):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
