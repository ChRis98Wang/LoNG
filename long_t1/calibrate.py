"""Measure mechanical phase lag using a repeatable straight-line IK reference.

This diagnostic is separate from training. It has no learned weights, navigation,
depth feedback or hardware transport. Do not use it as a goal-reaching score.
"""
import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .env import LEGS, _contacts
from .phase import PhaseClock, PhaseConfig
from .run import load_config
from .task import DT
from .terrain import model_for


def reference(phase, cfg, speed):
    """Same geometry and fore-aft bias as the T1-V2 forward trot baseline."""
    p = phase.phase[0].numpy()
    duty = np.asarray(cfg.duties)
    u = np.clip((p - duty) / (1 - duty), 0., 1.)
    progress = np.where(p < duty, 1 - p / duty, u*u*(3 - 2*u))
    gain = min(speed / .20, 1.)
    x = np.array([.0066, .0066, -.0068, -.0068]) - .055 * gain
    x += (progress - .5) * np.minimum(2 * speed * duty / cfg.frequency_hz, .18)
    z = np.array([.378, .378, .330, .330]) - .079 * gain * np.sin(np.pi*u)**2
    a = np.repeat([.215, .235], 2)
    b = np.repeat([np.hypot(.021555, .21228), .245], 2)
    knee = -np.arccos(np.clip((x*x + z*z - a*a - b*b) / (2*a*b), -.999, .999))
    pitch = np.arctan2(-x, z) - np.arctan2(b * np.sin(knee), a + b * np.cos(knee))
    knee[:2] -= np.arctan2(.021555, .21228)
    return np.stack([np.zeros(4), pitch, knee], axis=-1).ravel()


def trial(settings, shift, start=.05, duration=4.0, *, policy_limits=False):
    robot = settings["robot"]
    cfg = PhaseConfig(**{**settings["phase"], "hind_shift": shift, "sync_gain": 0.0})
    clock = PhaseClock(1, cfg)
    clock.reset(phase=start, activity=1.)
    # Keep 50 Hz IK targets, resolve touchdown to the 5 ms servo interval.
    sample_clock = PhaseClock(1, cfg, dt=DT / 4)
    sample_clock.reset(phase=start, activity=1.)
    m = model_for("flat", 0, robot["kp"], robot["kd"])
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    ids = {m.geom("foot_" + leg).id: j for j, leg in enumerate(LEGS)}
    contact = np.ones(4, dtype=bool)
    errors = [[] for _ in LEGS]
    history = []
    clips = 0
    home = m.key_ctrl[0]
    scale = np.tile(robot["action_scale"], 4)
    if policy_limits and robot["lift_bias_m"]:
        raise ValueError("policy limits require lift_bias_m=0")
    for step in range(round(duration / DT)):
        signal = clock.step(True)
        desired = reference(signal, cfg, min(.20, (step + 1)*DT))
        if policy_limits:
            clips += int(np.any(np.abs(desired-home) > scale))
            desired = np.clip(desired, home-scale, home+scale)
            desired = np.clip(desired, *m.actuator_ctrlrange.T)
        begin = d.ctrl.copy()
        for fraction in (.25, .5, .75, 1.):
            d.ctrl[:] = begin + fraction * (desired - begin)
            mj.mj_step(m, d, nstep=5)
            sample = sample_clock.step(True)
            mj.mj_forward(m, d)
            force, slip, hit = _contacts(m, d, ids)
            loaded = force > 5.
            if d.time >= .5:
                for j in np.flatnonzero(loaded & ~contact):
                    errors[j].append((float(sample.phase[0, j]) + .5) % 1 - .5)
            contact = loaded
            up = d.body("BASELINK").xmat[8]
            history.append((np.abs(loaded.astype(float) - sample.stance[0].numpy()).mean(),
                            slip.mean(), force.max(), 1 - up))
            failed = bool(hit or up < .5 or d.qpos[2] < .21)
            if failed:
                break
        if failed:
            break
    series = np.array(history)
    row = dict(hind_shift=shift, initial_phase=start, failed=failed,
               seconds=round(d.time, 5), forward_m=float(d.qpos[0]), lateral_m=float(d.qpos[1]),
               phase_mae=series[:, 0].mean(), slip_m_s=series[:, 1].mean(),
               peak_sampled_n=series[:, 2].max(), mean_tilt=series[:, 3].mean())
    if policy_limits:
        row["clipped_fraction"] = clips/(step+1)
    for leg, x in zip(LEGS, errors):
        row["touches_" + leg] = len(x)
        row["median_error_" + leg] = float(np.median(x)) if x else None
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/t1.toml")
    p.add_argument("--hind-shift", nargs="+", type=float, default=[-.02, 0., .02])
    p.add_argument("--initial-phase", nargs="+", type=float, default=[.05, .55])
    p.add_argument("--seconds", type=float, default=4.)
    p.add_argument("--csv", type=Path, default=Path("runs/calibration.csv"))
    p.add_argument("--policy-limits", action="store_true", help="clip the reference to policy action limits")
    args = p.parse_args()
    if not .5 < args.seconds <= 60 or args.csv.suffix.lower() != ".csv":
        p.error("use 0.5 < seconds <= 60 and a .csv output path")
    torch.set_num_threads(1)
    settings = load_config(args.config)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    rows = [trial(settings, h, start, args.seconds, policy_limits=args.policy_limits)
            for h in args.hind_shift for start in args.initial_phase]
    with args.csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("hind={hind_shift:+.3f} start={initial_phase:.3f} failed={failed} "
              "x={forward_m:.3f}m error={phase_mae:.4f} slip={slip_m_s:.4f}m/s "
              "sampled_peak={peak_sampled_n:.1f}N".format(**row))


if __name__ == "__main__":
    main()
