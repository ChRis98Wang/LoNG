"""Reproducibility records shared by both frozen Park evaluations."""

import hashlib
import json


def snapshot_sha256(snapshot):
    """Hash the pinned bytes, since the original latest.pt may be replaced."""
    with snapshot.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity_lines(arms, labels, rows, checkpoint_sha256):
    """Call after pairing. Rows are in lane order with identical targets."""
    targets = [
        [r["env"], float(r["goal_x_m"]), float(r["goal_y_m"]), float(r["goal_yaw_rad"])]
        for r in rows[0]
    ]
    payload = json.dumps(targets, separators=(",", ":"), allow_nan=False).encode()
    lines = [
        f"快照 SHA256\t{checkpoint_sha256 or '未记录'}",
        f"目标 SHA256\t{hashlib.sha256(payload).hexdigest()}",
    ]
    initial = {}
    for arm in arms:
        dr = arm["isaac"]["evaluation_dr"]
        digest = arm["summary"]["park_initial_sha256"]
        if not digest or initial.setdefault(dr, digest) != digest:
            raise ValueError(f"Missing or inconsistent initial state within {dr}")
    for dr, digest in initial.items():
        lines.append(f"初始状态 SHA256 · {dr}\t{digest}")
    for label, group in zip(labels, rows, strict=True):
        reached = [r["env"] for r in group if r["reached"]]
        lines.append(f"{label} · 到达 lane（从 0 计）\t{reached}")
    return lines
