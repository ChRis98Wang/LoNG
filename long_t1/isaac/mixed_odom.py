"""On-policy correction trial in simulated training lanes only.

The exported/default gain is always the approved main gain. Never apply a gain
change in mid-episode. This is a training heuristic, not a deployment test.
"""

from dataclasses import asdict, dataclass, field

import torch

from .mixed import ranks


@dataclass
class Cohort:
    episodes: int = 0
    reached: int = 0
    failed: int = 0
    hit: int = 0
    clean_success: int = 0

    def add(self, row):
        self.episodes += 1
        self.reached += int(row["reached"])
        self.failed += int(row["reason"] == "failure")
        self.hit += int(row["toy_events"] > 0)
        self.clean_success += int(row["zero_collision"])

    def rate(self, key):
        return getattr(self, key) / self.episodes


@dataclass
class Handover:
    gain: float = 0.0
    trial: bool = False
    windows: int = 0
    valid: int = 0
    raw: float = 0.0
    corrected: float = 0.0
    ratio: float | None = None
    delta: float | None = None
    tier: int = -1
    reference: Cohort = field(default_factory=Cohort)
    probe: Cohort = field(default_factory=Cohort)

    @property
    def target(self):
        return min(1.0, self.gain + 0.25) if self.trial else self.gain

    @classmethod
    def restore(cls, cfg):
        saved = cfg.get("odo_handover")
        if not saved:
            return cls()
        return cls(
            **{
                **saved,
                "reference": Cohort(**saved["reference"]),
                "probe": Cohort(**saved["probe"]),
            }
        )

    def _clear(self):
        self.reference = Cohort()
        self.probe = Cohort()

    def _holdout(self, metrics):
        count = metrics.get("odo_n_100", 0)
        if not count:
            return
        self.valid += count
        self.raw += metrics["odo_base_xy_100_m"] * count
        self.corrected += metrics["odo_gru_xy_100_m"] * count
        if self.valid < 4096:
            return
        self.ratio = self.corrected / self.raw if self.raw > 1e-6 else None
        self.valid = 0
        self.raw = self.corrected = 0.0
        if self.ratio is not None and self.ratio <= 0.8:
            self.windows += 1
            if self.windows >= 3:
                self.trial = True
        else:
            self.windows = 0
            # Never continue escalating on deteriorating held-out drift.
            self.trial = False
            self._clear()
            if self.ratio is None or self.ratio >= 1:
                self.gain = 0.0

    def advance(self, metrics, rows, arms, tier):
        if tier != self.tier:
            self.tier = tier
            self.delta = None
            self._clear()
        if self.trial:
            for row in rows:
                if row["toy_count"] != tier:
                    continue
                arm = arms[row["env"]]
                actual = row["odo_episode_gain"]
                if arm == 0 and actual == 0:
                    self.reference.add(row)
                elif arm == 1 and actual == self.target:
                    self.probe.add(row)
            a, b = self.reference, self.probe
            if min(a.episodes, b.episodes) >= 256:
                self.delta = b.rate("reached") - a.rate("reached")
                passed = (
                    self.delta >= -0.03
                    and b.rate("reached") >= 0.10
                    and b.rate("failed") <= a.rate("failed") + 0.02
                    and b.rate("hit") <= a.rate("hit") + 0.03
                    and b.rate("clean_success") >= a.rate("clean_success") - 0.03
                )
                if passed:
                    self.gain = self.target
                else:
                    self.gain = max(0.0, self.gain - 0.25)
                    self.trial = False
                    self.windows = 0
                self._clear()
        self._holdout(metrics)
        metrics.update(
            odo_gain=self.gain,
            odo_target_gain=self.target,
            odo_gate_passed=int(self.trial),
            odo_gate_windows=self.windows,
            odo_gate_ratio=self.ratio,
            odo_gate_delta=self.delta,
            odo_control_episodes=self.reference.episodes,
            odo_probe_episodes=self.probe.episodes,
        )

    def bind(self, runtime):
        n = runtime.hidden.shape[1]
        # Use the same arm identity for accounting and per-reset gain assignment.
        arms = ranks(torch.arange(n), n) % 8
        self.arms = arms.tolist()
        self.arm_tensor = arms.to(runtime.hidden.device)
        runtime.episode_gain = runtime.hidden.new_zeros(n)
        self.apply(runtime)

    def apply(self, runtime):
        runtime.gain = self.gain
        if self.trial or self.gain:
            # Once trials begin, some live rows can retain a nonzero gain even
            # during rollback. Do not skip their per-tick inference.
            runtime.defer_shadow = False
        runtime.next_gain = torch.where(
            self.arm_tensor == 0,
            0.0,
            torch.where(self.arm_tensor == 1, self.target, self.gain),
        )

    def finish(self, runtime, metrics, rows, tier, cfg):
        old = (self.gain, self.target)
        self.advance(metrics, rows, self.arms, tier)
        if old != (self.gain, self.target):
            self.apply(runtime)
        cfg["gru_odom"]["gain"] = self.gain
        cfg["odo_handover"] = asdict(self)
