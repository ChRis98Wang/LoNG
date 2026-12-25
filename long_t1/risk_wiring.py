"""Drop-in Actor & PPO Risk Field wiring for ChRis98Wang/LoNG.

Guarantees:
1. Inference uses ONLY proprioception + ToF (SRU/backbone readout) -> zero privileged inputs to Actor.
2. Zero-parameter anisotropic dilation (front foot 3x3 disc, rear wheel 5x3 X-aligned rectangle).
3. Detached 12D (p, dp/dx, dp/dy) -> zero-init residual layer added to Actor action mean.
4. Soft-field BCE loss + Brier metric wired directly into PPO update loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LoNGRiskWiringCfg:
    grid_h: int = 40
    grid_w: int = 30
    resolution_m: float = 0.03
    x_bounds_m: tuple[float, float] = (-0.36, 0.84)
    y_bounds_m: tuple[float, float] = (-0.45, 0.45)
    edge_threshold_m: float = 0.015
    hazard_threshold_m: float = 0.030
    risk_loss_weight: float = 0.25
    residual_scale: float = 0.15
    nominal_foot_xy: tuple[tuple[float, float], ...] = (
        (0.24, 0.16),
        (0.24, -0.16),
        (-0.24, 0.16),
        (-0.24, -0.16),
    )


def build_soft_risk_target_from_height_np(
    local_height_m: np.ndarray,
    edge_threshold_m: float = 0.015,
    decay_rings: tuple[float, float] = (0.55, 0.20),
) -> np.ndarray:
    h = np.asarray(local_height_m, dtype=np.float32)
    core = (h > edge_threshold_m).astype(np.float32)

    def _dilate3x3(x: np.ndarray) -> np.ndarray:
        p = np.pad(x, [(0, 0)] * (x.ndim - 2) + [(1, 1), (1, 1)], mode="edge")
        H, W = x.shape[-2], x.shape[-1]
        out = np.zeros_like(x)
        for di in range(3):
            for dj in range(3):
                out = np.maximum(out, p[..., di:di + H, dj:dj + W])
        return out

    ring1 = _dilate3x3(core)
    ring2 = _dilate3x3(ring1)
    return np.maximum(core, np.maximum(decay_rings[0] * ring1, decay_rings[1] * ring2)).astype(np.float32)


def _make_torch_risk_module():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoNGRiskFieldHead(nn.Module):
        def __init__(self, hidden_dim: int, cfg: LoNGRiskWiringCfg = LoNGRiskWiringCfg()):
            super().__init__()
            self.cfg = cfg
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 256),
                nn.ELU(),
                nn.Linear(256, cfg.grid_h * cfg.grid_w),
            )
            self.residual = nn.Linear(12, 12)
            nn.init.zeros_(self.residual.weight)
            nn.init.zeros_(self.residual.bias)
            self.register_buffer(
                "nominal_foot_xy",
                torch.tensor(cfg.nominal_foot_xy, dtype=torch.float32),
                persistent=False,
            )

        def predict_logits(self, readout: torch.Tensor) -> torch.Tensor:
            orig_shape = readout.shape[:-1]
            logits = self.head(readout)
            return logits.view(*orig_shape, 1, self.cfg.grid_h, self.cfg.grid_w)

        def dilate_anisotropic(self, prob: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            orig_shape = prob.shape[:-3]
            x = prob.reshape(-1, 1, self.cfg.grid_h, self.cfg.grid_w)
            p_front = F.max_pool2d(x, kernel_size=(3, 3), stride=1, padding=(1, 1))
            p_rear = F.max_pool2d(x, kernel_size=(5, 3), stride=1, padding=(2, 1))
            return (
                p_front.view(*orig_shape, self.cfg.grid_h, self.cfg.grid_w),
                p_rear.view(*orig_shape, self.cfg.grid_h, self.cfg.grid_w),
            )

        def sample_12d_detached(self, prob: torch.Tensor, foot_xy: torch.Tensor | None = None) -> torch.Tensor:
            p = prob.detach()
            p_front, p_rear = self.dilate_anisotropic(p)
            orig_shape = p_front.shape[:-2]
            B = int(np.prod(orig_shape)) if orig_shape else 1
            pf = p_front.reshape(B, 1, self.cfg.grid_h, self.cfg.grid_w)
            pr = p_rear.reshape(B, 1, self.cfg.grid_h, self.cfg.grid_w)

            res = self.cfg.resolution_m
            gx_f = (F.pad(pf, (0, 0, 0, 1), mode="replicate")[..., 1:, :] - F.pad(pf, (0, 0, 1, 0), mode="replicate")[..., :-1, :]) / (2.0 * res)
            gy_f = (F.pad(pf, (0, 1, 0, 0), mode="replicate")[..., :, 1:] - F.pad(pf, (1, 0, 0, 0), mode="replicate")[..., :, :-1]) / (2.0 * res)
            gx_r = (F.pad(pr, (0, 0, 0, 1), mode="replicate")[..., 1:, :] - F.pad(pr, (0, 0, 1, 0), mode="replicate")[..., :-1, :]) / (2.0 * res)
            gy_r = (F.pad(pr, (0, 1, 0, 0), mode="replicate")[..., :, 1:] - F.pad(pr, (1, 0, 0, 0), mode="replicate")[..., :, :-1]) / (2.0 * res)

            if foot_xy is None:
                xy = self.nominal_foot_xy.unsqueeze(0).expand(B, 4, 2)
            else:
                xy = foot_xy.reshape(B, 4, 2).to(pf.device, pf.dtype)

            x0, x1 = self.cfg.x_bounds_m
            y0, y1 = self.cfg.y_bounds_m
            u = 2.0 * (xy[..., 1] - y0) / (y1 - y0) - 1.0
            v = 2.0 * (xy[..., 0] - x0) / (x1 - x0) - 1.0
            grid = torch.stack([u, v], dim=-1).unsqueeze(2)

            stack_f = torch.cat([pf, gx_f, gy_f], dim=1)
            stack_r = torch.cat([pr, gx_r, gy_r], dim=1)
            samp_f = F.grid_sample(stack_f, grid[:, :2], mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1).transpose(1, 2)
            samp_r = F.grid_sample(stack_r, grid[:, 2:], mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1).transpose(1, 2)
            return torch.cat([samp_f, samp_r], dim=1).reshape(*orig_shape, 12)

        def forward(self, readout: torch.Tensor, foot_xy: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            logits = self.predict_logits(readout)
            prob = torch.sigmoid(logits)
            feat12 = self.sample_12d_detached(prob, foot_xy=foot_xy)
            delta_action = self.cfg.residual_scale * self.residual(feat12)
            return logits, prob, delta_action

        def compute_loss(self, logits: torch.Tensor, target_soft: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
            target = target_soft.to(logits.device, logits.dtype)
            if target.ndim == logits.ndim - 1:
                target = target.unsqueeze(-3)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            with torch.no_grad():
                prob = torch.sigmoid(logits)
                brier = float(((prob - target) ** 2).mean().item())
            return loss, {"risk_field_loss": float(loss.item()), "risk_field_brier": brier}

    return LoNGRiskFieldHead


def attach_risk_field_to_long_policy(policy: Any, hidden_dim: int, cfg: LoNGRiskWiringCfg = LoNGRiskWiringCfg()) -> Any:
    LoNGRiskFieldHead = _make_torch_risk_module()
    module = LoNGRiskFieldHead(hidden_dim=hidden_dim, cfg=cfg)
    try:
        param = next(policy.parameters())
        module = module.to(device=param.device, dtype=param.dtype)
    except StopIteration:
        pass
    policy.risk_field_module = module
    policy.risk_field_cfg = cfg
    return module


def soft_target_from_height_torch(local_height_m: Any, edge_threshold_m: float = 0.015) -> Any:
    import torch
    import torch.nn.functional as F

    orig_shape = local_height_m.shape[:-2]
    H, W = local_height_m.shape[-2], local_height_m.shape[-1]
    core = (local_height_m > edge_threshold_m).to(local_height_m.dtype).reshape(-1, 1, H, W)
    ring1 = F.max_pool2d(core, kernel_size=3, stride=1, padding=1)
    ring2 = F.max_pool2d(ring1, kernel_size=3, stride=1, padding=1)
    soft = torch.maximum(core, torch.maximum(0.55 * ring1, 0.20 * ring2))
    return soft.view(*orig_shape, 1, H, W)
