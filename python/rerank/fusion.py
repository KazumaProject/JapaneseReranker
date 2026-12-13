"""Context and confidence dependent fusion of raw log probabilities and IME costs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml


@dataclass(frozen=True)
class FusionConfig:
    T: float = 1.0
    gamma: float = 0.0
    w_ctx_present: float = 1.0
    w_ctx_empty: float = 0.5
    w_viterbi_ctx: float = 0.25
    w_viterbi_empty: float = 0.5
    w_viterbi_noisy: float = 1.0
    theta_H: float = 0.8
    k: float = 6.0
    T_gate: float = 1.0
    scale: float = 1000.0

    def __post_init__(self):
        if (
            not all(map(math.isfinite, vars(self).values()))
            or min(self.T, self.T_gate, self.scale) <= 0
        ):
            raise ValueError("Fusion parameters must be finite and T, T_gate, scale positive")

    @classmethod
    def from_yaml(cls, path: Path):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "fusion_cost_weight" in raw:
            # v6: no gate (2 * sigmoid(0) = 1).
            return cls(
                k=0,
                w_ctx_present=2,
                w_ctx_empty=2,
                w_viterbi_empty=raw["fusion_cost_weight"],
                w_viterbi_ctx=raw.get("fusion_cost_weight_with_context", 0.25),
                w_viterbi_noisy=raw.get("fusion_cost_weight_noisy", 1),
                scale=raw.get("fusion_cost_scale", 1000),
            )
        return cls(**raw)


def normalized_entropy(probs: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Row entropy in [0, 1], with zero entropy for a singleton pool."""
    terms = probs * probs.clamp_min(torch.finfo(probs.dtype).tiny).log()
    return -terms.masked_fill(~valid, 0).sum(-1) / valid.sum(-1).clamp_min(2).float().log()


def fuse_scores(
    scores, lengths, costs, config: FusionConfig, *, has_context, is_noisy=False, valid_mask=None
):
    """Accept one list or a tensor [..., K]. Cost is positive, lower is better."""
    as_list = not torch.is_tensor(scores)
    if as_list and not len(scores):
        return []
    s = torch.as_tensor(scores).float()
    lengths = torch.as_tensor(lengths, dtype=s.dtype, device=s.device)
    costs = torch.as_tensor(costs, dtype=s.dtype, device=s.device)
    if lengths.shape != s.shape or costs.shape != s.shape:
        raise ValueError("Scores, lengths and costs must have identical shapes")
    valid = torch.ones_like(s, dtype=torch.bool) if valid_mask is None else valid_mask
    ctx = torch.as_tensor(has_context, dtype=torch.bool, device=s.device)
    noisy = torch.as_tensor(is_noisy, dtype=torch.bool, device=s.device)
    mean = lengths.masked_fill(~valid, 0).sum(-1) / valid.sum(-1).clamp_min(1)
    p = torch.softmax((s / config.T_gate).masked_fill(~valid, -torch.inf), dim=-1)
    entropy = normalized_entropy(p, valid)
    gain = torch.where(ctx, config.w_ctx_present, config.w_ctx_empty)
    gate = gain * torch.sigmoid(config.k * (config.theta_H - entropy))
    beta = torch.where(ctx, config.w_viterbi_ctx, config.w_viterbi_empty)
    beta = torch.where(noisy, config.w_viterbi_noisy, beta)
    delta = ((costs - costs[..., :1]) / config.scale).clamp(-20, 20)
    adjusted = s / config.T - config.gamma * (lengths - mean.unsqueeze(-1))
    fused = gate.unsqueeze(-1) * adjusted - beta.unsqueeze(-1) * delta
    fused = fused.masked_fill(~valid, -torch.inf)
    return fused.tolist() if as_list else fused
