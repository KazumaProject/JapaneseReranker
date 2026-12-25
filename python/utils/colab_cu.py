"""Colab GPU SKU-aware CU/hour rate resolution with conservative upper bounds."""

from __future__ import annotations

import math
import re

import torch

# Conservative upper-bound Colab CU/h rates by GPU SKU (so we never under-estimate spend).
_GPU_SKU_CU_PER_HOUR: tuple[tuple[str, float], ...] = (
    ("b200", 35.0),
    ("h200", 30.0),
    ("h100", 26.0),
    ("a100-sxm4-80gb", 15.5),
    ("a100 80gb", 15.5),
    ("a100-pcie-80gb", 15.5),
    ("a100", 13.0),  # 40GB fallback (80GB handled above or via VRAM >= 60GB)
    ("l40s", 20.0),
    ("l40", 20.0),
    ("l4", 5.5),
    ("v100", 6.0),
    ("t4", 2.5),
)
_UNKNOWN_CUDA_CU_PER_HOUR = 20.0
_DEFAULT_NON_CUDA_CU_PER_HOUR = 15.0


def detect_gpu_cu_per_hour(device: torch.device) -> tuple[float, str]:
    """Return ``(conservative_cu_per_hour, sku_label)`` for the active accelerator."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return _DEFAULT_NON_CUDA_CU_PER_HOUR, f"{device.type}(non-cuda)"

    idx = device.index if device.index is not None else 0
    props = torch.cuda.get_device_properties(idx)
    name = str(props.name)
    lower = name.lower()
    vram_gb = float(props.total_memory) / (1024.0**3)

    if re.search(r"(?<![a-z0-9])a100(?![a-z0-9])", lower):
        rate = 15.5 if vram_gb >= 60.0 else 13.0
        return rate, f"{name} ({vram_gb:.0f}GB)"

    for needle, rate in _GPU_SKU_CU_PER_HOUR:
        if re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", lower):
            return rate, f"{name} ({vram_gb:.0f}GB)"

    return _UNKNOWN_CUDA_CU_PER_HOUR, f"{name} ({vram_gb:.0f}GB, unknown-sku-conservative)"


def resolve_cu_per_hour(
    device: torch.device,
    explicit_cu_per_hour: float | None = None,
    *,
    allow_lower_override: bool = False,
) -> tuple[float, str]:
    """Resolve effective CU/h, refusing accidental under-billing on faster GPUs (e.g. H100)."""
    detected, sku_label = detect_gpu_cu_per_hour(device)
    if explicit_cu_per_hour is None or not math.isfinite(float(explicit_cu_per_hour)) or float(explicit_cu_per_hour) <= 0.0:
        return detected, sku_label
    exp_val = float(explicit_cu_per_hour)
    if device.type == "cuda" and not allow_lower_override and exp_val < detected:
        return detected, f"{sku_label} [clamped_up_from={exp_val:.1f}]"
    return exp_val, f"{sku_label} [explicit={exp_val:.1f}]"
