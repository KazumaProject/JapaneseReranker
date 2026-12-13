"""Device auto-selection utilities (cuda > mps > cpu)."""

from __future__ import annotations

import re
from typing import Any

import torch


def is_mps_available() -> bool:
    """Return True if PyTorch MPS backend is built and available."""
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is None:
        return False
    return bool(mps_backend.is_built() and mps_backend.is_available())


def select_device(preferred: str | torch.device | None = None) -> torch.device:
    """Select the compute device using priority: cuda > mps > cpu.

    Args:
        preferred: Optional device specifier (e.g., ``"cuda"``, ``"cuda:0"``,
            ``"mps"``, ``"cpu"``, ``"auto"``, or ``None``). When ``None`` or
            ``"auto"``, selects the highest-priority available backend.

    Returns:
        The resolved ``torch.device``.

    Raises:
        RuntimeError: If an explicitly requested accelerator is unavailable.
        ValueError: If ``preferred`` is not a recognized device string.
    """
    if isinstance(preferred, torch.device):
        preferred_str: str | None = str(preferred)
    else:
        preferred_str = preferred.strip().lower() if preferred is not None else None

    if preferred_str is None or preferred_str == "" or preferred_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if is_mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        device = torch.device(preferred_str)
    except RuntimeError as exc:
        raise ValueError(f"Invalid device specifier: {preferred!r}") from exc

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device was requested, but CUDA is not available.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {device.index} out of range "
                f"(available: {torch.cuda.device_count()})."
            )
    elif device.type == "mps":
        if not is_mps_available():
            raise RuntimeError("MPS device was requested, but MPS is not available.")
    elif device.type != "cpu":
        raise ValueError(f"Unsupported device type: {device.type!r}")

    return device


def get_default_dtype(device: torch.device | str) -> torch.dtype:
    """Return the recommended default compute dtype for the given device.

    - CUDA: ``bfloat16`` if supported by hardware, else ``float16``.
    - MPS / CPU: ``float32`` for numerical stability on small models.
    """
    resolved = torch.device(device) if isinstance(device, str) else device
    if resolved.type == "cuda":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def from_pretrained_dtype_kwargs(dtype: torch.dtype) -> dict[str, Any]:
    """Return version-safe dtype kwarg for ``transformers.from_pretrained`` (4.45–5.x).

    ``transformers >= 4.56`` uses ``dtype=...`` and deprecates ``torch_dtype=...``,
    whereas ``transformers < 4.56`` rejects ``dtype=...`` with ``TypeError``.
    """
    import transformers

    parts = []
    for seg in str(getattr(transformers, "__version__", "0.0")).split(".")[:2]:
        m = re.match(r"\d+", seg)
        parts.append(int(m.group(0)) if m else 0)
    ver = tuple(parts) if len(parts) == 2 else (0, 0)
    return {"dtype": dtype} if ver >= (4, 56) else {"torch_dtype": dtype}


def get_device_info(device: torch.device | str | None = None) -> dict[str, Any]:
    """Return diagnostic metadata about the selected device and environment."""
    resolved = select_device(device)
    info: dict[str, Any] = {
        "device": str(resolved),
        "type": resolved.type,
        "default_dtype": str(get_default_dtype(resolved)),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": is_mps_available(),
    }
    if resolved.type == "cuda" and torch.cuda.is_available():
        idx = resolved.index if resolved.index is not None else torch.cuda.current_device()
        info["device_name"] = torch.cuda.get_device_name(idx)
    return info
