"""Tests for device auto-selection utilities."""

from __future__ import annotations

import pytest
import torch

from python.utils import device as device_module
from python.utils.device import (
    get_default_dtype,
    get_device_info,
    is_mps_available,
    select_device,
)


def test_select_device_prefers_cuda_over_mps_and_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device_module, "is_mps_available", lambda: True)

    selected = select_device()
    assert selected == torch.device("cuda")


def test_select_device_falls_back_to_mps_when_no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "is_mps_available", lambda: True)

    selected = select_device()
    assert selected == torch.device("mps")


def test_select_device_falls_back_to_cpu_when_no_accelerators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "is_mps_available", lambda: False)

    selected = select_device()
    assert selected == torch.device("cpu")


def test_select_device_explicit_cpu_and_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "is_mps_available", lambda: True)

    assert select_device("cpu") == torch.device("cpu")
    assert select_device("auto") == torch.device("mps")
    assert select_device(torch.device("cpu")) == torch.device("cpu")


def test_select_device_unavailable_accelerator_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "is_mps_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA"):
        select_device("cuda")

    with pytest.raises(RuntimeError, match="MPS"):
        select_device("mps")


def test_select_device_invalid_specifier_raises() -> None:
    with pytest.raises(ValueError, match="Invalid device"):
        select_device("not_a_real_device")


def test_select_device_real_environment() -> None:
    selected = select_device()
    if torch.cuda.is_available():
        assert selected.type == "cuda"
    elif is_mps_available():
        assert selected.type == "mps"
    else:
        assert selected.type == "cpu"

    # Smoke test tensor allocation on the resolved device.
    tensor = torch.zeros(4, device=selected)
    assert tensor.device.type == selected.type


def test_get_default_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_default_dtype(torch.device("cpu")) == torch.float32
    assert get_default_dtype("mps") == torch.float32

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert get_default_dtype("cuda") == torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert get_default_dtype("cuda") == torch.float16


def test_get_device_info() -> None:
    info = get_device_info("cpu")
    assert info["device"] == "cpu"
    assert info["type"] == "cpu"
    assert info["default_dtype"] == "torch.float32"
    assert isinstance(info["cuda_available"], bool)
    assert isinstance(info["mps_available"], bool)
