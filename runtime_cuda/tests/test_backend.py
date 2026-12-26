"""Exercise HIP detection and the backend helpers on a CPU."""
from pathlib import Path

import pytest
import torch

from runtime_cuda import _backend


def test_detect_hip(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising=False)
    assert _backend._detect_hip() is True
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert _backend._detect_hip() is False


def test_require_nvidia_and_pick(monkeypatch):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", False)
    assert _backend.require_nvidia("x") is None
    assert _backend.pick(32, 16) == 32
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", True)
    with pytest.raises(ValueError, match="NVIDIA-only"):
        _backend.require_nvidia("x")
    assert _backend.pick(32, 16) == 16


def test_no_top_level_torch_import():
    lines = Path(_backend.__file__).read_text().splitlines()
    assert not any(line.startswith(("import torch", "from torch")) for line in lines)


def test_rdna2_uses_ieee_precision(monkeypatch):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", True)
    monkeypatch.setattr("runtime_cuda._backend.gpu_arch", lambda device=None: "gfx1030")
    assert _backend.dot_precision() == "ieee"


def test_newer_amd_uses_bf16x3(monkeypatch):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", True)
    monkeypatch.setattr("runtime_cuda._backend.gpu_arch", lambda device=None: "gfx1200")
    assert _backend.dot_precision() == "bf16x3"


def test_unknown_amd_arch_uses_safe_ieee(monkeypatch):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", True)
    monkeypatch.setattr("runtime_cuda._backend.gpu_arch", lambda device=None: None)
    assert _backend.dot_precision() == "ieee"


def test_nvidia_keeps_tf32x3(monkeypatch):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", False)
    assert _backend.dot_precision() == "tf32x3"
