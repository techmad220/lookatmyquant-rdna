"""P2: every direct CUDA API site in runtime_cuda is classified, and every non-portable file is gated."""
from __future__ import annotations

from pathlib import Path

from runtime_core import cuda_inventory as inv


def test_repository_has_no_unclassified_or_ungated_cuda_sites():
    sites = inv.inventory()
    assert sites, "scanner found nothing; SCAN paths are wrong"
    unclassified = [s for s in sites if s.classification == "unclassified"]
    assert not unclassified, unclassified
    assert inv.ungated_files(sites) == []


def test_scanner_classifies_each_kind(tmp_path: Path):
    pkg = tmp_path / "runtime_cuda"
    pkg.mkdir()
    (pkg / "k.py").write_text(
        "import torch\nimport cupy as cp\n"
        "torch.cuda.synchronize()\n"
        "g = torch.cuda.CUDAGraph()\n"
        "torch.cuda.get_device_capability(0)\n"
        "torch.cuda.memory_stats_as_nested_dict()\n"
        "x = tl.extra.cuda.libdevice.rint(y)\n"
        "lib = 'libcuda.so.1'\n"
    )
    by_symbol = {s.symbol: s.classification for s in inv.inventory(tmp_path)}
    assert by_symbol["torch.cuda.synchronize"] == "portable"
    assert by_symbol["torch.cuda.CUDAGraph"] == "provider_specific"
    assert by_symbol["torch.cuda.get_device_capability"] == "provider_specific"
    assert by_symbol["torch.cuda.memory_stats_as_nested_dict"] == "unclassified"
    assert by_symbol["import cupy"] == "nvidia_only"
    assert by_symbol["tl.extra.cuda.libdevice"] == "nvidia_only"
    assert by_symbol["'libcuda.so'"] == "nvidia_only"
    sites = inv.inventory(tmp_path)
    assert inv.ungated_files(sites, tmp_path) == [
        "runtime_cuda/k.py (nvidia_only)", "runtime_cuda/k.py (provider_specific)",
    ]


def test_gate_text_removal_is_detected(tmp_path: Path, monkeypatch):
    (tmp_path / "runtime_cuda").mkdir()
    (tmp_path / "runtime_cuda" / "k.py").write_text("import cupy\n")
    monkeypatch.setitem(inv.NVIDIA_ONLY_GATES, "runtime_cuda/k.py", ("runtime_cuda/k.py", "require_nvidia(", "x"))
    assert inv.ungated_files(inv.inventory(tmp_path), tmp_path) == ["runtime_cuda/k.py (nvidia_only)"]


def test_hip_graph_capture_is_not_qualified(monkeypatch):
    from runtime_cuda import _backend
    monkeypatch.setattr(_backend, "IS_HIP", True)
    assert not _backend.graph_capture_qualified()
    monkeypatch.setattr(_backend, "IS_HIP", False)
    assert _backend.graph_capture_qualified()


def test_cli_exit_code_is_clean():
    assert inv.main([]) == 0
