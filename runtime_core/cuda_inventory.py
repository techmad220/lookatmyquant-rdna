"""Static inventory of direct CUDA API use in model execution code (stdlib only, no imports run).

Each call site gets one class:

- portable:          torch.cuda APIs that ROCm PyTorch implements on HIP with the same meaning
                     (devices, streams, events, sync, memory). Portable API, not hardware-qualified.
- provider_specific: semantics differ by vendor and need a capability check or fallback
                     (graph capture, compute capability numbers).
- nvidia_only:       no HIP equivalent (driver API/PTX, cupy/NVRTC, inline CUDA C++, nvidia-smi,
                     tl.extra.cuda). Every file in this class must be gated in NVIDIA_ONLY_GATES
                     (provider_specific files in PROVIDER_SPECIFIC_GATES).
- unclassified:      anything else; the test suite fails until it is classified.

Run: python -m runtime_core.cuda_inventory [--json]
"""
from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = ("runtime_cuda",)

PORTABLE = frozenset({
    "is_available", "device_count", "current_device", "set_device", "device", "synchronize",
    "Stream", "Event", "current_stream", "default_stream", "stream", "empty_cache",
    "memory_allocated", "max_memory_allocated", "memory_reserved", "mem_get_info",
    "reset_peak_memory_stats", "get_device_properties", "get_device_name", "OutOfMemoryError",
    "manual_seed", "manual_seed_all", "is_initialized",
})
PROVIDER_SPECIFIC = {
    "CUDAGraph": "graph capture: BackendInfo.supports_graph_capture / _backend.graph_capture_qualified()",
    "graph": "graph capture: BackendInfo.supports_graph_capture / _backend.graph_capture_qualified()",
    "graph_pool_handle": "graph capture memory pool",
    "is_current_stream_capturing": "graph capture state",
    "make_graphed_callables": "graph capture",
    "get_device_capability": "HIP returns gfx numbers (gfx1030 -> (10, 3)); never compare to NVIDIA SM numbers on HIP",
}
NVIDIA_MODULES = ("cupy", "pynvml", "cuda", "nvidia")
NVIDIA_STRINGS = ("libcuda.so", "nvcuda.dll", "nvidia-smi")

# file -> (gate file, exact text that must appear there, description)
NVIDIA_ONLY_GATES = {
    "runtime_cuda/inkling/rht.py": (
        "runtime_cuda/inkling/rht.py", "None if _backend.IS_HIP else _get_cuda_fwht()",
        "inline CUDA FWHT skipped on HIP; Triton FWHT fallback"),
    "runtime_cuda/inkling_cuda/driver.py": (
        "runtime_cuda/__init__.py", 'if engine == "native" and not backend.supports_native_ptx:',
        "native PTX engine requires supports_native_ptx"),
    "runtime_cuda/inkling_cuda/telemetry.py": (
        "runtime_cuda/cli.py", '_backend.require_nvidia("check-telemetry")', "nvidia-smi telemetry"),
    "runtime_cuda/turbo4/deltanet.py": (
        "runtime_cuda/__init__.py", "Turbo4 (turbo4-packed manifests) requires the NVIDIA CUDA backend",
        "Turbo4 cupy/NVRTC kernels"),
    "runtime_cuda/turbo4/fullattn.py": (
        "runtime_cuda/__init__.py", "Turbo4 (turbo4-packed manifests) requires the NVIDIA CUDA backend",
        "Turbo4 cupy/NVRTC kernels"),
    "runtime_cuda/turbo4/engine.py": (
        "runtime_cuda/__init__.py", "Turbo4 (turbo4-packed manifests) requires the NVIDIA CUDA backend",
        "Turbo4 engine"),
}

_QWEN4_GATE = ("runtime_cuda/__init__.py", "Qwen4 currently requires graph capture",
               "open_model rejects Qwen4 unless BackendInfo.supports_graph_capture")
_TURBO4_GATE = NVIDIA_ONLY_GATES["runtime_cuda/turbo4/engine.py"]
_GRAPH = "_backend.graph_capture_qualified()"
# Provider-specific sites: graph capture or vendor-dependent capability numbers.
PROVIDER_SPECIFIC_GATES = {
    "runtime_cuda/bounded_recall.py": ("runtime_cuda/bounded_recall.py", _GRAPH, "query graphs fall back to eager on HIP"),
    "runtime_cuda/deepseek_v41/cuda_graph.py": (
        "runtime_cuda/deepseek_v41/cuda_graph.py", _GRAPH, "graph decode raises on HIP"),
    "runtime_cuda/deepseek_v41/triton_kernels.py": (
        "runtime_cuda/deepseek_v41/triton_kernels.py", "and not _backend.IS_HIP",
        "Hopper capability checks exclude HIP"),
    "runtime_cuda/inkling/generate.py": ("runtime_cuda/inkling/generate.py", _GRAPH, "greedy decode eager on HIP"),
    "runtime_cuda/inkling/model.py": (
        "runtime_cuda/inkling/model.py", "get_device_capability(index)[0] >= 8",
        "reviewed: only picks re-raise vs eager retry; HIP re-raises (fails loudly)"),
    "runtime_cuda/inkling/stacked/model.py": (
        "runtime_cuda/__init__.py", "Stacked Inkling has not been ported or qualified for ROCm/HIP yet",
        "stacked Inkling rejected on ROCm before load"),
    "runtime_cuda/inkling/triton_kernels.py": (
        "runtime_cuda/inkling/triton_kernels.py", "get_device_capability(dev)[0] >= 8",
        "reviewed: prefill block-size heuristic; HIP gets the large block, performance unqualified"),
    "runtime_cuda/mistral5/cuda_graph.py": ("runtime_cuda/mistral5/cuda_graph.py", _GRAPH, "capture off on HIP"),
    "runtime_cuda/mistral5/mtp.py": (
        "runtime_cuda/mistral5/mtp.py", "if not self.target.capture:", "follows FastDecodeEngine.capture"),
    "runtime_cuda/qwen4/model.py": _QWEN4_GATE,
    "runtime_cuda/qwen4/mtp.py": _QWEN4_GATE,
    "runtime_cuda/turbo4/deltanet.py": _TURBO4_GATE,
    "runtime_cuda/turbo4/engine.py": _TURBO4_GATE,
    "runtime_cuda/turbo4/fullattn.py": _TURBO4_GATE,
}


@dataclass(frozen=True)
class Site:
    file: str
    line: int
    symbol: str
    classification: str
    note: str = ""


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _classify_cuda_attr(attr: str) -> tuple[str, str]:
    if attr in PORTABLE:
        return "portable", ""
    if attr in PROVIDER_SPECIFIC:
        return "provider_specific", PROVIDER_SPECIFIC[attr]
    return "unclassified", "review and add to PORTABLE/PROVIDER_SPECIFIC"


def scan_file(path: Path, rel: str) -> list[Site]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    sites: list[Site] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            name = _dotted(node)
            if name is None:
                continue
            parts = name.split(".")
            # Outermost torch.cuda.X only; torch.cuda.X.Y also contains torch.cuda.X.
            if len(parts) == 3 and parts[:2] == ["torch", "cuda"]:
                cls, note = _classify_cuda_attr(parts[2])
                sites.append(Site(rel, node.lineno, name, cls, note))
            elif name.startswith("tl.extra.cuda"):
                sites.append(Site(rel, node.lineno, name, "nvidia_only", "use tl.extra.libdevice"))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for mod in mods:
                if node.__class__ is ast.ImportFrom and node.level:
                    continue
                if mod.split(".")[0] in NVIDIA_MODULES:
                    sites.append(Site(rel, node.lineno, f"import {mod}", "nvidia_only"))
                if mod == "torch.utils.cpp_extension":
                    sites.append(Site(rel, node.lineno, "torch.utils.cpp_extension", "nvidia_only",
                                      "inline CUDA C++ build"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for needle in NVIDIA_STRINGS:
                if needle in node.value:
                    sites.append(Site(rel, node.lineno, repr(needle), "nvidia_only"))
    return sorted(set(sites), key=lambda s: (s.line, s.symbol))


def inventory(root: Path = ROOT) -> list[Site]:
    sites: list[Site] = []
    for top in SCAN:
        for path in sorted((root / top).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if "/tests/" in rel or path.name.startswith("test_"):
                continue  # tests are not execution code
            sites.extend(scan_file(path, rel))
    return sites


def ungated_files(sites: list[Site], root: Path = ROOT) -> list[str]:
    """Non-portable files with no registered gate, or whose gate text is missing from the gate file."""
    tables = {"nvidia_only": NVIDIA_ONLY_GATES, "provider_specific": PROVIDER_SPECIFIC_GATES}
    bad = []
    for cls, table in tables.items():
        for file in sorted({s.file for s in sites if s.classification == cls}):
            gate = table.get(file)
            if gate is None or gate[1] not in (root / gate[0]).read_text(encoding="utf-8"):
                bad.append(f"{file} ({cls})")
    return bad


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    sites = inventory()
    counts = Counter(s.classification for s in sites)
    ungated = ungated_files(sites)
    if "--json" in argv:
        print(json.dumps({"counts": counts, "ungated_files": ungated,
                          "sites": [asdict(s) for s in sites]}, indent=1))
    else:
        files = len({s.file for s in sites})
        print(f"{len(sites)} sites in {files} files: {dict(sorted(counts.items()))}")
        for file in sorted({s.file for s in sites if s.classification != "portable"}):
            kinds = Counter(s.classification for s in sites if s.file == file and s.classification != "portable")
            print(f"  {file}: {dict(sorted(kinds.items()))}")
        if ungated:
            print("UNGATED:", ", ".join(ungated))
    return 1 if ungated or counts.get("unclassified") else 0


if __name__ == "__main__":
    raise SystemExit(main())
