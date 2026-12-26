"""Hardware discovery and capability negotiation for the shared LookAtMyQuant runtime.

GPU frameworks are imported only when discovery is requested, keeping CPU-only installs lightweight.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
from importlib.util import find_spec
from typing import Literal

BackendName = Literal["cuda", "rocm", "metal", "cpu", "vulkan"]


@dataclass(frozen=True)
class BackendInfo:
    name: BackendName
    vendor: str
    device_type: str
    device_index: int | None = None
    device_name: str = ""
    architecture: str | None = None
    framework: str = ""
    framework_version: str | None = None
    supports_triton: bool = False
    triton_version: str | None = None
    supports_native_ptx: bool = False
    supports_graph_capture: bool = False
    supports_bf16_dot: bool = False

    @property
    def torch_device(self) -> str:
        """Return the device string understood by PyTorch.

        ROCm PyTorch intentionally exposes HIP devices through torch.cuda.
        """
        if self.name in ("cuda", "rocm"):
            return f"cuda:{self.device_index or 0}"
        return self.device_type


class BackendUnavailableError(RuntimeError):
    """The requested hardware backend is not installed or visible."""


def _torch_module():
    try:
        import torch
    except ImportError:
        return None
    return torch


def torch_is_hip(torch) -> bool:
    """The single HIP detector: ROCm PyTorch sets torch.version.hip, CUDA builds leave it None."""
    return getattr(getattr(torch, "version", None), "hip", None) is not None


def hip_arch(props) -> str | None:
    """GFX target from HIP device properties, e.g. 'gfx1030:sramecc-:xnack-' -> 'gfx1030'."""
    return str(getattr(props, "gcnArchName", "")).split(":")[0] or None


def hip_bf16_dot(arch: str | None) -> bool:
    """RDNA3+/gfx12 have a BF16 matrix path; RDNA2 (gfx10) and unknown targets do not."""
    return arch is not None and arch.startswith(("gfx11", "gfx12"))


def _triton_available() -> bool:
    try:
        return find_spec("triton") is not None
    except (ImportError, ValueError):
        return False


def _triton_version() -> str | None:
    try:
        return package_version("triton")
    except PackageNotFoundError:
        return None


def _triton_compatible(architecture: str | None, version: str | None) -> bool:
    """Reject known-incompatible Triton releases on RDNA1/RDNA2.

    Official Triton 3.9 removed gfx10 targets. A versionless/custom build is
    not assumed compatible on gfx10; it must expose a package version so the
    compatibility gate can make a conservative decision.
    """
    if not _triton_available():
        return False
    if architecture and architecture.startswith("gfx10"):
        if version is None:
            return False
        parts = version.split("+", 1)[0].split(".")
        try:
            major, minor = int(parts[0]), int(parts[1])
        except (ValueError, IndexError):
            return False
        return (major, minor) == (3, 8)
    return True


def detect_backends(*, include_cpu: bool = True) -> tuple[BackendInfo, ...]:
    """Return available compute backends without initializing model weights."""
    found: list[BackendInfo] = []
    torch = _torch_module()
    if torch is not None:
        try:
            available = bool(torch.cuda.is_available())
            count = int(torch.cuda.device_count()) if available else 0
        except Exception:
            available, count = False, 0
        if available:
            hip = torch_is_hip(torch)
            name: BackendName = "rocm" if hip else "cuda"
            vendor = "amd" if hip else "nvidia"
            triton_installed = _triton_available()
            triton_version = _triton_version() if triton_installed else None
            for index in range(count):
                try:
                    props = torch.cuda.get_device_properties(index)
                    arch = hip_arch(props) if hip else f"sm_{props.major}{props.minor}"
                    triton = _triton_compatible(arch, triton_version)
                    bf16 = hip_bf16_dot(arch) if hip else (int(props.major) >= 8)
                    device_name = str(getattr(props, "name", ""))
                except Exception:
                    # Unknown device: report no optional capability rather than a stale or unbound value.
                    arch, triton, bf16, device_name = None, False, False, f"{vendor} GPU {index}"
                found.append(BackendInfo(
                    name=name,
                    vendor=vendor,
                    device_type="cuda",
                    device_index=index,
                    device_name=device_name,
                    architecture=arch,
                    framework="torch",
                    framework_version=str(getattr(torch, "__version__", "")) or None,
                    supports_triton=triton,
                    triton_version=triton_version,
                    supports_native_ptx=not hip,
                    supports_graph_capture=(not hip and hasattr(getattr(torch, "cuda", None), "CUDAGraph")),
                    supports_bf16_dot=bf16,
                ))
    try:
        mlx_installed = find_spec("mlx") is not None
    except (ImportError, ValueError):
        mlx_installed = False
    if mlx_installed:
        try:
            import mlx.core as mx
            metal = bool(mx.metal.is_available())
        except Exception:
            metal = False
        if metal:
            found.append(BackendInfo(
                name="metal", vendor="apple", device_type="metal",
                device_name="Apple Silicon GPU", framework="mlx",
                framework_version=str(getattr(mx, "__version__", "")) or None,
            ))
    if include_cpu:
        found.append(BackendInfo(
            name="cpu", vendor="generic", device_type="cpu",
            device_name="Host CPU", framework="torch" if torch is not None else "python",
            framework_version=str(getattr(torch, "__version__", "")) if torch is not None else None,
        ))
    return tuple(found)


def resolve_backend(requested: str = "auto", *, device_index: int | None = None) -> BackendInfo:
    """Resolve a user backend name to a discovered device.

    CUDA is a framework-neutral alias: with ROCm PyTorch it resolves to HIP,
    because PyTorch exposes AMD devices through its torch.cuda API.
    """
    key = (requested or "auto").lower()
    available = detect_backends()
    if key in ("auto", "gpu"):
        candidates = [item for item in available if item.name != "cpu"]
        if candidates:
            return candidates[0]
        return next(item for item in available if item.name == "cpu")
    if key in ("cuda", "nvidia", "hip", "rocm"):
        if key in ("hip", "rocm"):
            candidates = [item for item in available if item.name == "rocm"]
        elif key == "nvidia":
            candidates = [item for item in available if item.name == "cuda"]
        else:
            # PyTorch calls both CUDA and HIP devices "cuda" in its public API.
            candidates = [item for item in available if item.name in ("cuda", "rocm")]
        if not candidates:
            raise BackendUnavailableError(
                f"{requested} was requested, but no matching PyTorch GPU backend is available"
            )
        index = 0 if device_index is None else device_index
        for item in candidates:
            if item.device_index == index:
                return item
        raise BackendUnavailableError(f"{requested} device index {index} is not available")
    if key in ("metal", "mlx"):
        for item in available:
            if item.name == "metal":
                return item
        raise BackendUnavailableError("Metal was requested, but MLX/Metal is not available")
    if key == "cpu":
        return next(item for item in available if item.name == "cpu")
    if key == "vulkan":
        raise BackendUnavailableError(
            "Vulkan is not implemented yet. Installing Vulkan drivers alone does not make this runtime Vulkan-capable."
        )
    raise ValueError(f"Unknown backend {requested!r}; choose auto, cuda, rocm, metal, or cpu")
