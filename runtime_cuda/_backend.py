"""runtime_cuda view of the shared discovery in runtime_core.backends (one HIP detector)."""
from __future__ import annotations

from runtime_core.backends import hip_arch, hip_bf16_dot, torch_is_hip


def _detect_hip() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch_is_hip(torch)


IS_HIP: bool = _detect_hip()


def hip_version() -> str | None:
    """The HIP runtime version of this torch build, or None."""
    try:
        import torch
    except ImportError:
        return None
    return getattr(torch.version, "hip", None)


def require_nvidia(feature: str) -> None:
    """Raise if an NVIDIA-only feature is requested on HIP."""
    if IS_HIP:
        raise ValueError(f"{feature} is NVIDIA-only and is not supported on HIP (AMD ROCm)")


def graph_capture_qualified() -> bool:
    """CUDA graphs are qualified on NVIDIA only. HIP graphs stay off until hardware qualification,
    matching BackendInfo.supports_graph_capture; callers fall back to eager execution."""
    return not IS_HIP


def pick(nvidia, hip):
    """Return the value for the active backend."""
    return hip if IS_HIP else nvidia



def gpu_arch(device=None) -> str | None:
    """Return the active HIP GPU's GFX target, or None when it cannot be identified."""
    if not IS_HIP:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(
            torch.cuda.current_device() if device is None else device
        )
        return hip_arch(props)
    except Exception:
        return None


def dot_precision(device=None) -> str:
    """Choose a Triton dot mode supported by the active architecture.

    RDNA2 (gfx10*) has no native BF16 matrix path, so use the portable IEEE
    FP32 path. Newer AMD targets can use BF16x3; NVIDIA retains TF32x3.
    Unknown HIP targets deliberately fall back to IEEE rather than assuming
    BF16 support.
    """
    if not IS_HIP:
        return "tf32x3"
    if hip_bf16_dot(gpu_arch(device)):
        return "bf16x3"
    return "ieee"
