"""Backend detection. IS_HIP is the only HIP detector in the package."""
from __future__ import annotations


def _detect_hip() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return getattr(torch.version, "hip", None) is not None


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
        return str(getattr(props, "gcnArchName", "")).split(":")[0] or None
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
    arch = gpu_arch(device)
    if arch is not None and arch.startswith(("gfx11", "gfx12")):
        return "bf16x3"
    return "ieee"
