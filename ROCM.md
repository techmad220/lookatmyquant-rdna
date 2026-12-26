# AMD ROCm / HIP support

## Status

The AMD backend is being ported from upstream PR [#27](https://github.com/ShinMegamiBoson/lookatmyquant/pull/27) onto the current upstream codebase. That PR was tested on an RX 9060 XT (gfx1200), not on the RX 6800 XT (gfx1030).

**This fork is not yet qualified on gfx1030.** CPU-side tests, a successful import, or GPU detection do not count as successful inference. The first hardware target is the RX 6800 XT; the initial model target is the small Inkling Triton runtime. Full Qwen4, stacked runtime, Turbo4 and native PTX are separate qualification items.

## Important RDNA2 constraints

- The RX 6800 XT reports `gfx1030`.
- TheRock's supported-GPU list includes the RX 6800 XT / 6900 XT family under `gfx1030`; this is the community wheel path to investigate for consumer RDNA2.
- AMD's ROCm 10.2 release matrix lists Radeon PRO W6800 at `gfx1030`, but does not list the consumer RX 6800 XT as an officially validated SKU. Treat consumer-card operation as community-enabled until tested.
- Official Triton 3.9.0 removed `gfx101x` and `gfx103x`. RDNA2 requires Triton 3.8.x or a maintained compatible backport. Do not allow the ROCm environment to silently upgrade Triton to 3.9.
- RDNA2 does not have the BF16 matrix path available on newer RDNA generations. The port selects Triton's IEEE FP32 dot path for `gfx10*`; this favors correctness over speed and must be measured on hardware.
- CachyOS is not listed among AMD's validated ROCm 10.2 Linux distributions. Driver/runtime compatibility must be checked on the actual host before attempting model execution.

References:
- [TheRock supported GPUs](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md)
- [AMD ROCm 10.2 release notes and GPU support](https://rocm.docs.amd.com/en/latest/about/release-notes.html)
- [AMD ROCm compatibility matrix](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html)
- [Triton 3.9 release notes](https://github.com/triton-lang/triton/releases/tag/v3.9.0)

## Dependency separation

| Component | AMD path | NVIDIA-only path |
|---|---|---|
| PyTorch | ROCm-enabled PyTorch wheel | CUDA-enabled PyTorch wheel |
| Triton | Version compatible with gfx1030 (3.8.x or maintained backport) | Triton release supported by installed CUDA PyTorch |
| HIP runtime | ROCm / TheRock runtime and gfx1030 device package | Not used |
| Quantization/compiler dependencies | Shared Python dependencies | Shared Python dependencies |
| Native packed engine | Not supported; it loads NVIDIA PTX through the NVIDIA driver API | `libcuda.so.1` / `nvcuda.dll`, PTX |
| Turbo4 native drafter | Not supported | CUDA-specific runtime and `cupy-cuda12x` |
| Triton Inkling engine | Intended AMD execution path; gfx1030 still unqualified | Supported NVIDIA path |
| Qwen4 | Partial Triton port; full gfx1030 support not established | CUDA Triton path |
| Telemetry | NVIDIA NVML path disabled on HIP | NVIDIA telemetry |

The `[rocm]` package extra deliberately does **not** install `torch` or `triton`. Those packages must be selected as a compatible pair from AMD's ROCm distribution. Installing the `[cuda]` extra on an AMD environment is incorrect because it pins the non-ROCm PyTorch dependency. The `[turbo4-cuda]` extra is NVIDIA-only.

## Install order

Use a dedicated virtual environment. First install the ROCm-enabled PyTorch build and the matching ROCm/Triton components for `gfx1030` using AMD's current TheRock/ROCm instructions. Confirm that the installed Triton release still includes gfx103x support before installing this project.

Then install the project dependencies without replacing the preinstalled ROCm PyTorch:

```sh
python -m pip install -e '.[rocm]'
```

Verify the environment before loading a model:

```sh
python - <<'PY'
import torch
import triton

assert torch.version.hip, f"Expected ROCm PyTorch, got torch={torch.__version__}"
assert torch.cuda.is_available(), "PyTorch cannot access the AMD GPU"
props = torch.cuda.get_device_properties(0)
arch = getattr(props, "gcnArchName", "").split(":")[0]
assert arch == "gfx1030", f"Expected RX 6800 XT gfx1030, got {props.name} ({arch})"
assert tuple(map(int, triton.__version__.split(".")[:2])) == (3, 8), (
    f"RDNA2 needs Triton 3.8.x or a validated backport; found {triton.__version__}"
)
print(f"GPU: {props.name} ({arch})")
print(f"PyTorch: {torch.__version__}; HIP: {torch.version.hip}; Triton: {triton.__version__}")
PY
```

PyTorch's ROCm build intentionally retains the `torch.cuda` Python namespace. Therefore the current CLI device selector remains `--device cuda` even when the physical device is AMD.

## First hardware qualification

Run only when the GPU is admitted through the normal resource scheduler and no other GPU lease or benchmark is active.

1. Verify `torch.version.hip`, `gcnArchName == gfx1030`, and Triton 3.8.x.
2. Run CPU-only regression tests first.
3. Run Triton compile smoke tests for each kernel family used by the small Inkling pack.
4. Load the 4.7 GB Inkling pack with `--engine triton`.
5. Compare logits and generated token IDs against the CPU/reference path.
6. Record peak VRAM, host RAM, load time, prefill latency, decode throughput and thermal/power behavior.
7. Repeat after unload/reload and cancellation to verify resource reclamation.

Do not describe the backend as supported until these gates pass on an actual RX 6800 XT. Do not use `HSA_OVERRIDE_GFX_VERSION` as a substitute for correct architecture detection or a compatible kernel toolchain.
