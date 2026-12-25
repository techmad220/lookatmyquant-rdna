# Runtime architecture: hardware and model independence

## Goal

Keep model architecture, quantized storage format, execution backend, and inference API as separate contracts. A new model architecture should not require a new GPU backend; a new GPU backend should not require a fork of every model implementation.

This is an incremental refactor, not a claim that every combination is already supported.

## The four boundaries

1. **Model metadata and adapters** identify architecture, artifact format, and modalities without importing a GPU framework or loading weights. The shared registry lives in `runtime_core.models`.
2. **Hardware discovery and capabilities** identify the active device, vendor, architecture, framework and supported features. The shared layer lives in `runtime_core.backends`.
3. **Execution implementations** provide specialized kernels or generic framework execution. Model-specific kernels are allowed, but their selection must be explicit and capability-gated.
4. **Inference API** owns tokenization, streaming, cancellation, session lifecycle and protocol compatibility. The OpenAI-compatible service should not need to know the GPU vendor.

## Current implementation

### Hardware

- `runtime_core.backends.detect_backends()` detects PyTorch CUDA and ROCm/HIP devices, Apple MLX/Metal, and CPU.
- PyTorch intentionally calls AMD HIP devices `cuda:N`; `BackendInfo.name` still reports `rocm`, so vendor-specific behavior is not inferred from the framework device string.
- `resolve_backend("cuda")` is a compatibility alias for the active PyTorch GPU backend. Use `resolve_backend("nvidia")` when NVIDIA is specifically required, or `resolve_backend("rocm")` for AMD.
- Native PTX is exposed only as an NVIDIA capability. Triton availability is checked against the installed version and GPU architecture; RDNA2 gfx10 is accepted only with Triton 3.8.x. Architecture-specific BF16-dot capability is reported separately.
- CUDA graph capture is not advertised on HIP until it is qualified. Qwen4 is gated on this capability because its current decode path captures graphs; a graph-free path is a separate portability task.
- Vulkan is explicitly reported as not implemented. It is not advertised as usable merely because the host has Vulkan drivers.

### Models

- `runtime_core.models.inspect_model()` reads local metadata only; it does not load tensors.
- `ModelRegistry` allows new format/architecture adapters to be registered without editing the metadata parser.
- Existing specialized artifact families are identified independently: Inkling, stacked Inkling, Qwen4, Turbo4, Mistral 5 Nano, DeepSeek V4.1, companion artifacts and OpGraph.
- Generic `lamq.json` and `artifact.json` models use the Transformers model config to construct a supported text causal-LM architecture through `AutoConfig` and `AutoModelForCausalLM`. This is the existing broad architecture path; it is not a promise that every Transformers architecture or modality is supported.
- Quantized storage formats remain distinct. A model adapter must reject unknown tensor layouts instead of guessing how to decode them.

### Execution providers

`runtime_core.providers` is the execution contract between model code and a device. `get_provider()` resolves through `runtime_core.backends` (the only discovery path) and returns:

| Provider | Backend | Notes |
|---|---|---|
| `CPUReferenceProvider` | `cpu` | float64 NumPy reference ops (`matmul`, `rmsnorm`, `softmax`, `fwht`, `dequant_rows`) used as the numerical oracle for other backends |
| `TorchGPUProvider` | `cuda`, `rocm` | PyTorch CUDA/HIP memory, streams and sync. Kernels are registered by the lane that owns them |
| none | `metal`, `vulkan` | MLX keeps its own execution path; Vulkan is not implemented |

Contract: `allocate`/`free` (tracked, double free is an error), `memory_report` (live bytes, peak, device free/total where reported), `create_stream`/`synchronize`, `register_op`/`dispatch` (unknown ops raise `ProviderUnsupportedError`; a `CancelToken` is checked before each dispatch), `capture_graph` (only when `BackendInfo.supports_graph_capture`; refused on HIP until qualified), and `close` (frees every live buffer, idempotent, later calls raise `ProviderClosedError`). A HIP device is never treated as NVIDIA because PyTorch names it `cuda:N`: providers read `BackendInfo` flags, not device strings.

### CUDA API inventory

`python -m runtime_core.cuda_inventory` statically classifies every direct CUDA API site in `runtime_cuda` as portable (torch.cuda APIs ROCm implements with the same meaning), provider-specific (graph capture, compute-capability numbers) or NVIDIA-only (driver API/PTX, cupy/NVRTC, inline CUDA C++, nvidia-smi, `tl.extra.cuda`). Every non-portable file must name its gate in `NVIDIA_ONLY_GATES` or `PROVIDER_SPECIFIC_GATES`, and the test suite fails if a site is unclassified or a gate's text disappears. On HIP, graph capture falls back to eager (`_backend.graph_capture_qualified()`), and NVIDIA compute-capability comparisons exclude HIP, which reports gfx1030 as (10, 3).

### Existing execution lanes

| Lane | Current responsibility | Portability |
|---|---|---|
| PyTorch + Triton Inkling | Packed Inkling kernels | CUDA; ROCm port in progress and RDNA2 unqualified |
| PyTorch + Triton Qwen4 | Qwen4 packed kernels | CUDA; ROCm port in progress and RDNA2 unqualified |
| Native PTX Inkling | NVIDIA driver JIT and packed matvec | NVIDIA only |
| Turbo4 CUDA | CUDA-specific fused kernels and drafting | NVIDIA only |
| MLX | Apple Silicon execution | Apple Metal only |
| LAMQ / OpGraph PyTorch | Transformers causal-LM architecture with packed weights | PyTorch CPU/CUDA/HIP subject to operator and dtype support |
| Mistral 5 / DeepSeek | Specialized architecture runtimes | Separate MLX/CUDA implementations; not automatically portable |

## Rules for future contributions

- Do not add vendor checks scattered through model code. Query `BackendInfo` capabilities.
- Do not assume every NVIDIA feature has an AMD equivalent. Native PTX, NVML, CUDA graphs, NVFP4 and architecture-specific intrinsics require explicit capabilities or a portable fallback.
- Do not assume every model uses standard Transformers attention or an ordinary KV cache. Use architecture adapters for model-specific state and cache behavior.
- Do not silently decode an unknown packed format. Validate the manifest and tensor schema before allocation.
- Keep quantization format metadata vendor-neutral. Vendor-specific execution kernels consume the same validated format contract.
- Prefer a portable Triton/PyTorch implementation first, then register specialized implementations by backend and architecture only when measured gains justify the maintenance cost.
- Keep model loading, execution, and request/session lifecycle separate. Cancellation and unload must release backend-owned resources deterministically.
- Preserve existing CUDA and MLX behavior while adding other backends. No cross-backend refactor should silently change numerical precision or token output.

## Next migration stages

1. Replace duplicated hardware probing in runtime packages with `runtime_core.backends`.
2. Replace repeated manifest string checks with `runtime_core.models` descriptors and registered loaders.
3. Define a narrow execution contract for allocation, synchronization, memory reporting, kernel dispatch and cleanup.
4. Move common tokenization, streaming, cancellation and request lifecycle above backend-specific engines.
5. Add capability-based kernel registration (operation + model format + backend + architecture), with a correct fallback path.
6. Qualify one representative model per artifact family and one representative device per backend before advertising support.

## Acceptance criteria

- CPU-only import and metadata inspection work without importing CUDA, ROCm or MLX.
- A model descriptor is identical regardless of which backend is selected.
- The same supported artifact can select CUDA or ROCm execution without changing its model metadata.
- Unsupported backend/model combinations fail before allocating model weights, with a specific explanation.
- Existing CUDA and MLX regression suites remain green.
- At least one end-to-end model per backend passes correctness, cancellation, unload/reload and memory-reclamation tests on real hardware.
