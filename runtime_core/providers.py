"""Execution provider contract: the narrow surface model code may use on any backend.

A provider owns device memory, streams, synchronization, op dispatch and cleanup for one
discovered device (`runtime_core.backends` is the only discovery path). Model loading is
separate: a loader receives already-validated model metadata plus a provider and never probes
hardware itself.

Capabilities come from `BackendInfo`, never from the framework device string: ROCm PyTorch
calls HIP devices `cuda:N`, so `TorchGPUProvider` checks `info.name`/flags, not "cuda" in a string.
"""
from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass
from typing import Any, Callable

from .backends import BackendInfo, resolve_backend


class ProviderError(RuntimeError):
    """Base class for provider failures."""


class ProviderUnsupportedError(ProviderError):
    """The operation or capability is not available on this provider."""


class ProviderClosedError(ProviderError):
    """The provider was closed; its buffers and streams are gone."""


class OperationCancelled(ProviderError):
    """A dispatch observed its cancel token."""


class CancelToken:
    """Cooperative cancellation shared between a request and its dispatches."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise OperationCancelled("operation cancelled")


@dataclass(frozen=True)
class MemoryReport:
    allocated_bytes: int  # bytes in live buffers owned by this provider
    peak_bytes: int
    live_buffers: int
    device_free_bytes: int | None = None  # None when the device cannot report it
    device_total_bytes: int | None = None


@dataclass
class Buffer:
    nbytes: int
    data: Any  # provider-specific storage (bytearray on CPU, torch tensor on GPU)
    id: int = 0
    freed: bool = False


@dataclass
class Stream:
    handle: Any = None  # None on providers with a single implicit queue


class ExecutionProvider:
    """Base provider: buffer accounting, op registry, lifecycle. Subclasses supply storage."""

    def __init__(self, info: BackendInfo) -> None:
        self.info = info
        self._ops: dict[str, Callable[..., Any]] = {}
        self._buffers: dict[int, Buffer] = {}
        self._ids = itertools.count(1)
        self._allocated = 0
        self._peak = 0
        self._closed = False
        self._lock = threading.Lock()

    # -- storage hooks ------------------------------------------------------------------------
    def _alloc_storage(self, nbytes: int) -> Any:
        raise NotImplementedError

    def _device_memory(self) -> tuple[int | None, int | None]:
        return None, None

    # -- contract -----------------------------------------------------------------------------
    def _check_open(self) -> None:
        if self._closed:
            raise ProviderClosedError(f"{self.info.name} provider is closed")

    def allocate(self, nbytes: int) -> Buffer:
        self._check_open()
        if not isinstance(nbytes, int) or nbytes < 0:
            raise ValueError(f"nbytes must be a non-negative int, got {nbytes!r}")
        buf = Buffer(nbytes, self._alloc_storage(nbytes), next(self._ids))
        with self._lock:
            self._buffers[buf.id] = buf
            self._allocated += nbytes
            self._peak = max(self._peak, self._allocated)
        return buf

    def free(self, buf: Buffer) -> None:
        with self._lock:
            if buf.freed or self._buffers.pop(buf.id, None) is None:
                raise ProviderError(f"buffer {buf.id} is not live on this provider")
            self._allocated -= buf.nbytes
        buf.freed, buf.data = True, None

    def memory_report(self) -> MemoryReport:
        free, total = self._device_memory() if not self._closed else (None, None)
        with self._lock:
            return MemoryReport(self._allocated, self._peak, len(self._buffers), free, total)

    def create_stream(self) -> Stream:
        self._check_open()
        return Stream()

    def synchronize(self, stream: Stream | None = None) -> None:
        self._check_open()

    def register_op(self, name: str, fn: Callable[..., Any]) -> None:
        if name in self._ops:
            raise ValueError(f"op {name!r} is already registered on {self.info.name}")
        self._ops[name] = fn

    @property
    def ops(self) -> tuple[str, ...]:
        return tuple(sorted(self._ops))

    def dispatch(self, op: str, *args: Any, stream: Stream | None = None,
                 cancel: CancelToken | None = None, **kwargs: Any) -> Any:
        self._check_open()
        fn = self._ops.get(op)
        if fn is None:
            raise ProviderUnsupportedError(f"op {op!r} is not implemented on {self.info.name}")
        if cancel is not None:
            cancel.check()
        return fn(*args, **kwargs)

    def capture_graph(self, fn: Callable[[], Any]) -> Callable[[], Any]:
        """Capture `fn` for replay. Only where the backend advertises qualified graph capture."""
        self._check_open()
        if not self.info.supports_graph_capture:
            raise ProviderUnsupportedError(
                f"graph capture is not qualified on {self.info.name} "
                f"({self.info.architecture or 'unknown architecture'}); use eager dispatch"
            )
        return self._capture(fn)

    def _capture(self, fn: Callable[[], Any]) -> Callable[[], Any]:
        raise ProviderUnsupportedError(f"{self.info.name} has no graph implementation")

    def close(self) -> None:
        """Free every live buffer. Idempotent; later calls on the provider raise ProviderClosedError."""
        if self._closed:
            return
        for buf in list(self._buffers.values()):
            self.free(buf)
        self._closed = True
        self._release_device()

    def _release_device(self) -> None:
        pass

    def __enter__(self) -> "ExecutionProvider":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class CPUReferenceProvider(ExecutionProvider):
    """Correctness reference: float64 NumPy ops, bytearray buffers. Not tuned for speed."""

    def __init__(self, info: BackendInfo | None = None) -> None:
        super().__init__(info or resolve_backend("cpu"))
        if self.info.name != "cpu":
            raise ProviderError(f"CPUReferenceProvider needs a cpu backend, got {self.info.name}")
        for name, fn in _reference_ops().items():
            self.register_op(name, fn)

    def _alloc_storage(self, nbytes: int) -> Any:
        return bytearray(nbytes)


def _reference_ops() -> dict[str, Callable[..., Any]]:
    import numpy as np

    def f64(x):
        return np.asarray(x, dtype=np.float64)

    def matmul(a, b):
        return f64(a) @ f64(b)

    def rmsnorm(x, weight, eps=1e-6):
        x = f64(x)
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * f64(weight)

    def softmax(x, axis=-1):
        x = f64(x)
        e = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e / np.sum(e, axis=axis, keepdims=True)

    def fwht(x):
        """Orthonormal Walsh-Hadamard transform over the last axis (power-of-two length)."""
        y = f64(x).copy()
        n = y.shape[-1]
        if n & (n - 1):
            raise ValueError(f"fwht needs a power-of-two length, got {n}")
        h = 1
        while h < n:
            y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
            a, b = y[..., 0, :].copy(), y[..., 1, :].copy()
            y[..., 0, :], y[..., 1, :] = a + b, a - b
            y = y.reshape(*y.shape[:-3], n)
            h *= 2
        return y / np.sqrt(n)

    def dequant_rows(levels, codes, scales):
        """Codebook dequantization with per-row scales: W[r, c] = levels[codes[r, c]] * scales[r]."""
        codes = np.asarray(codes)
        lv = f64(levels)
        if codes.size and (codes.min() < 0 or codes.max() >= lv.size):
            raise ValueError("code index outside the codebook")
        return lv[codes] * f64(scales)[:, None]

    return {"matmul": matmul, "rmsnorm": rmsnorm, "softmax": softmax, "fwht": fwht, "dequant_rows": dequant_rows}


class TorchGPUProvider(ExecutionProvider):
    """PyTorch CUDA or HIP device. Ops are registered by the execution lane that owns the kernels."""

    def __init__(self, info: BackendInfo, torch_module: Any = None) -> None:
        if info.name not in ("cuda", "rocm"):
            raise ProviderError(f"TorchGPUProvider needs a cuda or rocm backend, got {info.name}")
        super().__init__(info)
        if torch_module is None:
            import torch as torch_module
        self._torch = torch_module
        self._device = info.torch_device

    def _alloc_storage(self, nbytes: int) -> Any:
        return self._torch.empty(nbytes, dtype=self._torch.uint8, device=self._device)

    def _device_memory(self) -> tuple[int | None, int | None]:
        try:
            free, total = self._torch.cuda.mem_get_info(self.info.device_index or 0)
            return int(free), int(total)
        except Exception:
            return None, None

    def create_stream(self) -> Stream:
        self._check_open()
        return Stream(self._torch.cuda.Stream(device=self._device))

    def synchronize(self, stream: Stream | None = None) -> None:
        self._check_open()
        if stream is not None and stream.handle is not None:
            stream.handle.synchronize()
        else:
            self._torch.cuda.synchronize(self._device)

    def _capture(self, fn: Callable[[], Any]) -> Callable[[], Any]:
        graph = self._torch.cuda.CUDAGraph()
        with self._torch.cuda.graph(graph):
            fn()
        return graph.replay

    def _release_device(self) -> None:
        try:
            self._torch.cuda.empty_cache()
        except Exception:
            pass


def get_provider(backend: str | BackendInfo = "auto", *, device_index: int | None = None) -> ExecutionProvider:
    """Open the provider for a backend name or a discovered BackendInfo."""
    info = backend if isinstance(backend, BackendInfo) else resolve_backend(backend, device_index=device_index)
    if info.name == "cpu":
        return CPUReferenceProvider(info)
    if info.name in ("cuda", "rocm"):
        return TorchGPUProvider(info)
    raise ProviderUnsupportedError(
        f"no execution provider for {info.name}; the MLX runtime keeps its own execution path"
    )
