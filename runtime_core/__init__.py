"""Shared hardware and model-discovery interfaces for LookAtMyQuant."""

from .backends import BackendInfo, BackendUnavailableError, detect_backends, resolve_backend
from .models import (
    DEFAULT_MODEL_REGISTRY, FORMAT_CONTRACTS, FormatContract, ModelAdapter, ModelDescriptor, ModelRegistry,
    UnsupportedExecutionError, UnsupportedModelError, check_execution, inspect_model, resolve_model,
)
from .providers import (
    CancelToken, CPUReferenceProvider, ExecutionProvider, MemoryReport, OperationCancelled,
    ProviderClosedError, ProviderError, ProviderUnsupportedError, TorchGPUProvider, get_provider,
)

__all__ = [
    "BackendInfo", "BackendUnavailableError", "detect_backends", "resolve_backend",
    "DEFAULT_MODEL_REGISTRY", "ModelAdapter", "ModelDescriptor", "ModelRegistry",
    "UnsupportedModelError", "inspect_model", "resolve_model",
    "FORMAT_CONTRACTS", "FormatContract", "UnsupportedExecutionError", "check_execution",
    "CancelToken", "CPUReferenceProvider", "ExecutionProvider", "MemoryReport", "OperationCancelled",
    "ProviderClosedError", "ProviderError", "ProviderUnsupportedError", "TorchGPUProvider", "get_provider",
]
