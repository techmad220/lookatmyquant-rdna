"""Shared hardware and model-discovery interfaces for LookAtMyQuant."""

from .backends import BackendInfo, BackendUnavailableError, detect_backends, resolve_backend
from .models import (
    DEFAULT_MODEL_REGISTRY, ModelAdapter, ModelDescriptor, ModelRegistry,
    UnsupportedModelError, inspect_model, resolve_model,
)

__all__ = [
    "BackendInfo", "BackendUnavailableError", "detect_backends", "resolve_backend",
    "DEFAULT_MODEL_REGISTRY", "ModelAdapter", "ModelDescriptor", "ModelRegistry",
    "UnsupportedModelError", "inspect_model", "resolve_model",
]
