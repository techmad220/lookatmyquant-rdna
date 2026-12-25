"""Model-format and architecture discovery for backend-independent dispatch.

A model architecture (Qwen, Llama, Gemma) is distinct from its quantized
artifact format (Qwen4-packed, Inkling packed, and so on). Specialized formats
can require specialized kernels; ordinary Transformers checkpoints use the
generic adapter when their config is recognizable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


# Exact IDs, matching runtime_mlx.mistral5.FORMATS and deepseek_v41.codecs.FORMAT; a prefix
# match would route an unknown future revision to a loader that cannot decode it.
MISTRAL5_FORMATS = ("mistral5-nano-lamq-v1", "mistral5-nano-lamq-mixed-v1")
DEEPSEEK_V41_FORMAT = "deepseek-v41-lamq-v1"
INKLING_LAYERS_FORMAT = "inkling2-layers"  # manifest-less Inkling pack, identified by layer_00_meta.json


@dataclass(frozen=True)
class ModelDescriptor:
    path: Path
    adapter: str
    family: str
    architecture: str | None
    format_id: str | None
    modalities: tuple[str, ...]
    manifest: dict[str, Any]
    config: dict[str, Any]

    @property
    def is_packed(self) -> bool:
        return self.format_id is not None


@dataclass(frozen=True)
class ModelAdapter:
    name: str
    priority: int
    matcher: Callable[[ModelDescriptor], bool]
    description: str = ""


class ModelRegistry:
    """Extensible, deterministic registry for model artifact adapters."""

    def __init__(self) -> None:
        self._adapters: list[ModelAdapter] = []

    def register(self, adapter: ModelAdapter) -> None:
        if any(item.name == adapter.name for item in self._adapters):
            raise ValueError(f"Model adapter {adapter.name!r} is already registered")
        self._adapters.append(adapter)
        self._adapters.sort(key=lambda item: (-item.priority, item.name))

    def resolve(self, descriptor: ModelDescriptor) -> str:
        for adapter in self._adapters:
            if adapter.matcher(descriptor):
                return adapter.name
        raise UnsupportedModelError(
            f"No model adapter accepts format={descriptor.format_id!r}, "
            f"architecture={descriptor.architecture!r}"
        )

    @property
    def adapters(self) -> tuple[ModelAdapter, ...]:
        return tuple(self._adapters)


class UnsupportedModelError(ValueError):
    """A model artifact is valid JSON but has no registered loader."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read model metadata {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Model metadata {path} must contain a JSON object")
    return value


def inspect_model(path: str | Path) -> ModelDescriptor:
    """Inspect local model metadata without loading weights or importing ML frameworks."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {root}")
    manifest = _read_json(root / "manifest.json")
    config = _read_json(root / "config.json")
    artifact = _read_json(root / "artifact.json")
    lamq = _read_json(root / "lamq.json")
    split = _read_json(root / "split.json")
    # Presence, not content, marks these packs: main treated an empty artifact.json as OpGraph.
    has_artifact, has_lamq = (root / "artifact.json").is_file(), (root / "lamq.json").is_file()

    # artifact.json wins: runtime_mlx checked it before manifest.json on main.
    raw_format = artifact.get("format") or manifest.get("format") or lamq.get("format")
    if raw_format is None and split.get("format") in ("inkling2-split-v1", "inkling2-split-v2"):
        raw_format = "inkling2-split"
    if raw_format is None and not has_artifact and not has_lamq and (root / "layer_00_meta.json").is_file():
        # Inkling packs may omit manifest.json (runtime_cuda.inkling.schema treats it as optional);
        # the per-layer files identify them. runtime_cuda opened these on main.
        raw_format = INKLING_LAYERS_FORMAT
    format_id = str(raw_format) if raw_format else None
    if has_artifact and format_id is None:
        format_id = "opgraph-packed-1"
    elif has_lamq and format_id is None:
        format_id = "lamq"
    architecture = config.get("model_type")
    if architecture is None:
        architectures = config.get("architectures")
        if isinstance(architectures, list) and architectures:
            architecture = str(architectures[0])
    architecture = str(architecture).lower() if architecture else None

    if format_id == "opgraph-packed-1":
        adapter, family = "opgraph", architecture or "transformers"
    elif format_id and format_id.startswith("inkling-stacked"):
        adapter, family = "inkling_stacked", "inkling"
    elif format_id and (format_id.startswith("inkling2-packed") or format_id in ("inkling2-split", INKLING_LAYERS_FORMAT)):
        adapter, family = "inkling", "inkling"
    elif format_id and format_id.startswith("qwen4-packed"):
        adapter, family = "qwen4", "qwen"
    elif format_id and format_id.startswith("turbo4-packed"):
        adapter, family = "turbo4", "qwen"
    elif format_id in MISTRAL5_FORMATS and "variants" not in manifest:
        adapter, family = "mistral5", architecture or "mistral"
    elif format_id == DEEPSEEK_V41_FORMAT:
        adapter, family = "deepseek", "deepseek"
    elif format_id in ("qwen4-mtp-1", "qwen4-drafter-nvfp4r-1", "qwen4-vision-1"):
        adapter, family = "companion", "qwen"
    elif (has_artifact or has_lamq) and format_id in ("lamq", "lamq-1"):
        adapter, family = "transformers", architecture or "transformers"
    elif format_id is not None or manifest:
        # An explicit format belongs to a registered loader, regardless of
        # which sidecar supplied it. Never allocate weights under a generic
        # Transformers adapter just because recognizable config also exists.
        adapter, family = "unknown_packed", architecture or "unknown"
    elif config:
        adapter, family = "transformers", architecture or "transformers"
    else:
        raise UnsupportedModelError(
            f"{root} has no manifest.json, config.json, artifact.json, or lamq.json"
        )

    modalities = ["text"]
    if format_id and "vision" in format_id.lower():
        modalities.append("image")
    if config.get("vision_config") or config.get("image_token_id") is not None:
        if "image" not in modalities:
            modalities.append("image")
    if config.get("audio_config") or config.get("audio_token_id") is not None:
        modalities.append("audio")

    return ModelDescriptor(
        path=root,
        adapter=adapter,
        family=family,
        architecture=architecture,
        format_id=format_id,
        modalities=tuple(modalities),
        manifest=manifest,
        config=config,
    )


def default_registry() -> ModelRegistry:
    registry = ModelRegistry()
    registry.register(ModelAdapter(
        "opgraph", 95, lambda model: model.adapter == "opgraph",
        "Architecture-generic packed Transformers artifact",
    ))
    registry.register(ModelAdapter(
        "inkling_stacked", 100, lambda model: model.adapter == "inkling_stacked",
        "Specialized stacked Inkling packed format",
    ))
    registry.register(ModelAdapter(
        "inkling", 90, lambda model: model.adapter == "inkling",
        "Specialized Inkling packed format",
    ))
    registry.register(ModelAdapter(
        "qwen4", 90, lambda model: model.adapter == "qwen4",
        "Specialized Qwen4 packed format",
    ))
    registry.register(ModelAdapter(
        "turbo4", 90, lambda model: model.adapter == "turbo4",
        "Specialized Turbo4 packed format",
    ))
    registry.register(ModelAdapter(
        "mistral5", 90, lambda model: model.adapter == "mistral5",
        "Specialized Mistral 5 Nano packed format",
    ))
    registry.register(ModelAdapter(
        "deepseek", 90, lambda model: model.adapter == "deepseek",
        "Specialized DeepSeek V4.1 packed format",
    ))
    registry.register(ModelAdapter(
        "companion", 90, lambda model: model.adapter == "companion",
        "Model companion artifact (vision or speculative drafter)",
    ))
    registry.register(ModelAdapter(
        "transformers", 10,
        lambda model: model.adapter == "transformers" and model.architecture is not None,
        "Generic Transformers architecture adapter",
    ))
    return registry


DEFAULT_MODEL_REGISTRY = default_registry()


def resolve_model(path: str | Path, registry: ModelRegistry = DEFAULT_MODEL_REGISTRY) -> ModelDescriptor:
    descriptor = inspect_model(path)
    adapter = registry.resolve(descriptor)
    if adapter != descriptor.adapter:
        descriptor = ModelDescriptor(
            path=descriptor.path, adapter=adapter, family=descriptor.family,
            architecture=descriptor.architecture, format_id=descriptor.format_id,
            modalities=descriptor.modalities, manifest=descriptor.manifest, config=descriptor.config,
        )
    return descriptor
