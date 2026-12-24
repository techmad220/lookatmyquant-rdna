from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from runtime_core import (
    BackendUnavailableError,
    ModelAdapter,
    ModelRegistry,
    detect_backends,
    inspect_model,
    resolve_backend,
    resolve_model,
)
import runtime_core.backends as backends


def _fake_torch(*, hip=None, cuda_available=True, device_name="Test GPU", arch="gfx1030"):
    props = SimpleNamespace(
        name=device_name,
        gcnArchName=arch,
        major=8,
        minor=6,
    )
    cuda = SimpleNamespace(
        is_available=lambda: cuda_available,
        device_count=lambda: 1 if cuda_available else 0,
        get_device_properties=lambda index: props,
        CUDAGraph=object,
    )
    return SimpleNamespace(
        cuda=cuda,
        version=SimpleNamespace(hip=hip),
        __version__="test-torch",
    )


def test_detects_rdna2_as_rocm_and_uses_safe_precision_capability(monkeypatch):
    monkeypatch.setattr(backends, "_torch_module", lambda: _fake_torch(hip="6.2.0", arch="gfx1030"))
    monkeypatch.setattr(backends, "_triton_available", lambda: True)
    monkeypatch.setattr(backends, "_triton_version", lambda: "3.8.0")
    monkeypatch.setattr(backends, "find_spec", lambda name: None)
    found = detect_backends()
    gpu = next(item for item in found if item.name != "cpu")
    assert gpu.name == "rocm"
    assert gpu.vendor == "amd"
    assert gpu.architecture == "gfx1030"
    assert gpu.torch_device == "cuda:0"
    assert gpu.supports_triton
    assert not gpu.supports_native_ptx
    assert not gpu.supports_bf16_dot
    assert not gpu.supports_graph_capture
    assert gpu.triton_version == "3.8.0"


def test_cuda_alias_resolves_to_hip_when_torch_is_rocm(monkeypatch):
    monkeypatch.setattr(backends, "_torch_module", lambda: _fake_torch(hip="6.2.0"))
    monkeypatch.setattr(backends, "_triton_available", lambda: False)
    monkeypatch.setattr(backends, "find_spec", lambda name: None)
    assert resolve_backend("cuda").name == "rocm"
    assert resolve_backend("hip").name == "rocm"


def test_nvidia_backend_is_distinct_and_native_ptx_capable(monkeypatch):
    monkeypatch.setattr(backends, "_torch_module", lambda: _fake_torch(hip=None, arch="sm_86"))
    monkeypatch.setattr(backends, "_triton_available", lambda: True)
    monkeypatch.setattr(backends, "find_spec", lambda name: None)
    gpu = resolve_backend("nvidia")
    assert gpu.name == "cuda"
    assert gpu.vendor == "nvidia"
    assert gpu.supports_native_ptx


def test_unavailable_vulkan_is_not_misreported_as_supported():
    with pytest.raises(BackendUnavailableError, match="not implemented"):
        resolve_backend("vulkan")


def test_inspects_qwen4_packed_format_without_loading_weights(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1"}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4"}))
    model = inspect_model(tmp_path)
    assert model.adapter == "qwen4"
    assert model.family == "qwen"
    assert model.architecture == "qwen4"
    assert model.is_packed
    assert model.modalities == ("text",)


def test_inspects_generic_transformers_architecture(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
    }))
    model = inspect_model(tmp_path)
    assert model.adapter == "transformers"
    assert model.family == "llama"
    assert model.architecture == "llama"


def test_artifact_json_is_recognized_as_opgraph_packed(tmp_path):
    (tmp_path / "artifact.json").write_text(json.dumps({"version": 1}))
    model = inspect_model(tmp_path)
    assert model.adapter == "opgraph"
    assert model.format_id == "opgraph-packed-1"
    assert resolve_model(tmp_path).adapter == "opgraph"


def test_model_registry_can_be_extended_for_new_architectures(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "future_arch"}))
    registry = ModelRegistry()
    registry.register(ModelAdapter(
        "future_arch",
        100,
        lambda model: model.architecture == "future_arch",
        "Test-only extension adapter",
    ))
    model = resolve_model(tmp_path, registry)
    assert model.adapter == "future_arch"


def test_unknown_packed_format_fails_explicitly(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "unknown-packed-v99"}))
    model = inspect_model(tmp_path)
    assert model.adapter == "unknown_packed"
    with pytest.raises(ValueError, match="No model adapter"):
        resolve_model(tmp_path)



def test_inspects_mistral5_and_deepseek_as_distinct_model_families(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "mistral5-nano-lamq-v1"}))
    assert inspect_model(tmp_path).adapter == "mistral5"
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "deepseek-v41-lamq-v1"}))
    assert inspect_model(tmp_path).adapter == "deepseek"


def test_inspects_inkling_split_artifacts(tmp_path):
    (tmp_path / "split.json").write_text(json.dumps({"format": "inkling2-split-v2"}))
    model = inspect_model(tmp_path)
    assert model.adapter == "inkling"
    assert model.format_id == "inkling2-split"



def test_rdna2_rejects_triton_39_without_a_gfx10_backport(monkeypatch):
    monkeypatch.setattr(backends, "_triton_available", lambda: True)
    assert not backends._triton_compatible("gfx1030", "3.9.0")
    assert not backends._triton_compatible("gfx1030", "3.7.1")
    assert backends._triton_compatible("gfx1030", "3.8.1")
    assert backends._triton_compatible("gfx1200", "3.9.0")
