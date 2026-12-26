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

@pytest.mark.parametrize("metadata_name", ["artifact.json", "lamq.json"])
def test_unknown_sidecar_format_fails_before_generic_transformers(metadata_name, tmp_path):
    (tmp_path / metadata_name).write_text(json.dumps({"format": "unknown-packed-v99"}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert inspect_model(tmp_path).adapter == "unknown_packed"
    with pytest.raises(ValueError, match="No model adapter"):
        resolve_model(tmp_path)


@pytest.mark.parametrize("metadata", [{"format": "lamq-1"}, {"matrices": {}}])
def test_known_or_legacy_lamq_still_uses_generic_adapter(metadata, tmp_path):
    (tmp_path / "lamq.json").write_text(json.dumps(metadata))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert resolve_model(tmp_path).adapter == "transformers"


def test_device_property_failure_reports_no_capabilities(monkeypatch):
    fake = _fake_torch(hip="6.2.0")
    def broken(index):
        raise RuntimeError("driver error")
    fake.cuda.get_device_properties = broken
    monkeypatch.setattr(backends, "_torch_module", lambda: fake)
    monkeypatch.setattr(backends, "_triton_available", lambda: True)
    monkeypatch.setattr(backends, "_triton_version", lambda: "3.8.0")
    monkeypatch.setattr(backends, "find_spec", lambda name: None)
    gpu = next(item for item in detect_backends() if item.name == "rocm")
    assert gpu.architecture is None
    assert not gpu.supports_triton and not gpu.supports_bf16_dot


def test_exact_mistral5_and_deepseek_ids_only(tmp_path):
    for fmt in ("mistral5-nano-lamq-v2", "deepseek-v41-lamq-v9"):
        (tmp_path / "manifest.json").write_text(json.dumps({"format": fmt}))
        assert inspect_model(tmp_path).adapter == "unknown_packed", fmt
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "mistral5-nano-lamq-mixed-v1"}))
    assert inspect_model(tmp_path).adapter == "mistral5"


def test_artifact_json_takes_precedence_over_manifest(tmp_path):
    (tmp_path / "artifact.json").write_text(json.dumps({"format": "opgraph-packed-1"}))
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1"}))
    assert inspect_model(tmp_path).adapter == "opgraph"


def test_hip_helpers_are_the_single_detector():
    from runtime_core.backends import hip_arch, hip_bf16_dot, torch_is_hip
    assert torch_is_hip(SimpleNamespace(version=SimpleNamespace(hip="6.2")))
    assert not torch_is_hip(SimpleNamespace(version=SimpleNamespace(hip=None)))
    assert hip_arch(SimpleNamespace(gcnArchName="gfx1030:sramecc-:xnack-")) == "gfx1030"
    assert not hip_bf16_dot("gfx1030") and hip_bf16_dot("gfx1100") and not hip_bf16_dot(None)


def test_empty_artifact_json_still_marks_an_opgraph_pack(tmp_path):
    # main's runtime_mlx treated the file's presence, not its content, as the OpGraph marker.
    (tmp_path / "artifact.json").write_text("{}")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}))
    assert inspect_model(tmp_path).adapter == "opgraph"


def test_manifest_less_inkling_pack_is_identified_but_empty_dir_is_not(tmp_path):
    with pytest.raises(ValueError, match="has no manifest.json"):
        inspect_model(tmp_path)
    (tmp_path / "layer_00_meta.json").write_text("{}")
    assert inspect_model(tmp_path).adapter == "inkling"
