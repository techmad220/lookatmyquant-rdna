from __future__ import annotations

import json
from dataclasses import replace

import pytest

from runtime_core import (
    DEFAULT_MODEL_REGISTRY, FORMAT_CONTRACTS, BackendInfo, UnsupportedExecutionError, UnsupportedModelError,
    check_execution, inspect_model, resolve_model,
)

NVIDIA = BackendInfo(name="cuda", vendor="nvidia", device_type="cuda", architecture="sm_86", framework="torch",
                     supports_triton=True, supports_native_ptx=True, supports_graph_capture=True)
RDNA2 = BackendInfo(name="rocm", vendor="amd", device_type="cuda", architecture="gfx1030", framework="torch",
                    supports_triton=True, triton_version="3.8.0")
CPU = BackendInfo(name="cpu", vendor="generic", device_type="cpu", framework="torch")
METAL = BackendInfo(name="metal", vendor="apple", device_type="metal", framework="mlx")


def _pack(tmp_path, manifest=None, config=None, **files):
    if manifest is not None:
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config))
    for name, body in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(body))
    return resolve_model(tmp_path)


@pytest.mark.parametrize("model_type,family", [
    ("qwen3_5_text", "qwen"), ("llama", "llama"), ("gemma4", "gemma"), ("mixtral", "mistral"),
    ("mistral", "mistral"), ("deepseek_v3", "deepseek"), ("phi3", "phi3"),
])
def test_architecture_family_is_independent_of_format(tmp_path, model_type, family):
    model = _pack(tmp_path, config={"model_type": model_type}, lamq={"format": "lamq-1"})
    assert (model.adapter, model.family, model.architecture) == ("transformers", family, model_type)


@pytest.mark.parametrize("config,experts", [
    ({"model_type": "mixtral", "num_local_experts": 8}, 8),
    ({"model_type": "deepseek_v3", "n_routed_experts": 256}, 256),
    ({"model_type": "qwen3_5_moe", "text_config": {"num_experts": 128}}, 128),
    ({"model_type": "llama", "num_experts": 1}, None),
    ({"model_type": "llama"}, None),
])
def test_moe_metadata(tmp_path, config, experts):
    model = _pack(tmp_path, config=config)
    assert model.experts == experts and model.is_moe == (experts is not None)


def test_multimodal_metadata(tmp_path):
    model = _pack(tmp_path, config={"model_type": "gemma4", "vision_config": {}, "audio_config": {}})
    assert model.modalities == ("text", "image", "audio")


@pytest.mark.parametrize("manifest,adapter,quant", [
    ({"format": "qwen4-packed-1"}, "qwen4", "Qwen4 packed"),
    ({"format": "turbo4-packed-1"}, "turbo4", "Turbo4 packed"),
    ({"format": "inkling2-packed-v3"}, "inkling", "Inkling packed"),
    ({"format": "inkling-stacked-mac-v1"}, "inkling_stacked", "Inkling stacked"),
    ({"format": "mistral5-nano-lamq-mixed-v1"}, "mistral5", "Mistral 5 LAMQ (uniform or mixed precision)"),
    ({"format": "deepseek-v41-lamq-v1"}, "deepseek", "DeepSeek V4.1 LAMQ"),
])
def test_each_format_has_a_vendor_neutral_contract(tmp_path, manifest, adapter, quant):
    model = _pack(tmp_path, manifest=manifest)
    assert model.adapter == adapter
    assert check_execution(model, NVIDIA).quantization == quant


def test_opgraph_and_lamq_contracts(tmp_path):
    (tmp_path / "a").mkdir()
    assert check_execution(_pack(tmp_path / "a", artifact={}), CPU).quantization == "OpGraph packed"
    (tmp_path / "b").mkdir()
    assert check_execution(_pack(tmp_path / "b", config={"model_type": "llama"}, lamq={}), CPU).quantization == "LAMQ"


def test_every_registered_adapter_has_a_contract():
    names = {adapter.name for adapter in DEFAULT_MODEL_REGISTRY.adapters}
    assert names == set(FORMAT_CONTRACTS)


def test_unknown_format_fails_before_loading(tmp_path):
    with pytest.raises(UnsupportedModelError, match="No model adapter accepts format='vendor-x-9'"):
        _pack(tmp_path, manifest={"format": "vendor-x-9"})
    known = _pack(tmp_path, manifest={"format": "qwen4-packed-1"})
    with pytest.raises(UnsupportedExecutionError, match="No quantization contract"):
        check_execution(replace(known, adapter="unknown_packed"), NVIDIA)


@pytest.mark.parametrize("backend,match", [
    (RDNA2, "graph capture, which is not qualified on rocm"),
    (CPU, "Qwen4 requires a Triton-compatible backend; cpu"),
])
def test_qwen4_stays_off_without_qualified_graph_capture(tmp_path, backend, match):
    model = _pack(tmp_path, manifest={"format": "qwen4-packed-1"})
    with pytest.raises(UnsupportedExecutionError, match=match):
        check_execution(model, backend)


@pytest.mark.parametrize("fmt,match", [
    ("turbo4-packed-1", "Turbo4.*requires the NVIDIA CUDA backend"),
    ("inkling-stacked-mac-v1", "Stacked Inkling has not been ported or qualified for ROCm/HIP"),
])
def test_nvidia_only_formats_fail_on_hip(tmp_path, fmt, match):
    model = _pack(tmp_path, manifest={"format": fmt})
    with pytest.raises(UnsupportedExecutionError, match=match):
        check_execution(model, RDNA2)
    assert check_execution(model, NVIDIA).adapter == model.adapter


def test_portable_formats_pass_on_every_torch_backend(tmp_path):
    model = _pack(tmp_path, manifest={"format": "inkling2-packed-v3"})
    for backend in (NVIDIA, RDNA2, CPU, METAL):
        check_execution(model, backend)


def test_metal_defers_to_mlx_loader_checks(tmp_path):
    check_execution(_pack(tmp_path, manifest={"format": "qwen4-packed-1"}), METAL)


def test_unsupported_combination_is_a_value_error_for_cli_exit_2(tmp_path):
    assert issubclass(UnsupportedExecutionError, ValueError)
