"""Leave the standalone MLX verification programs to their documented CLI entry points.

These modules run at import time and require model paths, generated reference
files, or an output directory. None defines pytest cases.
"""

collect_ignore = [
    "runtime_mlx/test_core.py",
    "runtime_mlx/test_fastpath.py",
    "runtime_mlx/test_tiny.py",
    "runtime_mlx/test_trellis.py",
    "runtime_mlx/test_trellis_gen.py",
]


import pytest  # noqa: E402

_MOCKED_CUDA_SUITES = (
    "runtime_cuda/", "tests/test_lora_cli_e2e.py", "tests/test_qwen4_", "tests/test_decode_automata_integration.py",
    "runtime_mlx/test_adaptive.py",
)


@pytest.fixture(autouse=True)
def _mocked_cuda_discovery(request, monkeypatch):
    """These suites mock torch.cuda to drive open_model on a CPU host. open_model now discovers
    hardware only through runtime_core.backends, so give that discovery the same mocked NVIDIA
    device when no real GPU is visible. Tests that need HIP or no GPU patch detect_backends again."""
    path = request.node.path.as_posix()
    if not any(part in path for part in _MOCKED_CUDA_SUITES):
        return
    from runtime_core import backends

    if any(item.name != "cpu" for item in backends.detect_backends()):
        return  # real GPU host: use real discovery
    fakes = tuple(backends.BackendInfo(
        name="cuda", vendor="nvidia", device_type="cuda", device_index=index, device_name="mocked",
        architecture="sm_86", framework="torch", supports_triton=True, supports_native_ptx=True,
        supports_graph_capture=True, supports_bf16_dot=True,
    ) for index in range(4))  # tests address cuda:0..cuda:3
    cpu = backends.BackendInfo(name="cpu", vendor="generic", device_type="cpu")
    monkeypatch.setattr(
        backends, "detect_backends",
        lambda include_cpu=True: fakes + ((cpu,) if include_cpu else ()),
    )
