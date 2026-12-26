"""Provider contract tests. CPU only: GPU providers run against a fake torch, no device is touched."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from runtime_core.backends import BackendInfo
from runtime_core.providers import (
    CancelToken,
    CPUReferenceProvider,
    OperationCancelled,
    ProviderClosedError,
    ProviderError,
    ProviderUnsupportedError,
    TorchGPUProvider,
    get_provider,
)


def test_cpu_provider_is_resolved_through_shared_discovery():
    with get_provider("cpu") as provider:
        assert isinstance(provider, CPUReferenceProvider)
        assert provider.info.name == "cpu"
        assert {"matmul", "rmsnorm", "softmax", "fwht", "dequant_rows"} <= set(provider.ops)


def test_memory_lifecycle_reclaims_everything_on_close():
    provider = get_provider("cpu")
    a, b = provider.allocate(1024), provider.allocate(4096)
    report = provider.memory_report()
    assert (report.allocated_bytes, report.live_buffers, report.peak_bytes) == (5120, 2, 5120)
    provider.free(a)
    assert provider.memory_report().allocated_bytes == 4096
    with pytest.raises(ProviderError):
        provider.free(a)  # double free is an error, not a silent no-op
    provider.close()
    report = provider.memory_report()
    assert (report.allocated_bytes, report.live_buffers, report.peak_bytes) == (0, 0, 5120)
    assert b.freed and b.data is None
    provider.close()  # idempotent
    for call in (lambda: provider.allocate(1), lambda: provider.dispatch("matmul", [[1]], [[1]]),
                 provider.create_stream, provider.synchronize):
        with pytest.raises(ProviderClosedError):
            call()


def test_invalid_allocation_sizes_are_rejected():
    with get_provider("cpu") as provider:
        for bad in (-1, 1.5, "8"):
            with pytest.raises(ValueError):
                provider.allocate(bad)
        assert provider.memory_report().live_buffers == 0


def test_cancelled_dispatch_raises_before_running():
    ran = []
    with get_provider("cpu") as provider:
        provider.register_op("probe", lambda: ran.append(1))
        token = CancelToken()
        provider.dispatch("probe", cancel=token)
        token.cancel()
        with pytest.raises(OperationCancelled):
            provider.dispatch("probe", cancel=token)
    assert ran == [1]


def test_unknown_op_and_cpu_graph_capture_fail_explicitly():
    with get_provider("cpu") as provider:
        with pytest.raises(ProviderUnsupportedError, match="not implemented"):
            provider.dispatch("nvfp4_matvec")
        with pytest.raises(ProviderUnsupportedError, match="graph capture"):
            provider.capture_graph(lambda: None)
        with pytest.raises(ValueError):
            provider.register_op("matmul", lambda: None)


def test_vulkan_and_metal_have_no_provider():
    with pytest.raises(Exception, match="Vulkan is not implemented"):
        get_provider("vulkan")
    with pytest.raises(ProviderUnsupportedError, match="MLX"):
        get_provider(BackendInfo(name="metal", vendor="apple", device_type="metal"))


# -- CPU numerical reference vs an independent pure-Python implementation ----------------------

def _rand(shape, rng):
    if len(shape) == 1:
        return [rng.uniform(-2, 2) for _ in range(shape[0])]
    return [_rand(shape[1:], rng) for _ in range(shape[0])]


def test_reference_matmul_rmsnorm_softmax_match_pure_python():
    rng = random.Random(1234)
    a, b, w = _rand((5, 7), rng), _rand((7, 3), rng), _rand((7,), rng)
    with get_provider("cpu") as p:
        mm = p.dispatch("matmul", a, b)
        expect = [[sum(a[i][k] * b[k][j] for k in range(7)) for j in range(3)] for i in range(5)]
        assert np.allclose(mm, expect, rtol=0, atol=1e-12)

        rn = p.dispatch("rmsnorm", a, w, eps=1e-6)
        for i, row in enumerate(a):
            inv = 1 / math.sqrt(sum(x * x for x in row) / 7 + 1e-6)
            assert np.allclose(rn[i], [x * inv * g for x, g in zip(row, w)], atol=1e-12)

        sm = p.dispatch("softmax", [[1000.0, 1001.0, 999.0]])  # stable for large logits
        e = [math.exp(v - 1001.0) for v in (1000.0, 1001.0, 999.0)]
        assert np.allclose(sm[0], [v / sum(e) for v in e], atol=1e-12)


def _hadamard(n):
    return [[(-1) ** bin(i & j).count("1") / math.sqrt(n) for j in range(n)] for i in range(n)]


@pytest.mark.parametrize("n", [1, 2, 8, 64])
def test_reference_fwht_matches_explicit_hadamard_and_is_involutive(n):
    rng = random.Random(n)
    x = _rand((3, n), rng)
    h = _hadamard(n)
    with get_provider("cpu") as p:
        y = p.dispatch("fwht", x)
        assert np.allclose(y, [[sum(h[i][j] * row[j] for j in range(n)) for i in range(n)] for row in x], atol=1e-12)
        assert np.allclose(p.dispatch("fwht", y), x, atol=1e-12)


def test_reference_fwht_rejects_non_power_of_two():
    with get_provider("cpu") as p, pytest.raises(ValueError, match="power-of-two"):
        p.dispatch("fwht", [[1.0, 2.0, 3.0]])


def test_reference_dequant_rows_and_bounds():
    levels = [-1.5, -0.5, 0.5, 1.5]
    codes = [[0, 3, 1], [2, 2, 0]]
    scales = [2.0, 0.25]
    with get_provider("cpu") as p:
        w = p.dispatch("dequant_rows", levels, codes, scales)
        assert np.array_equal(w, [[-3.0, 3.0, -1.0], [0.125, 0.125, -0.375]])
        with pytest.raises(ValueError, match="outside the codebook"):
            p.dispatch("dequant_rows", levels, [[4]], [1.0])


# -- GPU provider contract against a fake torch: no device, no driver -------------------------

class _FakeTorch:
    uint8 = "uint8"

    def __init__(self):
        self.calls = []
        fake = self

        class Graph:
            def replay(self):
                fake.calls.append("replay")

        class _Ctx:
            def __init__(self, graph):
                fake.calls.append("capture")

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        self.cuda = SimpleNamespace(
            mem_get_info=lambda index: (6 << 30, 16 << 30),
            Stream=lambda device: SimpleNamespace(synchronize=lambda: fake.calls.append("stream_sync")),
            synchronize=lambda device: fake.calls.append(("sync", device)),
            CUDAGraph=Graph,
            graph=_Ctx,
            empty_cache=lambda: fake.calls.append("empty_cache"),
        )

    def empty(self, n, dtype, device):
        self.calls.append(("empty", n, device))
        return SimpleNamespace(n=n)


def _gpu(name, graph):
    return BackendInfo(name=name, vendor="amd" if name == "rocm" else "nvidia", device_type="cuda",
                       device_index=1, architecture="gfx1030" if name == "rocm" else "sm_86",
                       framework="torch", supports_graph_capture=graph)


def test_hip_provider_uses_torch_cuda_api_but_refuses_graph_capture():
    torch = _FakeTorch()
    provider = TorchGPUProvider(_gpu("rocm", graph=False), torch)
    buf = provider.allocate(256)
    assert torch.calls[0] == ("empty", 256, "cuda:1")
    report = provider.memory_report()
    assert (report.allocated_bytes, report.device_free_bytes, report.device_total_bytes) == (256, 6 << 30, 16 << 30)
    provider.synchronize()
    provider.synchronize(provider.create_stream())
    assert ("sync", "cuda:1") in torch.calls and "stream_sync" in torch.calls
    with pytest.raises(ProviderUnsupportedError, match="not qualified on rocm"):
        provider.capture_graph(lambda: None)
    provider.close()
    assert buf.freed and "empty_cache" in torch.calls
    assert provider.memory_report().allocated_bytes == 0


def test_nvidia_provider_captures_graph_when_advertised():
    torch = _FakeTorch()
    with TorchGPUProvider(_gpu("cuda", graph=True), torch) as provider:
        replay = provider.capture_graph(lambda: None)
        replay()
    assert torch.calls[:2] == ["capture", "replay"]


def test_gpu_provider_rejects_non_gpu_backends():
    with pytest.raises(ProviderError):
        TorchGPUProvider(BackendInfo(name="cpu", vendor="generic", device_type="cpu"), _FakeTorch())
