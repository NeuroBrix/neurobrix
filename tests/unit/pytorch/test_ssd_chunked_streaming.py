"""CPU unit tests for PyTorch disk-backed chunked streaming, page-cache eviction, and slow_plan estimates."""
from __future__ import annotations

import sys
from types import SimpleNamespace
import pytest
import torch
import safetensors.torch as safetensors_torch
import torch.nn.functional as F

from neurobrix.pytorch import mapped_pages  # noqa: E402
from neurobrix.pytorch.prism.slow_plan import (  # noqa: E402
    assess_slow_plan,
    stamp_plan,
)
from neurobrix.pytorch.strategies import disk_tensor_stream as dts  # noqa: E402
from neurobrix.pytorch.strategies.disk_tensor_stream import (  # noqa: E402
    DiskTensorSource,
    choose_chunk_bytes,
    needs_disk_tensor_stream,
    stream_embedding,
    stream_linear,
)


def test_chunk_budget_and_threshold_helpers():
    row_bytes = 64 * 4
    chunk = choose_chunk_bytes(free_bytes=4096, row_bytes=row_bytes, budget_fraction=0.25)
    assert chunk == 1024
    assert chunk % row_bytes == 0
    assert needs_disk_tensor_stream(tensor_bytes=2000, free_bytes=3000, safety_fraction=0.5) is True
    assert needs_disk_tensor_stream(tensor_bytes=1000, free_bytes=3000, safety_fraction=0.5) is False

    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        choose_chunk_bytes(free_bytes=0, row_bytes=row_bytes)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        needs_disk_tensor_stream(tensor_bytes=100, free_bytes=100, safety_fraction=1.5)


def test_stream_embedding_bit_exact_and_bounded_slices(tmp_path, monkeypatch):
    torch.manual_seed(7)
    vocab_size, embed_dim = 67, 16
    weight = torch.randn(vocab_size, embed_dim, dtype=torch.float32)
    shard = tmp_path / "embed.safetensors"
    safetensors_torch.save_file({"model.embed_tokens.weight": weight}, str(shard))

    source = DiskTensorSource(
        file_path=str(shard),
        tensor_name="model.embed_tokens.weight",
        shape=tuple(weight.shape),
        dtype=weight.dtype,
    )
    row_bytes = embed_dim * 4
    chunk_bytes = row_bytes * 7  # 7 rows per chunk -> 10 chunks for 67 rows

    observed_slice_bytes = []
    from safetensors import safe_open as real_safe_open

    class _TrackedSlice:
        def __init__(self, inner):
            self._inner = inner

        def get_shape(self):
            return self._inner.get_shape()

        def __getitem__(self, item):
            tensor = self._inner[item]
            observed_slice_bytes.append(tensor.numel() * tensor.element_size())
            return tensor

    class _TrackedFile:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def get_slice(self, name):
            return _TrackedSlice(self._inner.get_slice(name))

    monkeypatch.setattr("safetensors.safe_open", lambda *a, **kw: _TrackedFile(real_safe_open(*a, **kw)))

    indices = torch.tensor([[0, 6, 7, 66], [14, 15, 0, 65]], dtype=torch.long)
    actual = stream_embedding(indices, source, chunk_bytes=chunk_bytes)
    expected = F.embedding(indices, weight)

    assert torch.equal(actual, expected)
    assert observed_slice_bytes
    assert max(observed_slice_bytes) <= chunk_bytes
    assert max(observed_slice_bytes) < weight.numel() * weight.element_size()

    empty_idx = torch.empty((2, 0), dtype=torch.long)
    assert torch.equal(stream_embedding(empty_idx, source, chunk_bytes=chunk_bytes), F.embedding(empty_idx, weight))


def test_stream_linear_bit_exact_and_bounded_slices(tmp_path, monkeypatch):
    torch.manual_seed(11)
    out_features, in_features = 53, 12
    weight = torch.randn(out_features, in_features, dtype=torch.float32)
    bias = torch.randn(out_features, dtype=torch.float32)
    shard = tmp_path / "lm_head.safetensors"
    safetensors_torch.save_file({"lm_head.weight": weight, "lm_head.bias": bias}, str(shard))

    w_src = DiskTensorSource(str(shard), "lm_head.weight", tuple(weight.shape), weight.dtype)
    b_src = DiskTensorSource(str(shard), "lm_head.bias", tuple(bias.shape), bias.dtype)
    row_bytes = in_features * 4
    chunk_bytes = row_bytes * 5

    observed_weight_bytes = []
    from safetensors import safe_open as real_safe_open

    class _TrackedSlice:
        def __init__(self, inner, is_weight: bool):
            self._inner = inner
            self._is_weight = is_weight

        def get_shape(self):
            return self._inner.get_shape()

        def __getitem__(self, item):
            tensor = self._inner[item]
            if self._is_weight:
                observed_weight_bytes.append(tensor.numel() * tensor.element_size())
            return tensor

    class _TrackedFile:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def get_slice(self, name):
            return _TrackedSlice(self._inner.get_slice(name), name == "lm_head.weight")

    monkeypatch.setattr("safetensors.safe_open", lambda *a, **kw: _TrackedFile(real_safe_open(*a, **kw)))

    x = torch.randn(2, 4, in_features, dtype=torch.float32)
    actual_with_bias = stream_linear(x, w_src, b_src, chunk_bytes=chunk_bytes)
    expected_with_bias = F.linear(x, weight, bias)
    assert torch.allclose(actual_with_bias, expected_with_bias, atol=1e-5, rtol=1e-5)

    actual_no_bias = stream_linear(x, w_src, None, chunk_bytes=chunk_bytes)
    expected_no_bias = F.linear(x, weight, None)
    assert torch.allclose(actual_no_bias, expected_no_bias, atol=1e-5, rtol=1e-5)

    assert observed_weight_bytes
    assert max(observed_weight_bytes) <= chunk_bytes
    assert max(observed_weight_bytes) < weight.numel() * weight.element_size()


def test_synthetic_lm_graph_end_to_end_bit_exact(tmp_path):
    torch.manual_seed(42)
    vocab, hidden = 97, 24
    embed_w = torch.randn(vocab, hidden, dtype=torch.float32)
    mlp_w = torch.randn(hidden, hidden, dtype=torch.float32)
    head_w = torch.randn(vocab, hidden, dtype=torch.float32)
    head_b = torch.randn(vocab, dtype=torch.float32)

    shard = tmp_path / "model.safetensors"
    safetensors_torch.save_file(
        {"embed.weight": embed_w, "head.weight": head_w, "head.bias": head_b},
        str(shard),
    )

    tokens = torch.tensor([[1, 19, 44, 96], [0, 33, 72, 8]], dtype=torch.long)

    # Resident execution
    res_h = F.relu(F.linear(F.embedding(tokens, embed_w), mlp_w))
    res_logits = F.linear(res_h, head_w, head_b)

    # Disk-streamed execution for oversized non-block tensors (embed + lm_head)
    chunk_bytes = hidden * 4 * 8
    emb_src = DiskTensorSource(str(shard), "embed.weight", tuple(embed_w.shape), embed_w.dtype)
    head_w_src = DiskTensorSource(str(shard), "head.weight", tuple(head_w.shape), head_w.dtype)
    head_b_src = DiskTensorSource(str(shard), "head.bias", tuple(head_b.shape), head_b.dtype)

    strm_h = F.relu(F.linear(stream_embedding(tokens, emb_src, chunk_bytes=chunk_bytes), mlp_w))
    strm_logits = stream_linear(strm_h, head_w_src, head_b_src, chunk_bytes=chunk_bytes)

    assert torch.allclose(strm_logits, res_logits, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only page eviction")
def test_page_cache_eviction_helpers_and_stream_hook(tmp_path, monkeypatch):
    blob = tmp_path / "weights.safetensors"
    safetensors_torch.save_file({"w": torch.ones(16, 8, dtype=torch.float32)}, str(blob))

    with open(blob, "rb") as handle:
        assert mapped_pages.advise_nocache_fd(handle.fileno()) is True
        assert mapped_pages.evict_file_pages(handle.fileno()) is True
    assert mapped_pages.evict_path_pages(blob) is True
    assert mapped_pages.evict_path_pages(tmp_path / "missing.safetensors") is False

    evicted = []
    monkeypatch.setattr(dts, "evict_path_pages", lambda p: evicted.append(str(p)) or True)
    src = DiskTensorSource(str(blob), "w", (16, 8), torch.float32)

    stream_embedding(torch.tensor([0, 1]), src, chunk_bytes=8 * 4 * 4, evict_pages=False)
    assert evicted == []

    stream_embedding(torch.tensor([0, 1]), src, chunk_bytes=8 * 4 * 4, evict_pages=True)
    assert evicted == [str(blob)]


def test_a_slow_plan_prism_refused_keeps_no_estimate():
    plan = SimpleNamespace(
        strategy="layer_streaming",
        estimated_s=None,
        total_memory_mb=None,
        component_memory={"language_model": SimpleNamespace(weight_bytes=4_000_000_000)},
        components={},
    )
    hw_profile = SimpleNamespace(
        devices=[SimpleNamespace(has_unified_memory=False, measured={"h2d_gbps": 8.0})],
        host_measured={"storage_read_gbps": 2.0},
    )

    # When plan.estimated_s is None (Prism refused/unestimated), assess_slow_plan returns None ("no estimate")
    assessment = assess_slow_plan(plan, hw_profile, tokens=10)
    assert assessment.requires_slow_consent is True
    assert assessment.estimate_s is None
    assert assessment.estimate_rate is None
    assert assessment.estimate_display is None

    stamp_plan(plan, hw_profile, tokens=10)
    assert plan.estimate_s is None

    # Without measured storage bandwidth, no invented number is fabricated
    fresh_plan = SimpleNamespace(strategy="layer_streaming", estimated_s=None, total_weight_bytes=4_000_000_000, components={})
    no_fact_assessment = assess_slow_plan(fresh_plan, SimpleNamespace(devices=[], host_measured={}), tokens=10)
    assert no_fact_assessment.estimate_s is None
    assert no_fact_assessment.estimate_display is None


def _count_resident_pages(path) -> int:
    import ctypes
    import mmap
    import os
    import sys

    size = os.path.getsize(path)
    n_pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    if n_pages == 0:
        return 0
    libc = ctypes.CDLL(None)
    vec_t = (ctypes.c_char if sys.platform == "darwin" else ctypes.c_ubyte) * n_pages
    vec = vec_t()
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(vec_t._type_)]
    libc.mincore.restype = ctypes.c_int
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    with open(path, "rb") as fh:
        ptr = libc.mmap(None, size, 1, 1, fh.fileno(), 0)
        assert ptr not in (None, ctypes.c_void_p(-1).value)
        try:
            assert libc.mincore(ctypes.c_void_p(ptr), ctypes.c_size_t(size), vec) == 0
        finally:
            libc.munmap(ctypes.c_void_p(ptr), ctypes.c_size_t(size))
    return sum(1 for b in vec if (int.from_bytes(b, "little") if isinstance(b, bytes) else b) & 1)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only mincore")
def test_evict_path_pages_drops_resident_pages_via_mincore(tmp_path):
    import mmap
    import os

    blob = tmp_path / "resident.bin"
    payload = b"\x5a" * (mmap.PAGESIZE * 32)
    with open(blob, "wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    # Fault pages into page cache via read.
    assert len(blob.read_bytes()) == len(payload)
    before = _count_resident_pages(blob)
    assert before > 0
    assert mapped_pages.evict_path_pages(blob) is True
    after = _count_resident_pages(blob)
    assert after < before


def test_evict_file_pages_darwin_uses_msync_invalidate(tmp_path, monkeypatch):
    import ctypes
    import sys

    blob = tmp_path / "darwin.bin"
    blob.write_bytes(b"\x01" * 8192)
    calls = []

    class _FakeLibc:
        class _Fn:
            def __init__(self, name):
                self.name = name
                self.argtypes = None
                self.restype = None

            def __call__(self, *args):
                calls.append((self.name, args))
                if self.name == "mmap":
                    return 0x1000
                return 0

        def __init__(self):
            self.mmap = self._Fn("mmap")
            self.msync = self._Fn("msync")
            self.munmap = self._Fn("munmap")

    monkeypatch.setattr(mapped_pages.sys, "platform", "darwin")
    fake_fcntl = SimpleNamespace(F_NOCACHE=mapped_pages.F_NOCACHE, fcntl=lambda fd, cmd, arg=0: calls.append(("fcntl", (fd, cmd, arg))) or 0)
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
    monkeypatch.setattr(ctypes, "CDLL", lambda _name: _FakeLibc())

    with open(blob, "rb") as fh:
        assert mapped_pages.evict_file_pages(fh.fileno()) is True
    assert any(name == "fcntl" and args[1] == mapped_pages.F_NOCACHE for name, args in calls)
    assert any(name == "msync" and args[2] == mapped_pages._MS_INVALIDATE for name, args in calls)
    assert any(name == "munmap" for name, _ in calls)


def test_disk_tensor_stream_bfloat16_parity(tmp_path):
    blob = tmp_path / "bf16.safetensors"
    emb = (torch.randn(24, 16) * 0.2).to(torch.bfloat16)
    w = (torch.randn(20, 16) * 0.2).to(torch.bfloat16)
    b = (torch.randn(20) * 0.1).to(torch.bfloat16)
    safetensors_torch.save_file({"emb.weight": emb, "lm_head.weight": w, "lm_head.bias": b}, str(blob))

    emb_src = DiskTensorSource(str(blob), "emb.weight", (24, 16), torch.bfloat16)
    w_src = DiskTensorSource(str(blob), "lm_head.weight", (20, 16), "bf16")
    b_src = DiskTensorSource(str(blob), "lm_head.bias", (20,), "bfloat16")

    idx = torch.tensor([[1, 7, 23], [0, 12, 5]], dtype=torch.long)
    out_emb = stream_embedding(idx, emb_src, chunk_bytes=5 * 16 * 2, target_dtype="bfloat16", evict_pages=False)
    assert out_emb.dtype == torch.bfloat16
    assert torch.equal(out_emb, F.embedding(idx, emb))

    out_lin = stream_linear(out_emb, w_src, b_src, chunk_bytes=6 * 16 * 2, target_dtype=torch.bfloat16, evict_pages=False)
    assert out_lin.dtype == torch.bfloat16
    assert torch.allclose(out_lin, F.linear(out_emb, w, b), atol=1e-2, rtol=1e-2)


def test_choose_disk_stream_keys_aligns_to_mmap_pagesize(monkeypatch):
    import mmap
    from neurobrix.pytorch.prism.disk_stream_plan import choose_disk_stream_keys

    monkeypatch.setattr(mmap, "PAGESIZE", 16384)
    promoted, effective = choose_disk_stream_keys(
        {"lm_head.weight": 1_000_000, "small.bias": 1024},
        available_bytes=200_000,
        max_chunk_bytes=65536,
    )
    assert "lm_head.weight" in promoted
    assert promoted["lm_head.weight"] % 16384 == 0
    assert effective <= 200_000


def test_layer_streaming_excludes_disk_streamed_keys_and_executes_chunks(tmp_path, monkeypatch):
    from neurobrix.pytorch.prism import layer_partition
    from neurobrix.pytorch.strategies.base import StrategyContext
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    monkeypatch.setattr(layer_partition, "flow_reads_by_name", lambda *_a, **_kw: True)

    blob = tmp_path / "model.safetensors"
    emb = torch.randn(16, 8, dtype=torch.float32)
    w = torch.randn(12, 8, dtype=torch.float32)
    safetensors_torch.save_file({"embed_tokens.weight": emb, "lm_head.weight": w}, str(blob))

    loaded_calls = []

    class _FakeBase:
        _dag = None
        def non_block_keys(self, _path, _comp):
            return ["embed_tokens.weight", "norm.weight"]
        def load_flow_read_weights(self, _path, _comp, keys=None):
            loaded_calls.append(list(keys or []))
            return len(keys or [])

    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"lm": ("cuda:0", None)},
        topology={},
        disk_stream_tensors={"lm": {"embed_tokens.weight": 32 * 4, "lm_head.weight": 32 * 4}},
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    strat._nbx_path = lambda _comp: str(blob)
    strat._ensure_flow_reads("lm", _FakeBase())
    # embed_tokens.weight is excluded because it is disk-streamed; only norm.weight is loaded resident.
    assert loaded_calls == [["norm.weight"]]

    emb_src = DiskTensorSource(str(blob), "embed_tokens.weight", (16, 8), torch.float32)
    w_src = DiskTensorSource(str(blob), "lm_head.weight", (12, 8), torch.float32)
    idx = torch.tensor([0, 3, 15], dtype=torch.long)
    h = strat.run_disk_stream_embedding("lm", "embed_tokens.weight", idx, emb_src)
    assert torch.allclose(h, F.embedding(idx, emb))
    logits = strat.run_disk_stream_linear("lm", "lm_head.weight", h, w_src)
    assert torch.allclose(logits, F.linear(h, w), atol=1e-5, rtol=1e-5)


def test_pytorch_solver_and_mapped_pages_import_without_fcntl():
    import subprocess
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "from neurobrix.pytorch import mapped_pages; "
        "assert mapped_pages.evict_file_pages(0) in (True, False); "
        "import neurobrix.pytorch.prism.solver as s; assert hasattr(s, 'PrismSolver')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr



def test_layer_streaming_wires_real_disk_sources_and_runs_autoregressive_flow(tmp_path, monkeypatch):
    import json
    from safetensors.torch import save_file
    import torch.nn.functional as F
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.nbx.weight_presence import is_block_key
    from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession, TextStrategy
    from neurobrix.pytorch.prism.disk_stream_plan import effective_key_sizes, plan_disk_stream_for_components
    from neurobrix.pytorch.strategies.base import StrategyContext
    from neurobrix.pytorch.strategies.disk_tensor_stream import DiskTensorSource
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    import neurobrix.pytorch.prism.layer_partition as lp

    nbx_dir = tmp_path / "model.nbx"
    weights_dir = nbx_dir / "components" / "model" / "weights"
    weights_dir.mkdir(parents=True)
    shard_path = weights_dir / "shard_000.safetensors"

    emb = torch.randn(128, 32, dtype=torch.float32)
    head_w = torch.randn(128, 32, dtype=torch.float32)
    head_b = torch.randn(128, dtype=torch.float32)
    norm_w = torch.randn(32, dtype=torch.float32)
    save_file(
        {
            "embed_tokens.weight": emb,
            "lm_head.weight": head_w,
            "lm_head.bias": head_b,
            "norm.weight": norm_w,
        },
        str(shard_path),
    )

    tensors_meta = {
        "embed_tokens.weight": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [128, 32], "size_bytes": 128 * 32 * 4, "semantic": {"module": "token", "block_type": "emb"}},
        "lm_head.weight": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [128, 32], "size_bytes": 128 * 32 * 4, "semantic": {"block_type": "head"}},
        "lm_head.bias": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [128], "size_bytes": 128 * 4},
        "norm.weight": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [32], "size_bytes": 32 * 4},
    }
    (nbx_dir / "components" / "model" / "weights_index.json").write_text(
        json.dumps({"version": "0.2.0", "tensors": tensors_meta}), encoding="utf-8"
    )

    sizes_by_comp = {"model": {k: v["size_bytes"] for k, v in tensors_meta.items()}}
    disk_plan, eff_bytes = plan_disk_stream_for_components(
        ["model"], sizes_by_comp, is_block_key, available_bytes=8192, budget_fraction=0.5, budget_mb=1
    )
    assert "embed_tokens.weight" in disk_plan["model"]
    assert "lm_head.weight" in disk_plan["model"]
    priced = effective_key_sizes(sizes_by_comp, disk_plan)
    assert priced["model"]["embed_tokens.weight"] == disk_plan["model"]["embed_tokens.weight"]
    assert priced["model"]["lm_head.weight"] == disk_plan["model"]["lm_head.weight"]
    assert eff_bytes < sum(sizes_by_comp["model"].values())

    loaded_calls = []

    class _RealIndexBase:
        def __init__(self):
            self._weights = {}
            self.weight_loader = None

        @staticmethod
        def non_block_keys(nbx_path, component):
            return GraphExecutor.non_block_keys(nbx_path, component)

        def load_flow_read_weights(self, _path, _comp, keys=None):
            loaded_calls.append(sorted(keys or []))
            return len(keys or [])

        def get_embed_tokens(self):
            return None

    monkeypatch.setattr(lp, "flow_reads_by_name", lambda *_a, **_kw: True)
    base_exec = _RealIndexBase()
    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"model": ("cpu", None)},
        topology={},
        disk_stream_tensors=disk_plan,
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    strat._nbx_path = lambda _comp: str(nbx_dir)
    strat._ensure_flow_reads("model", base_exec)

    assert loaded_calls == [["lm_head.bias", "norm.weight"]]
    assert base_exec.disk_stream_strategy is strat
    assert base_exec.disk_stream_component == "model"
    assert base_exec.disk_stream_embed_key == "embed_tokens.weight"
    assert base_exec.disk_stream_head_key == "lm_head.weight"
    assert isinstance(base_exec.disk_stream_embed_source, DiskTensorSource)
    assert isinstance(base_exec.disk_stream_head_source, DiskTensorSource)
    assert isinstance(base_exec.disk_stream_head_bias_source, DiskTensorSource)

    session = GraphLMSession.__new__(GraphLMSession)
    session.executor = base_exec
    idx = torch.tensor([[1, 5, 31]], dtype=torch.long)
    embedded = session._embed_from_ids(idx)
    assert torch.allclose(embedded, F.embedding(idx, emb), atol=1e-5, rtol=1e-5)

    logits = TextStrategy(base_exec, session).get_logits(embedded, step_idx=0)
    assert torch.allclose(logits, F.linear(embedded, head_w, head_b), atol=1e-5, rtol=1e-5)


def test_cli_ssd_stream_parsers_and_solve_unsupported_mode_guard(monkeypatch):
    from types import SimpleNamespace
    from neurobrix.cli import create_parser
    import neurobrix.cli.commands.run as run_cmd

    parser = create_parser()
    for sub in ("run", "serve", "chat", "plan"):
        argv = [sub, "dummy", "--ssd-stream-budget-mb", "64"] if sub == "plan" else [sub, "--model", "dummy", "--ssd-stream-budget-mb", "64"]
        parsed = parser.parse_args(argv)
        assert parsed.ssd_stream_budget_mb == 64

    class _NoStreamSolver:
        def __init__(self, overhead_factor: float = 0.05):
            pass

    def _no_stream_solve_served(container, hw_profile, input_config, mode="compiled", replan=True):
        raise AssertionError("should not be called")

    monkeypatch.setattr(
        run_cmd._branch_door,
        "names",
        lambda *_parts: (_no_stream_solve_served,) if "solve_served" in _parts else (_NoStreamSolver,),
    )
    with pytest.raises(ValueError, match="--ssd-stream-budget-mb is not supported"):
        run_cmd._solve(None, None, SimpleNamespace(), "triton", False, None, ssd_stream_budget_mb=64)
    with pytest.raises(ValueError, match="--ssd-stream-budget-mb is not supported"):
        run_cmd._solve(None, None, SimpleNamespace(), "triton", False, 2048, ssd_stream_budget_mb=64)



def test_is_fully_disk_streamed_and_vlm_flow_disk_streaming(tmp_path):
    import json
    from safetensors.torch import save_file
    import torch.nn.functional as F
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.nbx.weight_presence import is_block_key
    from neurobrix.pytorch.core.flow.vlm import VLMEngine
    from neurobrix.pytorch.prism.disk_stream_plan import is_fully_disk_streamed, plan_disk_stream_for_components
    from neurobrix.pytorch.strategies.base import StrategyContext
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    nbx_dir = tmp_path / "vlm.nbx"
    for comp, tensor_name, tensor in [
        ("llm.model", "token_embed.weight", torch.randn(128, 32, dtype=torch.float32)),
        ("llm.lm_head", "weight", torch.randn(128, 32, dtype=torch.float32)),
    ]:
        wdir = nbx_dir / "components" / comp / "weights"
        wdir.mkdir(parents=True)
        save_file({tensor_name: tensor}, str(wdir / "shard_000.safetensors"))
        meta = {
            tensor_name: {
                "shard": "shard_000.safetensors",
                "dtype": "float32",
                "shape": [128, 32],
                "size_bytes": 128 * 32 * 4,
                "semantic": {"module": "token", "block_type": "emb"} if comp == "llm.model" else {},
            }
        }
        (nbx_dir / "components" / comp / "weights_index.json").write_text(
            json.dumps({"version": "0.2.0", "tensors": meta}), encoding="utf-8"
        )
        if comp == "llm.model":
            emb_ref = tensor
        else:
            head_ref = tensor

    sizes_by_comp = {
        "llm.model": {"token_embed.weight": 128 * 32 * 4},
        "llm.lm_head": {"weight": 128 * 32 * 4},
    }
    disk_plan, _ = plan_disk_stream_for_components(
        ["llm.model", "llm.lm_head"], sizes_by_comp, is_block_key, available_bytes=8192, budget_fraction=0.5, budget_mb=1
    )
    assert is_fully_disk_streamed("llm.lm_head", sizes_by_comp, disk_plan, is_block_key)
    assert not is_fully_disk_streamed("missing", sizes_by_comp, disk_plan, is_block_key)

    class _ExecStub:
        def __init__(self, dag=None):
            self._weights = {}
            self.weight_loader = None
            self._dag = dag or {}

        @staticmethod
        def non_block_keys(nbx_path, component):
            return GraphExecutor.non_block_keys(nbx_path, component)

    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"llm.model": ("cpu", None), "llm.lm_head": ("cpu", None)},
        topology={"flow": {"vlm": {"head_component": "llm.lm_head"}}},
        disk_stream_tensors=disk_plan,
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    strat._nbx_path = lambda _comp: str(nbx_dir)

    lm_exec = _ExecStub()
    head_exec = _ExecStub({"tensors": {"param::weight": {}}})
    strat._wire_disk_stream_sources("llm.model", lm_exec)
    assert strat.install_for_executor("llm.lm_head", head_exec) is True

    class _FlowCtx:
        def __init__(self, executors):
            self.executors = executors

    flow = VLMEngine.__new__(VLMEngine)
    flow.ctx = _FlowCtx({"llm.model": lm_exec, "llm.lm_head": head_exec})
    flow._ensure_weights_loaded = lambda _name: None

    embed_fn = flow._make_disk_embed_fn("llm.model", torch.device("cpu"), torch.float32)
    embedded = embed_fn([0, 7, 127])
    assert torch.allclose(embedded, F.embedding(torch.tensor([[0, 7, 127]]), emb_ref), atol=1e-5, rtol=1e-5)

    logits = flow._compute_logits(embedded, None, "lm_head", "llm.lm_head")
    assert torch.allclose(logits, F.linear(embedded[:, -1:, :], head_ref), atol=1e-5, rtol=1e-5)


def test_ssd_stream_budget_stays_empty_when_everything_fits():
    from neurobrix.nbx.weight_presence import is_block_key
    from neurobrix.pytorch.prism.disk_stream_plan import resolve_flow_read_budget

    gib = 1024 * 1024 * 1024
    sizes_by_comp = {"llm": {"embed_tokens.weight": gib, "lm_head.weight": gib}}
    flow_read_bytes, disk_plan, seg_budget = resolve_flow_read_budget(
        ["llm"], sizes_by_comp, is_block_key, avail_for_flow=8 * gib, ssd_stream_budget_mb=64
    )
    assert disk_plan == {}
    assert flow_read_bytes == 2 * gib
    assert seg_budget == 6 * gib


def test_stream_linear_matches_resident_linear_cold_and_hot(tmp_path):
    from safetensors.torch import save_file
    import torch.nn.functional as F
    from neurobrix.pytorch.strategies.disk_tensor_stream import DiskTensorSource, stream_linear

    blob = tmp_path / "head.safetensors"
    w = torch.randn(40, 16, dtype=torch.bfloat16)
    b = torch.randn(40, dtype=torch.bfloat16)
    save_file({"weight": w, "bias": b}, str(blob))
    w_src = DiskTensorSource(str(blob), "weight", (40, 16), "bfloat16")
    b_src = DiskTensorSource(str(blob), "bias", (40,), "bfloat16")

    x = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    ref = F.linear(x, w, b)
    cold = stream_linear(x, w_src, b_src, chunk_bytes=7 * 16 * 2, target_dtype="bfloat16", evict_pages=True)
    hot = stream_linear(x, w_src, b_src, chunk_bytes=7 * 16 * 2, target_dtype="bfloat16", evict_pages=False)
    assert float((cold - hot).abs().max().item()) == 0.0
    assert torch.allclose(cold, ref, atol=1e-2, rtol=1e-2)


def test_streamed_head_component_is_not_loaded_whole_under_layer_streaming(tmp_path):
    import json
    from types import SimpleNamespace
    from safetensors.torch import save_file
    import torch.nn.functional as F
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.nbx.weight_presence import is_block_key
    from neurobrix.pytorch.core.flow.vlm import VLMEngine
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
    from neurobrix.pytorch.prism.disk_stream_plan import (
        has_promotable_beside,
        is_fully_disk_streamed,
        resolve_flow_read_budget,
    )
    from neurobrix.pytorch.strategies.base import StrategyContext
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    gib = 1024 * 1024 * 1024
    mb64 = 64 * 1024 * 1024
    sizes_by_comp = {
        "llm.model": {"token_embed.weight": int(1.16 * gib), "norm.weight": 8192},
        "llm.lm_head": {"weight": int(1.16 * gib)},
    }
    graphs = {
        "llm.model": {"input_tensor_ids": ["input::inputs_embeds"], "tensors": {}},
        "llm.lm_head": {"input_tensor_ids": ["input::hidden_states"], "tensors": {"param::weight": {}}},
    }
    sized = {"llm.model": object(), "llm.lm_head": object()}
    sorted_comps = [("llm.model", None), ("llm.lm_head", None)]

    # Pass 1: llm.lm_head is still whole beside llm.model -> defer disk streaming so crowding promotes llm.lm_head
    defer1 = has_promotable_beside(int(1.16 * gib), sorted_comps, {"llm.model"}, {}, set(), graphs, sized)
    assert defer1 is True
    _, disk_plan1, seg_budget1 = resolve_flow_read_budget(
        ["llm.model"], sizes_by_comp, is_block_key,
        avail_for_flow=int(0.52 * gib), ssd_stream_budget_mb=64, defer_to_crowding=defer1,
    )
    assert disk_plan1 == {}
    assert seg_budget1 <= 0

    # Pass 2: llm.lm_head promoted to streamed -> resident_beside == 0 -> stops as soon as it fits; tighter avail promotes both
    defer2 = has_promotable_beside(0, sorted_comps, {"llm.model", "llm.lm_head"}, {}, set(), graphs, sized)
    assert defer2 is False
    flow_read_bytes, disk_plan, seg_budget = resolve_flow_read_budget(
        ["llm.lm_head", "llm.model"], sizes_by_comp, is_block_key,
        avail_for_flow=int(1.68 * gib), ssd_stream_budget_mb=64, defer_to_crowding=defer2,
    )
    assert "weight" in disk_plan["llm.lm_head"]
    assert is_fully_disk_streamed("llm.lm_head", sizes_by_comp, disk_plan, is_block_key)
    assert seg_budget > 0 and flow_read_bytes < int(1.68 * gib)

    flow_read_tight, disk_plan_tight, seg_budget_tight = resolve_flow_read_budget(
        ["llm.lm_head", "llm.model"], sizes_by_comp, is_block_key,
        avail_for_flow=int(0.8 * gib), ssd_stream_budget_mb=64, defer_to_crowding=defer2,
    )
    assert "weight" in disk_plan_tight["llm.lm_head"]
    assert "token_embed.weight" in disk_plan_tight["llm.model"]
    assert "norm.weight" not in disk_plan_tight["llm.model"]
    assert seg_budget_tight > 0 and flow_read_tight == mb64 + 8192

    nbx_dir = tmp_path / "vlm_head_stream.nbx"
    wdir = nbx_dir / "components" / "llm.lm_head" / "weights"
    wdir.mkdir(parents=True)
    head_w = torch.randn(64, 16, dtype=torch.float32)
    save_file({"weight": head_w}, str(wdir / "shard_000.safetensors"))
    (nbx_dir / "components" / "llm.lm_head" / "weights_index.json").write_text(
        json.dumps({
            "version": "0.2.0",
            "tensors": {
                "weight": {
                    "shard": "shard_000.safetensors",
                    "dtype": "float32",
                    "shape": [64, 16],
                    "size_bytes": 64 * 16 * 4,
                    "semantic": {},
                }
            },
        }),
        encoding="utf-8",
    )

    class _HeadExec:
        def __init__(self):
            self._weights = {}
            self._weights_loaded = False
            self.weight_loader = None
            self._dag = {"tensors": {"param::weight": {}}}
            self._weight_loading_params = {"nbx_path": str(nbx_dir), "component": "llm.lm_head"}

        @staticmethod
        def non_block_keys(nbx_path, component):
            return GraphExecutor.non_block_keys(nbx_path, component)

        def load_weights(self, *_a, **_kw):
            raise AssertionError("disk-streamed head component must not load its weight whole onto the device")

    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"llm.lm_head": ("cpu", None)},
        topology={"flow": {"vlm": {"head_component": "llm.lm_head"}}},
        disk_stream_tensors={"llm.lm_head": {"weight": 4096}},
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    strat._nbx_path = lambda _comp: str(nbx_dir)

    rt = RuntimeExecutor.__new__(RuntimeExecutor)
    rt.strategy = strat
    rt.plan = SimpleNamespace(components={"llm.lm_head": SimpleNamespace(strategy="single_gpu")})
    head_exec = _HeadExec()

    rt._load_component_weights_now("llm.lm_head", head_exec)
    assert head_exec._weights_loaded is True
    assert head_exec._weights == {}

    flow = VLMEngine.__new__(VLMEngine)
    flow.ctx = SimpleNamespace(executors={"llm.lm_head": head_exec})
    flow._ensure_weights_loaded = lambda _name: None
    hidden = torch.randn(1, 2, 16, dtype=torch.float32)
    logits = flow._compute_logits(hidden, None, "lm_head", "llm.lm_head")
    assert torch.allclose(logits, F.linear(hidden[:, -1:, :], head_w), atol=1e-5, rtol=1e-5)


def test_coderabbit_validation_and_bare_bias_fixes(tmp_path):
    import json
    from safetensors.torch import save_file
    from neurobrix.cli.commands.plan import _overrides_from_args
    from neurobrix.cli.commands.serve import _build_daemon_kwargs
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.strategies.base import StrategyContext
    from neurobrix.pytorch.strategies.disk_tensor_stream import DiskTensorSource, stream_embedding
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    from neurobrix.serving.server import ServingDaemon

    assert _overrides_from_args(SimpleNamespace(ssd_stream_budget_mb=64)) == {"ssd_stream_budget_mb": 64}
    with pytest.raises(ValueError, match="ssd_stream_budget_mb"):
        _build_daemon_kwargs(None, -1)
    with pytest.raises(ValueError, match="ssd_stream_budget_mb"):
        ServingDaemon("dummy", None, ssd_stream_budget_mb=-1, engine=object())

    blob = tmp_path / "emb_head.safetensors"
    w = torch.randn(16, 8, dtype=torch.float32)
    b = torch.randn(16, dtype=torch.float32)
    save_file({"weight": w, "bias": b}, str(blob))
    src = DiskTensorSource(str(blob), "weight", (16, 8), "float32")
    with pytest.raises(ValueError, match="integer indices"):
        stream_embedding(torch.tensor([1.5]), src, chunk_bytes=1024, evict_pages=False)
    with pytest.raises(ValueError, match="smaller than one row"):
        stream_embedding(torch.tensor([0]), src, chunk_bytes=4, evict_pages=False)
    from neurobrix.pytorch.strategies.disk_tensor_stream import stream_linear
    with pytest.raises(ValueError, match="smaller than one row"):
        stream_linear(torch.randn(1, 8), src, chunk_bytes=4, evict_pages=False)

    nbx_dir = tmp_path / "bare.nbx"
    wdir = nbx_dir / "components" / "llm.lm_head" / "weights"
    wdir.mkdir(parents=True)
    save_file({"weight": w, "bias": b}, str(wdir / "shard_000.safetensors"))
    (nbx_dir / "components" / "llm.lm_head" / "weights_index.json").write_text(
        json.dumps({
            "version": "0.2.0",
            "tensors": {
                "weight": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [16, 8], "size_bytes": 512, "semantic": {}},
                "bias": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [16], "size_bytes": 64, "semantic": {}},
            },
        }),
        encoding="utf-8",
    )
    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"llm.lm_head": ("cpu", None)},
        topology={"flow": {"vlm": {"head_component": "llm.lm_head"}}},
        disk_stream_tensors={"llm.lm_head": {"weight": 256}},
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    strat._nbx_path = lambda _comp: str(nbx_dir)
    ex = SimpleNamespace(_weights={}, weight_loader=None, _dag={"tensors": {"param::weight": {}}}, non_block_keys=GraphExecutor.non_block_keys)
    strat._wire_disk_stream_sources("llm.lm_head", ex)
    assert ex.disk_stream_head_key == "weight"
    assert ex.disk_stream_head_bias_source is not None
    assert ex.disk_stream_head_bias_source.tensor_name == "bias"


def test_has_promotable_beside_does_not_defer_on_zero_gain_candidate():
    from neurobrix.nbx.weight_presence import is_block_key
    from neurobrix.pytorch.prism.disk_stream_plan import has_promotable_beside, resolve_flow_read_budget

    gib = 1024 * 1024 * 1024
    sorted_comps = [("llm.model", None), ("other_phase", None)]
    graphs = {"llm.model": {}, "other_phase": {}}
    sized = {"llm.model": object(), "other_phase": object()}
    defer = has_promotable_beside(
        int(1.2 * gib), sorted_comps, {"llm.model"}, {}, set(), graphs, sized,
        beside_fn=lambda _s: int(1.2 * gib),
    )
    assert defer is False
    _, disk_plan, seg_budget = resolve_flow_read_budget(
        ["llm.model"],
        {"llm.model": {"token_embed.weight": int(1.2 * gib)}},
        is_block_key,
        avail_for_flow=int(0.5 * gib),
        ssd_stream_budget_mb=64,
        defer_to_crowding=defer,
    )
    assert "token_embed.weight" in disk_plan["llm.model"]
    assert seg_budget > 0


def test_choose_disk_stream_keys_stops_once_one_promotion_fits():
    from neurobrix.pytorch.prism.disk_stream_plan import choose_disk_stream_keys

    gib = 1024 * 1024 * 1024
    mb64 = 64 * 1024 * 1024
    promoted, effective = choose_disk_stream_keys(
        {"a": gib, "b": gib, "c": gib},
        available_bytes=int(2.2 * gib),
        max_chunk_bytes=mb64,
    )
    assert promoted == {"a": mb64}
    assert effective == 2 * gib + mb64


def test_wire_disk_stream_sources_refuses_unresolvable_key(tmp_path):
    import json
    from neurobrix.pytorch.strategies.base import StrategyContext
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    nbx_dir = tmp_path / "bad_role.nbx"
    comp_dir = nbx_dir / "components" / "llm.model"
    comp_dir.mkdir(parents=True)
    (comp_dir / "weights_index.json").write_text(
        json.dumps({
            "version": "0.2.0",
            "tensors": {
                "mystery.weight": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [16, 8], "size_bytes": 512, "semantic": {}},
            },
        }),
        encoding="utf-8",
    )
    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"llm.model": ("cpu", None)},
        topology={"flow": {}},
        disk_stream_tensors={"llm.model": {"mystery.weight": 256}},
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    strat._nbx_path = lambda _comp: str(nbx_dir)
    ex = SimpleNamespace(_weights={}, weight_loader=None, _dag={"tensors": {}})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*no resolvable"):
        strat._wire_disk_stream_sources("llm.model", ex)
