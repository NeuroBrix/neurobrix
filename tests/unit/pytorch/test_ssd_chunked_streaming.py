"""CPU unit tests for PyTorch disk-backed chunked streaming, page-cache eviction, and slow_plan estimates."""
from __future__ import annotations

import mmap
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
from neurobrix.pytorch.mapped_pages import ShardMaps, read_mapped_tensor  # noqa: E402
from neurobrix.pytorch.strategies.disk_tensor_stream import (  # noqa: E402
    execute_disk_stream_tensors,
    stream_embedding_rows,
    stream_linear_chunks,
)


def _payload_offsets(path) -> dict:
    """`{key: absolute byte offset of its data}` read from a safetensors file's header."""
    from neurobrix.nbx.weight_presence import read_safetensors_header
    header, data_start = read_safetensors_header(str(path))
    return {k: data_start + int(v["data_offsets"][0]) for k, v in header.items() if k != "__metadata__"}


def _spied_maps(monkeypatch):
    """`ShardMaps(no_cache=True)` whose `give_back` calls and page-cache evictions are recorded."""
    maps = ShardMaps(no_cache=True)
    give_back_calls, evicted = [], []
    orig_give_back = maps.give_back
    monkeypatch.setattr(maps, "give_back", lambda view, **kw: give_back_calls.append(view) or orig_give_back(view, **kw))
    orig_evict = mapped_pages.evict_path_pages
    monkeypatch.setattr(mapped_pages, "evict_path_pages",
                        lambda path, offset=0, length=0: evicted.append((str(path), offset, length))
                        or orig_evict(path, offset, length))
    return maps, give_back_calls, evicted


def test_read_mapped_tensor_f32_and_bf16_give_back_per_slice(tmp_path, monkeypatch):
    shard = tmp_path / "model.safetensors"
    f32 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    bf16 = torch.ones(2, 4, dtype=torch.bfloat16)
    safetensors_torch.save_file({"f32": f32, "bf16": bf16}, str(shard))
    offsets = _payload_offsets(shard)
    maps, give_back_calls, evicted = _spied_maps(monkeypatch)

    got_f32 = read_mapped_tensor(maps, str(shard), offsets["f32"], (3, 4), "F32", device="cpu")
    assert torch.equal(got_f32, f32)
    got_bf16 = read_mapped_tensor(maps, str(shard), offsets["bf16"], (2, 4), "BF16", device="cpu")
    assert got_bf16.dtype == torch.bfloat16
    assert torch.equal(got_bf16, bf16)
    assert len(give_back_calls) == 2
    # no_cache: the whole shard once when it is mapped, then each given-back span's own pages
    assert evicted[0] == (str(shard), 0, 0)
    assert [e[1:] for e in evicted[1:]] == [
        (
            o - o % mmap.PAGESIZE,
            ((o + n + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE - (o - o % mmap.PAGESIZE),
        )
        for o, n in ((offsets["f32"], f32.nbytes), (offsets["bf16"], bf16.nbytes))
    ]
    # a copy, never a view of the mapping: the pages given back are not read again
    got_f32.add_(1.0)
    assert torch.equal(read_mapped_tensor(maps, str(shard), offsets["f32"], (3, 4), "F32", device="cpu"), f32)
    with pytest.raises(ValueError, match="Unsupported safetensors dtype"):
        read_mapped_tensor(maps, str(shard), offsets["f32"], (3, 4), "U16", device="cpu")


def test_stream_embedding_and_linear_use_torch_ops_and_chunk_bytes(tmp_path, monkeypatch):
    shard = tmp_path / "model.safetensors"
    emb = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    head = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    safetensors_torch.save_file({"token_embed.weight": emb, "lm_head.weight": head}, str(shard))
    offsets = _payload_offsets(shard)
    maps, give_back_calls, _ = _spied_maps(monkeypatch)

    read_shapes = []
    orig_read = read_mapped_tensor

    def spy_read(*args, **kwargs):
        read_shapes.append(tuple(args[3]))
        return orig_read(*args, **kwargs)

    import neurobrix.pytorch.strategies.disk_tensor_stream as dts
    monkeypatch.setattr(dts, "read_mapped_tensor", spy_read)
    ops_called = []
    for name in ("matmul", "transpose", "cat"):
        orig = getattr(torch, name)
        monkeypatch.setattr(dts.torch, name, lambda *a, _n=name, _o=orig, **kw: ops_called.append(_n) or _o(*a, **kw))

    gathered = stream_embedding_rows(
        maps, str(shard), offsets["token_embed.weight"], [3, 1], 5, 4, "F32", device="cpu"
    )
    assert torch.equal(gathered, emb[[3, 1]])
    assert read_shapes == [(1, 4), (1, 4)]
    with pytest.raises(IndexError, match="out of range"):
        stream_embedding_rows(maps, str(shard), offsets["token_embed.weight"], [5], 5, 4, "F32", device="cpu")

    ops_called.clear()
    read_shapes.clear()
    hidden = torch.ones(2, 4, dtype=torch.float32)
    # 32 bytes = 2 rows per chunk -> 3 chunks for 6 rows -> 3 matmul calls + 1 cat call
    logits = stream_linear_chunks(
        maps, str(shard), offsets["lm_head.weight"], hidden, 6, 4, "F32", chunk_bytes=32
    )
    assert torch.equal(logits, hidden @ head.T)
    assert ops_called.count("matmul") == 3
    assert ops_called.count("transpose") == 3
    assert "cat" not in ops_called
    assert read_shapes == [(2, 4), (2, 4), (2, 4)]
    assert len(give_back_calls) == 2 + 3

    # an uneven last chunk: 48 bytes = 3 rows per chunk over 5 rows -> 3 + 2
    read_shapes.clear()
    five = stream_linear_chunks(maps, str(shard), offsets["lm_head.weight"], hidden, 5, 4, "F32", chunk_bytes=48)
    assert torch.equal(five, hidden @ head[:5].T)
    assert read_shapes == [(3, 4), (2, 4)]

    res = execute_disk_stream_tensors(
        maps,
        {
            "lm_head.weight": {
                "kind": "lm_head",
                "weight_key": "lm_head.weight",
                "shard_path": str(shard),
                "base_offset": offsets["lm_head.weight"],
                "shape": [6, 4],
                "sf_dtype": "F32",
                "chunk_bytes": 32,
            },
            "token_embed.weight": {
                "kind": "embed",
                "weight_key": "token_embed.weight",
                "shard_path": str(shard),
                "base_offset": offsets["token_embed.weight"],
                "shape": [5, 4],
                "sf_dtype": "F32",
                "chunk_bytes": 32,
            },
        },
        {"input": hidden, "token_ids": [4, 0]},
        device="cpu",
    )
    assert torch.equal(res["lm_head.weight"], logits)
    assert torch.equal(res["token_embed.weight"], emb[[4, 0]])
    assert execute_disk_stream_tensors(maps, {}, {}, device="cpu") == {}
    with pytest.raises(ValueError, match="Unsupported disk_stream_tensors kind"):
        execute_disk_stream_tensors(maps, [{"kind": "conv", "weight_key": "w", "shape": [1, 1], "sf_dtype": "F32"}],
                                    {}, device="cpu")


def test_read_mapped_tensor_transfers_to_named_device_and_gives_back(tmp_path, monkeypatch):
    shard = tmp_path / "model.safetensors"
    w = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    safetensors_torch.save_file({"w": w}, str(shard))
    offsets = _payload_offsets(shard)
    maps, give_back_calls, _ = _spied_maps(monkeypatch)

    # the meta device stands for any named device a card-less run cannot reach
    out = read_mapped_tensor(maps, str(shard), offsets["w"], (2, 4), "F32", device="meta")
    assert out.device.type == "meta" and tuple(out.shape) == (2, 4) and out.dtype == torch.float32
    assert len(give_back_calls) == 1
    hidden = torch.ones(1, 4, dtype=torch.float32, device="meta")
    proj = stream_linear_chunks(maps, str(shard), offsets["w"], hidden, 2, 4, "F32", chunk_bytes=16)
    assert proj.device.type == "meta" and tuple(proj.shape) == (1, 2)


def test_disk_stream_guards_unaligned_row_budget(tmp_path):
    shard = tmp_path / "m.safetensors"
    safetensors_torch.save_file({"w": torch.arange(8, dtype=torch.float32).reshape(2, 4)}, str(shard))
    offsets = _payload_offsets(shard)
    maps = ShardMaps(no_cache=True)

    hidden = torch.ones(1, 4, dtype=torch.float32)
    with pytest.raises(ValueError, match="smaller than one weight row"):
        stream_linear_chunks(maps, str(shard), offsets["w"], hidden, 2, 4, "F32", chunk_bytes=8)
    with pytest.raises(ValueError, match="chunk_bytes must be > 0"):
        stream_linear_chunks(maps, str(shard), offsets["w"], hidden, 2, 4, "F32", chunk_bytes=0)
    with pytest.raises(ValueError, match="Unsupported disk tensor stream dtype"):
        stream_linear_chunks(maps, str(shard), offsets["w"], hidden, 2, 4, "U16", chunk_bytes=16)


def test_disk_stream_applies_resident_compute_dtype_rule(tmp_path):
    # BF16 bytes (1.5, 2.0, 3.0, 4.0) held at the compute dtype the compiled loader gives them (`compiled_weight_dtype`)
    shard = tmp_path / "model.safetensors"
    stored = torch.tensor([[1.5, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    safetensors_torch.save_file({"token_embed.weight": stored}, str(shard))
    offsets = _payload_offsets(shard)
    maps = ShardMaps(no_cache=True)

    kept = stream_embedding_rows(maps, str(shard), offsets["token_embed.weight"], [0, 1], 2, 2, "BF16", device="cpu")
    assert kept.dtype == torch.bfloat16
    out = stream_embedding_rows(
        maps, str(shard), offsets["token_embed.weight"], [0, 1], 2, 2, "BF16",
        device="cpu", compute_dtype="float16",
    )
    assert out.dtype == torch.float16
    assert torch.equal(out, torch.tensor([[1.5, 2.0], [3.0, 4.0]], dtype=torch.float16))
    assert stream_embedding_rows(maps, str(shard), offsets["token_embed.weight"], [], 2, 2, "BF16",
                                 device="cpu", compute_dtype=torch.float32).dtype == torch.float32

    hidden = torch.tensor([[1.0, 1.0]], dtype=torch.float16)
    proj = stream_linear_chunks(
        maps, str(shard), offsets["token_embed.weight"], hidden, 2, 2, "BF16",
        chunk_bytes=4096, compute_dtype="float16",
    )
    assert proj.dtype == torch.float16
    assert torch.equal(proj, torch.tensor([[3.5, 7.0]], dtype=torch.float16))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only page eviction")
def test_page_cache_eviction_helpers(tmp_path):
    blob = tmp_path / "weights.safetensors"
    safetensors_torch.save_file({"w": torch.ones(16, 8, dtype=torch.float32)}, str(blob))

    with open(blob, "rb") as handle:
        assert mapped_pages.evict_file_pages(handle.fileno()) is True
    assert mapped_pages.evict_path_pages(blob) is True
    assert mapped_pages.evict_path_pages(tmp_path / "missing.safetensors") is False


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

    offsets = _payload_offsets(blob)
    specs = {"embed_tokens.weight": {"kind": "embed", "weight_key": "embed_tokens.weight", "chunk_bytes": 32 * 4,
                                     "shard_path": str(blob), "base_offset": offsets["embed_tokens.weight"],
                                     "shape": [16, 8], "sf_dtype": "F32"}}
    idx = torch.tensor([0, 3, 15], dtype=torch.long)
    h = strat.run_disk_stream_embed(specs, idx, device="cpu")
    assert torch.equal(h, F.embedding(idx, emb))
    idx2 = torch.tensor([[1, 2], [15, 0]], dtype=torch.long)
    assert torch.equal(strat.run_disk_stream_embed(specs, idx2, device="cpu"), F.embedding(idx2, emb))
    assert torch.equal(strat.run_disk_stream_embed(specs, [4, 9], device="cpu"), emb[[4, 9]])
    with pytest.raises(ValueError, match="integer ids"):
        strat.run_disk_stream_embed(specs, torch.tensor([1.5]), device="cpu")
    assert strat.run_disk_stream_embed({}, idx, device="cpu") is None

    # the streamed table's handle (the shared steps' `_get_embed_weight`): its rows, and the tied logits over it
    ref = strat.make_disk_stream_embed_ref(specs, device="cpu", compute_dtype=torch.float32)
    assert ref.dtype == torch.float32
    assert torch.equal(ref.stream_ids([2, 7]), emb[[2, 7]].reshape(1, 2, 8))
    hidden = torch.randn(1, 2, 8, dtype=torch.float32)
    assert torch.allclose(ref.stream_logits(hidden), hidden @ emb.T, atol=1e-5, rtol=1e-5)


def test_pytorch_solver_and_mapped_pages_import_without_fcntl():
    import subprocess
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "from neurobrix.pytorch import mapped_pages; "
        "import neurobrix.pytorch.prism.solver as s; assert hasattr(s, 'PrismSolver'); "
        "sys.platform = 'win32'; "       # the system that has no fcntl
        "assert mapped_pages.evict_file_pages(0) in (True, False)"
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
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    import neurobrix.pytorch.prism.layer_partition as lp

    nbx_dir = tmp_path / "model.nbx"
    weights_dir = nbx_dir / "components" / "model" / "weights"
    weights_dir.mkdir(parents=True)
    shard_path = weights_dir / "shard_000.safetensors"

    import mmap
    page = mmap.PAGESIZE                  # a chunk is a whole number of pages: 4 KiB on x86, 16 KiB on Apple silicon
    vocab = 4 * page // (32 * 4)          # a table and a head of four pages each
    emb = torch.randn(vocab, 32, dtype=torch.float32)
    head_w = torch.randn(vocab, 32, dtype=torch.float32)
    head_b = torch.randn(vocab, dtype=torch.float32)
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
        "embed_tokens.weight": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [vocab, 32], "size_bytes": vocab * 32 * 4, "semantic": {"module": "token", "block_type": "emb"}},
        "lm_head.weight": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [vocab, 32], "size_bytes": vocab * 32 * 4, "semantic": {"block_type": "head"}},
        "lm_head.bias": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [vocab], "size_bytes": vocab * 4},
        "norm.weight": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [32], "size_bytes": 32 * 4},
    }
    (nbx_dir / "components" / "model" / "weights_index.json").write_text(
        json.dumps({"version": "0.2.0", "tensors": tensors_meta}), encoding="utf-8"
    )

    sizes_by_comp = {"model": {k: v["size_bytes"] for k, v in tensors_meta.items()}}
    disk_plan, eff_bytes = plan_disk_stream_for_components(
        ["model"], sizes_by_comp, is_block_key, available_bytes=2 * page, budget_fraction=0.5, budget_mb=1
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
    offsets = _payload_offsets(shard_path)
    chunk = disk_plan["model"]
    assert base_exec.disk_stream_specs == {
        "embed_tokens.weight": {
            "kind": "embed", "weight_key": "embed_tokens.weight", "chunk_bytes": chunk["embed_tokens.weight"],
            "shard_path": str(shard_path), "base_offset": offsets["embed_tokens.weight"], "shape": [vocab, 32],
            "sf_dtype": "F32"},
        "lm_head.weight": {
            "kind": "lm_head", "weight_key": "lm_head.weight", "chunk_bytes": chunk["lm_head.weight"],
            "shard_path": str(shard_path), "base_offset": offsets["lm_head.weight"], "shape": [vocab, 32],
            "sf_dtype": "F32",
            "bias": {"kind": "bias", "weight_key": "lm_head.bias", "chunk_bytes": 0, "shard_path": str(shard_path),
                     "base_offset": offsets["lm_head.bias"], "shape": [vocab], "sf_dtype": "F32"}},
    }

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
    import mmap
    from safetensors.torch import save_file
    import torch.nn.functional as F
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.nbx.weight_presence import is_block_key
    from neurobrix.pytorch.core.flow.vlm import VLMEngine
    from neurobrix.pytorch.prism.disk_stream_plan import is_fully_disk_streamed, plan_disk_stream_for_components
    from neurobrix.pytorch.strategies.base import StrategyContext
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    page = mmap.PAGESIZE
    vocab = 4 * page // (32 * 4)          # a table and a head of four pages each
    nbx_dir = tmp_path / "vlm.nbx"
    for comp, tensor_name, tensor in [
        ("llm.model", "token_embed.weight", torch.randn(vocab, 32, dtype=torch.float32)),
        ("llm.lm_head", "weight", torch.randn(vocab, 32, dtype=torch.float32)),
    ]:
        wdir = nbx_dir / "components" / comp / "weights"
        wdir.mkdir(parents=True)
        save_file({tensor_name: tensor}, str(wdir / "shard_000.safetensors"))
        meta = {
            tensor_name: {
                "shard": "shard_000.safetensors",
                "dtype": "float32",
                "shape": [vocab, 32],
                "size_bytes": vocab * 32 * 4,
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
        "llm.model": {"token_embed.weight": vocab * 32 * 4},
        "llm.lm_head": {"weight": vocab * 32 * 4},
    }
    disk_plan, _ = plan_disk_stream_for_components(
        ["llm.model", "llm.lm_head"], sizes_by_comp, is_block_key, available_bytes=2 * page, budget_fraction=0.5, budget_mb=1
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

    flow = VLMEngine.__new__(VLMEngine)
    flow.ctx = SimpleNamespace(executors={"llm.model": lm_exec, "llm.lm_head": head_exec},
                               pkg=SimpleNamespace(defaults={}))
    flow._ensure_weights_loaded = lambda _name: None

    # the shared step hands the streamed table's handle, as on the Triton branch
    embed_weight = flow._get_embed_weight("llm.model")
    assert hasattr(embed_weight, "stream_ids") and hasattr(embed_weight, "stream_logits")
    embed_fn = flow._embed_fn("llm.model", embed_weight, torch.device("cpu"), torch.float32)
    embedded = embed_fn([0, 7, 127])
    assert torch.allclose(embedded, F.embedding(torch.tensor([[0, 7, 127]]), emb_ref), atol=1e-5, rtol=1e-5)
    with pytest.raises(RuntimeError, match="requires embed_tokens weight"):
        flow._embed_fn("llm.model", None, torch.device("cpu"), torch.float32)

    logits = flow._compute_logits(embedded, embed_weight, "lm_head", "llm.lm_head")
    assert torch.allclose(logits, F.linear(embedded[:, -1:, :], head_ref), atol=1e-5, rtol=1e-5)
    tied = flow._compute_logits(embedded, embed_weight, "embed_weight_tied", None)
    assert tied.shape == (1, 1, vocab)
    assert torch.allclose(tied, F.linear(embedded[:, -1:, :], emb_ref), atol=1e-5, rtol=1e-5)

    from neurobrix.pytorch.core.flow.audio_llm import AudioLLMEngine
    audio = AudioLLMEngine.__new__(AudioLLMEngine)
    audio.ctx = flow.ctx
    assert torch.allclose(audio._compute_logits(embedded, embed_weight, "embed_weight_tied"), tied)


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


def test_disk_stream_validation_and_bare_bias_fixes(tmp_path):
    import json
    from safetensors.torch import save_file
    from neurobrix.cli.commands.plan import _overrides_from_args
    from neurobrix.cli.commands.serve import _build_daemon_kwargs
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.strategies.base import StrategyContext
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    from neurobrix.serving.server import ServingDaemon

    assert _overrides_from_args(SimpleNamespace(ssd_stream_budget_mb=64)) == {"ssd_stream_budget_mb": 64}
    with pytest.raises(ValueError, match="ssd_stream_budget_mb"):
        _build_daemon_kwargs(None, -1)
    with pytest.raises(ValueError, match="ssd_stream_budget_mb"):
        ServingDaemon("dummy", None, ssd_stream_budget_mb=-1, engine=object())

    w = torch.randn(16, 8, dtype=torch.float32)
    b = torch.randn(16, dtype=torch.float32)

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
    assert sorted(ex.disk_stream_specs) == ["weight"]
    assert ex.disk_stream_specs["weight"]["bias"]["weight_key"] == "bias"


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


def test_disk_stream_non_integer_ids_rejected_and_linear_chunks_preallocates_output(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file
    from neurobrix.pytorch.mapped_pages import ShardMaps
    from neurobrix.pytorch.strategies.disk_tensor_stream import stream_embedding_rows, stream_linear_chunks

    shard = tmp_path / "w.safetensors"
    w = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    save_file({"w": w}, str(shard))
    off = _payload_offsets(shard)["w"]
    maps = ShardMaps(no_cache=True)
    with pytest.raises(TypeError):
        stream_embedding_rows(maps, str(shard), off, [1.5], 5, 4, "F32", device="cpu")
    with pytest.raises(TypeError):
        stream_embedding_rows(maps, str(shard), off, [True], 5, 4, "F32", device="cpu")

    # Pre-allocated output buffer: zero torch.cat calls during multi-chunk projection
    cat_calls = []
    orig_cat = torch.cat
    monkeypatch.setattr(torch, "cat", lambda *a, **k: (cat_calls.append(1), orig_cat(*a, **k))[1])
    h = torch.ones((1, 2, 4), dtype=torch.float32)
    out = stream_linear_chunks(maps, str(shard), off, h, 5, 4, "F32", chunk_bytes=32, compute_dtype="float32")
    assert not cat_calls and torch.allclose(out, torch.matmul(h, w.T))


def test_gather_rows_empty_and_non_integer_ids_guards(tmp_path):
    from neurobrix.pytorch.core.flow.table_gather import gather_rows
    from neurobrix.pytorch.mapped_pages import ShardMaps
    from neurobrix.pytorch.strategies.disk_tensor_stream import stream_embedding_rows

    shard = tmp_path / "emb.bin"
    arr = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    shard.write_bytes(arr.numpy().tobytes())
    maps = ShardMaps(no_cache=False)

    class _Ref:
        def stream_ids(self, ids):
            return stream_embedding_rows(maps, str(shard), 0, ids, 3, 4, "F32", device="cpu")

    ref = _Ref()
    # Empty 1D and 2D lists must succeed with 0 rows (not fail as float32)
    empty_1d = gather_rows(ref, [], device="cpu")
    assert tuple(empty_1d.shape) == (0, 4)
    empty_2d = gather_rows(ref, [[]], device="cpu")
    assert tuple(empty_2d.shape) == (1, 0, 4)

    # Float and bool ids must raise TypeError (kills G2)
    with pytest.raises(TypeError):
        gather_rows(ref, [0.5], device="cpu")
    with pytest.raises(TypeError):
        gather_rows(ref, [True], device="cpu")
    with pytest.raises(TypeError):
        gather_rows(ref, torch.tensor([0.5]), device="cpu")


def test_read_mapped_tensor_clears_span_entry(tmp_path):
    from neurobrix.pytorch.mapped_pages import ShardMaps, read_mapped_tensor

    shard = tmp_path / "w.bin"
    shard.write_bytes(torch.ones((2, 4), dtype=torch.float32).numpy().tobytes())
    maps = ShardMaps(no_cache=False)
    out = read_mapped_tensor(maps, str(shard), 0, (2, 4), "F32", device="cpu")
    assert tuple(out.shape) == (2, 4)
    # Kills G4: one-shot span entry must be popped after read_mapped_tensor
    assert len(maps._spans) == 0


def test_stream_linear_chunks_prices_cast_copy_and_refuses_bad_bias_and_unsupported_platform(tmp_path, monkeypatch):
    from neurobrix.pytorch.mapped_pages import ShardMaps
    from neurobrix.pytorch.strategies import disk_tensor_stream as dts
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    # Kills G5: when compute_dtype (fp32, 4B) differs from stored (fp16, 2B), eff_row_bytes = cols * (2 + 4)
    # so chunk_bytes = 24B over cols=4 -> row_bytes=8B (3 rows) vs eff_row_bytes=24B (1 row per chunk)
    shard = tmp_path / "lin.bin"
    w = torch.ones((4, 4), dtype=torch.float16)
    shard.write_bytes(w.numpy().tobytes())
    maps = ShardMaps(no_cache=False)
    read_shapes = []
    orig_read = dts.read_mapped_tensor

    def _spy_read(sm, sp, off, shape, sf_dtype, *, device):
        read_shapes.append(tuple(shape))
        return orig_read(sm, sp, off, shape, sf_dtype, device=device)

    monkeypatch.setattr(dts, "read_mapped_tensor", _spy_read)
    h = torch.ones((1, 4), dtype=torch.float32)
    out = dts.stream_linear_chunks(
        maps, str(shard), 0, h, 4, 4, "F16", chunk_bytes=24, compute_dtype=torch.float32
    )
    assert tuple(out.shape) == (1, 4)
    assert read_shapes == [(1, 4)] * 4, f"expected 4 single-row chunks under cast pricing, got {read_shapes}"
    assert torch.allclose(out, torch.full((1, 4), 4.0))
    with pytest.raises(ValueError, match="smaller than one weight row"):
        dts.stream_linear_chunks(maps, str(shard), 0, h, 4, 4, "F16", chunk_bytes=16, compute_dtype=torch.float32)

    # Kills G3: _wire_disk_stream_sources refuses bias shape != [out_features]
    import json
    from safetensors.torch import save_file
    nbx_dir = tmp_path / "bad_bias.nbx"
    wdir = nbx_dir / "components" / "lm" / "weights"
    wdir.mkdir(parents=True)
    sp_bad = wdir / "shard_000.safetensors"
    save_file({"lm_head.weight": torch.ones(4, 4, dtype=torch.float32), "lm_head.bias": torch.ones(3, dtype=torch.float32)}, str(sp_bad))
    (nbx_dir / "components" / "lm" / "weights_index.json").write_text(
        json.dumps({"version": "0.2.0", "tensors": {
            "lm_head.weight": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [4, 4], "semantic": {"block_type": "head"}},
            "lm_head.bias": {"shard": "shard_000.safetensors", "dtype": "float32", "shape": [3]},
        }}),
        encoding="utf-8",
    )
    strat = object.__new__(LayerStreamingStrategy)
    strat._wired_disk_specs = {}
    strat._disk_shard_maps = None
    strat._nbx_path = lambda _c: str(nbx_dir)
    strat.context = SimpleNamespace(
        disk_stream_tensors={"lm": {"lm_head.weight": 1024}},
        nbx_path=str(nbx_dir),
        topology={},
    )
    exec_stub = SimpleNamespace(_dag={"tensors": {}}, disk_stream_specs={})
    with pytest.raises(ValueError, match="bias"):
        strat._wire_disk_stream_sources("lm", exec_stub)

    # Unsupported platform refusal test
    monkeypatch.setattr(dts, "disk_stream_supported", lambda: False)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        strat.get_disk_shard_maps()


def test_pytorch_wire_guards_extent_gate_and_embed_batching(tmp_path, monkeypatch):
    import json
    from safetensors.torch import save_file
    from neurobrix.pytorch.mapped_pages import ShardMaps
    from neurobrix.pytorch.strategies import disk_tensor_stream as dts
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    # Setup valid container with embed_tokens [4, 4] F16
    nbx_dir = tmp_path / "ok.nbx"
    wdir = nbx_dir / "components" / "lm" / "weights"
    wdir.mkdir(parents=True)
    sp = wdir / "shard_000.safetensors"
    emb = torch.arange(16, dtype=torch.float16).reshape(4, 4)
    save_file({"embed_tokens.weight": emb}, str(sp))
    (nbx_dir / "components" / "lm" / "weights_index.json").write_text(
        json.dumps({"version": "0.2.0", "tensors": {
            "embed_tokens.weight": {"shard": "shard_000.safetensors", "dtype": "float16", "shape": [4, 4], "semantic": {"block_type": "emb"}},
        }}),
        encoding="utf-8",
    )
    strat = object.__new__(LayerStreamingStrategy)
    strat._wired_disk_specs = {}
    strat._disk_shard_maps = ShardMaps(no_cache=False)
    strat._nbx_path = lambda _c: str(nbx_dir)
    strat.context = SimpleNamespace(
        disk_stream_tensors={"lm": {"embed_tokens.weight": 16}},
        nbx_path=str(nbx_dir),
        topology={},
    )
    exec_stub = SimpleNamespace(_dag={"tensors": {}}, disk_stream_specs={})

    # Kills G7: _wire_disk_stream_sources itself refuses when disk_stream_supported() is False
    monkeypatch.setattr(dts, "disk_stream_supported", lambda: False)
    with pytest.raises(RuntimeError, match="MADV_DONTNEED"):
        strat._wire_disk_stream_sources("lm", exec_stub)
    monkeypatch.setattr(dts, "disk_stream_supported", lambda: True)

    # Wire succeeds when supported
    strat._wire_disk_stream_sources("lm", exec_stub)
    specs = exec_stub.disk_stream_specs

    # Kills G8: run_disk_stream_embed batches ids under chunk_bytes with real stored/target itemsize
    # F16 -> F32: row_b = 4 * (2 + 4) = 24B, chunk_bytes = 24 -> 1 row per batch -> 4 calls
    specs["embed_tokens.weight"]["chunk_bytes"] = 24
    emb_calls = []
    orig_emb = dts.stream_embedding_rows

    def _spy_emb(sm, sp_path, off, ids, rows, cols, sf_dtype, *, device, compute_dtype=None):
        emb_calls.append(list(ids))
        return orig_emb(sm, sp_path, off, ids, rows, cols, sf_dtype, device=device, compute_dtype=compute_dtype)

    monkeypatch.setattr(dts, "stream_embedding_rows", _spy_emb)
    out = strat.run_disk_stream_embed(specs, [3, 1, 2, 0], device="cpu", compute_dtype=torch.float32)
    assert len(emb_calls) == 4, f"expected 4 cast-priced batches, got {emb_calls}"
    assert torch.equal(out, emb[[3, 1, 2, 0]].to(torch.float32))

    # Kills G8b: F16 stored without cast -> row_b = 4 * 2 = 8B; chunk_bytes = 16 -> 2 rows/batch (2 calls),
    # whereas hardcoded int(hidden_dim) * 4 (= 16B) would produce 4 single-row calls.
    emb_calls.clear()
    specs["embed_tokens.weight"]["chunk_bytes"] = 16
    out_f16 = strat.run_disk_stream_embed(specs, [3, 1, 2, 0], device="cpu", compute_dtype=None)
    assert len(emb_calls) == 2, f"expected 2 f16-priced batches, got {emb_calls}"
    assert torch.equal(out_f16, emb[[3, 1, 2, 0]])

    # Kills G6: _locate_disk_stream_specs refuses out-of-bounds span extent AND missing/empty shard
    from neurobrix.core.runtime import expert_files as ef
    real_span = ef.locate(str(nbx_dir), "lm", {"embed_tokens.weight": "embed"})["embed_tokens.weight"]
    short_span = SimpleNamespace(shard=real_span.shard, offset=real_span.offset, nbytes=real_span.nbytes - 2, shape=real_span.shape, dtype=real_span.dtype)
    monkeypatch.setattr(ef, "locate", lambda *a, **kw: {"embed_tokens.weight": short_span})
    with pytest.raises(ValueError, match="declared .* bytes != expected"):
        LayerStreamingStrategy._locate_disk_stream_specs(str(nbx_dir), "lm", {"embed_tokens.weight": "embed"}, {"embed_tokens.weight": 1024})
    bad_span = SimpleNamespace(shard=real_span.shard, offset=10**9, nbytes=real_span.nbytes, shape=real_span.shape, dtype=real_span.dtype)
    monkeypatch.setattr(ef, "locate", lambda *a, **kw: {"embed_tokens.weight": bad_span})
    with pytest.raises(ValueError, match="exceeds shard size"):
        LayerStreamingStrategy._locate_disk_stream_specs(str(nbx_dir), "lm", {"embed_tokens.weight": "embed"}, {"embed_tokens.weight": 1024})
    missing_span = SimpleNamespace(shard=str(tmp_path / "does_not_exist.safetensors"), offset=0, nbytes=real_span.nbytes, shape=real_span.shape, dtype=real_span.dtype)
    monkeypatch.setattr(ef, "locate", lambda *a, **kw: {"embed_tokens.weight": missing_span})
    with pytest.raises(ValueError, match="missing"):
        LayerStreamingStrategy._locate_disk_stream_specs(str(nbx_dir), "lm", {"embed_tokens.weight": "embed"}, {"embed_tokens.weight": 1024})
