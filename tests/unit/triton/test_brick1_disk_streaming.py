"""Unit and end-to-end wiring tests for Triton PR 1 bounded SSD mmap disk streaming (zero torch)."""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor
from nbxtensor.io import ShardMaps
from neurobrix.triton.mapped_pages import read_mapped_slice, read_mapped_tensor
from neurobrix.triton.prism.disk_stream_plan import (
    choose_disk_stream_keys,
    effective_key_sizes,
    resolve_flow_read_budget,
    validate_ssd_stream_budget_mb,
)
from neurobrix.triton.prism.host_ram_ledger import solver_host_ram_ledger
from neurobrix.triton.prism.solver import ExecutionPlan, PrismSolver, plan_record
from neurobrix.triton.session import TritonLMSession
from neurobrix.triton.strategies.base import StrategyContext
from neurobrix.triton.strategies.disk_tensor_stream import (
    execute_disk_stream_tensors,
    stream_embedding_rows,
    stream_linear_chunks,
)
from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> dict[str, int]:
    """Write a minimal valid safetensors shard and return `{key: data_offset_in_file}`."""
    header = {}
    cursor = 0
    payloads = []
    for name, (sf_dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": sf_dtype,
            "shape": list(shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        payloads.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in payloads:
            f.write(p)
    base = 8 + len(hdr_bytes)
    return {k: base + v["data_offsets"][0] for k, v in header.items()}


class _CpuPreallocBuf:
    """Card-less stand-in for `nbxtensor.empty` on device="cpu" in unit tests."""

    def __init__(self, shape, dtype):
        self._dtype = dtype
        np_dt = np.float16 if "16" in str(dtype) else np.float32
        self._arr = np.empty(shape, dtype=np_dt)
        self.shape = self._arr.shape
        self.dtype = "fp16" if "float16" in str(dtype) else ("bf16" if "bfloat16" in str(dtype) else str(dtype))

    def __setitem__(self, key, val):
        self._arr[key] = val.numpy() if hasattr(val, "numpy") else val

    def numpy(self):
        return self._arr

    def to(self, dtype=None, **_kw):
        return self

    def reshape(self, *shape):
        out = _CpuPreallocBuf(self._arr.reshape(*shape).shape, self._dtype)
        out._arr = self._arr.reshape(*shape)
        return out


def test_read_mapped_tensor_f32_and_bf16_give_back_per_slice(tmp_path: Path, monkeypatch):
    shard = tmp_path / "model.safetensors"
    f32_arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    bf16_u16 = np.full((2, 4), 0x3F80, dtype=np.uint16)  # 1.0 in BF16
    offsets = _write_safetensors(
        shard,
        {
            "f32": ("F32", (3, 4), f32_arr.tobytes()),
            "bf16": ("BF16", (2, 4), bf16_u16.tobytes()),
        },
    )

    maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
    give_back_calls = []
    orig_give_back = maps.give_back

    def spy_give_back(view, **kw):
        give_back_calls.append(view)
        return orig_give_back(view, **kw)

    monkeypatch.setattr(maps, "give_back", spy_give_back)

    got_slice = read_mapped_slice(maps, str(shard), offsets["f32"], f32_arr.nbytes, np.float32)
    assert len(maps._spans) == 0
    np.testing.assert_allclose(got_slice.reshape(3, 4), f32_arr)

    got_bf16 = read_mapped_tensor(maps, str(shard), offsets["bf16"], (2, 4), "BF16", device="cpu")
    assert str(got_bf16.dtype) == "bf16"
    np.testing.assert_allclose(got_bf16.to(dtype=nbxtensor.DType.float32).numpy(), np.ones((2, 4), dtype=np.float32))
    assert len(give_back_calls) == 2


def test_stream_embedding_and_linear_use_nbxtensor_ops_and_chunk_bytes(tmp_path: Path, monkeypatch):
    shard = tmp_path / "model.safetensors"
    emb = np.arange(20, dtype=np.float32).reshape(5, 4)
    head = np.arange(24, dtype=np.float32).reshape(6, 4)
    offsets = _write_safetensors(
        shard,
        {
            "token_embed.weight": ("F32", (5, 4), emb.tobytes()),
            "lm_head.weight": ("F32", (6, 4), head.tobytes()),
        },
    )
    maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)

    # Stub nbxtensor.matmul / transpose / cat on CPU so CPU-only CI verifies nbxtensor ops without CUDA
    ops_called = []

    def fake_transpose(t, d0, d1):
        ops_called.append("transpose")
        return nbxtensor.from_numpy(np.swapaxes(t.numpy(), d0, d1).copy(), device="cpu")

    def fake_matmul(a, b, *, contract_half=None):
        # The streamed product is out of the graph: the DtypeEngine's out-of-graph decision (conservative).
        assert contract_half is False
        ops_called.append("matmul")
        return nbxtensor.from_numpy(np.matmul(a.numpy(), b.numpy()), device="cpu")

    def fake_cat(tensors, dim=0):
        ops_called.append("cat")
        return nbxtensor.from_numpy(np.concatenate([x.numpy() for x in tensors], axis=dim), device="cpu")

    def fake_empty(shape, dtype=None, device=None):
        ops_called.append("empty")
        return _CpuPreallocBuf(shape, dtype)

    monkeypatch.setattr(nbxtensor, "transpose", fake_transpose)
    monkeypatch.setattr(nbxtensor, "matmul", fake_matmul)
    monkeypatch.setattr(nbxtensor, "cat", fake_cat)
    monkeypatch.setattr(nbxtensor, "empty", fake_empty)

    gathered = stream_embedding_rows(
        maps, str(shard), offsets["token_embed.weight"], [3, 1], 5, 4, "F32", device="cpu"
    )
    np.testing.assert_allclose(gathered.numpy(), emb[[3, 1]])

    hidden = nbxtensor.from_numpy(np.ones((2, 4), dtype=np.float32), device="cpu")
    # 32 bytes = 2 rows per chunk -> 3 chunks for 6 rows -> 3 matmul calls + 1 cat call
    logits = stream_linear_chunks(
        maps, str(shard), offsets["lm_head.weight"], hidden, 6, 4, "F32", chunk_bytes=32
    )
    np.testing.assert_allclose(logits.numpy(), np.ones((2, 4), dtype=np.float32) @ head.T)
    assert ops_called.count("matmul") == 3
    assert ops_called.count("transpose") == 3
    assert "empty" in ops_called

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
            }
        },
        {"input": hidden},
        device="cpu",
    )
    np.testing.assert_allclose(res["lm_head.weight"].numpy(), logits.numpy())


def test_disk_stream_plan_uses_pagesize_and_builds_specs(tmp_path: Path):
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        validate_ssd_stream_budget_mb(-1)

    ps = mmap.PAGESIZE
    promoted, eff = choose_disk_stream_keys(
        {"embed.weight": 10 * 1024 * 1024, "norm.weight": 4096},
        2 * 1024 * 1024,
        max_chunk_bytes=512 * 1024 + 123,
    )
    assert promoted["embed.weight"] % ps == 0
    assert promoted["embed.weight"] <= 512 * 1024
    assert eff <= 2 * 1024 * 1024

    comp_dir = tmp_path / "components" / "model"
    shard = comp_dir / "weights" / "model.safetensors"
    bf16_u16 = np.full((8, 4), 0x3F80, dtype=np.uint16)
    _write_safetensors(shard, {"token_embed.weight": ("BF16", (8, 4), bf16_u16.tobytes())})
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"tensors": {"token_embed.weight": {"shard": "model.safetensors", "size_bytes": 64, "semantic": {"module": "token", "block_type": "emb"}}}}),
        encoding="utf-8",
    )
    container = SimpleNamespace(cache_path=str(tmp_path))
    flow_bytes, specs, seg_budget = resolve_flow_read_budget(
        ["model"],
        {"model": {"token_embed.weight": 10 * 1024 * 1024, "norm.weight": 4096}},
        lambda k: k.startswith("layers."),
        2 * 1024 * 1024,
        ssd_stream_budget_mb=1,
        container=container,
    )
    assert "token_embed.weight" in specs["model"]
    assert specs["model"]["token_embed.weight"]["sf_dtype"] == "BF16"
    assert specs["model"]["token_embed.weight"]["shape"] == [8, 4]
    assert seg_budget > 0 and flow_bytes < 2 * 1024 * 1024

    eff_sizes = effective_key_sizes({"model": {"token_embed.weight": 10 * 1024 * 1024}}, specs)
    assert eff_sizes["model"]["token_embed.weight"] == specs["model"]["token_embed.weight"]["chunk_bytes"]


def test_host_ram_ledger_prices_streamed_key_at_chunk_without_blind_bypass(tmp_path: Path):
    comp_dir = tmp_path / "components" / "model"
    comp_dir.mkdir(parents=True)
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"tensors": {"lm_head.weight": {"shard": "m.safetensors", "size_bytes": 8 * 1024 * 1024 * 1024}}}),
        encoding="utf-8",
    )
    container = SimpleNamespace(cache_path=str(tmp_path))
    profile = SimpleNamespace(cpu=SimpleNamespace(ram_mb=1024))
    comp_mem = {"model": SimpleNamespace(total_mb=8192.0, weight_mb=8192.0)}
    allocs = {"model": ("cpu", {})}
    ops = {
        "is_unified": lambda *a: False,
        "engine_of": lambda *a: "triton",
        "host_held": lambda *a: 0.0,
        "can_read_files": lambda *a: False,
        "floor": lambda *a: None,
        "whole_mb": lambda *a: 0.0,
        "live_act_mb": lambda *a: 0.0,
        "host_mb": lambda p: p.cpu.ram_mb,
        "phase_peak": lambda c, m, holding=None: sum(m.values()),
        "loads_on_demand": lambda *a: True,
        "usable_mb": lambda *a: 0.0,
        "comp_dtype": lambda *a: "bfloat16",
        "store_budget": lambda *a: None,
        "run_dtype": lambda *a: "bfloat16",
        "constant_bytes": lambda *a: 0,
        "stores_fp64": lambda *a: False,
    }
    no_stream = solver_host_ram_ledger(
        allocs, comp_mem, [], profile, container, strategy="layer_streaming", ops=ops, topologies={}, mode="triton"
    )
    assert not no_stream.fits

    with_stream = solver_host_ram_ledger(
        allocs, comp_mem, [], profile, container, strategy="layer_streaming", ops=ops, topologies={}, mode="triton",
        disk_stream_tensors={"model": {"lm_head.weight": {"chunk_bytes": 64 * 1024 * 1024}}},
    )
    assert with_stream.fits
    assert with_stream.total_mb == pytest.approx(64.0, rel=1e-3)


def test_end_to_end_plan_context_layer_streaming_and_session_embed(tmp_path: Path, monkeypatch):
    comp_dir = tmp_path / "components" / "model"
    shard = comp_dir / "weights" / "model.safetensors"
    emb = np.arange(16, dtype=np.float32).reshape(4, 4)
    offsets = _write_safetensors(shard, {"token_embed.weight": ("F32", (4, 4), emb.tobytes())})
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"tensors": {"token_embed.weight": {"shard": "model.safetensors", "size_bytes": emb.nbytes}}}),
        encoding="utf-8",
    )

    plan = ExecutionPlan(
        components={},
        target_dtype="float32",
        total_memory_mb=0.0,
        component_memory={},
        strategy="layer_streaming",
        disk_stream_tensors={
            "model": {
                "token_embed.weight": {
                    "kind": "embed",
                    "weight_key": "token_embed.weight",
                    "chunk_bytes": mmap.PAGESIZE,
                    "shard_path": str(shard),
                    "base_offset": offsets["token_embed.weight"],
                    "shape": [4, 4],
                    "sf_dtype": "F32",
                }
            }
        },
    )
    assert "disk_stream_tensors" in plan_record(plan)
    assert PrismSolver(ssd_stream_budget_mb=16).ssd_stream_budget_mb == 16

    loaded_keys = []

    class FakeBaseExecutor:
        device = "cpu"
        _dag = {}
        _weights = {}

        def non_block_keys(self, nbx_path, component):
            return {"token_embed.weight", "norm.weight"}

        def load_flow_read_weights(self, nbx_path, component, keys=None):
            loaded_keys.extend(sorted(keys or ()))
            return len(keys or ())

        def get_embed_tokens(self):
            return None

    monkeypatch.setattr("neurobrix.triton.prism.layer_partition.flow_reads_by_name", lambda *a, **kw: True)
    base = FakeBaseExecutor()
    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"model": "cpu"},
        component_executors={"model": base},
        variable_resolver=None,
        topology=None,
        runtime_package=SimpleNamespace(cache_path=str(tmp_path)),
        disk_stream_tensors=plan.disk_stream_tensors,
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    strat._ensure_flow_reads("model", base)
    assert loaded_keys == ["norm.weight"]

    sess = object.__new__(TritonLMSession)
    sess.executor = base
    monkeypatch.setattr(nbxtensor, "cat", lambda ts, dim=0: nbxtensor.from_numpy(np.concatenate([x.numpy() for x in ts], axis=dim), device="cpu"))
    ids = nbxtensor.from_numpy(np.array([[2, 0]], dtype=np.int64), device="cpu")
    out = sess._embed_from_ids(ids)
    assert out.shape == (1, 2, 4)
    np.testing.assert_allclose(out.numpy()[0], emb[[2, 0]])


def test_cli_ssd_stream_budget_flag_defaults_zero():
    from neurobrix.cli import create_parser
    parser = create_parser()
    for sub in (["run", "--model", "m"], ["serve", "--model", "m"], ["chat"], ["plan", "m"]):
        assert parser.parse_args(sub).ssd_stream_budget_mb == 0
        assert parser.parse_args([*sub, "--ssd-stream-budget-mb", "128"]).ssd_stream_budget_mb == 128

def test_vlm_shared_steps_disk_stream_embed_ref_and_logits(tmp_path: Path, monkeypatch):
    from neurobrix.core.flow.shared_steps import VLMSteps
    from neurobrix.triton.flow.vlm import TritonVLMEngine

    comp_dir = tmp_path / "components" / "llm.model"
    shard = comp_dir / "weights" / "model.safetensors"
    emb = np.arange(16, dtype=np.float32).reshape(4, 4)
    offsets = _write_safetensors(shard, {"token_embed.weight": ("F32", (4, 4), emb.tobytes())})

    class FakeExec:
        device = "cpu"
        _weights = {}

    base = FakeExec()
    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"llm.model": "cpu"},
        component_executors={"llm.model": base},
        variable_resolver=None,
        topology=None,
        runtime_package=SimpleNamespace(cache_path=str(tmp_path), defaults={}),
        disk_stream_tensors={
            "llm.model": {
                "token_embed.weight": {
                    "kind": "embed",
                    "weight_key": "token_embed.weight",
                    "chunk_bytes": mmap.PAGESIZE,
                    "shard_path": str(shard),
                    "base_offset": offsets["token_embed.weight"],
                    "shape": [4, 4],
                    "sf_dtype": "F32",
                }
            }
        },
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    base.disk_stream_specs = ctx.disk_stream_tensors["llm.model"]
    base.disk_stream_strategy = strat

    steps = object.__new__(VLMSteps)
    steps.ctx = SimpleNamespace(executors={"llm.model": base}, pkg=SimpleNamespace(defaults={}))
    ref = steps._get_embed_weight("llm.model")
    assert hasattr(ref, "stream_ids") and hasattr(ref, "stream_logits")

    monkeypatch.setattr(nbxtensor, "cat", lambda ts, dim=0: nbxtensor.from_numpy(np.concatenate([x.numpy() for x in ts], axis=dim), device="cpu"))
    monkeypatch.setattr(nbxtensor, "transpose", lambda t, d0, d1: nbxtensor.from_numpy(np.swapaxes(t.numpy(), d0, d1).copy(), device="cpu"))
    monkeypatch.setattr(nbxtensor, "matmul", lambda a, b, contract_half=None: nbxtensor.from_numpy(np.matmul(a.numpy(), b.numpy()), device="cpu"))
    monkeypatch.setattr(nbxtensor, "empty", lambda shape, dtype=None, device=None: _CpuPreallocBuf(shape, dtype))

    vlm = object.__new__(TritonVLMEngine)
    vlm.ctx = steps.ctx
    out_emb = vlm._embed_ids([1, 3], ref, nbxtensor.DType.float32)
    assert out_emb.shape == (1, 2, 4)
    np.testing.assert_allclose(out_emb.numpy()[0], emb[[1, 3]])

    hidden = nbxtensor.from_numpy(np.ones((1, 2, 4), dtype=np.float32), device="cpu")
    logits = vlm._compute_logits(hidden, ref, "embed_weight_tied", None)
    assert logits.shape == (1, 1, 4)
    np.testing.assert_allclose(logits.numpy()[0], np.ones((1, 4), dtype=np.float32) @ emb.T)

def test_read_mapped_tensor_transfers_to_named_device_not_dtype_noop(tmp_path: Path, monkeypatch):

    shard = tmp_path / "model.safetensors"
    arr = np.arange(8, dtype=np.float32).reshape(2, 4)
    offsets = _write_safetensors(shard, {"w": ("F32", (2, 4), arr.tobytes())})
    maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)

    seen = []
    def fake_to_named_device(tensor, dev_str):
        seen.append((str(tensor.device), dev_str, tensor.shape))
        return tensor

    monkeypatch.setattr("neurobrix.triton.mapped_pages._device_names", lambda: SimpleNamespace(to_named_device=fake_to_named_device))
    read_mapped_tensor(maps, str(shard), offsets["w"], (2, 4), "F32", device="cuda:0")
    assert seen == [("cpu:0", "cuda:0", (2, 4))]

def test_coderabbit_guards_unaligned_row_budget_negative_cli_and_weight_free_plan(tmp_path: Path):
    from neurobrix.cli.commands.run import _solve
    from neurobrix.triton.disk_stream_specs import build_disk_stream_specs

    shard = tmp_path / "m.safetensors"
    arr = np.arange(8, dtype=np.float32).reshape(2, 4)
    offsets = _write_safetensors(shard, {"w": ("F32", (2, 4), arr.tobytes())})
    maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)

    with pytest.raises(ValueError, match="Unaligned mapped slice"):
        read_mapped_slice(maps, str(shard), offsets["w"], 6, np.float32)

    hidden = nbxtensor.from_numpy(np.ones((1, 4), dtype=np.float32), device="cpu")
    with pytest.raises(ValueError, match="smaller than one weight row"):
        stream_linear_chunks(maps, str(shard), offsets["w"], hidden, 2, 4, "F32", chunk_bytes=8)

    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        _solve(None, None, None, "triton", False, None, ssd_stream_budget_mb=-1)

    comp_dir = tmp_path / "hub_plan" / "components" / "model"
    comp_dir.mkdir(parents=True)
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"tensors": {"token_embed.weight": {"shard": "missing.safetensors", "shape": [100, 64], "dtype": "bfloat16", "size_bytes": 12800, "semantic": {"module": "token", "block_type": "emb"}}, "unknown.weight": {"shard": "missing.safetensors", "shape": [10, 10], "dtype": "bfloat16", "size_bytes": 200}}}),
        encoding="utf-8",
    )
    specs, skipped = build_disk_stream_specs(
        SimpleNamespace(cache_path=str(tmp_path / "hub_plan")),
        {"model": {"token_embed.weight": 4096, "unknown.weight": 4096}},
        sizes_by_comp={"model": {"token_embed.weight": 12800, "unknown.weight": 200}},
    )
    # 2903-r3-2: missing shard files must return None (priced whole via skipped_bytes), never invent offset 0.
    assert specs == {} and skipped == 13000
def test_head_component_from_topology_supports_vlm_and_generation(tmp_path: Path):
    from neurobrix.triton.disk_stream_specs import _head_component_from_topology

    vlm_dir = tmp_path / "vlm"
    vlm_dir.mkdir()
    (vlm_dir / "topology.json").write_text(
        json.dumps({"flow": {"vlm": {"head_component": "llm.model"}}}),
        encoding="utf-8",
    )
    assert _head_component_from_topology(vlm_dir) == "llm.model"

    text_dir = tmp_path / "text"
    text_dir.mkdir()
    (text_dir / "topology.json").write_text(
        json.dumps({"flow": {"generation": {"head_component": "model"}}}),
        encoding="utf-8",
    )
    assert _head_component_from_topology(text_dir) == "model"
def test_disk_stream_applies_resident_compute_dtype_rule(tmp_path: Path, monkeypatch):
    import struct
    from neurobrix.triton.disk_stream_specs import build_disk_stream_specs

    # Store BF16 bytes (1.5 in bf16 = 0x3FC0, 2.0 in bf16 = 0x4000) in a real safetensors shard
    raw_u16 = np.array([[0x3FC0, 0x4000], [0x4040, 0x4080]], dtype=np.uint16)
    header_bytes = json.dumps({
        "token_embed.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}
    }).encode("utf-8")
    shard = tmp_path / "comp" / "components" / "llm.model" / "weights" / "model.safetensors"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + raw_u16.tobytes())
    (tmp_path / "comp" / "components" / "llm.model" / "weights_index.json").write_text(
        json.dumps({"tensors": {"token_embed.weight": {"shard": "model.safetensors", "semantic": {"block_type": "emb", "module": "token"}}}}),
        encoding="utf-8",
    )
    specs, skipped = build_disk_stream_specs(
        SimpleNamespace(cache_path=str(tmp_path / "comp")),
        {"llm.model": {"token_embed.weight": 4096}},
        sizes_by_comp={"llm.model": {"token_embed.weight": 8}},
    )
    assert skipped == 0
    spec = specs["llm.model"]["token_embed.weight"]
    maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)

    monkeypatch.setattr(nbxtensor, "cat", lambda ts, dim=0: nbxtensor.from_numpy(np.concatenate([t.numpy() for t in ts], axis=dim).view(np.uint16), dtype=ts[0].dtype, device="cpu"))
    monkeypatch.setattr(nbxtensor, "transpose", lambda t, d0, d1: nbxtensor.from_numpy(np.swapaxes(t.numpy(), d0, d1), device="cpu"))
    monkeypatch.setattr(nbxtensor, "matmul", lambda a, b, contract_half=None: nbxtensor.from_numpy(a.numpy() @ b.numpy(), device="cpu"))
    monkeypatch.setattr(nbxtensor, "empty", lambda shape, dtype=None, device=None: _CpuPreallocBuf(shape, dtype))

    out = stream_embedding_rows(
        maps, spec["shard_path"], spec["base_offset"], [0, 1], 2, 2, spec["sf_dtype"],
        device="cpu", compute_dtype="float16",
    )
    assert out.numpy().dtype == np.float16 and "fp16" in str(out.dtype)
    np.testing.assert_allclose(out.numpy(), np.array([[1.5, 2.0], [3.0, 4.0]], dtype=np.float16))

    hidden = nbxtensor.from_numpy(np.array([[1.0, 1.0]], dtype=np.float16), device="cpu")
    proj = stream_linear_chunks(
        maps, spec["shard_path"], spec["base_offset"], hidden, 2, 2, spec["sf_dtype"],
        chunk_bytes=4096, compute_dtype="float16",
    )
    assert proj.numpy().dtype == np.float16 and "fp16" in str(proj.dtype)
    np.testing.assert_allclose(proj.numpy(), np.array([[3.5, 7.0]], dtype=np.float16))


def test_session_embed_from_ids_prefers_disk_stream_over_resident_positional_and_guards(tmp_path: Path):
    import struct
    from neurobrix.triton.disk_stream_specs import build_disk_stream_specs, subtract_disk_stream_saved_mb
    from neurobrix.triton.session import TritonLMSession

    called = []
    sess = object.__new__(TritonLMSession)
    sess.executor = SimpleNamespace(
        device="cpu",
        dtype="float16",
        disk_stream_specs={"token_embed.weight": {"kind": "embed"}},
        disk_stream_strategy=SimpleNamespace(
            run_disk_stream_embed=lambda specs, ids, *, device, compute_dtype=None: called.append((device, compute_dtype)) or "STREAMED"
        ),
        get_embed_tokens=lambda: (_ for _ in ()).throw(AssertionError("positional table must not shadow disk stream")),
    )
    assert sess._embed_from_ids([1, 2]) == "STREAMED"
    assert called == [("cpu", "float16")]

    # Corrupt byte span in safetensors must raise ValueError
    shard = tmp_path / "bad" / "components" / "m" / "weights" / "bad.safetensors"
    shard.parent.mkdir(parents=True)
    bad_hdr = json.dumps({"token_embed.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 4]}}).encode("utf-8")
    shard.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 8)
    (tmp_path / "bad" / "components" / "m" / "weights_index.json").write_text(
        json.dumps({"tensors": {"token_embed.weight": {"shard": "bad.safetensors", "semantic": {"block_type": "emb", "module": "token"}}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid safetensors byte span"):
        build_disk_stream_specs(SimpleNamespace(cache_path=str(tmp_path / "bad")), {"m": {"token_embed.weight": 4096}})

    # Streamed GPU component with entry_mb == 0.0 was not charged to per_comp and must return 0.0
    assert subtract_disk_stream_saved_mb(0.0, 1121.53, "llm.model") == 0.0
    # Over-subtraction when entry_mb > 0 must raise ValueError instead of silent clamp
    with pytest.raises(ValueError, match="exceeds host ledger entry"):
        subtract_disk_stream_saved_mb(10.0, 20.0, "m")


def test_triton_disk_stream_guards_and_embed_batching(tmp_path: Path, monkeypatch):
    from neurobrix.triton.mapped_pages import ShardMaps
    from neurobrix.triton.strategies import disk_tensor_stream as dts
    from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy

    shard = tmp_path / "lin.bin"
    w = np.ones((4, 4), dtype=np.float16)
    shard.write_bytes(w.tobytes())
    maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=False)

    # Kills T1: stream_embedding_rows rejects bool and float token ids (operator.index)
    with pytest.raises(TypeError):
        dts.stream_embedding_rows(maps, str(shard), 0, [True], 4, 4, "F16", device="cpu")
    with pytest.raises(TypeError):
        dts.stream_embedding_rows(maps, str(shard), 0, [1.5], 4, 4, "F16", device="cpu")

    # Kills T2: stream_linear_chunks prices cast copy (F16->F32: eff_row_bytes=4*(2+4)=24 -> 1 row/chunk)
    # and preallocates with nbxtensor.empty
    read_shapes = []
    orig_read = dts.read_mapped_tensor

    def _spy_read(sm, sp, off, shape, sf_dtype, *, device):
        read_shapes.append(tuple(shape))
        return orig_read(sm, sp, off, shape, sf_dtype, device=device)

    empty_calls = []
    monkeypatch.setattr(dts, "read_mapped_tensor", _spy_read)
    monkeypatch.setattr(nbxtensor, "transpose", lambda t, d0, d1: nbxtensor.from_numpy(np.swapaxes(t.numpy(), d0, d1), device="cpu"))
    monkeypatch.setattr(nbxtensor, "matmul", lambda a, b, contract_half=None: nbxtensor.from_numpy(a.numpy() @ b.numpy(), device="cpu"))
    monkeypatch.setattr(nbxtensor, "empty", lambda shape, dtype=None, device=None: empty_calls.append(shape) or _CpuPreallocBuf(shape, dtype))

    h = nbxtensor.from_numpy(np.ones((1, 4), dtype=np.float16), device="cpu")
    out = dts.stream_linear_chunks(maps, str(shard), 0, h, 4, 4, "BF16", chunk_bytes=16, compute_dtype="float16")
    assert tuple(out.shape) == (1, 4)
    assert len(empty_calls) == 1
    assert read_shapes == [(1, 4)] * 4, f"expected 4 single-row chunks under cast pricing, got {read_shapes}"
    with pytest.raises(ValueError, match="smaller than one weight row"):
        dts.stream_linear_chunks(maps, str(shard), 0, h, 4, 4, "BF16", chunk_bytes=12, compute_dtype="float16")

    # Kills Triton G8: run_disk_stream_embed batches ids when chunk_bytes is smaller than total rows
    strat = object.__new__(LayerStreamingStrategy)
    strat._disk_shard_maps = maps
    strat.context = SimpleNamespace(disk_stream_tensors={})
    emb_calls = []
    orig_emb = dts.stream_embedding_rows

    def _spy_emb(sm, sp, off, ids, rows, cols, sf_dtype, *, device, compute_dtype=None):
        emb_calls.append(list(ids))
        return orig_emb(sm, sp, off, ids, rows, cols, sf_dtype, device=device, compute_dtype=compute_dtype)

    monkeypatch.setattr(dts, "stream_embedding_rows", _spy_emb)
    monkeypatch.setattr(nbxtensor, "cat", lambda ts, dim=0: nbxtensor.from_numpy(np.concatenate([t.numpy() for t in ts], axis=dim), device="cpu"))
    spec = {
        "embed.weight": {
            "kind": "embed",
            "weight_key": "embed.weight",
            "shard_path": str(shard),
            "base_offset": 0,
            "shape": [4, 4],
            "sf_dtype": "F16",
            "chunk_bytes": 16,  # 1 row = 8B -> 2 rows per batch; 4 ids -> 2 batches
        }
    }
    res = strat.run_disk_stream_embed(spec, [0, 1, 2, 3], device="cpu")
    assert tuple(res.shape) == (4, 4)
    assert len(emb_calls) == 2

    # Kills Triton G6: missing or out-of-bounds shard span refused by name
    bad_spec = {"embed.weight": dict(spec["embed.weight"], base_offset=1024)}
    with pytest.raises(ValueError, match="exceeds shard size"):
        strat.run_disk_stream_embed(bad_spec, [0], device="cpu")
    missing_spec = {"embed.weight": dict(spec["embed.weight"], shard_path=str(tmp_path / "missing.bin"))}
    with pytest.raises(ValueError, match="missing"):
        strat.run_disk_stream_embed(missing_spec, [0], device="cpu")

    # Kills Triton G7 & T4: disk_stream_supported() False refused in both run_disk_stream_embed and run_disk_stream_tensors
    monkeypatch.setattr(dts, "disk_stream_supported", lambda: False)
    with pytest.raises(RuntimeError, match="MADV_DONTNEED"):
        strat.run_disk_stream_embed(spec, [0], device="cpu")
    strat.context = SimpleNamespace(disk_stream_tensors={"lm": spec})
    with pytest.raises(RuntimeError, match="MADV_DONTNEED"):
        strat.run_disk_stream_tensors("lm", {"token_ids": [0]}, device="cpu")


def test_triton_read_mapped_tensor_leaves_zero_spans_after_repeated_reads(tmp_path: Path):
    from neurobrix.triton.mapped_pages import ShardMaps, read_mapped_tensor

    shard = tmp_path / "span_clean.bin"
    arr = np.arange(32, dtype=np.float32)
    shard.write_bytes(arr.tobytes())
    maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=False)
    for i in range(5):
        t = read_mapped_tensor(maps, str(shard), i * 16, (4,), "F32", device="cpu")
        assert t.shape == (4,)
    assert len(maps._spans) == 0


def test_triton_stream_linear_chunks_rank3_uses_explicit_last_dim_index_and_product_dtype(tmp_path: Path, monkeypatch):
    from neurobrix.triton.mapped_pages import ShardMaps
    from neurobrix.triton.strategies import disk_tensor_stream as dts

    shard = tmp_path / "lin3d.bin"
    w = np.arange(24, dtype=np.float16).reshape(6, 4)
    shard.write_bytes(w.tobytes())
    maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=False)

    seen_keys = []
    seen_empty_dtypes = []

    class _TrackedBuf(_CpuPreallocBuf):
        def __setitem__(self, key, val):
            assert Ellipsis not in (key if isinstance(key, tuple) else (key,)), f"Ellipsis not allowed: {key!r}"
            seen_keys.append(key)
            super().__setitem__(key, val)

    def _fake_matmul(a, b, *, contract_half=None):
        # Simulate nbxtensor generic fp16 matmul returning float32 product
        return nbxtensor.from_numpy((a.numpy().astype(np.float32) @ b.numpy().astype(np.float32)), device="cpu")

    monkeypatch.setattr(nbxtensor, "transpose", lambda t, d0, d1: nbxtensor.from_numpy(np.swapaxes(t.numpy(), d0, d1), device="cpu"))
    monkeypatch.setattr(nbxtensor, "matmul", _fake_matmul)
    monkeypatch.setattr(
        nbxtensor,
        "empty",
        lambda shape, dtype=None, device=None: (seen_empty_dtypes.append(str(dtype)), _TrackedBuf(shape, dtype))[1],
    )

    h3 = nbxtensor.from_numpy(np.ones((2, 1, 4), dtype=np.float16), device="cpu")
    out = dts.stream_linear_chunks(maps, str(shard), 0, h3, 6, 4, "F16", chunk_bytes=16, compute_dtype="float16")
    assert tuple(out.shape) == (2, 1, 6)
    assert len(seen_keys) == 3
    assert all(len(k) == 3 and k[0] == slice(None) and k[1] == slice(None) for k in seen_keys)
    assert seen_empty_dtypes == ["float32"] or seen_empty_dtypes == ["DType.float32"] or all("32" in d for d in seen_empty_dtypes)
    expected = np.ones((2, 1, 4), dtype=np.float32) @ w.astype(np.float32).T
    np.testing.assert_allclose(out.numpy(), expected)
    # Kills D3: single-chunk fast path must match multi-chunk dtype, shape, and values
    out_single = dts.stream_linear_chunks(maps, str(shard), 0, h3, 6, 4, "F16", chunk_bytes=4096, compute_dtype="float16")
    assert tuple(out_single.shape) == tuple(out.shape) == (2, 1, 6)
    assert "32" in str(out_single.dtype)
    np.testing.assert_allclose(out_single.numpy(), expected)

def test_triton_audio_llm_never_injects_disk_stream_embed_ref_and_streams_tied_logits(monkeypatch):
    from tests.unit.tokenizer_facts import runner as tokenizer_runner
    import numpy as np
    from neurobrix.triton.flow import audio_llm as triton_audio_llm
    from neurobrix.triton.flow.audio_llm import TritonAudioLLMEngine
    from neurobrix.triton.strategies.disk_tensor_stream import DiskStreamEmbedRef

    class _FakeTensor:
        def __init__(self, arr, dtype=None):
            self._arr = np.asarray(arr, dtype=np.float32) if dtype is None else np.asarray(arr)
            self.dtype = dtype or np.float32

        @property
        def shape(self):
            return self._arr.shape

        def to(self, dtype):
            return _FakeTensor(self._arr, dtype=dtype)

        def narrow(self, dim, start, length):
            sl = [slice(None)] * self._arr.ndim
            sl[dim] = slice(start, start + length)
            return _FakeTensor(self._arr[tuple(sl)], dtype=self.dtype)

        def __getitem__(self, item):
            return _FakeTensor(self._arr[item], dtype=self.dtype)

        def reshape(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], tuple):
                shape = shape[0]
            return _FakeTensor(self._arr.reshape(shape), dtype=self.dtype)

        def transpose(self, d0, d1):
            axes = list(range(self._arr.ndim))
            axes[d0], axes[d1] = axes[d1], axes[d0]
            return _FakeTensor(self._arr.transpose(axes), dtype=self.dtype)

        def contiguous(self):
            return _FakeTensor(np.ascontiguousarray(self._arr), dtype=self.dtype)

        def numpy(self):
            return self._arr

    monkeypatch.setattr(triton_audio_llm.Tensor, "from_numpy", staticmethod(lambda arr, device=None: _FakeTensor(arr)))
    monkeypatch.setattr(
        triton_audio_llm.nbxtensor,
        "cat",
        lambda tensors, dim=0: _FakeTensor(
            np.concatenate([t._arr for t in tensors], axis=dim), dtype=tensors[0].dtype
        ),
    )
    monkeypatch.setattr(
        triton_audio_llm.nbxtensor,
        "matmul",
        lambda a, b, contract_half=None: _FakeTensor(np.matmul(a._arr, b._arr), dtype=a.dtype),
    )
    monkeypatch.setattr("neurobrix.triton.flow.decode_topk.log_topk", lambda *a, **kw: None)
    monkeypatch.setattr("neurobrix.triton.samplers.sample_next_id", lambda sampler, logits, gen: int(np.argmax(logits.numpy().reshape(-1))))
    monkeypatch.setattr("neurobrix.triton.audio_frontend.preprocess_audio_input_np", lambda *a, **kw: None)
    monkeypatch.setattr("neurobrix.triton.audio_frontend.postprocess_text_output_np", lambda *a, **kw: None)
    monkeypatch.setattr("neurobrix.triton.flow.decoder_cache.open_decoder_cache", lambda *a, **kw: None)

    # 1) Streamed table + tied model: DiskStreamEmbedRef must NOT be injected into executor._weights,
    #    and tied logits must go through ref.stream_logits.
    stream_ids_calls = []
    stream_logits_calls = []

    ref = object.__new__(DiskStreamEmbedRef)

    def _fake_stream_ids(ids):
        stream_ids_calls.append(list(ids))
        return _FakeTensor(np.ones((1, len(ids), 4), dtype=np.float32))

    def _fake_stream_logits(last_hidden):
        stream_logits_calls.append(tuple(last_hidden.shape))
        return _FakeTensor(np.array([[[0.1, 0.2, 5.0, 0.3]]], dtype=np.float32))

    ref.stream_ids = _fake_stream_ids
    ref.stream_logits = _fake_stream_logits

    executor = SimpleNamespace(
        _weights={},
        _dag={
            "tensors": {
                "param::head.weight": {},
                "param::model.token_embed.weight": {},
            }
        },
        kv_cache=None,
    )
    resolved = {
        "encoder.output_0": _FakeTensor(np.ones((1, 2, 4), dtype=np.float32)),
    }
    defaults = {
        "max_tokens": 2,
        "stt_prefix_ids": [1],
        "stt_suffix_ids": [],
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
    }
    topology = {
        "flow": {
            "audio": {
                "stages": [
                    {"component": "encoder", "execution": "forward", "length_output": None},
                    {"component": "lm", "execution": "autoregressive", "logits_source": "embed_weight_tied"},
                ]
            }
        }
    }
    ctx = SimpleNamespace(
        executors={"lm": executor},
        variable_resolver=SimpleNamespace(resolved=resolved, get=resolved.get, resolve_all=lambda: dict(resolved)),
        pkg=SimpleNamespace(topology=topology, defaults=defaults),
        modules={"tokenizer": tokenizer_runner(eos_token="</s>", eos_token_id=2)},
        persistent_mode=True,
        plan=None,
        primary_device="cpu",
        compute_dtype=lambda component: np.float32,
    )

    flow = object.__new__(TritonAudioLLMEngine)
    flow.ctx = ctx
    flow._ensure_weights_loaded = lambda comp: None
    flow._get_embed_weight = lambda comp: ref
    flow._get_component_output = lambda comp: resolved.get(f"{comp}.output_0")

    def _fake_execute_component(comp, *args, **kwargs):
        assert "head.weight" not in executor._weights, "DiskStreamEmbedRef must not be injected into head.weight"
        assert "model.token_embed.weight" not in executor._weights, (
            "DiskStreamEmbedRef must not be injected into model.token_embed.weight"
        )
        resolved[f"{comp}.output_0"] = _FakeTensor(np.ones((1, 3, 4), dtype=np.float32))

    flow._execute_component = _fake_execute_component

    out = flow.execute()
    assert "head.weight" not in executor._weights
    assert "model.token_embed.weight" not in executor._weights
    assert stream_ids_calls == [[1]]
    assert stream_logits_calls == [(1, 1, 4)]
    assert out["global.generated_token_ids"] == [2]

    # 2) Resident Tensor embed weight IS still injected for weight-tied models.
    resident_executor = SimpleNamespace(
        _weights={},
        _dag={
            "tensors": {
                "param::head.weight": {},
                "param::model.token_embed.weight": {},
            }
        },
        kv_cache=None,
    )
    resident_weight = _FakeTensor(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.1, 0.1, 0.1, 0.1],
                [2.0, 2.0, 2.0, 2.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    resolved2 = {
        "encoder.output_0": _FakeTensor(np.ones((1, 2, 4), dtype=np.float32)),
    }
    ctx2 = SimpleNamespace(
        executors={"lm": resident_executor},
        variable_resolver=SimpleNamespace(resolved=resolved2, get=resolved2.get, resolve_all=lambda: dict(resolved2)),
        pkg=SimpleNamespace(topology=topology, defaults=dict(defaults)),
        modules={"tokenizer": tokenizer_runner(eos_token="</s>", eos_token_id=2)},
        persistent_mode=True,
        plan=None,
        primary_device="cpu",
        compute_dtype=lambda component: np.float32,
    )
    flow2 = object.__new__(TritonAudioLLMEngine)
    flow2.ctx = ctx2
    flow2._ensure_weights_loaded = lambda comp: None
    flow2._get_embed_weight = lambda comp: resident_weight
    flow2._get_component_output = lambda comp: resolved2.get(f"{comp}.output_0")
    flow2._embed_ids = lambda ids, w, dt: _FakeTensor(np.ones((1, len(ids), 4), dtype=np.float32))

    def _fake_exec2(comp, *args, **kwargs):
        resolved2[f"{comp}.output_0"] = _FakeTensor(np.ones((1, 3, 4), dtype=np.float32))

    flow2._execute_component = _fake_exec2
    out2 = flow2.execute()
    assert resident_executor._weights["head.weight"] is resident_weight
    assert resident_executor._weights["model.token_embed.weight"] is resident_weight
    assert out2["global.generated_token_ids"] == [2]
