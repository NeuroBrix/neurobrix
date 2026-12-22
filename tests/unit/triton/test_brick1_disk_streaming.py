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
from tests.unit.decoder_facts import TABLE, decoding


def _declares(container: Path, component: str, *, head=None, kind="autoregressive_generation") -> None:
    """Write the topology of a container whose decoder is `component` (its table: `decoder_facts.TABLE`)."""
    container.mkdir(parents=True, exist_ok=True)
    (container / "topology.json").write_text(json.dumps(decoding(kind, component, head=head)), encoding="utf-8")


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
    _write_safetensors(shard, {TABLE: ("BF16", (8, 4), bf16_u16.tobytes())})
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"tensors": {TABLE: {"shard": "model.safetensors", "size_bytes": 64, "shape": [8, 4]}}}),
        encoding="utf-8",
    )
    _declares(tmp_path, "model")
    container = SimpleNamespace(cache_path=str(tmp_path))
    flow_bytes, specs, seg_budget = resolve_flow_read_budget(
        ["model"],
        {"model": {TABLE: 10 * 1024 * 1024, "norm.weight": 4096}},
        lambda k: k.startswith("layers."),
        2 * 1024 * 1024,
        ssd_stream_budget_mb=1,
        container=container,
    )
    assert set(specs["model"]) == {TABLE}
    assert specs["model"][TABLE]["sf_dtype"] == "BF16"
    assert specs["model"][TABLE]["shape"] == [8, 4]
    assert seg_budget > 0 and flow_bytes < 2 * 1024 * 1024

    eff_sizes = effective_key_sizes({"model": {TABLE: 10 * 1024 * 1024}}, specs)
    assert eff_sizes["model"][TABLE] == specs["model"][TABLE]["chunk_bytes"]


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


def _session_over(executor) -> TritonLMSession:
    """A session whose token rows come from the table its decoder, held by `executor`, declares."""
    from neurobrix.core.runtime.lm_facts import token_table
    from neurobrix.triton.flow.table_gather import TokenRows
    session = object.__new__(TritonLMSession)
    session.token_rows = TokenRows(SimpleNamespace(executors={"model": executor}), lambda _name: None,
                                   token_table(decoding("autoregressive_generation", "model"), "model"))
    return session


def test_end_to_end_plan_context_layer_streaming_and_session_embed(tmp_path: Path, monkeypatch):
    comp_dir = tmp_path / "components" / "model"
    shard = comp_dir / "weights" / "model.safetensors"
    emb = np.arange(16, dtype=np.float32).reshape(4, 4)
    offsets = _write_safetensors(shard, {TABLE: ("F32", (4, 4), emb.tobytes())})
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"tensors": {TABLE: {"shard": "model.safetensors", "size_bytes": emb.nbytes}}}),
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
                TABLE: {
                    "kind": "embed",
                    "weight_key": TABLE,
                    "chunk_bytes": mmap.PAGESIZE,
                    "shard_path": str(shard),
                    "base_offset": offsets[TABLE],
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
        device, dtype = "cpu", "float32"
        _dag = {}
        _weights = {}

        def non_block_keys(self, nbx_path, component):
            return {TABLE, "norm.weight"}

        def load_flow_read_weights(self, nbx_path, component, keys=None):
            loaded_keys.extend(sorted(keys or ()))
            return len(keys or ())

    base = FakeBaseExecutor()
    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"model": "cpu"},
        component_executors={"model": base},
        variable_resolver=None,
        topology=decoding("autoregressive_generation", "model"),
        runtime_package=SimpleNamespace(cache_path=str(tmp_path)),
        disk_stream_tensors=plan.disk_stream_tensors,
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    strat._ensure_flow_reads("model", base)
    assert loaded_keys == ["norm.weight"]

    sess = _session_over(base)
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


def test_a_vlm_reads_its_streamed_table_and_its_streamed_head(tmp_path: Path, monkeypatch):
    from neurobrix.triton.flow.vlm import TritonVLMEngine

    emb, head = np.arange(16, dtype=np.float32).reshape(4, 4), np.arange(16, dtype=np.float32)[::-1].reshape(4, 4).copy()
    specs = {}
    for component, weight, kind, values in (("llm.model", TABLE, "embed", emb), ("llm.lm_head", "weight", "lm_head", head)):
        shard = tmp_path / "components" / component / "weights" / "model.safetensors"
        offsets = _write_safetensors(shard, {weight: ("F32", (4, 4), values.tobytes())})
        specs[component] = {weight: {"kind": kind, "weight_key": weight, "chunk_bytes": mmap.PAGESIZE,
                                     "shard_path": str(shard), "base_offset": offsets[weight], "shape": [4, 4],
                                     "sf_dtype": "F32"}}
    executors = {c: SimpleNamespace(device="cpu", dtype="float32", _weights={}, disk_stream_specs=specs[c]) for c in specs}
    topology = decoding("vlm", "llm.model", head="llm.lm_head")
    strat = LayerStreamingStrategy(StrategyContext(
        strategy_name="layer_streaming", allocations={c: "cpu" for c in specs}, component_executors=executors,
        variable_resolver=None, topology=topology,
        runtime_package=SimpleNamespace(cache_path=str(tmp_path), defaults={}), disk_stream_tensors=specs), "layer_streaming")
    for executor in executors.values():
        executor.disk_stream_strategy = strat

    monkeypatch.setattr(nbxtensor, "cat", lambda ts, dim=0: nbxtensor.from_numpy(np.concatenate([x.numpy() for x in ts], axis=dim), device="cpu"))
    monkeypatch.setattr(nbxtensor, "transpose", lambda t, d0, d1: nbxtensor.from_numpy(np.swapaxes(t.numpy(), d0, d1).copy(), device="cpu"))
    monkeypatch.setattr(nbxtensor, "matmul", lambda a, b, contract_half=None: nbxtensor.from_numpy(np.matmul(a.numpy(), b.numpy()), device="cpu"))
    monkeypatch.setattr(nbxtensor, "empty", lambda shape, dtype=None, device=None: _CpuPreallocBuf(shape, dtype))
    monkeypatch.setattr("neurobrix.triton.flow.logits_head.parse_device_idx", lambda _device: 0)
    monkeypatch.setattr("neurobrix.triton.flow.logits_head.transfer_tensor", lambda tensor, _place: tensor)

    vlm = object.__new__(TritonVLMEngine)
    vlm.ctx = SimpleNamespace(executors=executors, pkg=SimpleNamespace(topology=topology, defaults={}),
                              compute_dtype=lambda _component: nbxtensor.DType.float32)
    vlm._ensure_weights_loaded = lambda _name: None
    lm_name, token_rows, logits_of = vlm._decoder()
    assert lm_name == "llm.model"
    rows = token_rows([[1, 3]], dtype=nbxtensor.DType.float32)
    assert rows.shape == (1, 2, 4)
    np.testing.assert_allclose(rows.numpy()[0], emb[[1, 3]])

    logits = logits_of(nbxtensor.from_numpy(np.ones((1, 2, 4), dtype=np.float32), device="cpu"))
    assert tuple(logits.shape) == (1, 2, 4)
    np.testing.assert_allclose(logits.numpy()[0], np.ones((2, 4), dtype=np.float32) @ head.T)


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
        json.dumps({"tensors": {TABLE: {"shard": "missing.safetensors", "shape": [100, 64], "dtype": "bfloat16", "size_bytes": 12800}, "unknown.weight": {"shard": "missing.safetensors", "shape": [10, 10], "dtype": "bfloat16", "size_bytes": 200}}}),
        encoding="utf-8",
    )
    _declares(tmp_path / "hub_plan", "model")
    specs, skipped = build_disk_stream_specs(
        SimpleNamespace(cache_path=str(tmp_path / "hub_plan")),
        {"model": {TABLE: 4096, "unknown.weight": 4096}},
        sizes_by_comp={"model": {TABLE: 12800, "unknown.weight": 200}},
    )
    # 2903-r3-2: missing shard files must return None (priced whole via skipped_bytes), never invent offset 0.
    assert specs == {} and skipped == 13000


def test_a_head_with_a_bias_is_held_whole(tmp_path: Path):
    """The sliced product adds no bias; what the plan may stream of a head is its matrix alone."""
    from neurobrix.triton.disk_stream_specs import build_disk_stream_specs

    for name, extra in (("bare", {}), ("biased", {"bias": ("F32", (2,), np.ones(2, dtype=np.float32).tobytes())})):
        container = tmp_path / name
        _declares(container, "model", head="lm_head")
        tensors = {"weight": ("F32", (2, 4), np.ones((2, 4), dtype=np.float32).tobytes()), **extra}
        _write_safetensors(container / "components" / "lm_head" / "weights" / "s.safetensors", tensors)
        (container / "components" / "lm_head" / "weights_index.json").write_text(
            json.dumps({"tensors": {k: {"shard": "s.safetensors", "shape": list(v[1])} for k, v in tensors.items()}}),
            encoding="utf-8")
        specs, skipped = build_disk_stream_specs(SimpleNamespace(cache_path=str(container)),
                                                 {"lm_head": {"weight": 4096}}, sizes_by_comp={"lm_head": {"weight": 32}})
        assert (specs.get("lm_head") or {}).keys() == (set() if extra else {"weight"}), name
        assert skipped == (32 if extra else 0), name


def test_disk_stream_applies_resident_compute_dtype_rule(tmp_path: Path, monkeypatch):
    import struct
    from neurobrix.triton.disk_stream_specs import build_disk_stream_specs

    # Store BF16 bytes (1.5 in bf16 = 0x3FC0, 2.0 in bf16 = 0x4000) in a real safetensors shard
    raw_u16 = np.array([[0x3FC0, 0x4000], [0x4040, 0x4080]], dtype=np.uint16)
    header_bytes = json.dumps({
        TABLE: {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}
    }).encode("utf-8")
    shard = tmp_path / "comp" / "components" / "llm.model" / "weights" / "model.safetensors"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + raw_u16.tobytes())
    (tmp_path / "comp" / "components" / "llm.model" / "weights_index.json").write_text(
        json.dumps({"tensors": {TABLE: {"shard": "model.safetensors", "shape": [2, 2]}}}),
        encoding="utf-8",
    )
    _declares(tmp_path / "comp", "llm.model", kind="vlm")
    specs, skipped = build_disk_stream_specs(
        SimpleNamespace(cache_path=str(tmp_path / "comp")),
        {"llm.model": {TABLE: 4096}},
        sizes_by_comp={"llm.model": {TABLE: 8}},
    )
    assert skipped == 0
    spec = specs["llm.model"][TABLE]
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


def test_session_embed_from_ids_reads_the_declared_table_from_disk_and_guards(tmp_path: Path):
    import struct
    from neurobrix.triton.disk_stream_specs import build_disk_stream_specs, subtract_disk_stream_saved_mb
    from neurobrix.triton.strategies.disk_tensor_stream import DiskStreamEmbedRef

    called = []
    streamed = nbxtensor.from_numpy(np.ones((2, 4), dtype=np.float32), device="cpu")
    strategy = SimpleNamespace(run_disk_stream_embed=lambda specs, ids, *, device, compute_dtype=None:
                               called.append((sorted(specs), list(ids), device, compute_dtype)) or streamed)
    strategy.make_disk_stream_embed_ref = lambda specs, *, device, compute_dtype: DiskStreamEmbedRef(
        strategy, specs, device, compute_dtype=compute_dtype)
    # another table of the component is held: the declared one is read from disk all the same
    sess = _session_over(SimpleNamespace(
        device="cpu", dtype="float16", _weights={"positions.weight": "held"}, disk_stream_strategy=strategy,
        disk_stream_specs={TABLE: {"kind": "embed"}}))
    assert sess._embed_from_ids([1, 2]).shape == (2, 4)
    assert called == [([TABLE], [1, 2], "cpu", "float16")]

    # Corrupt byte span in safetensors must raise ValueError
    shard = tmp_path / "bad" / "components" / "m" / "weights" / "bad.safetensors"
    shard.parent.mkdir(parents=True)
    bad_hdr = json.dumps({TABLE: {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 4]}}).encode("utf-8")
    shard.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 8)
    (tmp_path / "bad" / "components" / "m" / "weights_index.json").write_text(
        json.dumps({"tensors": {TABLE: {"shard": "bad.safetensors", "shape": [2, 2]}}}),
        encoding="utf-8",
    )
    _declares(tmp_path / "bad", "m")
    with pytest.raises(ValueError, match="invalid safetensors byte span"):
        build_disk_stream_specs(SimpleNamespace(cache_path=str(tmp_path / "bad")), {"m": {TABLE: 4096}})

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
