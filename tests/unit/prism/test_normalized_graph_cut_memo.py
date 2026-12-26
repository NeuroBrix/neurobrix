"""Memoization of the normalized graph per component on PrismSolver (both branches).

Covers:
- Single `solve_smart` with repeated `_try_layer_streaming_against` calls (`keeps_fusions=False`):
  `normalize_for_container` / `normalize_for_branch` runs once per component, and `_declared_normalized`
  is purged in `solve_smart`'s `finally` block (including on error).
- Multi-rung `solve_served` (`keeps_fusions=True`): normalized graph is reused across rungs in
  `_kept_normalized`, yielding identical plans to an unmemoized solver.
- Key sensitivity on `keeps_fusions=True`: mutating any single input, precision-contract field
  (`fp32_op_uids`, `measured_by_this_run`, `census_exists` / `skip_fusion_store_for_component`),
  or fusion env gate triggers a fresh normalization.
- Immutability: `LayerPartitioner` and `ActivationProfiler` do not mutate the memoized graph dict.
"""
from __future__ import annotations

import copy
import dataclasses
import json
from types import SimpleNamespace
from typing import Any, Dict

import pytest


def _branch_modules(branch: str):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.prism import solver as solver_mod
        from neurobrix.pytorch.prism import runtime_widths as rw_mod
        from neurobrix.pytorch.prism import served_prefill as sp_mod
        from neurobrix.pytorch.prism import layer_partition as lp_mod
        from neurobrix.pytorch.prism import profiler as prof_mod
        from neurobrix.pytorch.core.optim.passes import normalize as norm_mod
        return {
            "solver_mod": solver_mod,
            "rw_mod": rw_mod,
            "sp_mod": sp_mod,
            "lp_mod": lp_mod,
            "prof_mod": prof_mod,
            "norm_mod": norm_mod,
            "mode_a": "compiled",
            "mode_b": "sequential",
        }
    from neurobrix.triton.prism import solver as solver_mod
    from neurobrix.triton.prism import runtime_widths as rw_mod
    from neurobrix.triton.prism import served_prefill as sp_mod
    from neurobrix.triton.prism import layer_partition as lp_mod
    from neurobrix.triton.prism import profiler as prof_mod
    from neurobrix.triton.core.optim.passes import normalize as norm_mod
    return {
        "solver_mod": solver_mod,
        "rw_mod": rw_mod,
        "sp_mod": sp_mod,
        "lp_mod": lp_mod,
        "prof_mod": prof_mod,
        "norm_mod": norm_mod,
        "mode_a": "triton",
        "mode_b": "triton_sequential",
    }


def _tiny_graph(comp_name: str = "model") -> Dict[str, Any]:
    return {
        "component_name": comp_name,
        "inputs": ["x"],
        "outputs": ["y"],
        "execution_order": ["op_0", "op_1"],
        "tensors": {
            "x": {"shape": [1, 8, 16], "dtype": "float16", "is_weight": False},
            "w0": {"shape": [16, 16], "dtype": "float16", "is_weight": True, "weight_key": "layers.0.w"},
            "h": {"shape": [1, 8, 16], "dtype": "float16", "is_weight": False},
            "w1": {"shape": [16, 16], "dtype": "float16", "is_weight": True, "weight_key": "layers.1.w"},
            "y": {"shape": [1, 8, 16], "dtype": "float16", "is_weight": False},
        },
        "ops": {
            "op_0": {
                "op_type": "aten::linear",
                "input_tensor_ids": ["x", "w0"],
                "output_tensor_ids": ["h"],
                "args": [],
                "kwargs": {},
            },
            "op_1": {
                "op_type": "aten::linear",
                "input_tensor_ids": ["h", "w1"],
                "output_tensor_ids": ["y"],
                "args": [],
                "kwargs": {},
            },
        },
    }


@dataclasses.dataclass
class _FakeCfg:
    seq_len: int = 1
    prefill_keys: Any = None
    prefill_key_dtype: Any = None


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_declared_normalized_reused_within_solve_and_purged_after(branch, monkeypatch):
    mods = _branch_modules(branch)
    PrismSolver = mods["solver_mod"].PrismSolver
    norm_mod = mods["norm_mod"]

    calls = []
    orig_nfc = norm_mod.normalize_for_container

    def spy_nfc(*a, **kw):
        calls.append(1)
        return orig_nfc(*a, **kw)

    monkeypatch.setattr(norm_mod, "normalize_for_container", spy_nfc)

    graph = _tiny_graph()
    container = SimpleNamespace(cache_path=None)
    solver = PrismSolver()
    assert getattr(solver, "keeps_fusions", False) is False

    # Simulate a single solve_smart calling _normalized_for_cut 3 times (as in 3 layer_streaming cuts)
    # and then exiting solve_smart via its real finally block.
    def fake_solve(self, c, prof, ic=None, serve_mode=False, mode=mods["mode_a"]):
        g1 = self._normalized_for_cut(graph, mode, "llama", c, "model", "float16", None)
        g2 = self._normalized_for_cut(graph, mode, "llama", c, "model", "float16", None)
        g3 = self._normalized_for_cut(graph, mode, "llama", c, "model", "float16", None)
        assert g1 is g2 is g3
        assert "_declared_normalized" in self.__dict__
        assert "_kept_normalized" not in self.__dict__
        return SimpleNamespace(strategy="layer_streaming", execution_door=None, kv_cache_plan=None)

    monkeypatch.setattr(PrismSolver, "solve", fake_solve)
    plan = solver.solve_smart(container, SimpleNamespace(), SimpleNamespace(seq_len=1), mode=mods["mode_a"], replan=False)
    assert plan.strategy == "layer_streaming"
    assert len(calls) == 1
    assert "_declared_normalized" not in solver.__dict__

    # A second solve_smart on the same plain solver recomputes once
    solver.solve_smart(container, SimpleNamespace(), SimpleNamespace(seq_len=1), mode=mods["mode_a"], replan=False)
    assert len(calls) == 2
    assert "_declared_normalized" not in solver.__dict__


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_declared_normalized_purged_even_when_solve_raises(branch, monkeypatch):
    mods = _branch_modules(branch)
    PrismSolver = mods["solver_mod"].PrismSolver
    graph = _tiny_graph()
    container = SimpleNamespace(cache_path=None)
    solver = PrismSolver()

    def failing_solve(self, c, prof, ic=None, serve_mode=False, mode=mods["mode_a"]):
        self._normalized_for_cut(graph, mode, "llama", c, "model", "float16", None)
        assert "_declared_normalized" in self.__dict__
        raise RuntimeError("boom")

    monkeypatch.setattr(PrismSolver, "solve", failing_solve)
    with pytest.raises(RuntimeError, match="boom"):
        solver.solve_smart(container, SimpleNamespace(), SimpleNamespace(seq_len=1), mode=mods["mode_a"], replan=False)
    assert "_declared_normalized" not in solver.__dict__


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_kept_normalized_shared_across_solve_served_rungs_and_matches_unmemoized(branch, monkeypatch):
    mods = _branch_modules(branch)
    PrismSolver = mods["solver_mod"].PrismSolver
    norm_mod = mods["norm_mod"]
    sp_mod = mods["sp_mod"]

    nfc_calls = []
    nfb_calls = []
    orig_nfc = norm_mod.normalize_for_container
    orig_nfb = norm_mod.normalize_for_branch

    def spy_nfc(*a, **kw):
        nfc_calls.append(1)
        return orig_nfc(*a, **kw)

    def spy_nfb(*a, **kw):
        nfb_calls.append(1)
        return orig_nfb(*a, **kw)

    monkeypatch.setattr(norm_mod, "normalize_for_container", spy_nfc)
    monkeypatch.setattr(norm_mod, "normalize_for_branch", spy_nfb)

    graph = _tiny_graph()
    container = SimpleNamespace(cache_path=None)

    def run_multi_rung(keep: bool):
        solver = PrismSolver()
        solver.keeps_fusions = keep
        rungs_out = []

        def fake_solve(self, c, prof, ic=None, serve_mode=False, mode=mods["mode_a"]):
            gs = [self._normalized_for_cut(graph, mode, "llama", c, "model", "float16", None) for _ in range(3)]
            assert gs[0] is gs[1] is gs[2]
            rungs_out.append((ic.seq_len, json.dumps(gs[0], sort_keys=True)))
            kv = SimpleNamespace(
                max_cache_len=256,
                prefill_chunk=64,
                prefill_chunk_reason=sp_mod.UNTIMED,
                dtype="float16",
            )
            comp_alloc = SimpleNamespace(strategy="layer_streaming", devices=["cuda:0"], resident_weight_mb=100.0, expert_cards={})
            return SimpleNamespace(
                strategy="layer_streaming",
                loading_mode="lazy",
                execution_door=None,
                kv_cache_plan=kv,
                components={"model": comp_alloc},
            )

        monkeypatch.setattr(PrismSolver, "solve", fake_solve)

        plan, cfg = sp_mod.raise_while_the_plan_holds(
            lambda c: solver.solve_smart(container, SimpleNamespace(), c, serve_mode=True, mode=mods["mode_a"], replan=False),
            _FakeCfg(seq_len=1),
        )
        return solver, plan, cfg, rungs_out

    # Memoized across rungs (keeps_fusions=True): 4 rungs (1, 64, 128, 256) -> 1 single normalization
    nfc_calls.clear()
    nfb_calls.clear()
    solver_kept, _, cfg_kept, rungs_kept = run_multi_rung(keep=True)
    assert len(rungs_kept) == 4
    assert cfg_kept.seq_len == 256
    assert len(nfc_calls) == 1
    assert len(nfb_calls) == 1
    assert "_kept_normalized" in solver_kept.__dict__

    # Unmemoized across rungs (keeps_fusions=False): 4 rungs -> 4 normalizations (1 per solve_smart)
    nfc_calls.clear()
    nfb_calls.clear()
    solver_plain, _, cfg_plain, rungs_plain = run_multi_rung(keep=False)
    assert len(rungs_plain) == 4
    assert cfg_plain.seq_len == 256
    assert len(nfc_calls) == 4
    assert len(nfb_calls) == 4
    assert "_declared_normalized" not in solver_plain.__dict__
    assert rungs_kept == rungs_plain


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_normalized_for_cut_key_sensitivity_kills_every_omitted_field(branch, monkeypatch):
    mods = _branch_modules(branch)
    PrismSolver = mods["solver_mod"].PrismSolver
    norm_mod = mods["norm_mod"]
    rw_mod = mods["rw_mod"]
    import neurobrix.core.runtime.precision_contract as pc_mod
    import neurobrix.core.dtype.calibration as cal_mod

    calls = []
    orig_nfc = norm_mod.normalize_for_container

    def spy_nfc(*a, **kw):
        calls.append(1)
        return orig_nfc(*a, **kw)

    monkeypatch.setattr(norm_mod, "normalize_for_container", spy_nfc)

    state = {
        "fp32": frozenset(),
        "measured": False,
        "census": False,
    }
    monkeypatch.setattr(
        rw_mod,
        "plan_time_contract",
        lambda cache_path, comp, dag, dtype, flow=None: SimpleNamespace(fp32_op_uids=state["fp32"]),
    )
    monkeypatch.setattr(
        pc_mod,
        "measured_by_this_run",
        lambda cache_path, comp, dag, dtype: state["measured"],
    )
    monkeypatch.setattr(
        cal_mod,
        "census_exists",
        lambda comp, cache_path=None: state["census"],
    )

    solver = PrismSolver()
    solver.keeps_fusions = True
    graph = _tiny_graph("model")
    container = SimpleNamespace(cache_path="/fake/cache")
    mode_a, mode_b = mods["mode_a"], mods["mode_b"]

    # Baseline call
    g0 = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", None)
    assert len(calls) == 1

    # Exact repeat -> cache hit (0 new calls)
    g0_hit = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", None)
    assert g0_hit is g0
    assert len(calls) == 1

    # 1. Changing fp32_op_uids -> miss
    state["fp32"] = frozenset({"op_0"})
    g1 = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", None)
    assert g1 is not g0 and len(calls) == 2

    # 2. Changing measured_by_this_run (False -> True) -> miss
    state["measured"] = True
    g2 = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", None)
    assert g2 is not g1 and len(calls) == 3
    state["measured"] = False

    # 3. Changing census_exists / skip_fusion_store_for_component (False -> True) -> miss
    # Use a distinct fp32_op_uids baseline where skip=False has not been cached with skip=True yet
    state["fp32"] = frozenset({"op_1"})
    g3_base = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", None)
    assert len(calls) == 4
    state["census"] = True
    g3 = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", None)
    assert g3 is not g3_base and len(calls) == 5
    state["census"] = False
    state["fp32"] = frozenset()

    # 4. Changing mode -> miss
    g4 = solver._normalized_for_cut(graph, mode_b, "llama", container, "model", "float16", None)
    assert g4 is not g0 and len(calls) == 6

    # 5. Changing compute_dtype -> miss
    g5 = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "bfloat16", None)
    assert g5 is not g0 and len(calls) == 7

    # 6. Changing comp_name -> miss
    g6 = solver._normalized_for_cut(graph, mode_a, "llama", container, "other_comp", "float16", None)
    assert g6 is not g0 and len(calls) == 8

    # 7. Changing family -> miss
    g7 = solver._normalized_for_cut(graph, mode_a, "qwen", container, "model", "float16", None)
    assert g7 is not g0 and len(calls) == 9

    # 8. Changing moe_decl (None -> True -> False) -> misses
    monkeypatch.setattr(solver, "_fused_as_declared", lambda g, n: g)
    g8a = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", True)
    assert g8a is not g0 and len(calls) == 10
    g8b = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", False)
    assert g8b is not g8a and len(calls) == 11

    # 9. Changing NBX_DISABLE_ROPE_FUSION env gate -> miss
    monkeypatch.setenv("NBX_DISABLE_ROPE_FUSION", "1")
    g9 = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", None)
    assert g9 is not g0 and len(calls) == 12
    monkeypatch.delenv("NBX_DISABLE_ROPE_FUSION", raising=False)

    # 10. Changing Triton-specific fusion env gate -> miss
    if branch == "triton":
        monkeypatch.setenv("NBX_DISABLE_SWIGLU_FUSION", "1")
        g10 = solver._normalized_for_cut(graph, mode_a, "llama", container, "model", "float16", None)
        assert g10 is not g0 and len(calls) == 13
        monkeypatch.delenv("NBX_DISABLE_SWIGLU_FUSION", raising=False)

    # 11. Different graph object -> miss (strong-ref guard prevents id collision)
    graph_other = copy.deepcopy(graph)
    before_calls = len(calls)
    g_other = solver._normalized_for_cut(graph_other, mode_a, "llama", container, "model", "float16", None)
    assert g_other is not g0 and len(calls) == before_calls + 1


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_normalized_graph_is_not_mutated_by_partitioner_or_profiler(branch):
    mods = _branch_modules(branch)
    PrismSolver = mods["solver_mod"].PrismSolver
    LayerPartitioner = mods["lp_mod"].LayerPartitioner
    ActivationProfiler = mods["prof_mod"].ActivationProfiler

    solver = PrismSolver()
    solver.keeps_fusions = True
    graph = _tiny_graph()
    norm_g = solver._normalized_for_cut(graph, mods["mode_a"], "llama", SimpleNamespace(cache_path=None), "model", "float16", None)
    snap_before = json.dumps(norm_g, sort_keys=True)

    ap = ActivationProfiler(norm_g)
    ap.estimate_peak_memory(mods["prof_mod"].InputConfig(batch_size=1, seq_len=8), dtype_bytes=2)

    lp = LayerPartitioner(norm_g, {"layers.0.w": 512, "layers.1.w": 512}, symbol_map={"B": 1, "S": 8}, compute_dtype_bytes=2)
    lp.partition(1024 * 1024)

    snap_after = json.dumps(norm_g, sort_keys=True)
    assert snap_after == snap_before


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_scale_activations_tensor_symbols_memoized_and_purged(branch, monkeypatch):
    """`used_by_tensors` in `_scale_activations_to_request` walks tensors once per graph:
    kept across rungs when `keeps_fusions=True`, purged after `solve_smart` when False."""
    mods = _branch_modules(branch)
    PrismSolver = mods["solver_mod"].PrismSolver

    class _CountingDict(dict):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.values_calls = 0

        def values(self):
            self.values_calls += 1
            return super().values()

    tensors = _CountingDict({
        "x": {"shape": [1, 8, 16], "dtype": "float16", "symbolic_shape": {"dims": [{"type": "symbol", "id": "S"}, 16]}},
        "y": {"shape": [1, 8, 16], "dtype": "float16", "symbolic_shape": {"dims": [{"type": "symbol", "id": "S"}, 16]}},
    })
    graph = {
        "component_name": "model",
        "inputs": ["x"],
        "outputs": ["y"],
        "execution_order": [],
        "tensors": tensors,
        "ops": {},
        "symbolic_context": {"symbols": {"S": {"name": "seq_len", "trace_value": 8}}},
    }
    comp = SimpleNamespace(name="model", graph=graph)
    ic_a = mods["prof_mod"].InputConfig(batch_size=1, seq_len=16)
    ic_b = mods["prof_mod"].InputConfig(batch_size=1, seq_len=32)

    # keeps_fusions=True: walks tensors ONCE across multiple requests with different seq_len
    kept = PrismSolver()
    kept.keeps_fusions = True
    r1 = kept._scale_activations_to_request(comp, 1024, ic_a)
    r2 = kept._scale_activations_to_request(comp, 1024, ic_b)
    r3 = kept._scale_activations_to_request(comp, 1024, ic_a)
    assert tensors.values_calls == 1
    assert "_kept_tensor_symbols" in kept.__dict__
    assert r1 == r3

    # keeps_fusions=False: walks once within solve_smart, matches kept results, purged in finally
    tensors.values_calls = 0
    plain = PrismSolver()

    def fake_solve(self, c, prof, ic=None, serve_mode=False, mode=mods["mode_a"]):
        ra = self._scale_activations_to_request(comp, 1024, ic_a)
        rb = self._scale_activations_to_request(comp, 1024, ic_b)
        assert ra == r1 and rb == r2
        assert "_declared_tensor_symbols" in self.__dict__
        return SimpleNamespace(strategy="single_gpu", execution_door=None, kv_cache_plan=None)

    monkeypatch.setattr(PrismSolver, "solve", fake_solve)
    plain.solve_smart(SimpleNamespace(cache_path=None), SimpleNamespace(), ic_a, mode=mods["mode_a"], replan=False)
    assert tensors.values_calls == 1
    assert "_declared_tensor_symbols" not in plain.__dict__

    # Second solve_smart recomputes once
    plain.solve_smart(SimpleNamespace(cache_path=None), SimpleNamespace(), ic_a, mode=mods["mode_a"], replan=False)
    assert tensors.values_calls == 2
    assert "_declared_tensor_symbols" not in plain.__dict__



def _build_chain_graph(layer_w_mbs, act_mb: float = 6.0, seam_mb: float = 3.0):
    """Build a torch-free linear chain graph with `len(layer_w_mbs)` transformer blocks."""
    mib = 1 << 20
    bytes_per_el = 2  # float16
    ops, tensors, order, ws = {}, {}, [], {}
    seam_els = int(seam_mb * mib) // bytes_per_el
    act_els = int(act_mb * mib) // bytes_per_el
    tensors["x_in"] = {"shape": [1, seam_els], "dtype": "float16", "is_weight": False}
    prev = "x_in"
    for i, w_mb in enumerate(layer_w_mbs):
        w_key = f"model.layers.{i}.mlp.weight"
        w_bytes = int(w_mb * mib)
        ws[w_key] = w_bytes
        w_tid = f"param::{w_key}"
        tensors[w_tid] = {"shape": [w_bytes // bytes_per_el], "dtype": "float16", "is_weight": True,
                          "is_parameter": True, "weight_name": w_key}
        h_tid = f"h_{i}"
        out_tid = f"s_{i}"
        tensors[h_tid] = {"shape": [1, act_els], "dtype": "float16", "is_weight": False}
        tensors[out_tid] = {"shape": [1, seam_els], "dtype": "float16", "is_weight": False}
        u1, u2 = f"l{i}_op0", f"l{i}_op1"
        ops[u1] = {
            "op_type": "aten::linear",
            "input_tensor_ids": [prev, w_tid],
            "output_tensor_ids": [h_tid],
            "attributes": {"args": [{"type": "tensor", "tensor_id": prev}, {"type": "tensor", "tensor_id": w_tid}], "kwargs": {}},
        }
        ops[u2] = {
            "op_type": "aten::relu",
            "input_tensor_ids": [h_tid],
            "output_tensor_ids": [out_tid],
            "attributes": {"args": [{"type": "tensor", "tensor_id": h_tid}], "kwargs": {}},
        }
        order.extend([u1, u2])
        prev = out_tid
    return {
        "component_name": "model.language_model",
        "input_tensor_ids": ["x_in"],
        "output_tensor_ids": [prev],
        "execution_order": order,
        "tensors": tensors,
        "ops": ops,
    }, ws


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
@pytest.mark.parametrize("keep", [False, True])
def test_cut_wiring_reuses_normalized_graph_across_streaming_cuts(branch, keep, monkeypatch):
    """Hold _cut wiring: _try_layer_streaming_against cuts the normalized (non-raw) graph and reuses it."""
    import importlib
    from neurobrix import branch_door

    if branch == "pytorch":
        pytest.importorskip("torch")
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    MIB = 1 << 20

    m = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    struct = importlib.import_module(f"neurobrix.{branch}.prism.structure")
    prof_mod = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    norm_mod = importlib.import_module(f"neurobrix.{branch}.core.optim.passes.normalize")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    graph, ws = _build_chain_graph([17] * 10, act_mb=6, seam_mb=3)
    volta = struct.DeviceSpec(
        index=0, name="Tesla V100-SXM2-32GB", memory_mb=32501, compute_capability="7.0",
        supports_dtypes=["float32", "float16"], architecture="volta", brand=struct.DeviceBrand.NVIDIA,
    )
    comp_name = "model.language_model"
    norm_calls = []
    orig_nfc = norm_mod.normalize_for_container

    def spy_nfc(*a, **k):
        norm_calls.append((a, k))
        return orig_nfc(*a, **k)

    monkeypatch.setattr(norm_mod, "normalize_for_container", spy_nfc)
    made = []
    orig_norm_for_cut = m.PrismSolver._normalized_for_cut

    def spy_norm_for_cut(self, *a, **k):
        r = orig_norm_for_cut(self, *a, **k)
        made.append(r)
        return r

    monkeypatch.setattr(m.PrismSolver, "_normalized_for_cut", spy_norm_for_cut)

    def _mk(moe_decl=None):
        s = m.PrismSolver.__new__(m.PrismSolver)
        if keep:
            s.keeps_fusions = True
        s._needs_kv_cache = False
        s.ssd_stream_budget_mb = 0
        s._mode = "compiled" if branch == "pytorch" else "triton"
        s._input_config = prof_mod.InputConfig(batch_size=1, seq_len=16)
        s._request_sizing = {comp_name: ({}, 2, None)}
        s._component_graphs = lambda c: {comp_name: graph}
        s._flow_topology = lambda c: {"flow": {"type": "llm"}, "components": {comp_name: {}}}
        s._reentered_components = lambda c: {comp_name}
        s._resident_beside_streamed = lambda *a, **k: 0
        s._constants_store_fp64 = lambda t: False
        s._run_dtype = lambda n: "float16"
        s._attention_scratch = lambda *a, **k: None
        s._kv_min_bytes = lambda *a, **k: 0
        s._resolve_component_dtypes = lambda *a, **k: {comp_name: "float16"}
        s._moe_topology = lambda *a, **k: None
        s._moe_declaration = lambda g, c: moe_decl
        s._whole_component_mb = lambda c, n, mm, d: mm.total_bytes / MIB
        return s

    def _run(s, mb):
        cm = {comp_name: m.ComponentMemory(component_name=comp_name, weight_bytes=sum(ws.values()),
                                           activation_bytes=12 * MIB, overhead_bytes=0)}
        dev = m.DeviceState(spec=volta, device_string="cuda:0", capacity_mb=mb, budget_mb=mb)
        c = SimpleNamespace(
            get_manifest=lambda: {"model_name": "fake", "family": "llm", "components": {comp_name: {}}},
            get_shard_sizes=lambda: {comp_name: ws},
            get_neural_components=lambda: [SimpleNamespace(name=comp_name, graph=graph)],
            cache_path=None,
        )
        r = s._try_layer_streaming_against([(comp_name, cm[comp_name])], cm, [dev], {comp_name: ws},
                                           SimpleNamespace(devices=[volta]), c, usable_mb=mb)
        assert r is not None, s._layer_streaming_declined
        return repr(s._layer_stream_partitions[comp_name])

    # Dense case: 1 normalization across 3 budgets, never raw graph, identical to fresh solvers
    s = _mk(moe_decl=None)
    shared = [_run(s, x) for x in (90.0, 70.0, 120.0)]
    assert len(norm_calls) == 1
    assert made[0] is not graph
    assert len(made) >= 3 and len({id(g) for g in made}) == 1
    assert shared == [_run(_mk(moe_decl=None), x) for x in (90.0, 70.0, 120.0)]
    assert len(set(shared)) > 1

    # Declared-MoE case: _fused_as_declared is used once and normalize_for_container runs once with family=""
    norm_calls.clear()
    made.clear()
    fused_calls = []
    fused_marker = copy.deepcopy(graph)
    fused_marker["_fused_moe_marker"] = True
    s_moe = _mk(moe_decl=True)
    monkeypatch.setattr(s_moe, "_fused_as_declared", lambda g, d: (fused_calls.append(d) or fused_marker))
    moe_shared = [_run(s_moe, x) for x in (90.0, 70.0, 120.0)]
    assert len(norm_calls) == 1
    assert norm_calls[0][0][0] is fused_marker
    assert norm_calls[0][0][2] == ""
    assert len(fused_calls) >= 1
    assert made[0] is not graph
    assert len(made) >= 3 and len({id(g) for g in made}) == 1
    assert len(set(moe_shared)) > 1
