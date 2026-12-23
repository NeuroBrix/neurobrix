"""A stretch of a streamed component whose activations alone are over the rung runs in slices of a
token axis, and answers what it answers whole.

The case: SANA-Video_2B_720p's transformer on the 16 GB V100 profile, triton and
triton-sequential, at the 4 096 / 6 144 / 8 192 rungs - refused after the guidance split ("activations
alone peak at ... This needs a smaller batch or context"), its linear-attention blocks holding the
whole video's tokens at once. Prism now plans such a stretch in PASSES along the axis
(pytorch/prism/chunked_region.py `plan_region`): a contraction over the axis (the linear attention's
K^T V) is summed over the slices and fed whole to the next pass, every other S-carrying tensor is
computed one slice at a time. The plan records each stretch (`Partition.chunks`,
`Plan.layer_stream_chunks`); the strategy runs it as one piece (`ChunkedPiece`).

Held here, on the CPU, with the real `GraphExecutor` and the real `LayerStreamingStrategy`, in the
two torch engines, over a graph shaped like that block (a seam from the piece before it, a K^T V
contraction over the tokens, its product with Q, a residual):

  * the sliced piece returns the whole run's output within float32 summation tolerance, at the
    build length and at a length far from it whose last slice is shorter;
  * the partitioner refuses on the activations without the token split and places with it,
    recording the stretch, its slice, its passes and a peak under the budget;
  * a stretch the plan names that is not one of the plan's pieces is refused by name.

Injections (seen red, then restored green - STATE.md of the op_tiler campaign):
  A. `ChunkedPiece.run` keeps the last slice's contraction instead of the sum -> the value test red.
  B. `plan_region` does not lift a contraction's readers to a later pass -> the value test red
     (the product reads a partial K^T V) - and the pass count no longer matches the plan.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg<->runtime import cycle)
from neurobrix import branch_door
from neurobrix.core.optim.passes.normalize import graph_fingerprint
from neurobrix.pytorch.prism.chunked_region import TokenAxis, plan_region
from neurobrix.pytorch.prism.layer_partition import LayerPartitioner
from neurobrix.core.runtime.graph_executor import GraphExecutor
from tests._no_device import triton_device

pytestmark = pytest.mark.usefixtures("branch_side")   # the engine reads its vendor file on a chosen side

B, T_BUILD, D = 2, 6, 8        # D over 4: a product of 4 rows or fewer is stored in 32 bits whatever the contract
COMPONENT = "transformer"
S0 = {"type": "symbol", "id": "s0", "trace": B}
S1 = {"type": "symbol", "id": "s1", "trace": T_BUILD}
X = "input::hidden_states"


def _t(tid, shape, sym, **kw):
    d = {"tensor_id": tid, "shape": shape, "dtype": "float32", "device": "cpu",
         "is_parameter": False, "is_input": False, "weight_name": None, "input_name": None,
         "output_name": None, "symbolic_shape": {"dims": sym, "concrete": shape}}
    d.update(kw)
    return d


def _ref(tid):
    return {"type": "tensor", "tensor_id": tid}


def _s(v):
    return {"type": "scalar", "value": v}


def _op(uid, typ, args):
    ins = [a["tensor_id"] for a in args if isinstance(a, dict) and a.get("type") == "tensor"]
    kw = {"alpha": 1} if typ == "aten::add" else {}
    return {"op_uid": uid, "op_type": typ, "input_tensor_ids": ins,
            "output_tensor_ids": [uid + "::out_0"], "attributes": {"args": args, "kwargs": kw}}


def _graph():
    """h = x*wp (the piece before) | q = h*wq; kv = q^T @ h (over the tokens); y = q @ kv;
    z = y + h; out = z*wo - a linear-attention block fed by a seam."""
    bsd, bds, bdd = [B, T_BUILD, D], [B, D, T_BUILD], [B, D, D]
    sbsd, sbds, sbdd = [S0, S1, D], [S0, D, S1], [S0, D, D]
    tensors = {X: _t(X, bsd, sbsd, is_input=True, input_name="hidden_states")}
    for w in ("wp", "wq", "wo"):
        tensors["param::" + w] = _t("param::" + w, [D], [D], is_parameter=True, weight_name=w)
    ops = {}

    def add(uid, typ, args, shape, sym, **kw):
        ops[uid] = _op(uid, typ, args)
        tensors[uid + "::out_0"] = _t(uid + "::out_0", shape, sym, **kw)
        return uid + "::out_0"

    h = add("aten.mul::0", "aten::mul", [_ref(X), _ref("param::wp")], bsd, sbsd)
    q = add("aten.mul::1", "aten::mul", [_ref(h), _ref("param::wq")], bsd, sbsd)
    qt = add("aten.transpose::0", "aten::transpose", [_ref(q), _s(1), _s(2)], bds, sbds)
    kv = add("aten.bmm::0", "aten::bmm", [_ref(qt), _ref(h)], bdd, sbdd)
    y = add("aten.bmm::1", "aten::bmm", [_ref(q), _ref(kv)], bsd, sbsd)
    z = add("aten.add::0", "aten::add", [_ref(y), _ref(h)], bsd, sbsd)
    add("aten.mul::2", "aten::mul", [_ref(z), _ref("param::wo")], bsd, sbsd, output_name="sample")
    return {
        "component_name": COMPONENT, "format": "tensor_dag", "version": "0.1",
        "torch_dtype": "float32", "tensors": tensors, "ops": ops,
        "execution_order": list(ops), "input_tensor_ids": [X],
        "output_tensor_ids": ["aten.mul::2::out_0"],
        "symbolic_context": {"symbols": {
            "s0": {"name": "batch", "trace_value": B, "source": f"{X}::dim_0"},
            "s1": {"name": "seq_len", "trace_value": T_BUILD, "source": f"{X}::dim_1"}},
            "expressions": {}},
    }


torch.manual_seed(0)
WEIGHTS = {w: torch.randn(D) for w in ("wp", "wq", "wo")}
FIRST, LAST = "aten.mul::1", "aten.mul::2"


class _CpuExecutor(GraphExecutor):
    """The real executor; only where its weights come from is replaced (no container on disk).
    Weights are taken by reference from the lender when it holds them, as `_borrow` does."""

    loads = 0

    def load_weights(self, nbx_path, component, *args, **kwargs):
        lender = getattr(getattr(self, "_borrow_from", None), "_weights", None)
        if lender:
            self._weights = dict(lender)
        else:
            type(self).loads += 1
            self._weights = dict(WEIGHTS)
        self._weights_loaded = True

    @staticmethod
    def non_block_keys(nbx_path, component):
        return set()

    def load_flow_read_weights(self, nbx_path, component, shard_map=None, keys=None):
        return 0


def _strategy(mode):
    """The layer streaming of the branch `mode` runs, its weights the test's."""
    class _Strategy(branch_door.module("strategies", "layer_streaming", mode=mode).LayerStreamingStrategy):
        def _nbx_path(self, component_name):
            return "<no container: weights come from the test>"
    return _Strategy


def _executor(mode):
    ex = _CpuExecutor(family="image", vendor="nvidia", arch="volta", device="cpu",
                      dtype="float32", mode=mode)
    ex.load_graph_from_dict(_graph())
    return ex


def _passes():
    return len(plan_region(*_region())[0].passes)


def _region():
    ax = TokenAxis(_graph(), "s1")
    return ax, ax.index[FIRST], ax.index[LAST]


def _streamed(mode, chunk):
    base = _executor(mode)
    normalize = branch_door.module("core.optim.passes", "normalize", mode=mode)     # the mode's branch's planner's
    cut = normalize.normalize_for_branch(base._dag, base.mode, base.family, declared_moe=None)
    order = cut["execution_order"]
    ctx = SimpleNamespace(
        component_executors={COMPONENT: base}, topology={"components": {COMPONENT: {}}},
        layer_segments={COMPONENT: [[order[0], order[0]], [FIRST, LAST]]},
        layer_graphs={COMPONENT: graph_fingerprint(cut)},
        layer_moe={},
        layer_chunks={COMPONENT: [chunk]},
    )
    return _strategy(mode)(ctx, "layer_streaming")


def _chunk(slice_):
    return {"first_op": FIRST, "last_op": LAST, "symbol": "s1", "slice": slice_,
            "count": -(-T_BUILD // slice_), "passes": _passes(), "peak_bytes": 0}


def test_the_stretch_plans_two_passes_the_contraction_between_them():
    plan, why = plan_region(*_region())
    assert plan is not None, why
    assert len(plan.passes) == 2 and plan.contractions == ["aten.bmm::0::out_0"], plan
    assert "aten.bmm::1" in plan.passes[1].ops and "aten.bmm::1" not in plan.passes[0].ops


@pytest.mark.parametrize("mode", ["sequential", "compiled"])
def test_the_sliced_stretch_returns_what_the_whole_one_does(mode):
    whole = _executor(mode)
    whole.load_weights(None, COMPONENT)
    strategy = _streamed(mode, _chunk(2))
    for seq_len in (T_BUILD, 4 * T_BUILD + 1):      # the build, and far from it, a short last slice
        x = torch.randn(B, seq_len, D)
        want = whole.run({"hidden_states": x})
        got = strategy.execute_component(COMPONENT, "loop", {"hidden_states": x})
        assert sorted(got) == sorted(want) == ["sample"]
        assert tuple(got["sample"].shape) == (B, seq_len, D)
        torch.testing.assert_close(got["sample"], want["sample"], rtol=1e-5, atol=1e-5,
                                   msg=lambda m: f"{mode}, T={seq_len}: {m}")


def test_a_planned_stretch_that_is_not_a_piece_is_refused_by_name():
    chunk = dict(_chunk(2), first_op="aten.transpose::0")
    strategy = _streamed("sequential", chunk)
    with pytest.raises(RuntimeError, match=r"aten\.transpose::0.*not one of its pieces"):
        strategy.execute_component(COMPONENT, "loop", {"hidden_states": torch.randn(B, 5, D)})


def test_a_plan_priced_on_other_passes_is_refused():
    strategy = _streamed("sequential", dict(_chunk(2), passes=_passes() + 1))
    with pytest.raises(RuntimeError, match=r"priced .* pass"):
        strategy.execute_component(COMPONENT, "loop", {"hidden_states": torch.randn(B, 5, D)})


def _partitioner(token_split, seq):
    sizes = {w: D * 4 for w in WEIGHTS}
    return LayerPartitioner(_graph(), sizes, symbol_map={"s0": B, "s1": seq},
                            compute_dtype_bytes=4, token_split=token_split)


def test_the_partitioner_slices_the_stretch_only_when_the_activations_refuse():
    seq = 4096
    whole_peak = max(_partitioner(False, seq).live_activation_curve())
    budget = whole_peak * 3 // 4 + 3 * D * 4          # under the whole stretch, over a slice of it
    plain = _partitioner(False, seq).partition(budget)
    assert not plain.fits and "activations alone" in plain.refusal, plain.refusal
    part = _partitioner(True, seq).partition(budget)
    assert part.fits, part.refusal
    assert len(part.chunks) == 1, part.chunks
    c = part.chunks[0]
    assert c["symbol"] == "s1" and 1 <= c["slice"] < seq and c["count"] == -(-seq // c["slice"])
    assert c["passes"] == 2 and c["peak_bytes"] <= budget
    assert part.peak_resident_bytes <= budget
    # the stretch is one piece of its own
    assert [c["first_op"], c["last_op"]] in [[s.first_op, s.last_op] for s in part.segments]


class _Holder:
    def __init__(self):
        self.registered = []

    def register_op_uid_interceptors(self, interceptors, groups=(), planned=()):
        self.registered.append((sorted(interceptors), list(planned)))


def test_a_planned_band_inside_a_sliced_stretch_is_refused_and_one_outside_reaches_the_holder():
    """Prism drops a sliced stretch's op-level tiling (`OpLevelTilingPlan.drop_ops`): a planned band
    inside it reaching the piece is a plan the budget was not accepted under. An unplanned
    interceptor inside (an in-place reuse proven on the whole graph) is not run on the passes; one
    outside the stretch goes to the piece's own executor.

    Injection (seen red, then restored green, 2026-10-05): the refusal's `hit` emptied -> the
    planned band is accepted."""
    from neurobrix.pytorch.strategies.chunked_piece import ChunkedPiece
    holder = _Holder()
    piece = ChunkedPiece(_graph(), holder, _chunk(2), lambda g, lender: None)
    with pytest.raises(RuntimeError, match=r"plan tiles \['aten\.bmm::1'\] inside the stretch"):
        piece.register_op_uid_interceptors({"aten.bmm::1": print}, planned=["aten.bmm::1"])
    piece.register_op_uid_interceptors({"aten.bmm::1": print, "aten.mul::0": print},
                                       planned=["aten.mul::0"])
    assert holder.registered == [(["aten.mul::0"], ["aten.mul::0"])], holder.registered


def test_drop_ops_removes_every_planned_entry_touching_the_stretch():
    """Injection (seen red, then restored green, 2026-10-05): residual chains kept whole -> the
    chain through the stretch's op survives."""
    from neurobrix.core.module.tiling_engine import OpLevelTilingPlan
    p = OpLevelTilingPlan("c")
    p.fusion_pairs = [("a", "b", {}), ("c", "d", {})]
    p.tiled_ops = [("b", {}), ("e", {})]
    p.residual_chains = [{"fork_uid": "f", "merge_uid": "g", "chain_uids": ["b"]},
                         {"fork_uid": "h", "merge_uid": "i", "chain_uids": []}]
    p.conv3d_chunks = ["b", "j"]
    assert p.drop_ops({"b"}) == 4
    assert [e[0] for e in p.fusion_pairs] == ["c"] and [e[0] for e in p.tiled_ops] == ["e"]
    assert [r["fork_uid"] for r in p.residual_chains] == ["h"] and p.conv3d_chunks == ["j"]
    assert p.drop_ops({"zzz"}) == 0


@pytest.mark.parametrize("mode", ["sequential", "compiled"])
def test_a_contraction_s_slices_are_summed_in_the_engine_s_accumulator(mode, monkeypatch):
    """K^T V computes in bf16 on the pass, as on a card. The engine would store its partial at bf16, narrower than the
    accumulator the pass executor's DtypeEngine names (`accumulation_dtype`: float32 for a half partial),
    so its producer is pinned at that width (`GraphExecutor.pin_fp32_ops`) before the pass first launches: every
    partial summed is unrounded float32, each slice runs once, and the sum is stored once in the op's own bf16 -
    as the whole op, accumulating inside and rounding once. A partial rounded at bf16 before the sum rounds once per
    slice: one value of 200 off by 0.096 (one bf16 step at that magnitude) against the whole run.

    Injections (seen red, then restored green):
      2026-10-05: `ChunkedPiece.run` takes the partial's dtype as the accumulator instead of asking the
        executor -> the accumulator assertion red.
      2026-10-21: no pin (`_settle_sums` pins nothing) -> bf16 partials summed -> the partial-dtype
        assertion red in both engines; before the pin existed the value assertion was red in
        sequential (max 0.0957 > 0.05)."""
    from neurobrix.pytorch.core.dtype import engine as DE
    from neurobrix.pytorch.strategies import chunked_piece as CP
    # placed as on a card: the host's fp32 rule would leave no half partial to sum
    monkeypatch.setattr(DE, "compute_dtype_for_placement", lambda device, dtype: dtype)
    seen = {"acc": [], "store": []}
    real_acc, real_store = CP.accumulate, CP.store

    def acc(a, part, dtype):
        seen["acc"].append((part.dtype, dtype))
        return real_acc(a, part, dtype)

    def store(a, dtype):
        out = real_store(a, dtype)
        seen["store"].append((a.dtype, out.dtype))
        return out
    monkeypatch.setattr(CP, "accumulate", acc)
    monkeypatch.setattr(CP, "store", store)
    half = "bfloat16"
    weights = {w: v.to(torch.bfloat16) for w, v in WEIGHTS.items()}
    monkeypatch.setitem(globals(), "WEIGHTS", weights)
    monkeypatch.setattr(sys.modules[__name__], "_graph", lambda _g=_graph: _half_graph_of(_g, half))

    def ex(m):
        e = _CpuExecutor(family="image", vendor="nvidia", arch="volta", device="cpu",
                         dtype=half, mode=m)
        e.load_graph_from_dict(_graph())
        return e
    monkeypatch.setattr(sys.modules[__name__], "_executor", ex)
    whole = ex(mode)
    whole.load_weights(None, COMPONENT)
    x = torch.randn(B, 4 * T_BUILD + 1, D).to(torch.bfloat16)
    want = whole.run({"hidden_states": x})
    sums = []
    real_run = GraphExecutor.run
    monkeypatch.setattr(GraphExecutor, "run", lambda self, *a, **k: (
        sums.append(self._plan_fp32_pins) if "aten.bmm::0" in self._dag["ops"] else None, real_run(self, *a, **k))[1])
    got = _streamed(mode, _chunk(2)).execute_component(COMPONENT, "loop", {"hidden_states": x})
    assert sums == [{"aten.bmm::0"}] * 13, sums              # 25 rows in slices of 2: each launched once, and pinned
    assert seen["acc"], "the stitch summed no contraction"
    assert {p for p, _ in seen["acc"]} == {torch.float32}, seen["acc"]
    assert {d for _, d in seen["acc"]} == {torch.float32}, seen["acc"]
    assert seen["store"] and set(seen["store"]) == {(torch.float32, torch.bfloat16)}, seen["store"]
    assert got["sample"].dtype == want["sample"].dtype == torch.bfloat16
    torch.testing.assert_close(got["sample"].float(), want["sample"].float(), rtol=5e-2, atol=5e-2)


def _half_graph_of(make, name):
    g = make()
    g["torch_dtype"] = name
    for t in g["tensors"].values():
        t["dtype"] = name
    return g


def _on_card(monkeypatch, half):
    """The test's graph and weights in `half` on card 0, for the Triton modes."""
    from nbxtensor import Tensor
    card = lambda t: Tensor.from_numpy(t.to(torch.float16).numpy())
    monkeypatch.setitem(globals(), "WEIGHTS", {w: card(v) for w, v in WEIGHTS.items()})
    monkeypatch.setattr(sys.modules[__name__], "_graph", lambda _g=_graph: _half_graph_of(_g, half))

    def ex(m):
        e = _CpuExecutor(family="image", vendor="nvidia", arch="volta", device="cuda:0",
                         dtype=half, mode=m)
        e.load_graph_from_dict(_graph())
        return e
    monkeypatch.setattr(sys.modules[__name__], "_executor", ex)
    return ex, card


@pytest.mark.skipif(not triton_device(), reason="the Triton modes live on a card")
@pytest.mark.parametrize("safe", [False, True], ids=["fp32_stored", "half_stored"])
@pytest.mark.parametrize("mode", ["triton", "triton_sequential"])
def test_the_triton_stitch_sums_at_the_accumulator_and_stores_the_op_s_own_dtype(mode, safe, monkeypatch, declared_profile):
    """The same stitch in the two Triton modes (R30), fp16 on the card: every partial summed is at the
    accumulator's width the TritonDtypeEngine names (`accumulation_dtype`, which reads the triton.language
    dtype a Tensor hands), the sum is stored once in the dtype the engine gave the op unpinned, and
    the piece answers what the whole stretch answers. On V100 fp16 this graph's K^T V comes fp32
    already - the matmul store rule - and no pin is set; under a contract that stores half (`safe`) it is pinned
    before its first launch, each slice launched once.

    Injection (seen red, then restored green, 2026-10-21): `accumulation_dtype` on `DType(dtype)`
    as on main -> "triton.language.float32 is not a valid DType" at the first partial, both modes."""
    from nbxtensor.tuning import axis_slices as CP      # the library's stitch, which the Triton branch's piece calls
    from nbxtensor.dtype.nbx_dtype import parse_dtype
    name = lambda d: parse_dtype(d).name
    seen = {"acc": [], "store": []}
    real_acc, real_store = CP.accumulate, CP.store

    def acc(a, part, dtype):
        seen["acc"].append((name(part.dtype), name(dtype)))
        return real_acc(a, part, dtype)

    def store(a, dtype):
        out = real_store(a, dtype)
        seen["store"].append((name(a.dtype), name(out.dtype)))
        return out
    monkeypatch.setattr(CP, "accumulate", acc)
    monkeypatch.setattr(CP, "store", store)
    from neurobrix.core.runtime import precision_contract
    monkeypatch.setattr(precision_contract, "resolve", lambda *a, **k: (safe, frozenset(), frozenset()))
    ex, card = _on_card(monkeypatch, "float16")
    whole = ex(mode)
    whole.load_weights(None, COMPONENT)
    whole.run({"hidden_states": card(torch.randn(B, T_BUILD, D))})
    kv = whole.tensors_of_last_run(["aten.bmm::0::out_0"]).get("aten.bmm::0::out_0")
    x = torch.randn(B, 4 * T_BUILD + 1, D)
    want = whole.run({"hidden_states": card(x)})["sample"].numpy().astype("float64")
    sums = []
    real_run = GraphExecutor.run
    monkeypatch.setattr(GraphExecutor, "run", lambda self, *a, **k: (
        sums.append(self._plan_fp32_pins) if "aten.bmm::0" in self._dag["ops"] else None, real_run(self, *a, **k))[1])
    got = _streamed(mode, _chunk(2)).execute_component(COMPONENT, "loop", {"hidden_states": card(x)})["sample"]
    assert seen["acc"], "the stitch summed no contraction"
    assert set(seen["acc"]) == {("float32", "float32")}, seen["acc"]     # the partial at the accumulator
    assert sums == [{"aten.bmm::0"} if safe else set()] * 13, sums      # 25 rows in slices of 2, each launched once
    assert {s for _, s in seen["store"]} == {"float16" if safe else "float32"}, seen["store"]
    if kv is not None:                                                  # stored in the op's own dtype
        assert {s for _, s in seen["store"]} == {name(kv.dtype)}, (seen["store"], kv.dtype)
    import numpy as np
    np.testing.assert_allclose(got.numpy().astype("float64"), want, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("mode", ["sequential", "compiled", "triton", "triton_sequential"])
def test_a_pinned_op_computes_and_keeps_fp32_from_the_next_run(mode, monkeypatch, request):
    """`GraphExecutor.pin_fp32_ops` in every mode: the op's output, half before, is fp32 from the next
    run on - compiled and triton rebuild their sequence with the pin, triton-sequential and
    sequential resolve it through the contract (`precision_contract`) at the run.

    Injection (seen red, then restored green, 2026-10-21): `precision_contract` returns the resolved
    contract without the plan's pins -> the output stays half in the four modes."""
    from neurobrix.pytorch.core.dtype import engine as DE
    if mode.startswith("triton"):
        if not triton_device():
            pytest.skip("the Triton modes live on a card")
        request.getfixturevalue("declared_profile")      # a Triton sequence runs under the declared profile, on a card
        ex, card = _on_card(monkeypatch, "float16")
        half, x = "float16", card(torch.randn(B, T_BUILD, D))
        from nbxtensor.dtype.nbx_dtype import parse_dtype
        name = lambda d: parse_dtype(d).name
    else:
        monkeypatch.setattr(DE, "compute_dtype_for_placement", lambda device, dtype: dtype)
        weights = {w: v.to(torch.bfloat16) for w, v in WEIGHTS.items()}
        monkeypatch.setitem(globals(), "WEIGHTS", weights)
        monkeypatch.setattr(sys.modules[__name__], "_graph", lambda _g=_graph: _half_graph_of(_g, "bfloat16"))

        def ex(m):
            e = _CpuExecutor(family="image", vendor="nvidia", arch="volta", device="cpu",
                             dtype="bfloat16", mode=m)
            e.load_graph_from_dict(_graph())
            return e
        half, x = "bfloat16", torch.randn(B, T_BUILD, D).to(torch.bfloat16)
        name = lambda d: str(d).replace("torch.", "")
    q = FIRST + "::out_0"                 # an elementwise op: half under the half compute dtype
    e = ex(mode)
    e.protect_tensor_id(q)
    e.load_weights(None, COMPONENT)
    e.run({"hidden_states": x})
    before = e.tensors_of_last_run([q])[q]
    assert name(before.dtype) == half, before.dtype
    e.pin_fp32_ops({FIRST})
    e.run({"hidden_states": x})
    after = e.tensors_of_last_run([q])[q]
    assert name(after.dtype) == "float32", after.dtype
    to64 = (lambda t: t.numpy().astype("float64")) if mode.startswith("triton") else (lambda t: t.double().numpy())
    import numpy as np
    np.testing.assert_allclose(to64(after), to64(before), rtol=2e-2, atol=2e-2)
    # what a mode builds and keeps (a sequence in the compiled modes, nothing in the sequential ones)
    built = lambda: (id(getattr(e, "_triton_seq", None)), id(getattr(e, "_compiled_seq", None)), e._interceptors_dirty)
    before = built()
    e.pin_fp32_ops({FIRST})                                      # the same pins: nothing is built again
    assert built() == before
    e.pin_fp32_ops(())                                           # a request whose ops need none
    e.run({"hidden_states": x})
    assert name(e.tensors_of_last_run([q])[q].dtype) == half


def _linear_graph(name, make):
    """The block (`make`) with q a linear of h by a [D, D] weight (`param::wl`), every tensor at `name`."""
    g = _half_graph_of(make, name)
    g["ops"][FIRST] = dict(g["ops"][FIRST], op_type="aten::linear",
                           input_tensor_ids=["aten.mul::0::out_0", "param::wl"],
                           attributes={"args": [_ref("aten.mul::0::out_0"), _ref("param::wl")], "kwargs": {}})
    g["tensors"]["param::wl"] = dict(_t("param::wl", [D, D], [D, D], is_parameter=True, weight_name="wl"), dtype=name)
    return g


@pytest.mark.parametrize("mode", ["sequential", "compiled"])
def test_the_precision_pin_of_a_sliced_stretch_never_reaches_an_op_that_reads_a_weight(mode, monkeypatch):
    """The pin a sliced stretch sets (`ChunkedPiece._settle_sums`) names the producers of the contractions
    it sums over the token slices. A contraction over the axis reads two operands that carry it
    (`chunked_region._rule_matmul`); a weight never does, so a linear over a weight is sliced, never summed, and
    never pinned. A quantized weight (`--quantize-weights`) therefore never receives the fp32 activation of that pin;
    one a vendor pin hands it runs its GEMM in fp32 (`weight_quant.int8_gemm_route`)."""
    from neurobrix.pytorch.core.dtype import engine as DE
    monkeypatch.setattr(DE, "compute_dtype_for_placement", lambda device, dtype: dtype)
    half = "bfloat16"
    weights = {w: v.to(torch.bfloat16) for w, v in WEIGHTS.items()}
    weights["wl"] = torch.randn(D, D).to(torch.bfloat16)
    monkeypatch.setitem(globals(), "WEIGHTS", weights)
    monkeypatch.setattr(sys.modules[__name__], "_graph", lambda _g=_graph: _linear_graph(half, _g))
    ax = TokenAxis(_graph(), "s1")
    plan, why = plan_region(ax, ax.index[FIRST], ax.index[LAST])
    assert plan is not None, why
    assert plan.contractions == ["aten.bmm::0::out_0"] and FIRST in plan.passes[0].ops

    def ex(m):
        e = _CpuExecutor(family="image", vendor="nvidia", arch="volta", device="cpu", dtype=half, mode=m)
        e.load_graph_from_dict(_graph())
        return e
    monkeypatch.setattr(sys.modules[__name__], "_executor", ex)
    pinned = []
    real_pin = GraphExecutor.pin_fp32_ops
    monkeypatch.setattr(GraphExecutor, "pin_fp32_ops",
                        lambda self, uids: pinned.append(set(uids)) or real_pin(self, uids))
    whole = ex(mode)
    whole.load_weights(None, COMPONENT)
    x = torch.randn(B, 4 * T_BUILD + 1, D).to(torch.bfloat16)
    want = whole.run({"hidden_states": x})
    got = _streamed(mode, _chunk(2)).execute_component(COMPONENT, "loop", {"hidden_states": x})
    assert pinned == [{"aten.bmm::0"}], pinned                      # the contraction alone
    reads = set(_graph()["ops"]["aten.bmm::0"]["input_tensor_ids"])
    assert not any(_graph()["tensors"][t].get("is_parameter") for t in reads)
    torch.testing.assert_close(got["sample"].float(), want["sample"].float(), rtol=5e-2, atol=5e-2)
