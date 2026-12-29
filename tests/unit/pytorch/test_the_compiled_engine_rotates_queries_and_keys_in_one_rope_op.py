"""The compiled engine rotates a layer's queries and keys in one RoPE op instead of the rotate_half chain.

A graph that spells RoPE out (per side: slice, slice, neg, cat, mul, mul, add) ran 14 ops a layer under --compiled.
`CompiledSequence.compile` now applies the RoPE fusion (core/optim/passes/rope_fusion.py, the one the Triton sequence
applies): each Q/K pair reading one (cos, sin) pair becomes one `custom::rope_fused` op, which the PyTorch branch
computes as the chain computes it, each product and sum rounded once in the chain's dtype. The plan-time normalizer
applies the same pass for `compiled`, none for `sequential` (the op-by-op oracle), and NBX_DISABLE_ROPE_FUSION=1
keeps the chain on every side. Plan and sequence ask one rule (`apply_sequence_rope_fusion`): an fp32 pin keeps its
pair's chain on both sides, and a range census (active, or one the run will enroll) keeps every chain on both.

The graphs and tensors are invented (random q / k / cos / sin), never a vendor's output.

What these tests do if the code is wrong: a sequence or a normalizer that keeps the chain is red on the structural
cells; a pass that fuses a shared intermediate, another layout, an off-centre cut, another cat dim, a scaled add, a
lone branch or a blocked op is red on the guard cells; a rotation with a flipped sign, swapped halves or another
rounding is red on the numeric cells; a gate not honoured is red on the gate cells; a plan of an unrecorded float16
component (normalized from its container, or cut by layer streaming) that fuses a chain its measured run keeps is red
on the unrecorded cells; a plan that installs a census while a calibration runs is red on the calibration cells.
"""
from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from neurobrix.core.dtype import calibration as _cal  # noqa: E402
from neurobrix.core.optim.passes.rope_fusion import FUSED_OP, fuse_rope_ops  # noqa: E402
from neurobrix.core.runtime.precision_contract import FLAG_ENV, measured_by_this_run  # noqa: E402
from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_branch  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence  # noqa: E402
from neurobrix.pytorch.kernels.ops.fusion_store_torch import fused_rope  # noqa: E402

B, HQ, HK, S, D = 2, 4, 2, 5, 8          # GQA: more query heads than key heads
HALF = D // 2
INT64_MAX = 9223372036854775807
GATE = "NBX_DISABLE_ROPE_FUSION"


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _s(v):
    return {"type": "scalar", "value": v}


def _op(op_type, inputs, out, args=None, kwargs=None):
    return {"op_type": op_type, "input_tensor_ids": list(inputs), "output_tensor_ids": [out],
            "attributes": {"args": args if args is not None else [_t(i) for i in inputs], "kwargs": kwargs or {}}}


def _branch(ops, side, x, cos, sin, left_end=HALF, slice_dim=3, cat_dim=-1, add_args=(), right_start=HALF):
    """The rotate_half chain on `x`: add(mul(x, cos), mul(cat([neg(x[..., D/2:]), x[..., :D/2]]), sin))."""
    p = f"t::{side}"
    ops[f"aten.mul::{side}c"] = _op("aten::mul", [x, cos], f"{p}_xc")
    ops[f"aten.slice::{side}l"] = _op("aten::slice", [x], f"{p}_l",
                                      args=[_t(x), _s(slice_dim), _s(0), _s(left_end), _s(1)])
    ops[f"aten.slice::{side}r"] = _op("aten::slice", [x], f"{p}_r",
                                      args=[_t(x), _s(slice_dim), _s(right_start), _s(INT64_MAX), _s(1)])
    ops[f"aten.neg::{side}"] = _op("aten::neg", [f"{p}_r"], f"{p}_n")
    ops[f"aten.cat::{side}"] = _op("aten::cat", [f"{p}_n", f"{p}_l"], f"{p}_rot",
                                   args=[{"type": "tensor_tuple", "tensor_ids": [f"{p}_n", f"{p}_l"]}, _s(cat_dim)])
    ops[f"aten.mul::{side}s"] = _op("aten::mul", [f"{p}_rot", sin], f"{p}_rs")
    ops[f"aten.add::{side}"] = _op("aten::add", [f"{p}_xc", f"{p}_rs"], f"{p}_out",
                                   args=[_t(f"{p}_xc"), _t(f"{p}_rs")] + list(add_args),
                                   kwargs=({} if add_args else {"alpha": 1}))
    return f"{p}_out"


def _dag(layers=1, rank=4, lone=False, cat_reader=False, **chain):
    """q, k, cos, sin inputs; per layer the Q and K chains reading one (cos, sin) pair; each output read by a neg."""
    ops, outs = {}, []
    sides = ["q"] if lone else ["q", "k"]
    for n in range(layers):
        for side in sides:
            out = _branch(ops, f"{side}{n}", f"input::{side}", f"input::cos{n}", f"input::sin{n}", **chain)
            ops[f"aten.neg::{side}{n}_read"] = _op("aten::neg", [out], f"{out}_read")
            outs.append(f"{out}_read")
    if cat_reader:                                   # an op outside the chains reads the Q chain's cat
        ops["aten.neg::cat_read"] = _op("aten::neg", ["t::q0_rot"], "t::cat_read")
        outs.append("t::cat_read")
    if rank == 4:
        shape = {"q": [B, HQ, S, D], "k": [B, HK, S, D], "cos": [1, 1, S, D]}
    else:                                            # the packed [S, H, D] layout
        shape = {"q": [S, HQ, D], "k": [S, HK, D], "cos": [S, 1, D]}
    tensors = {"input::q": {"shape": shape["q"], "dtype": "float32"},
               "input::k": {"shape": shape["k"], "dtype": "float32"}}
    for n in range(layers):
        tensors[f"input::cos{n}"] = {"shape": shape["cos"], "dtype": "float32"}
        tensors[f"input::sin{n}"] = {"shape": shape["cos"], "dtype": "float32"}
    for side in sides:
        for n in range(layers):
            tensors[f"t::{side}{n}_out"] = {"shape": shape[side], "dtype": "float32"}
    inputs = [t for t in tensors if t.startswith("input::")]
    return {"component_name": "toy", "torch_dtype": "float32", "input_tensor_ids": inputs,
            "output_tensor_ids": outs, "symbolic_context": {"symbols": {}}, "tensors": tensors,
            "ops": ops, "execution_order": list(ops)}


def _chain_uids(layer):
    """The 14 ops of one layer's Q and K chains."""
    return [f"aten.{kind}::{side}{layer}{tag}" for side in "qk" for kind, tag in (
        ("mul", "c"), ("slice", "l"), ("slice", "r"), ("neg", ""), ("cat", ""), ("mul", "s"), ("add", ""))]


def _chain(x, cos, sin):
    """The ATen chain the graph spells: add(mul(x, cos), mul(cat([neg(x2), x1], -1), sin))."""
    rot = torch.cat([torch.neg(x[..., HALF:]), x[..., :HALF]], -1)
    return torch.add(torch.mul(x, cos), torch.mul(rot, sin))


def _inputs(seed, layers=1, dtype=torch.float32, table_dtype=None, cos_batch=1):
    g = torch.Generator().manual_seed(seed)
    feeds = {"input::q": torch.randn(B, HQ, S, D, generator=g).to(dtype),
             "input::k": torch.randn(B, HK, S, D, generator=g).to(dtype)}
    for n in range(layers):
        angles = torch.randn(cos_batch, 1, S, HALF, generator=g)
        angles = torch.cat([angles, angles], -1)
        feeds[f"input::cos{n}"] = angles.cos().to(table_dtype or dtype)
        feeds[f"input::sin{n}"] = angles.sin().to(table_dtype or dtype)
    return feeds


def _run(dag, feeds):
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()
    seq.bind_weights({})
    seq.bind_inputs(feeds)
    seq.run()
    return seq, seq.gather_outputs(list(dag["output_tensor_ids"]))


# -- (1) the sequence fuses each Q/K pair into one op and computes what the chain computed ---------------------------

def test_the_compiled_sequence_fuses_each_layer_s_pair_into_one_rope_op():
    dag = _dag(layers=2)
    feeds = _inputs(0, layers=2)
    seq, outs = _run(dag, feeds)
    assert [op.op_type for op in seq._ops] == [FUSED_OP, "aten::neg", "aten::neg", FUSED_OP, "aten::neg", "aten::neg"]
    fused = dag["ops"]["custom.rope_fused::0"]
    assert fused["input_tensor_ids"] == ["input::q", "input::k", "input::cos0", "input::sin0"]
    assert fused["output_tensor_ids"] == ["t::q0_out", "t::k0_out"]
    assert not any(u.startswith(("aten.slice", "aten.cat", "aten.mul", "aten.add")) for u in dag["execution_order"])
    for n in range(2):
        cos, sin = feeds[f"input::cos{n}"], feeds[f"input::sin{n}"]
        for side in "qk":
            ref = torch.neg(_chain(feeds[f"input::{side}"], cos, sin))
            assert torch.allclose(outs[f"t::{side}{n}_out_read"], ref, atol=1e-6)


def test_the_fused_run_equals_the_chain_run_bit_for_bit(monkeypatch):
    feeds = _inputs(1, layers=2)
    _, fused = _run(_dag(layers=2), feeds)
    monkeypatch.setenv(GATE, "1")
    seq, chain = _run(_dag(layers=2), feeds)
    assert FUSED_OP not in {op.op_type for op in seq._ops}
    for tid, val in chain.items():
        assert torch.equal(fused[tid], val), tid


# -- (2) the guards: anything but the exact Q/K rotate_half pair keeps its chain -------------------------------------

@pytest.mark.parametrize("variant", [
    dict(cat_reader=True),                           # an op outside the chains reads a chain intermediate
    dict(rank=3, slice_dim=-1),                      # the packed [S, H, D] layout
    dict(lone=True),                                 # a single branch reads the (cos, sin) pair
    dict(left_end=HALF - 1),                         # the cut is off the middle of the last dim
    dict(slice_dim=2),                               # the slices cut another dim
    dict(cat_dim=0),                                 # the cat joins on another dim
    dict(add_args=[_s(2)]),                          # the add scales its second operand
], ids=["shared_intermediate", "packed_3d", "lone_branch", "off_centre_cut", "slice_other_dim", "cat_other_dim",
        "add_alpha_2"])
def test_a_chain_that_is_not_the_exact_pair_is_left_as_built(variant):
    dag = _dag(**variant)
    before = copy.deepcopy(dag)
    assert fuse_rope_ops(dag["tensors"], dag["ops"], dag["execution_order"]) == 0
    assert dag == before


def test_a_pair_touching_a_blocked_op_keeps_its_chain():
    dag = _dag(layers=2)
    assert fuse_rope_ops(dag["tensors"], dag["ops"], dag["execution_order"], blocked={"aten.mul::k1s"}) == 1
    assert set(_chain_uids(1)) <= set(dag["execution_order"])
    assert not set(_chain_uids(0)) & set(dag["execution_order"])
    assert "custom.rope_fused::0" in dag["execution_order"]


def test_an_op_the_compiled_engine_runs_in_fp32_keeps_its_pair_unfused():
    dag = _dag()
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.op_resolver.dtype_engine.fp32_op_uids = frozenset({"aten.add::q0"})
    seq.compile()
    assert FUSED_OP not in {op.op_type for op in seq._ops}


RD = HALF                                # partial rotary: the rotated part of the head dim


def _partial_dag():
    """Partial rotary: per side the first RD of D rotate (the rotate_half chain on that slice, cut at RD / 2), the
    rest passes, and the two are joined again (both sides sliced, then rotated, then joined)."""
    ops, outs = {}, []
    for side in "qk":
        x = f"input::{side}"
        ops[f"aten.slice::{side}0rot"] = _op("aten::slice", [x], f"t::{side}_rot", args=[_t(x), _s(3), _s(0), _s(RD)])
        ops[f"aten.slice::{side}0pass"] = _op("aten::slice", [x], f"t::{side}_pass",
                                              args=[_t(x), _s(3), _s(RD), _s(INT64_MAX)])
    for side in "qk":
        _branch(ops, f"{side}0", f"t::{side}_rot", "input::cos0", "input::sin0", left_end=RD // 2, right_start=RD // 2)
    for side in "qk":
        out = f"t::{side}0_out"
        ops[f"aten.cat::{side}0join"] = _op("aten::cat", [out, f"t::{side}_pass"], f"t::{side}_emb",
                                            args=[{"type": "tensor_tuple", "tensor_ids": [out, f"t::{side}_pass"]},
                                                  _s(-1)])
        outs.append(f"t::{side}_emb")
    heads = {"q": HQ, "k": HK}
    tensors = {f"input::{n}": {"shape": [B, heads[n], S, D], "dtype": "float32"} for n in "qk"}
    tensors.update({f"input::{n}0": {"shape": [1, 1, S, RD], "dtype": "float32"} for n in ("cos", "sin")})
    for side in "qk":
        tensors[f"t::{side}_rot"] = {"shape": [B, heads[side], S, RD], "dtype": "float32"}
        tensors[f"t::{side}0_out"] = {"shape": [B, heads[side], S, RD], "dtype": "float32"}
    return {"component_name": "toy", "torch_dtype": "float32", "input_tensor_ids": [t for t in tensors if
                                                                                    t.startswith("input::")],
            "output_tensor_ids": outs, "symbolic_context": {"symbols": {}}, "tensors": tensors,
            "ops": ops, "execution_order": list(ops)}


def test_a_partial_rotary_pair_is_fused_on_its_rotated_slice_and_runs_the_chain_s_bytes(monkeypatch):
    g = torch.Generator().manual_seed(7)
    angles = torch.randn(1, 1, S, RD // 2, generator=g)
    angles = torch.cat([angles, angles], -1)
    feeds = {"input::q": torch.randn(B, HQ, S, D, generator=g), "input::k": torch.randn(B, HK, S, D, generator=g),
             "input::cos0": angles.cos(), "input::sin0": angles.sin()}
    seq, fused = _run(_partial_dag(), feeds)
    assert [op.op_type for op in seq._ops].count(FUSED_OP) == 1
    monkeypatch.setenv(GATE, "1")
    seq, chain = _run(_partial_dag(), feeds)
    assert FUSED_OP not in {op.op_type for op in seq._ops}
    for tid, val in chain.items():
        assert torch.equal(fused[tid], val), tid
    for side in "qk":
        x = feeds[f"input::{side}"]
        ref = torch.cat([_chain_at(x[..., :RD], feeds["input::cos0"], feeds["input::sin0"], RD // 2), x[..., RD:]], -1)
        assert torch.equal(fused[f"t::{side}_emb"], ref)


def _chain_at(x, cos, sin, half):
    rot = torch.cat([torch.neg(x[..., half:]), x[..., :half]], -1)
    return torch.add(torch.mul(x, cos), torch.mul(rot, sin))


def _interleaved_dag():
    """The interleaved layout (rotate_every_two): x1 = x[..., 0::2], x2 = x[..., 1::2], the rotation
    stack([-x2, x1], -1) viewed back as [..., D]."""
    ops, outs = {}, []
    for side in "qk":
        x, p = f"input::{side}", f"t::{side}"
        ops[f"aten.mul::{side}c"] = _op("aten::mul", [x, "input::cos0"], f"{p}_xc")
        ops[f"aten.slice::{side}e"] = _op("aten::slice", [x], f"{p}_e", args=[_t(x), _s(3), _s(0), _s(INT64_MAX), _s(2)])
        ops[f"aten.slice::{side}o"] = _op("aten::slice", [x], f"{p}_o", args=[_t(x), _s(3), _s(1), _s(INT64_MAX), _s(2)])
        ops[f"aten.neg::{side}"] = _op("aten::neg", [f"{p}_o"], f"{p}_n")
        ops[f"aten.stack::{side}"] = _op("aten::stack", [f"{p}_n", f"{p}_e"], f"{p}_st",
                                         args=[{"type": "tensor_tuple", "tensor_ids": [f"{p}_n", f"{p}_e"]}, _s(-1)])
        ops[f"aten.view::{side}"] = _op("aten::view", [f"{p}_st"], f"{p}_rot",
                                        args=[_t(f"{p}_st"), {"type": "list", "value": [B, -1, S, D]}])
        ops[f"aten.mul::{side}s"] = _op("aten::mul", [f"{p}_rot", "input::sin0"], f"{p}_rs")
        ops[f"aten.add::{side}"] = _op("aten::add", [f"{p}_xc", f"{p}_rs"], f"{p}_out", kwargs={"alpha": 1})
        outs.append(f"{p}_out")
    dag = _dag()
    dag.update(ops=ops, execution_order=list(ops), output_tensor_ids=outs)
    return dag


def test_an_interleaved_pair_is_left_as_built():
    dag = _interleaved_dag()
    before = copy.deepcopy(dag)
    assert fuse_rope_ops(dag["tensors"], dag["ops"], dag["execution_order"]) == 0
    assert dag == before


# -- (3) numerics: the torch op is the chain, in the chain's dtype -----------------------------------------------------

@pytest.mark.parametrize("dtype,table_dtype,cos_batch", [
    (torch.float32, None, 1), (torch.float32, None, B),
    (torch.float16, None, 1), (torch.bfloat16, None, 1),
    (torch.float16, torch.float32, 1),               # half activations, fp32 tables: the chain promotes to fp32
], ids=["fp32", "fp32_batched_tables", "fp16", "bf16", "fp16_fp32_tables"])
def test_the_torch_rope_op_equals_the_chain(dtype, table_dtype, cos_batch):
    f = _inputs(2, dtype=dtype, table_dtype=table_dtype, cos_batch=cos_batch)
    q, k, cos, sin = f["input::q"], f["input::k"], f["input::cos0"], f["input::sin0"]
    q_out, k_out = fused_rope(q, k, cos, sin)
    for got, x in ((q_out, q), (k_out, k)):
        ref = _chain(x, cos, sin)
        assert got.dtype == ref.dtype and got.shape == ref.shape and got.is_contiguous()
        assert torch.allclose(got.float(), ref.float(), atol=1e-6)
        assert torch.equal(got, ref)                 # each product and sum rounded as the chain rounds it


def test_the_torch_rope_op_on_a_transposed_view_equals_the_chain():
    """The graph's q and k are [B, S, H, D] projections viewed as [B, H, S, D]."""
    f = _inputs(3)
    q = f["input::q"].transpose(1, 2).contiguous().transpose(1, 2)
    k = f["input::k"].transpose(1, 2).contiguous().transpose(1, 2)
    q_out, k_out = fused_rope(q, k, f["input::cos0"], f["input::sin0"])
    assert torch.equal(q_out, _chain(q, f["input::cos0"], f["input::sin0"]))
    assert torch.equal(k_out, _chain(k, f["input::cos0"], f["input::sin0"]))


@pytest.mark.parametrize("bad", ["sin_dtype", "sin_shape", "odd_dim"])
def test_tables_the_op_cannot_rotate_by_are_refused_by_name(bad):
    f = _inputs(4)
    q, k, cos, sin = f["input::q"], f["input::k"], f["input::cos0"], f["input::sin0"]
    if bad == "sin_dtype":
        sin = sin.double()
    elif bad == "sin_shape":
        sin = sin.expand(B, 1, S, D).contiguous()
    else:
        q, k, cos, sin = q[..., :D - 1], k[..., :D - 1], cos[..., :D - 1], sin[..., :D - 1]
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: custom::rope_fused"):
        fused_rope(q, k, cos, sin)


# -- (4) the plan-time normalizer cuts the graph the sequence runs; the gate holds on every side ------------------------

def test_the_compiled_plan_fuses_the_ops_the_sequence_fuses():
    dag = _dag(layers=2)
    planned = normalize_for_branch(dag, "compiled")
    assert dag == _dag(layers=2)                         # the caller's graph is never mutated
    seq_dag = _dag(layers=2)
    _run(seq_dag, _inputs(5, layers=2))
    assert planned["execution_order"] == seq_dag["execution_order"]
    assert [planned["ops"][u]["op_type"] for u in planned["execution_order"]].count(FUSED_OP) == 2


def test_the_sequential_plan_keeps_the_graph_as_loaded():
    dag = _dag(layers=2)
    planned = normalize_for_branch(dag, "sequential")
    assert planned["execution_order"] == dag["execution_order"]
    assert planned["ops"] == dag["ops"]


def test_the_gate_keeps_the_chain_in_the_plan_and_the_sequence(monkeypatch):
    monkeypatch.setenv(GATE, "1")
    dag = _dag(layers=2)
    assert normalize_for_branch(dag, "compiled")["execution_order"] == dag["execution_order"]
    seq, _ = _run(dag, _inputs(6, layers=2))
    assert FUSED_OP not in {op.op_type for op in seq._ops}
    assert dag["execution_order"] == _less_the_merged(_dag(layers=2), dag)


def test_the_triton_plan_fuses_the_same_pairs_and_honours_the_gate(monkeypatch):
    pytest.importorskip("nbxtensor")
    from neurobrix.triton.core.optim.passes.normalize import normalize_for_branch as triton_normalize
    planned = triton_normalize(_dag(layers=2), "triton")
    assert planned["execution_order"] == normalize_for_branch(_dag(layers=2), "compiled")["execution_order"]
    monkeypatch.setenv(GATE, "1")
    assert triton_normalize(_dag(layers=2), "triton")["execution_order"] == _dag(layers=2)["execution_order"]


def test_the_fusion_runs_once():
    """A streamed piece compiles the plan's already-fused graph: the pass finds nothing left to do."""
    planned = normalize_for_branch(_dag(layers=2), "compiled")
    again = copy.deepcopy(planned)
    assert fuse_rope_ops(again["tensors"], again["ops"], again["execution_order"]) == 0
    assert again == planned


# -- (5) the plan and the sequence ask one rule: same pins, same census, same op ids ------------------------------------

def _less_the_merged(planned, ran):
    """The plan's order without the ops the sequence found repeated: the toy's layers rotate the same q and k."""
    return [u for u in planned["execution_order"] if u not in ran["_merged_ops"]]


def _sequence_order(dag, pins=frozenset()):
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.op_resolver.dtype_engine.fp32_op_uids = frozenset(pins)
    seq.compile()
    return dag["execution_order"]


def test_an_fp32_pin_on_a_rope_mul_keeps_the_same_chain_in_the_plan_and_the_sequence():
    pins = frozenset({"aten.mul::k1s"})
    planned = normalize_for_branch(_dag(layers=2), "compiled", component_name="toy", fp32_op_uids=pins)
    dag = _dag(layers=2)
    ran = _sequence_order(dag, pins)
    assert _less_the_merged(planned, dag) == ran
    assert set(_chain_uids(1)) <= set(ran)                 # the pinned pair keeps its chain
    assert not set(_chain_uids(0)) & set(ran)              # the other pair is fused on both sides


@pytest.fixture
def census():
    """A range census measures the component 'toy' (a run that enrolled it)."""
    assert _cal.enroll(None, "toy", _dag(layers=2))
    yield
    _cal.take_enrolled(None)


def test_an_active_census_keeps_every_chain_in_the_plan_and_the_sequence(census):
    planned = normalize_for_branch(_dag(layers=2), "compiled", component_name="toy")
    ran = _sequence_order(_dag(layers=2))
    assert planned["execution_order"] == ran == _dag(layers=2)["execution_order"]


def test_a_census_the_run_will_enroll_keeps_the_chains_in_the_plan():
    """The plan runs before the run enrolls its census (`measured_by_this_run`): its graph is the one the measured
    sequence compiles."""
    assert _cal.active_census("toy") is None
    planned = normalize_for_branch(_dag(layers=2), "compiled", component_name="toy", measured=True)
    assert _cal.enroll(None, "toy", _dag(layers=2))
    try:
        ran = _sequence_order(_dag(layers=2))
    finally:
        _cal.take_enrolled(None)
    assert planned["execution_order"] == ran == _dag(layers=2)["execution_order"]


def test_a_float16_component_with_no_record_is_measured_by_its_run(tmp_path, monkeypatch):
    monkeypatch.delenv(FLAG_ENV, raising=False)
    dag = _dag()
    assert measured_by_this_run(str(tmp_path), "toy", dag, "float16")
    assert not measured_by_this_run(str(tmp_path), "toy", dag, "bfloat16")    # the contract exists for float16 only
    assert not measured_by_this_run(None, "toy", dag, "float16")              # no container: nothing to record
    monkeypatch.setenv(FLAG_ENV, "0")
    assert not measured_by_this_run(str(tmp_path), "toy", dag, "float16")     # the contract forced off


# -- (6) a float16 component with no record: the plan asks its container and cuts the graph the measured run compiles --

@pytest.fixture
def unrecorded(tmp_path, monkeypatch):
    """An extracted float16 container whose component 'toy' carries no precision record, with an empty engine store:
    the run enrolls a census at its load (`measured_by_this_run`)."""
    monkeypatch.delenv(FLAG_ENV, raising=False)
    monkeypatch.setattr(_cal, "STORE_ROOT", tmp_path / "store")
    cache = tmp_path / "container"
    cache.mkdir()
    (cache / "manifest.json").write_text('{"model_name": "toy-model"}', encoding="utf-8")
    return str(cache)


def _measured_sequence_order(cache_path):
    """The op ids the compiled sequence runs once the run enrolled its census."""
    assert _cal.enroll(cache_path, "toy", _dag(layers=2))
    try:
        with _cal.container_scope(cache_path):
            return _sequence_order(_dag(layers=2))
    finally:
        _cal.take_enrolled(cache_path)


def _streamed_cut(cache_path, planned_graph):
    """`LayerStreamingStrategy._graph_prism_cut` over a weightless float16 base of 'toy' whose plan recorded the
    fingerprint of `planned_graph`."""
    from types import SimpleNamespace
    from neurobrix.core.optim.passes.normalize import graph_fingerprint
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    strategy = object.__new__(LayerStreamingStrategy)
    strategy.context = SimpleNamespace(layer_moe={}, layer_graphs={"toy": graph_fingerprint(planned_graph)})
    base = SimpleNamespace(_dag=_dag(layers=2), mode="compiled", family="", _dtype_engine=None,
                           _cache_path=cache_path, dtype=torch.float16)
    return strategy._graph_prism_cut("toy", base)


def test_the_plan_of_an_unrecorded_float16_component_cuts_the_graph_its_measured_run_compiles(unrecorded):
    from types import SimpleNamespace
    from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_container
    planned = normalize_for_container(_dag(layers=2), "compiled", "", SimpleNamespace(cache_path=unrecorded), "toy",
                                      "float16")
    ran = _measured_sequence_order(unrecorded)
    assert planned["execution_order"] == ran == _dag(layers=2)["execution_order"]    # every RoPE chain kept


def test_a_streamed_unrecorded_float16_component_is_cut_on_the_graph_its_measured_run_compiles(unrecorded):
    seq_dag = _dag(layers=2)
    ran = _measured_sequence_order(unrecorded)
    seq_dag["execution_order"] = ran
    cut = _streamed_cut(unrecorded, seq_dag)
    assert cut["execution_order"] == ran == _dag(layers=2)["execution_order"]


def test_a_plan_asked_during_a_calibration_installs_no_census(unrecorded):
    """`neurobrix calibrate` reports every census its session holds; the plan only reads whether one measures."""
    from types import SimpleNamespace
    from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_container
    container = SimpleNamespace(cache_path=unrecorded)
    session = _cal.begin_calibration()
    try:
        assert measured_by_this_run(unrecorded, "toy", _dag(layers=2), "float16")
        assert measured_by_this_run(unrecorded + "/", "toy", _dag(layers=2), "bfloat16")
        planned = normalize_for_container(_dag(layers=2), "compiled", "", container, "toy", "float16")
        assert planned["execution_order"] == _dag(layers=2)["execution_order"]
        _streamed_cut(unrecorded, _dag(layers=2))
        assert normalize_for_branch(_dag(layers=2), "compiled", component_name="other")["execution_order"] == \
            _dag(layers=2)["execution_order"]
        assert session == {}
    finally:
        assert _cal.end_calibration() is session


def test_a_triton_plan_asked_during_a_calibration_installs_no_census(unrecorded):
    pytest.importorskip("nbxtensor")
    from types import SimpleNamespace
    from neurobrix.triton.core.optim.passes.normalize import normalize_for_container as triton_normalize
    session = _cal.begin_calibration()
    try:
        triton_normalize(_dag(layers=2), "triton", "", SimpleNamespace(cache_path=unrecorded), "toy", "float16")
        assert session == {}
    finally:
        assert _cal.end_calibration() is session
