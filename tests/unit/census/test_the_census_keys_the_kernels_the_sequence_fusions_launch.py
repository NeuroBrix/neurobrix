"""The census derives the kernels a Triton run launches AFTER its sequence's graph rewrites, never the graph as loaded.

`TritonSequence.compile` rewrites the runtime graph before any launch: silu * up -> `custom::swiglu_fused`,
gelu * up -> `custom::geglu_fused`, the fp32 cast feeding an RMSNorm elided, add + RMSNorm ->
`custom::residual_rms_norm_fused` (the library's `rmsnorm.residual_fused` kernel, autotuned), x * (scale + 1) + shift ->
`custom::adaln_modulate_fused`. A census walking the loaded graph keyed an `rmsnorm.forward` the run never launches and
missed every `rmsnorm.residual_fused` key, and the elided cast changed the dtype the next GEMV sees: a V100's runtime
sweeps met 186 keys the certified directory did not serve.

What this test would do if the code were wrong: a census reading the loaded graph (`sequence_graph` returning the
runtime graph for `triton`) keeps silu, gelu, the add, the cast and the norm - the first case fails; a census that
fused what the run spares (a contract island, a disabled gate) fails the gate cases; a derivation keying the fused
norm as anything but its launcher's key fails the key case; a graph whose detach ops the sequence removes before
its fusions, or an opt-in fusion the derivation does not reproduce, derived anyway instead of refused, fails the
refusal cases.

Shapes: one synthetic component of four blocks (4 x 8 bf16 activations), one pattern per pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))

import derived_census as D  # noqa: E402

MODEL, COMP = "synthetic-fusions", "model"
_GATES = ("NBX_DISABLE_SWIGLU_FUSION", "NBX_DISABLE_ADALN_FUSION", "NBX_DISABLE_GEGLU_FUSION",
          "NBX_DISABLE_RESIDUAL_RMSNORM_FUSION", "NBX_DISABLE_ROPE_FUSION", "NBX_DISABLE_FUSION",
          "NBX_OPTIM_FUSION_VERTICAL", "NBX_OPTIM_FUSION_HORIZONTAL", "NBX_DISABLE_FUSION_VERTICAL",
          "NBX_DISABLE_FUSION_HORIZONTAL")


def _t(shape, dtype="bfloat16", param=False):
    m = {"shape": list(shape), "dtype": dtype}
    if param:
        m["is_parameter"] = True
    return m


def graph(detach: bool = False) -> dict:
    """swiglu: silu(g) * u; geglu: gelu(g2) * u2; residual: add(x, r) -> _to_copy(fp32) -> rms_norm(., w);
    adaLN: xn * (scale + 1) + shift."""
    t = {f"input::{n}": _t([4, 8]) for n in ("g", "u", "g2", "u2", "x", "r")}
    t.update({"input::xn": _t([2, 4, 8]), "input::scale": _t([2, 1, 8]), "input::shift": _t([2, 1, 8]),
              "param::w": _t([8], param=True)})
    ops, order = {}, []
    T_ = lambda tid: {"type": "tensor", "tensor_id": tid}

    def add(uid, kind, ins, shape, dtype="bfloat16", args=None, kwargs=None):
        out = f"{uid}::out_0"
        t[out] = _t(shape, dtype)
        ops[uid] = {"op_uid": uid, "op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": [out],
                    "output_dtypes": [dtype],
                    "attributes": {"args": args if args is not None else [T_(i) for i in ins],
                                   "kwargs": kwargs or {}}}
        order.append(uid)
        return out
    w = "param::w"
    if detach:
        w = add("aten.detach::0", "aten::detach", ["param::w"], [8])
    s = add("aten.silu::0", "aten::silu", ["input::g"], [4, 8])
    add("aten.mul::0", "aten::mul", [s, "input::u"], [4, 8])
    e = add("aten.gelu::0", "aten::gelu", ["input::g2"], [4, 8], kwargs={"approximate": "none"})
    add("aten.mul::1", "aten::mul", [e, "input::u2"], [4, 8])
    h = add("aten.add::0", "aten::add", ["input::x", "input::r"], [4, 8], kwargs={"alpha": 1})
    hf = add("aten._to_copy::0", "aten::_to_copy", [h], [4, 8], "float32",
             kwargs={"dtype": {"type": "dtype", "value": "torch.float32"}})
    add("custom.rms_norm::0", "custom::rms_norm", [hf, w], [4, 8], kwargs={"epsilon": 1e-6})
    gain = add("aten.add::1", "aten::add", ["input::scale"], [2, 1, 8],
               args=[T_("input::scale"), {"type": "scalar", "value": 1}], kwargs={"alpha": 1})
    p = add("aten.mul::2", "aten::mul", ["input::xn", gain], [2, 4, 8])
    add("aten.add::2", "aten::add", [p, "input::shift"], [2, 4, 8], kwargs={"alpha": 1})
    return {"tensors": t, "ops": ops, "execution_order": order, "input_tensor_ids": [k for k in t if "input::" in k],
            "output_tensor_ids": [order[-1] + "::out_0"], "component_name": COMP}


@pytest.fixture
def container(tmp_path, monkeypatch):
    """A one-component container in the test's own catalogue, and the derivation's caches empty around the test."""
    def make(g):
        root = tmp_path / MODEL
        (root / "components" / COMP).mkdir(parents=True, exist_ok=True)
        (root / "components" / COMP / "graph.json").write_text(json.dumps(g))
        (root / "manifest.json").write_text(json.dumps({"family": "llm"}))
        return root
    monkeypatch.setattr(D, "CACHE", tmp_path)
    for name in _GATES:
        monkeypatch.delenv(name, raising=False)
    saved = [dict(c) for c in (D._RUNTIME_GRAPHS, D._SEQUENCE_GRAPHS, D._CONTRACTS)]
    for c in (D._RUNTIME_GRAPHS, D._SEQUENCE_GRAPHS, D._CONTRACTS):
        c.clear()
    yield make
    for c, s in zip((D._RUNTIME_GRAPHS, D._SEQUENCE_GRAPHS, D._CONTRACTS), saved):
        c.clear()
        c.update(s)


def _kinds(g) -> list:
    return sorted(g["ops"][u]["op_type"] for u in g["execution_order"])


def test_each_rewrite_of_the_sequence_is_in_the_graph_the_census_walks(container):
    container(graph())
    seq = D.sequence_graph(MODEL, COMP, "float32", "triton")
    assert _kinds(seq) == ["custom::adaln_modulate_fused", "custom::geglu_fused", "custom::residual_rms_norm_fused",
                           "custom::swiglu_fused"], _kinds(seq)
    # the runtime graph (the calibration record's, the contract's) is left as it was loaded
    assert "aten::silu" in _kinds(D.runtime_graph(MODEL, COMP))
    # triton-sequential runs the graph as loaded: nothing fused
    assert _kinds(D.sequence_graph(MODEL, COMP, "float32", "triton-sequential")) == _kinds(D.runtime_graph(MODEL, COMP))


def test_the_fused_norm_reads_the_operands_the_elided_cast_fed(container):
    container(graph())
    seq = D.sequence_graph(MODEL, COMP, "float32", "triton")
    (o,) = [o for o in seq["ops"].values() if o["op_type"] == "custom::residual_rms_norm_fused"]
    assert o["input_tensor_ids"] == ["input::x", "input::r", "param::w"]
    assert o["output_tensor_ids"] == ["custom.rms_norm::0::out_0", "aten.add::0::out_0"]


@pytest.mark.parametrize("gate,kept", [("NBX_DISABLE_SWIGLU_FUSION", "aten::silu"),
                                       ("NBX_DISABLE_GEGLU_FUSION", "aten::gelu"),
                                       ("NBX_DISABLE_RESIDUAL_RMSNORM_FUSION", "aten::_to_copy"),
                                       ("NBX_DISABLE_ADALN_FUSION", "aten::mul")])
def test_a_fusion_the_run_does_not_make_is_not_made_here(container, monkeypatch, gate, kept):
    container(graph())
    monkeypatch.setenv(gate, "1")
    assert kept in _kinds(D.sequence_graph(MODEL, COMP, "float32", "triton"))


def test_a_contract_island_is_spared_as_the_run_spares_it(container, monkeypatch):
    container(graph())
    monkeypatch.setattr(D, "_contract", lambda *_a: SimpleNamespace(fp32_op_uids=frozenset({"aten.silu::0"})))
    kinds = _kinds(D.sequence_graph(MODEL, COMP, "bfloat16", "triton"))
    assert "aten::silu" in kinds and "custom::swiglu_fused" not in kinds


def test_the_fused_norm_is_keyed_as_its_launcher_keys_it(container):
    from nbxtensor import DType
    from nbxtensor.ops import launch_keys as LK
    container(graph())
    seq = D.sequence_graph(MODEL, COMP, "float32", "triton")
    shape = lambda tid: seq["tensors"][tid]["shape"]
    dts = {"input::x": DType.bfloat16, "input::r": DType.float32, "param::w": DType.bfloat16}
    for uid, o in seq["ops"].items():
        got = D._op_launches(o["op_type"], uid, o, o["input_tensor_ids"], shape, lambda t: dts.get(t, DType.bfloat16),
                             LK, SimpleNamespace(safe=False), "bfloat16", True, 0, 0, 0, 0, None)
        if o["op_type"] == "custom::residual_rms_norm_fused":
            assert got == LK.residual_rms_norm_launches(4, 8, True, DType.bfloat16, DType.float32, DType.bfloat16,
                                                        DType.bfloat16)
            assert got[0][0] == "rmsnorm.residual_fused" and got[0][1][4:] == ("bf16", "fp32", "bf16", "bf16", "fp32")
        else:      # the element-wise fusions: one launch at their output's element-count class
            n = 1
            for d in shape(o["output_tensor_ids"][0]):
                n *= d
            assert got == LK.elementwise_launches(n), (o["op_type"], got)


def test_a_detach_the_sequence_removes_before_its_fusions_refuses_the_model(container):
    container(graph(detach=True))
    with pytest.raises(SystemExit, match="detach"):
        D.sequence_graph(MODEL, COMP, "float32", "triton")


def test_an_opt_in_fusion_the_derivation_does_not_reproduce_refuses_the_model(container, monkeypatch):
    container(graph())
    monkeypatch.setenv("NBX_OPTIM_FUSION_HORIZONTAL", "1")
    with pytest.raises(SystemExit, match="fusion_horizontal"):
        D.sequence_graph(MODEL, COMP, "float32", "triton")


def test_the_fused_norm_stores_each_output_at_its_operands_dtype(container):
    """`fused_residual_rms_norm` stores the norm at x's dtype and the sum at the residual's: a first decode layer reads
    a bf16 x beside an fp32 residual, and the GEMVs after it read the bf16 norm (the widest operand's fp32 keyed them
    wider than the run)."""
    from neurobrix.triton.prism import runtime_widths as RW
    container(graph())
    seq = D.sequence_graph(MODEL, COMP, "bfloat16", "triton")
    (uid,) = [u for u, o in seq["ops"].items() if o["op_type"] == "custom::residual_rms_norm_fused"]
    rt = RW.runtime_dtypes(seq, "bfloat16", "triton", has_native_bf16=True, attention_operands=None,
                           contract=RW.conservative_contract("test"), stores_fp64=False,
                           operand_reads={uid: {"input::r": "float32"}})    # the residual arrives fp32
    assert rt["input::x"] == "bfloat16"
    assert rt["custom.rms_norm::0::out_0"] == "bfloat16" and rt["aten.add::0::out_0"] == "float32"
    assert rt["aten.mul::0::out_0"] == rt["input::g"]            # the SwiGLU at its gate's dtype
