"""The two synthetic graphs the token-axis and parked-value cuts are tried on, for both branches: no tensor library here.

`token_axis_graph` is a linear-attention block over a symbolic token axis; `skip_chain_graph` is a chain of negations
whose first value is read again by the last op."""
from __future__ import annotations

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


def token_axis_graph():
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


def _row(n, **kw):
    return {"shape": [n], "dtype": "float32", **kw}


def _reads(uid, op_type, ins, outs):
    return {"op_uid": uid, "op_type": op_type, "input_tensor_ids": list(ins), "output_tensor_ids": list(outs),
            "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins]}}


def skip_chain_graph():
    T = {"input::x": _row(16, is_input=True), "a": _row(1024), "b": _row(2048), "c": _row(2048), "d": _row(1024), "z": _row(1024)}
    O = [_reads("neg::0", "aten::neg", ["input::x"], ["a"]), _reads("neg::1", "aten::neg", ["a"], ["b"]),
         _reads("neg::2", "aten::neg", ["b"], ["c"]), _reads("neg::3", "aten::neg", ["c"], ["d"]),
         _reads("mul::0", "aten::mul", ["d", "a"], ["z"])]
    return {"tensors": T, "ops": {o["op_uid"]: o for o in O}, "execution_order": [o["op_uid"] for o in O],
            "input_tensor_ids": ["input::x"], "output_tensor_ids": ["z"], "torch_dtype": "float32"}
