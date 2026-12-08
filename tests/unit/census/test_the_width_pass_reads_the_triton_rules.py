"""The census derives TRITON keys, so its width pass reads the rules of the Triton branch.

The derivation keys the launches of the Triton engine (`_derive_at`: engine "triton" or "triton_sequential"), and
the widths those launches receive are the Triton branch's own rules (`neurobrix.triton.prism.runtime_widths`:
the matmul store rule, the fp64 storage fact). The PyTorch branch's rules price the compiled engine only and refuse
a Triton engine by name; a derivation that asked them stopped on the first component.

What this test would do if the code were wrong: a width pass read from the PyTorch rules raises "PyTorch Prism does
not price Triton engine" — the derivation fails; a contract, a tiling view or a signature read from the other branch
is named by the source check.

Shapes: one fp32 matmul [s1, 64] x [64, 32] at s1 = 3 and 40, on a committed V100 profile's ladders.
"""
from __future__ import annotations

import ast
import collections
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))

import derived_census as D  # noqa: E402
from neurobrix.triton import census as _census  # noqa: E402

MODEL, COMP = "synthetic-triton-widths", "linear"
S1 = {"type": "symbol", "id": "s1", "trace": 40}


def graph():
    """One matmul whose rows are the symbol s1, as the container builder records it."""
    t = {
        "input::x": {"shape": [40, 64], "dtype": "float32", "symbolic_shape": {"dims": [S1, 64], "concrete": [40, 64]}},
        "param::w": {"shape": [64, 32], "dtype": "float32", "is_parameter": True},
        "aten.mm::0::out_0": {"shape": [40, 32], "dtype": "float32",
                              "symbolic_shape": {"dims": [S1, 32], "concrete": [40, 32]}},
    }
    op = {"op_uid": "aten.mm::0", "op_type": "aten::mm", "input_tensor_ids": ["input::x", "param::w"],
          "output_tensor_ids": ["aten.mm::0::out_0"],
          "attributes": {"args": [{"type": "tensor", "tensor_id": "input::x"},
                                  {"type": "tensor", "tensor_id": "param::w"}], "kwargs": {}}}
    return {"tensors": t, "ops": {"aten.mm::0": op}, "execution_order": ["aten.mm::0"],
            "input_tensor_ids": ["input::x"], "output_tensor_ids": ["aten.mm::0::out_0"],
            "symbolic_context": {"symbols": {"s1": {"name": "seq_len", "trace_value": 40,
                                                    "source": "input::x::dim_0"}}}}


@pytest.fixture
def synthetic(monkeypatch):
    """The synthetic graph served as the component's runtime graph, the plan-time contract empty (the Triton
    branch's own object), the width pass itself NOT replaced: it is what is under test."""
    _census._bind_target("c4140-4xv100-16GB-nvlink", None)     # a committed V100 profile: its ladders
    from neurobrix.triton.prism.loader import load_profile
    from neurobrix.triton.prism.runtime_widths import conservative_contract
    from tests.unit._compute_kept import set_for_test
    set_for_test(monkeypatch, hardware_profile=load_profile("c4140-4xv100-16GB-nvlink"))  # as the census binds it
    monkeypatch.setattr(D, "_contract", lambda *a, **k: conservative_contract("the synthetic graph: no contract"))
    for cache in (D._RUNTIME_GRAPHS, D._VALUE_AXES, D._INERT_AXES):
        cache.pop((MODEL, COMP), None)
    D._RUNTIME_GRAPHS[(MODEL, COMP)] = graph()
    yield
    for cache in (D._RUNTIME_GRAPHS, D._VALUE_AXES, D._INERT_AXES):
        cache.pop((MODEL, COMP), None)


@pytest.mark.parametrize("mode", ["triton", "triton_sequential"])
@pytest.mark.parametrize("rows", [3, 40])
def test_the_width_pass_prices_the_triton_engine(synthetic, mode, rows):
    unhandled = collections.Counter()
    out_dtypes = {}
    keys = D._derive_at(MODEL, COMP, "float32", mode, {"s1": rows}, False, 0, 1, 1, unhandled,
                        out_dtypes=out_dtypes)
    assert not D.unplaced(unhandled), unhandled
    assert out_dtypes["aten.mm::0::out_0"] == "float32"
    assert any(uid == "aten.mm::0" for uid, _q, _k in keys), keys


def test_the_census_imports_the_width_rules_of_the_branch_it_derives():
    """Every import of `runtime_widths` in the census names the Triton branch's module."""
    tree = ast.parse((REPO / "tools/derived_census.py").read_text())
    named = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods = {node.module} | {f"{node.module}.{a.name}" for a in node.names}
            named |= {m for m in mods if m.endswith("runtime_widths")}
        elif isinstance(node, ast.Import):
            named |= {a.name for a in node.names if a.name.endswith("runtime_widths")}
    assert named == {"neurobrix.triton.prism.runtime_widths"}, named
