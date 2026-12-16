"""Contract and parity tests for symbolic algebra lockstep across core/, pytorch/, and triton/.

Covers:
1. Full shared vocabulary in core/runtime/symexpr.py (including ceildiv, floordiv, product with
   factors/operands, real nodes in SCALAR vs SHAPE slots, division-by-zero refusals).
2. Symmetric constraints.multiple_of enforcement in both SymbolResolver and SymbolicShapeResolver.
3. Symmetric input::<name>::val_<i>_fd<d> binding on ndarray/tensor and Python list/tuple inputs.
4. Upgraded Forge VLM visual rotary/merger symbolic graph (floordiv(s0, 4), ceildiv(s0, 4),
   add(s1, 1), grid_thw value symbols) evaluated at two distinct points P1 != P2 through
   core/runtime/shape_resolver.py, core/runtime/symbols.py, pytorch/prism, and triton/prism.
5. Twin prism loop_state and chunked_region parity on floordiv and ceildiv expressions.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from typing import Any, Dict

import numpy as np
import pytest

from neurobrix.core.runtime import symexpr
from neurobrix.core.runtime.shape_resolver import ShapeResolutionError, SymbolicShapeResolver
from neurobrix.core.runtime.symbols import SymbolResolver


def _available_prism_branches() -> tuple[str, ...]:
    """Select engine branches present in this environment without masking broken imports."""
    branches = []
    if importlib.util.find_spec("neurobrix.triton") is not None:
        branches.append("triton")
    if "torch" not in sys.modules or sys.modules["torch"] is not None:
        if importlib.util.find_spec("neurobrix.pytorch") is not None and importlib.util.find_spec("torch") is not None:
            branches.append("pytorch")
    assert branches, "At least one branch (triton or pytorch) must be present"
    return tuple(branches)


BRANCHES = _available_prism_branches()


def _sym(sid: str, trace: int) -> Dict[str, Any]:
    return {"type": "symbol", "id": sid, "trace": trace}


def _vlm_visual_dag() -> Dict[str, Any]:
    """Representative VLM visual rotary/merger DAG with floordiv, ceildiv, add, and grid_thw value symbols."""
    s0 = _sym("s0", 4080)
    s1 = _sym("s1", 6)
    s2 = _sym("s2", 10)
    return {
        "format": "tensor_dag",
        "version": "3.0",
        "component_name": "model.visual",
        "torch_dtype": "float16",
        "input_tensor_ids": ["input::hidden_states", "input::grid_thw"],
        "output_tensor_ids": ["t_merger_out", "t_cu_seqlens", "t_ceil_blocks", "t_grid_scaled"],
        "execution_order": [],
        "ops": {},
        "symbolic_context": {
            "symbols": {
                "s0": {
                    "name": "seq_len",
                    "trace_value": 4080,
                    "source": "input::hidden_states::dim_0",
                    "constraints": {"min": 4, "multiple_of": 4},
                },
                "s1": {
                    "name": "batch",
                    "trace_value": 6,
                    "source": "input::grid_thw::dim_0",
                    "constraints": {"min": 1},
                },
                "s2": {
                    "name": "val_grid_thw_1_fd2",
                    "trace_value": 10,
                    "source": "input::grid_thw::val_1_fd2",
                    "constraints": {"min": 1},
                },
            },
            "expressions": {},
        },
        "tensors": {
            "input::hidden_states": {
                "shape": [4080, 1536],
                "dtype": "float16",
                "is_input": True,
                "input_name": "hidden_states",
                "symbolic_shape": {"dims": [s0, 1536]},
            },
            "input::grid_thw": {
                "shape": [6, 3],
                "dtype": "int64",
                "is_input": True,
                "input_name": "grid_thw",
                "symbolic_shape": {"dims": [s1, 3]},
            },
            "t_merger_out": {
                "shape": [1020, 4096],
                "dtype": "float16",
                "symbolic_shape": {"dims": [{"type": "floordiv", "left": s0, "right": 4, "trace": 1020}, 4096]},
            },
            "t_cu_seqlens": {
                "shape": [7],
                "dtype": "int32",
                "symbolic_shape": {"dims": [{"type": "add", "left": s1, "right": 1, "trace": 7}]},
            },
            "t_ceil_blocks": {
                "shape": [255, 16],
                "dtype": "float16",
                "symbolic_shape": {"dims": [{"type": "ceildiv", "left": s0, "right": 16, "trace": 255}, 16]},
            },
            "t_grid_scaled": {
                "shape": [10, 64],
                "dtype": "float16",
                "symbolic_shape": {"dims": [s2, 64]},
            },
        },
    }


def test_symexpr_full_vocabulary_including_ceildiv_and_operands():
    env = {"s0": 17, "s1": 5}
    lookup = lambda sid, _n: env[sid]

    assert symexpr.evaluate({"type": "ceildiv", "left": _sym("s0", 17), "right": 4}, lookup, symexpr.SHAPE) == 5
    assert symexpr.evaluate({"type": "ceildiv", "left": 16, "right": 4}, lookup, symexpr.SHAPE) == 4
    assert symexpr.evaluate({"type": "floordiv", "left": _sym("s0", 17), "right": 4}, lookup, symexpr.SHAPE) == 4
    assert symexpr.evaluate({"type": "mod", "left": _sym("s0", 17), "right": 4}, lookup, symexpr.SHAPE) == 1
    assert symexpr.evaluate({"type": "neg", "operand": _sym("s1", 5)}, lookup, symexpr.SHAPE) == -5
    assert symexpr.evaluate({"type": "product", "factors": [_sym("s0", 17), _sym("s1", 5)]}, lookup, symexpr.SHAPE) == 85
    assert symexpr.evaluate({"type": "product", "operands": [_sym("s0", 17), 3]}, lookup, symexpr.SHAPE) == 51
    assert symexpr.evaluate({"type": "const", "value": 9}, lookup, symexpr.SHAPE) == 9
    assert symexpr.evaluate({"type": "scalar", "value": 3}, lookup, symexpr.SHAPE) == 3

    # Real nodes allowed in SCALAR slot, refused in SHAPE slot
    real_expr = {"type": "truediv", "left": _sym("s0", 17), "right": 4}
    assert symexpr.evaluate(real_expr, lookup, symexpr.SCALAR) == pytest.approx(4.25)
    with pytest.raises(symexpr.RealInShapeSlot):
        symexpr.evaluate(real_expr, lookup, symexpr.SHAPE)

    # Division by zero refused loudly for ceildiv / floordiv / mod
    for op in ("ceildiv", "floordiv", "mod"):
        with pytest.raises(ZeroDivisionError):
            symexpr.evaluate({"type": op, "left": _sym("s0", 17), "right": 0}, lookup, symexpr.SHAPE)


def test_multiple_of_constraint_enforced_symmetrically_on_both_binders():
    dag = _vlm_visual_dag()
    sym_ctx = dag["symbolic_context"]

    # Valid multiple of 4 (s0=12) binds cleanly on both binders
    sr = SymbolicShapeResolver(sym_ctx)
    sr.bind_from_inputs(
        {"hidden_states": np.zeros((12, 1536), dtype=np.float16), "grid_thw": np.array([[1, 20, 34]], dtype=np.int64)},
        dag["tensors"],
    )
    assert sr.resolve("s0") == 12

    tr = SymbolResolver(sym_ctx)
    tr.bind_from_inputs(
        {"input::hidden_states": np.zeros((12, 1536), dtype=np.float16), "input::grid_thw": np.array([[1, 20, 34]], dtype=np.int64)},
        dag["input_tensor_ids"],
        dag["tensors"],
    )
    assert tr.get("s0") == 12

    # Non-multiple of 4 (s0=10) refused loudly by BOTH binders
    sr_bad = SymbolicShapeResolver(sym_ctx)
    with pytest.raises(ShapeResolutionError, match="multiple of 4"):
        sr_bad.bind_from_inputs(
            {"hidden_states": np.zeros((10, 1536), dtype=np.float16), "grid_thw": np.array([[1, 20, 34]], dtype=np.int64)},
            dag["tensors"],
        )

    tr_bad = SymbolResolver(sym_ctx)
    with pytest.raises(RuntimeError, match="multiple of 4"):
        tr_bad.bind_from_inputs(
            {"input::hidden_states": np.zeros((10, 1536), dtype=np.float16), "input::grid_thw": np.array([[1, 20, 34]], dtype=np.int64)},
            dag["input_tensor_ids"],
            dag["tensors"],
        )


def test_val_source_list_divisor_and_out_of_range_symmetric_across_binders():
    sym_ctx = {
        "symbols": {
            "s2": {
                "name": "val_grid_thw_1_fd2",
                "trace_value": 10,
                "source": "input::grid_thw::val_1_fd2",
                "constraints": {"min": 1},
            }
        }
    }
    sr = SymbolicShapeResolver(sym_ctx)
    sr.bind_from_inputs({"grid_thw": [1, 24, 34]}, {})
    tr = SymbolResolver(sym_ctx)
    tr.bind_from_inputs({"input::grid_thw": [1, 24, 34]}, ["input::grid_thw"], {})
    assert sr.resolve("s2") == 12
    assert tr.get("s2") == 12

    # Out-of-range flat index on list input must refuse on BOTH binders
    sr_oor = SymbolicShapeResolver(sym_ctx)
    with pytest.raises(ShapeResolutionError, match="out of range"):
        sr_oor.bind_from_inputs({"grid_thw": [1]}, {})
    tr_oor = SymbolResolver(sym_ctx)
    with pytest.raises(RuntimeError, match="out of range"):
        tr_oor.bind_from_inputs({"input::grid_thw": [1]}, ["input::grid_thw"], {})


@pytest.mark.parametrize("p_name,s0_val,s1_val,grid_h", [("P1", 4080, 6, 20), ("P2", 8180, 9, 28)])
def test_vlm_visual_symbolic_graph_bipoint_parity_across_core_and_both_prism_branches(
    p_name: str, s0_val: int, s1_val: int, grid_h: int
):
    dag = _vlm_visual_dag()
    grid_arr = np.tile(np.array([[1, grid_h, 34]], dtype=np.int64), (s1_val, 1))
    hidden_arr = np.zeros((s0_val, 1536), dtype=np.float16)

    # 1. core/runtime/shape_resolver.py (PyTorch runtime binder)
    sr = SymbolicShapeResolver(dag["symbolic_context"])
    sr.bind_from_inputs({"hidden_states": hidden_arr, "grid_thw": grid_arr}, dag["tensors"])
    sr_shapes = {
        tid: list(sr.resolve(dag["tensors"][tid]["symbolic_shape"]["dims"]))
        for tid in dag["output_tensor_ids"]
    }

    # 2. core/runtime/symbols.py (Triton runtime binder)
    tr = SymbolResolver(dag["symbolic_context"])
    tr.bind_from_inputs(
        {"input::hidden_states": hidden_arr, "input::grid_thw": grid_arr},
        dag["input_tensor_ids"],
        dag["tensors"],
    )
    tr_shapes = {
        tid: [tr.resolve(d) for d in dag["tensors"][tid]["symbolic_shape"]["dims"]]
        for tid in dag["output_tensor_ids"]
    }

    expected = {
        "t_merger_out": [s0_val // 4, 4096],
        "t_cu_seqlens": [s1_val + 1],
        "t_ceil_blocks": [-(-s0_val // 16), 16],
        "t_grid_scaled": [grid_h // 2, 64],
    }
    assert sr_shapes == expected, f"{p_name}: shape_resolver mismatch"
    assert tr_shapes == expected, f"{p_name}: SymbolResolver mismatch"

    # 3. Both Prism ActivationProfilers (pytorch/prism and triton/prism)
    smap = {"s0": s0_val, "s1": s1_val, "s2": grid_h // 2}
    for branch in BRANCHES:
        prof_mod = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
        prof = prof_mod.ActivationProfiler(dag)
        p_shapes = {
            tid: list(prof._resolve_shape(dag["tensors"][tid], smap))
            for tid in dag["output_tensor_ids"]
        }
        assert p_shapes == expected, f"{p_name}: {branch}.prism.profiler mismatch"
        assert prof_mod.render_symbolic_expr(dag["tensors"]["t_ceil_blocks"]["symbolic_shape"]["dims"][0]) == "ceildiv(s0,16)"


@pytest.mark.parametrize("branch", BRANCHES)
def test_prism_loop_state_and_chunked_region_support_ceildiv_and_floordiv(branch: str):
    ls = importlib.import_module(f"neurobrix.{branch}.prism.loop_state")
    cr = importlib.import_module(f"neurobrix.{branch}.prism.chunked_region")

    s1 = _sym("s1", 16)
    ceildiv_mul = {"type": "mul", "left": {"type": "ceildiv", "left": s1, "right": 4}, "right": 4}
    assert ls._eval(ceildiv_mul, {"s1": 16}) == 16
    assert ls._eval(ceildiv_mul, {"s1": 17}) == 20
    assert ls._eval({"type": "ceildiv", "left": s1, "right": 0}, {"s1": 16}) is None

    dag = {
        "tensors": {
            "t0": {
                "symbolic_shape": {
                    "dims": [{"type": "ceildiv", "left": s1, "right": 4}, {"type": "floordiv", "left": s1, "right": 8}]
                }
            }
        }
    }
    assert cr.axis_units(dag, "s1") == [8]
