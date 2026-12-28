"""Contract tests for OperationSplitter separation across PyTorch and Triton branches."""
from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

SRC_ROOT = Path(__file__).resolve().parents[3] / "src" / "neurobrix"

LEGACY_NAMES = (
    "OpLevel" + "Tiling",
    "op_level_" + "tiling",
    "runtime_op_" + "tiling",
    "op_tiling_" + "declined",
    "_op_" + "tiling_" + "declined",
    "_op_" + "tiling_" + "plans",
    "_op_" + "tiling_" + "from_rung",
    "_op_" + "tiling_" + "priced",
    "_OP_TILING_" + "SAID",
    "op_tiling_" + "priced",
    "from_op_level_" + "constraint",
)


def test_no_legacy_operation_split_names_remain_in_src():
    """Every legacy op-level tiling identifier renamed by #4143 must be absent from src/neurobrix/."""
    hits = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in LEGACY_NAMES:
            if token in text:
                hits.append(f"{path.relative_to(SRC_ROOT)}:{token}")
    assert not hits, f"Legacy names still in src/: {hits}"


def test_operation_split_sizes_reexports_match_exact_symbols():
    """Both branches re-export the exact same operation-split size rules without permutation."""
    from nbxtensor import tuning as nbx_tuning
    from neurobrix.triton import operation_split_sizes as tr_sizes

    lib_ts = nbx_tuning.tiling_sizes()
    for name in tr_sizes.__all__:
        assert getattr(tr_sizes, name) is getattr(lib_ts, name), f"triton mismatch on {name}"

    try:
        from neurobrix.pytorch import operation_split_sizes as pt_sizes
        from neurobrix.pytorch import tiling_sizes as pt_ts
    except ImportError:
        return

    assert pt_sizes.__all__ == tr_sizes.__all__
    for name in pt_sizes.__all__:
        assert getattr(pt_sizes, name) is getattr(pt_ts, name), f"pytorch mismatch on {name}"


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_prism_solver_exposes_operation_split_rung(branch: str):
    """Both PyTorch and Triton PrismSolver expose _try_operation_split, _detect_operation_split_pairs,
    and ExecutionPlan.operation_split / operation_split_declined."""
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.prism.solver import ExecutionPlan, PrismSolver
    else:
        from neurobrix.triton.prism.solver import ExecutionPlan, PrismSolver

    assert hasattr(PrismSolver, "_try_operation_split")
    assert hasattr(PrismSolver, "_detect_operation_split_pairs")
    plan = ExecutionPlan(strategy="operation_split", components={}, target_dtype="float16", total_memory_mb=0.0, component_memory={})
    assert plan.operation_split == {}
    assert plan.operation_split_declined is None
    src = inspect.getsource(PrismSolver._try_operation_split)
    assert "\"operation_split\"" in src


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_executor_wires_plan_operation_split_into_graph_executor(branch: str, monkeypatch):
    """Both PyTorch and Triton RuntimeExecutor._apply_plan_tiling read plan.operation_split
    and wire OperationSplitter into the component graph executor."""
    from neurobrix.core.module.operation_splitter import OperationSplitPlan

    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.module import operation_splitter as mod
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
    else:
        from neurobrix.triton.core.module import operation_splitter as mod
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    op_plan = OperationSplitPlan("model")
    op_plan.add_tiled_op("aten.convolution::0", "aten::convolution", 2)
    op_plan.inplace_adds = []

    registered = []

    def fake_register(self, ge, *args, **kwargs):
        registered.append((self.plan, ge))
        return 1

    monkeypatch.setattr(mod.OperationSplitter, "register_into_graph_executor", fake_register)

    fake_ge = MagicMock()
    fake_ge.graph_executor = None
    fake_ge.register_op_uid_interceptors = MagicMock()

    exec_obj = RuntimeExecutor.__new__(RuntimeExecutor)
    exec_obj._tiling_autodetect_cache = {}
    exec_obj.plan = SimpleNamespace(component_tiling={}, operation_split={"model": op_plan})
    exec_obj.executors = {"model": fake_ge}
    exec_obj._apply_plan_tiling()

    assert registered == [(op_plan, fake_ge)]
