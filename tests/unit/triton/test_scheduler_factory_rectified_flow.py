"""Unit tests for TritonSchedulerFactory RectifiedFlowScheduler / rectified_flow mapping."""
from __future__ import annotations

import ast
from pathlib import Path

from neurobrix.triton.scheduler.factory import TritonSchedulerFactory, _FLOW_EULER
from neurobrix.triton.scheduler.flow_euler import TritonFlowEulerScheduler


def _core_flow_euler_keys() -> set[str]:
    """Parse pytorch/core/module/scheduler/factory.py _REGISTRY keys targeting flow.flow_euler without importing torch."""
    repo_root = Path(__file__).resolve().parents[3]
    factory_src = (repo_root / "src" / "neurobrix" / "pytorch" / "core" / "module" / "scheduler" / "factory.py").read_text()
    tree = ast.parse(factory_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "_REGISTRY":
            registry = ast.literal_eval(node.value)
            return {k for k, (mod, _) in registry.items() if mod == "flow.flow_euler"}
    raise AssertionError("_REGISTRY not found in core scheduler factory")


def test_triton_scheduler_factory_maps_rectified_flow_matching_core() -> None:
    core_keys = _core_flow_euler_keys()
    assert {"RectifiedFlowScheduler", "rectified_flow"} <= core_keys
    assert core_keys <= set(_FLOW_EULER)

    for name in ("RectifiedFlowScheduler", "rectified_flow"):
        for key in ("_class_name", "scheduler"):
            sched = TritonSchedulerFactory.create({key: name})
            assert isinstance(sched, TritonFlowEulerScheduler)
