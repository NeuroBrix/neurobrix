"""A plan prices the request it serves, on both branches (red line 23).

Prism's solve took a 1024x1024 batch of 2 when its caller gave no request, and the Apple budget tool planned at
`defaults.json` height, else 1024, at a batch of 2: a request nobody made. The solve now refuses by name; the tool
builds its request with the run's own builder (`run.request_input_config`). Device-free.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_solve_with_no_request_is_refused_by_name(branch):
    import importlib
    solver_mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    container = SimpleNamespace(get_neural_components=lambda: [SimpleNamespace(name="dit")],
                                get_manifest=lambda: {})
    with pytest.raises(solver_mod.PlanNotComputable, match="no request"):
        solver_mod.PrismSolver()._solve_at_rung(container, SimpleNamespace(devices=[]), None)


def test_the_budget_tool_plans_at_the_run_s_request():
    tree = ast.parse((ROOT / "tools" / "prism_apple_budget.py").read_text(encoding="utf-8"))
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "request_input_config" in called
    assert "InputConfig" not in called
    ints = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) is int}
    assert 1024 not in ints
