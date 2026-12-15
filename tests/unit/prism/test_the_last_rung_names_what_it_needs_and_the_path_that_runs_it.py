"""Prism's last refusal for capacity (`PrismSolver._fail_error`, both twins) says what the plan needs against what is
free and the path that runs it - never "This model cannot run on this machine", which was false where another engine
runs it. Before: Wan2.1-VACE at 720x1280 on an idle 16 GB card under the Triton engine (every plan computes on the
card, its host rungs included) was refused with "This model cannot run on this machine" while the same refusal said
that `--compiled` computes it on the host.

  * the Triton engine on a discrete card, the CPU plan of the PyTorch engine within the host RAM: the refusal is the
    typed one the command's door answers (`core/slow_consent.CpuPlanUnderPyTorch`, the busy re-plan's), giving what
    the binding component needs on the card against what is usable there, and the PyTorch engine's CPU plan;
  * the same, with a host RAM too small for that CPU plan: an untyped refusal (the door offers nothing that would not
    run), giving the card's figures and the CPU plan's host figures;
  * the compiled engine (its last rung is the CPU plan): the host figures; unified memory: the device's figures;
  * no user-facing string of the engine says "cannot run on this machine".

What each test would do if the code were wrong: the idle-card Triton refusal is a plain RuntimeError, so the door
refuses the default engine instead of offering the PyTorch CPU plan (red); its text says "cannot run on this machine"
or lacks the needed/usable figures (red); a CPU plan the host RAM cannot hold is offered (red)."""
from __future__ import annotations

import ast
import importlib
import pathlib
from types import SimpleNamespace

import pytest

from neurobrix.core.slow_consent import CpuPlanUnderPyTorch

MB = 1 << 20
TWINS = ("neurobrix.triton.prism.solver", "neurobrix.pytorch.prism.solver")
#: the Triton engine's refusal (its host rungs sized on the card, its CPU plan the PyTorch engine's) is its Prism's alone:
#: a --triton run is never planned by the PyTorch Prism (the branch door)
TRITON_TWIN = TWINS[:1]
CARD_MB, USABLE_MB, HOST_MB = 15845.0, 15072.0, 120000.0


def _card(unified: bool = False):
    return SimpleNamespace(device_string="mps:0" if unified else "cuda:0", capacity_mb=CARD_MB,
                           spec=SimpleNamespace(has_unified_memory=unified))


def _solver(twin: str, mode: str):
    mod = importlib.import_module(twin)
    solver = mod.PrismSolver()
    solver._mode = mode
    solver._strategies_tried = ["single_gpu", "lazy_sequential", "zero3", "layer_streaming", "cpu_streaming"]
    solver._layer_streaming_declined = "transformer: one block's activations at 158,400 tokens need 21,300 MB"
    if mode == "triton":
        # the host rung sized on the card (`_size_host_placement_on_device`): the transformer overflows it
        solver._host_device_overflow = {"cpu_streaming": ("cuda:0", USABLE_MB, {"transformer": 57000.0})}
    comps = [(n, mod.ComponentMemory(component_name=n, weight_bytes=int(w * MB), activation_bytes=int(a * MB),
                                     overhead_bytes=0))
             for n, w, a in (("transformer", 6000.0, 51000.0), ("vae", 500.0, 3000.0))]
    return solver, comps


def _refusal(twin: str, mode: str, host_mb=HOST_MB, unified: bool = False) -> RuntimeError:
    solver, comps = _solver(twin, mode)
    with pytest.raises(RuntimeError) as refused:
        solver._fail_error(comps, [_card(unified)], host_mb=host_mb)
    return refused.value


@pytest.mark.parametrize("twin", TRITON_TWIN)
def test_the_idle_card_triton_refusal_is_the_typed_cpu_plan_the_door_answers(twin):
    refusal = _refusal(twin, "triton")
    assert isinstance(refusal, CpuPlanUnderPyTorch), type(refusal)
    assert refusal.strategy == "cpu_execution" and refusal.strategy_label == "Full CPU execution"
    head = str(refusal).split("\n\n")[0]
    assert "cannot run" not in str(refusal), head
    assert "transformer needs 57,000 MB on cuda:0 while 15,072 MB are usable there" in head, head
    assert "57,000 MB of host RAM" in head and "120,000 MB are available" in head, head
    assert head.endswith("The CPU plan runs under the PyTorch engine (`--compiled`)."), head


@pytest.mark.parametrize("twin", TRITON_TWIN)
def test_a_cpu_plan_the_host_cannot_hold_is_never_offered(twin):
    refusal = _refusal(twin, "triton", host_mb=16000.0)
    assert not isinstance(refusal, CpuPlanUnderPyTorch), "the PyTorch CPU plan would not run either"
    head = str(refusal).split("\n\n")[0]
    assert "cannot run" not in str(refusal), head
    assert "57,000 MB on cuda:0 while 15,072 MB are usable there" in head, head
    assert "57,000 MB of host RAM" in head and "16,000 MB are available" in head, head


@pytest.mark.parametrize("twin", TWINS)
def test_the_compiled_last_rung_says_the_host_figures(twin):
    refusal = _refusal(twin, "compiled", host_mb=16000.0)
    assert not isinstance(refusal, CpuPlanUnderPyTorch)
    head = str(refusal).split("\n\n")[0]
    assert "cannot run" not in str(refusal), head
    assert "57,000 MB of host RAM for transformer" in head and "16,000 MB are available" in head, head


@pytest.mark.parametrize("twin", TWINS)
def test_unified_memory_says_the_device_figures(twin):
    refusal = _refusal(twin, "triton" if twin.startswith("neurobrix.triton") else "compiled", unified=True)
    assert not isinstance(refusal, CpuPlanUnderPyTorch), "unified memory: the host rungs free no byte of the device"
    head = str(refusal).split("\n\n")[0]
    assert "cannot run" not in str(refusal), head
    assert "57,000 MB" in head and "15,845 MB are usable" in head and "mps:0" in head, head


def _said_strings(tree: ast.AST):
    """The strings a module says (constants and f-string parts), its docstrings left out (they may quote a sentence)."""
    docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            yield node.lineno, node.value


def test_no_user_facing_string_says_cannot_run_on_this_machine():
    src = pathlib.Path(__file__).resolve().parents[3] / "src" / "neurobrix"
    said = [f"{p.relative_to(src)}:{line}" for p in src.rglob("*.py")
            for line, text in _said_strings(ast.parse(p.read_text(errors="replace")))
            if "cannot run on this machine" in text.lower()]
    assert said == [], said
