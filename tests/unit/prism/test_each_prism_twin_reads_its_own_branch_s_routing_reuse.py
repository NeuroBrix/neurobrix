"""RED_LINES A.3: each Prism twin reads the routing reuse curve its OWN branch measured, never the branch the process
happens to run (`branch_door.side()`): a PrismSolver of the PyTorch twin called on a host whose side is Triton reads
the PyTorch record, and the reverse. The twin names its branch to `core/runtime/routing_reuse.load`. No card."""
import json

import pytest

import neurobrix.core.dtype.calibration as calibration
import neurobrix.core.runtime.precision_contract as pc
from neurobrix import branch_door


def _twin(branch):
    if branch == "pytorch":
        pytest.importorskip("torch", reason="the PyTorch branch needs torch installed", exc_type=ModuleNotFoundError)          # the PyTorch twin's package imports torch
        import neurobrix.pytorch.prism.expert_topology as ET
    else:
        import neurobrix.triton.prism.expert_topology as ET
    return ET


def _other(branch):
    return "triton" if branch == "pytorch" else "pytorch"


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_twin_reads_its_own_branch_record_whatever_side_the_process_runs(monkeypatch, tmp_path, branch):
    ET = _twin(branch)
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path)
    monkeypatch.setattr(pc, "registry_model_name", lambda cache_path: "SomeMoE")
    monkeypatch.setattr(branch_door, "side", lambda: _other(branch))     # the process runs the OTHER branch
    art = tmp_path / "artifact"
    (art / "components" / "model").mkdir(parents=True)
    other = calibration.store_dir("SomeMoE", _other(branch))
    other.mkdir(parents=True)
    (other / "model.routing_reuse.json").write_text(json.dumps({"curve": {"8": 0.5}}))
    assert ET.routing_reuse(art, "model") is None          # only the other branch measured: nothing for this twin
    own = calibration.store_dir("SomeMoE", branch)
    own.mkdir(parents=True)
    (own / "model.routing_reuse.json").write_text(json.dumps({"curve": {"8": 0.3, "64": 0.93}}))
    assert ET.routing_reuse(art, "model") == [(8.0, 0.3), (64.0, 0.93)]


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_twin_plans_its_expert_frequency_from_its_own_branch_record(monkeypatch, tmp_path, branch):
    """The frequency an expert store fills its places by comes from the same branch as the curve: with [10, 0] in
    one branch and [0, 10] in the other, the twin pins its own branch's hot expert whatever side the process runs."""
    from types import SimpleNamespace
    ET = _twin(branch)
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path)
    monkeypatch.setattr(pc, "registry_model_name", lambda cache_path: "SomeMoE")
    monkeypatch.setattr(branch_door, "side", lambda: _other(branch))     # the process runs the OTHER branch
    art = tmp_path / "artifact"
    (art / "components" / "model").mkdir(parents=True)
    for b, freq in ((branch, [10, 0]), (_other(branch), [0, 10])):
        (calibration.store_dir("SomeMoE", b)).mkdir(parents=True)
        (calibration.store_dir("SomeMoE", b) / "model.routing_reuse.json").write_text(
            json.dumps({"curve": {"8": 0.5}, "n_experts": 2, "frequency": {"0": freq}}))
    topo = SimpleNamespace(layers=[SimpleNamespace(key="0", n_experts=2)])
    assert ET._plan_routing_frequency(topo, SimpleNamespace(cache_path=art), "model") == {"0": [10, 0]}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_every_recorded_frequency_call_of_a_twin_names_its_own_branch(branch):
    """Each branch twin's routing frequency reads (Prism plan, expert store cache setup) name their own branch, as
    their curve reads do; only shared callers (core) keep the process side."""
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[3] / "src" / "neurobrix" / branch
    calls = []
    for f in root.rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "recorded_frequency":
                kw = {k.arg: k.value for k in n.keywords}
                calls.append((f.name, isinstance(kw.get("branch"), ast.Constant) and kw["branch"].value == branch))
    assert {name for name, _ in calls} >= {"expert_topology.py", "expert_store.py"}
    assert all(ok for _, ok in calls), calls
