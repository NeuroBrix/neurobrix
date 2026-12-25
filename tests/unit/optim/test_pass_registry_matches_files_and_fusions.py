"""The optimization registry names exactly the pass files that exist, and the fusion gates read it as written.

Sub-engine: Optimisation et fusion (`core/optim/`, `core/fusion/`). Pure Python, no torch, no card.

What these tests would catch if the code were wrong:
- a `PASS_REGISTRY` entry naming a file absent from `passes/` (the phantoms `cancellation`, `layout`, `replay`), a
  provenance pointing elsewhere (`fusion/matcher.py`), or a pass file with no entry (`rope_fusion`,
  `dead_causal_mask`, `invariant`);
- an analyzer finding class neither a pass nor declared analysis-only (the report would refuse it at run time);
- a FLOATING fusion pass turned on by default, or an EXACT one whose default the gate reader ignores;
- the MoE and Gated Delta Rule load fusions copied back into a branch normalizer instead of the shared core half.
"""
from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

import neurobrix.core.optim.passes as passes_pkg
from neurobrix.core.fusion import registry as fusion_registry
from neurobrix.core.fusion.registry import FUSION_REGISTRY
from neurobrix.core.optim import policy
from neurobrix.core.optim.policy import (ANALYSIS_ONLY, NON_PASS_MODULES, OPTIM_LEVELS, PASS_REGISTRY, GateClass,
                                         gate_class_of)
from neurobrix.core.optim.report import AnalysisReport, Finding

PASSES_DIR = Path(passes_pkg.__file__).parent
OPTIM_DIR = PASSES_DIR.parent
SRC = OPTIM_DIR.parent.parent


def _pass_files() -> set:
    return {f"passes/{p.name}" for p in PASSES_DIR.glob("*.py")}


def test_the_registry_and_the_pass_files_are_one_to_one():
    on_disk = _pass_files() - NON_PASS_MODULES
    declared = {p.provenance for p in PASS_REGISTRY.values()}
    assert declared == on_disk, (f"declared without a file: {sorted(declared - on_disk)}; "
                                 f"a pass file without an entry: {sorted(on_disk - declared)}")


def test_every_entry_is_named_after_its_own_module():
    for name, p in PASS_REGISTRY.items():
        assert p.name == name
        assert p.provenance == f"passes/{name}.py", (name, p.provenance)
        assert (OPTIM_DIR / p.provenance).is_file(), p.provenance


def test_the_non_pass_modules_exist_and_are_not_passes():
    for rel in NON_PASS_MODULES:
        assert (OPTIM_DIR / rel).is_file(), f"stale exclusion {rel}"
        assert Path(rel).stem not in PASS_REGISTRY


def test_an_analysis_only_class_has_no_file_and_no_entry():
    assert ANALYSIS_ONLY, "the analyzer reports cancellation and layout sites"
    for name in ANALYSIS_ONLY:
        assert name not in PASS_REGISTRY
        assert not (PASSES_DIR / f"{name}.py").exists(), f"{name} has a pass file: register it as a pass"


def _analyzer_categories() -> set:
    tree = ast.parse((OPTIM_DIR / "analyzer.py").read_text(encoding="utf-8"))
    cats = set()
    named = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "category" and isinstance(node.value, ast.Constant):
            cats.add(node.value.value)
        if isinstance(node, ast.keyword) and node.arg == "category" and isinstance(node.value, ast.Name):
            named.add(node.value.id)                 # category=cat: read what `cat` is assigned below
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in named for t in node.targets):
            vals = [node.value.body, node.value.orelse] if isinstance(node.value, ast.IfExp) else [node.value]
            for v in vals:                           # cat = "algebraic" if int else "cancellation"
                assert isinstance(v, ast.Constant) and isinstance(v.value, str), ast.dump(node)
                cats.add(v.value)
    return cats


def test_every_class_the_analyzer_reports_is_known_to_the_report():
    cats = _analyzer_categories()
    assert {"cancellation", "layout", "fusion_vertical", "fusion_horizontal"} <= cats
    rep = AnalysisReport(model="m", component="c", graph_fingerprint="0", n_ops=0, n_tensors=0)
    for cat in sorted(cats):
        rep.add(Finding(category=cat, op_uids=["u"], detail="d"))
    gates = rep.to_dict()["gate_classes"]
    assert gates["cancellation"] == "floating" and gates["layout"] == "exact"
    assert gates["fusion_horizontal"] == "floating" and gates["fusion_vertical"] == "exact"


def test_an_unknown_class_is_refused_by_name():
    rep = AnalysisReport(model="m", component="c", graph_fingerprint="0", n_ops=0, n_tensors=0)
    with pytest.raises(ValueError, match="replay"):
        rep.add(Finding(category="replay", op_uids=["u"], detail="d"))
    with pytest.raises(ValueError, match="nope"):
        gate_class_of("nope")


def test_the_exact_level_holds_only_registered_exact_passes_on_by_default():
    for name in OPTIM_LEVELS["exact"]:
        p = PASS_REGISTRY[name]
        assert p.gate_class is GateClass.EXACT and p.default_on, name
    assert "fusion_horizontal" not in OPTIM_LEVELS["full"]
    assert PASS_REGISTRY["fusion_vertical"].default_on is True
    assert "fusion_vertical" in OPTIM_LEVELS["exact"]
    assert PASS_REGISTRY["fusion_horizontal"].default_on is False


# --- the fusion gate reader -------------------------------------------------------------------------------------

def test_each_gated_fusion_is_a_registered_pass_of_its_own_file():
    for name in fusion_registry._OPTIM_ENV:
        assert PASS_REGISTRY[name].provenance == f"passes/{name}.py"


@pytest.mark.parametrize("name", sorted(fusion_registry._OPTIM_ENV))
def test_the_default_is_the_registry_s_for_an_exact_pass_and_off_for_a_floating_one(name):
    p = PASS_REGISTRY[name]
    assert FUSION_REGISTRY.is_enabled(name, {}) is (p.default_on and p.gate_class is GateClass.EXACT)


def _with(monkeypatch, name, **changes):
    monkeypatch.setitem(policy.PASS_REGISTRY, name, dataclasses.replace(PASS_REGISTRY[name], **changes))


def test_a_floating_pass_marked_on_by_default_still_waits_to_be_named(monkeypatch):
    _with(monkeypatch, "fusion_horizontal", gate_class=GateClass.FLOATING, default_on=True)
    assert not FUSION_REGISTRY.is_enabled("fusion_horizontal", {})
    assert not FUSION_REGISTRY.is_enabled("fusion_horizontal", {"NBX_OPTIM_FUSION_HORIZONTAL": "0"})
    assert not FUSION_REGISTRY.is_enabled("fusion_horizontal", {"NBX_OPTIM_FUSION_HORIZONTAL": "false"})
    assert FUSION_REGISTRY.is_enabled("fusion_horizontal", {"NBX_OPTIM_FUSION_HORIZONTAL": "1"})


def test_an_exact_pass_on_by_default_runs_unless_switched_off(monkeypatch):
    _with(monkeypatch, "fusion_vertical", gate_class=GateClass.EXACT, default_on=True)
    assert FUSION_REGISTRY.is_enabled("fusion_vertical", {})
    assert not FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "0"})
    assert not FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_DISABLE_FUSION": "1"})
    assert not FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_DISABLE_FUSION_VERTICAL": "1"})


def test_an_exact_pass_off_by_default_runs_only_when_named(monkeypatch):
    _with(monkeypatch, "fusion_vertical", gate_class=GateClass.EXACT, default_on=False)
    assert not FUSION_REGISTRY.is_enabled("fusion_vertical", {})
    assert not FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "0"})
    assert not FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": ""})
    assert FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "1"})


# --- the three normalize.py -------------------------------------------------------------------------------------

_BRANCH_NORMALIZERS = ("pytorch/core/optim/passes/normalize.py", "triton/core/optim/passes/normalize.py")


def _imports(path: Path) -> set:
    mods = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_the_shared_half_imports_no_branch():
    mods = _imports(PASSES_DIR / "normalize.py")
    assert not any(m == "torch" or m.startswith(("torch.", "neurobrix.pytorch", "neurobrix.triton")) for m in mods), mods


@pytest.mark.parametrize("rel", _BRANCH_NORMALIZERS)
def test_no_branch_half_copies_the_load_fusions(rel):
    text = (SRC / rel).read_text(encoding="utf-8")
    assert "detect_and_fuse_moe" not in text and "detect_and_fuse_gated_delta_rule" not in text, rel
    assert "apply_load_fusions(out, family, declared_moe)" in text, rel


def _record_load_fusions(monkeypatch, fail_moe=False):
    from neurobrix.core.runtime.graph import gated_delta_rule_fusion, moe_fusion
    calls = []

    def moe(graph, family, **kw):
        calls.append(("moe", family, kw.get("norm_topk_prob"), kw.get("declared", False)))
        if fail_moe:
            raise KeyError("no router")

    monkeypatch.setattr(moe_fusion, "detect_and_fuse_moe", moe)
    monkeypatch.setattr(gated_delta_rule_fusion, "detect_and_fuse_gated_delta_rule",
                        lambda graph: calls.append(("gdr",)))
    return calls


def _empty():
    return {"tensors": {}, "ops": {}, "execution_order": []}


def test_the_load_fusions_run_moe_first_then_gdr(monkeypatch):
    from neurobrix.core.optim.passes.normalize import apply_load_fusions
    calls = _record_load_fusions(monkeypatch)
    apply_load_fusions(_empty(), "fam", None)
    apply_load_fusions(_empty(), "fam", False)
    apply_load_fusions(_empty(), "", True)
    assert calls == [("moe", "fam", None, False), ("gdr",), ("moe", "fam", False, True), ("gdr",), ("gdr",)]


def test_a_failed_moe_fusion_is_refused_by_name(monkeypatch):
    from neurobrix.core.optim.passes.normalize import apply_load_fusions
    _record_load_fusions(monkeypatch, fail_moe=True)
    with pytest.raises(RuntimeError, match="the MoE fusion failed on this graph.*KeyError"):
        apply_load_fusions(_empty(), "fam", None)


@pytest.mark.parametrize("module, mode", [("neurobrix.pytorch.core.optim.passes.normalize", "sequential"),
                                          ("neurobrix.triton.core.optim.passes.normalize", "triton_sequential")])
def test_both_branch_halves_apply_the_shared_load_fusions(monkeypatch, module, mode):
    import importlib
    if ".pytorch." in module:
        pytest.importorskip("torch")
    mod = importlib.import_module(module)
    calls = _record_load_fusions(monkeypatch)
    graph = _empty()
    out = mod.normalize_for_branch(graph, mode, "fam", declared_moe=True)
    assert calls == [("moe", "fam", True, True), ("gdr",)]
    assert out is not graph
