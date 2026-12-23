"""Every flow the catalogue declares is reached by the dispatcher, and no flow module is an orphan.

`core/flow/stages/kokoro.py` and `vibevoice.py` sat in the tree for weeks reached by nothing (the
native Kokoro handlers had no caller; the VibeVoice ones answered executions of the `audio` flow
that no `audio` container declares) and still read raw vendor names the complete vocabulary renames.
They were removed on 2026-10-04 (the supervisor's decision). These cells keep an orphan from coming back unseen:

* every flow type the catalogue declares (`data/catalogue_flows.json`, read from the 49 cached
  containers' topology.json) and every family declares (`config/families/*.yml` `execution.flow_type`) has
  its dispatch branch (`GraphExecutor._create_flow_handler`), its compiled module that registers it,
  and its Triton module;
* the `audio` flow, which dispatches on each stage's `execution`, runs every execution its
  containers declare, with ONE set in both engines;
* the other flows that read `execution` name every value their containers declare; those that do
  not read it carry their declared executions as labels - pinned here, so a new one is seen;
* every module under `core/flow/` and `triton/flow/` is imported by another engine module (an
  orphan stage file goes red).

What these would do with an orphan stage file re-added: the last cell fails naming it; with a
declared execution the dispatcher does not run: the audio cell fails.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
CATALOGUE = json.loads((Path(__file__).parent / "data" / "catalogue_flows.json").read_text())["flows"]

# Flows whose handlers drive their components by name and never read a stage's `execution`: the
# values their containers declare are labels (the container builder writes them), measured 2026-10-04.
LABELS_ONLY = {
    "autoregressive_generation": {"autoregressive", "forward"},
    "dual_ar": {"dual_ar", "forward"},
    "rnnt": {"rnnt_greedy", "rnnt_joint", "forward"},
    "tts_llm": {"autoregressive", "forward"},
    "next_token_diffusion": {"diffusion", "native_acoustic_decoder", "forward"},
}

# A flow that runs its forward stages by their `execution` and its decoder by its declared name
# (`flow.generation.lm_component`): the decoder's stage carries its execution as a label.
DECODER_BY_NAME = {"encoder_decoder": {"autoregressive"}, "audio_llm": {"autoregressive"}}

# A flow both branches inherit from one module of `core/flow`, which reads its stages.
SHARED = {"encoder_decoder": ROOT / "core" / "flow" / "encoder_decoder.py",
          "audio": ROOT / "core" / "flow" / "spoken_text.py"}


def _declared_flow_types():
    return {v["type"] for v in CATALOGUE.values() if v["type"]} | _family_flow_types()


def _family_flow_types():
    out = set()
    for y in (ROOT / "config" / "families").glob("*.yml"):
        ft = ((yaml.safe_load(y.read_text()) or {}).get("execution") or {}).get("flow_type")
        if ft:
            out.add(ft)
    return out


def _executions(flow_type):
    out = set()
    for v in CATALOGUE.values():
        if v["type"] == flow_type:
            out |= set(v["executions"])
    return out


#: the flow modules each branch's dispatcher imports: its own engine's (a branch never dispatches to the other's)
FLOW_PACKAGE = {"pytorch": "neurobrix.pytorch.core.flow.", "triton": "neurobrix.triton.flow."}


def _flow_type_match(test) -> str | None:
    import ast
    if (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "flow_type"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and isinstance(test.comparators[0].value, str)
    ):
        return test.comparators[0].value
    return None


def _dispatched(flow_type, branch):
    """The flow module the `branch` executor's dispatch branch for `flow_type` imports, as a path."""
    import ast
    tree = ast.parse((ROOT / branch / "core" / "runtime" / "executor.py").read_text())
    pkg_prefix = FLOW_PACKAGE[branch]
    methods = [
        node
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef) and cls.name == "RuntimeExecutor"
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in ("_standard_flow_cls", "_create_flow_handler")
    ]
    branch_body = None
    for fn in methods:
        for node in ast.walk(fn):
            if isinstance(node, ast.If) and _flow_type_match(node.test) == flow_type:
                branch_body = node.body
                break
        if branch_body is not None:
            break
    assert branch_body is not None, f"no dispatch branch for flow '{flow_type}' in the {branch} executor"
    imported = [
        stmt.module
        for stmt in branch_body
        if isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.module.startswith(pkg_prefix)
    ]
    assert imported, f"the {branch} dispatch branch of '{flow_type}' imports no {branch} flow module"
    return ROOT.parent / (imported[0].replace(".", "/") + ".py")


def _modules(flow_type):
    """(the compiled module that registers `flow_type`, the Triton module): the PyTorch executor dispatches to the
    first, the Triton executor to the second."""
    from neurobrix.core.flow.base import COMPILED_FLOW_MODULES
    core = ROOT.parent / (COMPILED_FLOW_MODULES[flow_type].replace(".", "/") + ".py")
    copy = ROOT / "pytorch" / core.relative_to(ROOT)          # a split compiled flow: its code is its pytorch copy
    core = copy if copy.exists() else core
    assert _dispatched(flow_type, "pytorch") == core, (flow_type, _dispatched(flow_type, "pytorch"), core)
    return core, _dispatched(flow_type, "triton")


def test_the_catalogue_is_the_49_and_the_families_declare_flows():
    assert len(CATALOGUE) == 49
    assert {"autoregressive_generation", "audio_llm", "iterative_process"} <= _family_flow_types()


def test_every_declared_flow_type_is_dispatched_in_both_engines():
    for t in sorted(_declared_flow_types()):
        core, triton = _modules(t)
        assert core.exists() and triton.exists(), t
        assert f'@register_flow("{t}")' in core.read_text(), f"{core} does not register '{t}'"


def test_the_audio_flow_runs_every_execution_its_containers_declare():
    from neurobrix.core.flow.spoken_text import STAGE_EXECUTIONS, SpokenText
    from neurobrix.pytorch.core.flow.audio import AudioEngine
    from neurobrix.triton.flow.audio import TritonAudioEngine
    assert all(engine.execute is SpokenText.execute for engine in (AudioEngine, TritonAudioEngine))
    assert _executions("audio") <= set(STAGE_EXECUTIONS)


def test_a_flow_that_reads_executions_names_every_declared_one_and_the_others_are_pinned():
    for t in sorted(_declared_flow_types() - {"audio"}):
        core, triton = _modules(t)
        srcs = core.read_text(), triton.read_text()
        if t in SHARED:
            assert all(f"from neurobrix.core.flow.{SHARED[t].stem} import" in s for s in srcs), t
            srcs = (SHARED[t].read_text(),) * 2
        declared = _executions(t)
        if all('"execution"' not in s and "stage_execution(" not in s for s in srcs):
            assert declared == LABELS_ONLY.get(t, set()), (t, declared)
            continue
        if t in DECODER_BY_NAME:
            assert all(re.search(r"\blm_component\(((self\.)?ctx\.pkg\.)?topology\)", s) for s in srcs), t
        for e in sorted(declared - DECODER_BY_NAME.get(t, set())):
            for s, p in zip(srcs, (core, triton)):
                assert f'"{e}"' in s, f"{p.name} reads executions and never names '{e}' ({t})"


def test_no_flow_module_is_an_orphan():
    texts = {p: p.read_text() for p in ROOT.rglob("*.py") if "triton_kernels_ref" not in p.parts}
    orphans = []
    for base in (ROOT / "core" / "flow", ROOT / "triton" / "flow"):
        for p in sorted(base.rglob("*.py")):
            if p.name == "__init__.py":
                continue
            dotted = ".".join(p.relative_to(ROOT.parent).with_suffix("").parts)
            name, pkg = p.stem, ".".join(p.parent.relative_to(ROOT.parent).parts)
            pats = [re.compile(rf"\b{re.escape(dotted)}\b"),
                    re.compile(rf"\bfrom {re.escape(pkg)} import [^\n]*\b{name}\b"),
                    re.compile(rf"\bfrom \.{name} import\b"), re.compile(rf"\bfrom \. import [^\n]*\b{name}\b")]
            used = any(q != p and (any(r.search(t) for r in pats[:2]) or
                                   (q.parent == p.parent and any(r.search(t) for r in pats[2:])))
                       for q, t in texts.items())
            if not used:
                orphans.append(p.relative_to(ROOT).as_posix())
    assert orphans == [], f"flow modules no engine module imports: {orphans}"
