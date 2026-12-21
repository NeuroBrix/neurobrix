"""Every store the engine keeps under its home is declared once (`core/state/engine_stores.STORES`) with how it keeps the
two branches apart, and a branch never reads what the other measured (RED_LINES A.3).

The precision calibration record and the routing reuse record were kept at `calibration/<model>/...` with no branch
in the path: a record a Triton run measured was applied by a PyTorch run, and the reverse (2026-12-21). They are now
kept under `calibration/<model>/<branch>/`; an old unkeyed record is not read (the next run measures again).

Card-less, torch-free (the store table and the stores are core).

What this test would do if the code were wrong: a record written by one branch read by the other (red at the
isolation cells); a new path built from the engine home, or a module building a path from the calibration store's
root, that the table does not declare (red at the scan cells); a row no code builds any more (red); a one-branch store
named by a module of the other branch (red)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from neurobrix import branch_door
from neurobrix.core.dtype import calibration as cal
from neurobrix.core.state import engine_stores as ES

SRC = Path(__file__).resolve().parents[3] / "src"
PACKAGE = SRC / "neurobrix"
MODEL, COMPONENT = "ModelM", "transformer"


# ---------------------------------------------------------------------------
# The scan: every path the code builds from the engine home, and every module that builds one from the calibration
# store's root, read from the source (ast).
# ---------------------------------------------------------------------------

#: the functions that return the engine home (`core/paths`)
_DOORS = {"engine_home", "neurobrix_home"}


def _modules():
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(SRC).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        yield ".".join(parts), ast.parse(path.read_text(encoding="utf-8"))


def _constants(tree) -> dict:
    """The module's own top-level string constants (`PROBE_CACHE_NAME = "..."`), read where a path names one."""
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out[target.id] = node.value.value
    return out


def _render(node, consts) -> str:
    """A path segment as the table states it: a literal as written, a computed part as `{its expression}`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{" + ast.unparse(v.value) + "}" for v in node.values)
    return "{" + ast.unparse(node) + "}"


def _door_names(module: str, tree) -> set:
    """The names this module calls the home's doors by (an `import ... as` alias included); the doors' own module
    calls them by their names."""
    names = set(_DOORS) if module == "neurobrix.core.paths" else set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "neurobrix.core.paths":
            names |= {a.asname or a.name for a in node.names if a.name in _DOORS}
    return names


def _is_root(node, names) -> bool:
    """A call of a home door, or `Path.home() / ".neurobrix"`."""
    if isinstance(node, ast.Call):
        f = node.func
        return (isinstance(f, ast.Name) and f.id in names) or (isinstance(f, ast.Attribute) and f.attr in _DOORS)
    return (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant) and node.right.value == ".neurobrix"
            and isinstance(node.left, ast.Call) and isinstance(node.left.func, ast.Attribute)
            and node.left.func.attr == "home")


def _built_paths(module: str, tree):
    """{path under the home this module builds}: the segments joined to each root (`/`, `os.path.join`, through
    `str()` / `Path()`). A root no segment is joined to counts as the home itself ("") where a module-level name holds
    it (a directory of the module's files); the doors' own definitions return it as is."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    names, consts, out = _door_names(module, tree), _constants(tree), set()
    for node in ast.walk(tree):
        if not _is_root(node, names):
            continue
        segs, cur = [], node
        while True:
            p = parents.get(cur)
            if isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id in ("str", "Path") \
                    and p.args and p.args[0] is cur:
                cur = p
            elif isinstance(p, ast.BinOp) and isinstance(p.op, ast.Div) and p.left is cur:
                segs.append(_render(p.right, consts))
                cur = p
            elif isinstance(p, ast.Call) and isinstance(p.func, ast.Attribute) and p.func.attr == "join" \
                    and p.args and p.args[0] is cur:
                segs += [_render(a, consts) for a in p.args[1:]]
                cur = p
            else:
                break
        if segs:
            out.add("/".join(segs))
        elif isinstance(parents.get(cur), ast.Assign) and parents[cur] in tree.body:
            out.add("")
    return out


def _store_root_users():
    """The modules (the calibration module aside) that name the calibration store's root."""
    users = set()
    for module, tree in _modules():
        if module == "neurobrix.core.dtype.calibration":
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.Name) and node.id == "STORE_ROOT") or \
                    (isinstance(node, ast.Attribute) and node.attr == "STORE_ROOT"):
                users.add(module)
    return users


def _names_in(module: str) -> set:
    tree = dict(_modules())[module]
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
           {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}


@pytest.fixture(scope="module")
def found():
    """{(module, path)} the code builds from the engine home."""
    return {(module, p) for module, tree in _modules() for p in _built_paths(module, tree)}


def test_every_path_built_from_the_engine_home_is_a_declared_store(found):
    undeclared = sorted((m, p) for m, p in found
                        if not any(m in s.modules and p in s.paths for s in ES.STORES))
    assert not undeclared, (f"paths built under the engine home that core/state/engine_stores.STORES does not declare "
                            f"(declare each with its branch keying, RED_LINES A.3): {undeclared}")


def test_every_declared_store_is_built_by_the_modules_it_names(found):
    stale = []
    for s in ES.STORES:
        if s.calibration:
            continue
        for p in s.paths:
            if not any((m, p) in found for m in s.modules):
                stale.append((s.name, "path", p))
        for m in s.modules:
            if not any((m, p) in found for p in s.paths):
                stale.append((s.name, "module", m))
    assert not stale, f"declared stores no code builds any more: {stale}"


def test_every_module_building_on_the_calibration_root_is_a_declared_store():
    """A store kept under the calibration store's root is declared: one keyed in its file names that root itself; one
    keyed by a branch directory goes through `calibration.store_dir` and never names the root."""
    in_file = {m for s in ES.STORES if s.calibration and s.keying != ES.BRANCH_DIR for m in s.modules}
    assert _store_root_users() == in_file, (
        f"modules naming calibration.STORE_ROOT {sorted(_store_root_users())} != the stores declared keyed in their "
        f"file {sorted(in_file)}: a store built on the root bypasses the branch directory (`calibration.store_dir`)")
    for s in ES.STORES:
        if s.calibration and s.keying == ES.BRANCH_DIR:
            for m in s.modules:
                if m != "neurobrix.core.dtype.calibration":
                    assert {"store_dir", "store_path"} & _names_in(m), f"{s.name}: {m} builds no path through store_dir"


def test_every_row_states_a_keying_and_its_reason_and_a_one_branch_store_lives_in_its_branch():
    assert [s.name for s in ES.STORES] == list(dict.fromkeys(s.name for s in ES.STORES)), "a store declared twice"
    for s in ES.STORES:
        assert s.keying in ES.KEYINGS and s.reason.strip() and s.modules, s
        if s.keying == ES.ONE_BRANCH:
            assert s.owner in ES.BRANCHES and all(m.startswith(f"neurobrix.{s.owner}.") for m in s.modules), s
        else:
            assert s.owner is None, s
    assert ES.BRANCHES == tuple(sorted({branch_door.side_of(m) for m in branch_door.TRITON_MODES | branch_door.PYTORCH_MODES}))


def test_a_branch_outside_the_engine_is_refused_by_name():
    with pytest.raises(ValueError, match="ZERO FALLBACK: no engine store part for branch 'cuda'"):
        ES.branch_key("cuda")


# ---------------------------------------------------------------------------
# The isolation: what one branch wrote, the other does not read.
# ---------------------------------------------------------------------------

_MODES = {"pytorch": "compiled", "triton": "triton"}
_OTHER = {"pytorch": "triton", "triton": "pytorch"}


@pytest.fixture
def store(tmp_path, monkeypatch):
    """The calibration store under tmp, no census session left behind; a container whose manifest names MODEL."""
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "calibration")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False, raising=False)
    monkeypatch.setattr(cal, "_DECODING", set())
    cache = tmp_path / "cache" / MODEL
    cache.mkdir(parents=True)
    (cache / "manifest.json").write_text(json.dumps({"model_name": MODEL, "family": "llm"}), encoding="utf-8")
    return str(cache)


def _runs(branch):
    """The process runs `branch` (the door's choice, as `branch_door.choose` records it)."""
    branch_door._CHOSEN[0] = branch          # reset after the test (tests/conftest.py `_branch_door_unchosen`)


def _dag():
    return {"component_name": COMPONENT, "execution_order": ["op_mm"], "tensors": {},
            "ops": {"op_mm": {"op_type": "aten::mm", "input_tensor_ids": [], "output_tensor_ids": []}}}


@pytest.mark.parametrize("writer", ["pytorch", "triton"])
def test_a_precision_record_one_branch_measured_is_never_read_by_the_other(store, writer):
    from neurobrix.core.runtime import precision_contract as pc
    census = cal.RangeCensus()
    census.bind(_dag())
    census.observe_host("op_mm", 70000.0, False)
    census.pass_done()
    _runs(writer)
    cal.write_measured(store, COMPONENT, census, _MODES[writer])
    assert pc.load_calibration(store, COMPONENT, None).max_abs == {"op_mm": 70000.0}
    _runs(_OTHER[writer])
    assert pc.load_calibration(store, COMPONENT, None) is None, f"a {_OTHER[writer]} run read the {writer} record"
    assert cal.load_record(MODEL, COMPONENT) is None


def test_a_record_kept_before_the_branch_key_is_not_read(store):
    rec = cal.CalibrationRecord.build(MODEL, COMPONENT, _dag(), {"op_mm": 1.0}, stimulus={}, passes=1,
                                      reference="conservative")
    rec.save(cal.STORE_ROOT / MODEL / f"{COMPONENT}.json")              # the unkeyed layout
    for branch in ES.BRANCHES:
        _runs(branch)
        assert cal.load_record(MODEL, COMPONENT) is None


@pytest.mark.parametrize("writer", ["pytorch", "triton"])
def test_a_routing_reuse_record_one_branch_measured_is_never_read_by_the_other(store, monkeypatch, writer):
    from neurobrix.core.runtime import routing_reuse as rr
    monkeypatch.setattr(rr, "_LIVE", [])
    trace = rr.ExpertTrace(MODEL, COMPONENT, writer, top_k=2, n_experts=4)
    for routed in ([0, 1], [0, 2], [0, 1]):
        trace.note("block.0", routed)
    written = trace.write("test")
    assert written == cal.STORE_ROOT / MODEL / writer / f"{COMPONENT}.routing_reuse.json"
    _runs(writer)
    assert rr.load(MODEL, COMPONENT)["frequency"] == {"block.0": [3, 2, 1, 0]}
    assert rr.recorded_frequency(store, COMPONENT, n_experts=4) == {"block.0": [3, 2, 1, 0]}
    _runs(_OTHER[writer])
    assert rr.load(MODEL, COMPONENT) is None, f"a {_OTHER[writer]} run read the {writer} routing record"
    assert rr.recorded_frequency(store, COMPONENT, n_experts=4) is None


@pytest.mark.parametrize("writer", ["compiled", "triton"])
def test_a_fact_kept_in_one_file_per_model_is_read_by_its_own_engine_only(store, writer):
    from neurobrix.core.memory import observed_demand as od
    from neurobrix.core.runtime import runtime_growth as rg
    other = {"compiled": "triton", "triton": "compiled"}[writer]
    od.record_persisted(MODEL, writer, "volta", COMPONENT, 512.0)
    assert od.load_persisted(MODEL, writer, "volta") == {COMPONENT: 512.0}
    assert od.load_persisted(MODEL, other, "volta") == {}
    rg.record(MODEL, writer, "volta", {0: 100.0}, {0: 300.0})
    assert rg.load(MODEL, writer, "volta") == 200.0 and rg.load(MODEL, other, "volta") is None


def test_the_quant_cache_and_a_render_checkpoint_name_another_place_per_branch(monkeypatch, tmp_path):
    from neurobrix.core.runtime import render_checkpoint as rc
    from neurobrix.core.state.quant_cache_layout import quant_cache_root
    assert len({quant_cache_root(b) for b in ES.BRANCHES}) == len(ES.BRANCHES)
    assert all(quant_cache_root(b).name == b for b in ES.BRANCHES)
    monkeypatch.setenv("NBX_RENDER_CHECKPOINT", str(tmp_path))
    # each flow's identity names its engine (`extra["engine"]`): the other engine's render resumes nothing
    paths = {e: rc.RenderCheckpoint.from_env(model=MODEL, num_steps=4, extra={"global.seed": 1, "engine": e}).path
             for e in ("compiled", "triton")}
    assert paths["compiled"] != paths["triton"]


@pytest.mark.parametrize("mode", ["triton", "triton_sequential", "compiled", "sequential"])
def test_a_run_files_the_demand_it_ran_out_of_memory_at_under_its_own_engine(store, mode):
    """A run's re-plan records the demand a component ran out of device memory at (`arm_replan`'s `record_observed`)
    under the engine its branch's Prism reads it for (`engine_of(mode)`): a `--triton-sequential` run's was filed under
    the compiled engine, read by the PyTorch branch's plan."""
    if mode in branch_door.PYTORCH_MODES:
        pytest.importorskip("torch", reason="the PyTorch branch needs torch installed", exc_type=ModuleNotFoundError)
    from types import SimpleNamespace
    from neurobrix.cli.commands import run as R
    from neurobrix.core.memory import observed_demand as od
    branch_door._CHOSEN[0] = branch_door.side_of(mode)
    executor = SimpleNamespace()
    hw = SimpleNamespace(devices=[SimpleNamespace(architecture="volta", get_device_string=lambda: "cpu")])
    R.arm_replan(executor, mode, None, hw, None, store, None, None)
    executor.replan.record_observed(COMPONENT, 512.0)
    mine, other = branch_door.engine_of(mode), {"compiled": "triton", "triton": "compiled"}[branch_door.engine_of(mode)]
    assert od.load_persisted(MODEL, mine, "volta") == {COMPONENT: 512.0}
    assert od.load_persisted(MODEL, other, "volta") == {}
