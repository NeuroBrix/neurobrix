"""Every store the engine keeps under its home is declared once (`core/state/engine_stores.STORES`) with where it lives
and how it keeps the two branches apart, and a branch never reads what the other measured (RED_LINES A.3).

The precision calibration record and the routing reuse record were kept at `calibration/<model>/...` with no branch
in the path: a record a Triton run measured was applied by a PyTorch run, and the reverse (2026-12-21). The home's
stores were then scattered at its root (calibration/, replay_cache/, checkpoints/, hardware/, the probe...), some
keyed by branch inside their file. The home now holds config/ (a person's choices and the machine's facts, common to
both branches), cache/ and store/ (the extracted and the downloaded containers, unchanged) and .cache/ (what the engine
writes while it works: .cache/<branch>/ what one branch wrote) (the owner, 2026-12-21). Nothing is read at an old
place; a person's choices are moved once.

Card-less, torch-free (the store table and the stores are core).

What this test would do if the code were wrong: a record written by one branch read by the other (red at the
isolation cells); a new path built from the engine home, or a module building a path on the calibration store's
root, that the table does not declare (red at the scan cells); a row no code builds any more (red); a one-branch store
named by a module of the other branch (red); a store at the home's root, or a record read at its old place (red at the
layout cells)."""
from __future__ import annotations

import ast
import json
import os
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

#: the functions of `core/paths` that return a place in the engine home, and the place each names
_DOORS = {"engine_home": "", "neurobrix_home": "", "config_dir": "config", "work_cache": ".cache",
          "branch_cache": ".cache/{branch}", "store_dir": "store"}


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


def _door_names(module: str, tree) -> dict:
    """{the name this module calls a door by: the door} (an `import ... as` alias included); the doors' own module
    calls them by their names."""
    names = {d: d for d in _DOORS} if module == "neurobrix.core.paths" else {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "neurobrix.core.paths":
            names.update({a.asname or a.name: a.name for a in node.names if a.name in _DOORS})
    return names


def _root(node, names, consts):
    """The place a home door's call names (a branch given by name as it is written), "" for `Path.home() /
    ".neurobrix"`; None when `node` is neither."""
    if isinstance(node, ast.Call):
        f = node.func
        door = names.get(f.id) if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
        if door not in _DOORS:
            return None
        if door == "branch_cache" and node.args:
            return ".cache/" + _render(node.args[0], consts)
        return _DOORS[door]
    if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant) and node.right.value == ".neurobrix"
            and isinstance(node.left, ast.Call) and isinstance(node.left.func, ast.Attribute)
            and node.left.func.attr == "home"):
        return ""
    return None


def _built_paths(module: str, tree):
    """{path under the home this module builds}: the segments joined to each root (`/`, `os.path.join`, through
    `str()` / `Path()`). A root no segment is joined to counts as the place it names where a module-level name holds
    it (a directory of the module's files); the doors' own definitions return it as is."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    names, consts, out = _door_names(module, tree), _constants(tree), set()
    for node in ast.walk(tree):
        root = _root(node, names, consts)
        if root is None:
            continue
        segs, cur = [root] if root else [], node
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
        if len(segs) > bool(root):
            out.add("/".join(segs))
        elif isinstance(parents.get(cur), ast.Assign) and parents[cur] in tree.body:
            out.add(root)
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
    """A file kept in the calibration store is declared, keyed by its branch's directory: its module goes through
    `calibration.store_dir` and never names the store's root."""
    assert not _store_root_users(), (
        f"modules naming calibration.STORE_ROOT {sorted(_store_root_users())}: a store built on the root bypasses the "
        f"branch directory (`calibration.store_dir`)")
    for s in ES.STORES:
        if s.calibration:
            assert s.keying == ES.BRANCH_DIR, s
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
# The layout: config/, cache/, store/, .cache/<branch>/; nothing else at the home's root.
# ---------------------------------------------------------------------------

#: the only places at the home's root a store names: the configuration, the extracted and the downloaded containers, the
#: work cache, the home itself (the default daemon's socket, pid and log, a client's contract: wire-protocol.md), and
#: the old places of the files moved once from there (never read): the two files a person's choices are kept in, the
#: generated hardware profiles, and the render checkpoints
_ROOT_ENTRIES = {"config", "cache", "store", ".cache", ""}
_MOVED_ONCE = {"paths.json", "license_acceptances.json", "checkpoints", "hardware"}


def test_every_store_lives_in_config_or_cache_or_the_store(found):
    at_root = sorted((m, p) for m, p in found if p.split("/")[0] not in _ROOT_ENTRIES | _MOVED_ONCE)
    assert not at_root, f"stores at the engine home's root, outside config/, cache/, store/, .cache/ and the daemon's files: {at_root}"
    # the extracted models, and beside them the quantized weights (a dropped-weight model's only weights)
    assert {p for m, p in found if p.split("/")[0] == "cache"} == {"cache", "cache/quant/{branch}"}, \
        "a work file among the extracted models"
    for s in ES.STORES:
        if s.keying == ES.BRANCH_DIR and not s.calibration:
            assert all(p.startswith((".cache/{branch}/", "cache/quant/{branch}")) or p.split("/")[0] in _MOVED_ONCE
                       for p in s.paths), s
        if s.keying == ES.ONE_BRANCH:
            assert all(p.startswith((f".cache/{s.owner}/", "config/")) for p in s.paths), s


def test_the_layout_is_built_from_the_one_door(monkeypatch, tmp_path):
    from neurobrix.core import paths
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))
    monkeypatch.delenv("NEUROBRIX_CACHE", raising=False)
    assert paths.config_dir() == tmp_path / "config"
    assert paths.cache_dir() == tmp_path / "cache" and paths.store_dir() == tmp_path / "store"
    assert {b: paths.branch_cache(b) for b in ES.BRANCHES} == {b: tmp_path / ".cache" / b for b in ES.BRANCHES}
    for b in ES.BRANCHES:
        _runs(b)
        assert paths.branch_cache() == tmp_path / ".cache" / b


@pytest.fixture
def legacy(monkeypatch, tmp_path):
    """An upgraded machine: the configuration file at ~/.neurobrix/paths.json (its old place), the doors not yet asked
    in this process, no environment override."""
    from neurobrix.core import paths
    root = tmp_path / "root"
    monkeypatch.setattr(paths, "_ROOT_CONFIG_FILE", root / "paths.json")
    monkeypatch.setattr(paths, "CONFIG_FILE", root / "config" / "paths.json")
    monkeypatch.setattr(paths, "_MOVED", [False])
    for var in ("NEUROBRIX_HOME", "NEUROBRIX_CACHE", "NEUROBRIX_STORE"):
        monkeypatch.delenv(var, raising=False)
    root.mkdir()
    return paths, root


def _again(paths, monkeypatch):
    """A new process: the doors not yet asked."""
    monkeypatch.setattr(paths, "_MOVED", [False])


def test_a_python_caller_that_never_runs_the_cli_reads_the_moved_configuration(legacy, tmp_path):
    """NBXCache (and every `cache_dir` reader) asks the configuration's door, which moves the old paths.json first: the
    configured mount is used, not the default, and the file now lives in config/."""
    paths, root = legacy
    mount = tmp_path / "mount"
    mount.mkdir()
    (root / "paths.json").write_text(json.dumps({"cache": str(mount)}), encoding="utf-8")
    from neurobrix.nbx.cache import NBXCache
    assert NBXCache().cache_dir == mount
    assert not (root / "paths.json").exists()
    assert json.loads((root / "config" / "paths.json").read_text(encoding="utf-8")) == {"cache": str(mount)}
    assert paths.cache_dir() == mount


def test_a_persons_choices_are_moved_once_and_their_old_place_is_never_read(legacy, monkeypatch, tmp_path):
    paths, root = legacy
    home = tmp_path / "home"
    old_config, new_config = root / "paths.json", root / "config" / "paths.json"
    old_config.write_text(json.dumps({"home": str(home)}), encoding="utf-8")
    home.mkdir()
    (home / paths.LICENSE_ACCEPTANCES).write_text('{"m": {}}', encoding="utf-8")
    (home / "rig_protocol.cuda.json").write_text('{"backend": "cuda"}', encoding="utf-8")
    (home / "rig_protocol.json").write_text('{"backend": "metal"}', encoding="utf-8")
    (home / "hardware").mkdir()
    (home / "hardware" / "default-ab12.yml").write_text("edited: true\n", encoding="utf-8")
    assert paths.engine_home() == home                      # the first read moved it, and reads it at its new place
    assert not old_config.exists() and json.loads(new_config.read_text(encoding="utf-8")) == {"home": str(home)}
    assert not (home / paths.LICENSE_ACCEPTANCES).exists()
    assert paths.license_acceptances_file().read_text(encoding="utf-8") == '{"m": {}}'
    assert sorted(p.name for p in home.glob("rig_protocol*")) == []         # the rig protocols an operator declared
    assert (home / "config" / "rig_protocol.cuda.json").read_text(encoding="utf-8") == '{"backend": "cuda"}'
    assert (home / "config" / "rig_protocol.json").read_text(encoding="utf-8") == '{"backend": "metal"}'
    assert (home / "config" / "hardware" / "default-ab12.yml").read_text(encoding="utf-8") == "edited: true\n"
    assert not list((home / "hardware").iterdir())
    before = {f: f.stat().st_mtime_ns for f in (new_config, paths.license_acceptances_file())}
    _again(paths, monkeypatch)
    paths.move_user_choices_once()                          # a second start: nothing left to move, nothing changes
    assert {f: f.stat().st_mtime_ns for f in before} == before
    old_config.write_text("{}", encoding="utf-8")           # written at the root by an engine before config/
    (home / paths.LICENSE_ACCEPTANCES).write_text("{}", encoding="utf-8")
    _again(paths, monkeypatch)
    assert paths.engine_home() == home                      # config/ is the authority; the root copy is never read
    assert old_config.read_text(encoding="utf-8") == "{}" and (home / paths.LICENSE_ACCEPTANCES).exists()
    assert json.loads(new_config.read_text(encoding="utf-8")) == {"home": str(home)}
    assert paths.license_acceptances_file().read_text(encoding="utf-8") == '{"m": {}}'


def test_a_home_named_by_the_environment_moves_its_files_at_the_configuration_s_door(legacy, monkeypatch, tmp_path):
    """$NEUROBRIX_HOME: paths.json is never read, and `config_dir` still moves the home's own files first."""
    paths, _ = legacy
    home = tmp_path / "home"
    home.mkdir()
    (home / paths.LICENSE_ACCEPTANCES).write_text('{"m": {}}', encoding="utf-8")
    monkeypatch.setenv("NEUROBRIX_HOME", str(home))
    assert paths.license_acceptances_file().read_text(encoding="utf-8") == '{"m": {}}'
    assert not (home / paths.LICENSE_ACCEPTANCES).exists()


def test_a_relative_symlink_is_moved_to_the_file_it_names(legacy, tmp_path):
    """paths.json -> machine.json (relative): moved as is it would name config/machine.json, which does not exist."""
    paths, root = legacy
    mount = tmp_path / "mount"
    mount.mkdir()
    (root / "machine.json").write_text(json.dumps({"cache": str(mount)}), encoding="utf-8")
    (root / "paths.json").symlink_to("machine.json")
    assert paths.read_config() == {"cache": str(mount)}
    link = root / "config" / "paths.json"
    assert link.is_symlink() and Path(os.readlink(link)) == (root / "machine.json").resolve()
    assert not (root / "paths.json").is_symlink() and not (root / "paths.json").exists()
    assert (root / "machine.json").exists()                 # the file it names is not moved


def test_two_movers_of_one_file_move_it_once_and_never_overwrite(tmp_path):
    from neurobrix.core import paths
    old, new = tmp_path / "a.json", tmp_path / "config" / "a.json"
    old.write_text("old", encoding="utf-8")
    assert paths.move_once(old, new) and not paths.move_once(old, new)
    assert new.read_text(encoding="utf-8") == "old" and not old.exists()
    old.write_text("again", encoding="utf-8")
    assert not paths.move_once(old, new)
    assert new.read_text(encoding="utf-8") == "old" and old.read_text(encoding="utf-8") == "again"


def test_a_render_checkpoint_at_the_old_place_is_resumed_by_its_own_branch_only(monkeypatch):
    """Its name is its fingerprint, which names the engine that rendered it: the same render of the same branch moves
    it into that branch's directory; the other branch's render names another file and leaves it."""
    from neurobrix.core.paths import branch_cache, engine_home
    from neurobrix.core.runtime import render_checkpoint as rc
    monkeypatch.delenv("NBX_RENDER_CHECKPOINT", raising=False)
    old_dir = engine_home() / "checkpoints"
    old_dir.mkdir(parents=True)
    name = {b: rc.RenderCheckpoint.from_env(model=MODEL, num_steps=4, extra={"engine": b}).path.name
            for b in ES.BRANCHES}
    for f in old_dir.parent.joinpath(".cache").rglob("*.npz"):
        f.unlink()
    (old_dir / name["triton"]).write_bytes(b"resume point")
    _runs("pytorch")
    assert rc.RenderCheckpoint.from_env(model=MODEL, num_steps=4, extra={"engine": "pytorch"}) is not None
    assert (old_dir / name["triton"]).exists()
    _runs("triton")
    ck = rc.RenderCheckpoint.from_env(model=MODEL, num_steps=4, extra={"engine": "triton"})
    assert ck.path == branch_cache("triton") / "checkpoints" / name["triton"]
    assert ck.path.read_bytes() == b"resume point" and not (old_dir / name["triton"]).exists()


def test_info_json_names_the_extracted_models_where_they_always_were(monkeypatch, tmp_path):
    """Studio's discovery (`neurobrix info --json`): the same keys, `cache` the extracted models' folder (cache/, as
    before this layout), `store` the downloads, `models` the entries there; the engine's work files are not models."""
    from types import SimpleNamespace
    from neurobrix.cli.commands import info
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))
    monkeypatch.delenv("NEUROBRIX_CACHE", raising=False)
    monkeypatch.delenv("NEUROBRIX_STORE", raising=False)
    model = tmp_path / "cache" / "M"
    model.mkdir(parents=True)
    (model / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".cache" / "triton" / "calibration" / "M").mkdir(parents=True)
    (tmp_path / ".cache" / "triton" / "calibration" / "M" / "manifest.json").write_text("{}", encoding="utf-8")
    rec = info.info_record(SimpleNamespace())
    assert {"version", "package", "cache", "store", "python", "models", "hardware_profiles", "gpus", "branches",
            "supported_container_versions"} <= set(rec)
    assert rec["cache"] == str(tmp_path / "cache") and rec["store"] == str(tmp_path / "store")
    assert [m["name"] for m in rec["models"]] == ["M"]


# ---------------------------------------------------------------------------
# The isolation: what one branch wrote, the other does not read.
# ---------------------------------------------------------------------------

_MODES = {"pytorch": "compiled", "triton": "triton"}
_OTHER = {"pytorch": "triton", "triton": "pytorch"}


@pytest.fixture
def store(tmp_path, monkeypatch):
    """The calibration store under tmp, no census session left behind; a container whose manifest names MODEL."""
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / ".cache")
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


def test_a_record_kept_at_an_old_place_is_not_read(store):
    rec = cal.CalibrationRecord.build(MODEL, COMPONENT, _dag(), {"op_mm": 1.0}, stimulus={}, passes=1,
                                      reference="conservative")
    old = cal.STORE_ROOT.parent / "calibration" / MODEL
    rec.save(old / f"{COMPONENT}.json")                                  # the unkeyed layout
    for branch in ES.BRANCHES:
        rec.save(old / branch / f"{COMPONENT}.json")                     # the branch-keyed one at the home's root
    for branch in ES.BRANCHES:
        _runs(branch)
        assert cal.load_record(MODEL, COMPONENT) is None


@pytest.mark.parametrize("writer", ["pytorch", "triton"])
def test_a_routing_reuse_record_one_branch_measured_is_never_read_by_the_other(store, monkeypatch, writer):
    from neurobrix.core.runtime import routing_reuse as rr
    monkeypatch.setattr(rr, "_LIVE", [])
    record = rr.ExpertTrace(MODEL, COMPONENT, writer, top_k=2, n_experts=4)
    for routed in ([0, 1], [0, 2], [0, 1]):
        record.note("block.0", routed)
    written = record.write("test")
    assert written == cal.STORE_ROOT / writer / "calibration" / MODEL / f"{COMPONENT}.routing_reuse.json"
    _runs(writer)
    assert rr.load(MODEL, COMPONENT)["frequency"] == {"block.0": [3, 2, 1, 0]}
    assert rr.recorded_frequency(store, COMPONENT, n_experts=4) == {"block.0": [3, 2, 1, 0]}
    _runs(_OTHER[writer])
    assert rr.load(MODEL, COMPONENT) is None, f"a {_OTHER[writer]} run read the {writer} routing record"
    assert rr.recorded_frequency(store, COMPONENT, n_experts=4) is None


@pytest.mark.parametrize("writer", ["compiled", "triton"])
def test_a_fact_measured_per_architecture_is_read_by_its_own_engine_only(store, writer):
    from neurobrix.core.memory import observed_demand as od
    from neurobrix.core.runtime import runtime_growth as rg
    other = {"compiled": "triton", "triton": "compiled"}[writer]
    od.record_persisted(MODEL, writer, "volta", COMPONENT, 512.0)
    assert od.load_persisted(MODEL, writer, "volta") == {COMPONENT: 512.0}
    assert od.load_persisted(MODEL, other, "volta") == {}
    rg.record(MODEL, writer, "volta", {0: 100.0}, {0: 300.0})
    assert rg.load(MODEL, writer, "volta") == 200.0 and rg.load(MODEL, other, "volta") is None
    mine = cal.store_dir(MODEL, branch_door.side_of(writer))
    assert od.path(MODEL, writer).parent == rg.path(MODEL, writer).parent == mine


def test_the_quant_cache_stays_with_the_models_and_a_render_checkpoint_is_kept_in_its_branch_s_cache(monkeypatch):
    """The NBXQ1 cache is where an engine before this layout kept it (cache/quant/<branch>/): for a model imported with
    --drop-original-weights it holds the only weights, so it is not a work file of .cache/."""
    from neurobrix.core.paths import branch_cache, engine_home
    from neurobrix.core.runtime import render_checkpoint as rc
    from neurobrix.core.state.quant_cache_layout import quant_cache_root
    assert all(quant_cache_root(b) == engine_home() / "cache" / "quant" / b for b in ES.BRANCHES)
    monkeypatch.delenv("NBX_RENDER_CHECKPOINT", raising=False)
    where = {}
    for b in ES.BRANCHES:
        _runs(b)
        where[b] = rc.RenderCheckpoint.from_env(model=MODEL, num_steps=4, extra={"global.seed": 1}).path.parent
    assert where == {b: branch_cache(b) / "checkpoints" for b in ES.BRANCHES}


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
