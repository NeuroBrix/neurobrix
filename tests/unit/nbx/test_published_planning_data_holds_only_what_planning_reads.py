"""The plan inputs a hub publishes hold only what the planner reads: no constant value, no build-time vocabulary.

The fixture is a container shaped like the catalogue's (symbolic dims and symbols carrying their build extents, a
computable buffer and its tensor carrying the built table as base64, per-tensor memory records, the manifest's
producer recordings and build resolution). The payload extracted from it carries no key or value matching
`tr(ace|aced)` and no base64 constant; the reader gives the planner back the container's names, and the plan solved
from the payload equals the plan solved from the container, in both engines.
"""
from __future__ import annotations

import base64
import json
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from neurobrix.nbx.container import NBXContainer
from neurobrix.nbx.plan_inputs import extract_plan_inputs, materialize_plan_inputs
from tests.unit.nbx._payload_plans import assert_the_same_plan
from tests.unit.nbx.test_plan_inputs import _write_synthetic_llm_nbx

_BUILD_VOCABULARY = re.compile(r"tr(ace|aced)", re.IGNORECASE)
_BASE64 = re.compile(r"^[A-Za-z0-9+/]{64,}={0,2}$")
_HEX = re.compile(r"^[0-9a-f]+$")
#: the built table a computable buffer carries (a constant value: it never leaves the container)
_TABLE = base64.b64encode(bytes(range(256)) * 8).decode("ascii")


def _sym(sid: str, built: int) -> dict:
    return {"type": "symbol", "id": sid, "trace": built}


def _catalogue_shaped(nbx_path: Path) -> None:
    """Rewrite the synthetic container's model graph and manifest in the catalogue's shape (fields as real 0.2
    containers carry them: CogVideoX-2b's computable buffer, Sana's build resolution, every graph's symbols)."""
    with zipfile.ZipFile(nbx_path, "r") as zin:
        items = {info.filename: zin.read(info.filename) for info in zin.infolist()}
    graph = json.loads(items["components/model/graph.json"])
    graph["symbolic_context"] = {
        "symbols": {
            "s0": {"name": "batch_size", "source": "input::input_ids::dim_0", "constraints": {"min": 1}, "trace_value": 1},
            "s1": {"name": "seq_len", "source": "input::input_ids::dim_1", "constraints": {"min": 1}, "trace_value": 8},
        },
        "expressions": {},
        "computed_expressions": {"64": {"type": "mul", "factors": ["s1", 8], "trace_value": 64}},
    }
    dims = {"input::input_ids": [_sym("s0", 1), _sym("s1", 8)],
            "hidden": [_sym("s0", 1), _sym("s1", 8), 64]}
    for tid, meta in graph["tensors"].items():
        meta["tensor_id"] = tid
        meta["memory_info"] = {"device": "cpu", "dtype": meta["dtype"], "element_size": 2, "is_contiguous": True,
                               "numel": 1, "shape": meta["shape"], "storage_offset": 0, "stride": [1]}
        if tid in dims:
            meta["symbolic_shape"] = {"concrete": meta["shape"], "dims": dims[tid]}
    spec = {"method": "traced_buffer", "params": {"embed_dim": 32}, "traced_shape": [8, 32], "traced_data": _TABLE}
    graph["tensors"]["pos_embed"] = {"tensor_id": "pos_embed", "shape": [8, 32], "dtype": "float32",
                                     "constant": True, "constant_data": _TABLE, "is_computable": True,
                                     "computation_spec": spec}
    graph["computable_buffers"] = {"pos_embed": dict(spec)}
    graph["joins"] = []
    graph["ops"]["op_0"]["attributes"] = {
        "args": [{"type": "tensor", "tensor_id": "input::input_ids"}],
        "kwargs": {},
        "shape": [_sym("s0", 1), {"type": "mul", "left": _sym("s1", 8), "right": 8, "trace": 64}],
    }
    items["components/model/graph.json"] = json.dumps(graph).encode("utf-8")
    manifest = json.loads(items["manifest.json"])
    manifest["trace_resolution"] = 1024
    manifest["producer"] = {"revision": "0" * 40, "recordings": {"model": {"commit": "0" * 40,
                                                                           "traced_at": "2026-12-06T00:00:00"}}}
    manifest["origin"] = {"repository": "org/model", "weight_sha256": "ab" * 32}
    items["manifest.json"] = json.dumps(manifest).encode("utf-8")
    with zipfile.ZipFile(nbx_path, "w") as zout:
        for name, data in items.items():
            zout.writestr(name, data)


@pytest.fixture
def catalogue_nbx(tmp_path):
    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=131_072, match_shard_bytes=True)
    _catalogue_shaped(nbx_path)
    return nbx_path


def _walk(value, path=""):
    """Every (path, key-or-None, scalar) the payload holds."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield path, k, None
            yield from _walk(v, f"{path}/{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, None, value


def test_the_payload_names_no_build_time_word_in_any_key_or_value(catalogue_nbx):
    pi = extract_plan_inputs(catalogue_nbx)
    found = [f"{p}: key {k!r}" if k is not None else f"{p}: value {v!r}"
             for p, k, v in _walk(pi)
             if (k is not None and _BUILD_VOCABULARY.search(str(k)))
             or (isinstance(v, str) and _BUILD_VOCABULARY.search(v))]
    assert not found, f"{len(found)} build-time names in the published payload, first: {found[:5]}"


def test_the_payload_carries_no_constant_value(catalogue_nbx):
    pi = extract_plan_inputs(catalogue_nbx)
    text = json.dumps(pi, allow_nan=False)
    assert _TABLE not in text, "a computable buffer's built table left the container"
    blobs = [p for p, k, v in _walk(pi)
             if isinstance(v, str) and _BASE64.match(v) and not _HEX.match(v)]
    assert not blobs, f"base64 constants in the published payload at {blobs[:5]}"


def test_the_reader_gives_the_planner_the_container_names_back(catalogue_nbx, tmp_path):
    pi = json.loads(json.dumps(extract_plan_inputs(catalogue_nbx), allow_nan=False))
    _, cdir = materialize_plan_inputs(pi, tmp_path / "mat")
    graph = json.loads((cdir / "components" / "model" / "graph.json").read_text(encoding="utf-8"))
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    assert graph["symbolic_context"]["symbols"]["s1"]["trace_value"] == 8
    assert graph["tensors"]["hidden"]["symbolic_shape"]["dims"][1] == _sym("s1", 8)
    assert graph["ops"]["op_0"]["attributes"]["shape"][1] == {"type": "mul", "left": _sym("s1", 8), "right": 8,
                                                              "trace": 64}
    assert "trace_resolution" not in manifest           # the build size is read by no planner: it never leaves
    assert graph["tensors"]["pos_embed"]["is_computable"] is True


def test_a_payload_published_before_keeps_loading(catalogue_nbx, tmp_path):
    """The payloads a hub serves today (schema 1: the container's names, the planner's reads under them) still
    materialize with the names the planner reads."""
    with zipfile.ZipFile(catalogue_nbx) as zf:
        graph = json.loads(zf.read("components/model/graph.json"))
        manifest = json.loads(zf.read("manifest.json"))
    pi = json.loads(json.dumps(extract_plan_inputs(catalogue_nbx), allow_nan=False))
    pi["schema"] = "neurobrix.plan-inputs/1"
    pi["components"]["model"]["graph"] = graph
    pi["manifest"] = manifest
    _, cdir = materialize_plan_inputs(pi, tmp_path / "mat")
    written = json.loads((cdir / "components" / "model" / "graph.json").read_text(encoding="utf-8"))
    assert written["symbolic_context"]["symbols"]["s1"]["trace_value"] == 8


def test_a_payload_of_an_unknown_schema_is_refused_by_name(catalogue_nbx, tmp_path):
    pi = extract_plan_inputs(catalogue_nbx)
    pi["schema"] = "neurobrix.plan-inputs/9"
    with pytest.raises(ValueError, match="plan-inputs/9"):
        materialize_plan_inputs(pi, tmp_path / "mat")


def test_the_plan_from_the_payload_equals_the_plan_from_the_container(catalogue_nbx, tmp_path, monkeypatch):
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile
    from neurobrix.cli.commands.run import request_input_config

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    full_dir = tmp_path / "full" / "Synthetic-Tiny-LLM"
    full_dir.mkdir(parents=True)
    with zipfile.ZipFile(catalogue_nbx) as zf:
        zf.extractall(full_dir)
    full = NBXContainer.load(str(full_dir))
    pi = json.loads(json.dumps(extract_plan_inputs(catalogue_nbx), allow_nan=False))
    mat, mat_dir = materialize_plan_inputs(pi, tmp_path / "mat")
    hw = profile(V100_16GB)
    args = SimpleNamespace(height=None, width=None, steps=None, guidance_scale=None, num_frames=None, fps=None,
                           input_image=None, audio=None, prompt=None, max_tokens=None, max_context=None, dtype=None,
                           batch_size=None, speaker=None, mode=None, no_resolution_binning=False, scoring=None)
    for mode in ("compiled", "triton"):
        branch_door._CHOSEN[0] = None
        branch_door.choose(mode)
        solver_cls = branch_door.names("prism", "", "PrismSolver")[0]
        plan_record = branch_door.names("prism", "solver", "plan_record")[0]
        records = []
        for container, cdir in ((full, full_dir), (mat, mat_dir)):
            ic = request_input_config(args, container.get_manifest(), "llm", cdir)
            records.append(json.dumps(plan_record(solver_cls().solve_smart(container, hw, ic, mode=mode,
                                                                            replan=False)),
                                      sort_keys=True, default=repr))
        assert_the_same_plan(*map(json.loads, records))


def _with_declarations(nbx_path: Path, digest: str | None = None) -> None:
    """Add the declarations a streamed component carries (CogVideoX-2b's vae: stream.json, vendor_tiling.json), each
    naming the sha256 of the component's graph.json bytes (or `digest`)."""
    import hashlib
    with zipfile.ZipFile(nbx_path, "r") as zin:
        items = {info.filename: zin.read(info.filename) for info in zin.infolist()}
    sha = digest or hashlib.sha256(items["components/model/graph.json"]).hexdigest()
    items["components/model/stream.json"] = json.dumps(
        {"format": "temporal_stream", "version": 1, "clip_graph_sha256": sha, "graphs": {}}).encode("utf-8")
    items["components/model/vendor_tiling.json"] = json.dumps(
        {"format": "vendor_tiling", "version": 1, "clip_graph_sha256": sha, "method": "ramp_crop"}).encode("utf-8")
    with zipfile.ZipFile(nbx_path, "w") as zout:
        for name, data in items.items():
            zout.writestr(name, data)


def test_the_declarations_derived_from_the_graph_name_the_graph_the_planner_reads(catalogue_nbx, tmp_path):
    """Prism refuses a stream or vendor-tiling declaration whose digest is not its graph.json's: planned from the
    payload, the declarations are there and name the graph written beside them."""
    import hashlib
    _with_declarations(catalogue_nbx)
    pi = json.loads(json.dumps(extract_plan_inputs(catalogue_nbx), allow_nan=False))
    _, cdir = materialize_plan_inputs(pi, tmp_path / "mat")
    comp = cdir / "components" / "model"
    digest = hashlib.sha256((comp / "graph.json").read_bytes()).hexdigest()
    for name in ("stream.json", "vendor_tiling.json"):
        assert json.loads((comp / name).read_text(encoding="utf-8"))["clip_graph_sha256"] == digest, name


def test_a_declaration_derived_from_another_graph_never_leaves(catalogue_nbx):
    _with_declarations(catalogue_nbx, digest="0" * 64)
    with pytest.raises(ValueError, match="stream.json was derived from a graph of sha256 0+"):
        extract_plan_inputs(catalogue_nbx)


def test_a_key_already_bearing_a_payload_name_is_refused_by_name(catalogue_nbx):
    """The renaming reads back to what it was or it does not happen: a graph key already named as a payload name
    would come back under a build-time name the container never had."""
    with zipfile.ZipFile(catalogue_nbx, "r") as zin:
        items = {info.filename: zin.read(info.filename) for info in zin.infolist()}
    graph = json.loads(items["components/model/graph.json"])
    graph["ops"]["op_0"]["attributes"]["kwargs"] = {"pad": {"type": "symbol", "id": "s1", "build": 8}}
    items["components/model/graph.json"] = json.dumps(graph).encode("utf-8")
    with zipfile.ZipFile(catalogue_nbx, "w") as zout:
        for name, data in items.items():
            zout.writestr(name, data)
    with pytest.raises(ValueError, match="key 'build' is the name another key is shown under"):
        extract_plan_inputs(catalogue_nbx)
