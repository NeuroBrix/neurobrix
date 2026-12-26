"""Every read command speaks one JSON record on stdout under `--json` - the
contract a client (the TUI, Studio) reads with zero engine logic. Each record
carries `schema` ("neurobrix.<command>/<version>", the version table in
`neurobrix/cli/json_out.py`) and `engine`; human lines go to stderr. The
test refuses an output that does not parse, or one that parses but carries no
schema - a record that reads as prose is a client that guesses.

Injection (2026-09-16): a stray `print("hello")` on stdout inside `info`'s
JSON branch made `test_info_speaks_one_record` RED (the output no longer
parsed); removed, green.
"""
from __future__ import annotations

import io
import json
import sys
import contextlib

import pytest

from neurobrix.cli import main
from neurobrix.cli.json_out import SCHEMAS
from tests.unit.workshop_configuration import the_workshop_configuration  # noqa: E402


def _run(argv):
    """The CLI in-process; (stdout, stderr, rc)."""
    out, err = io.StringIO(), io.StringIO()
    rc = 0
    old_argv, old_out = sys.argv, sys.stdout
    sys.argv = ["neurobrix"] + argv
    try:
        with contextlib.redirect_stderr(err):
            sys.stdout = out
            try:
                r = main()
                rc = 0 if r is None else int(r)
            except SystemExit as e:
                rc = int(e.code or 0)
    finally:
        sys.argv, sys.stdout = old_argv, old_out
    return out.getvalue(), err.getvalue(), rc


def _record(argv, command):
    out, err, rc = _run(argv)
    try:
        rec = json.loads(out)
    except json.JSONDecodeError as e:
        pytest.fail(f"{' '.join(argv)}: stdout is not one JSON record ({e}); stdout was:\n{out[:800]}")
    assert rec.get("schema") == f"neurobrix.{command}/{SCHEMAS[command]}", rec.get("schema")
    assert "engine" in rec
    return rec, err, rc


def test_info_speaks_one_record():
    rec, _, _ = _record(["info", "--json"], "info")
    for k in ("version", "cache", "store", "models", "hardware_profiles", "gpus"):
        assert k in rec, k
    assert isinstance(rec["models"], list)


def test_list_speaks_one_record():
    rec, _, _ = _record(["list", "--json"], "list")
    assert isinstance(rec["models"], list) and "store" in rec
    if rec["models"]:
        assert {"name", "family", "size_bytes", "license", "in_store"} <= set(rec["models"][0])


def test_autotune_status_and_check_speak_records():
    rec, _, _ = _record(["autotune", "status", "--json"], "autotune.status")
    assert "shapes" in rec and "served_by_memory_class_gb" in rec
    rec, _, rc = _record(["autotune", "check", "--json"], "autotune.check")
    assert isinstance(rec["files"], list) and "refused" in rec


def test_doctor_speaks_one_record_and_keeps_its_diagnosis_on_stderr():
    rec, err, _ = _record(["doctor", "--json"], "doctor")
    assert "ok" in rec and isinstance(rec["problems"], list)
    assert "Triton engine:" in err, "the human diagnosis must go to stderr, not vanish"


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """The one model of a cache of its own: what is installed on the machine decides nothing here."""
    container = tmp_path / "cache" / "Tiny-Text-Model"
    documents = {
        "manifest.json": {"nbx_container_version": "0.2", "model_name": container.name, "family": "llm", "license": "Apache-2.0",
                          "origin": {"repository": f"SomeOrg/{container.name}"},
                          "components": {"model": {"type": "neural"}}, "modules": {}},
        "topology.json": {"flow": {"type": "autoregressive_generation", "order": ["model"]},
                          "components": {"model": {}}},
        "runtime/variables.json": {},
        "runtime/defaults.json": {},
        "components/model/graph.json": {"component_name": "model", "ops": {"aten::mm::0": {"op_type": "aten::mm"}}},
        "components/model/weights_index.json": {"format": "nbx-weights-index", "shards": {}},
    }
    for name, document in documents.items():
        path = container / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setenv("NEUROBRIX_CACHE", str(container.parent))
    return container


def test_inspect_and_coverage_speak_records(installed):
    rec, _, _ = _record(["inspect", installed.name, "--json"], "inspect")
    assert rec["path"] == str(installed) and rec["model"] == installed.name
    assert [(c["name"], c["ops"]) for c in rec["components"]] == [("model", 1)]
    rec, _, _ = _record(["coverage", "--json"], "coverage")
    assert rec["mode"] == "index" and rec["distinct_ops"] == 1
    rec, _, _ = _record(["coverage", "aten::mm", "--json"], "coverage")
    assert rec["mode"] == "symbol" and isinstance(rec["carried_by"], list)


@pytest.mark.parametrize("asked", ["No-Such-Model", "gone/model.nbx"], ids=["a_name", "a_file"])
def test_inspect_names_what_is_absent(installed, asked):
    out, err, rc = _run(["inspect", asked, "--json"])
    assert rc == 1
    assert f"'{asked}' is neither a file nor an installed model" in out + err
    assert installed.name in out + err, "the answer lists what is installed"


def test_hub_speaks_one_record_from_the_registry_answer(monkeypatch):
    payload = json.dumps({"models": [{"slug": "acme/tiny", "name": "tiny", "category": "llm", "fileSize": 12,
                                      "license": "apache-2.0", "downloadCount": 3, "visibility": "PUBLIC"}],
                          "total": 1}).encode()

    # The registry speaks through `requests` (b58ab485); the answer is handed to
    # that seam, not to urlopen, which the command no longer calls.

    class _Resp:
        status_code = 200
        def raise_for_status(self): return None
        def json(self): return json.loads(payload)
    import requests as _requests            # imported inside the command: the library is the seam
    monkeypatch.setattr(_requests, "get", lambda *a, **k: _Resp())
    rec, err, _ = _record(["hub", "--json"], "hub")
    assert rec["total"] == 1 and rec["models"][0]["slug"] == "acme/tiny"
    assert rec["models"][0]["installed"] is False


def test_every_schema_is_versioned_and_named():
    for cmd, v in SCHEMAS.items():
        assert isinstance(v, int) and v >= 1 and "/" not in cmd


def test_explain_plan_speaks_one_record(monkeypatch):
    pytest.importorskip("torch")
    from tests.unit._pre_contract_prompts import pin_pre_contract_prompt_lengths
    from tests.conftest import installed_container
    monkeypatch.setenv("NEUROBRIX_CACHE", str(installed_container("TinyLlama-1.1B-Chat-v1.0").parent))
    pin_pre_contract_prompt_lengths(monkeypatch)   # an installed container built before the tokenizer contract
    from one_name import cli_name                    # the model's one name (tools/one_name.py)
    with the_workshop_configuration():
        rec, _, _ = _record(["run", "--model", cli_name("TinyLlama-1.1B-Chat-v1.0"), "--prompt", "Hello", "--max-tokens", "4",
                             "--explain-plan", "--json"], "explain-plan")
    assert rec["strategy"] and isinstance(rec["components"], list) and rec["components"]
    assert {"name", "devices", "dtype"} <= set(rec["components"][0])
