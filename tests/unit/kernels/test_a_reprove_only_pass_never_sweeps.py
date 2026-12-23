"""`autotune certify --reprove-generator --reprove-only --out DRAFT`: every stored configuration is proven again under the
running code generator, and nothing else is measured. `--reprove-generator` alone sweeps a key whose stored
configuration fails, and one that has none: a pass over thousands of stored keys then turned into sweeps nobody asked for.

What this would do if the code were wrong: a failed key swept, or a key with no stored configuration swept, or one whose
proof the profile's other memory made, puts a `None` in the recorded configurations; one of them left out of the ledger, or a pass that calls itself
green with a key unproven, fails the ledger and return code; the option accepted where it can promise nothing (no draft
tree, no generator re-prove) fails the refusals; a pass under another generator that forgets the promise fails the last.
No card: `certify_key` is a stand-in that records what it is asked."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from nbxtensor.ops import autotune_certified as C

from neurobrix.triton.kernels import autotune_certify as A
from neurobrix.triton.kernels import certify_generators as G

GOOD, FAILS, OTHER_MEMORY, ABSENT, SERVED = [(n, 8) for n in range(1, 6)]


def _config(block):
    return {"kwargs": {"BLOCK": block}, "num_warps": 4, "num_stages": 3, "num_ctas": 1, "maxnreg": None}


def _entry(block, triton="3.8.0", memory_mb=16384):
    return {"config": _config(block), "excluded": [],
            "proof": {"bits_epoch": C.BITS_EPOCH, "date": "2026-12-20T00:00:00+00:00",
                      "machine": {"device": {"ordinal": 0, "visible_devices": "0", "name": "V100", "memory_mb": memory_mb}},
                      "backend": {"name": "cuda", "triton": triton}}}


@pytest.fixture
def command(tmp_path, monkeypatch):
    """The command over a draft that stores three keys under triton 3.8.0 and one under 3.9.0, on a 16 GB card that runs
    3.9.0: `run(*flags)` -> (return code, [(key, the one configuration asked, or None for a sweep)])."""
    from neurobrix.cli import create_parser
    from neurobrix.core import paths
    from neurobrix.triton.cli_commands import autotune as cli
    draft, shipped = tmp_path / "draft", tmp_path / "shipped"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "directory", lambda: shipped)
    monkeypatch.setattr(C, "output_dtype", lambda tuner, key: "fp32")
    monkeypatch.setattr(C, "describe_key", lambda tuner, key: str(key))
    monkeypatch.setattr(C, "active_profile", lambda: ("nvidia", "volta"))
    path = C.file_for("nvidia", "volta", "sum.forward", "fp32", root=draft)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"format": C.FORMAT, "vendor": "nvidia", "profile": "volta", "kernel": "sum.forward",
                                "dtype": "fp32", "entries": {
                                    C.key_repr(GOOD): _entry(1), C.key_repr(FAILS): _entry(2),
                                    C.key_repr(OTHER_MEMORY): _entry(3, memory_mb=32768),
                                    C.key_repr(SERVED): _entry(5, triton="3.9.0")}}))
    keys = {"sum.forward": [GOOD, FAILS, OTHER_MEMORY, ABSENT, SERVED]}
    running = {"name": "cuda", "triton": "3.9.0"}
    monkeypatch.setattr(paths, "refuse_a_backend_on_cleared_storage", lambda: None)
    monkeypatch.setattr(A, "_backend", lambda: dict(running))
    monkeypatch.setattr(A, "rig_protocol_refusal", lambda **k: None)
    monkeypatch.setattr(A, "_bind_hardware_profile", lambda: "the test's")
    monkeypatch.setattr(A, "_certifying_device", lambda: {"name": "V100", "ordinal": 0, "visible_devices": "0",
                                                          "memory_mb": 16384, "unified": False})
    monkeypatch.setattr(A, "_key_source", lambda *a, **k: (keys, None, None, "key-list"))
    monkeypatch.setattr(A, "census_tuners", lambda shapes: {"sum.forward": SimpleNamespace()})
    monkeypatch.setattr(A, "_tolerance", lambda *a: 1e-4)
    monkeypatch.setattr(A, "_num_stages_space", lambda *a: [3])
    monkeypatch.setattr(A, "_release_between_keys", lambda: None)
    monkeypatch.setattr(A, "_alloc_state", lambda: "")
    asked = []

    def certify_key(qual, tuner, key, tol, rng, only_config=None, reproven_from=None, **k):
        asked.append((key, only_config))
        if key == FAILS and only_config is not None:
            raise RuntimeError("the stored configuration exceeds the oracle's tolerance")
        proof = dict(_entry(0)["proof"], backend=running, deviation=0.0, best_ms=1.0, accepted=1, candidates=1,
                     seconds={"oracle": 0, "runs": 0, "bench": 0}, reproven_from=reproven_from)
        return {"config": only_config or _config(9), "proof": proof, "excluded": []}
    monkeypatch.setattr(A, "certify_key", certify_key)

    def run(*flags):
        args = create_parser().parse_args(["autotune", "certify", "--vendor", "nvidia", "--profile", "volta",
                                           "--only-missing", "--one-generator", *flags])
        return cli.cmd_autotune(args, emit=None, refuse_without_a_checkpointer=lambda allowed: ""), list(asked)
    run.draft, run.path = draft, path
    return run


def test_a_stored_configuration_that_fails_and_a_key_that_has_none_are_listed_never_swept(command):
    rc, asked = command("--reprove-generator", "--reprove-only", "--out", str(command.draft))
    assert asked == [(GOOD, _config(1)), (FAILS, _config(2)), (OTHER_MEMORY, _config(3))]
    assert rc == 1                                                         # two keys are not proven: not a green pass
    rows = [line.split("\t") for line in (command.draft / A.REPROVE_LEDGER).read_text().splitlines()[1:]]
    assert {r[1]: r[3] for r in rows} == {C.key_repr(GOOD): "reproven", C.key_repr(FAILS): "failed",
                                         C.key_repr(OTHER_MEMORY): "reproven", C.key_repr(ABSENT): "failed"}
    why = {r[1]: r[5] for r in rows}
    assert "tolerance" in why[C.key_repr(FAILS)]
    assert "no configuration is stored for this key" in why[C.key_repr(ABSENT)]
    entries = json.loads(command.path.read_text())["entries"]
    good = entries[C.key_repr(GOOD)]
    assert good["config"] == _config(1)                                    # both generators serve the one configuration
    assert all(C.certification_for_generator(good, C.proof_backend({"backend": {"name": "cuda", "triton": t}}))
               for t in ("3.8.0", "3.9.0"))
    assert entries[C.key_repr(FAILS)] == _entry(2)                         # its earlier proof stands, untouched


def test_without_the_option_the_same_pass_sweeps_them_and_says_how_many(command, capsys):
    _, asked = command("--reprove-generator", "--out", str(command.draft))
    assert [key for key, config in asked if config is None] == [FAILS, ABSENT]
    said = capsys.readouterr().out
    assert '"swept": 2' in said and '"no entry for this profile": 1' in said


@pytest.mark.parametrize("flags", [["--reprove-only", "--reprove-generator"], ["--reprove-only", "--out", "draft"]],
                         ids=["no draft", "no generator re-prove"])
def test_the_option_is_refused_where_it_has_nothing_to_re_prove(command, flags, capsys):
    rc, asked = command(*flags)
    assert rc == 1 and not asked
    assert "--reprove-only needs --reprove-generator and --out" in capsys.readouterr().out


def test_the_pass_under_another_generator_keeps_the_promise():
    args = SimpleNamespace(profile="volta", vendor="nvidia", out="draft", reprove_only=True)
    assert "--reprove-only" in G.child_argv(args)
    args.reprove_only = False
    assert "--reprove-only" not in G.child_argv(args)


def test_a_whole_pass_on_one_memory_measures_nothing_the_other_has_proven(command):
    """V100 16 GB and 32 GB are one die at one clock: a file whose every key the 32 GB card proved under the running
    generator owes the 16 GB card nothing, and one proven there under an earlier generator owes it one configuration."""
    doc = json.loads(command.path.read_text())
    every = (GOOD, FAILS, OTHER_MEMORY, ABSENT, SERVED)
    doc["entries"] = {C.key_repr(k): _entry(4, triton="3.9.0", memory_mb=32768) for k in every}
    command.path.write_text(json.dumps(doc))
    _, asked = command("--out", str(command.draft))
    assert asked == []
    doc["entries"][C.key_repr(GOOD)] = _entry(4, memory_mb=32768)
    command.path.write_text(json.dumps(doc))
    _, asked = command("--reprove-generator", "--out", str(command.draft))
    assert asked == [(GOOD, _config(4))]


def test_a_re_proof_takes_the_card_s_own_configuration_first_and_the_other_s_where_it_names_no_generator(command):
    """The stored entry holds one certification a memory: the card's own is the one re-proven; an own one whose proof
    names no generator can be re-proven from nothing, and the other memory's stands."""
    doc = json.loads(command.path.read_text())
    entry = _entry(1)
    entry["variants"] = {C.variant_slot(32): _entry(7, memory_mb=32768)}
    doc["entries"] = {C.key_repr(GOOD): entry}
    assert A._stored_head("sum.forward", C.key_repr(GOOD), doc["entries"], None, True, 16)[0]["config"] == _config(1)
    del entry["proof"]["backend"]
    stored, label = A._stored_head("sum.forward", C.key_repr(GOOD), doc["entries"], None, True, 16)
    assert stored["config"] == _config(7) and label
    assert A._stored_head("sum.forward", C.key_repr(GOOD), doc["entries"], None, False, 16) == (None, None)


def test_a_resumed_sweep_skips_a_key_the_other_memory_proved_since(command):
    _, asked = command("--reprove-generator", "--skip-proven-since", "2026-12-19", "--out", str(command.draft))
    assert [key for key, _config in asked] == [ABSENT]


def test_a_stored_configuration_whose_proof_names_no_generator_is_swept_and_said_apart_from_an_absent_one(command, capsys):
    doc = json.loads(command.path.read_text())
    del doc["entries"][C.key_repr(OTHER_MEMORY)]["proof"]["backend"]
    command.path.write_text(json.dumps(doc))
    _, asked = command("--reprove-generator", "--out", str(command.draft))
    assert [key for key, config in asked if config is None] == [FAILS, OTHER_MEMORY, ABSENT]
    said = capsys.readouterr().out
    assert '"no configuration in the stored entry": 1' in said and '"no entry for this profile": 1' in said


def test_a_resumed_sweep_skips_the_keys_it_is_given_and_no_other(command, tmp_path):
    done = tmp_path / "done"
    done.write_text(f"sum.forward {C.key_repr(ABSENT)}\n")
    _, asked = command("--reprove-generator", "--skip-keys", str(done), "--out", str(command.draft))
    assert ABSENT not in [key for key, _config in asked] and {GOOD, OTHER_MEMORY} <= {key for key, _config in asked}


def test_the_pass_says_that_a_proof_serves_every_memory(command, capsys):
    command("--out", str(command.draft))
    said = capsys.readouterr().out
    assert "a proof serves every memory class of the profile" in said and "serve that class only" not in said
