"""`autotune certify --reprove-generator --reprove-only --out DRAFT`: every stored configuration is proven again under the
running code generator, and nothing else is measured. `--reprove-generator` alone sweeps a key whose stored
configuration fails, and one that has none: a pass over thousands of stored keys then turned into sweeps nobody asked for.

What this would do if the code were wrong: a failed key swept, or a key with no stored configuration of the card's class
swept, puts a `None` in the recorded configurations; one of them left out of the ledger, or a pass that calls itself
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

GOOD, FAILS, OTHER_CLASS, ABSENT, SERVED = [(n, 8) for n in range(1, 6)]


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
                                    C.key_repr(OTHER_CLASS): _entry(3, memory_mb=32768),
                                    C.key_repr(SERVED): _entry(5, triton="3.9.0")}}))
    keys = {"sum.forward": [GOOD, FAILS, OTHER_CLASS, ABSENT, SERVED]}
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
    assert asked == [(GOOD, _config(1)), (FAILS, _config(2))]
    assert rc == 1                                                         # three keys are not proven: not a green pass
    rows = [line.split("\t") for line in (command.draft / A.REPROVE_LEDGER).read_text().splitlines()[1:]]
    assert {r[1]: r[3] for r in rows} == {C.key_repr(GOOD): "reproven", C.key_repr(FAILS): "failed",
                                         C.key_repr(OTHER_CLASS): "failed", C.key_repr(ABSENT): "failed"}
    why = {r[1]: r[5] for r in rows}
    assert "tolerance" in why[C.key_repr(FAILS)]
    assert "no configuration is stored of class 16 GB" in why[C.key_repr(OTHER_CLASS)]
    entries = json.loads(command.path.read_text())["entries"]
    good = entries[C.key_repr(GOOD)]
    assert good["config"] == _config(1)                                    # both generators serve the one configuration
    assert all(C.certification_for_generator(good, C.proof_backend({"backend": {"name": "cuda", "triton": t}}))
               for t in ("3.8.0", "3.9.0"))
    assert entries[C.key_repr(FAILS)] == _entry(2)                         # its earlier proof stands, untouched


def test_without_the_option_the_same_pass_sweeps_them_and_says_how_many(command, capsys):
    _, asked = command("--reprove-generator", "--out", str(command.draft))
    assert [key for key, config in asked if config is None] == [FAILS, OTHER_CLASS, ABSENT]
    said = capsys.readouterr().out
    assert '"swept": 3' in said and '"no entry for this class": 2' in said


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
