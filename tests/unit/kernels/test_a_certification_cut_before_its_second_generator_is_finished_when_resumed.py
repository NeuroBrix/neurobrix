"""A certification pass that was cut before its re-proof is finished by the pass that resumes it.

A pass proves its keys under the running triton, then has each one proven under the other pinned one. Cut in between (a
stopped job, a dead context), it leaves keys of one generator: the resumed pass found them proven, skipped them, owed
nothing and ended rc 0 - 52 Volta keys stood that way on 2026-12-23. A key is done when every pinned generator has its
proof read back. No card: the command runs from its arguments, `certify_key` and the child interpreter are stand-ins."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nbxtensor.ops import autotune_certified as C

from neurobrix.triton.kernels import autotune_certify as A
from neurobrix.triton.kernels import certify_generators as G

from .test_only_missing_reads_the_shipped_tables_beside_a_draft import _entry, _write

pytestmark = pytest.mark.skipif(len(G.PINNED_GENERATORS) < 2, reason="one pinned generator: nothing is owed")
_A, _B = (g.split()[1] for g in (G.PINNED_GENERATORS[0], G.PINNED_GENERATORS[-1]))
KEYS = [(1, 8), (2, 8)]


def _dated(entry):
    entry["proof"].update(date="2026-12-23T02:00:00+00:00", deviation=0.0, best_ms=1.0, accepted=1, candidates=1,
                          seconds={"oracle": 0, "runs": 0, "bench": 0})
    return entry


def _both():
    one = _dated(_entry(triton=_A))
    one["also_proven"] = [_dated(_entry(triton=_B))["proof"]]
    return one


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """`neurobrix autotune certify` on two keys, its card faked: `run(*flags)` -> (rc, keys drawn, keys re-proven under
    the other generator); `stops` holds what a drawn key raises instead of a proof, `child_rc` how the re-proof ends."""
    from neurobrix.cli import create_parser
    from neurobrix.core import paths
    from neurobrix.triton import cli_support
    from neurobrix.triton.cli_commands import autotune as command
    shipped, draft, other = tmp_path / "shipped", tmp_path / "draft", tmp_path / "python"
    other.write_text("")
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(C, "directory", lambda: shipped)
    monkeypatch.setattr(C, "output_dtype", lambda tuner, key: "fp32")
    monkeypatch.setattr(C, "describe_key", lambda tuner, key: str(key))
    monkeypatch.setattr(C, "active_profile", lambda: ("nvidia", "volta"))
    monkeypatch.setattr(C, "validate", lambda doc, path: [])
    monkeypatch.setattr(paths, "refuse_a_backend_on_cleared_storage", lambda: None)
    monkeypatch.setattr(cli_support, "release_all_device_contexts", lambda: [])
    monkeypatch.setattr(A, "_backend", lambda: {"name": "cuda", "triton": _A})
    monkeypatch.setattr(A, "rig_protocol_refusal", lambda **k: None)
    monkeypatch.setattr(A, "_bind_hardware_profile", lambda: "the test's")
    monkeypatch.setattr(A, "_certifying_device", lambda: {"name": "V100", "ordinal": 0, "visible_devices": "0",
                                                          "memory_mb": 16384, "unified": False})
    monkeypatch.setattr(A, "_key_source", lambda *a, **k: ({"sum.forward": KEYS}, None, None, "the test's keys"))
    monkeypatch.setattr(A, "census_tuners", lambda shapes: {"sum.forward": SimpleNamespace()})
    monkeypatch.setattr(A, "_tolerance", lambda *a: 1e-4)
    monkeypatch.setattr(A, "_num_stages_space", lambda *a: [3])
    monkeypatch.setattr(A, "_release_between_keys", lambda: None)
    monkeypatch.setattr(A, "_alloc_state", lambda: "")
    monkeypatch.setattr(A, "unit_owed", lambda *a: False)
    drawn, owed, it = [], [], SimpleNamespace(stops={}, child_rc=0, shipped=shipped, draft=draft)

    def certify_key(qual, tuner, key, *a, **k):
        drawn.append(key)
        if key in it.stops:
            raise it.stops[key]
        return _dated(_entry(triton=_A))

    def child(cmd, **k):
        if cmd[1] == "-c":
            return SimpleNamespace(returncode=0, stdout=f"triton {_B}\n", stderr="")
        owed.extend(Path(cmd[cmd.index("--keys") + 1]).read_text().splitlines())
        return SimpleNamespace(returncode=it.child_rc)
    monkeypatch.setattr(A, "certify_key", certify_key)
    monkeypatch.setattr(command.G, "cover_for", lambda args: G.GeneratorCover([str(other)], run=child))

    def run(*flags):
        drawn.clear(), owed.clear()
        args = create_parser().parse_args(["autotune", "certify", "--vendor", "nvidia", "--profile", "volta", "--out",
                                           str(draft), *flags])
        rc = command.cmd_autotune(args, emit=None, refuse_without_a_checkpointer=None)
        return rc, list(drawn), [k.partition("::")[2] for k in owed]
    it.run = run
    return it


def _held(root):
    path = C.file_for("nvidia", "volta", "sum.forward", "fp32", root=root)
    return set(json.loads(path.read_text())["entries"])


def test_the_pass_that_resumes_a_cut_one_owes_the_keys_it_left_with_one_generator(bench):
    bench.stops = {(2, 8): KeyboardInterrupt()}
    with pytest.raises(KeyboardInterrupt):                      # the command line ends on it, rc 130
        bench.run("--only-missing")
    assert _held(bench.draft) == {"(1, 8)"}, "what the cut pass proved is kept"
    bench.stops = {}
    assert bench.run("--only-missing") == (0, [(2, 8)], ["(1, 8)", "(2, 8)"])


@pytest.mark.parametrize("resume", [["--skip-proven-since", "2026-12-23T00:00:00+00:00"], ["--skip-keys", "done"]])
def test_a_key_said_done_by_the_caller_still_owes_its_other_generator(bench, tmp_path, resume):
    _write(C.file_for("nvidia", "volta", "sum.forward", "fp32", root=bench.draft), {"(1, 8)": _dated(_entry(triton=_A))})
    if resume[0] == "--skip-keys":
        done = tmp_path / "done"
        done.write_text("sum.forward (1, 8)\n")
        resume = [resume[0], str(done)]
    assert bench.run(*resume) == (0, [(2, 8)], ["(1, 8)", "(2, 8)"])


def test_a_key_proven_under_each_generator_owes_nothing(bench):
    _write(C.file_for("nvidia", "volta", "sum.forward", "fp32", root=bench.draft), {str(k): _both() for k in KEYS})
    assert bench.run("--only-missing") == (0, [], [])


@pytest.mark.parametrize("shipped,owed", [(_entry(triton=_A), ["(1, 8)"]), (_both(), [])])
def test_a_shipped_key_is_done_under_the_generators_it_is_shipped_for(bench, shipped, owed):
    _write(C.file_for("nvidia", "volta", "sum.forward", "fp32", root=bench.shipped), {"(1, 8)": shipped})
    _write(C.file_for("nvidia", "volta", "sum.forward", "fp32", root=bench.draft), {"(2, 8)": _both()})
    assert bench.run("--only-missing") == (0, [], owed)


def test_the_two_tables_together_prove_a_key_under_each_generator(bench):
    _write(C.file_for("nvidia", "volta", "sum.forward", "fp32", root=bench.shipped), {str(k): _entry(triton=_A) for k in KEYS})
    _write(C.file_for("nvidia", "volta", "sum.forward", "fp32", root=bench.draft), {str(k): _entry(triton=_B) for k in KEYS})
    assert bench.run("--only-missing") == (0, [], [])


def test_a_pass_whose_second_generator_fails_is_not_a_success(bench):
    bench.child_rc = 137
    assert bench.run("--only-missing")[0] == 1


def test_a_build_of_one_generator_owes_nothing_when_resumed(bench, monkeypatch):
    """A Metal build has one generator: its resumed pass owes no other."""
    monkeypatch.setattr(A, "_backend", lambda: {"name": "metal", "triton": _A})
    held = _dated(_entry(triton=_A))
    held["proof"]["backend"]["name"] = "metal"
    _write(C.file_for("nvidia", "volta", "sum.forward", "fp32", root=bench.draft), {str(k): held for k in KEYS})
    assert bench.run("--only-missing") == (0, [], [])
