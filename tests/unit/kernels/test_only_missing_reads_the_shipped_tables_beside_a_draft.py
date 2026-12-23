"""`--only-missing --out DRAFT` read the draft alone. A draft started empty therefore re-proved every key the engine
already ships: of the Volta round of 2026-12-18..21, 17 830 of 22 066 keys on 16 GB and 15 271 of 19 328 on 32 GB were
shipped for the same memory class, bits epoch and generator, about three quarters of the round's card time (card 3702).
A key is now missing only when neither the draft nor the shipped tables cover it, by the same rule the draft is asked
(`coverage_asked` under the running generator), and only for entries of the library's own bits epoch. A full
re-certification is asked by name (`--recertify-shipped`), never by the side effect of an empty folder.

What this test would do if the code were wrong: a certifier that still reads the draft alone gives no shipped root
(the first case fails); one that counts a shipped entry of another generator, another epoch or one with no proof of
this card's class as coverage fails the refusal cases; one that reads the shipped tables when the draft IS the shipped
tree, or under `--recertify-shipped`, fails the None cases. A certification that has these functions and does not use
them (the loop not asking, the root not handed to it, the flag not passed on) fails the runs of the command itself.
No card: entries are synthetic, files in a temp folder, and `certify_key` is a stand-in that records its key.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from nbxtensor.ops import autotune_certified as C

from neurobrix.triton.kernels import autotune_certify as A

_RUNNING = {"name": "cuda", "triton": "3.8.0"}


def _entry(memory_mb=16384, triton="3.8.0", epoch=C.BITS_EPOCH):
    proof = {"machine": {"device": {"ordinal": 0, "visible_devices": "0", "name": "V100", "memory_mb": memory_mb},
                         "clocks_mhz": {"0": {"graphics": 1290, "memory": 877}}},
             "backend": {"name": "cuda", "triton": triton}}
    if epoch is not None:
        proof["bits_epoch"] = epoch
    return {"config": {"kwargs": {}, "num_warps": 4, "num_stages": 3}, "proof": proof, "excluded": []}


def _write(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": C.FORMAT, "entries": entries}))


def test_a_draft_reads_the_shipped_tables_unless_it_is_them_or_recertification_is_asked(tmp_path, monkeypatch):
    shipped = tmp_path / "shipped"
    shipped.mkdir()
    monkeypatch.setattr(C, "directory", lambda: shipped)
    assert A.shipped_coverage_root(tmp_path / "draft", True, False) == shipped
    assert A.shipped_coverage_root(shipped, True, False) is None                  # the draft is the shipped tree
    assert A.shipped_coverage_root(tmp_path / "draft", True, True) is None        # --recertify-shipped
    assert A.shipped_coverage_root(tmp_path / "draft", False, False) is None      # a full sweep asks nothing


def test_a_shipped_key_covers_only_for_this_class_epoch_and_generator(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "_backend", lambda: dict(_RUNNING))
    path = tmp_path / "nvidia" / "volta" / "sum.forward.fp32.json"
    _write(path, {"(1, 8)": _entry(),
                  "(2, 8)": _entry(triton="3.6.0"),          # a retired generator: not served, not coverage
                  "(3, 8)": _entry(epoch=None),              # proven before the epoch: refused at load
                  "(4, 8)": _entry(memory_mb=32768)})        # the other class: served on both, as the draft is asked
    entries = A._shipped_entries({}, "fp32", path)
    assert set(entries) == {"(1, 8)", "(2, 8)", "(4, 8)"}
    covered = {k: A._covered_by_shipped(entries, "sum.forward", (int(k[1]), 8), k, 16, False, False, True)
               for k in ("(1, 8)", "(2, 8)", "(3, 8)", "(4, 8)", "(5, 8)")}
    assert covered == {"(1, 8)": True, "(2, 8)": False, "(3, 8)": False, "(4, 8)": True, "(5, 8)": False}


def test_a_missing_shipped_file_covers_nothing(tmp_path):
    assert A._shipped_entries({}, "fp16", tmp_path / "absent.json") == {}


def test_a_shipped_key_still_owed_its_matrix_unit_measurement_is_not_covered(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "_backend", lambda: dict(_RUNNING))
    measured = _entry()
    measured["proof"]["unit_measured"] = {"tiles": [], "chosen": "fma"}
    # `unit_owed`'s own rule has its own tests; here: it is asked, about the SHIPPED certificate
    monkeypatch.setattr(A, "unit_owed", lambda qual, key, stored: "unit_measured" not in stored["proof"])
    entries = {"(1, 8)": _entry(), "(2, 8)": measured}
    assert [A._covered_by_shipped(entries, "matmul", (n, 8), f"({n}, 8)", 16, False, False, True) for n in (1, 2)] \
        == [False, True]


@pytest.mark.parametrize("flags,certified,covered", [
    (["--only-missing"], [(2, 8)], 1),                                     # shipped: not drawn; absent: drawn
    (["--only-missing", "--recertify-shipped"], [(1, 8), (2, 8)], None),   # asked by name: both
    ([], [(1, 8), (2, 8)], None),                                          # a full sweep asks nothing
])
def test_the_command_certifies_only_what_neither_the_draft_nor_the_shipped_tables_hold(
        tmp_path, monkeypatch, flags, certified, covered):
    """`neurobrix autotune certify --out DRAFT`, from its arguments to the call that would sweep a key."""
    drawn, seen = _the_command(tmp_path, monkeypatch, {"(1, 8)": _entry()}, _RUNNING)(
        ["autotune", "certify", "--vendor", "nvidia", "--profile", "volta", "--out", str(tmp_path / "draft"), *flags])
    assert drawn == certified
    assert seen.get("covered_by_shipped") == covered


@pytest.mark.parametrize("flags", [[], ["--only-missing"], ["--only-missing", "--recertify-shipped"],
                                   ["--only-missing", "--reprove-unclocked"]])
def test_a_key_proven_again_is_proven_again_under_the_other_generator_whatever_is_shipped(tmp_path, monkeypatch, flags):
    """The command the pass builds for its child, run as the child runs it: a key shipped under both generators and proven
    again under the first was skipped by the second, whose shipped proof is the older one's (2048 Volta keys)."""
    from neurobrix.cli import create_parser
    from neurobrix.triton.kernels import certify_generators as G
    built = []
    cover = G.GeneratorCover(run=lambda cmd: built.append(cmd) or SimpleNamespace(returncode=0))
    cover.interpreters, cover.owed = {"triton 3.9.0": "/py/other"}, {"triton 3.9.0": ["sum.forward::(1, 8)"]}
    monkeypatch.setattr(G, "give_the_cards_back", lambda say: None)
    first = create_parser().parse_args(["autotune", "certify", "--vendor", "nvidia", "--profile", "volta",
                                        "--out", str(tmp_path / "draft"), *flags])
    cover.reprove_owed(G.child_argv(first), tmp_path / "owed", say=lambda line: None)
    (cmd,) = built
    assert cmd[:3] == ["/py/other", "-m", "neurobrix"]
    drawn, _seen = _the_command(tmp_path, monkeypatch, {"(1, 8)": _entry(triton="3.9.0")},
                                {"name": "cuda", "triton": "3.9.0"}, keys=[(1, 8)])(cmd[3:])
    assert drawn == [(1, 8)]


def _the_command(tmp_path, monkeypatch, held, running, keys=((1, 8), (2, 8))):
    """The command run on `keys` by the generator `running`, the engine shipping `held`: (argv) -> (keys drawn, summary)."""
    from neurobrix.cli import create_parser
    from neurobrix.core import paths
    from neurobrix.triton.cli_commands import autotune as command
    shipped = tmp_path / "shipped"
    monkeypatch.setattr(C, "directory", lambda: shipped)
    monkeypatch.setattr(C, "output_dtype", lambda tuner, key: "fp32")
    monkeypatch.setattr(C, "describe_key", lambda tuner, key: str(key))
    monkeypatch.setattr(C, "active_profile", lambda: ("nvidia", "volta"))
    _write(C.file_for("nvidia", "volta", "sum.forward", "fp32", root=shipped), held)
    monkeypatch.setattr(paths, "refuse_a_backend_on_cleared_storage", lambda: None)
    monkeypatch.setattr(A, "_backend", lambda: dict(running))
    monkeypatch.setattr(A, "rig_protocol_refusal", lambda **k: None)
    monkeypatch.setattr(A, "_bind_hardware_profile", lambda: "the test's")
    monkeypatch.setattr(A, "_certifying_device", lambda: {"name": "V100", "ordinal": 0, "visible_devices": "0",
                                                          "memory_mb": 16384, "unified": False})
    monkeypatch.setattr(A, "_key_source", lambda *a, **k: ({"sum.forward": list(keys)}, None, None, "the test's keys"))
    monkeypatch.setattr(A, "census_tuners", lambda shapes: {"sum.forward": SimpleNamespace()})
    monkeypatch.setattr(A, "_tolerance", lambda *a: 1e-4)
    monkeypatch.setattr(A, "_num_stages_space", lambda *a: [3])
    monkeypatch.setattr(A, "_release_between_keys", lambda: None)
    drawn, seen = [], {}

    def certify_key(qual, tuner, key, *a, **k):
        drawn.append(key)
        raise A.UnreachableCensusKey("a stand-in: which keys reach the sweep is what is judged")
    monkeypatch.setattr(A, "certify_key", certify_key)
    monkeypatch.setattr(command.G, "cover_for", lambda args: None)
    monkeypatch.setattr(command.G, "reprove_after", lambda cover, args, summary, say: seen.update(summary) or True)

    def run(argv):
        command.cmd_autotune(create_parser().parse_args(argv), emit=None, refuse_without_a_checkpointer=None)
        return drawn, seen
    return run
