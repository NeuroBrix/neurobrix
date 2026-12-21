"""`--only-missing --out DRAFT` read the draft alone. A draft started empty therefore re-proved every key the engine
already ships: of the Volta round of 2026-12-18..21, 17 830 of 22 066 keys on 16 GB and 15 271 of 19 328 on 32 GB were
shipped for the same memory class, bits epoch and generator, about three quarters of the round's card time (card 3702).
A key is now missing only when neither the draft nor the shipped tables cover it, by the same rule the draft is asked
(`coverage_asked` under the running generator), and only for entries of the library's own bits epoch. A full
re-certification is asked by name (`--recertify-shipped`), never by the side effect of an empty folder.

What this test would do if the code were wrong: a certifier that still reads the draft alone gives no shipped root
(the first case fails); one that counts a shipped entry of another generator, another epoch or one with no proof of
this card's class as coverage fails the refusal cases; one that reads the shipped tables when the draft IS the shipped
tree, or under `--recertify-shipped`, fails the None cases. No card: entries are synthetic, files in a temp folder.
"""
from __future__ import annotations

import json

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
    covered = {k: A._covered_by_shipped(entries, "sum.forward", (int(k[1]), 8), k, 16, False, False)
               for k in ("(1, 8)", "(2, 8)", "(3, 8)", "(4, 8)", "(5, 8)")}
    assert covered == {"(1, 8)": True, "(2, 8)": False, "(3, 8)": False,
                       "(4, 8)": C.coverage_asked(entries, "(4, 8)", 16, True, False, False,
                                                  C.proof_backend({"backend": _RUNNING})),
                       "(5, 8)": False}


def test_a_missing_shipped_file_covers_nothing(tmp_path):
    assert A._shipped_entries({}, "fp16", tmp_path / "absent.json") == {}
