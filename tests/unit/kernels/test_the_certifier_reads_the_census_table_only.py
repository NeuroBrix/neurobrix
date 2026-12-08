"""The certifier certifies the committed census table of its profile and card memory class, and
nothing else: not the machine's replay cache (earlier runtime sweeps), not a campaign census file.

The owner's method (2026-09-28, point 2): one certified directory per profile, certified from the one
census table. `autotune_certify.census()` used to default to the replay cache and take any census JSON.

What each test would do if the code were wrong: a census() still reading the replay cache or a file
returns keys the table does not hold (the first test's equality fails); one that falls back when the
table is absent returns something instead of raising (the second fails); a certify() that accepts
`--census` proceeds (the third fails). (Seen red: census() reading the 32 GB table for a 16 GB card.)
"""
from __future__ import annotations

import pytest

from neurobrix.triton.kernels import autotune_certify as A
from neurobrix.kernels import census_table as T

K1 = "(19, 2048, 2048, True, True, 'fp16', 'fp16', 'fp16')"
K2 = "(64, 2048, 2048, True, True, 'fp16', 'fp16', 'fp16')"
QUAL = "nbxtensor.ops.matmul.matmul_kernel"


def _row(model, key, mode="triton"):
    return {"model": model, "container": "s", "mode": mode, "rungs_mb": None, "ops": [None],
            "kernel": QUAL, "key": key, "dtype": T.dtypes_of(key), "tool": "t"}


def test_the_census_is_the_table_of_the_class(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "ROOT", tmp_path)
    T.write(T.table_path("nvidia", "volta", 16), [_row("A", K1), _row("B", K1, mode="triton-sequential")])
    T.write(T.table_path("nvidia", "volta", 32), [_row("A", K2)])
    got = A.census("nvidia", "volta", 16)
    assert list(got) == [QUAL] and [tuple(k) for k in got[QUAL]] == [tuple(eval(K1))]


def test_no_table_no_census(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="no census table"):
        A.census("nvidia", "volta", 16)


def test_a_census_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "rig_protocol_refusal", lambda **k: None)
    monkeypatch.setattr(A.C, "active_profile", lambda: ("nvidia", "volta"))
    monkeypatch.setattr(A, "_bind_hardware_profile", lambda: "test")
    monkeypatch.setattr(A, "_certifying_device", lambda: {"name": "card", "ordinal": 0, "visible_devices": "0",
                                                          "memory_mb": 16384})
    with pytest.raises(RuntimeError, match="REFUSED"):
        A.certify("volta", census_path=str(tmp_path / "census.json"), log=lambda *a: None)


# --- a profile no census table ships for: the local sweep store, never a refusal (owner, GitHub #34) ---------------
# A card of a family no census table covers (an RTX 4070: nvidia/ada) certifies the keys its own --triton runs swept,
# from the local sweep store (what --keys reads), its proofs marked `key_source: local-store`; a census profile is
# unchanged; no store says the run to do first. Red before: `_key_source` called census() and raised "no census table".

def _store(where, keys, epoch=None):
    import json
    where.mkdir(parents=True, exist_ok=True)
    f = where / f"autotune_configs_cuda-89-triton_3.9.0-e{A.C.BITS_EPOCH if epoch is None else epoch}.json"
    f.write_text(json.dumps({f"{QUAL}::{k}": {"kwargs": {}} for k in keys}))
    return f


def test_a_profile_with_no_census_table_certifies_from_the_local_store(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "ROOT", tmp_path / "census")
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "replay"))
    store = _store(tmp_path / "replay", [K1, K2])
    _store(tmp_path / "replay", [K1], epoch=A.C.BITS_EPOCH + 7)     # another epoch's store is never read
    said = []
    shapes, _r, _l, source = A._key_source("nvidia", "ada", 12, None, None, None, None, said.append)
    assert source == A.LOCAL_STORE and [tuple(k) for k in shapes[QUAL]] == [tuple(eval(K1)), tuple(eval(K2))]
    assert str(store) in said[0] and "2 distinct key(s)" in said[0], said


def test_no_census_table_and_no_store_names_the_run_to_do_first(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "ROOT", tmp_path / "census")
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "replay"))
    with pytest.raises(RuntimeError, match=r"no local sweep store .* --triton"):
        A._key_source("nvidia", "ada", 12, None, None, None, None, lambda *a: None)
    _store(tmp_path / "replay", [])                                  # an empty store holds no key: the same answer
    with pytest.raises(RuntimeError, match=r"no local sweep store"):
        A._key_source("nvidia", "ada", 12, None, None, None, None, lambda *a: None)


def test_a_census_profile_still_certifies_its_table_only(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "ROOT", tmp_path / "census")
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "replay"))
    _store(tmp_path / "replay", [K2])                               # a store beside a table is never read
    T.write(T.table_path("nvidia", "volta", 16), [_row("A", K1)])
    shapes, _r, _l, source = A._key_source("nvidia", "volta", 16, None, None, None, None, lambda *a: None)
    assert source == "census" and [tuple(k) for k in shapes[QUAL]] == [tuple(eval(K1))]


def test_only_a_local_store_certificate_is_marked():
    assert A.mark_key_source({"proof": {}}, A.LOCAL_STORE)["proof"] == {"key_source": "local-store"}
    assert A.mark_key_source({"proof": {}}, "census")["proof"] == {}
