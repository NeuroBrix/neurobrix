"""`neurobrix autotune certify`, first light on the card this process sees.

One small matmul shape: the wrapper's own key is recorded, every candidate
config is run against the fp64 oracle, the survivors are timed, the entry
is written with its proof, the directory gate re-reads it, and the loader
then serves it without a sweep. An injected wrong config is excluded and
recorded with its deviation.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from nbxtensor.ops import autotune_certified as C
from neurobrix.triton.kernels import autotune_certify as Z
from nbxtensor.ops.oracles import fp64 as F
import nbxtensor.memory.allocator as _nbx_allocator  # the module the moved names live in (M2 cut of tensor.py)

cuda = pytest.importorskip("triton")


def _cuda_available():
    nbx = pytest.importorskip("nbxtensor.tensor")
    device_count = _nbx_allocator.DeviceAllocator.device_count   # a renamed symbol raises here, loudly
    try:
        return device_count() > 0
    except Exception:
        return False


pytestmark = [pytest.mark.skipif(not _cuda_available(), reason="needs a CUDA card"),
              pytest.mark.usefixtures("without_matrix_unit")]   # the certifier's cells: GEMMs that carry a key


def _recorded_key(tuner, call):
    """The key the wrapper computes for this call (the autotuner's own key)."""
    from nbxtensor.ops import autotune_cache as atc
    seen = {}
    saved = tuner.run

    def spy(*args, **kwargs):
        seen["key"] = atc.key_of(tuner, args, kwargs)
        return saved(*args, **kwargs)
    tuner.run = spy
    try:
        call()
    finally:
        tuner.run = saved
    return seen["key"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    Z._bind_hardware_profile()                      # the wrappers' dtype policy, as before a request
    monkeypatch.setenv("NEUROBRIX_AUTOTUNE_CERTIFIED_DIR", str(tmp_path))
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "replay"))   # its compiled indexes too
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "replay"))
    C.reset()
    yield tmp_path
    C.reset()


def test_one_matmul_shape_is_certified_gated_and_served(root, monkeypatch):
    from nbxtensor.tensor import NBXTensor
    from nbxtensor.ops import wrappers as W
    from nbxtensor.ops import linalg_wrappers as _nbx_linalg_wrappers  # the family the moved names live in (M2 split)
    from nbxtensor.ops.matmul import matmul_kernel
    qual = "nbxtensor.ops.matmul.matmul_kernel"
    prof = C.active_profile()
    assert prof is not None, "the launcher resolved no vendor profile on this card"
    vendor, profile = prof
    rng = np.random.default_rng(7)
    dt = np.float16
    a = (rng.standard_normal((96, 64)) * 0.1).astype(dt)
    b = (rng.standard_normal((64, 80)) * 0.1).astype(dt)
    key = _recorded_key(matmul_kernel, lambda: _nbx_linalg_wrappers.mm(NBXTensor.from_numpy(a), NBXTensor.from_numpy(b)))
    matmul_kernel.cache.pop(key, None)
    dtype = C.output_dtype(matmul_kernel, key)
    tol = Z._tolerance(vendor, profile, dtype)

    entry = Z.certify_key(qual, matmul_kernel, key, tol, np.random.default_rng(7),
                          bench=lambda fn: (fn(), 0.5)[1])
    assert entry["proof"]["deviation"] <= tol and entry["proof"]["accepted"] >= 1
    assert entry["excluded"] == [], "a correct kernel's configs all agree with the fp64 oracle"
    assert entry["proof"]["shape"] == list(key) and entry["proof"]["oracle"].startswith("fp64")

    path = C.file_for(vendor, profile, qual, dtype, root=root)
    Z._write_file(path, vendor, profile, qual, dtype, {C.key_repr(key): {k: entry[k] for k in ("config", "proof", "excluded")}})
    doc = json.loads(path.read_text())
    assert C.validate(doc, path, matmul_kernel) == []

    # served at load, without a sweep — FOR THE CARD THE PROOF WAS TAKEN ON. An entry
    # serves only the memory class it was proven on (register 56); the launch site
    # passes the executing tensor's card, and this test passes the proof's own class.
    # On a heterogeneous rig run unpinned the class is otherwise None and the entry is
    # refused: that refusal was this cell's red for days (2026-09-21), not a defect of
    # the directory — and it is pinned below as the rule it is.
    matmul_kernel.cache.pop(key, None)
    C.reset()
    mcls = C.proof_memory_gb(entry["proof"])
    assert mcls is not None, "the proof names the card's memory class"
    if C.executing_memory_gb() is None:
        assert C.apply(qual, matmul_kernel, key) is False, "no class known: served nothing (register 56)"
        C.reset()
    assert C.apply(qual, matmul_kernel, key, memory_gb=mcls) is True
    assert matmul_kernel.cache[key].kwargs == entry["config"]["kwargs"]


def test_a_config_that_diverges_from_the_oracle_is_excluded_and_recorded(root, monkeypatch):
    """The certifier's judgement is the oracle's: a config whose result is
    made wrong is excluded with its deviation, and the file's gate still
    re-reads (its deviation is above the tolerance)."""
    from nbxtensor.tensor import NBXTensor
    from nbxtensor.ops import wrappers as W
    from nbxtensor.ops import linalg_wrappers as _nbx_linalg_wrappers  # the family the moved names live in (M2 split)
    from nbxtensor.ops.matmul import matmul_kernel
    qual = "nbxtensor.ops.matmul.matmul_kernel"
    vendor, profile = C.active_profile()
    rng = np.random.default_rng(3)
    a = (rng.standard_normal((64, 64)) * 0.1).astype(np.float16)
    b = (rng.standard_normal((64, 64)) * 0.1).astype(np.float16)
    key = _recorded_key(matmul_kernel, lambda: _nbx_linalg_wrappers.mm(NBXTensor.from_numpy(a), NBXTensor.from_numpy(b)))
    matmul_kernel.cache.pop(key, None)
    tol = Z._tolerance(vendor, profile, C.output_dtype(matmul_kernel, key))
    real = F.oracle_deviation
    calls = {"n": 0}

    def sabotage(out, oracle):          # the first candidate's result reads as garbage
        calls["n"] += 1
        return 0.75 if calls["n"] == 1 else real(out, oracle)
    monkeypatch.setattr(F, "oracle_deviation", sabotage)
    entry = Z.certify_key(qual, matmul_kernel, key, tol, np.random.default_rng(3), bench=lambda fn: (fn(), 0.5)[1])
    assert len(entry["excluded"]) == 1 and entry["excluded"][0]["deviation"] == 0.75
    assert entry["proof"]["accepted"] == entry["proof"]["candidates"] - 1
    path = C.file_for(vendor, profile, qual, C.output_dtype(matmul_kernel, key), root=root)
    dtype = C.output_dtype(matmul_kernel, key)
    Z._write_file(path, vendor, profile, qual, dtype, {C.key_repr(key): {k: entry[k] for k in ("config", "proof", "excluded")}})
    assert C.validate(json.loads(path.read_text()), path, matmul_kernel) == []
