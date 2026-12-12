"""A certified configuration is a property of the compiler that produced it.

`entry_for_memory_gb` has refused to serve an entry across memory classes
since register 56: a setting proven on a 16 GB card is not served to a 32 GB one.
The same argument applies to the code generator, and the engine already half
agreed with itself -- `entry_covers(..., need_generator=...)` encodes the rule and
is called from exactly ONE place, `autotune_certify.py`, which is the CERTIFIER
deciding what to re-prove. Nothing asked the question at the serving side.

MEASURED 2026-09-19, which is why this matters now. All 9,655 NVIDIA entries on
`main` carry `triton 3.6.0`. The production stack runs 3.6.0; the candidate stack
runs 3.8.0; and a fifteen-hour re-proof under 3.8.0 produced 10,030 entries that
sit in `campaigns/2026_09_16_converge/stack/reproof32`, unmerged. Both sets live at
the same paths, so merging replaces: without this check, whichever set is on disk
is served to whichever compiler is running.

WHAT IS DELIBERATELY NOT CLAIMED. The owner's note of 2026-09-16, recorded in
`proof_backend`'s own docstring, says a setting stays CORRECT under any generator
-- the fp64 oracle proved the source, not the compiler -- and what a newer
generator may age is its RANK as the fastest. So this is not a correctness guard.
It refuses to present a stale rank as a certified one, and `NBX_AUTOTUNE_ANY_GENERATOR=1`
serves them anyway for whoever wants the old behaviour, named so it reads as
deliberate.

SEEN RED: with the generator block removed from `lookup()` so it ends at
`return entry_for_memory_gb(entry, memory_class)`,
`test_an_entry_proven_under_another_compiler_is_not_served` fails.

Run: PYTHONPATH=src python -m pytest tests/unit/kernels/test_a_certified_setting_is_served_only_to_the_compiler_that_proved_it.py
"""
from __future__ import annotations

import collections
import json
import logging
from pathlib import Path

import pytest
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from nbxtensor.ops import autotune_certified as C
from packaging.requirements import Requirement

from ._rig import running_backend

_ROOT = Path(__file__).resolve().parents[3]

_CFG = {"kwargs": {"BLOCK_M": 32}, "num_warps": 2, "num_stages": 4}


def _entry(triton_version, mem_mb=16384, variants=None):
    e = {"config": _CFG,
         "proof": {"date": "2026-09-14T00:00:00+00:00",
                   "engine_version": "0.5.4",
                   "backend": running_backend(triton_version),
                   "machine": {"device": {"memory_mb": mem_mb}},
                   "deviation": 1e-7, "tolerance": 1e-4}}
    if variants:
        e["variants"] = variants
    return e


def test_the_running_generator_is_nameable():
    """Nothing can be refused for not matching an answer that does not exist."""
    gen = C.running_generator()
    assert gen is None or (isinstance(gen, str) and gen.startswith("triton ")), gen


def test_an_entry_proven_under_the_running_compiler_is_served():
    gen = C.running_generator()
    if gen is None:
        pytest.skip("no Triton here, so there is no generator to match")
    ver = gen.split()[1]
    assert C.entry_for_generator(_entry(ver), gen) is not None


def test_an_entry_proven_under_another_compiler_is_not_served():
    """The refusal itself."""
    gen = C.running_generator()
    if gen is None:
        pytest.skip("no Triton here")
    ver = gen.split()[1]
    other = "9.9.9" if ver != "9.9.9" else "8.8.8"
    assert C.entry_for_generator(_entry(other), gen) is None, (
        f"an entry proven under triton {other} was served to {gen}")


def test_a_variant_proven_under_the_running_compiler_is_found():
    """Same shape as `entry_for_memory_gb`: the primary, or a variant.

    Without this the check would refuse an entry that DOES carry a matching
    proof, just not in its primary slot -- turning a correct serve into a
    needless runtime sweep.
    """
    gen = C.running_generator()
    if gen is None:
        pytest.skip("no Triton here")
    ver = gen.split()[1]
    e = _entry("9.9.9", variants={"g16": _entry(ver)})
    got = C.entry_for_generator(e, gen)
    assert got is not None
    assert got["proof"]["backend"]["triton"] == ver


def test_an_unanswerable_question_refuses_nothing():
    """`running_generator()` None means the engine cannot say what it runs.

    Refusing everything because the question is unanswerable is worse than
    serving: it would empty the directory on any machine whose Triton import
    fails, and that is a silence dressed as caution.
    """
    assert C.entry_for_generator(_entry("3.6.0"), None) is None
    # and lookup's own guard is the thing that matters -- it returns the entry
    # rather than refusing when the generator cannot be named. Pinned by
    # reading the source, because constructing that state needs Triton absent.
    import inspect
    src = inspect.getsource(C.lookup)
    assert "if gen is None:" in src and "return cert" in src, (
        "lookup() must serve, not refuse, when the running generator cannot "
        "be named")


def test_the_opening_is_named_and_deliberate():
    """One opening, spelled so a reader sees it was meant."""
    import inspect
    src = inspect.getsource(C.lookup)
    assert "NBX_AUTOTUNE_ANY_GENERATOR" in src


def _pinned_generators():
    """The generators the engine ships, as a proof names them: one per `triton` requirement of pyproject.toml, each
    pinned to one release line (below Python 3.15 the triton torch shares, at 3.15 the first with a 3.15 wheel)."""
    deps = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    out = set()
    for line in deps:
        req = Requirement(line)
        if req.name != "triton":
            continue
        (spec,) = req.specifier
        assert spec.operator in ("~=", "=="), f"a triton the engine ships is pinned to one release line: {line}"
        out.add(f"triton {spec.version}")
    return out


def test_every_entry_on_disk_is_served_under_each_pinned_generator():
    """A census, so the docstring's numbers are recomputed rather than trusted. The engine pins one triton per Python
    line, so the directory holds proofs of more than one generator by design; what the serving side owes is that
    each entry is served (`entry_for_generator`: its primary, a variant or an alternate proof) under EACH of them.
    An entry proven under one pinned generator only would be swept at the other line's first launch."""
    pinned = _pinned_generators()
    assert pinned, "pyproject.toml pins no triton: nothing to serve under"
    primary, unserved = collections.Counter(), {gen: [] for gen in pinned}
    for f in sorted((_ROOT / "src/neurobrix/config/autotune/nvidia").glob("**/*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for k, v in (d.get("entries", d) or {}).items():
            if isinstance(v, dict) and isinstance(v.get("proof"), dict):
                primary[C.proof_backend(v["proof"])] += 1
                for gen in pinned:
                    if C.entry_for_generator(v, gen) is None:
                        unserved[gen].append(f"{f.name} {k}")
    assert primary, "no NVIDIA certified entries found \u2014 this cell would pass vacuously"
    assert set(primary) <= pinned, f"primary proofs name a generator the engine does not ship: {dict(primary)}"
    for gen, keys in sorted(unserved.items()):
        assert not keys, (f"{len(keys)} NVIDIA entries not served under {gen} (primary proofs: {dict(primary)}):\n"
                          + "\n".join(keys[:20]))


def test_lookup_itself_refuses_the_mismatched_entry(monkeypatch, caplog, tmp_path):
    """End to end through `lookup`, which is what the launch site calls.

    `entry_for_generator` being right is necessary and not sufficient: the
    refusal has to reach the serving path. This drives `lookup` with a directory
    of one entry and no card involved.
    """
    gen = C.running_generator()
    if gen is None:
        pytest.skip("no Triton here")
    ver = gen.split()[1]
    other = "9.9.9" if ver != "9.9.9" else "8.8.8"

    class _Tuner:  # only its identity is used by the code paths we touch
        pass

    key = (10, 1024, 1024, True, True, "fp32", "fp16", "fp32")
    # The one opening that serves a setting to any generator is an environment
    # variable, and this cell inherited it from the shell that ran the suite: the
    # 2026-09-19 kernels gate on card 3 was queued with NBX_AUTOTUNE_ANY_GENERATOR=1
    # (so a 3.6.0 directory would serve under 3.8.0 and the gate would measure
    # correctness rather than coverage), and arm (b) below then read "served" and
    # went red - a test that reads the process environment answers for the shell,
    # not for the code. The opening is closed here whatever the shell did.
    monkeypatch.delenv("NBX_AUTOTUNE_ANY_GENERATOR", raising=False)
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(C, "enabled", lambda: True)
    monkeypatch.setattr(C, "active_profile", lambda: ("nvidia", "volta"))
    monkeypatch.setattr(C, "output_dtype", lambda tuner, k: "fp32")
    monkeypatch.setattr(C, "executing_memory_gb", lambda *a, **k: 16)

    def _entries(version):
        return {C.key_repr(key): _entry(version)}

    # (a) the matching generator is served - each arm validates its own entries: a fresh process's memo and a compiled
    # index of its own (`ops.certified_index`, beside a replay cache of the arm's), as a launch on a changed file would
    C.reset()
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "a"))
    monkeypatch.setattr(C, "_load", lambda *a, **k: _entries(ver))
    assert C.lookup("matmul", _Tuner(), key, memory_gb=16) is not None

    # (b) the mismatched one is NOT, and the engine says so
    C.reset()
    C._GEN_REFUSED.clear()
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "b"))
    monkeypatch.setattr(C, "_load", lambda *a, **k: _entries(other))
    assert C.lookup("matmul", _Tuner(), key, memory_gb=16) is None, (
        "lookup served a setting proven under another compiler")
    # the library logs, it does not print (the clean-terminal lot): the refusal is a WARNING record, read from the log
    said = caplog.text
    caplog.clear()
    assert "certified under" in said and other in said and ver in said, (
        f"the refusal has to be said in clear; got: {said!r}")

    # (c) it is said ONCE per kernel, not once per shape: 9,655 entries would
    #     otherwise print 9,655 lines.
    C.lookup("matmul", _Tuner(), key, memory_gb=16)
    assert "certified under" not in caplog.text, "the refusal repeated for the same kernel"

    # (d) the named opening serves it anyway
    monkeypatch.setenv("NBX_AUTOTUNE_ANY_GENERATOR", "1")
    assert C.lookup("matmul", _Tuner(), key, memory_gb=16) is not None
