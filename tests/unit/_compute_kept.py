"""The library's compute settings (compute dtype, native bfloat16, hardware profile) are ONE record,
`nbxtensor.dtype.policy.Compute`, replaced whole by `set_compute` (library lot 2; the four `ops.wrappers._NBX_*`
globals the engine tests used to save are gone). A test that changes them keeps the record through its monkeypatch:
the record in force now comes back when the monkeypatch is undone, as every other patched attribute does.

The library offers no public save-and-restore of the record yet: `policy._HELD` (the list holding the record) is kept
here, in this one place, until it does (the gap is the library's)."""
from __future__ import annotations


def keep_compute(monkeypatch) -> None:
    """The compute record in force now is restored when `monkeypatch` is undone."""
    from nbxtensor.dtype import policy as P
    monkeypatch.setattr(P, "_HELD", [P.compute()])   # a list, not a mapping: `setitem` reads `.get`; the held list itself comes back


def set_for_test(monkeypatch, **changes) -> None:
    """`changes` (the `Compute` fields) in force for the test, the record restored after it."""
    from nbxtensor.dtype import policy as P
    keep_compute(monkeypatch)
    P.set_compute(**changes)


def declare_profile(monkeypatch):
    """This machine's hardware profile, declared to the Triton surface as a run declares it until `monkeypatch` is
    undone: the `declared_profile` fixture, for a test that also runs without the conftest."""
    from nbxtensor.backend import capabilities as K
    from nbxtensor.backend import device_facts as F
    from neurobrix import branch_door
    from neurobrix.triton.dtype import declare_hardware_profile
    from neurobrix.triton.prism.autodetect import load_default_profile
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])      # the side whose half of the vendor file it declares
    keep_compute(monkeypatch)
    monkeypatch.setattr(K, "_BACKEND_HAS_FP64", K._BACKEND_HAS_FP64)
    monkeypatch.setattr(F, "_DECLARED_MEMORY", dict(F._DECLARED_MEMORY))
    profile = load_default_profile()
    declare_hardware_profile(profile)
    return profile
