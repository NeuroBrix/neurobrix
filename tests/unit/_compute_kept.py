"""The library's compute settings (compute dtype, fp16-safe verdict, native bfloat16, hardware profile) are ONE record,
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
