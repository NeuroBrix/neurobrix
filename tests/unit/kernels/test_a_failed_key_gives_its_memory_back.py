"""A key that FAILED gives its memory back before the next key: the exception's tracebacks (its own and every one
chained to it) hold the frames that held the key's operands, so they are dropped before the device is released.

What it would do if the code were wrong: a release made while a traceback still holds the failing frame finds the
operand alive (red: the weak reference still answers at the release)."""
import weakref

import neurobrix.kernels.autotune_certify as A


class _Operand:
    pass


def _failing_key(chained: bool):
    operand = _Operand()                      # held only by this frame, as a key's synthetic operands are
    ref = weakref.ref(operand)
    try:
        if chained:
            try:
                raise MemoryError("the inner allocation")
            except MemoryError as inner:
                raise RuntimeError("the compile worker died") from inner
        raise RuntimeError("the compile worker died")
    except RuntimeError as exc:
        return exc, ref


def _released_alive(monkeypatch, exc):
    alive = []
    monkeypatch.setattr(A, "_release_between_keys", lambda: alive.append(exc_ref() is not None))
    exc_ref = exc[1]
    A._release_after_failure(exc[0])
    return alive


def test_the_operands_are_gone_when_the_device_is_released(monkeypatch):
    assert _released_alive(monkeypatch, _failing_key(chained=False)) == [False]


def test_a_chained_exception_does_not_keep_them_either(monkeypatch):
    assert _released_alive(monkeypatch, _failing_key(chained=True)) == [False]
