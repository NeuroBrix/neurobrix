"""A key that FAILED gives its memory back before the next key: it is handled once its except block is left (inside
the block, Python 3.10's handled-exception state holds its own reference to the traceback, so the frames that held
the key's operands stay alive whatever the exception object says), and its tracebacks, its own and every one chained
to it, are dropped before the device is released.

What it would do if the code were wrong: a release made while a traceback still holds the failing frame finds the
operand alive (red: the weak reference still answers at the release); a certifier that handles the failure inside
its except block again is named by the structural check."""
import ast
import inspect
import weakref

import neurobrix.triton.kernels.autotune_certify as A


class _Operand:
    pass


def _a_key_that_fails(chained: bool):
    operand = _Operand()                      # held only by this frame, as a key's synthetic operands are
    _a_key_that_fails.ref = weakref.ref(operand)
    if chained:
        try:
            raise MemoryError("the inner allocation")
        except MemoryError as inner:
            raise RuntimeError("the compile worker died") from inner
    raise RuntimeError("the compile worker died")


def _the_loop_s_handling(monkeypatch, chained: bool):
    """The certifier's own pattern: the failure kept by the except block, handled after it."""
    alive = []
    monkeypatch.setattr(A, "_release_between_keys", lambda: alive.append(_a_key_that_fails.ref() is not None))
    monkeypatch.setattr(A, "after_key_failure", lambda *a, **k: False)
    failed = None
    try:
        _a_key_that_fails(chained)
    except Exception as exc:
        failed = exc
    stop = A._after_failed_key(failed, {"started": 0}, lambda *a: None, lambda *a: None, None, "k", 0.0,
                               "nbxtensor.ops.matmul.matmul_kernel", "fp32", None, (1,), None, 0)
    return stop, alive


def test_the_operands_are_gone_when_the_device_is_released(monkeypatch):
    monkeypatch.setattr(A.C, "describe_key", lambda tuner, key: str(key))
    assert _the_loop_s_handling(monkeypatch, chained=False) == (False, [False])


def test_a_chained_exception_does_not_keep_them_either(monkeypatch):
    monkeypatch.setattr(A.C, "describe_key", lambda tuner, key: str(key))
    assert _the_loop_s_handling(monkeypatch, chained=True) == (False, [False])


def test_the_certifier_handles_a_failed_key_outside_its_except_block():
    tree = ast.parse(inspect.getsource(A._certify_loop))
    inside = [n for h in ast.walk(tree) if isinstance(h, ast.ExceptHandler) for n in ast.walk(h)
              if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("_after_failed_key", "_release_after_failure",
                                                                         "_release_between_keys")]
    assert not inside, "a failed key is handled inside its except block: the traceback keeps its operands alive"
    assert "_after_failed_key" in inspect.getsource(A._certify_loop)
