"""Resumable work: a flow's long stretches (a chunked prefill, a token-by-token decode) written as generators that yield
after each unit of work, so whoever drives them can run something else between two units.

`drain` runs one to its end, which is what a request that owns the device does: the same operations in the same order as
the loop it replaced, so its bytes do not change. stdlib only (no Torch, no library): both branches import it."""
from __future__ import annotations

from typing import Generator, TypeVar

R = TypeVar("R")


def drain(steps: Generator[object, None, R]) -> R:
    """Run `steps` to its end and return what it returned (the generator's `return` value)."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def in_context(steps: Generator[object, None, R], context) -> Generator[object, None, R]:
    """`steps`, each unit of it advanced inside `context()` (a context manager factory) and left before the yield: thread
    state such as Torch's inference mode cannot be held across a yield, another request's code runs there."""
    while True:
        with context():
            try:
                next(steps)
            except StopIteration as done:
                return done.value
        yield
