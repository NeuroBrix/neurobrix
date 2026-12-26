"""The certification census - a shadow execution that records every kernel key.

Doctrine (2026-09-21): certification happens in three stages on every GPU we will ever
certify. CENSUS: the machine enumerates, for its own hardware profile, the kernel × shape ×
dtype keys the catalogue demands, reading the containers' graphs and never their weights.
CERTIFICATION: those keys are swept and oracle-proven on synthetic tensors. VERIFICATION: a
judged run per mode, served at zero miss - a miss is a census defect to fix here.

The key is computed at launch from what the dispatch hands the kernel, so reading op shapes
is not enough: the census derives keys the way the launcher does. The shadow runs the
engine's own Triton dispatch - the flows, the dtype engine, the wrappers, the autotuners -
over metadata-only tensors: allocations hand out addresses that address nothing, every
launch is recorded and skipped, every value read answers a neutral value, weights are never
opened (their shapes and dtypes come from the graph), and the plan is solved against the
profile's own capacity, not the room's. Two doors:

  NBX_KEY_RECORD=<path>   every key an autotuner forms, live or shadow, one per line as the
                          certifier reads it (`<kernel qualname>::<key tuple>`); the live
                          form is the proof target a shadow census is measured against.
  NBX_CENSUS=1            the shadow mode itself (with NBX_CENSUS_DEVICES=<n> for the
                          profile's card count).

This module is the census's common part - its state, the CLI's request, the extent bisection - and
reaches no library. The shadow, the key record and everything else that reads the library are the
Triton branch's (`neurobrix/triton/census.py`): the CLI records the request (`request`), and the
Triton branch's start-up installs the shadow once the branch is chosen.

Vendor-neutral: nothing here names CUDA, Metal or ROCm; the seams are the library's own.
"""
from __future__ import annotations

import os
from typing import List, Optional

_OP: List[Optional[str]] = [None]      # the graph op whose dispatch is forming keys now (set_op)
_RECORDING: List[Optional[bool]] = [None]


def recording() -> bool:
    """Whether this process records the keys it forms (NBX_KEY_RECORD) - read once: the dispatch
    loops ask it per op, so it must cost a list read, not an environment lookup."""
    if _RECORDING[0] is None:
        _RECORDING[0] = bool(os.environ.get("NBX_KEY_RECORD"))
    return _RECORDING[0]


def set_op(op_uid: Optional[str]) -> None:
    """The dispatch loops name the graph op they are about to run, so every key it forms is recorded
    with the op that formed it (`<record>.ops`, one `op<TAB>key line` pair per line) - the census
    table's `op` column. Called only while recording."""
    _OP[0] = op_uid


def current_op() -> Optional[str]:
    """The graph op `set_op` named last (None outside an op): the key record writes it beside each key."""
    return _OP[0]


_ACTIVE = {"census": False}
_REQUEST = {"asked": False, "hardware": None}      # the command line's request (`request`), installed by the Triton branch


def walks_extents() -> bool:
    """Whether this shadow enumerates the classes of a value-derived extent (the census tool
    sets `NBX_CENSUS_EXTENTS=1` on the rung it walks them at)."""
    return _ACTIVE["census"] and os.environ.get("NBX_CENSUS_EXTENTS", "") not in ("", "0")


def extent_ids(ids: list, n: int) -> list:
    """`ids` cut or padded to `n` positions (the last id repeated: a shadow has no values)."""
    ids = list(ids)
    if not ids:
        ids = [0]
    return (ids + [ids[-1]] * max(0, n - len(ids)))[:n]


def bisect_extent(lo: int, hi: int, at, sides=None) -> dict:
    """Every key class of an extent in [lo, hi], met once: `at(n)` answers the key set at n, asked
    once each; between two extents whose sets differ, the midpoint, until the differing pair
    is adjacent. The ONE bisection: the shadow's `walk_extent` runs the flow at n; the derived
    census derives the keys at n.

    A key is a step function of the extent (a bucket top, an exact extent), except on a ladder row
    that sets the multiples of a size apart: there each step holds two classes that ALTERNATE, and
    two extents with one set say nothing of the lengths between them that fall on the other side.
    `sides(n)` tells on which side every length formed at n falls (any hashable; None when no
    ladder splits a step). Within a range the bisection closed, one extent of every side is asked for.

    Answers {n: the extent asked for whose keys n has}, for every n of [lo, hi]."""
    keys = {lo: at(lo)}       # both ends, always: a range of one or two extents has no midpoint to reach them
    if hi != lo:
        keys[hi] = at(hi)
    stack = [(lo, hi)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1 or keys[a] == keys[b]:
            continue
        m = (a + b) // 2
        keys[m] = at(m)
        stack.append((m, b))
        stack.append((a, m))
    stands, closed = {}, []                       # `closed`: [first, last, ...] extents asked for with one key set
    for n in sorted(keys):
        if closed and keys[closed[-1][1]] == keys[n]:
            closed[-1].append(closed[-1][1])
            closed[-1][1] = n
        else:
            closed.append([n, n])
    side_of = sides or (lambda _n: None)
    for a, b, *inside in closed:
        met = {side_of(n): n for n in (a, b, *inside)}
        for n in range(a, b + 1):
            side = side_of(n)
            if side not in met:
                at(n)
                met[side] = n
            stands[n] = met[side]
    return stands


def active() -> bool:
    return _ACTIVE["census"]


def set_active() -> None:
    """Said by the Triton branch once its shadow is in place (`neurobrix/triton/census.install`)."""
    _ACTIVE["census"] = True


def request(hardware: Optional[str] = None) -> None:
    """The command line's census request (NBX_CENSUS=1), recorded before any command runs: the shadow is installed by
    the Triton branch's start-up when the branch is chosen (`neurobrix/triton/census.py`), never by common code.
    `hardware` names the hardware profile the census is taken for (the run's `--hardware`)."""
    _REQUEST["asked"] = True
    _REQUEST["hardware"] = hardware


def requested() -> bool:
    """Whether this process was asked to be a census shadow (asked before the branch choice; `active` once installed)."""
    return _REQUEST["asked"]


def requested_hardware() -> Optional[str]:
    """The hardware profile the requested census is taken for (None: none named)."""
    return _REQUEST["hardware"]
