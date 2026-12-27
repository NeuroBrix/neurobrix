"""The cuts a candidate chooses for its components (tiles, temporal chunks), kept under the candidate's own name.

Every strategy of a rung writes the cuts it chooses in the solver's state, which the plan then carries. Each candidate
starts here from the vendor's declared cuts, and its own are held again when its plan is built: a losing candidate's
chunks never reach the plan of the one that wins. `state` is the solver's attributes (`solver.__dict__`).
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Tuple

#: The cuts a rung chooses for its components, which the plan carries.
CUTS = ("_component_tiling", "_tiling_exactness", "_component_stream", "_component_tails", "_stream_declined")


def held(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """A copy of the cuts `state` holds."""
    return {k: dict(state[k]) for k in CUTS if k in state}


def hold(state: Dict[str, Any], cuts: Dict[str, Dict[str, Any]]) -> None:
    """`state` holds `cuts` and no other."""
    for k in CUTS:
        state.pop(k, None)
    state.update({k: dict(v) for k, v in cuts.items()})


def evaluated(state: Dict[str, Any], strategies: List[Tuple[str, Any]], *args) -> Iterator[Tuple[str, Any]]:
    """(name, what the strategy answers to `args`), strategy by strategy, each from the cuts held at the start (the
    vendor's declared ones). The cuts each chose are kept in `_cuts_of_candidate`; the declared ones are held at the end."""
    declared = held(state)
    kept = state["_cuts_of_candidate"] = {}
    for name, strategy in strategies:
        hold(state, declared)
        result = strategy(*args)
        kept[name] = held(state)
        yield name, result
    hold(state, declared)


def with_its_own(state: Dict[str, Any], ranked) -> Iterator[Tuple]:
    """The candidates (score, name, ...) of `ranked`, each yielded with its own cuts held: its plan is built from them."""
    for candidate in ranked:
        hold(state, state["_cuts_of_candidate"][candidate[1]])
        yield candidate
