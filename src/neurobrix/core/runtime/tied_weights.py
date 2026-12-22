"""A component's tied weights, as its container declares them (`topology.json` components.<c>.tied_weights).

A creator that ties two parameters stores ONE tensor; the container keeps it once and declares the tie: the graph's
`param` reads the stored `source_weight` of `source_component` (Wan's UMT5 text encoder: `encoder.token_embed.weight`
reads `token_embed.weight`, UMT5EncoderModel tying its embedding to `shared`). The executor binds the tie by these
names and no other way: a graph name the container neither stores nor ties is refused at the bind by name - never
looked up by a trailing suffix of it.

This module reads the ties a component holds within itself (source_component equal to the component); a tie to
another component is carried by the flow that hands the weight over. Torch-free and library-free.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


class TiedWeightsError(ValueError):
    """A tied_weights entry the engine cannot read: refused by name."""


def ties_within(topology: Dict[str, Any], component: str) -> Dict[str, str]:
    """{graph param name: stored weight name} for the ties `component` holds within itself."""
    comp = (topology.get("components") or {}).get(component)
    entries = comp.get("tied_weights") if isinstance(comp, dict) else None
    if entries is None:
        return {}
    if not isinstance(entries, list):
        raise TiedWeightsError(f"topology.json components.{component}.tied_weights is {type(entries).__name__}, "
                               f"a list of {{param, source_component, source_weight}} is read")
    out: Dict[str, str] = {}
    for i, e in enumerate(entries):
        keys = ("param", "source_component", "source_weight")
        if not isinstance(e, dict) or not all(isinstance(e.get(k), str) and e.get(k) for k in keys):
            raise TiedWeightsError(f"topology.json components.{component}.tied_weights[{i}] = {e!r}: each entry "
                                   f"names param, source_component and source_weight")
        if e["source_component"] == component:
            out[e["param"]] = e["source_weight"]
    return out


def ties_of(cache_path: Optional[str], component: Optional[str]) -> Dict[str, str]:
    """The ties `component` holds within itself in the container at `cache_path`; {} for no container (a synthetic
    graph) or no topology file."""
    if not cache_path or not component:
        return {}
    tp = Path(cache_path) / "topology.json"
    if not tp.is_file():
        return {}
    return ties_within(json.loads(tp.read_text(encoding="utf-8")), component)
