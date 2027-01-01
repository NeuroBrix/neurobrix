"""A component's tied weights, as its container declares them (`topology.json` components.<c>.tied_weights).

A creator that ties two parameters stores ONE tensor; the container keeps it once and declares the tie: the graph's
`param` reads the stored `source_weight` of `source_component` (Wan's UMT5 text encoder: `encoder.token_embed.weight`
reads `token_embed.weight`, UMT5EncoderModel tying its embedding to `shared`). The executor binds the tie by these
names and no other way: a graph name the container neither stores nor ties is refused at the bind by name - never
looked up by a trailing suffix of it.

A tie within a component is bound by its executor (`ties_within`); a tie to another component's weight by the runtime
that holds both executors, when it loads the one that reads it (`ties_across`, `bind_ties_across`: canary's language
model reads its head from the token table of another component). Torch-free and library-free.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Tuple


class TiedWeightsError(ValueError):
    """A tied_weights entry the engine cannot read: refused by name."""


def _declared(topology: Mapping[str, Any], component: str) -> List[Dict[str, str]]:
    """The ties `component` declares, each checked for its three names."""
    comp = (topology.get("components") or {}).get(component)
    entries = comp.get("tied_weights") if isinstance(comp, dict) else None
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise TiedWeightsError(f"topology.json components.{component}.tied_weights is {type(entries).__name__}, "
                               f"a list of {{param, source_component, source_weight}} is read")
    for i, e in enumerate(entries):
        keys = ("param", "source_component", "source_weight")
        if not isinstance(e, dict) or not all(isinstance(e.get(k), str) and e.get(k) for k in keys):
            raise TiedWeightsError(f"topology.json components.{component}.tied_weights[{i}] = {e!r}: each entry "
                                   f"names param, source_component and source_weight")
    return entries


def ties_within(topology: Mapping[str, Any], component: str) -> Dict[str, str]:
    """{graph param name: stored weight name} for the ties `component` holds within itself."""
    return {e["param"]: e["source_weight"] for e in _declared(topology, component)
            if e["source_component"] == component}


def ties_across(topology: Mapping[str, Any], component: str) -> Dict[str, Tuple[str, str]]:
    """{graph param name: (component, stored weight name)} for the ties `component` holds to other components."""
    return {e["param"]: (e["source_component"], e["source_weight"]) for e in _declared(topology, component)
            if e["source_component"] != component}


def weight_files_of(root: Path, component: str) -> List[Path]:
    """The weight files `component` reads in the container at `root`: its own, and those of every component it holds a
    weight of by reference (`bind_ties_across`): one tensor, so one dtype and one range."""
    topology = json.loads((root / "topology.json").read_text(encoding="utf-8"))
    holders = {component, *(source for source, _weight in ties_across(topology, component).values())}
    return sorted(file for holder in holders for file in (root / "components" / holder / "weights").glob("*.safetensors"))


def bind_ties_across(topology: Mapping[str, Any], component: str, executors: Mapping[str, Any],
                     ensure_loaded: Callable[[str], None],
                     stored: Optional[Callable[[str], Collection[str]]] = None) -> None:
    """Hold in `component`'s weights, by reference and under its graph's names, the weights it reads from other
    components. A parameter the component holds already, or stores in its own index (`stored`), is left alone."""
    held = executors[component]._weights
    own: Optional[Collection[str]] = None
    for param, (source, weight) in ties_across(topology, component).items():
        if param in held:
            continue
        if stored is not None:
            if own is None:
                own = stored(component)
            if param in own:
                continue
        if source not in executors:
            raise TiedWeightsError(f"topology.json components.{component}.tied_weights: '{param}' reads "
                                   f"'{weight}' of '{source}', which is no component of this container")
        ensure_loaded(source)
        found = executors[source]._weights.get(weight)
        if found is None:
            raise TiedWeightsError(f"topology.json components.{component}.tied_weights: '{param}' reads '{weight}' of "
                                   f"'{source}', which '{source}' does not hold once loaded")
        held[param] = found


def ties_of(cache_path: Optional[str], component: Optional[str]) -> Dict[str, str]:
    """The ties `component` holds within itself in the container at `cache_path`; {} for no container (a synthetic
    graph); refuses a missing or malformed `topology.json` when `cache_path` is provided."""
    from neurobrix.core.config.container_contract import ContractRefusal
    if not cache_path or not component:
        return {}
    tp = Path(cache_path) / "topology.json"
    if not tp.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): required topology.json ({tp}) is missing.")
    try:
        topo = json.loads(tp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): topology.json ({tp}) is not valid JSON: {exc}.") from exc
    if not isinstance(topo, dict):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): topology.json ({tp}) must be a JSON object.")
    return ties_within(topo, component)


def is_purely_tied(topology: Mapping[str, Any], root: Path, component: str) -> bool:
    """True when `component` declares cross-component `tied_weights` and its `weights_index.json`
    explicitly declares zero own tensors and zero own shards (e.g. streaming twin graphs)."""
    if not ties_across(topology, component):
        return False
    idx_path = root / "components" / component / "weights_index.json"
    if not idx_path.is_file():
        return False
    data = json.loads(idx_path.read_text(encoding="utf-8"))
    return isinstance(data, dict) and not data.get("tensors") and not data.get("shards")
