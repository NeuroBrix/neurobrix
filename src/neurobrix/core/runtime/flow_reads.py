"""What a decoding flow reads from its components' executors outside their graphs, as the container declares it.

Four facts name such a weight (contract 2.6): the table a component's token rows come from (`token_embedding`,
`per_layer_token_embedding`), the head that gives the text logits (`flow.generation.head_component`), a weight a
component is tied to in ANOTHER component (`tied_weights`) and does not store itself, and the weights an audio stage
reads beside its component's graph (`flow.audio.stages[].auxiliary_weights`). A streamed component that holds
one of them keeps its non-block weights on its base executor; Prism reserves those bytes, and the streaming strategies
of both branches hold them: one reader, so the two sides never differ.

Pure Python (no torch, no Triton). `stored(component)` gives the weight names of a component's index."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Collection, Dict, FrozenSet, Mapping, Optional, Sequence

from neurobrix.core.runtime.lm_facts import declared_tables, head_component
from neurobrix.core.runtime.tied_weights import ties_across

Stored = Callable[[str], Collection[str]]


def index_of(cache_path: Any) -> Callable[[str], Dict[str, Any]]:
    """`stored(component)` of the container at `cache_path`: {weight: its index entry}, {} for a component that stores
    none; each index is read once."""
    @lru_cache(maxsize=None)
    def stored(component: str) -> Dict[str, Any]:
        path = Path(cache_path) / "components" / component / "weights_index.json"
        return json.loads(path.read_text(encoding="utf-8")).get("tensors") or {} if path.is_file() else {}
    return stored


def _tied_away(topology: Mapping[str, Any], stored: Stored) -> FrozenSet[tuple]:
    """{(component, weight)} another component reads through its tie, storing no copy of its own."""
    return frozenset(source for reader in (topology.get("components") or {})
                     for param, source in ties_across(topology, reader).items() if param not in stored(reader))


def _stage_weights(topology: Mapping[str, Any]) -> FrozenSet[tuple]:
    """{(component, weight)} the audio stages read whole beside their component's graph."""
    stages = (topology["flow"].get("audio") or {}).get("stages") or []
    return frozenset((stage["component"], weight) for stage in stages
                     for weight in (stage.get("auxiliary_weights") or {}).values())


def components_read_by_the_flow(topology: Mapping[str, Any], stored: Stored) -> FrozenSet[str]:
    """The components whose executor the flow reads a weight from, or runs at every token as its head."""
    if not topology.get("flow"):
        return frozenset()
    head = head_component(topology)
    return frozenset([table.component for table in declared_tables(topology)]
                     + [component for component, _weight in _tied_away(topology, stored) | _stage_weights(topology)]
                     + ([] if head is None else [head]))


def disk_role(topology: Mapping[str, Any], stored: Stored, component: str, weight: str,
              shape: Sequence[int]) -> Optional[str]:
    """How this weight can be read from disk piece by piece instead of held: "embed" for a declared table (only the
    rows asked are read), "lm_head" for the matrix of a text head that is one matrix, with its bias or without
    (multiplied slice by slice), None for any other weight and for one a tied graph or an audio stage reads whole."""
    if not topology.get("flow") or len(shape) != 2:
        return None
    if (component, weight) in _tied_away(topology, stored) | _stage_weights(topology):
        return None
    if any((table.component, table.weight) == (component, weight) for table in declared_tables(topology)):
        return "embed"
    alone = set(stored(component)) <= {weight, weight.removesuffix("weight") + "bias"}
    return "lm_head" if alone and component == head_component(topology) else None
