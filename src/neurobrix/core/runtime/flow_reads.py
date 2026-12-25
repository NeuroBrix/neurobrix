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

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.runtime.lm_facts import declared_tables, head_component
from neurobrix.core.runtime.tied_weights import ties_across

Stored = Callable[[str], Collection[str]]


def param_weight_name(tid: Any, tensor: Any) -> Optional[str]:
    """Weight name of a graph parameter tensor (`''` if unnamed), or `None` if `tensor` is not a stored parameter."""
    if not isinstance(tensor, dict):
        return None
    s = str(tid)
    is_prefixed = s.startswith("param::")
    if not (tensor.get("is_parameter") or tensor.get("source") == "weight" or (is_prefixed and not tensor.get("constant"))):
        return None
    return tensor.get("weight_name") or tensor.get("name") or (s[7:] if is_prefixed else "")


def _graph_declares_stored_weights(root: Path, component: str) -> bool:
    """True when `components/<component>/graph.json` declares parameter weights not tied to another component."""
    gp = root / "components" / component / "graph.json"
    if not gp.is_file():
        return False
    graph = json.loads(gp.read_text(encoding="utf-8"))
    if not isinstance(graph, dict):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {gp} must be a JSON object.")
    params = {
        t.get("name") or str(tid).removeprefix("param::")
        for tid, t in (graph.get("tensors") or {}).items()
        if isinstance(t, dict) and (t.get("is_parameter") or str(tid).startswith("param::"))
    }
    if not params:
        return False
    tp = root / "topology.json"
    if tp.is_file():
        topo = json.loads(tp.read_text(encoding="utf-8"))
        if isinstance(topo, dict):
            params -= set(ties_across(topo, component))
    return bool(params)


def index_of(cache_path: Any) -> Callable[[str], Dict[str, Any]]:
    """`stored(component)` of the container at `cache_path`: {weight: its index entry}, {} only for a component whose
    graph holds no stored weights; refuses a missing or malformed `weights_index.json` otherwise."""
    @lru_cache(maxsize=None)
    def stored(component: str) -> Dict[str, Any]:
        root = Path(cache_path)
        where = f"components/{component}/weights_index.json"
        path = root / where
        if not path.is_file():
            if _graph_declares_stored_weights(root, component):
                raise ContractRefusal(f"ZERO FALLBACK (red line 23): required {where} ({path}) is missing.")
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} ({path}) is not valid JSON: {exc}.") from exc
        if not isinstance(data, dict):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} ({path}) must be a JSON object.")
        return read_fact(data, "tensors", where=where, kind=dict)
    return stored


def _tied_away(topology: Mapping[str, Any], stored: Stored) -> FrozenSet[tuple]:
    """{(component, weight)} another component reads through its tie, storing no copy of its own."""
    return frozenset(source for reader in (topology.get("components") or {})
                     for param, source in ties_across(topology, reader).items() if param not in stored(reader))


def _stage_weights(topology: Mapping[str, Any]) -> FrozenSet[tuple]:
    """{(component, weight)} the audio stages read whole beside their component's graph, and those the speech-token
    stage's weights are read from in each speech model a request may choose in its place (`speech_model.as_asked`
    names the chosen model on the stage, whose `auxiliary_weights` it reads: chatterbox's `t3_mtl23ls_v2`)."""
    flow = topology["flow"]
    stages = (flow.get("audio") or {}).get("stages") or []
    read = {(stage["component"], weight) for stage in stages
            for weight in (stage.get("auxiliary_weights") or {}).values()}
    from neurobrix.core.runtime.speech_model import speech_models
    models = speech_models(topology)
    if models:
        said = [weight for stage in flow["stages"] if stage.get("role") == "speech_lm"
                for weight in (stage.get("auxiliary_weights") or {}).values()]
        read |= {(model, weight) for model in models for weight in said}
    return frozenset(read)


def components_read_by_the_flow(topology: Mapping[str, Any], stored: Stored) -> FrozenSet[str]:
    """The components whose executor the flow reads a weight from, or runs at every token as its head."""
    if not topology.get("flow"):
        return frozenset()
    head = head_component(topology)
    return frozenset([table.component for table in declared_tables(topology)]
                     + [component for component, _weight in _tied_away(topology, stored) | _stage_weights(topology)]
                     + ([] if head is None else [head]))


def read_by_the_flow(topology: Mapping[str, Any], stored: Stored) -> Optional[FrozenSet[str]]:
    """`components_read_by_the_flow`, or None when the topology declares no flow: every component then keeps the
    whole-executor rule, its non-block weights loaded beside the graph's. The plan (`PrismSolver._compute_memory`) and
    the load (`reads_beside_the_graph`) read this one answer."""
    if not topology.get("flow"):
        return None
    return components_read_by_the_flow(topology, stored)


def reads_beside_the_graph(cache_path: Any, component: str) -> bool:
    """Whether a flow reads `component`'s non-block weights by name outside its graph (`read_by_the_flow` of the
    container at `cache_path`), so its executor loads them: True without a topology or a flow. CogVideoX-2b's
    `vae_encoder_tail`, whose graph reads no weight, loaded the 822 MB of the VAE index it shares before."""
    path = Path(str(cache_path)) / "topology.json"
    if not path.is_file():
        return True
    topology = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(topology, dict):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {path} must be a JSON object.")
    read = read_by_the_flow(topology, index_of(cache_path))
    return read is None or component in read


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
