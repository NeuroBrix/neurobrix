"""Which port feeds which input, as a container's topology states it - one index for both branches.

`topology.json` lists its `connections` as `{from, to}` pairs of ports; a port is a component's name and the name of
one of its inputs or outputs (a component's name may hold dots), or a `global.` value of the run."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.runtime.symbols import InputSource, mentioned_symbols, output_symbols, source_of, symbol_table

_WHERE = "topology.json"


def _split_port(port: str, components: Iterable[str]) -> Tuple[str, str]:
    """(component, input) of a target port: the longest declared component name the port opens with."""
    for name in sorted(components, key=len, reverse=True):
        if port.startswith(name + ".") and len(port) > len(name) + 1:
            return name, port[len(name) + 1:]
    raise ContractRefusal(f"{_WHERE} connects a port to {port!r}, which names no input of a component it declares")


def index_connections(topology: Mapping[str, Any]) -> Dict[str, Dict[str, List[str]]]:
    """{component: {input: [source port, ...]}}. The state of a denoising loop comes first at the input that reads it;
    elsewhere a component's output comes before a value of the run. A topology without `connections` is refused: the
    order its components run in does not say which output feeds which input."""
    components = read_fact(topology, "components", where=_WHERE, kind=dict)
    index: Dict[str, Dict[str, List[str]]] = {}
    for edge in read_fact(topology, "connections", where=_WHERE, kind=list):
        component, name = _split_port(edge["to"], components)
        index.setdefault(component, {}).setdefault(name, []).append(edge["from"])

    loop = (topology.get("flow") or {}).get("loop") or {}
    state, state_input = loop.get("state_variable"), loop.get("state_input")
    for inputs in index.values():
        for name, sources in inputs.items():
            if name == state_input and state in sources:
                sources.sort(key=lambda s: (s != state, s))
            else:
                sources.sort(key=lambda s: (s.startswith("global."), s))
    return index


def lengths_fed(topology: Mapping[str, Any], component: str,
                graph_of: Callable[[str], Dict[str, Any]]) -> Dict[str, Tuple[str, Any]]:
    """{symbol of `component`: (producer, expression)}: the axes of its inputs whose length another component makes
    while it runs (`symbols.output_symbols`), each as the producer's graph writes that axis of the output it hands over.
    The request states none of them: what the producer declares of the length is all that is known of these axes before
    it ran. `graph_of(name)`: a component's graph."""
    components = read_fact(topology, "components", where=_WHERE, kind=dict)
    feeds = index_connections(topology).get(component) or {}
    fed: Dict[str, Tuple[str, Any]] = {}
    for sid, info in symbol_table(graph_of(component)).items():
        source = source_of(info)
        if not isinstance(source, InputSource) or source.dim is None:
            continue
        for port in feeds.get(source.tensor_id[len("input::"):], ()):
            if port.startswith("global."):
                continue
            producer, output = _split_port(port, components)
            graph = graph_of(producer)
            born = output_symbols(graph)
            if not born:
                continue
            ids = graph["output_tensor_ids"]
            named = {f"output_{i}": tid for i, tid in enumerate(ids)}
            named.update({graph["tensors"][tid]["output_name"]: tid for tid in ids
                          if graph["tensors"][tid].get("output_name")})
            if output not in named:
                raise ContractRefusal(f"{_WHERE} connects {port!r}, and {producer} has no output {output!r} "
                                      f"(it has {sorted(named)})")
            dims = (graph["tensors"][named[output]].get("symbolic_shape") or {}).get("dims") or []
            if source.dim < len(dims) and mentioned_symbols(dims[source.dim], born):
                fed[sid] = (producer, dims[source.dim])
    return fed
