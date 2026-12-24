"""Component input resolver: binds topology connections and flow-staged graph inputs."""
import os as _os_ir
_RESOLVE_DEBUG = _os_ir.environ.get("NBX_DEBUG") == "1"
"""
Input Resolver

ZERO HARDCODE: All bindings come from topology.json connections.
ZERO SEMANTIC: No knowledge of "text_encoder", "vae" - only connection resolution.

Resolves component inputs by following topology connections from global
variables and component outputs.
"""

from typing import Any, Dict, List, TYPE_CHECKING
import logging

if TYPE_CHECKING:
    from neurobrix.core.runtime.resolution.variable_resolver import VariableResolver


class InputResolver:
    """
    Resolves component inputs from topology connections.

    This class is responsible for:
    1. Looking up connections from the pre-indexed connections map
    2. Resolving source chains (trying sources in order until one resolves)
    3. Resolving individual sources (global variables or component outputs)

    ZERO HARDCODE: All bindings from topology.json connections.
    ZERO SEMANTIC: No domain knowledge - just follows connection graph.
    """

    def __init__(
        self,
        variable_resolver: 'VariableResolver',
        connections_index: Dict[str, Dict[str, List[str]]],
        topology: Dict[str, Any],
        loop_id: str,
        executors: Dict[str, Any] = None,
    ):
        """
        Initialize input resolver.

        Args:
            variable_resolver: VariableResolver instance for accessing resolved values
            connections_index: Pre-indexed connections {comp: {input: [sources]}}
            topology: Full topology dict for loop definitions
            loop_id: Current loop identifier for timestep resolution
            executors: Component executors (the graph of a component no connection names)
        """
        self._variable_resolver = variable_resolver
        self._connections_index = connections_index
        self._topology = topology
        self._loop_id = loop_id
        self._executors = executors or {}

    def resolve_component_inputs(self, comp_name: str) -> Dict[str, Any]:
        """
        Resolve component inputs from topology connections.

        ZERO HARDCODE: All bindings from topology.json connections.
        For iterative patterns, tries sources in order (global first, then feedback).

        UNIFIED RESOLUTION: Same pattern for all flow types (diffusers and forward_pass).
        Connections are enriched at import time from graph inputs, so runtime
        uses the same resolve_source_chain() for all models.

        Args:
            comp_name: Name of component to resolve inputs for

        Returns:
            Dict mapping input names to resolved values
        """
        # Check if component has declared connections
        # UNIVERSAL: Use connections from topology (same pattern for all model types)
        # Connections are generated at build time (Phase C) for all models including forward_pass
        if self._connections_index.get(comp_name):
            return self._resolve_declared_connections(comp_name)

        # A component the topology connects to nothing is run by its flow, which binds each input under the name the
        # component's graph gives it.
        bound: Dict[str, Any] = {}
        self._bind_staged_graph_inputs(comp_name, bound)
        return bound

    def _bind_staged_graph_inputs(self, comp_name: str, bound: Dict[str, Any]) -> None:
        """Bind graph-declared inputs staged by the flow under `<comp>.<name>` or `global.<name>` when not already bound."""
        dag = getattr(self._executors.get(comp_name), "_dag", None) or {}
        for spec in dag.get("tensors", {}).values():
            name = spec.get("input_name")
            if not name or name in bound:
                continue
            for key in (f"{comp_name}.{name}", f"global.{name}"):
                if key in self._variable_resolver.resolved:
                    bound[name] = self._variable_resolver.resolved[key]
                    break

    def _resolve_declared_connections(self, comp_name: str) -> Dict[str, Any]:
        resolved = {
            input_name: self.resolve_source_chain(sources)
            for input_name, sources in self._connections_index[comp_name].items()
        }
        self._merge_staged_list_inputs(comp_name, resolved)
        self._bind_staged_graph_inputs(comp_name, resolved)
        return resolved

    def _merge_staged_list_inputs(self, comp_name: str, resolved: Dict[str, Any]) -> None:
        """Merge list-batched inputs staged explicitly under `f"{comp_name}.<name>"`
        (dot-indexed slots like `x.0`, `cap_feats.0`, and their matched timestep)."""
        prefix = f"{comp_name}."
        staged_keys = [k for k in self._variable_resolver.resolved if k.startswith(prefix)]
        has_indexed = any("." in k[len(prefix):] for k in staged_keys)
        if not has_indexed:
            return
        for k in staged_keys:
            name = k[len(prefix):]
            if "." in name or name in resolved:
                resolved[name] = self._variable_resolver.resolved[k]

    def resolve_source_chain(self, sources: List[str]) -> Any:
        """
        Try to resolve sources in order. First available wins.

        This enables iterative patterns:
        global.latents (initial) → transformer.output_0 (feedback)

        Args:
            sources: List of source identifiers to try in order

        Returns:
            First successfully resolved value

        Raises:
            RuntimeError: If no source could be resolved (ZERO FALLBACK)
        """
        last_error = None
        for source in sources:
            try:
                value = self.resolve_source(source)
                if _RESOLVE_DEBUG:
                    # NBX_DEBUG=1: which source of the chain won, and the shape it carried -
                    # the datum for an input that reaches the executor at a length the flow
                    # never handed it (Qwen3-Omni's thinker, 2026-09-21: 213 handed, 23 bound).
                    _shape = tuple(getattr(value, "shape", ())) if hasattr(value, "shape") else type(value).__name__
                    logging.getLogger(__name__).debug(f"[InputResolver] {sources} -> {source} {_shape}")
                return value
            except (RuntimeError, KeyError) as e:
                last_error = e
                continue

        # None resolved
        raise RuntimeError(
            f"ZERO FALLBACK: None of the sources resolved: {sources}\n"
            f"Last error: {last_error}"
        )

    def resolve_source(self, source: str) -> Any:
        """
        Resolve a source port to its value.

        Sources can be:
        - "global.xxx" - global variable
        - "component.output" - output from another component

        EMBEDDED VARIABLE: index_variable from topology.flow.loop, not hardcoded.

        Args:
            source: Source identifier string

        Returns:
            Resolved value from variable resolver

        Raises:
            RuntimeError: If source cannot be resolved (ZERO FALLBACK)
        """
        if source.startswith("global."):
            # EMBEDDED VARIABLE: Check if this is the loop index variable (e.g., timestep)
            loop_def = self._topology.get("flow", {}).get("loop", {})
            index_variable = loop_def.get("index_variable")

            if index_variable and source == index_variable:
                return self._variable_resolver.loop_state.get(self._loop_id)
            return self._variable_resolver.get(source)

        # Component output
        if source in self._variable_resolver.resolved:
            return self._variable_resolver.resolved[source]

        raise RuntimeError(
            f"ZERO FALLBACK: Source '{source}' not found in resolved variables.\n"
            f"Available: {list(self._variable_resolver.resolved.keys())}"
        )


