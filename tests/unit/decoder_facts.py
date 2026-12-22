"""The topology of a container whose flow decodes token by token (contract 2.6), for tests that read or walk it."""
from __future__ import annotations

from types import SimpleNamespace

TABLE = "embed_tokens.weight"


class Executor(SimpleNamespace):
    """A component's executor as a flow reads it: the weights it holds, through the door the engine's own has."""

    def held_weight(self, name):
        return (self._weights or {}).get(name)


def table(component, weight=TABLE, scale=1.0):
    """The declaration of a table whose rows feed a component: the component that holds it, its weight, its scale."""
    return {"component": component, "weight": weight, "scale": scale}


def decoding(kind, lm, *, head=None, rows=None, layer_rows=None, components=(), generation=None, **flow):
    """topology.json of a `kind` flow whose decoder is `lm`: its text head (None: the decoder's graph gives the
    logits), the table its rows come from (its own by default), the table every layer reads, the other components."""
    declared = {name: {} for name in (*components, *([head] if head else []))}
    declared[lm] = {"token_embedding": rows or table(lm), "per_layer_token_embedding": layer_rows}
    return {"components": declared,
            "flow": {"type": kind, "generation": {"lm_component": lm, "head_component": head, **(generation or {})}, **flow}}
