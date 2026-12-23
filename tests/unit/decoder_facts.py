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


#: the parts a next-token diffusion runs beside its decoder, as VibeVoice's container names them (amendments 39 and 47)
NEXT_TOKEN_PARTS = {"diffusion_head": "model.prediction_head", "acoustic_tokenizer": "model.acoustic_tokenizer",
                    "acoustic_encoder": "model.acoustic_tokenizer.encoder",
                    "semantic_tokenizer": "model.semantic_tokenizer", "acoustic_connector": "model.acoustic_connector",
                    "semantic_connector": "model.semantic_connector"}


def decoding(kind, lm, *, head=None, rows=None, layer_rows=None, components=(), generation=None, **flow):
    """topology.json of a `kind` flow whose decoder is `lm`: its text head (None: the decoder's graph gives the
    logits), the table its rows come from (its own by default), the table every layer reads, the other components. A next-token diffusion
    also names its six parts, how far a voice is drawn and where the voices it holds are."""
    if kind == "next_token_diffusion":
        components = (*components, *NEXT_TOKEN_PARTS.values())
        flow = {"next_token_diffusion": {"components": dict(NEXT_TOKEN_PARTS), "voice_noise_scale": 0.5, "voice_constants": "voices"}, **flow}
    declared = {name: {} for name in (*components, *([head] if head else []))}
    declared[lm] = {"token_embedding": rows or table(lm), "per_layer_token_embedding": layer_rows}
    return {"components": declared,
            "flow": {"type": kind, "generation": {"lm_component": lm, "head_component": head, **(generation or {})}, **flow}}
