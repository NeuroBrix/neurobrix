"""Which cached keys each layer of a decoder may read: the three facts of `lm_config` (contract 2.7.2) that say it.

`layer_types` names every self-attention "full_attention" or "sliding_attention"; a sliding layer reads the last
`sliding_window` keys (key k is read by the row at q when k <= q and k > q - window); `use_bidirectional_attention`
says whether the positions of one image read each other both ways ("vision": in a sliding layer, at the prefill).
A container that declares none of the three has causal layers only. One that declares some of them is refused by name:
a cache that applied half of the pattern would answer with keys the model never reads. Both engines read this brick and
hand its answer to their cache; no tensor here."""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Optional, Sequence, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

FACTS = ("layer_types", "sliding_window", "use_bidirectional_attention")
Span = Tuple[int, int]


class LayerMask(NamedTuple):
    """One self-attention's read pattern: its key window (None: every key before the row) and whether the positions of
    one image read each other both ways."""
    window: Optional[int] = None
    two_way_images: bool = False

    def spans(self, image_spans: Sequence[Span]) -> Tuple[Span, ...]:
        """The two-way spans this layer applies, of the request's image spans [first, past_last)."""
        return tuple((int(a), int(b)) for a, b in image_spans) if self.two_way_images else ()


CAUSAL = LayerMask()


def layer_masks(lm_config: Mapping[str, Any], num_layers: int, where: str) -> Tuple[LayerMask, ...]:
    """One `LayerMask` per self-attention of the decoder, in the graph's order. `where` names the container's place."""
    if not any(fact in lm_config for fact in FACTS):
        return (CAUSAL,) * int(num_layers)
    kinds = read_fact(lm_config, "layer_types", where=where, kind=list)
    window = read_fact(lm_config, "sliding_window", where=where, kind=int)
    both_ways = read_fact(lm_config, "use_bidirectional_attention", where=where, kind=str, allowed=("vision",),
                          nullable=True)
    unknown = sorted({repr(k) for k in kinds} - {"'full_attention'", "'sliding_attention'"})
    if unknown:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'layer_types' holds {', '.join(unknown)}; the "
                              f"KV cache reads 'full_attention' and 'sliding_attention'.")
    if len(kinds) != int(num_layers):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'layer_types' names {len(kinds)} layers and the "
                              f"decoder's graph runs {num_layers} self-attentions.")
    if window < 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'sliding_window' = {window}; a window holds at "
                              f"least one key.")
    sliding = LayerMask(window, both_ways == "vision")
    return tuple(sliding if kind == "sliding_attention" else CAUSAL for kind in kinds)


def mask_patterns(lm_config: Optional[Mapping[str, Any]], where: str) -> int:
    """How many different read patterns the decoder's layers have. An engine's prefill chunk holds one dense mask per
    pattern for the whole pass (its layers alternate them), so the plan prices that many. The layers are the declared
    ones: the opener of the cache is the one that holds them against the graph's (`layer_masks`). None: an
    encoder-decoder, whose package describes no decoder; every layer of it is causal (`lm_facts.decoder_masks`)."""
    if lm_config is None:
        return 1
    return len(set(layer_masks(lm_config, len(lm_config.get("layer_types") or ()) or 1, where)))


class DecoderMasks:
    """What both branches' KV interceptors hold of it: the decoder's masks, and the image spans of the request under way.
    The opener of a decoder's cache hands the masks in; the flow that placed images hands their spans before the
    prefill, and the next sequence starts without any."""

    masks: Tuple[LayerMask, ...] = ()
    image_spans: Tuple[Span, ...] = ()
    #: the plan's prefill chunk, set with the host spill it was priced for (None: the plan cuts no prefill)
    planned_chunk: Optional[int] = None

    def mask_of(self, layer_idx: int) -> Tuple[Optional[int], Tuple[Span, ...]]:
        """(window, two-way spans) of the attention `layer_idx` (causal over every key when none was declared)."""
        mask = self.masks[layer_idx] if self.masks else CAUSAL
        return mask.window, mask.spans(self.image_spans)


def reads_every_key(window: Optional[int], spans: Sequence[Span], keys: int) -> bool:
    """Whether a causal attention over `keys` keys from position 0 is the whole pattern: the window holds them all and
    no span is read both ways."""
    return not spans and (window is None or window >= int(keys))


def refuse_a_missing_mask(where: str, window: Optional[int], spans: Sequence[Span], keys: int) -> None:
    """The decoder's facts constrain this prefill and its graph hands the attention no mask over its keys: refused, the
    graph and the facts describe two models."""
    raise RuntimeError(f"ZERO FALLBACK: {where}: lm_config declares a key window of {window} and two-way image spans "
                       f"{list(spans)}, and the graph hands this attention no mask covering its {keys} keys.")
