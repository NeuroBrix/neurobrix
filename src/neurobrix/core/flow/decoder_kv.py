"""Decoder self-attention plan for encoder-decoder flows - graph-derived.

An encoder-decoder decoder (Whisper-class) carries two attention kinds per
layer: SELF-attention over the generated tokens, whose keys and values grow
by one token per step and belong in the KV cache, and CROSS-attention over
the encoder states, whose keys and values are the same at every step and
must NOT be concatenated. The graph tells them apart by dataflow: a
cross-attention's K/V derive from the `encoder_hidden_states` input. This
module is pure dict walking (no torch, no NBXTensor) so both engines share
one analysis (R30 / R33).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from neurobrix.nbx.weight_presence import block_key_of

_SDPA_TYPES = {
    "aten::scaled_dot_product_attention",
    "aten::_scaled_dot_product_efficient_attention",
    "aten::_scaled_dot_product_flash_attention",
    "aten::_scaled_dot_product_cudnn_attention",
    "aten::_scaled_dot_product_attention_math",
}


def _derived_from(dag: Dict[str, Any], roots: Set[str]) -> Set[str]:
    """Tensor ids reachable from `roots` through the graph's ops."""
    ops = dag.get("ops") or {}
    producers: Dict[str, List[str]] = {}
    for uid, op in ops.items():
        for tid in op.get("input_tensor_ids") or []:
            producers.setdefault(tid, []).append(uid)
    reached = set(roots)
    frontier = list(roots)
    while frontier:
        tid = frontier.pop()
        for uid in producers.get(tid, []):
            for out in ops[uid].get("output_tensor_ids") or []:
                if out not in reached:
                    reached.add(out)
                    frontier.append(out)
    return reached


ENCODER_INPUT = "input::encoder_hidden_states"   # the cross-attention memory: not a token-derived input


def attention_kinds(dag: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """(self-attention op ids, cross-attention op ids) of a decoder graph, in graph order. The residual stream carries
    encoder information after the first cross-attention, so "derived from the encoder" alone is not the test: a
    cross-attention's K/V derive from the encoder states and NOT from the decoder's own token inputs; a self-attention's
    K/V derive from the tokens. Only the self-attentions read the KV cache (Prism prices them at its reach)."""
    inputs = list(dag.get("input_tensor_ids") or [])
    from_tokens = _derived_from(dag, {t for t in inputs if t != ENCODER_INPUT})
    self_uids: List[str] = []
    cross_uids: List[str] = []
    for uid, op in (dag.get("ops") or {}).items():
        if op.get("op_type") not in _SDPA_TYPES:
            continue
        kv = (op.get("input_tensor_ids") or [])[1:3]
        (cross_uids if kv and not any(t in from_tokens for t in kv) else self_uids).append(uid)
    return self_uids, cross_uids


def _block_of(dag: Mapping[str, Any], makers: Mapping[str, str], tid: str) -> Optional[Tuple[str, int]]:
    """The numbered block whose weight is the nearest behind tensor `tid`, None when no block weight is behind it."""
    seen, layer = {tid}, [tid]
    while layer:
        behind: List[str] = []
        for t in layer:
            block = block_key_of(t) if t.startswith("param::") else None
            if block is not None:
                return block
            for i in (dag["ops"][makers[t]].get("input_tensor_ids") or []) if t in makers else []:
                if i not in seen:
                    seen.add(i)
                    behind.append(i)
        layer = behind
    return None


def kv_layers_by_block(dag: Optional[Mapping[str, Any]]) -> Dict[Optional[Tuple[str, int]], int]:
    """How many layers of the KV cache each numbered block of a decoder graph holds: its self-attentions, read from the
    block that makes their queries (the keys may come from another block, the cache lives where the attention runs).
    A block with no self-attention (a recurrent one) is absent; an attention behind no block weight counts under None."""
    self_uids = attention_kinds(dag)[0] if dag else []
    if not self_uids:
        return {}
    makers = {t: uid for uid, op in dag["ops"].items() for t in op.get("output_tensor_ids") or []}
    layers: Dict[Optional[Tuple[str, int]], int] = {}
    for uid in self_uids:
        block = _block_of(dag, makers, dag["ops"][uid]["input_tensor_ids"][0])
        layers[block] = layers.get(block, 0) + 1
    return layers


def kv_mb_by_block(comp_name: str, blocks: Mapping[str, Any], kv_mb: float) -> Dict[Tuple[str, int], float]:
    """`kv_mb` of KV cache dealt over the blocks of `comp_name` (Prism's parsed `blocks`) by the layers each one holds
    (`kv_layers`): nothing for a block without self-attention."""
    if kv_mb <= 0:
        return dict.fromkeys(blocks["blocks"], 0.0)
    layers = blocks["kv_layers"]
    total = sum(layers.values())
    if not total or any(b not in blocks["blocks"] for b in layers):
        raise ValueError(f"ZERO FALLBACK: {comp_name} keeps {kv_mb:.0f} MB of KV cache, and the blocks that hold its "
                         f"self-attentions are not read from its graph (found: {dict(layers)})")
    return {b: kv_mb / total * layers.get(b, 0) for b in blocks["blocks"]}


def decoder_self_attention_plan(dag: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the decoder's self-attention geometry and op ids, or None when
    the graph has no attention op.

    keys: num_layers (self-attention ops), num_heads, head_dim (from the
    built q shape [B, H, S, D]), self_attn_uids, cross_attn_uids,
    arange_uids (the positional arange the cache offsets during decode),
    position_slice_uids (the other positional form: a slice of a parameter
    table by [0 : token-length symbol] - whisper-class decoders built by
    older vendors; the cache offsets its window during decode),
    position_cumsum_uids (a third form: positions counted by a cumsum over
    ones shaped like the tokens, then used to index a rotary table - the
    dual-AR decoder; the cache adds its length to the count during decode),
    positions_input (the `input::position_ids` tensor when the decoder takes
    its positions from its caller - the flow then hands the new token's
    absolute position and nothing in the graph is offset). A decoder with
    none of the four cannot be offset one token at a time: the caller refuses
    the cache and keeps the recompute path (D-STT-KV-WHISPER-LARGE).
    """
    ops = dag.get("ops") or {}
    inputs = list(dag.get("input_tensor_ids") or [])
    self_uids, cross_uids = attention_kinds(dag)
    num_heads = head_dim = kv_heads_at_op = v_head_dim = None
    layer_k_dims: List[int] = []
    layer_v_dims: List[int] = []
    for uid in self_uids:
        op = ops[uid]
        shapes = op.get("input_shapes") or []
        lkd = lvd = None
        if shapes and len(shapes[0]) == 4:
            nh, hd = int(shapes[0][1]), int(shapes[0][3])
            lkd = hd
            if num_heads is None:
                num_heads, head_dim = nh, hd
            else:
                head_dim = max(head_dim, hd)
            attrs = op.get("attributes") or {}
            # the keys and values as the graph hands them to the op: their head axis (grouped keys may
            # already be expanded to the query heads by the graph) and the value's head dim (a value
            # handed pre-transposed, [B, H, D, S], carries it on axis 2)
            if len(shapes) >= 3 and len(shapes[1]) == 4 and len(shapes[2]) == 4:
                kvh = int(shapes[1][1])
                vd = int(shapes[2][2] if attrs.get("nbx_v_pre_transposed") else shapes[2][3])
                lvd = vd
                if kv_heads_at_op is None:
                    kv_heads_at_op, v_head_dim = kvh, vd
                else:
                    v_head_dim = max(v_head_dim, vd)
        layer_k_dims.append(lkd if lkd is not None else (head_dim or 0))
        layer_v_dims.append(lvd if lvd is not None else (lkd if lkd is not None else (v_head_dim or head_dim or 0)))
    if not self_uids:
        return None
    if num_heads is None:
        raise RuntimeError("ZERO FALLBACK: decoder self-attention has no q shape recorded in the graph")
    if kv_heads_at_op is None:
        kv_heads_at_op, v_head_dim = num_heads, head_dim
    positions_input = next((t for t in inputs if t == "input::position_ids"), None)
    if positions_input is not None:
        # the caller positions every token: no arange, slice or count in the graph is offset
        arange_uids, position_slice_uids, position_cumsum_uids = [], [], []
    else:
        arange_uids = [uid for uid, op in ops.items() if op.get("op_type") == "aten::arange"]
        tokens = {t for t in inputs if t != ENCODER_INPUT}
        position_slice_uids = _positional_table_slices(dag, tokens)
        position_cumsum_uids = _positional_cumsums(dag, _derived_from(dag, tokens))
    return {
        "num_layers": len(self_uids), "num_heads": num_heads, "head_dim": head_dim,
        "kv_heads_at_op": kv_heads_at_op, "v_head_dim": v_head_dim,
        "layer_k_dims": layer_k_dims, "layer_v_dims": layer_v_dims,
        "self_attn_uids": self_uids, "cross_attn_uids": cross_uids,
        "arange_uids": arange_uids, "position_slice_uids": position_slice_uids,
        "position_cumsum_uids": position_cumsum_uids, "positions_input": positions_input,
    }


def positions_are_offset_by(plan: Dict[str, Any]) -> bool:
    """Whether the cache can place a decoded token at its absolute position: by the caller
    (positions enter as an input) or by offsetting a positional op of the graph."""
    return bool(plan.get("positions_input") or plan.get("arange_uids")
                or plan.get("position_slice_uids") or plan.get("position_cumsum_uids"))


_INDEX_TYPES = {"aten::index_select", "aten::embedding", "aten::index", "aten::take", "aten::gather"}


def _positional_cumsums(dag: Dict[str, Any], from_tokens: Set[str]) -> List[str]:
    """`aten::cumsum` over a ones tensor shaped like the tokens whose result reaches an index of a
    parameter or buffer table: the positions a decoder counts from its own sequence (a dual-AR
    decoder's `cumsum(ones_like(x)) - 1` into its rotary table). Pure graph data."""
    ops = dag.get("ops") or {}
    found: List[str] = []
    for uid, op in ops.items():
        if op.get("op_type") != "aten::cumsum":
            continue
        ins = op.get("input_tensor_ids") or []
        if not ins or ins[0] not in from_tokens:
            continue
        src = next((o for o in ops.values() if ins[0] in (o.get("output_tensor_ids") or [])), None)
        if src is None or src.get("op_type") not in ("aten::ones_like", "aten::ones", "aten::new_ones", "aten::full_like"):
            continue
        downstream = _derived_from(dag, set(op.get("output_tensor_ids") or []))
        for o in ops.values():
            if o.get("op_type") in _INDEX_TYPES:
                oins = o.get("input_tensor_ids") or []
                if any(t in downstream for t in oins) and any(t.startswith(("param::", "buffer::")) for t in oins):
                    found.append(uid)
                    break
    return found


def _positional_table_slices(dag: Dict[str, Any], token_inputs: Set[str]) -> List[str]:
    """`aten::slice(param, dim, 0, <symbol>)` where the symbol is a dimension
    of a token input: the rows [0, seq_len) of a positional table. Pure
    graph data - no module name takes part."""
    symbols = (dag.get("symbolic_context") or {}).get("symbols") or {}
    token_syms = {sid for sid, sym in symbols.items()
                  if any(str(sym.get("source", "")).startswith(t + "::") for t in token_inputs)}
    found: List[str] = []
    for uid, op in (dag.get("ops") or {}).items():
        if op.get("op_type") != "aten::slice":
            continue
        args = (op.get("attributes") or {}).get("args") or []
        if len(args) < 4 or not str(args[0].get("tensor_id", "")).startswith("param::"):
            continue
        start, end = args[2], args[3]
        if start.get("type") == "scalar" and start.get("value") == 0 \
                and end.get("type") == "symbol" and end.get("id") in token_syms:
            found.append(uid)
    return found
