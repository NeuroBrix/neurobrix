"""The facts of the LM a flow decodes with - one reader for the plan and for both engines' sessions.

Pure Python (no torch, no Triton): Prism reads it to price the decode cache, and the decode
sessions of both engines (`core/flow/autoregressive.py`, `triton/flow/autoregressive.py`) read
it to build that cache. Written once because it was written three times and disagreed (2026-09-29); the one source is the
package's `lm_config` (contract 2.7.2).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact


def lm_config_of(defaults: Optional[Mapping[str, Any]], lm_name: Optional[str]) -> Dict[str, Any]:
    """The LM facts a decode cache is sized from: `runtime/defaults.json` `lm_config` (contract 2.7.2), the one place
    the decoder's geometry lives. A decoder whose package carries none is refused by name: the component's extracted
    values and the topology state's `layers` / `kv_heads` / `k_dim` aliases stood here as fallbacks, and the contract
    removes both."""
    return dict(read_fact(defaults or {}, "lm_config", kind=dict,
                          where=f"runtime/defaults.json (the decode cache of '{lm_name}')"))


def declared_context(defaults: Optional[Mapping[str, Any]], topology: Optional[Mapping[str, Any]]) -> Optional[int]:
    """The context window the model declares: its config's `max_position_embeddings`, read by `lm_config_of` for the
    decoder that config describes (`configured_decoder`). None when it describes none or declares no window."""
    lm = configured_decoder(topology)
    if lm is None:
        return None
    window = lm_config_of(defaults, lm).get("max_position_embeddings")
    return int(window) if window else None


#: the flows that decode token by token, whose `flow.generation` names the decoder and its head (contract 2.6)
DECODING_FLOWS = ("autoregressive_generation", "vlm", "audio_llm", "encoder_decoder", "dual_ar", "tts_llm",
                  "next_token_diffusion")
GENERATION = "topology.json flow.generation"


class TokenTable(NamedTuple):
    """The table a flow looks token ids up in: the component that holds it, its weight, and what the creator multiplies
    its rows by (1.0: nothing)."""
    component: str
    weight: str
    scale: float


def decoder_names(flow: Mapping[str, Any]) -> Tuple[str, Optional[str]]:
    """(decoder, text head) as a decoding flow names them (contract 2.6): `flow.generation.lm_component`, and the
    component that turns its last hidden row into text logits, None when the decoder's graph gives the logits itself
    (`flow.generation.head_component`). A model whose generation writes the codes of an image names the head of its
    text answers apart (`flow.vlm.head_component`)."""
    generation = read_fact(flow, "generation", where="topology.json flow", kind=dict)
    lm = read_fact(generation, "lm_component", where=GENERATION, kind=str)
    if generation.get("type") == "autoregressive_image" and "vlm" in flow:
        return lm, read_fact(flow["vlm"], "head_component", where="topology.json flow.vlm", kind=str, nullable=True)
    return lm, read_fact(generation, "head_component", where=GENERATION, kind=str, nullable=True)


def _component(topology: Mapping[str, Any], name: Optional[str], where: str) -> Optional[str]:
    if name is not None and name not in read_fact(topology, "components", where="topology.json", kind=dict):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} = {name!r} is no component of this container "
                              f"({sorted(topology['components'])}).")
    return name


def lm_component(topology: Mapping[str, Any]) -> str:
    """The component the flow runs as its decoder, a component of the container (`decoder_names`)."""
    flow = read_fact(topology, "flow", where="topology.json", kind=dict)
    return _component(topology, decoder_names(flow)[0], f"{GENERATION} 'lm_component'")


def head_component(topology: Mapping[str, Any]) -> Optional[str]:
    """The component that gives the decoder's text logits, a component of the container (`decoder_names`); None when
    the decoder's graph gives them, or when the flow decodes nothing."""
    flow = read_fact(topology, "flow", where="topology.json", kind=dict)
    if flow.get("type") not in DECODING_FLOWS:
        return None
    return _component(topology, decoder_names(flow)[1], "topology.json flow 'head_component'")


class NextTokenParts(NamedTuple):
    """The components a next-token diffusion runs beside its decoder: the head that denoises one sound latent, the
    tokenizer that turns latents into sound, the encoder that turns a voice to speak in into latents, the tokenizer that
    reads features of a sound, and the connector of each to the decoder's width."""
    diffusion_head: str
    acoustic_tokenizer: str
    acoustic_encoder: str
    semantic_tokenizer: str
    acoustic_connector: str
    semantic_connector: str


def next_token_parts(topology: Mapping[str, Any]) -> NextTokenParts:
    """The parts the container names (contract 2.6 `flow.next_token_diffusion.components`, amendments 39 and 47)."""
    where = "topology.json flow.next_token_diffusion"
    flow = read_fact(topology, "flow", where="topology.json", kind=dict)
    block = read_fact(flow, "next_token_diffusion", where="topology.json flow", kind=dict)
    named = read_fact(block, "components", where=where, kind=dict)
    parts = NextTokenParts._fields
    if more := sorted(set(named) - set(parts)):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where}.components names {more}, no part of this flow "
                              f"({', '.join(parts)}).")
    return NextTokenParts(*(_component(topology, read_fact(named, part, where=f"{where}.components", kind=str),
                                       f"{where}.components {part!r}") for part in parts))


def _table(topology: Mapping[str, Any], component: str, key: str, nullable: bool = False) -> Optional[TokenTable]:
    where = f"topology.json components.{component}"
    entry = read_fact(read_fact(topology, "components", where="topology.json", kind=dict), component,
                      where="topology.json components", kind=dict)
    declared = read_fact(entry, key, where=where, kind=dict, nullable=nullable)
    if declared is None:
        return None
    where = f"{where} {key}"
    held_by = read_fact(declared, "component", where=where, kind=str)
    return TokenTable(_component(topology, held_by, f"{where} 'component'"),
                      read_fact(declared, "weight", where=where, kind=str),
                      float(read_fact(declared, "scale", where=where, kind=float)))


def token_table(topology: Mapping[str, Any], component: str) -> TokenTable:
    """The table whose rows feed `component` (contract 2.6 `components.<c>.token_embedding`)."""
    return _table(topology, component, "token_embedding")


def per_layer_token_table(topology: Mapping[str, Any], component: str) -> Optional[TokenTable]:
    """The table whose rows feed every layer of `component` beside its context, None when its creator has none (contract
    2.6 `components.<c>.per_layer_token_embedding`)."""
    return _table(topology, component, "per_layer_token_embedding", nullable=True)


def reads_rows_at_every_layer(topology: Mapping[str, Any], component: str) -> bool:
    """Whether the flow feeds every layer of `component` rows of a table beside its context. A component that looks
    up its own rows declares no table, and is fed none."""
    declares = topology["components"][component].get("token_embedding") is not None
    return declares and per_layer_token_table(topology, component) is not None


def declared_tables(topology: Mapping[str, Any]) -> Tuple[TokenTable, ...]:
    """Every table the container's components declare a flow reads rows of."""
    out = []
    for component, entry in (topology.get("components") or {}).items():
        out += [_table(topology, component, key) for key in ("token_embedding", "per_layer_token_embedding")
                if isinstance(entry, Mapping) and entry.get(key) is not None]
    return tuple(out)


def decode_lm_component(topology: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The component a flow runs as a KV-cached decoder, or None when its flow decodes nothing."""
    if ((topology or {}).get("flow") or {}).get("type") not in DECODING_FLOWS:
        return None
    return lm_component(topology)


def configured_decoder(topology: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The decoder `lm_config` describes, or None: a flow that decodes nothing, or an encoder-decoder, whose package
    carries no `lm_config` (contract 2.7.2) - its cache is sized from the decoder's graph (`decoder_cache_facts`)."""
    if ((topology or {}).get("flow") or {}).get("type") == "encoder_decoder":
        return None
    return decode_lm_component(topology)


def answers_in_words(topology: Mapping[str, Any], mode: Optional[str]) -> bool:
    """Whether the request makes a model that creates images answer in text (its `flow.vlm`), as `mode` asks."""
    flow = topology.get("flow") or {}
    return ((flow.get("generation") or {}).get("type") == "autoregressive_image" and bool(flow.get("vlm"))
            and mode in ("text", "chat"))


def defaults_of_the_request(defaults: Mapping[str, Any], topology: Mapping[str, Any], asked: Mapping[str, Any]) -> Dict[str, Any]:
    """The container's generation values for a request, `asked` its variables: those of `understanding` (contract 2.7.3)
    over the root's, which are the creation of an image's, when a model that does both answers in text; those of
    `conversation` over the root's, which are a transcription's, when a model that hears answers a text; the root's
    otherwise."""
    from neurobrix.core.flow.conversation import is_a_sound_alone
    if answers_in_words(topology, asked.get("global.mode")):
        kind = "understanding"
    elif topology["flow"].get("type") == "audio_llm" and not is_a_sound_alone(asked):
        kind = "conversation"
    else:
        return dict(defaults)
    return {**defaults, **read_fact(defaults, kind, where="runtime/defaults.json", kind=dict)}


def decode_sequences(topology: Mapping[str, Any], defaults: Mapping[str, Any],
                     resolved: Optional[Mapping[str, Any]] = None, cache_path: Any = None) -> int:
    """How many sequences the decode cache holds at once: an image-AR generation under guidance
    decodes [cond, uncond] as a batch of 2; a speech LM under guidance (tts_llm) keeps its
    text-zeroed context beside the conditioned one - both decided by the CFG engines' own cascade
    (`core.guidance_cascade`: the guided component's contract 2.2 `config.guidance_mode` and its
    formula's neutral scale, amendment 14); a next-token diffusion under guidance keeps a second,
    negative context beside the prompt's (a second branch of the same cache) unless its scale is its
    prediction head's neutral one. One otherwise."""
    flow = topology.get("flow") or {}
    kind = flow.get("type")
    if kind == "encoder_decoder":
        search_cfg = (defaults or {}).get("search") if isinstance((defaults or {}).get("search"), Mapping) else {}
        from_cli = bool((resolved or {}).get("global.from_cli", False))
        beam = (resolved or {}).get("global.beam_size")
        if beam is None and from_cli:
            beam = search_cfg.get("beam_size")
        best_of = (resolved or {}).get("global.best_of")
        if best_of is None and from_cli:
            best_of = search_cfg.get("best_of")
        return max(1, int(beam or 1), int(best_of or 1))
    if kind == "audio_llm":
        beam = (resolved or {}).get("global.beam_size")
        if beam is None:
            beam = (defaults or {}).get("num_beams")
        return max(1, int(beam or 1))
    if kind == "tts_llm":
        from neurobrix.core.guidance_cascade import guidance_cascade
        _, guided = guidance_cascade(topology, defaults, resolved, cache_path)
        return 2 if guided else 1
    if kind == "autoregressive_generation" and \
            (flow.get("generation") or {}).get("type") == "autoregressive_image":
        if answers_in_words(topology, (resolved or {}).get("global.mode")):
            return 1
        from neurobrix.core.guidance_cascade import guidance_cascade
        _, guided = guidance_cascade(topology, defaults, resolved, cache_path)
        return 2 if guided else 1
    if kind == "next_token_diffusion":
        from neurobrix.core.cfg_steps import neutral_scale_of
        cli = (resolved or {}).get("global.guidance_scale")
        # the request's, else the container's `guidance_scale` (contract 2.7.4; its `cfg_scale` copy is gone)
        scale = float(cli) if cli is not None else read_fact(defaults or {}, "guidance_scale", kind=float,
                                                             where="runtime/defaults.json")
        return 2 if float(scale) != neutral_scale_of(cache_path, next_token_parts(topology).diffusion_head) else 1
    return 1


def decoder_cache_facts(dag: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """A decoder's KV cache geometry, read from its graph by the flows' own reader
    (`core.flow.decoder_kv.decoder_self_attention_plan`): {num_layers, num_heads, head_dim}, or None
    when the flows build no cache - a graph without self-attention, or one whose decoded token nothing
    can place at its position (no position_ids input, no arange, table slice or count to offset; it
    decodes by recompute). One reader for the plan and for both engines' flows: before it, the flows
    sized the cache from the graph and max_tokens, and the plan priced none (2026-09-29)."""
    if not dag:
        return None
    from neurobrix.core.flow.decoder_kv import decoder_self_attention_plan, positions_are_offset_by
    plan = decoder_self_attention_plan(dag)
    if plan is None or not positions_are_offset_by(plan):
        return None
    return {"num_layers": int(plan["num_layers"]), "num_heads": int(plan["num_heads"]),
            "head_dim": int(plan["head_dim"]), "kv_heads_at_op": int(plan["kv_heads_at_op"]),
            "v_head_dim": int(plan["v_head_dim"]), "plan": plan}


def decoder_masks(pkg, dec_name: str, num_layers: int):
    """Each self-attention's read pattern of the decoder a flow opens a cache on (`kv_mask_facts.layer_masks`), from the
    package's `lm_config`. Those facts are the decode LM's (`configured_decoder`): another decoder the flow opens has
    causal layers, and its graph's own mask is checked against that at the prefill."""
    from neurobrix.core.runtime.kv_mask_facts import CAUSAL, layer_masks
    if configured_decoder(pkg.topology) != dec_name:
        return (CAUSAL,) * int(num_layers)
    return layer_masks(lm_config_of(pkg.defaults, dec_name), num_layers, "runtime/defaults.json 'lm_config'")


def declared_moe_components(
    topology: Optional[Mapping[str, Any]],
    defaults: Optional[Mapping[str, Any]],
) -> Dict[str, bool]:
    """Return `{component_name: norm_topk_prob}` for every MoE component declared by the container contract:
    (1) `configured_decoder(topology)` when `runtime/defaults.json` `lm_config` declares `num_experts > 1`, and
    (2) `topology.json` `flow.speech.components.backbone` when `flow.speech.talker_moe` declares `num_experts > 1`.
    A declared MoE missing `norm_topk_prob` (or with a non-bool value) raises `ContractRefusal`."""
    declared: Dict[str, bool] = {}
    lm_cfg = defaults.get("lm_config") if isinstance(defaults, Mapping) else None
    if isinstance(lm_cfg, Mapping) and "num_experts" in lm_cfg:
        n_experts = read_fact(lm_cfg, "num_experts", where="runtime/defaults.json lm_config", kind=int, nullable=True)
        if n_experts is not None and n_experts > 1:
            decoder = configured_decoder(topology)
            if decoder is not None:
                norm = read_fact(lm_cfg, "norm_topk_prob", where="runtime/defaults.json lm_config", kind=bool)
                declared[decoder] = bool(norm)
    flow = topology.get("flow") if isinstance(topology, Mapping) else None
    speech = flow.get("speech") if isinstance(flow, Mapping) else None
    talker_moe = speech.get("talker_moe") if isinstance(speech, Mapping) else None
    if isinstance(talker_moe, Mapping) and "num_experts" in talker_moe:
        n_talker = read_fact(talker_moe, "num_experts", where="topology.json flow.speech.talker_moe", kind=int, nullable=True)
        if n_talker is not None and n_talker > 1:
            speech_comps = read_fact(speech, "components", where="topology.json flow.speech", kind=dict)
            backbone = read_fact(speech_comps, "backbone", where="topology.json flow.speech.components", kind=str)
            norm = read_fact(talker_moe, "norm_topk_prob", where="topology.json flow.speech.talker_moe", kind=bool)
            declared[backbone] = bool(norm)
    return declared


def declared_component_moe(
    topology: Optional[Mapping[str, Any]],
    defaults: Optional[Mapping[str, Any]],
    component_name: Optional[str],
) -> Optional[bool]:
    """Return the declared `norm_topk_prob` for `component_name`, or None if it is not declared MoE."""
    if not component_name:
        return None
    return declared_moe_components(topology, defaults).get(component_name)


def declared_component_moe_at_cache(
    cache_path: Optional[str],
    component_name: Optional[str],
) -> Optional[bool]:
    """Read `declared_component_moe` from an extracted container cache (`topology.json` and `runtime/defaults.json`).
    Returns None when `cache_path` / `component_name` is absent or `topology.json` does not exist."""
    if not cache_path or not component_name:
        return None
    import json
    from pathlib import Path
    root = Path(cache_path)
    topo_path = root / "topology.json"
    if not topo_path.exists():
        return None
    topology = json.loads(topo_path.read_text(encoding="utf-8"))
    defaults_path = root / "runtime" / "defaults.json"
    defaults = json.loads(defaults_path.read_text(encoding="utf-8")) if defaults_path.exists() else {}
    return declared_component_moe(topology, defaults, component_name)


def declared_component_moe_for_container(
    container: Any,
    component_name: Optional[str],
) -> Optional[bool]:
    """Resolve `declared_component_moe` from an in-memory container/package (`topology` + `defaults`) or its `cache_path`."""
    if container is None or not component_name:
        return None
    topo = getattr(container, "topology", None)
    defaults = getattr(container, "defaults", None)
    if isinstance(topo, Mapping):
        return declared_component_moe(topo, defaults if isinstance(defaults, Mapping) else {}, component_name)
    cache_path = getattr(container, "cache_path", None)
    return declared_component_moe_at_cache(str(cache_path) if cache_path else None, component_name)


def resolve_prism_moe_declaration(
    graph: Mapping[str, Any],
    flow_topology_fn,
    lm_config_fn,
    container: Any,
) -> Optional[bool]:
    """Prism's single rule for `_moe_declaration(graph, container)` (both branches):
    returns declared `norm_topk_prob` when `graph` holds an unfused `aten::topk` router and is
    either `flow.speech.components.backbone` under `flow.speech.talker_moe` or the container's
    configured decoder under `lm_config`."""
    ops = (graph.get("ops") or {}).values()
    if any(op.get("op_type") == "custom::moe_fused" for op in ops):
        return None
    if not any(op.get("op_type") == "aten::topk" for op in ops):
        return None

    comp_name = graph.get("component_name")
    try:
        topo = flow_topology_fn(container)
    except Exception:
        topo = None

    speech = ((topo or {}).get("flow") or {}).get("speech") if isinstance(topo, Mapping) else None
    if isinstance(speech, Mapping):
        talker_backbone = (speech.get("components") or {}).get("backbone")
        if comp_name and talker_backbone and comp_name == talker_backbone:
            talker_moe = speech.get("talker_moe")
            if not isinstance(talker_moe, Mapping):
                return None
            tn = talker_moe.get("num_experts")
            if tn is None or int(tn) <= 1:
                return None
            return bool(read_fact(talker_moe, "norm_topk_prob",
                                  where="topology.json flow.speech.talker_moe", kind=bool))

    if comp_name and isinstance(topo, Mapping):
        try:
            dec = configured_decoder(topo)
        except Exception:
            dec = None
        if dec is not None and dec != comp_name:
            return None

    lm = lm_config_fn(container) or {}
    n = lm.get("num_experts")
    if n is None or int(n) <= 1:
        return None
    return bool(read_fact(lm, "norm_topk_prob", where="runtime/defaults.json lm_config", kind=bool))


def cross_attention_uids(dag: Mapping[str, Any]) -> frozenset:
    """The attentions of a decoder graph that read no KV cache - its cross-attentions over the encoder's states, by the
    flows' own reader (`core.flow.decoder_kv.attention_kinds`): Prism prices a served chunk's cached keys at every other
    attention, never at these."""
    from neurobrix.core.flow.decoder_kv import attention_kinds
    return frozenset(attention_kinds(dag)[1])


def _block_of(dag: Mapping[str, Any], makers: Mapping[str, str], tid: str) -> Optional[Tuple[str, int]]:
    """The numbered block whose weight is the nearest behind tensor `tid`, None when no block weight is behind it."""
    from neurobrix.nbx.weight_presence import block_key_of     # the nbx package opens the user's home at its import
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
    from neurobrix.core.flow.decoder_kv import attention_kinds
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


def decoder_cache_reach(ctx) -> "tuple[int, Optional[int]]":
    """(window, reach) for a decoder cache opened on `ctx` - ONE pure-Python reader for both branches.

    `window` is the effective long-context window (0 when the container declares no `lm_config` window, e.g.
    encoder-decoder). `reach` comes from `kv_plan.served`: served -> `served_reach(kv_plan, ctx.kv_tier, window)[0]`
    (whether or not a host tier is active), run -> `int(kv_plan.max_cache_len)`, or None without a `kv_cache_plan`."""
    kv_plan = getattr(getattr(ctx, "plan", None), "kv_cache_plan", None)
    is_served = bool(getattr(kv_plan, "served", False))
    defaults = getattr(getattr(ctx, "pkg", None), "defaults", None) or {}
    vr = getattr(ctx, "variable_resolver", None)
    resolved = getattr(vr, "resolved", None) if vr is not None else None
    rope_factor = resolved.get("global.rope_factor") if isinstance(resolved, Mapping) else None
    from neurobrix.core.runtime.long_context import effective_long_context_window
    window = effective_long_context_window(
        defaults,
        serve_mode=is_served,
        rope_factor=rope_factor,
        max_context=getattr(kv_plan, "max_context", None),
    ) or 0
    if kv_plan is None:
        return int(window), None
    if is_served:
        from neurobrix.core.state.kv_tier import served_reach
        reach = served_reach(kv_plan, getattr(ctx, "kv_tier", None), int(window))[0]
        return int(window), int(reach)
    return int(window), int(kv_plan.max_cache_len)


def decoder_cache_from_plan(kv_plan, facts: Mapping[str, Any], max_tokens: int, decoder: str,
                            *, reach: Optional[int] = None):
    """The plan's cache for a decoder the flow opens (encoder-decoder, audio_llm, tts_llm, dual_ar,
    vlm), checked against the graph's geometry: refused
    by name when the plan carries none, when its geometry is not the graph's, or when it is shorter
    than the window the flow decodes - never sized in the flow."""
    if kv_plan is None:
        raise RuntimeError(
            f"ZERO FALLBACK: the plan carries no KV cache for the decoder '{decoder}'. Prism prices the "
            f"cache of every decoding flow (core/runtime/lm_facts.decode_lm_component, the encoder-decoder "
            f"stage included); a plan without one did not see this flow - re-plan, never size it here.")
    # The plan's cache keeps the KEY-VALUE heads the build declared (unexpanded); the graph may hand the op
    # its keys grouped (the same count) or already expanded to the query heads (a multiple: the wrappers
    # un-expand by that ratio) - GLM-4.1V's 2 key-value heads under 32 query heads, 2026-10-18.
    got = (int(kv_plan.num_layers), int(kv_plan.k_head_dim), int(kv_plan.v_head_dim))
    want = (facts["num_layers"], facts["head_dim"], facts.get("v_head_dim", facts["head_dim"]))
    kv_heads, at_op, q_heads = int(kv_plan.num_kv_heads), facts.get("kv_heads_at_op", facts["num_heads"]), facts["num_heads"]
    heads_fit = kv_heads == at_op or (at_op == q_heads and kv_heads > 0 and q_heads % kv_heads == 0)
    if got != want or not heads_fit:
        raise RuntimeError(
            f"ZERO FALLBACK: the plan's KV cache for '{decoder}' is {got[0]} layers, {kv_heads} key-value heads, "
            f"k/v head dims {got[1]}/{got[2]}, and the decoder graph's self-attention is {want[0]} layers, "
            f"{at_op} heads at the op ({q_heads} query heads), head dims {want[1]}/{want[2]} - the plan priced "
            f"another decoder.")
    ceiling = int(reach) if reach is not None else int(kv_plan.max_cache_len)
    if ceiling < int(max_tokens):
        raise RuntimeError(
            f"ZERO FALLBACK: the plan's KV cache for '{decoder}' holds {ceiling} positions "
            f"and the flow decodes up to {max_tokens} - re-plan at this request.")
    return kv_plan
