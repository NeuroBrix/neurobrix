"""Flow steps the compiled and the Triton handlers ran alike, body for body - written once (Hocine Benkelaya 2026-10-29 22:39).

One mixin per flow (VLM, audio, RNN-T, static graph), inherited by both of its handlers. Torch-free at import (the
Triton branch inherits them: R33); the tensors they touch are each branch's own.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from neurobrix import branch_door as _branch_door


class ForwardPassSteps:
    """The step the compiled `ForwardPassHandler` and the Triton `TritonForwardPassHandler` ran alike
    (pytorch/core/flow/forward_pass.py, triton/flow/forward_pass.py). Each handler gives its tensors' three
    conversions: `_is_tensor(v)`, `_host(v)` (a float32 host array) and `_like(arr, ref)` (`arr` in the container,
    device and dtype of `ref`)."""

    def _run_over_patches(self, comp_name: str, patches: dict) -> None:
        """The upscaler's creator runs its network over patches (`core/module/vision/upscale_patches.py`): each patch
        is bound to the component's input and run, the outputs put back side by side and bound as the component's
        output, the input restored. The component's output is the one tensor the call made under its name."""
        from neurobrix.core.module.vision.input_processor import find_upscale_input_variable
        from neurobrix.core.module.vision.upscale_patches import run_over_patches
        from neurobrix.core.runtime.output_dispatch import container_upscale_factor
        res = self.ctx.variable_resolver.resolved
        key = find_upscale_input_variable(self.ctx.pkg.topology)
        x, made = res[key], {}

        def run(tile):
            res[key] = self._like(tile, x)
            before = {k: id(v) for k, v in res.items()}
            self._execute_component(comp_name, "forward", None)
            new = [k for k, v in res.items()
                   if k.startswith(comp_name + ".") and self._is_tensor(v) and before.get(k) != id(v)]
            if len(new) != 1:
                raise RuntimeError(f"ZERO FALLBACK: a patch run of {comp_name!r} made {new}; one output is stitched.")
            made["key"], made["ref"] = new[0], res[new[0]]
            return self._host(res[new[0]])

        out = run_over_patches(self._host(x), patches, container_upscale_factor(self.ctx.pkg), run)
        res[key] = x
        res[made["key"]] = self._like(out, made["ref"])


class VLMSteps:
    """The steps the compiled `VLMEngine` and the Triton `TritonVLMEngine` ran alike (core/flow/vlm.py, triton/flow/vlm.py)."""

    @staticmethod
    def _lm_position_rank(lm_tensors: Dict[str, Any]) -> int:
        """The language model's position contract, read from its graph's declared `position_ids` input: rank 2
        `[B, S]` is one index per token (rotary over the sequence), rank 3 `[3, B, S]` the three M-RoPE planes. The
        flow builds the form the graph declares, never the one a model family is known for; a graph that declares
        neither is refused by name."""
        decl = lm_tensors.get("input::position_ids")
        rank = len((decl or {}).get("shape") or [])
        if rank not in (2, 3):
            raise RuntimeError(
                "ZERO FALLBACK: the vlm flow feeds the language model its positions as the graph declares them - "
                "rank 2 [B, S] or rank 3 [3, B, S]; this LM graph declares "
                + ("no input::position_ids" if decl is None else f"position_ids of rank {rank}") + ".")
        return rank

    @staticmethod
    def _text_only_request(has_visual: bool, audio_path: Any) -> bool:
        """A request with no image, video or audio is the text-only form: no modality tower runs and the language
        model reads the chat-templated prompt alone (the vendor's own processor does the same with text and no
        image). Whether its output is text or speech is the request mode's business, checked where the speech leg
        runs."""
        return not has_visual and audio_path is None

    @staticmethod
    def _mrope_segments(seq_len: int, img_span: Tuple[int, int],
                        aud_span: Tuple[int, int],
                        vis_grid_llm: Optional[Tuple[int, int, int]]):
        """Segment layout for the M-RoPE builder (R30 mirror): text runs
        between the modality spans, the visual span as a t/h/w grid, the
        audio span text-like on the three planes."""
        spans = []
        if img_span[1] > img_span[0]:
            if vis_grid_llm is None:
                raise RuntimeError(
                    "ZERO FALLBACK: a visual span needs its llm grid "
                    "(t, h/merge, w/merge) for the M-RoPE builder.")
            spans.append((img_span[0], img_span[1], "visual", vis_grid_llm))
        if aud_span[1] > aud_span[0]:
            spans.append((aud_span[0], aud_span[1], "text", None))
        spans.sort(key=lambda s: s[0])
        segments: List[Tuple[str, int, Optional[Tuple[int, int, int, float]]]] = []
        cursor = 0
        for lo, hi, kind, grid in spans:
            if lo > cursor:
                segments.append(("text", lo - cursor, None))
            if kind == "visual":
                gt, gh, gw = grid
                segments.append(("visual", hi - lo, (gt, gh, gw, 1.0)))
            else:
                segments.append(("text", hi - lo, None))
            cursor = hi
        if cursor < seq_len:
            segments.append(("text", seq_len - cursor, None))
        return segments

    def _get_embed_weight(self, comp_name: str) -> Optional[Any]:
        executor = self.ctx.executors.get(comp_name)
        if executor is None:
            return None
        for key, tensor in executor._weights.items():
            if ("ple_token_embed" not in key and ("embed_tokens" in key or "token_embed" in key
                    or key == "embed.weight") and tensor is not None and getattr(tensor, "ndim", 0) == 2):
                return tensor
        # Second pass (R30 mirror) - the NeuroTax substring rule
        # ("embed" in key) with the declared vocab_size as the
        # discriminator: a rank-2 weight whose rows equal vocab_size IS
        # the token embedding (e.g. `word_embeddings.weight`). Additive:
        # builds resolved by the exact names above never reach it.
        vocab = (self.ctx.pkg.defaults.get("lm_config", {}) or {}).get(
            "vocab_size")
        if vocab is None:
            return _disk_stream_embed_ref(executor)
        for key, tensor in executor._weights.items():
            if ("ple_token_embed" not in key and "embed" in key and tensor is not None
                    and getattr(tensor, "ndim", 0) == 2
                    and int(tensor.shape[0]) == int(vocab)):
                return tensor
        return _disk_stream_embed_ref(executor)

    def _get_ple_embed_weight(self, comp_name: str):
        """Return the packed per-layer token embedding weight (`ple_token_embed.weight`) when declared."""
        executor = self.ctx.executors.get(comp_name)
        if executor is None:
            return None
        for key, tensor in executor._weights.items():
            if (("ple_token_embed" in key or "embed_tokens_per_layer" in key)
                    and tensor is not None and getattr(tensor, "ndim", 0) == 2):
                return tensor
        return _disk_stream_embed_ref(executor, ple=True)


# The RNN-T joint's weights, NeuroTax name -> role (both branches' joint).
# Named by the running branch's NeuroTax twin AT THE CALL, never bound at import: the branch is chosen after the imports.
_JOINT_VENDOR = (("enc.weight", "enc_weight"), ("enc.bias", "enc_bias"),
                 ("pred.weight", "dec_weight"), ("pred.bias", "dec_bias"),
                 ("joint_net.2.weight", "out_weight"), ("joint_net.2.bias", "out_bias"))


def _joint_keys() -> dict:
    """The joint's weights, NeuroTax name -> role, from the twin of the branch this process runs."""
    normalize = _branch_door.names("neurotax", "", "normalize_tensor_name_strict")[0]
    return {normalize(vendor): role for vendor, role in _JOINT_VENDOR}


def _disk_stream_embed_ref(executor, *, ple: bool = False):
    specs = getattr(executor, "disk_stream_specs", None) or {}
    strat = getattr(executor, "disk_stream_strategy", None)
    if strat is None:
        return None
    if ple:
        sub = {
            k: v for k, v in specs.items()
            if v.get("kind") == "embed" and ("ple_token_embed" in k or "embed_tokens_per_layer" in k)
        }
    else:
        sub = {
            k: v for k, v in specs.items()
            if v.get("kind") == "embed" and "ple_token_embed" not in k and "embed_tokens_per_layer" not in k
        }
    if sub:
        return strat.make_disk_stream_embed_ref(sub, device=getattr(executor, "device", "cpu"), compute_dtype=getattr(executor, "dtype", None))
    return None


def valid_audio_length(stage: Dict[str, Any], resolved: Dict[str, Any], extent: int) -> int:
    """How many of the `extent` audio vectors of `stage` its creator reads: the count its own graph gives, at the output
    rank `length_output` states (contract, amendment 28), or all of them where that fact is null. Never a formula of
    the engine's; a stage without the fact, a count the graph did not give or cannot be is refused by name."""
    from neurobrix.core.config.container_contract import read_fact
    comp = stage["component"]
    rank = read_fact(stage, "length_output", kind=int, nullable=True, where=f"topology.json flow.audio.stages[{comp}]")
    if rank is None:
        return extent
    counts = resolved.get(f"{comp}.output_{rank}")
    if counts is None:
        raise RuntimeError(f"ZERO FALLBACK: {comp!r} states its valid length as output {rank}, which its graph did not "
                           f"give.")
    n = int(counts.reshape(-1)[0].item())
    if not 0 < n <= extent:
        raise RuntimeError(f"ZERO FALLBACK: {comp!r} counts {n} valid audio vectors out of {extent}.")
    return n


class AudioLLMSteps:
    """The steps the compiled `AudioLLMEngine` and the Triton `TritonAudioLLMEngine` ran alike (core/flow/audio_llm.py,
    triton/flow/audio_llm.py)."""

    def _get_embed_weight(self, comp_name: str):
        """The token-embedding weight [vocab, hidden] (each branch's tensor), from the LLM or its embed_tokens component."""
        # 1. Check inside the LLM component
        executor = self.ctx.executors.get(comp_name)
        if executor is not None:
            for key, tensor in executor._weights.items():
                if ("ple_token_embed" not in key and ("embed_tokens" in key or "token_embed" in key)
                        and tensor is not None and getattr(tensor, "ndim", 0) == 2):
                    return tensor
        ref = _disk_stream_embed_ref(executor) if executor is not None else None
        if ref is not None:
            return ref
        # 2. Check separate embed_tokens component
        embed_executor = self.ctx.executors.get("embed_tokens")
        if embed_executor is not None:
            self._ensure_weights_loaded("embed_tokens")
            for key in embed_executor._weights:
                if key == "weight" or "embed" in key:
                    w = embed_executor._weights[key]
                    if w.ndim == 2 and w.shape[0] > w.shape[1]:
                        return w
        return None

    def _audio_vectors(self, forward_stages: List[Dict]):
        """The audio vectors [1, n, hidden] the last forward stage gave, cut to the length its creator reads."""
        if not forward_stages:
            raise RuntimeError("ZERO FALLBACK: the audio_llm flow declares no forward stage to give the audio vectors.")
        stage = forward_stages[-1]
        comp = stage["component"]
        vectors = self._get_component_output(comp)
        if vectors is None:
            raise RuntimeError(f"ZERO FALLBACK: the audio_llm flow reads its audio vectors from {comp!r}, which gave "
                               f"no output.")
        return vectors[:, :valid_audio_length(stage, self.ctx.variable_resolver.resolved, int(vectors.shape[1]))]


class RNNTSteps:
    """The steps the compiled `RNNTEngine` and the Triton `TritonRNNTEngine` ran alike (core/flow/rnnt.py, triton/flow/rnnt.py)."""

    def _get_component_output(self, comp_name: str):
        """Get the primary output tensor from a component."""
        resolved = self.ctx.variable_resolver.resolved
        for key in [f"{comp_name}.output_0", f"{comp_name}.output"]:
            if key in resolved:
                return resolved[key]
        executor = self.ctx.executors.get(comp_name)
        if executor and hasattr(executor, '_last_outputs') and executor._last_outputs:
            return executor._last_outputs[0]
        raise RuntimeError(f"ZERO FALLBACK: No output found for {comp_name}")

    def _find_tokenizer_model(self) -> Optional[Path]:
        """Find sentencepiece tokenizer.model in NBX cache."""
        cache_path = self.ctx.pkg.cache_path
        if cache_path is None:
            return None
        sp_paths = list(cache_path.rglob("*.model"))
        return sp_paths[0] if sp_paths else None

    def _rnnt_facts(self) -> Dict[str, Any]:
        """The TDT decode's facts from `runtime/defaults.json` (contract 2.7.5), refused by name when
        absent: the blank id (the joint's token logits are ids 0..blank_id, the blank last, NeMo's
        layout; the duration logits follow), the durations (their count checked) and the symbols allowed
        per frame. No value of the engine's own."""
        from neurobrix.core.config.container_contract import ContractRefusal, read_fact
        d, where = self.ctx.pkg.defaults, "rnnt runtime/defaults.json"
        facts = {k: read_fact(d, k, where=where, kind=int) for k in
                 ("blank_id", "num_tdt_durations", "max_symbols_per_step")}
        durations = read_fact(d, "tdt_durations", where=where, kind=list)
        if len(durations) != facts["num_tdt_durations"] or not all(
                isinstance(x, int) and not isinstance(x, bool) for x in durations):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'tdt_durations' = {durations!r} is not "
                                  f"{facts['num_tdt_durations']} ints ('num_tdt_durations').")
        if facts["max_symbols_per_step"] < 1:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'max_symbols_per_step' is > 0: {facts}.")
        facts["tdt_durations"] = list(durations)
        return facts

    def _encoder_length(self, extent: int) -> int:
        """The encoder frames the greedy decode walks, out of the `extent` its graph gave (`valid_audio_length`)."""
        stages = ((self.ctx.pkg.topology.get("flow") or {}).get("audio") or {}).get("stages") or []
        stage = next((s for s in stages if s.get("component") == "encoder"), None)
        if stage is None:
            raise RuntimeError("ZERO FALLBACK (red line 23): topology.json flow.audio.stages has no 'encoder' stage.")
        return valid_audio_length(stage, self.ctx.variable_resolver.resolved, extent)

    def _bind_window(self, features, length) -> None:
        # Bind under all possible keys the executor might look for (each branch's own tensors)
        for key in ["global.audio_signal", "global.input_features", "audio_signal",
                     "input::audio_signal", "encoder.audio_signal"]:
            self.ctx.variable_resolver.resolved[key] = features
        for key in ["global.length", "length", "input::length", "encoder.length"]:
            self.ctx.variable_resolver.resolved[key] = length


def joint_role(key: str) -> Optional[str]:
    """The joint-network role of a weight key (the key itself, or the key under a component prefix)."""
    for canon, role in _joint_keys().items():
        if key == canon or key.endswith("." + canon):
            return role
    return None


class StaticGraphSteps:
    """The steps the compiled `StaticGraphHandler` and the Triton `TritonStaticGraphHandler` ran alike (core/flow/static_graph.py, triton/flow/static_graph.py)."""

    def execute(self) -> Dict[str, Any]:
        """
        Execute static graph (no loop).

        Executes all components in order: pre_loop + loop.components + post_loop

        Returns:
            Dict of resolved variables/outputs
        """
        flow = self.ctx.pkg.topology.get("flow", {})

        # Execute all components in topological order
        all_components = (
            flow.get("pre_loop", []) +
            flow.get("loop", {}).get("components", []) +
            flow.get("post_loop", [])
        )

        for comp_name in all_components:
            self._execute_component(comp_name, "static", None)

            # Unload after each component
            self._unload_component(comp_name)

        return self.ctx.variable_resolver.resolve_all()


# The sampling a decode runs with, read alike by every LLM-headed handler of both branches (audio_llm, encoder_decoder,
# tts_llm, vlm; Triton audio_llm, encoder_decoder).
SAMPLING_PARAMS = ("temperature", "top_k", "top_p",
                   "repetition_penalty", "min_p")


def effective_sampling(ctx, defaults):
    """Effective sampling config, and which parts the USER asked for.

    The registry's `defaults` is only half the story: a CLI flag or a
    serving request lands as a `global.*` variable in the resolver, and
    the autoregressive flow's own override table reads it from there.
    A guard that inspected `defaults` alone would miss exactly the case
    it exists to catch - whisper carries no `top_k` at all, so
    `--top-k 20` is invisible in `defaults` and visible only here.

    Returns (config, explicit) where config is defaults overlaid with
    the overrides, and explicit names the overridden parameters.
    """
    config = {k: defaults.get(k) for k in SAMPLING_PARAMS}
    explicit = set()
    resolver = getattr(ctx, "variable_resolver", None)
    if resolver is None:
        return config, explicit
    for name in SAMPLING_PARAMS:
        val = resolver.get(f"global.{name}", None)
        if val is None:
            continue
        config[name] = val
        # EXPLICIT means the value DIFFERS from the container's default,
        # not merely that the resolver holds one. The configuration
        # pipeline populates `global.*` from defaults too, so presence
        # alone classifies every inherited field as a user request - the
        # first version did exactly that and refused MiniCPM-o for a
        # top_k=20 nobody had asked for. Re-requesting the default value
        # lands in the inherited branch, which is harmless: it is the
        # same value that was going to be ignored either way.
        ref = defaults.get(name)
        same = False
        if ref is not None:
            try:
                same = float(val) == float(ref)
            except (TypeError, ValueError):
                same = val == ref
        if not same:
            explicit.add(name)
    return config, explicit


def require_contract(flow: str, block: Dict[str, Any], key: str, where: str):
    """The value `key` of a topology.flow.<flow> contract block, or a refusal naming it (the image_gen and speech
    legs of both branches)."""
    val = block.get(key)
    if val is None:
        raise RuntimeError(
            f"ZERO FALLBACK: topology.flow.{flow} is missing '{key}' "
            f"({where}) - re-emit the {flow} contract from the registry.")
    return val


# next_token_diffusion, both branches
def sole_input_name(executor: Any, component: str) -> str:
    """The name the component's graph gives its one input; a graph of several inputs is refused by name."""
    tensors = executor._dag["tensors"]
    names = [tensors[t]["input_name"] for t in executor._dag["input_tensor_ids"] if str(t).startswith("input::")]
    if len(names) != 1:
        raise RuntimeError(f"ZERO FALLBACK: {component!r} is fed one tensor and its graph reads {names}.")
    return names[0]


def _require_default(defaults: Dict[str, Any], key: str) -> Any:
    """ZERO FALLBACK read of a semantic key from the .nbx defaults.json (both next_token_diffusion handlers).

    These keys encode model semantics (guidance scale, latent scale/bias,
    scheduler shape); a silently-invented value yields plausible-but-wrong
    audio. Absent key = malformed/incomplete .nbx → crash naming the key
    (engine audit #2 2026-07-05, P-ZERO-FALLBACK-SWEEP - the sibling
    encoder_decoder flow is the reference pattern).
    """
    val = defaults.get(key)
    if val is None:
        raise RuntimeError(
            f"ZERO FALLBACK: '{key}' missing from defaults.json - "
            f"next_token_diffusion refuses to invent a value; rebuild the "
            f".nbx with '{key}' in its runtime defaults."
        )
    return val


def speech_latent_facts(cache_path: Any, acoustic: str, where: str) -> Tuple[int, float, float]:
    """(latent width, scaling factor, bias factor) of a next-token-diffusion speech model: the acoustic tokenizer's
    `config.latent_channels`, `config.speech_scaling_factor` and `config.speech_bias_factor` (contract 2.2,
    amendment 17: the defaults' `acoustic_vae_dim` and factor copies are gone). Each refused by name when absent."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    config, site = component_config(cache_path, acoustic, where)
    return (read_fact(config, "latent_channels", kind=int, where=site),
            float(read_fact(config, "speech_scaling_factor", kind=float, where=site)),
            float(read_fact(config, "speech_bias_factor", kind=float, where=site)))


def declared_scheduler_config(cache_path: Any, where: str) -> Dict[str, Any]:
    """The scheduler class and its whole configuration as the container declares them
    (`modules/scheduler/scheduler_config.json`, contract 2.4, amendment 17): the engine writes none of its keys
    (the beta range, the solver order, the algorithm and the spacing stood here as literals)."""
    from neurobrix.core.config.container_contract import read_fact, read_member
    config = read_member(Path(str(cache_path)) / "modules" / "scheduler" / "scheduler_config.json")
    read_fact(config, "_class_name", kind=str, where=f"{where} modules/scheduler/scheduler_config.json")
    return dict(config)


def encode_nopad(tok, text: str, add_special: bool = False) -> List[int]:
    """The tokenizer's ids for `text`, unpadded, whichever encode signature it offers.

    The runtime HFTokenizer pads to model_max_length by default; the prompt is assembled piece by piece, so each
    piece must be encoded unpadded."""
    ids = None
    try:
        ids = tok.encode(text, add_special_tokens=add_special, padding=False)
    except TypeError:
        try:
            ids = tok.encode(text, add_special_tokens=add_special)
        except TypeError:
            ids = tok.encode(text)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


# encoder_decoder, both branches
def maybe_log_topk(row, step: int, engine: str, stage: str) -> None:
    """NBX_DECODE_TOPK=<jsonl>: per-step top-4 ids/values + top-2 margin
    of one logits row (numpy), `stage` = "raw" (model logits) or
    "rules" (after the vendor logit rules). Same record shape as the
    vlm flows so engine records pair by (step, stage). Default-off."""
    import os as _os
    path = _os.environ.get("NBX_DECODE_TOPK")
    if not path:
        return
    import json as _json
    import numpy as _np
    r = _np.asarray(row, dtype=_np.float64).reshape(-1)
    top = _np.argsort(-r)[:4]
    vals = [float(r[i]) for i in top]
    rec = {"engine": engine, "stage": stage, "step": int(step),
           "ids": [int(i) for i in top], "vals": [round(v, 6) for v in vals],
           "margin12": round(vals[0] - vals[1], 6)}
    with open(path, "a", encoding="utf-8") as f:
        _json.dump(rec, f)
        f.write("\n")


# The Triton dual_ar and tts_llm handlers' tensor test (an NBXTensor, or anything shaped and typed).
def _is_tensor(val) -> bool:
    """Check if val is any tensor type."""
    if _branch_door.side() == "triton" and _branch_door.module("core", "flow.shared_steps", mode="triton").is_nbx_value(val):
        return True
    return hasattr(val, "shape") and hasattr(val, "dtype")


def keep_hidden_tap(rows, resolved, lm_name, was_whole) -> None:
    """Keep this forward's hidden_tap rows for the speech leg, when the request asks for speech."""
    from neurobrix.core.flow.base import requests_speech
    if not requests_speech(resolved.get("global.mode")):
        return
    tap = resolved.get(f"{lm_name}.hidden_tap")
    if tap is None:
        raise RuntimeError(
            "ZERO FALLBACK: the LM graph exposes no hidden_tap "
            "output - rebuild the container with the speech contract (R15 "
            "registry-driven tap).")
    rows.keep(tap, was_whole)


def resolve_logits_head(flow: Dict[str, Any], stage: Dict[str, Any]) -> Optional[str]:
    """Return the head component name when logits come from a separate head stage, else None."""
    logits_source = stage.get("logits_source", "embed_weight_tied")
    if logits_source not in ("head", "lm_head"):
        return None
    audio_cfg = flow.get("audio") or {}
    gen_cfg = flow.get("generation") or {}
    head = (
        stage.get("head_component")
        or audio_cfg.get("head_component")
        or gen_cfg.get("head_component")
    )
    return head or ("lm_head" if logits_source == "lm_head" else None)


def require_logits_head(ctx: Any, logits_source: str, head_name: Optional[str]) -> str:
    """Validate and return the head component name for a 'head' or 'lm_head' logits_source."""
    resolved = head_name or ("lm_head" if logits_source == "lm_head" else None)
    if not resolved:
        raise RuntimeError(
            f"ZERO FALLBACK: logits_source is '{logits_source}' but no head_component is declared."
        )
    executors = getattr(ctx, "executors", None) or {}
    if resolved not in executors:
        raise RuntimeError(
            f"ZERO FALLBACK: logits_source is '{logits_source}' and head component "
            f"{resolved!r} is missing from executors (available: {sorted(executors)})."
        )
    return resolved


def prepare_logits_head(ctx: Any, ensure_weights_fn, decoder_stage: Dict[str, Any]) -> Optional[str]:
    """Resolve, validate, and load the head component when decoder_stage names one."""
    logits_source = decoder_stage.get("logits_source", "embed_weight_tied")
    if logits_source not in ("head", "lm_head"):
        return None
    flow = ctx.pkg.topology.get("flow", {})
    head_name = require_logits_head(ctx, logits_source, resolve_logits_head(flow, decoder_stage))
    ensure_weights_fn(head_name)
    return head_name


def unload_encoder_decoder_components(
    ctx: Any, unload_fn, release_fn, flow: Dict[str, Any],
    decoder_stage: Dict[str, Any], enc_name: str, dec_name: str,
) -> None:
    """Unload encoder, decoder, and optional head weights after a non-persistent request."""
    unload_fn(enc_name)
    unload_fn(dec_name)
    head_name = resolve_logits_head(flow, decoder_stage)
    if head_name and head_name in (getattr(ctx, "executors", None) or {}):
        unload_fn(head_name)
    release_fn(ctx.primary_device)


def head_input_name(executor: Any) -> str:
    """Return the primary input tensor name expected by a head graph executor."""
    dag = getattr(executor, "_dag", None)
    if isinstance(dag, dict):
        tids = dag.get("input_tensor_ids") or [
            t for t in (dag.get("tensors") or {}) if t.startswith("input::")
        ]
        if "input::input" in tids:
            return "input"
        if len(tids) == 1 and tids[0].startswith("input::"):
            return tids[0][len("input::"):]
    return "input"


def run_head_executor(executor: Any, last_hidden: Any) -> Any:
    """Execute a head component graph on `last_hidden` and return its logits tensor."""
    output = executor.run({head_input_name(executor): last_hidden})
    if isinstance(output, dict):
        if not output:
            raise RuntimeError("ZERO FALLBACK: head executor returned an empty output dict.")
        return next(iter(output.values()))
    return output


def inject_tied_embed_weight(ctx: Any, dec_name: str, embed_weight: Any) -> None:
    """Inject token embedding weight into decoder weights for weight-tied models when absent."""
    if embed_weight is None:
        return
    executor = (getattr(ctx, "executors", None) or {}).get(dec_name)
    weights = getattr(executor, "_weights", None)
    dag = getattr(executor, "_dag", None)
    if weights is None or not dag:
        return
    tensors = dag.get("tensors", {})
    for tied_name in ("head.weight", "model.token_embed.weight"):
        if tied_name not in weights and f"param::{tied_name}" in tensors:
            weights[tied_name] = embed_weight



def resolve_vlm_embed_scale(
    lm_tensors: Dict[str, Any],
    param_key: str,
    default_when_present: float = 1.0,
    fallback_if_missing: float = 1.0,
) -> float:
    """Read an unconsumed 0D embed_scale parameter from the LM graph record.

    Container-driven (zero model names): if `param_key` is declared in
    `lm_tensors` with empty `consumer_op_uids` (meaning the flow feeds
    `inputs_embeds` and must apply the scale itself), decode its exact
    `constant_inline` scalar; if it is already consumed inside the LM graph,
    return 1.0 so it is never applied twice.
    """
    import struct
    from neurobrix.core.runtime.stored_constants import inline_constant

    rec = lm_tensors.get(param_key)
    if not isinstance(rec, dict):
        return float(fallback_if_missing)
    if rec.get("consumer_op_uids"):
        return 1.0
    if rec.get("constant_inline") is not None:
        itemsize = {
            "bfloat16": 2, "bf16": 2,
            "float16": 2, "fp16": 2,
            "float32": 4, "fp32": 4,
            "float64": 8, "fp64": 8,
        }
        sc = inline_constant(rec, lambda dt: itemsize[dt])
        raw = bytes(sc.raw)
        dt = sc.dtype
        if dt in ("bfloat16", "bf16"):
            return float(struct.unpack("<f", b"\x00\x00" + raw)[0])
        if dt in ("float16", "fp16"):
            return float(struct.unpack("<e", raw)[0])
        if dt in ("float32", "fp32"):
            return float(struct.unpack("<f", raw)[0])
        if dt in ("float64", "fp64"):
            return float(struct.unpack("<d", raw)[0])
    return float(default_when_present)


def prepare_patch_pos_vlm_prompt_ids(
    ctx: Any,
    prompt: str,
    *,
    has_image: bool,
    image_token_id: Optional[int],
    n_soft: int,
) -> Tuple[List[int], Optional[int], int, int]:
    """Pure-Python VLM prompt tokenization, image-placeholder expansion, and contiguous-span check.

    Shared by both ``pytorch/core/flow/vlm.py`` and ``triton/flow/vlm.py``
    (zero tensor ops; one common brick in ``core/``).

    Returns ``(ids, pad_id, span_lo, span_hi)``; ``pad_id`` is the tokenizer's pad fact with an image, else None.
    """
    from pathlib import Path
    from neurobrix.core.module.tokenizer.chat_template import vlm_thinking_template_kwargs
    from neurobrix.core.module.tokenizer.contract import facts_of, image_prompt_texts, read_tokenizer_config

    tokenizer = ctx.modules.get("tokenizer")
    if tokenizer is None:
        raise RuntimeError("ZERO FALLBACK: vlm flow requires the embedded tokenizer.")
    # the pad id the image span is written with (contract 2.3, the tokenizer's fact): needed only with an image
    pad_id = facts_of(tokenizer, "vlm prompt").require("pad_token_id") if has_image else None
    if has_image:
        if image_token_id is None:
            raise RuntimeError("ZERO FALLBACK: topology.flow.vlm must declare image_token_id.")
        # the image texts are the tokenizer's facts (contract 2.3, amendment 4), each refused by name when absent
        img_tok_str, boi, eoi = image_prompt_texts(
            read_tokenizer_config(Path(ctx.pkg.cache_path) / "modules" / "tokenizer"), "vlm prompt tokenizer_config.json")
        content = f"{boi}{img_tok_str * n_soft}{eoi}{prompt}"
    else:
        content = prompt

    messages = [{"role": "user", "content": content}]
    _tk = vlm_thinking_template_kwargs(ctx, tokenizer)
    ids_raw = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **_tk)
    if hasattr(ids_raw, "input_ids"):
        ids_raw = ids_raw.input_ids
    ids = [int(x) for x in (ids_raw[0] if ids_raw and isinstance(ids_raw[0], (list, tuple)) else ids_raw)]

    span_lo, span_hi = 0, 0
    if has_image:
        pos = [i for i, tid in enumerate(ids) if tid == int(image_token_id)]
        if len(pos) != n_soft or pos != list(range(pos[0], pos[-1] + 1)):
            raise RuntimeError(
                f"ZERO FALLBACK: expected contiguous run of {n_soft} image_token_id={image_token_id}, "
                f"got {len(pos)} positions after chat templating."
            )
        span_lo, span_hi = pos[0], pos[-1] + 1
    return ids, pad_id, int(span_lo), int(span_hi)
