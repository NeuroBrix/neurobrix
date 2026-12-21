"""Triton TTS-LLM Flow - zero torch Speech Language Model TTS.

Ported from core/flow/tts_llm.py. Handles models where a backbone LLM
autoregressively generates speech tokens using external embedding tables,
positional embeddings, conditioning encoders, and output heads.

Pattern:
    ve(ref_audio) -> speaker_emb
    cond_enc(speaker_emb) -> cond_embeds
    text_emb(text_tokens) + text_pos_emb -> text_embeds
    [cond_embeds, text_embeds, speech_embeds] -> backbone(inputs_embeds) -> hidden
    speech_head(hidden[:, -1]) -> logits -> sample -> next speech token
    speech_emb(token) + speech_pos_emb(step) -> append to context

Models: Chatterbox (T3 + LlamaModel backbone)

No torch imports in hot path.
"""

import time
from neurobrix import decode_stop
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional

from neurobrix.triton.neurotax import SynonymRegistry
from nbxtensor import DType, Tensor
from nbxtensor.memory import parse_device_idx, release_flow_memory
from nbxtensor.random import draw_from_masked_logits

# The rule and its history live in core.runtime_values.
from neurobrix.core.runtime_values import max_tokens_of
from neurobrix.core.flow.base import ComponentFlowHandler   # the executor's four component callables, both branches
from neurobrix.core.flow.shared_steps import _is_tensor   # dual_ar and tts_llm, the same
from neurobrix.triton.core.flow.shared_steps import float32_host   # this branch's host read of a tensor
from neurobrix.core.flow.speech_cfm import graph_input_names, speech_codes, speech_contract
import logging
from nbxtensor import device as _nbx_device
from neurobrix.triton import census as _triton_census   # the shadow's pace and extent walk (the Triton branch's census)
_log = logging.getLogger(__name__)


# The speech leg's token table (its flow_encoder's), found by its canonical token (the neurotaxe's rule 8): the vendors
# spell it `input_embedding`, `embed_tokens`, `wte`, `shared` ...; the parser names every one `token_embed`.
# It was `"embedding" in weight_name`, which the complete vocabulary (`input_embedding` -> `token_embed`) misses.
_TOKEN_EMBED = SynonymRegistry.resolve("embed_tokens")


def _project_speech_logits_host(out, speech_head_np):
    """Narrow to the last hidden token on device before host D2H and project via speech_head_np."""
    last_h = out.narrow(1, int(out.shape[1]) - 1, 1) if isinstance(out, Tensor) else out
    return float32_host(last_h)[:, -1:, :] @ speech_head_np.T


class TritonTTSLLMEngine(ComponentFlowHandler):
    """
    Triton-mode TTS Speech LM: conditioning + text/speech embeddings
    -> backbone -> speech tokens -> the speech leg's token2wav.

    topology.flow:
        type: tts_llm
        direction: tts
        stages:
          - component: ve
            execution: forward
            role: speaker_embedding
          - component: t3_cfg
            execution: autoregressive
            role: speech_lm
            auxiliary_weights: {text_emb, speech_emb, speech_head, ...}
        speech: {components: {flow_encoder, flow_decoder, vocoder}, speaker_constants, default_speaker, vocoder: {...}}
    """

    def _compute_dtype(self) -> DType:
        """The Prism-resolved compute dtype (the Triton branch's resolver), as the library's DType."""
        from neurobrix.triton.dtype import resolve_compute_dtype
        return DType[resolve_compute_dtype(self.ctx)]

    def _get_component_output(self, comp_name: str):
        """A component's primary output (the speech leg's component plumbing reads it through its engine)."""
        return _get_component_output(self.ctx, comp_name)

    def _run_voice_encoder(self, ve_stage, device_idx: int):
        """Run optional voice encoder on `global.ref_audio` or `--reference-audio`."""
        from neurobrix.core.flow.audio_utils import reference_audio_path
        from neurobrix.core.flow.speech_cfm import reference_audio_encoder_slots
        from neurobrix.core.flow.speech_ref_dsp import extract_graph_audio_inputs, l2_mean_partials_np, resolve_encoder_dsp
        resolved = self.ctx.variable_resolver.resolved
        ref_path = reference_audio_path(resolved)
        sp_cfg = speech_contract(self.ctx) or {}
        if ref_path is not None:
            reference_audio_encoder_slots(sp_cfg.get("components") or {}, self.ctx.executors)
        if ve_stage is None or ve_stage["component"] not in self.ctx.executors:
            return None
        comp_name = ve_stage["component"]
        ref_audio = resolved.get("global.ref_audio")
        if not ((ref_audio is not None and _is_tensor(ref_audio)) or ref_path is not None):
            _log.debug(f"   [{comp_name}] Skipped (no reference audio)")
            return None
        _log.debug(f"   [{comp_name}] Running voice encoder...")
        start = time.perf_counter()
        self._ensure_weights_loaded(comp_name)
        ve_exec = self.ctx.executors[comp_name]
        ve_dsp = resolve_encoder_dsp(sp_cfg, "voice_encoder_dsp")
        ve_inputs: Dict[str, Any] = {}
        if ref_audio is not None and _is_tensor(ref_audio):
            in_names = graph_input_names(ve_exec)
            in_key = in_names[0] if in_names else "mels"
            ve_inputs[in_key] = ref_audio
        else:
            for k, arr_np, dt_str in extract_graph_audio_inputs(ref_path, getattr(ve_exec, "_dag", None), ve_dsp):
                dt = getattr(DType, dt_str, DType.float32)
                ve_inputs[k] = Tensor.from_numpy(arr_np, device=device_idx).to(dt)
        raw_out = ve_exec.run(ve_inputs)
        speaker_emb = (
            next(iter(raw_out.values())) if isinstance(raw_out, dict)
            else (raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out)
        )
        if speaker_emb is not None and str(ve_dsp.get("type") or "").lower() == "ve_linear_mel":
            mean_np = l2_mean_partials_np(float32_host(speaker_emb))
            speaker_emb = Tensor.from_numpy(mean_np, device=device_idx)
        _log.debug(f"   [{comp_name}] Done in {(time.perf_counter() - start) * 1000:.0f}ms")
        if not self.ctx.persistent_mode:
            self._unload_component_weights(comp_name)
            release_flow_memory(self.ctx.primary_device)
        return speaker_emb

    def execute(self) -> Dict[str, Any]:
        """Execute TTS-LLM pipeline."""
        flow = self.ctx.pkg.topology.get("flow", {})
        audio_config = flow.get("audio", {}) or flow
        stages = audio_config.get("stages", [])
        defaults = self.ctx.pkg.defaults
        device_idx = parse_device_idx(self.ctx.primary_device)
        _nbx_device.select(device_idx)

        speech_contract(self.ctx)   # the token2wav leg the speech LM's ids are spoken by, refused before any decode
        # The request's one seed (its --seed, else the container's): the speech LM's sampler and the leg's noise.
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor
        seed = RuntimeExecutor.run_seed(self.ctx.variable_resolver.resolved, defaults)
        if seed is None:
            raise RuntimeError("ZERO FALLBACK: no RNG seed - the build must emit generation.seed into defaults.json; "
                               "re-import a current build or pass --seed.")
        seed = int(seed)
        ve_stage, lm_stage = tts_llm_stages(stages)

        if lm_stage is None:
            raise RuntimeError("ZERO FALLBACK: tts_llm flow requires a stage with execution=autoregressive.")

        # -- Step 1: Tokenize text input --
        prompt = self.ctx.variable_resolver.resolved.get("global.prompt")
        if prompt is None:
            raise RuntimeError("ZERO FALLBACK: TTS model requires global.prompt.")

        tokenizer = self.ctx.modules.get("tokenizer")
        if tokenizer is None:
            raise RuntimeError("ZERO FALLBACK: TTS model requires tokenizer module.")

        # Text tokenization - data-driven, scoped via the generation config.
        # Mirror of core/flow/tts_llm.py (R30): models whose config declares
        # start_text_token/stop_text_token (chatterbox's t3) reproduce the
        # vendor EnTokenizer.text_to_tokens contract - substitute a space
        # marker so spaces survive BPE, then wrap the text with sot/eot. Models
        # without those keys keep the plain encode path. Without this the t3
        # backbone is fed a different (shorter) text prefix than the oracle.
        ids = tts_llm_text_ids(tokenizer, prompt, defaults)
        input_ids_np = np.array([ids], dtype=np.int64)
        input_ids = Tensor.from_numpy(input_ids_np)

        self.ctx.variable_resolver.resolved["global.input_ids"] = input_ids
        self.ctx.variable_resolver.resolved["input_ids"] = input_ids
        _log.debug(f"   [Tokenizer] '{prompt[:50]}...' -> {len(ids)} tokens")

        # -- Step 2: Voice encoder (speaker embedding) --
        speaker_emb = self._run_voice_encoder(ve_stage, device_idx)

        # -- Step 3: Autoregressive speech token generation --
        lm_name = lm_stage["component"]
        aux_weights_config = lm_stage.get("auxiliary_weights", {})

        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        # CLI sampling overrides (global.*) take precedence over embedded defaults
        # (R30 mirror of core / dual_ar) - --temperature 0 ⇒ deterministic greedy.
        _ov = self.ctx.variable_resolver.resolved
        max_tokens = decode_bound(max_tokens_of(_ov, defaults))
        temperature = _ov.get("global.temperature", defaults.get("temperature", 0.8))
        # contract 2.7.5 (amendment 4): the T3 speech vocabulary's own start and stop ids, facts of the T3 model and
        # not of its text tokenizer; each refused by name when absent
        from neurobrix.core.config.container_contract import read_fact
        eos_token_id = read_fact(defaults, "speech_stop_token_id", where="tts_llm runtime/defaults.json", kind=int)
        bos_token_id = read_fact(defaults, "speech_start_token_id", where="tts_llm runtime/defaults.json", kind=int)
        top_p = _ov.get("global.top_p", defaults.get("top_p", 0.95))
        min_p = _ov.get("global.min_p", defaults.get("min_p", 0.05))
        repetition_penalty = _ov.get("global.repetition_penalty", defaults.get("repetition_penalty", 1.2))


        _log.debug(f"   [{lm_name}] Loading weights...")
        self._ensure_weights_loaded(lm_name)

        # Load auxiliary weights
        aux_weights = _load_auxiliary_weights(self.ctx, lm_name, aux_weights_config)

        text_emb_w = aux_weights.get("text_emb")
        speech_emb_w = aux_weights.get("speech_emb")
        text_pos_emb_w = aux_weights.get("text_pos_emb")
        speech_pos_emb_w = aux_weights.get("speech_pos_emb")
        speech_head_w = aux_weights.get("speech_head")

        if speech_emb_w is None:
            raise RuntimeError(f"ZERO FALLBACK: speech_emb weight not found in {lm_name}.")
        if speech_head_w is None:
            raise RuntimeError(f"ZERO FALLBACK: speech_head weight not found in {lm_name}.")
        if text_emb_w is None:
            raise RuntimeError(f"ZERO FALLBACK: text_emb weight not found in {lm_name}.")

        # Convert aux weights to numpy for embedding lookups
        text_emb_np = float32_host(text_emb_w).astype(np.float32)
        speech_emb_np = float32_host(speech_emb_w).astype(np.float32)
        text_pos_emb_np = float32_host(text_pos_emb_w).astype(np.float32) if text_pos_emb_w is not None else None
        speech_pos_emb_np = float32_host(speech_pos_emb_w).astype(np.float32) if speech_pos_emb_w is not None else None
        speech_head_np = float32_host(speech_head_w).astype(np.float32)

        # -- CFG detection (DATA-DRIVEN, R30 mirror of core via the centralized
        #    engine). The t3_cfg backbone is built batch=1, so CFG runs
        #    SEQUENTIALLY: two batch=1 forwards (cond / text-zeroed uncond) per
        #    step, then the pure CFG formula. Models with no guidance_scale ->
        #    disabled (cond-only path unchanged, R23-safe). --
        from neurobrix.triton.cfg.engine import TritonCFGEngine
        do_cfg = False
        guidance_scale = 1.0
        try:
            _cfg_engine = TritonCFGEngine.from_topology(
                self.ctx, self._execute_component, lambda _c, _o: _o)
            do_cfg = _cfg_engine.is_enabled
            guidance_scale = _cfg_engine.guidance_scale
        except KeyError:
            do_cfg = False  # no guidance_scale in cascade -> cond-only
        guidance_formula = None
        if do_cfg:
            _log.debug(f"   [{lm_name}] CFG enabled via TritonCFGEngine "
                       f"(guidance_scale={guidance_scale}, sequential)")
            # contract 2.2 (amendment 5): the T3's own combination (chatterbox: cond + cfg * (cond - uncond))
            from neurobrix.core.cfg_steps import cfg_formula_of
            guidance_formula = cfg_formula_of(self.ctx.pkg.cache_path, lm_name)

        # -- Build conditioning embeddings (DATA-DRIVEN: run the built cond_enc
        #    GRAPH, NOT a hand-rolled perceiver). R30 mirror of core
        #    _build_conditioning: cond_enc = spkr_enc + Perceiver resampler +
        #    emotion_adv_fc -> cat -> [1, 34, 1024]. Inputs from the embedded
        #    default-voice conditioning. --
        cond_embeds_np = self._build_conditioning_via_graph(
            speech_emb_np, speech_pos_emb_np, speaker_emb)
        _log.debug(f"   [{lm_name}] Conditioning: {cond_embeds_np.shape}")

        # -- Build text embeddings (+ CFG uncond = zero TOKEN embedding + learned
        #    POSITION; vendor order text_emb[1].zero_() THEN += text_pos, so the
        #    uncond text is position-only, not all-zeros). --
        text_tok_np = text_emb_np[ids][np.newaxis, :, :]  # [1, seq, dim]
        uncond_text_np = np.zeros_like(text_tok_np)
        if text_pos_emb_np is not None:
            pos_ids = np.arange(len(ids))
            text_pos = text_pos_emb_np[pos_ids][np.newaxis, :, :]  # [1, seq, dim]
            text_embeds_np = text_tok_np + text_pos
            uncond_text_np = uncond_text_np + text_pos  # zero-token + position
        else:
            text_embeds_np = text_tok_np

        _log.debug(f"   [{lm_name}] Text embeds: {text_embeds_np.shape}")

        # -- Initial speech token (BOS) --
        bos_embed_np = speech_emb_np[bos_token_id:bos_token_id + 1]  # [1, dim]
        bos_embed_np = bos_embed_np[np.newaxis, :, :]  # [1, 1, dim]
        if speech_pos_emb_np is not None:
            bos_pos = speech_pos_emb_np[0:1]  # [1, dim]
            bos_embed_np = bos_embed_np + bos_pos[np.newaxis, :, :]

        # -- Build initial context: [cond, text, bos_speech] (+ uncond) --
        context_np = np.concatenate(
            [cond_embeds_np, text_embeds_np, bos_embed_np], axis=1)
        uncond_context_np = None
        if do_cfg:
            uncond_context_np = np.concatenate(
                [cond_embeds_np, uncond_text_np, bos_embed_np], axis=1)
        cond_len = cond_embeds_np.shape[1]
        text_len = text_embeds_np.shape[1]

        _log.debug(f"   [{lm_name}] Initial context: {context_np.shape} "
                   f"(cond={cond_len}, text={text_len}, speech=1)")
        _log.debug(f"   [{lm_name}] Generating speech tokens (max={max_tokens})...")
        start = time.perf_counter()

        # Deterministic sampler on the request's one seed (the leg's too) - PER-MODE
        # reproducibility (not cross-mode token identity: per-engine logits differ at
        # fp16, so `choice` flips boundary tokens). A seed sweep is a --seed sweep.
        rng = np.random.RandomState(seed)

        # The speech LM decodes on its KV cache (triton/flow/decoder_cache): one sequence per
        # context, the CFG uncond context a second BRANCH of the same cache (Prism prices both,
        # lm_facts.decode_sequences). NBX_KV_RECOMPUTE=1 keeps the whole-context oracle.
        from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache
        _kv = open_decoder_cache(self.ctx, lm_name, max_tokens)
        _cond_steps = DecodeSteps(_kv, _kv.branch_state() if _kv is not None else None)
        _uncond_steps = DecodeSteps(_kv, _kv.new_branch() if _kv is not None else None)

        seq_len, last_embed_np = int(context_np.shape[1]), context_np[:, -1:, :]

        def _t3_logits(ctx_or_last_np, cur_seq_len, steps=_cond_steps):
            """One batch=1 backbone forward + speech_head -> [1,1,vocab]: the whole context at the
            prefill, the one new speech token at its absolute position afterwards."""
            feed_np = steps.feed(ctx_or_last_np, ctx_or_last_np[:, -1:])
            position_ids_np = np.arange(cur_seq_len - feed_np.shape[1], cur_seq_len, dtype=np.int64)[np.newaxis, :]
            context_nbx = Tensor.from_numpy(np.ascontiguousarray(feed_np).astype(np.float32))
            position_ids_nbx = Tensor.from_numpy(position_ids_np)
            self.ctx.variable_resolver.resolved["global.inputs_embeds"] = context_nbx
            self.ctx.variable_resolver.resolved["inputs_embeds"] = context_nbx
            self.ctx.variable_resolver.resolved["global.position_ids"] = position_ids_nbx
            self.ctx.variable_resolver.resolved["position_ids"] = position_ids_nbx
            steps.before_run()
            self._execute_component(lm_name, "forward", None)
            steps.after_run()
            out = _get_component_output(self.ctx, lm_name)
            if out is None:
                return None
            return _project_speech_logits_host(out, speech_head_np)

        generated_ids: list = []

        # Diagnostic component-isolation hook (gated, default-off): force a fixed
        # speech-token sequence (skip decode) so the token2wav leg can be diffed
        # across engines on IDENTICAL tokens. Mirror of core (R30). Same class as
        # NBX_DUMP_TIDS.
        import os as _os_fsi
        _force_ids = _os_fsi.environ.get("NBX_FORCE_SPEECH_IDS")
        _t3dump = _os_fsi.environ.get("NBX_DUMP_T3_LOGITS")  # teacher-forcing dump
        _forced_seq = None
        if _force_ids:
            import json as _j_fsi
            _forced_seq = [int(t) for t in _j_fsi.load(open(_force_ids, encoding="utf-8"))]
            if _t3dump:
                generated_ids = []  # filled by the teacher-forcing loop below
                _log.debug(f"   [{lm_name}] TEACHER-FORCING {len(_forced_seq)} tokens; "
                           f"dumping t3 logits -> {_t3dump}")
            else:
                generated_ids = list(_forced_seq)
                _log.debug(f"   [{lm_name}] FORCED {len(generated_ids)} speech tokens "
                           f"from {_force_ids} (decode skipped)")

        _teacher = bool(_force_ids and _t3dump)
        _nsteps = len(_forced_seq) if _teacher else (0 if _force_ids else max_tokens)
        for step in range(_nsteps):
            # Conditional (and, under CFG, unconditional) forward(s) -> logits.
            cond_logits_np = _t3_logits(last_embed_np if _cond_steps.one_token else context_np, seq_len)
            if cond_logits_np is not None:
                from neurobrix.triton.flow.decode_topk import log_topk
                log_topk(cond_logits_np, step)
            if cond_logits_np is None:
                break
            uncond_logits_np = None
            logits_np = cond_logits_np
            if do_cfg:
                uncond_logits_np = _t3_logits(last_embed_np if _uncond_steps.one_token else uncond_context_np, seq_len, _uncond_steps)
                if uncond_logits_np is None:
                    break
                # The declared CFG formula (cond=context, uncond=text-zeroed context).
                logits_np = TritonCFGEngine.apply_guidance(cond_logits_np, uncond_logits_np, guidance_scale,
                                                           guidance_formula)

            if _teacher:
                # Teacher-forcing: dump logits, advance along the forced token path
                # (NOT the sampled one) so all modes see the identical context.
                _dump_t3_logits_np(_t3dump, step, cond_logits_np,
                                   uncond_logits_np, logits_np)
                next_token = _forced_seq[step]
            else:
                from neurobrix.kernels import census as _census
                # a census shadow has no values: the draw is token 0 (a softmax over its logits drew NaN, 2026-09-22)
                next_token = 0 if _census.active() else draw_from_masked_logits(
                    logits_np[0, 0, :].astype(np.float64), temperature, top_p=top_p, min_p=min_p,
                    seen_ids=generated_ids, repetition_penalty=repetition_penalty, rng=rng)
            generated_ids.append(next_token)

            if next_token == eos_token_id and not _teacher:
                break
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            if not _teacher and decode_stop.requested(len(generated_ids)):
                break

            # Embed new speech token for next step
            token_embed = speech_emb_np[next_token:next_token + 1][np.newaxis, :, :]
            if speech_pos_emb_np is not None:
                pos_idx = min(step + 1, speech_pos_emb_np.shape[0] - 1)
                pos_emb = speech_pos_emb_np[pos_idx:pos_idx + 1]  # [1, dim]
                token_embed = token_embed + pos_emb[np.newaxis, :, :]

            # A census shadow walks the context by bucket classes, not by tokens: the
            # positions up to the current bucket's top produce the keys this step produced,
            # so they are appended at once (triton/census.py::pace; 0 outside the shadow).
            _skip = min(_triton_census.pace(seq_len), max(0, _nsteps - len(generated_ids)))
            if _skip:
                token_embed = np.repeat(token_embed, 1 + _skip, axis=1)
                generated_ids.extend([next_token] * _skip)
            seq_len += int(token_embed.shape[1])
            last_embed_np = token_embed[:, -1:, :]
            if _kv is None:
                context_np = np.concatenate([context_np, token_embed], axis=1)
                if do_cfg:
                    uncond_context_np = np.concatenate([uncond_context_np, token_embed], axis=1)
            if _skip and len(generated_ids) >= _nsteps:
                break

        elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} speech tokens in {elapsed:.0f}ms")

        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        # -- Step 4: the speech leg's token2wav (speech tokens -> audio) --
        self._speak(generated_ids, ids, seed, max_tokens)

        return self.ctx.variable_resolver.resolve_all()

    def _speak(self, generated_ids: List[int], text_ids: List[int], seed: int, max_tokens: int) -> None:
        """The speech LM's ids the speech leg's encoder embeds (its start/stop ids dropped), bound as
        `global.generated_token_ids`, spoken by the leg's token2wav section (topology.flow.speech) under the request's
        `seed`, which binds `global.output_audio` for the output dispatch. A census shadow meets every key class of the
        codes' extent (a value it does not have) up to the request's token bound."""
        import os as _os_fsi
        from neurobrix.kernels import census as _census
        from neurobrix.triton.flow.speech_cfm import SpeechCFMLeg
        resolved, defaults = self.ctx.variable_resolver.resolved, self.ctx.pkg.defaults
        speech_ids = speech_codes(generated_ids, defaults, self.ctx, _TOKEN_EMBED)
        if len(speech_ids) < len(generated_ids):
            _log.debug(f"   [tts_llm] Filtered {len(generated_ids) - len(speech_ids)} special tokens")
        if _os_fsi.environ.get("NBX_DUMP_SPEECH_IDS"):
            import json as _jd_si
            with open(_os_fsi.environ["NBX_DUMP_SPEECH_IDS"], "w", encoding="utf-8") as _f_si:
                _jd_si.dump([int(t) for t in speech_ids], _f_si)
            _log.debug(f"   [tts_llm] Dumped {len(speech_ids)} speech ids -> {_os_fsi.environ['NBX_DUMP_SPEECH_IDS']}")
        resolved["global.generated_token_ids"] = speech_ids
        leg = SpeechCFMLeg(self)
        dev, dtype = parse_device_idx(self.ctx.primary_device), self._compute_dtype()

        def _token2wav(codes):
            return leg.token2wav(codes, seed, dev, dtype, text_ids)
        if _census.walks_extents():
            _triton_census.walk_extent(1, max_tokens, lambda n: _token2wav(_census.extent_ids(speech_ids, n)),
                                       name="speech leg codes")
        else:
            _token2wav(speech_ids)
        if not self.ctx.persistent_mode:
            for comp in speech_contract(self.ctx)["components"].values():
                self._unload_component_weights(comp)
            release_flow_memory(self.ctx.primary_device)

    def _resolve_cond_prompt_tokens_np(self, conds: Dict[str, np.ndarray]) -> np.ndarray:
        from neurobrix.core.flow.audio_utils import reference_audio_path
        from neurobrix.core.flow.speech_cfm import reference_audio_encoder_slots
        from neurobrix.core.flow.speech_ref_dsp import extract_graph_audio_inputs, resolve_encoder_dsp
        resolved = self.ctx.variable_resolver.resolved
        ref_path = reference_audio_path(resolved)
        sp_cfg = speech_contract(self.ctx) or {}
        st_dsp = resolve_encoder_dsp(sp_cfg, "speech_tokenizer_dsp")
        plen = st_dsp.get("t3_cond_prompt_len")
        if ref_path is not None and plen is not None and int(plen) > 0:
            st_comp = reference_audio_encoder_slots(sp_cfg.get("components") or {}, self.ctx.executors)["speech_tokenizer"]
            self._ensure_weights_loaded(st_comp)
            st_exec = self.ctx.executors[st_comp]
            dev = "cpu" if str(self.ctx.primary_device).lower() == "cpu" else parse_device_idx(self.ctx.primary_device)
            st_inputs: Dict[str, Any] = {}
            for k, arr_np, dt_str in extract_graph_audio_inputs(ref_path, getattr(st_exec, "_dag", None), st_dsp):
                dt = getattr(DType, dt_str, DType.float32)
                st_inputs[k] = Tensor.from_numpy(arr_np, device=dev).to(dt)
            raw_toks = st_exec.run(st_inputs)
            toks = (
                next(iter(raw_toks.values())) if isinstance(raw_toks, dict)
                else (raw_toks[0] if isinstance(raw_toks, (tuple, list)) else raw_toks)
            )
            arr = np.asarray(toks.numpy(), dtype=np.int64)
            if arr.ndim == 1:
                arr = arr[None, :]
            resolved["_ref_speech_tokenizer_tokens"] = (ref_path, np.ascontiguousarray(arr))
            if not self.ctx.persistent_mode:
                self._unload_component_weights(st_comp)
                release_flow_memory(self.ctx.primary_device)
            return np.ascontiguousarray(arr[:, : int(plen)])
        return conds["t3.cond_prompt_speech_tokens"].astype(np.int64)

    def _build_conditioning_via_graph(
        self, speech_emb_np: np.ndarray,
        speech_pos_emb_np: Optional[np.ndarray], speaker_emb,
    ) -> np.ndarray:
        """Build conditioning by running the built cond_enc GRAPH (zero torch).

        R30 mirror of core _build_conditioning: cond_enc is the data-driven
        T3CondEnc graph (spkr_enc + Perceiver resampler + emotion_adv_fc ->
        cat -> [1, 34, 1024]). Inputs come from the embedded default-voice
        conditioning, with cond_prompt_speech_tokens embedded via speech_emb +
        learned speech positions BEFORE T3CondEnc (vendor prepare_conditioning,
        is_gpt=False - omitting it flattens the t3 distribution). ZERO FALLBACK:
        no hand-rolled perceiver, no zero-conditioning path.
        """
        cond_name = COND_ENCODER
        cond_executor = self.ctx.executors.get(cond_name)
        if cond_executor is None:
            raise RuntimeError(
                "ZERO FALLBACK: tts_llm conditioning requires a "
                "'cond_enc' component in the container. Re-import a container built with cond_enc.")
        conds = _load_default_conditioning_np(self.ctx)
        if conds is None:
            raise RuntimeError(
                "ZERO FALLBACK: missing runtime/default_conditioning.safetensors "
                "(default-voice inputs for cond_enc).")

        cond_tokens_np = self._resolve_cond_prompt_tokens_np(conds)
        # Embedding lookup of cond_tokens via speech_emb + learned speech pos.
        cond_emb_np = speech_emb_np[cond_tokens_np[0]][np.newaxis, :, :]  # [1,L,dim]
        if speech_pos_emb_np is not None:
            _L = cond_tokens_np.shape[1]
            _pos = np.minimum(np.arange(_L), speech_pos_emb_np.shape[0] - 1)
            cond_emb_np = cond_emb_np + speech_pos_emb_np[_pos][np.newaxis, :, :]

        # Live reference speaker_emb overrides the default voice when present.
        if speaker_emb is not None:
            spk_np = float32_host(speaker_emb).astype(np.float32).reshape(1, -1)
        else:
            spk_np = conds["t3.speaker_emb"].astype(np.float32)

        comp_input_values = {
            "speaker_emb": Tensor.from_numpy(np.ascontiguousarray(spk_np)),
            "cond_prompt_speech_emb": Tensor.from_numpy(
                np.ascontiguousarray(cond_emb_np.astype(np.float32))),
            "emotion_adv": Tensor.from_numpy(
                np.ascontiguousarray(conds["t3.emotion_adv"].astype(np.float32))),
            "cond_prompt_speech_tokens": Tensor.from_numpy(
                np.ascontiguousarray(cond_tokens_np)),
        }
        comp_inputs = {n: comp_input_values[n]
                       for n in graph_input_names(cond_executor)
                       if n in comp_input_values}

        self._ensure_weights_loaded(cond_name)
        output = cond_executor.run(comp_inputs)
        cond_emb = next(iter(output.values())) if isinstance(output, dict) else output
        cond_out_np = float32_host(cond_emb).astype(np.float32)
        if not self.ctx.persistent_mode:
            self._unload_component_weights(cond_name)
            release_flow_memory(self.ctx.primary_device)
        return cond_out_np


# -----------------------------------------------------------------
# Module-level helpers (zero torch)
# -----------------------------------------------------------------

# The conditioning encoder component the flow runs (T3CondEnc, built as its own graph).
COND_ENCODER = "cond_enc"


def tts_llm_stages(stages):
    """(speaker-embedding, speech-LM) stages of a tts_llm flow, by role and execution - the ONE reading the flow
    and the census share (either may be None): the speaker embedding is its role, else the first forward stage
    before the speech LM. The audio is the speech leg's (topology.flow.speech), no stage."""
    ve_stage = None
    lm_stage = None
    for s in stages:
        role = s.get("role", s.get("execution", ""))
        if role == "speaker_embedding" or (s.get("execution") == "forward" and ve_stage is None and lm_stage is None):
            ve_stage = s
        if s.get("execution") == "autoregressive" or role == "speech_lm":
            lm_stage = s
    return ve_stage, lm_stage


def tts_llm_text_ids(tokenizer, prompt: str, defaults) -> List[int]:
    """The text token ids the speech LM is fed - the ONE function the flow and the census share.
    Models whose config declares start_text_token/stop_text_token (chatterbox's t3) reproduce the
    vendor EnTokenizer.text_to_tokens contract (spaces substituted by the marker so they survive
    BPE, the text wrapped with sot/eot); the others keep the plain encode path."""
    def _norm_ids(_x):
        # Tokenizer may return list / np / torch - flatten to a python list
        # of ints with NO torch import (tolist() returns plain python).
        if hasattr(_x, "tolist"):
            _x = _x.tolist()
        if not isinstance(_x, list):
            _x = list(_x)
        if _x and isinstance(_x[0], (list, tuple)):
            _x = list(_x[0])
        return [int(t) for t in _x]

    sot = defaults.get("start_text_token")
    eot = defaults.get("stop_text_token")
    space_marker = defaults.get("text_space_marker")
    if sot is not None and eot is not None:
        _txt = prompt.replace(" ", space_marker) if space_marker else prompt
        _ids = _norm_ids(tokenizer.encode(
            _txt, padding=False, add_special_tokens=False))
        ids = [int(sot)] + _ids + [int(eot)]
    else:
        ids = _norm_ids(tokenizer.encode(
            prompt, padding=False, add_special_tokens=True))
    return ids


def _load_default_conditioning_np(ctx) -> Optional[Dict[str, np.ndarray]]:
    """Load the embedded default-voice conditioning as numpy (zero torch).

    runtime/default_conditioning.safetensors holds the speech LM's
    conditioning: t3.{speaker_emb, cond_prompt_speech_tokens, emotion_adv} for
    cond_enc (the token2wav reference is the speech leg's speaker constants).
    Loaded via safetensors.numpy (NOT safetensors.torch) to stay torch-free.
    Cached on ctx. Returns None if the build has no default voice.
    """
    if hasattr(ctx, "_default_conditioning_np_cache"):
        return ctx._default_conditioning_np_cache
    from safetensors.numpy import load_file
    path = Path(ctx.pkg.cache_path) / "runtime" / "default_conditioning.safetensors"
    conds = load_file(str(path)) if path.exists() else None
    ctx._default_conditioning_np_cache = conds
    return conds


def _get_component_output(ctx, comp_name):
    """Get component output from variable resolver."""
    resolved = ctx.variable_resolver.resolved
    for key in [f"{comp_name}.output_0", f"{comp_name}.last_hidden_state",
                f"{comp_name}.output", f"{comp_name}.hidden_states"]:
        if key in resolved and _is_tensor(resolved[key]):
            return resolved[key]
    return None


def _load_auxiliary_weights(ctx, comp_name: str, aux_config: Dict) -> Dict:
    """Load auxiliary weights from a component's weight store."""
    result = {}
    executor = ctx.executors.get(comp_name)
    if executor is None:
        return result
    weights = getattr(executor, '_weights', {})

    for aux_name, weight_key in aux_config.items():
        if weight_key in weights:
            result[aux_name] = weights[weight_key]
            continue
        for wk, wv in weights.items():
            if wk.endswith(weight_key) or wk == weight_key:
                result[aux_name] = wv
                break

    loaded = list(result.keys())
    missing = [k for k in aux_config if k not in result]
    if loaded:
        _log.debug(f"   [{comp_name}] Auxiliary weights loaded: {len(loaded)}/{len(aux_config)}")
    if missing:
        _log.warning(f"   [{comp_name}] Auxiliary weights missing: {missing}")
    return result


def _dump_t3_logits_np(path, step, cond, uncond, comb) -> None:
    """Teacher-forcing diagnostic (numpy mirror of core _dump_t3_logits): per-step
    cond/uncond/CFG-combined logit stats so the free-running backbone can be
    op-diffed across engines on an identical forced token path."""
    import json as _j

    def _st(a):
        if a is None:
            return None
        f = np.asarray(a).reshape(-1).astype(np.float64)
        return {"l2": float((f * f).sum() ** 0.5),
                "head": [round(float(x), 5) for x in f[:8]],
                "argmax": int(f.argmax())}
    with open(path, "a", encoding="utf-8") as _fh:
        _j.dump({"step": step, "cond": _st(cond),
                 "uncond": _st(uncond), "comb": _st(comb)}, _fh)
        _fh.write("\n")
