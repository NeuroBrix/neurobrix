"""
TTS-LLM Flow — Speech Language Model TTS

Handles models where a backbone LLM autoregressively generates speech tokens
using external embedding tables, positional embeddings, conditioning encoders,
and output heads. The backbone graph only sees inputs_embeds.

Pattern:
    ve(ref_audio) → speaker_emb
    cond_enc(speaker_emb) → cond_embeds
    text_emb(text_tokens) + text_pos_emb → text_embeds
    [cond_embeds, text_embeds, speech_embeds] → backbone(inputs_embeds) → hidden
    speech_head(hidden[:, -1]) → logits → sample → next speech token
    speech_emb(token) + speech_pos_emb(step) → append to context

Models: Chatterbox (T3 + LlamaModel backbone)

ZERO SEMANTIC: No knowledge of specific models.
ZERO HARDCODE: All parameters from NBX container.
"""
from neurobrix.pytorch.neurotax import SynonymRegistry
from neurobrix.core.memory.manager import release_flow_memory
import time
from neurobrix import decode_stop
import numpy as np
import torch
from pathlib import Path
from typing import Any, Dict, List, Optional
from neurobrix.pytorch.seeded_draw import draw_from_masked_logits   # PyTorch twin of the seeded draw frontier (R30/R34)
from neurobrix.core.flow.base import ComponentFlowHandler, register_flow
from neurobrix.pytorch.core.flow.table_gather import gather_rows
from neurobrix.core.runtime_values import max_tokens_of
from neurobrix.core.flow.shared_steps import effective_sampling as _effective_sampling   # both branches read the sampling alike
from neurobrix.core.flow.tts_llm import TTS_LLM_SEED, log  # this file's pure names: one object, shared state


# The vocoder's token table, found by its canonical token (the neurotaxe's rule 8): the vendors spell it
# `input_embedding`, `embed_tokens`, `wte`, `shared` ...; the parser names every one `token_embed`.
# It was `"embedding" in weight_name`, which the complete vocabulary (`input_embedding` -> `token_embed`) misses.
_TOKEN_EMBED = SynonymRegistry.resolve("embed_tokens")


def _dump_t3_logits(path: str, step: int, cond, uncond, comb) -> None:
    """Teacher-forcing diagnostic: dump per-step t3 logit stats (l2, head, argmax)
    for cond / uncond / CFG-combined, so the free-running backbone can be
    op-diffed across engines on an IDENTICAL forced token path. cond/uncond
    separated to localise CFG-path drift. torch tensors here (core engine)."""
    import json as _j

    def _st(t):
        if t is None:
            return None
        f = t.detach().float().reshape(-1)
        return {"l2": float(torch.linalg.vector_norm(f).item()),
                "head": [round(float(x), 5) for x in f[:8].cpu().tolist()],
                "argmax": int(f.argmax().item())}
    with open(path, "a", encoding="utf-8") as _fh:
        _j.dump({"step": step, "cond": _st(cond),
                 "uncond": _st(uncond), "comb": _st(comb)}, _fh)
        _fh.write("\n")


@register_flow("tts_llm")
class TTSLLMEngine(ComponentFlowHandler):
    """
    TTS Speech LM: conditioning + text/speech embeddings → backbone → speech tokens → vocoder.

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
          - component: s3gen
            execution: forward
            role: vocoder
    """

    @staticmethod
    def _resolve_tts_stages(stages: List[Dict[str, Any]]):
        """Separate tts_llm stages into `(ve_stage, lm_stage, vocoder_stage)`."""
        ve_stage, lm_stage, vocoder_stage = None, None, None
        for s in stages:
            role = s.get("role", s.get("execution", ""))
            if role == "speaker_embedding" or (s.get("execution") == "forward" and ve_stage is None and role != "vocoder" and vocoder_stage is None):
                ve_stage = s
            if s.get("execution") == "autoregressive" or role == "speech_lm":
                lm_stage = s
            if role == "vocoder" or (s.get("execution") == "forward" and lm_stage is not None):
                vocoder_stage = s
        if lm_stage is None:
            raise RuntimeError("ZERO FALLBACK: tts_llm flow requires a stage with execution=autoregressive.")
        return ve_stage, lm_stage, vocoder_stage

    def _tokenize_tts_prompt(self, defaults: Dict[str, Any], device) -> torch.Tensor:
        """Tokenize `global.prompt` using sot/eot wrapping when declared, else standard encode."""
        prompt = self.ctx.variable_resolver.resolved.get("global.prompt")
        if prompt is None:
            raise RuntimeError("ZERO FALLBACK: TTS model requires global.prompt.")
        tokenizer = self.ctx.modules.get("tokenizer")
        if tokenizer is None:
            raise RuntimeError("ZERO FALLBACK: TTS model requires tokenizer module.")
        # Text tokenization — data-driven, scoped via the generation config.
        # Models whose config declares start_text_token/stop_text_token (chatterbox's
        # t3) reproduce the vendor's EnTokenizer.text_to_tokens + generate() contract:
        # substitute a space marker so spaces survive BPE, then wrap the text with the
        # sot/eot markers. Models without those keys (OpenAudio, ...) keep the standard
        # encode path untouched — the wrap is NEVER applied unconditionally.
        sot, eot, space_marker = defaults.get("start_text_token"), defaults.get("stop_text_token"), defaults.get("text_space_marker")
        if sot is not None and eot is not None:
            txt = prompt.replace(" ", space_marker) if space_marker else prompt
            ids = tokenizer.encode(txt, padding=False, add_special_tokens=False)
            if isinstance(ids, torch.Tensor):
                ids = ids.flatten().tolist()
            elif ids and isinstance(ids[0], (list, tuple)):
                ids = list(ids[0])
            input_ids = torch.tensor([[int(sot)] + [int(t) for t in ids] + [int(eot)]], dtype=torch.long, device=device)
        else:
            ids = tokenizer.encode(prompt, padding=False, add_special_tokens=True)
            if isinstance(ids, torch.Tensor):
                input_ids = ids.to(device).unsqueeze(0) if ids.dim() == 1 else ids.to(device)
            else:
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        self.ctx.variable_resolver.resolved["global.input_ids"] = input_ids
        self.ctx.variable_resolver.resolved["input_ids"] = input_ids
        log.debug(f"   [Tokenizer] '{prompt[:50]}...' → {input_ids.shape[1]} tokens")
        return input_ids

    def _run_voice_encoder(self, ve_stage: Optional[Dict[str, Any]]) -> Optional[torch.Tensor]:
        """Run optional voice encoder on `global.ref_audio` and unload weights if non-persistent."""
        if ve_stage is None:
            return None
        comp_name = ve_stage["component"]
        if comp_name not in self.ctx.executors:
            return None
        # Check if we have reference audio for VE
        ref_audio = self.ctx.variable_resolver.resolved.get("global.ref_audio")
        if not isinstance(ref_audio, torch.Tensor):
            log.debug(f"   [{comp_name}] Skipped (no reference audio)")
            return None
        log.debug(f"   [{comp_name}] Running voice encoder...")
        start = time.perf_counter()
        self._ensure_weights_loaded(comp_name)
        self.ctx.variable_resolver.resolved["mels"] = ref_audio
        self._execute_component(comp_name, "forward", None)
        speaker_emb = self._get_component_output(comp_name)
        log.debug(f"   [{comp_name}] Done in {(time.perf_counter() - start) * 1000:.0f}ms, speaker_emb: {speaker_emb.shape if speaker_emb is not None else 'None'}")
        if not self.ctx.persistent_mode:
            self._unload_component_weights(comp_name)
            release_flow_memory(self.ctx.primary_device)
        return speaker_emb

    def _build_t3_contexts(self, lm_name: str, bos_token_id: int, aux_weights: Dict[str, torch.Tensor], speaker_emb, input_ids: torch.Tensor, do_cfg: bool, device, dtype):
        """Build conditional (and optional CFG unconditional) initial embedding contexts."""
        text_emb_w, speech_emb_w = aux_weights.get("text_emb"), aux_weights.get("speech_emb")
        text_pos_emb_w, speech_pos_emb_w = aux_weights.get("text_pos_emb"), aux_weights.get("speech_pos_emb")
        speech_head_w = aux_weights.get("speech_head")
        if speech_emb_w is None or speech_head_w is None or text_emb_w is None:
            missing = "speech_emb" if speech_emb_w is None else ("speech_head" if speech_head_w is None else "text_emb")
            raise RuntimeError(f"ZERO FALLBACK: {missing} weight not found in {lm_name}.")
        # ── Build conditioning embeddings ──
        # Runs the built cond_enc component (spkr_enc + Perceiver resampler +
        # emotion_adv_fc → cat → [1, 34, 1024]) on the embedded default-voice
        # conditioning. No hand-rolled perceiver — the graph owns the compute.
        cond_embeds = self._build_conditioning(speaker_emb, speech_emb_w, speech_pos_emb_w, device, dtype).to(dtype=dtype)
        log.debug(f"   [{lm_name}] Conditioning: {cond_embeds.shape}")
        with torch.no_grad():
            # ── Build text embeddings ──
            text_embeds = gather_rows(text_emb_w, input_ids, device=device, dtype=dtype)
            # CFG uncond text = zero TOKEN embedding + learned POSITION (vendor order:
            # text_emb[1].zero_() THEN += text_pos_emb). So uncond_text = position-only,
            # NOT all-zeros — used to build the uncond context below.
            uncond_text = torch.zeros_like(text_embeds)  # token zeroed
            if text_pos_emb_w is not None:
                # Learned position embeddings: index by token positions
                pos_ids = torch.arange(input_ids.shape[1], device=device)
                text_pos = gather_rows(text_pos_emb_w, pos_ids, device=device, dtype=dtype).unsqueeze(0)
                text_embeds = text_embeds + text_pos
                uncond_text = uncond_text + text_pos  # zero-token + position
            log.debug(f"   [{lm_name}] Text embeds: {text_embeds.shape}")
            # ── Initial speech token (BOS) ──
            bos_embed = gather_rows(speech_emb_w, [[bos_token_id]], device=device, dtype=dtype)
            if speech_pos_emb_w is not None:
                bos_embed = bos_embed + gather_rows(speech_pos_emb_w, [0], device=device, dtype=dtype).unsqueeze(0)
        # ── Build initial context: [cond, text, bos_speech] ──
        context_embeds = torch.cat([cond_embeds, text_embeds, bos_embed], dim=1)
        # CFG uncond context (batch=1): zero the TEXT embedding (vendor text_emb[1].zero_());
        # speaker-cond + speech tokens are shared. Grown in lockstep with context_embeds.
        uncond_context = torch.cat([cond_embeds, uncond_text, bos_embed], dim=1) if do_cfg else None
        log.debug(f"   [{lm_name}] Initial context: {context_embeds.shape} (cond={cond_embeds.shape[1]}, text={text_embeds.shape[1]}, speech=1)")
        return context_embeds, uncond_context, speech_emb_w, speech_pos_emb_w, speech_head_w.to(dtype=dtype)

    def _t3_step_logits(self, lm_name: str, ctx_embeds: torch.Tensor, steps, speech_head_w_typed: torch.Tensor, device) -> Optional[torch.Tensor]:
        """Run one batch=1 backbone forward (whole context at prefill, one new token at its absolute position after) and project last hidden row to [1, 1, vocab]."""
        seq_len = ctx_embeds.shape[1]
        feed = steps.feed(ctx_embeds, ctx_embeds[:, -1:])
        position_ids = torch.arange(seq_len - feed.shape[1], seq_len, dtype=torch.long, device=device).unsqueeze(0)
        self.ctx.variable_resolver.resolved["global.inputs_embeds"] = feed
        self.ctx.variable_resolver.resolved["inputs_embeds"] = feed
        self.ctx.variable_resolver.resolved["global.position_ids"] = position_ids
        self.ctx.variable_resolver.resolved["position_ids"] = position_ids
        steps.before_run()
        self._execute_component(lm_name, "forward", None)
        steps.after_run()
        out = self._get_component_output(lm_name)
        if out is None:
            return None
        # The backbone's output dtype is the DtypeEngine's decision
        # (its AMP tail can legitimately return fp32 on fp16
        # hardware) — the flow must not assume it. Match the head
        # weight to the ACTIVATION at the use site: a no-op cast
        # when both are fp16 (the pre-regression path,
        # byte-identical), an fp32 upcast otherwise — which is the
        # engine's own mm accumulation semantic on this hardware
        # (D-TTSLLM-SPEECHHEAD-DTYPE, 2026-09-01).
        last = out[:, -1:, :]
        return torch.matmul(last, speech_head_w_typed.T.to(last.dtype))  # [1,1,vocab]

    def _filter_vocoder_tokens(self, lm_name: str, generated_ids: List[int], defaults: Dict[str, Any], vocoder_stage, device):
        """Strip special tokens >= `vocoder_vocab_size`, optionally dump, and bind resolved outputs."""
        import os as _os_fsi
        # Store generated speech tokens, filtering out special tokens (>= vocoder vocab_size)
        # T3 generates tokens in [0, speech_vocab) + special tokens (start/stop speech).
        # The vocoder embedding only covers [0, vocab_size), so strip special tokens.
        voc_vocab = defaults.get("vocoder_vocab_size")
        if voc_vocab is None and vocoder_stage is not None:
            # Detect from vocoder graph's embedding weight shape
            voc_dag = getattr(self.ctx.executors.get(vocoder_stage["component"]), "_dag", None) or {}
            for _tid, tspec in voc_dag.get("tensors", {}).items():
                if _TOKEN_EMBED in tspec.get("weight_name", "").split(".") and tspec.get("shape"):
                    voc_vocab = tspec["shape"][0]
                    break
        speech_ids = [t for t in generated_ids if voc_vocab is None or t < voc_vocab]
        if len(speech_ids) < len(generated_ids):
            log.debug(f"   [{lm_name}] Filtered {len(generated_ids) - len(speech_ids)} special tokens (vocab_size={voc_vocab})")
        if _os_fsi.environ.get("NBX_DUMP_SPEECH_IDS"):
            import json as _jd_si
            with open(_os_fsi.environ["NBX_DUMP_SPEECH_IDS"], "w", encoding="utf-8") as f_si:
                _jd_si.dump([int(t) for t in speech_ids], f_si)
            log.debug(f"   [{lm_name}] Dumped {len(speech_ids)} speech ids -> {_os_fsi.environ['NBX_DUMP_SPEECH_IDS']}")
        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = speech_ids
        speech_tokens = torch.tensor([speech_ids], dtype=torch.long, device=device)
        self.ctx.variable_resolver.resolved["global.speech_tokens"] = speech_tokens
        self.ctx.variable_resolver.resolved["speech_tokens"] = speech_tokens
        return speech_ids, speech_tokens

    def _resolve_t3_sampling_and_cfg(self, lm_name: str, defaults: Dict[str, Any]):
        """Validate T3 sampling parameters, bounds, and CFGEngine settings."""
        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        from neurobrix.core.module.sampling_contract import enforce_sampling_support
        from neurobrix.pytorch.core.cfg.engine import CFGEngine
        ov = self.ctx.variable_resolver.resolved
        max_tokens = decode_bound(max_tokens_of(ov, defaults))
        # CLI sampling overrides (global.*) take precedence over embedded
        # defaults, mirroring dual_ar / the autoregressive flow — --temperature 0
        # ⇒ deterministic greedy (the cross-mode-reconciling floor; stochastic
        # temp 0.8 is intelligible-but-not-token-identical across engines).
        temp = ov.get("global.temperature", defaults.get("temperature", 0.8))
        top_p = ov.get("global.top_p", defaults.get("top_p", 0.95))
        min_p = ov.get("global.min_p", defaults.get("min_p", 0.05))
        rep = ov.get("global.repetition_penalty", defaults.get("repetition_penalty", 1.2))
        # Sampling-parameter contract: this path implements temperature,
        # top-p, min-p and the repetition penalty — but NOT top-k. A
        # configured top_k would be silently dropped, so refuse when it
        # was asked for explicitly and report when it was inherited.
        # See core/module/sampling_contract.py.
        samp_cfg, samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support("tts_llm (compiled)", ("temperature", "top_p", "min_p", "repetition_penalty"), samp_cfg, explicit=samp_explicit)
        eos_id, bos_id = defaults.get("eos_token_id"), defaults.get("bos_token_id")
        if eos_id is None:
            raise RuntimeError("ZERO FALLBACK: eos_token_id missing from defaults.json.")
        if bos_id is None:
            raise RuntimeError("ZERO FALLBACK: bos_token_id missing from defaults.json.")
        # ── CFG via the centralized CFGEngine (single authority) ──
        # The engine owns the FORMULA (apply_guidance) + the CASCADE (from_topology:
        # CLI > topology > defaults guidance_scale + threshold) — no inline CFG here.
        # The t3_cfg backbone is built batch=1 (a baked-batch reshape breaks batch=2),
        # so CFG runs SEQUENTIALLY: two batch=1 forwards (cond / text-zeroed uncond) per
        # step, then engine.apply_guidance. Models with no guidance_scale -> CFG disabled
        # (cond-only path unchanged, R23-safe).
        do_cfg, g_scale = False, 1.0
        try:
            cfg_eng = CFGEngine.from_topology(self.ctx, self._execute_component, lambda _c, _o: _o)
            do_cfg, g_scale = cfg_eng.is_enabled, cfg_eng.guidance_scale
            if do_cfg:
                log.debug(f"   [{lm_name}] CFG enabled via CFGEngine (guidance_scale={g_scale}, sequential)")
        except KeyError:
            pass  # no guidance_scale in cascade -> disabled (cond-only)
        return max_tokens, temp, top_p, min_p, rep, eos_id, bos_id, do_cfg, g_scale, CFGEngine

    def _run_t3_decode_loop(self, lm_name: str, lm_stage: Dict[str, Any], defaults: Dict[str, Any], speaker_emb, input_ids: torch.Tensor, vocoder_stage, device, dtype):
        """Configure CFG, load T3 weights, and run the autoregressive speech token loop."""
        import os as _os_fsi
        from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
        from neurobrix.pytorch.core.flow.decode_topk import log_topk

        max_tokens, temp, top_p, min_p, rep, eos_id, bos_id, do_cfg, g_scale, CFGEngine = self._resolve_t3_sampling_and_cfg(lm_name, defaults)
        log.debug(f"   [{lm_name}] Loading weights...")
        self._ensure_weights_loaded(lm_name)
        # Load auxiliary weights from the same component's weight shard
        aux = self._load_auxiliary_weights(lm_name, lm_stage.get("auxiliary_weights", {}))
        ctx_e, uctx_e, sp_emb_w, sp_pos_w, sp_head_w = self._build_t3_contexts(lm_name, bos_id, aux, speaker_emb, input_ids, do_cfg, device, dtype)
        log.debug(f"   [{lm_name}] Generating speech tokens (max={max_tokens})...")
        start = time.perf_counter()
        # Diagnostic component-isolation hook (gated, default-off): force a fixed
        # speech-token sequence (skip decode) so the vocoder can be diffed across
        # engines on IDENTICAL tokens. Same class as NBX_DUMP_TIDS.
        force_ids = _os_fsi.environ.get("NBX_FORCE_SPEECH_IDS")
        t3dump = _os_fsi.environ.get("NBX_DUMP_T3_LOGITS")  # teacher-forcing dump
        forced_seq = [int(t) for t in __import__("json").load(open(force_ids, encoding="utf-8"))] if force_ids else None
        teacher = bool(force_ids and t3dump)
        if teacher:
            generated_ids = []  # filled by the teacher-forcing loop below
            log.debug(f"   [{lm_name}] TEACHER-FORCING {len(forced_seq)} tokens; dumping t3 logits → {t3dump}")
        elif forced_seq is not None:
            generated_ids = list(forced_seq)
            log.debug(f"   [{lm_name}] FORCED {len(generated_ids)} speech tokens from {force_ids} (decode skipped)")
        else:
            generated_ids = []
        # The speech LM decodes on its KV cache (core/flow/decoder_cache): one sequence per context,
        # the CFG uncond context a second BRANCH of the same cache (Prism prices both,
        # lm_facts.decode_sequences). NBX_KV_RECOMPUTE=1 keeps the whole-context oracle.
        kv = open_decoder_cache(self.ctx, lm_name, max_tokens)
        c_steps, u_steps = DecodeSteps(kv, kv.branch_state() if kv is not None else None), DecodeSteps(kv, kv.new_branch() if kv is not None else None)
        # Deterministic sampler shared with the triton handler (same algorithm +
        # seed) — gives PER-MODE reproducibility. NB: it does NOT make the four
        # modes pick identical tokens (the per-engine logits differ at the fp16
        # level, so `choice` flips boundary tokens and the paths diverge). Seed
        # overridable for diagnostics (seed sweep). Same pattern as dual_ar.
        rng = np.random.RandomState(int(_os_fsi.environ.get("NBX_TTS_LLM_SEED", TTS_LLM_SEED)))
        nsteps = len(forced_seq) if teacher else (0 if force_ids else max_tokens)
        for step in range(nsteps):
            # Conditional (and, under CFG, unconditional) forward(s) → guided logits.
            c_log = self._t3_step_logits(lm_name, ctx_e, c_steps, sp_head_w, device)
            if c_log is None:
                break
            log_topk(c_log, step)
            u_log = self._t3_step_logits(lm_name, uctx_e, u_steps, sp_head_w, device) if do_cfg else None
            if do_cfg and u_log is None:
                break
            # Centralized CFG formula (cond=context, uncond=text-zeroed context).
            logits = CFGEngine.apply_guidance(c_log, u_log, g_scale) if do_cfg else c_log
            if teacher:
                # Teacher-forcing: dump logits, advance along the forced token path
                # (NOT the sampled one) so all modes see the identical context.
                _dump_t3_logits(t3dump, step, c_log, u_log, logits)
                next_tok = forced_seq[step]
            else:
                # Sample via the shared seeded numpy sampler (identical algorithm to
                # the triton handler → reconciles top_p across modes).
                logits_row = logits[:, -1, :].float().detach().cpu().numpy()[0].astype(np.float64)
                next_tok = draw_from_masked_logits(
                    logits_row, temp, top_p=top_p, min_p=min_p,
                    seen_ids=generated_ids, repetition_penalty=rep, rng=rng,
                )
            generated_ids.append(next_tok)
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            if not teacher and (next_tok == eos_id or decode_stop.requested(len(generated_ids))):
                break
            # Embed new speech token for next step
            with torch.no_grad():
                tok_e = gather_rows(sp_emb_w, [[next_tok]], device=device, dtype=dtype)
                if sp_pos_w is not None:
                    tok_e = tok_e + gather_rows(sp_pos_w, torch.tensor([step + 1], device=device).clamp(max=sp_pos_w.shape[0] - 1), device=device, dtype=dtype).unsqueeze(0)
            # Grow both contexts in lockstep (shared speech sequence).
            ctx_e = torch.cat([ctx_e, tok_e], dim=1)
            if do_cfg:
                uctx_e = torch.cat([uctx_e, tok_e], dim=1)
        log.debug(f"   [{lm_name}] Generated {len(generated_ids)} speech tokens in {(time.perf_counter() - start) * 1000:.0f}ms")
        speech_ids, speech_tokens = self._filter_vocoder_tokens(lm_name, generated_ids, defaults, vocoder_stage, device)
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)
        return speech_ids, speech_tokens

    def _run_tts_vocoder(self, vocoder_stage: Optional[Dict[str, Any]], speech_ids: List[int], speech_tokens: torch.Tensor, defaults: Dict[str, Any], device) -> None:
        """Run the vocoder stage on generated speech tokens and save the resulting WAV."""
        if vocoder_stage is None:
            return
        voc_name = vocoder_stage["component"]
        if voc_name not in self.ctx.executors:
            return
        log.debug(f"   [{voc_name}] Running vocoder...")
        start = time.perf_counter()
        self._ensure_weights_loaded(voc_name)
        speech_len = torch.tensor([len(speech_ids)], dtype=torch.long, device=device)
        voc_executor = self.ctx.executors.get(voc_name)
        conds = self._load_default_conditioning()
        # Build comp_inputs directly from graph DAG — bypass input resolver
        # because topology connections wrongly map t3_cfg output to ALL s3gen inputs.
        comp_inputs: Dict[str, Any] = {}
        voc_dag = getattr(voc_executor, "_dag", None) if voc_executor is not None else None
        for _tid, tspec in (voc_dag or {}).get("tensors", {}).items():
            iname = tspec.get("input_name")
            if not iname:
                continue
            if iname == "speech_tokens":
                comp_inputs[iname] = speech_tokens
            elif iname == "speech_token_lens":
                comp_inputs[iname] = speech_len
            elif iname.startswith("ref_dict.") and conds is not None and f"gen.{iname[len('ref_dict.'):]}" in conds:
                # Reference-voice ref-dict from the embedded conditioning
                comp_inputs[iname] = conds[f"gen.{iname[len('ref_dict.'):]}"].to(device)
            else:
                # Dummy inputs for any unmapped fields
                t_dtype = torch.int64 if "int" in tspec.get("dtype", "float32") else torch.float32
                comp_inputs[iname] = torch.zeros(tspec.get("shape", [1]), dtype=t_dtype, device=device)
        output = voc_executor.run(comp_inputs)
        # Extract audio from output
        audio_output = (next(iter(output.values())) if output else None) if isinstance(output, dict) else (output if isinstance(output, torch.Tensor) else None)
        log.debug(f"   [{voc_name}] Done in {(time.perf_counter() - start) * 1000:.0f}ms")
        if audio_output is not None:
            self.ctx.variable_resolver.resolved["global.output_audio"] = audio_output
            # Save as WAV
            self._save_audio(audio_output, defaults.get("sample_rate", 24000))
        if not self.ctx.persistent_mode:
            self._unload_component_weights(voc_name)
            release_flow_memory(self.ctx.primary_device)

    def execute(self) -> Dict[str, Any]:
        """Execute TTS-LLM pipeline."""
        flow = self.ctx.pkg.topology.get("flow", {})
        # tts_llm flow may store config directly under flow
        audio_config = flow.get("audio", {}) or flow
        stages = audio_config.get("stages", [])
        defaults, device, dtype = self.ctx.pkg.defaults, self.ctx.primary_device, self.ctx.compute_dtype()
        # Separate stages by role
        ve_stage, lm_stage, vocoder_stage = self._resolve_tts_stages(stages)
        # ── Step 1: Tokenize text input ──
        input_ids = self._tokenize_tts_prompt(defaults, device)
        # ── Step 2: Voice encoder (speaker embedding) ──
        speaker_emb = self._run_voice_encoder(ve_stage)
        # ── Step 3: Autoregressive speech token generation ──
        speech_ids, speech_tokens = self._run_t3_decode_loop(lm_stage["component"], lm_stage, defaults, speaker_emb, input_ids, vocoder_stage, device, dtype)
        # ── Step 4: Vocoder (speech tokens → audio) ──
        self._run_tts_vocoder(vocoder_stage, speech_ids, speech_tokens, defaults, device)
        return self.ctx.variable_resolver.resolve_all()

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _get_component_output(self, comp_name: str) -> Optional[torch.Tensor]:
        """Get component output from variable resolver."""
        resolved = self.ctx.variable_resolver.resolved
        for key in [f"{comp_name}.output_0", f"{comp_name}.last_hidden_state",
                    f"{comp_name}.output", f"{comp_name}.hidden_states"]:
            if key in resolved and isinstance(resolved[key], torch.Tensor):
                return resolved[key]
        return None

    def _load_auxiliary_weights(
        self, comp_name: str, aux_config: Dict[str, str]
    ) -> Dict[str, torch.Tensor]:
        """Load auxiliary weights from a component's weight store.

        These are weights in the same safetensors shard but NOT in the graph
        (e.g., text_emb, speech_emb, speech_head for Chatterbox T3).
        """
        result = {}
        executor = self.ctx.executors.get(comp_name)
        if executor is None:
            return result

        weights = getattr(executor, '_weights', {})

        for aux_name, weight_key in aux_config.items():
            # Try exact key match first
            if weight_key in weights:
                result[aux_name] = weights[weight_key]
                continue
            # Try suffix match (weight keys may have component prefix)
            for wk, wv in weights.items():
                if wk.endswith(weight_key) or wk == weight_key:
                    result[aux_name] = wv
                    break

        loaded = list(result.keys())
        missing = [k for k in aux_config if k not in result]
        if loaded:
            log.debug(f"   [{comp_name}] Auxiliary weights loaded: {len(loaded)}/{len(aux_config)}")
        if missing:
            log.warning(f"   [{comp_name}] Auxiliary weights missing: {missing}")

        return result

    def _load_default_conditioning(self) -> Optional[Dict[str, torch.Tensor]]:
        """Load the embedded default-voice conditioning (built by the build toolchain).

        runtime/default_conditioning.safetensors holds the conds.pt inputs:
        t3.{speaker_emb, cond_prompt_speech_tokens, emotion_adv} for cond_enc
        and gen.{prompt_token, prompt_token_len, prompt_feat, embedding} for
        the s3gen ref-dict. Returns None if the build has no default voice.
        """
        if hasattr(self, "_default_conditioning_cache"):
            return self._default_conditioning_cache
        from safetensors.torch import load_file
        path = Path(self.ctx.pkg.cache_path) / "runtime" / "default_conditioning.safetensors"
        conds = load_file(str(path)) if path.exists() else None
        self._default_conditioning_cache = conds
        return conds

    def _graph_input_names(self, executor) -> List[str]:
        """Return the graph DAG input_name list for a component executor."""
        dag = getattr(executor, "_dag", None)
        if not dag:
            return []
        return [t["input_name"] for t in dag.get("tensors", {}).values()
                if t.get("input_name")]

    def _build_conditioning(
        self,
        speaker_emb: Optional[torch.Tensor],
        speech_emb_w: Optional[torch.Tensor],
        speech_pos_emb_w: Optional[torch.Tensor],
        device: str, dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build conditioning by running the built cond_enc component.

        cond_enc is the data-driven T3CondEnc graph: spkr_enc(speaker_emb) +
        Perceiver(speech_emb(cond_prompt_speech_tokens)) + emotion_adv_fc →
        cat → [1, 34, 1024]. Inputs come from the embedded default-voice
        conditioning (or a live speaker_emb when reference audio is given).
        ZERO FALLBACK: no hand-rolled perceiver, no zero-conditioning path.
        """
        cond_name = "cond_enc"
        cond_executor = self.ctx.executors.get(cond_name)
        if cond_executor is None:
            raise RuntimeError(
                "ZERO FALLBACK: tts_llm conditioning requires a 'cond_enc' "
                "component in the container. Re-import a container built with cond_enc."
            )
        conds = self._load_default_conditioning()
        if conds is None:
            raise RuntimeError(
                "ZERO FALLBACK: missing runtime/default_conditioning.safetensors "
                "(default-voice inputs for cond_enc)."
            )
        if speech_emb_w is None:
            raise RuntimeError(
                "ZERO FALLBACK: speech_emb weight required to embed prompt speech tokens."
            )

        cond_tokens = conds["t3.cond_prompt_speech_tokens"].to(device)
        with torch.no_grad():
            cond_prompt_speech_emb = gather_rows(speech_emb_w, cond_tokens, device=device, dtype=dtype)
            # Vendor prepare_conditioning (t3.py:97-100, is_gpt=False) adds learned
            # positional embeddings to the prompt-token embedding BEFORE T3CondEnc — the
            # embedding is a pre-cond_enc step in the vendor too ("instead of in T3CondEnc").
            # Omitting it weakens the conditioning (cond prefix diverges by max|diff|=2.6),
            # flattening the t3 distribution -> temp-0.8 sampling drift. Same speech_pos_emb
            # this flow already applies to the bos + generated speech tokens.
            if speech_pos_emb_w is not None:
                _L = cond_tokens.shape[1]
                _pos_idx = torch.arange(_L, device=device).clamp(max=speech_pos_emb_w.shape[0] - 1)
                cond_prompt_speech_emb = cond_prompt_speech_emb + gather_rows(
                    speech_pos_emb_w, _pos_idx, device=device, dtype=dtype)

        # Live reference speaker_emb overrides the default voice when present
        spk = speaker_emb.view(1, -1) if speaker_emb is not None \
            else conds["t3.speaker_emb"].to(device)

        comp_input_values = {
            "speaker_emb": spk,
            "cond_prompt_speech_emb": cond_prompt_speech_emb,
            "emotion_adv": conds["t3.emotion_adv"].to(device),
            "cond_prompt_speech_tokens": cond_tokens,
        }
        comp_inputs = {n: comp_input_values[n]
                       for n in self._graph_input_names(cond_executor)
                       if n in comp_input_values}

        self._ensure_weights_loaded(cond_name)
        output = cond_executor.run(comp_inputs)
        cond_emb = next(iter(output.values())) if isinstance(output, dict) else output
        if not self.ctx.persistent_mode:
            self._unload_component_weights(cond_name)
            release_flow_memory(self.ctx.primary_device)
        return cond_emb

    def _save_audio(self, audio_tensor: torch.Tensor, sample_rate: int) -> None:
        """Save audio tensor to WAV file."""
        import numpy as np

        audio = audio_tensor.detach().cpu().float()
        if audio.dim() > 1:
            audio = audio.squeeze()
        audio_np = audio.numpy()

        # Normalize to [-1, 1]
        max_val = max(abs(audio_np.max()), abs(audio_np.min()))
        if max_val > 0:
            audio_np = audio_np / max_val

        output_path = Path.cwd() / "output_chatterbox.wav"
        try:
            import soundfile as sf
            sf.write(str(output_path), audio_np, sample_rate)
        except ImportError:
            import wave
            import struct
            audio_int16 = (audio_np * 32767).astype(np.int16)
            with wave.open(str(output_path), 'w') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(struct.pack(f'<{len(audio_int16)}h', *audio_int16))

        log.debug(f"   [Audio] Saved: {output_path} ({len(audio_np)/sample_rate:.1f}s @ {sample_rate}Hz)")
