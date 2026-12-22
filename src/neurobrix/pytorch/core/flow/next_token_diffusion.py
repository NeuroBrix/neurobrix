"""
NextTokenDiffusion Engine - VibeVoice next-token-diffusion TTS flow.

Handles the VibeVoice architecture: an autoregressive language model emits a
control token per step (speech_start / speech_end / speech_diffusion / eos);
on every `speech_diffusion` token a small diffusion head (DDPM/DPM++ v-pred)
samples one acoustic latent conditioned on the LM hidden state. The acoustic
tokenizer decodes that latent to its chunk of waveform and the semantic tokenizer
encodes the chunk, each a causal stream that carries the open speech segment's
states from step to step and starts afresh after `speech_end`; the
acoustic+semantic connectors fuse the two into the embedding fed back to the LM
for the next step. The final 24 kHz waveform is the chunks end to end.

The loop is `VibeVoiceForConditionalGenerationInference.generate` for one
speaker, its two streaming caches included (modeling_vibevoice_inference.py
L541-545 empties them at `speech_end`), and `sample_speech_tokens`.

ZERO SEMANTIC: no model-specific names beyond NeuroTax-standard keys.
ZERO HARDCODE: all parameters read from defaults.json / topology.json.

CFG (classifier-free guidance):
  * A "negative" LM context never sees the text. It opens on `speech_start` alone, runs one pass on every
    speech_diffusion step and on no other, and takes there the embedding the step before fed the LM; every new
    `speech_start` reopens it, so it holds the open speech segment and nothing older. This is the creator's default
    (`refresh_negative`, modeling_vibevoice_inference.py L547-588, one speaker: the mask it zeroes at `speech_start`
    keeps only the token to come). On each speech_diffusion token the positive last hidden (`pos_cond`) and the
    negative one (`neg_cond`) go to `_sample_speech_tokens`, combined by the head's declared formula. At the formula's
    neutral scale the negative context is irrelevant and none is opened.
"""

import time
import torch
from typing import Any, Dict, List

from .prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.cfg_steps import NEUTRAL_SCALE   # amendment 14: one pass at the formula's neutral scale
from neurobrix.core.flow.base import ComponentFlowHandler, register_flow
from neurobrix.core.flow.shared_steps import (   # both branches
    _require_default, declared_scheduler_config, encode_nopad, sole_input_name, speech_latent_facts)
from neurobrix.pytorch.core.flow.table_gather import gather_rows
from neurobrix.core.memory.manager import release_flow_memory

# The rule and its history live in core.runtime_values.
from neurobrix.core.runtime_values import max_tokens_of, window_bound
from neurobrix.core.config.container_contract import read_fact
import logging
from neurobrix.core.flow.audio_utils import (refuses_a_cloned_voice_without_its_clip, speech_diffusion_ids,
                                              speech_diffusion_prompt_ids)
_log = logging.getLogger(__name__)


@register_flow("next_token_diffusion")
class NextTokenDiffusionEngine(StatesThePrefilledIds, ComponentFlowHandler):
    """
    VibeVoice next-token-diffusion TTS.

    topology.flow.audio:
        direction: tts
        stages:
          - model.language_model        (autoregressive control tokens)
          - model.prediction_head       (diffusion head, v-prediction)
          - model.acoustic_tokenizer    (latent -> waveform chunk)
          - model.semantic_tokenizer    (waveform chunk -> semantic features)
          - model.acoustic_connector    (latent -> 1536 embed)
          - model.semantic_connector    (semantic -> 1536 embed)
    """

    # ─── Component names (NeuroTax / topology, no vendor strings) ──────────────
    LM = "model.language_model"
    HEAD = "model.prediction_head"
    ACOUSTIC_TOK = "model.acoustic_tokenizer"
    SEMANTIC_TOK = "model.semantic_tokenizer"
    ACOUSTIC_CONN = "model.acoustic_connector"
    SEMANTIC_CONN = "model.semantic_connector"

    def _step_convention(self) -> dict:
        """Contract 2.2 (amendment 6): the prediction head's declared step convention, read once per flow - its
        timestep scale and convention, prediction sign and guidance combination (`denoiser_step_convention`)."""
        if getattr(self, "_head_convention", None) is None:
            from neurobrix.core.runtime.resolution.denoiser_step import denoiser_step_convention
            self._head_convention = denoiser_step_convention(self.ctx.pkg.cache_path, self.HEAD)
        return self._head_convention

    def _guidance_formula(self) -> str:
        """The prediction head's declared guidance combination (`_step_convention`)."""
        return self._step_convention()["cfg_formula"]

    @refuses_a_cloned_voice_without_its_clip
    def execute(self) -> Dict[str, Any]:
        defaults = self.ctx.pkg.defaults
        device = self.ctx.primary_device
        dtype = self.ctx.compute_dtype(self.LM)      # the language model's context

        # ── Resolve special token ids from the embedded tokenizer (no hardcode) ──
        tok = self.ctx.modules.get("tokenizer")
        if tok is None:
            raise RuntimeError("ZERO FALLBACK: next_token_diffusion requires a tokenizer module.")

        # The speech control ids: the container's creator facts (contract 2.7.5, amendment 7), never spelled here
        _where = "next_token_diffusion runtime/defaults.json"
        speech_start_id, speech_end_id, speech_diffusion_id = speech_diffusion_ids(defaults, _where)
        # EOS and BOS: the tokenizer's contract facts (2.3); a null BOS is the creator's "absent", no row added
        from neurobrix.core.module.tokenizer.contract import facts_of
        _facts = facts_of(tok, "next_token_diffusion (compiled)")
        eos_token_id = _facts.require_one("eos_token_id")
        bos_token_id = _facts.bos_token_id

        valid_token_ids: List[int] = [speech_start_id, speech_end_id, speech_diffusion_id, eos_token_id]
        if bos_token_id is not None:
            valid_token_ids.append(int(bos_token_id))

        # ── Generation / diffusion params (data-driven) ──
        _ov = self.ctx.variable_resolver.resolved
        ddpm_steps = int(_require_default(defaults, "num_inference_steps"))
        # CFG scale cascade: CLI `--cfg` (global.guidance_scale) >
        # defaults.json guidance_scale (required - ZERO FALLBACK). Its prediction
        # head's neutral scale (cfg_steps.NEUTRAL_SCALE) leaves the negative context irrelevant.
        _cfg_override = _ov.get("global.guidance_scale")
        if _cfg_override is not None:
            cfg_scale = float(_cfg_override)
        else:
            cfg_scale = float(_require_default(defaults, "guidance_scale"))
        # One diffusion-noise generator for the whole run: advances across steps
        # (fresh init noise per step) yet makes the run reproducible. SHARED with
        # the triton next_token_diffusion handler: both draw init noise from the
        # SAME numpy RandomState(seed) with the same per-step draw, so the two
        # engines see identical noise and the first-K diffusion latents match -
        # the cross-engine validation BEFORE the chaotic feedback loop amplifies
        # fp16 differences (STT full-decode is too noisy for a chaotic model).
        # R27/R28; numpy is CPU glue, the torch compute path is untouched.
        import numpy as _np_vv
        _seed = _ov.get("global.seed")
        diffusion_gen = _np_vv.random.RandomState(int(_seed) if _seed is not None else 0)
        vae_dim, scaling, bias = speech_latent_facts(
            self.ctx.pkg.cache_path, self.ACOUSTIC_TOK, self.ctx.pkg.manifest.get("model_name") or "")

        # ── Build the LM prompt exactly as the VibeVoice processor (text-only) ──
        prompt = self.ctx.variable_resolver.resolved.get("global.prompt")
        if prompt is None or prompt == "":
            raise RuntimeError("ZERO FALLBACK: next_token_diffusion requires --prompt text.")

        prompt_ids = speech_diffusion_prompt_ids(
            lambda text, add_special: self._encode_nopad(tok, text, add_special=add_special), defaults, prompt, _where)
        # The bound: the request's, else the container's; a null (the creator decodes to the window) is the window
        # the prompt leaves, tightened by the creator's max_length_times (contract 2.7.3/2.7.5, amendment 7)
        max_steps = int(max_tokens_of(_ov, defaults, open_bound=lambda: window_bound(
            defaults, len(prompt_ids),
            times=read_fact(defaults, "max_length_times", where=_where, kind=int))))
        _log.debug(f"   [{self.LM}] prompt tokens ({len(prompt_ids)}): ...{prompt_ids[-12:]}")

        # ── Load LM + the diffusion / tokenizer / connector components ──
        for comp in (self.LM, self.HEAD, self.ACOUSTIC_TOK, self.SEMANTIC_TOK,
                     self.ACOUSTIC_CONN, self.SEMANTIC_CONN):
            self._ensure_weights_loaded(comp)

        import os as _os_ntd
        with self.ctx.open_stream(self.ACOUSTIC_TOK, (1, 1)) as acoustic, self.ctx.open_stream(
                self.SEMANTIC_TOK, (acoustic.width("first", 1), acoustic.width("next", 1))) as semantic:
            emitted_tokens, audio_chunks, n_diffusion, step, _vv_latents, start = self._generate_kv(
                prompt_ids, speech_start_id, speech_end_id, speech_diffusion_id, eos_token_id,
                valid_token_ids, max_steps, ddpm_steps, cfg_scale, vae_dim, defaults, scaling, bias,
                dtype, device, diffusion_gen, acoustic, semantic)
        _vv_dump_path = _os_ntd.environ.get("NBX_VV_DUMP_LATENTS", "")
        elapsed = (time.perf_counter() - start) * 1000
        if _vv_dump_path and _vv_latents:
            _np_vv.save(_vv_dump_path, _np_vv.stack(_vv_latents))
            _log.debug(f"   [VV-DIAG] dumped {len(_vv_latents)} first-K latents → {_vv_dump_path}")
        _log.debug(f"   [{self.LM}] {step + 1} steps, {n_diffusion} speech_diffusion tokens "
                   f"in {elapsed:.0f}ms")
        _log.debug(f"   [{self.LM}] first 10 emitted token ids: {emitted_tokens[:10]}")
        _log.debug(f"   [{self.LM}] emitted token id histogram: "
                   f"start={emitted_tokens.count(speech_start_id)} "
                   f"diff={emitted_tokens.count(speech_diffusion_id)} "
                   f"end={emitted_tokens.count(speech_end_id)} "
                   f"eos={emitted_tokens.count(eos_token_id)}")

        if not audio_chunks:
            raise RuntimeError(
                "ZERO FALLBACK: next_token_diffusion produced no audio "
                f"(emitted {len(emitted_tokens)} tokens, {n_diffusion} diffusion). "
                "The LM did not emit speech_diffusion tokens - check prompt format / embed weight."
            )

        # ── Final audio = the steps' chunks end to end (24 kHz) ──
        waveform = torch.cat(audio_chunks, dim=-1)                           # [1, 1, T_total]
        _log.debug(f"   [Output] waveform {list(waveform.shape)} samples")
        self.ctx.variable_resolver.resolved["global.output_audio"] = waveform

        if not self.ctx.persistent_mode:
            for comp in (self.LM, self.HEAD, self.ACOUSTIC_TOK, self.SEMANTIC_TOK,
                         self.ACOUSTIC_CONN, self.SEMANTIC_CONN):
                self._unload_component_weights(comp)
            release_flow_memory(device)

        return self._resolved_with_the_prefilled_ids(prompt_ids)

    # ─── Diffusion sampling (mirror of vendor sample_speech_tokens) ────────────

    def _generate_kv(self, prompt_ids, speech_start_id, speech_end_id, speech_diffusion_id,
                     eos_token_id, valid_token_ids, max_steps, ddpm_steps, cfg_scale, vae_dim,
                     defaults, scaling, bias, dtype, device, diffusion_gen, acoustic, semantic):
        """Decoder plan: the LM as a KV-cached decoder (the autoregressive
        flow's session), one token per step per context; the CFG negative
        context is a second decode branch of the same attention wrapper
        (kv_cache_wrapper.KVBranch), run on the speech_diffusion steps only:
        it takes what the step before fed the LM, and holds the open speech
        segment alone (the header's CFG section). `acoustic` and `semantic` are
        the two tokenizers' open streams (`temporal_stream_runner.Stream`)."""
        import os as _os_vv
        from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
        _vv_dump_path = _os_vv.environ.get("NBX_VV_DUMP_LATENTS", "")
        _vv_dump_k = int(_os_vv.environ.get("NBX_VV_DUMP_K", "4"))
        _vv_latents: list = []
        ar = AutoregressiveHandler(self.ctx, self._execute_component, self._ensure_weights_loaded,
                                   self._unload_component_weights)
        session = ar._create_session({"lm_component": self.LM})
        executor = self.ctx.executors[self.LM]
        embed_weight = executor.get_embed_tokens()
        if embed_weight is None:
            raise RuntimeError("ZERO FALLBACK: could not locate tied embed weight in language_model.")
        # The table stays where its plan placed it: this path reads ROWS of it
        # only (the valid tokens' rows for the logits, one row per step), each
        # gathered where the table lives and delivered on the compute device.
        with torch.no_grad():
            valid_rows_t = gather_rows(
                embed_weight, valid_token_ids, device=device).float().T.contiguous()           # [H, n_valid]
        use_cfg = cfg_scale != NEUTRAL_SCALE[self._guidance_formula()]
        pos_branch = session.branch_state()
        neg_branch = session.new_branch() if use_cfg else None
        _log.debug(f"   [{self.LM}] next-token-diffusion (max_steps={max_steps}, "
                   f"ddpm_steps={ddpm_steps}, cfg={cfg_scale}), KV-cached decoder"
                   f"{' with a negative branch' if use_cfg else ''}...")
        start = time.perf_counter()
        emitted_tokens: List[int] = []
        audio_chunks: List[torch.Tensor] = []
        n_diffusion = 0
        step = -1

        def ids(xs):
            return torch.tensor([xs], dtype=torch.long, device=device)

        def last(h):
            h = h[:, -1, :] if h.dim() == 3 else h
            return h.contiguous()

        # what the step before this one fed the LM (the prompt ends on speech_start), and whether the negative context
        # reopens on it: the creator empties it at every speech_start (modeling_vibevoice_inference.py L547-564)
        fed_token, fed_embed, neg_reopens = speech_start_id, None, True
        with torch.no_grad():
            last_hidden = last(session.prefill(ids(prompt_ids), 1))                          # [1,H]
        seq = len(prompt_ids)
        dummy = ids([0])
        for step in range(max_steps):
            with torch.no_grad():
                logits = torch.matmul(last_hidden.float(), valid_rows_t)                    # [1, n_valid]
                next_token = int(valid_token_ids[int(torch.argmax(logits, dim=-1).item())])
            emitted_tokens.append(next_token)
            if step < 8 or step % 16 == 0:
                _tname = ("eos" if next_token == eos_token_id else
                          "start" if next_token == speech_start_id else
                          "end" if next_token == speech_end_id else
                          "diff" if next_token == speech_diffusion_id else str(next_token))
                _log.debug(f"   [{self.LM}] step {step}: tok={_tname} "
                           f"(diff_so_far={n_diffusion}, seq={seq})")
            if next_token == eos_token_id:
                break
            next_embed = gather_rows(
                embed_weight, [[next_token]], device=device, dtype=dtype)  # [1,1,H]
            if next_token == speech_diffusion_id:
                n_diffusion += 1
                pos_cond = last_hidden
                neg_cond = pos_cond
                if use_cfg:
                    with torch.no_grad():
                        session.use_branch(neg_branch)
                        neg_cond = last(session.prefill(ids([fed_token]), 1) if neg_reopens
                                        else session.decode_step(dummy, inputs_embeds=fed_embed))   # [1,H]
                        session.use_branch(pos_branch)
                    neg_reopens = False
                speech_latent = self._sample_speech_tokens(
                    pos_cond, neg_cond, cfg_scale, ddpm_steps, vae_dim, device, gen=diffusion_gen)  # [1,vae]
                if _vv_dump_path and n_diffusion <= _vv_dump_k:
                    _vv_latents.append(speech_latent.detach().float().cpu().numpy().reshape(-1))
                scaled = (speech_latent / scaling - bias).unsqueeze(-1)                         # [1,vae,1]
                chunk = acoustic.step({acoustic.input_name: scaled.to(
                    device=device, dtype=self.ctx.compute_dtype(self.ACOUSTIC_TOK))})           # [1,1,samples]
                audio_chunks.append(chunk)
                acoustic_embed = self._connector(self.ACOUSTIC_CONN, speech_latent.unsqueeze(1), device)  # [1,1,H]
                # the encoder's run takes its input over: it is handed a copy of the chunk kept as audio
                features = semantic.step({semantic.input_name: chunk.to(
                    device=device, dtype=self.ctx.compute_dtype(self.SEMANTIC_TOK), copy=True)})  # [1,1,sem]
                semantic_embed = self._connector(self.SEMANTIC_CONN, features, device)           # [1,1,H]
                next_embed = (acoustic_embed + semantic_embed).to(dtype=dtype)                   # [1,1,H]
            if next_token == speech_end_id:                       # the segment is closed: the next one opens its own
                acoustic.restart()
                semantic.restart()
            with torch.no_grad():
                last_hidden = last(session.decode_step(dummy, inputs_embeds=next_embed))
            fed_token, fed_embed, neg_reopens = next_token, next_embed, neg_reopens or next_token == speech_start_id
            seq += 1
        return emitted_tokens, audio_chunks, n_diffusion, step, _vv_latents, start

    def _sample_speech_tokens(
        self, condition, neg_condition, cfg_scale, ddpm_steps, vae_dim, device, gen=None
    ) -> torch.Tensor:
        # Lazy import: the CFG engine module would create a circular import at
        # module load (cfg.engine <-> flow). Imported here (cached after first
        # call) so the unified guidance formula is the single authority.
        from neurobrix.pytorch.core.cfg.engine import CFGEngine
        scheduler = self._build_scheduler()
        dtype = self.ctx.compute_dtype(self.HEAD)
        scheduler.set_timesteps(ddpm_steps, device=device)

        cond = torch.cat([condition, neg_condition], dim=0).to(device=device, dtype=dtype)  # [2, 1536]
        # Diffusion init noise. The generator is created ONCE per run in
        # execute() and threaded through here so its state advances naturally
        # across steps (each step gets fresh, independent init noise - required
        # for the diffusion feedback loop to keep drifting), while keeping the
        # whole run reproducible (cfg=A run-1 ≡ cfg=A run-2). Reseeding per call
        # would freeze the latent prior and collapse the loop into periodicity.
        # Shared numpy-seeded init noise (see execute(): `diffusion_gen`). Same
        # RandomState + same per-call draw as the triton handler → identical noise.
        import numpy as _np_vv
        speech = torch.from_numpy(
            gen.standard_normal((cond.shape[0], vae_dim)).astype(_np_vv.float32)
        ).to(device=device, dtype=dtype)                                    # [2, 64]

        timesteps = scheduler.timesteps
        if timesteps is None:
            raise RuntimeError("ZERO FALLBACK: scheduler produced no timesteps.")
        from neurobrix.core.runtime.resolution.denoiser_step import (
            declared_timestep_dtype, model_timestep, signed_prediction, timestep_in)
        conv = self._step_convention()
        t_dtype = declared_timestep_dtype(self.ctx.pkg.cache_path, self.HEAD)
        for t in timesteps:
            half = speech[: speech.shape[0] // 2]
            combined = torch.cat([half, half], dim=0)                        # [2, 64]
            # the creator casts the step to its own dtype before the head embeds it: rounded there, fed in float32
            t_batch = torch.full((combined.shape[0],), model_timestep(timestep_in(t_dtype, float(t)), conv),
                                 dtype=torch.float32, device=device)         # [2]
            eps = self._head_forward(combined, t_batch, cond)                # [2, 64]
            cond_eps, uncond_eps = torch.split(eps, eps.shape[0] // 2, dim=0)
            # CFG guidance via the unified CFGEngine (single formula authority), signed as the head declares.
            half_eps = signed_prediction(
                CFGEngine.apply_guidance(cond_eps, uncond_eps, cfg_scale, conv["cfg_formula"]), conv)
            eps = torch.cat([half_eps, half_eps], dim=0)
            out = scheduler.step(eps, t, speech)
            speech = out["prev_sample"] if isinstance(out, dict) else out
            speech = speech.to(dtype=dtype)
        return speech[: speech.shape[0] // 2]                                # [1, 64]

    def _build_scheduler(self):
        """The diffusion head's scheduler, the class and configuration the container declares
        (`shared_steps.declared_scheduler_config`)."""
        from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory
        return SchedulerFactory.create(declared_scheduler_config(
            self.ctx.pkg.cache_path, self.ctx.pkg.manifest.get("model_name") or ""))

    # ─── Component invocations (direct executor.run for full input control) ────

    def _head_forward(self, noisy_images, timesteps, condition) -> torch.Tensor:
        out = self.ctx.executors[self.HEAD].run(
            {"noisy_images": noisy_images, "timesteps": timesteps, "condition": condition}
        )
        return self._require_tensor(out, self.HEAD)

    def _connector(self, comp_name, x, device) -> torch.Tensor:
        """[B,T,D] -> [B,T,H], the creator's connectors' own form."""
        executor = self.ctx.executors[comp_name]
        out = executor.run({sole_input_name(executor, comp_name): x.to(
            device=device, dtype=self.ctx.compute_dtype(comp_name))})
        return self._require_tensor(out, comp_name)

    def _require_tensor(self, out, comp_name: str) -> torch.Tensor:
        t = self._primary(out)
        if t is None:
            raise RuntimeError(f"ZERO FALLBACK: {comp_name} produced no tensor output.")
        return t

    # ─── Helpers ───────────────────────────────────────────────────────────────

    _encode_nopad = staticmethod(encode_nopad)

    @staticmethod
    def _primary(out):
        if isinstance(out, dict):
            for k in ("last_hidden_state", "output", "output_0"):
                if k in out and isinstance(out[k], torch.Tensor):
                    return out[k]
            for v in out.values():
                if isinstance(v, torch.Tensor):
                    return v
            return None
        return out
