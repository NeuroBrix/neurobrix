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
from functools import cached_property
import torch
from typing import Any, Dict, List, Optional

from .prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.cfg_steps import NEUTRAL_SCALE   # amendment 14: one pass at the formula's neutral scale
from neurobrix.core.flow.base import ComponentFlowHandler, register_flow
from neurobrix.core.flow.shared_steps import (   # both branches
    _require_default, declared_scheduler_config, sole_input_name, sole_output, speech_latent_facts)
from neurobrix.pytorch import run_stream
from neurobrix.pytorch.core.flow.table_gather import TokenRows
from neurobrix.core.memory.manager import release_flow_memory

# The rule and its history live in core.runtime_values.
from neurobrix.core.runtime.lm_facts import NextTokenParts, head_component, lm_component, next_token_parts, token_table
from neurobrix.pytorch.core.flow.logits_head import LogitsHead
import logging
from neurobrix import decode_progress
from neurobrix.core.flow.audio_utils import most_spoken_steps, speech_diffusion_ids
from neurobrix.core.flow.speaker_voices import SpokenScript, spoken_script, voice_draws
_log = logging.getLogger(__name__)


@register_flow("next_token_diffusion")
class NextTokenDiffusionEngine(StatesThePrefilledIds, ComponentFlowHandler):
    """PyTorch-mode next-token-diffusion TTS (VibeVoice)."""

    @cached_property
    def _parts(self) -> NextTokenParts:
        """The components a request runs beside its decoder, as the container names them (`next_token_parts`)."""
        return next_token_parts(self.ctx.pkg.topology)

    @property
    def _lm(self) -> str:
        """The decoder of the control tokens, as the container names it (`lm_facts.lm_component`)."""
        return lm_component(self.ctx.pkg.topology)

    def _components(self, voices: bool = True) -> List[str]:
        """What a request runs: the decoder and its text head, the diffusion head, the tokenizers, the connectors, and
        the encoder of the voices when it speaks in some."""
        unused = None if voices else self._parts.acoustic_encoder
        return [c for c in (self._lm, head_component(self.ctx.pkg.topology), *self._parts) if c not in (None, unused)]

    def _logits_head(self) -> LogitsHead:
        return LogitsHead(self.ctx, self._ensure_weights_loaded, head_component(self.ctx.pkg.topology))

    def _step_convention(self) -> dict:
        """Contract 2.2 (amendment 6): the prediction head's declared step convention, read once per flow - its
        timestep scale and convention, prediction sign and guidance combination (`denoiser_step_convention`)."""
        if getattr(self, "_head_convention", None) is None:
            from neurobrix.core.runtime.resolution.denoiser_step import denoiser_step_convention
            self._head_convention = denoiser_step_convention(self.ctx.pkg.cache_path, self._parts.diffusion_head)
        return self._head_convention

    def _guidance_formula(self) -> str:
        """The prediction head's declared guidance combination (`_step_convention`)."""
        return self._step_convention()["cfg_formula"]

    def execute(self) -> Dict[str, Any]:
        defaults = self.ctx.pkg.defaults
        device = self.ctx.primary_device
        dtype = self.ctx.compute_dtype(self._lm)      # the language model's context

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
        cfg_scale = float(_require_default(defaults, "guidance_scale") if _cfg_override is None else _cfg_override)
        vae_dim, scaling, bias = speech_latent_facts(
            self.ctx.pkg.cache_path, self._parts.acoustic_tokenizer, self.ctx.pkg.manifest.get("model_name") or "")

        # ── Build the LM prompt exactly as the VibeVoice processor (text-only) ──
        prompt = self.ctx.variable_resolver.resolved.get("global.prompt")
        if prompt is None or prompt == "":
            raise RuntimeError("ZERO FALLBACK: next_token_diffusion requires --prompt text.")

        script = spoken_script(tok, self.ctx.pkg.topology, self.ctx.pkg.cache_path, defaults, _ov)
        prompt_ids = script.ids
        max_steps = most_spoken_steps(_ov, defaults, len(prompt_ids), plan=self.ctx.plan)
        _log.debug(f"   [{self._lm}] prompt tokens ({len(prompt_ids)}): ...{prompt_ids[-12:]}")

        # ── Load LM + the diffusion / tokenizer / connector components ──
        voices = script.sounds is not None
        for comp in self._components(voices):
            self._ensure_weights_loaded(comp)

        with self.ctx.open_stream(self._parts.acoustic_tokenizer, (1, 1)) as acoustic, self.ctx.open_stream(
                self._parts.semantic_tokenizer, (acoustic.width("first", 1), acoustic.width("next", 1))) as semantic:
            emitted_tokens, audio_chunks, n_diffusion, step, start = self._generate_kv(
                script, speech_start_id, speech_end_id, speech_diffusion_id, eos_token_id,
                valid_token_ids, max_steps, ddpm_steps, cfg_scale, vae_dim, scaling, bias,
                dtype, device, acoustic, semantic)
        elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{self._lm}] {step + 1} steps, {n_diffusion} speech_diffusion tokens "
                   f"in {elapsed:.0f}ms")
        _log.debug(f"   [{self._lm}] first 10 emitted token ids: {emitted_tokens[:10]}")
        _log.debug(f"   [{self._lm}] emitted token id histogram: "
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
            for comp in self._components(voices):
                self._unload_component_weights(comp)
            release_flow_memory(device)

        return self._resolved_with_the_prefilled_ids(prompt_ids)

    # ─── Diffusion sampling (mirror of vendor sample_speech_tokens) ────────────

    def _generate_kv(self, script: SpokenScript, speech_start_id, speech_end_id, speech_diffusion_id,
                     eos_token_id, valid_token_ids, max_steps, ddpm_steps, cfg_scale, vae_dim,
                     scaling, bias, dtype, device, acoustic, semantic):
        """Decoder plan: the LM as a KV-cached decoder (the autoregressive
        flow's session), one token per step per context; the CFG negative
        context is a second decode branch of the same attention wrapper
        (kv_cache_wrapper.KVBranch), run on the speech_diffusion steps only:
        it takes what the step before fed the LM, and holds the open speech
        segment alone (the header's CFG section). `acoustic` and `semantic` are
        the two tokenizers' open streams (`temporal_stream_runner.Stream`)."""
        from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
        ar = AutoregressiveHandler(self.ctx, self._execute_component, self._ensure_weights_loaded,
                                   self._unload_component_weights)
        session, prompt_ids = ar._create_session(), script.ids
        token_rows = TokenRows(self.ctx, self._ensure_weights_loaded, token_table(self.ctx.pkg.topology, self._lm))
        logits_of = self._logits_head()
        # the creator's constraint (VibeVoiceTokenConstraintProcessor): every other token's score is minus infinity
        valid = torch.tensor(valid_token_ids, dtype=torch.long)
        use_cfg = cfg_scale != NEUTRAL_SCALE[self._guidance_formula()]
        pos_branch = session.branch_state()
        neg_branch = session.new_branch() if use_cfg else None
        _log.debug(f"   [{self._lm}] next-token-diffusion (max_steps={max_steps}, "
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
            last_hidden = last(session.prefill(ids(prompt_ids), 1, embeds=self._with_the_voices(          # [1,H]
                script, lambda: token_rows([prompt_ids], device=device, dtype=dtype), scaling, bias)))
        seq, dummy = len(prompt_ids), ids([0])
        for step in range(max_steps):
            with torch.no_grad():
                logits = logits_of(last_hidden.unsqueeze(1))[0, -1]                          # [vocabulary]
                next_token = valid_token_ids[int(torch.argmax(logits[valid.to(logits.device)]))]
            emitted_tokens.append(next_token)
            if step < 8 or step % 16 == 0:
                _tname = ("eos" if next_token == eos_token_id else
                          "start" if next_token == speech_start_id else
                          "end" if next_token == speech_end_id else
                          "diff" if next_token == speech_diffusion_id else str(next_token))
                _log.debug(f"   [{self._lm}] step {step}: tok={_tname} "
                           f"(diff_so_far={n_diffusion}, seq={seq})")
            if next_token == eos_token_id:
                break
            next_embed = token_rows([[next_token]], device=device, dtype=dtype)  # [1,1,H]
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
                    pos_cond, neg_cond, cfg_scale, ddpm_steps, vae_dim, device)  # [1,vae]
                scaled = (speech_latent / scaling - bias).unsqueeze(-1)                         # [1,vae,1]
                chunk = acoustic.step({acoustic.input_name: scaled.to(
                    device=device, dtype=self.ctx.compute_dtype(self._parts.acoustic_tokenizer))})           # [1,1,samples]
                audio_chunks.append(decode_progress.emit_sound(chunk, lambda sound: sound.detach().float().cpu().numpy()))
                acoustic_embed = self._connector(self._parts.acoustic_connector, speech_latent.unsqueeze(1), device)  # [1,1,H]
                # the encoder's run takes its input over: it is handed a copy of the chunk kept as audio
                features = semantic.step({semantic.input_name: chunk.to(
                    device=device, dtype=self.ctx.compute_dtype(self._parts.semantic_tokenizer), copy=True)})  # [1,1,sem]
                semantic_embed = self._connector(self._parts.semantic_connector, features, device)           # [1,1,H]
                next_embed = (acoustic_embed + semantic_embed).to(dtype=dtype)                   # [1,1,H]
            if next_token == speech_end_id:                       # the segment is closed: the next one opens its own
                acoustic.restart()
                semantic.restart()
            with torch.no_grad():
                last_hidden = last(session.decode_step(dummy, inputs_embeds=next_embed))
            fed_token, fed_embed, neg_reopens = next_token, next_embed, neg_reopens or next_token == speech_start_id
            seq += 1
        return emitted_tokens, audio_chunks, n_diffusion, step, start

    def _with_the_voices(self, script: SpokenScript, rows_of_the_ids, scaling: float, bias: float) -> Optional[torch.Tensor]:
        """The prompt's rows [1,S,H], a voice's own in its places; None for a prompt without a voice. The creator encodes
        the voices as one batch, then draws them around their means: one normal a voice for how far, one a number."""
        if script.sounds is None:
            return None
        name, embeds = self._parts.acoustic_encoder, rows_of_the_ids().clone()
        executor, (drawn_in, scale) = self.ctx.executors[name], voice_draws(self.ctx.pkg.topology, self.ctx.pkg.cache_path, name)
        heard = torch.from_numpy(script.sounds).to(device=embeds.device, dtype=self.ctx.compute_dtype(name))
        mean = sole_output(executor.run({sole_input_name(executor, name): heard}), name).float()     # [voices, frames, vae]
        far = run_stream.next_normal((mean.shape[0],), getattr(torch, drawn_in)).to(mean) * scale
        latents = mean + far[:, None, None] * run_stream.next_normal(mean.shape, getattr(torch, drawn_in)).to(mean)
        rows = self._connector(self._parts.acoustic_connector, (latents + bias) * scaling, embeds.device)     # [voices, frames, H]
        embeds[0, script.places] = torch.cat([row[:count] for row, count in zip(rows, script.frames)]).to(embeds)
        return embeds

    def _sample_speech_tokens(
        self, condition, neg_condition, cfg_scale, ddpm_steps, vae_dim, device
    ) -> torch.Tensor:
        # Lazy import: the CFG engine module would create a circular import at
        # module load (cfg.engine <-> flow). Imported here (cached after first
        # call) so the unified guidance formula is the single authority.
        from neurobrix.pytorch.core.cfg.engine import CFGEngine
        scheduler = self._build_scheduler()
        dtype = self.ctx.compute_dtype(self._parts.diffusion_head)
        scheduler.set_timesteps(ddpm_steps)

        cond = torch.cat([condition, neg_condition], dim=0).to(device=device, dtype=dtype)  # [2, 1536]
        # The creator draws both rows of a token's noise from its one generator, token after token.
        speech = run_stream.next_normal((cond.shape[0], vae_dim), getattr(torch, scheduler.noise_dtype)).to(
            device=device, dtype=getattr(torch, scheduler.latents_dtype))                                # [2, 64]

        from neurobrix.core.cfg_steps import step_guidance_scale
        from neurobrix.core.runtime.resolution.denoiser_step import model_timestep, signed_prediction
        conv = self._step_convention()
        for step, t in enumerate(scheduler.timesteps):
            half = speech[: speech.shape[0] // 2]
            combined = torch.cat([half, half], dim=0)                        # [2, 64]
            value, t_dtype = model_timestep(t, conv)
            t_batch = torch.full((combined.shape[0],), value, dtype=getattr(torch, t_dtype), device=device)    # [2]
            eps = self._head_forward(combined.to(dtype), t_batch, cond)      # [2, 64]
            cond_eps, uncond_eps = torch.split(eps, eps.shape[0] // 2, dim=0)
            # CFG guidance via the unified CFGEngine (single formula authority), signed as the head declares.
            half_eps = signed_prediction(
                CFGEngine.apply_guidance(
                    cond_eps, uncond_eps,
                    step_guidance_scale(conv["guidance_schedule"], cfg_scale, step, float(t), ddpm_steps),
                    conv["cfg_formula"]), conv)
            eps = torch.cat([half_eps, half_eps], dim=0)
            speech = scheduler.step(eps, speech)
        return speech[: speech.shape[0] // 2]                                # [1, 64]

    def _build_scheduler(self):
        """The diffusion head's scheduler, the class and configuration the container declares
        (`shared_steps.declared_scheduler_config`)."""
        from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory
        return SchedulerFactory.create(*declared_scheduler_config(
            self.ctx.pkg.cache_path, self.ctx.pkg.manifest.get("model_name") or ""))

    # ─── Component invocations (direct executor.run for full input control) ────

    def _head_forward(self, noisy_images, timesteps, condition) -> torch.Tensor:
        out = self.ctx.executors[self._parts.diffusion_head].run(
            {"noisy_images": noisy_images, "timesteps": timesteps, "condition": condition}
        )
        return sole_output(out, self._parts.diffusion_head)

    def _connector(self, comp_name, x, device) -> torch.Tensor:
        """[B,T,D] -> [B,T,H], the creator's connectors' own form."""
        executor = self.ctx.executors[comp_name]
        out = executor.run({sole_input_name(executor, comp_name): x.to(
            device=device, dtype=self.ctx.compute_dtype(comp_name))})
        return sole_output(out, comp_name)

    # ─── Helpers ───────────────────────────────────────────────────────────────
