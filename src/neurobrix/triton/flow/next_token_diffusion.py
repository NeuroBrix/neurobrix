"""Triton NextTokenDiffusion Flow - zero-torch VibeVoice TTS.

Port of pytorch/core/flow/next_token_diffusion.py to the Tensor + Triton substrate
(R33). Same algorithm: an autoregressive LM emits a control token per step
(speech_start / speech_end / speech_diffusion / eos); on every speech_diffusion
token a small DPM-Solver++ v-prediction head samples one acoustic latent
conditioned on the LM hidden state; the acoustic tokenizer decodes that latent to
its chunk of waveform and the semantic tokenizer encodes the chunk, each a causal
stream that carries the open speech segment's states from step to step and starts
afresh after speech_end, as the creator's loop does (modeling_vibevoice_inference.py
L541-545); the acoustic+semantic connectors fuse the two into the embedding fed
back to the LM.
The final 24 kHz waveform is the concatenation of the per-step chunks.

Zero torch: the heavy compute (LM forward, diffusion head, acoustic/semantic
tokenizers, connectors) runs through the component graphs as Tensor; the
diffusion sampler is the zero-torch scheduler the container declares + the
`TritonCFGEngine` guidance formula; init noise is the run stream's next draw.
numpy is used only for CPU coordination glue
(prompt assembly, embedding-table lookups, scalar latent scaling) exactly as the
sibling triton/flow/tts_llm.py does - numpy is not torch and never touches the
GPU compute path.

CFG mirrors the compiled engine: a prompt-free negative LM context, reopened on
every speech_start and run on the speech_diffusion steps only, takes there the
embedding the step before fed the LM; the batch=2 head output is split into cond/uncond and combined
via `uncond + scale*(cond - uncond)`. The head formula's neutral scale disables it (cfg_steps.NEUTRAL_SCALE).
"""

import time
from functools import cached_property
import numpy as np
from typing import Any, Dict, List, Optional

import nbxtensor
from nbxtensor import DType, Tensor
from nbxtensor.memory import parse_device_idx, release_flow_memory
from neurobrix.core.cfg_steps import NEUTRAL_SCALE   # amendment 14: one pass at the formula's neutral scale
from neurobrix.triton import run_stream
from neurobrix.triton.scheduler.factory import TritonSchedulerFactory
from neurobrix.triton.cfg.engine import TritonCFGEngine

# The rule and its history live in core.runtime_values.
from neurobrix.core.runtime.lm_facts import NextTokenParts, head_component, lm_component, next_token_parts, token_table
from neurobrix.triton.flow.logits_head import LogitsHead
from neurobrix.triton.flow.table_gather import TokenRows, align_to_device
from neurobrix.core.flow.shared_steps import (   # both branches
    _require_default, declared_scheduler_config, sole_input_name, sole_output, speech_latent_facts)
from neurobrix.triton.flow.prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.flow.base import ComponentFlowHandler   # the executor's four component callables, both branches
import logging
from neurobrix import decode_progress
from neurobrix.core.flow.audio_utils import most_spoken_steps, speech_diffusion_ids
from neurobrix.core.flow.speaker_voices import SpokenScript, spoken_script, voice_draws
from nbxtensor import device as _nbx_device
from neurobrix.triton import census as _triton_census   # the shadow's pace and extent walk (the Triton branch's census)
_log = logging.getLogger(__name__)


def _to_numpy(t) -> np.ndarray:
    if isinstance(t, Tensor):
        return t.to(DType.float32).numpy() if t.nbx_dtype != DType.float32 else t.numpy()
    if hasattr(t, "numpy"):
        return t.numpy()
    return np.asarray(t)


_WHERE = "next_token_diffusion runtime/defaults.json"


def control_token_ids(tok, defaults):
    """(speech start, speech end, speech diffusion, eos, the valid next tokens): the speech ids the container's creator
    facts (contract 2.7.5, amendment 7), EOS and BOS the tokenizer's contract facts (2.3), each refused by name when
    absent. The valid tokens are the rows the flow's constrained logits project on (`_generate_kv`: last hidden @ their
    embedding rows): ONE rule for the flow and the derived census."""
    speech_start_id, speech_end_id, speech_diffusion_id = speech_diffusion_ids(defaults, _WHERE)
    from neurobrix.core.module.tokenizer.contract import facts_of
    facts = facts_of(tok, "next_token_diffusion (triton)")
    eos_token_id = facts.require_one("eos_token_id")
    valid: List[int] = [speech_start_id, speech_end_id, speech_diffusion_id, eos_token_id]
    bos_token_id = facts.bos_token_id     # null at the creator: no BOS row
    if bos_token_id is not None:
        valid.append(int(bos_token_id))
    return speech_start_id, speech_end_id, speech_diffusion_id, eos_token_id, valid


class TritonNextTokenDiffusionEngine(StatesThePrefilledIds, ComponentFlowHandler):
    """Triton-mode VibeVoice next-token-diffusion TTS (Tensor end-to-end)."""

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

    # ─── public entry ──────────────────────────────────────────────────────────
    def execute(self) -> Dict[str, Any]:
        defaults = self.ctx.pkg.defaults
        _nbx_device.select(parse_device_idx(self.ctx.primary_device))

        # Replay v1 capability gate: this flow's per-token/chunk
        # streaming contract exceeds the frozen-plan replay model
        # (2026-08-13 adjudication: five falsified byte-divergence
        # mechanisms on the tokenizer legs - residual filed). Its
        # executors run the normal path until the residual is
        # root-caused.
        for _ex in self.ctx.executors.values():
            _ex._replay_ineligible = True

        tok = self.ctx.modules.get("tokenizer")
        if tok is None:
            raise RuntimeError("ZERO FALLBACK: next_token_diffusion requires a tokenizer module.")

        # ── special token ids (no hardcode: resolved from tokenizer/defaults) ──
        speech_start_id, speech_end_id, speech_diffusion_id, eos_token_id, valid_token_ids = \
            control_token_ids(tok, defaults)
        valid_arr = np.array(valid_token_ids, dtype=np.int64)

        # ── generation / diffusion params (data-driven) ──
        _ov = self.ctx.variable_resolver.resolved
        ddpm_steps = int(_require_default(defaults, "num_inference_steps"))
        _cfg_override = _ov.get("global.guidance_scale")
        cfg_scale = (float(_cfg_override) if _cfg_override is not None
                     else float(_require_default(defaults, "guidance_scale")))
        vae_dim, scaling, bias = speech_latent_facts(
            self.ctx.pkg.cache_path, self._parts.acoustic_tokenizer, self.ctx.pkg.manifest.get("model_name") or "")

        prompt = _ov.get("global.prompt")
        if prompt is None or prompt == "":
            raise RuntimeError("ZERO FALLBACK: next_token_diffusion requires --prompt text.")

        script = spoken_script(tok, self.ctx.pkg.topology, self.ctx.pkg.cache_path, defaults, _ov)
        prompt_ids = script.ids
        max_steps = most_spoken_steps(_ov, defaults, len(prompt_ids), plan=self.ctx.plan)
        _log.debug(f"   [{self._lm}] prompt tokens ({len(prompt_ids)}): ...{prompt_ids[-12:]}")

        voices = script.sounds is not None
        for comp in self._components(voices):
            self._ensure_weights_loaded(comp)

        with self.ctx.open_stream(self._parts.acoustic_tokenizer, (1, 1)) as acoustic, self.ctx.open_stream(
                self._parts.semantic_tokenizer, (acoustic.width("first", 1), acoustic.width("next", 1))) as semantic:
            emitted_tokens, audio_chunks, n_diffusion, step, start = self._generate_kv(
                script, speech_start_id, speech_end_id, speech_diffusion_id, eos_token_id,
                valid_arr, max_steps, ddpm_steps, cfg_scale, vae_dim, scaling, bias, acoustic, semantic)
        elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{self._lm}] {step + 1} steps, {n_diffusion} speech_diffusion tokens in {elapsed:.0f}ms")
        _log.debug(f"   [{self._lm}] emitted histogram: start={emitted_tokens.count(speech_start_id)} "
                   f"diff={emitted_tokens.count(speech_diffusion_id)} end={emitted_tokens.count(speech_end_id)} "
                   f"eos={emitted_tokens.count(eos_token_id)}")

        if not audio_chunks:
            raise RuntimeError(
                "ZERO FALLBACK: next_token_diffusion produced no audio "
                f"(emitted {len(emitted_tokens)} tokens, {n_diffusion} diffusion).")

        waveform = audio_chunks[0] if len(audio_chunks) == 1 else nbxtensor.cat(audio_chunks, -1)  # [1,1,T]
        _log.debug(f"   [Output] waveform {list(waveform.shape)} samples")
        self.ctx.variable_resolver.resolved["global.output_audio"] = waveform

        if not self.ctx.persistent_mode:
            for comp in self._components(voices):
                self._unload_component_weights(comp)
            release_flow_memory(self.ctx.primary_device)

        return self._resolved_with_the_prefilled_ids(prompt_ids)

    def _generate_kv(self, script: SpokenScript, speech_start_id, speech_end_id, speech_diffusion_id,
                     eos_token_id, valid_arr, max_steps, ddpm_steps, cfg_scale, vae_dim,
                     scaling, bias, acoustic, semantic):
        """Decoder plan: the LM as a KV-cached decoder (the autoregressive
        flow's session), one token per step per context, everything on the
        device. The CFG negative context (the open speech segment alone) is a
        second decode BRANCH of the same interceptor (kv_cache.KVBranch), run
        on the speech_diffusion steps only with what the step before fed the
        LM. `acoustic` and `semantic` are the two tokenizers' open
        streams (`temporal_stream_runner.Stream`)."""
        from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
        ar = TritonAutoregressiveHandler(self.ctx, self._execute_component,
                                         self._ensure_weights_loaded, self._unload_component_weights)
        session, prompt_ids = ar._create_session(decode_budget=max_steps), script.ids
        token_rows = TokenRows(self.ctx, self._ensure_weights_loaded, token_table(self.ctx.pkg.topology, self._lm))
        logits_of = self._logits_head()
        _nbx_device.select(parse_device_idx(self.ctx.primary_device))
        use_cfg = cfg_scale != NEUTRAL_SCALE[self._guidance_formula()]
        pos_branch = session.branch_state()
        neg_branch = session.new_branch() if use_cfg else None
        _log.debug(f"   [{self._lm}] next-token-diffusion (max_steps={max_steps}, "
                   f"ddpm_steps={ddpm_steps}, cfg={cfg_scale}), KV-cached decoder"
                   f"{' with a negative branch' if use_cfg else ''}...")
        start = time.perf_counter()
        emitted_tokens: List[int] = []
        audio_chunks: List[Tensor] = []
        n_diffusion = 0
        step = -1
        ids = lambda xs: Tensor.from_numpy(np.asarray([xs], dtype=np.int64))      # [1, len(xs)]
        # what the step before this one fed the LM (the prompt ends on speech_start), and whether the negative context
        # reopens on it: the creator empties it at every speech_start (modeling_vibevoice_inference.py L547-564)
        fed_token, fed_embed, neg_reopens = speech_start_id, None, True
        embeds = self._with_the_voices(script, lambda: token_rows([prompt_ids]), scaling, bias)
        last_hidden = self._last_hidden(session.prefill(ids(prompt_ids), 1, ids=prompt_ids, embeds=embeds))   # [1,H]
        seq, dummy = len(prompt_ids), ids([0])
        for step in range(max_steps):
            # the creator's constraint (VibeVoiceTokenConstraintProcessor): every other token's score is minus infinity
            logits = _to_numpy(logits_of(last_hidden.unsqueeze(1)))[0, -1]                    # [vocabulary]
            next_token = int(valid_arr[int(np.argmax(logits[valid_arr]))])
            from neurobrix.kernels import census as _census
            if _census.active():
                # A shadow's constrained argmax picks one control token and keeps picking it (`start=0 diff=0 end=2048`), so the branch that
                # COMPUTES is never entered and the census harvests none of its keys. The
                # shadow announces the start once, then takes the diffusion branch.
                next_token = speech_start_id if step == 0 else speech_diffusion_id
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
            next_embed = token_rows([[next_token]])                              # [1,1,H]
            if next_token == speech_diffusion_id:
                n_diffusion += 1
                pos_cond = last_hidden
                neg_cond = pos_cond
                if use_cfg:
                    session.use_branch(neg_branch)
                    neg_cond = self._last_hidden(session.prefill(ids([fed_token]), 1) if neg_reopens
                                                 else session.decode_step(dummy, inputs_embeds=fed_embed))   # [1,H]
                    session.use_branch(pos_branch)
                    neg_reopens = False
                speech_latent = self._sample_speech_tokens(
                    pos_cond, neg_cond, cfg_scale, ddpm_steps, vae_dim)         # Tensor [1,vae]
                latent_np = _to_numpy(speech_latent)                                          # [1,vae]
                scaled_np = (latent_np / scaling - bias)[:, :, np.newaxis]                    # [1,vae,1]
                chunk = acoustic.step({acoustic.input_name: Tensor.from_numpy(scaled_np.astype(np.float32))})
                audio_chunks.append(decode_progress.emit_sound(chunk, _to_numpy))             # [1,1,samples]
                acoustic_embed = self._connector(self._parts.acoustic_connector, latent_np[:, np.newaxis, :])      # [1,1,H]
                # the encoder's run takes its input over: it is handed a copy of the chunk kept as audio
                features = semantic.step({semantic.input_name: chunk.clone()})                # [1,1,sem]
                semantic_embed = self._connector(self._parts.semantic_connector, _to_numpy(features))      # [1,1,H]
                next_embed = nbxtensor.add(acoustic_embed, align_to_device(semantic_embed, acoustic_embed))  # [1,1,H]
            if next_token == speech_end_id:                       # the segment is closed: the next one opens its own
                acoustic.restart()
                semantic.restart()
            last_hidden = self._last_hidden(session.decode_step(dummy, inputs_embeds=next_embed))
            fed_token, fed_embed, neg_reopens = next_token, next_embed, neg_reopens or next_token == speech_start_id
            seq += 1
            if _census.active():
                # Walked by the key classes of the context length, not step by step: the
                # decoder's counters move past the positions whose keys this step already
                # produced (triton/census.py::pace, 0 on a live run).
                _skip = min(_triton_census.pace(int(seq)), max(0, max_steps - len(emitted_tokens)))
                if _skip:
                    _kvw = getattr(session, "kv_wrapper", None)
                    if _kvw is not None and hasattr(_kvw, "skip_positions"):
                        _kvw.skip_positions(_skip)
                    seq += _skip
                    emitted_tokens.extend([next_token] * _skip)
                    if len(emitted_tokens) >= max_steps:
                        break
        return emitted_tokens, audio_chunks, n_diffusion, step, start

    @staticmethod
    def _last_hidden(hidden: Tensor) -> Tensor:
        """[B,S,H] -> the last position [B,H], contiguous, on the device."""
        if hidden.ndim == 3:
            return hidden.select(1, hidden.shape[1] - 1).contiguous()
        return hidden.contiguous()

    def _with_the_voices(self, script: SpokenScript, rows_of_the_ids, scaling: float, bias: float) -> Optional[Tensor]:
        """The prompt's rows [1,S,H], a voice's own in its places; None for a prompt without a voice. The creator encodes
        the voices as one batch, then draws them around their means: one normal a voice for how far, one a number."""
        if script.sounds is None:
            return None
        name, embeds = self._parts.acoustic_encoder, rows_of_the_ids()
        executor, (drawn_in, scale) = self.ctx.executors[name], voice_draws(self.ctx.pkg.topology, self.ctx.pkg.cache_path, name)
        mean = _to_numpy(sole_output(executor.run({sole_input_name(executor, name): Tensor.from_numpy(script.sounds)}), name))
        far = _to_numpy(run_stream.normal((len(mean),), getattr(DType, drawn_in))) * np.float32(scale)
        latents = mean + far[:, None, None] * _to_numpy(run_stream.normal(mean.shape, getattr(DType, drawn_in)))      # [voices, frames, vae]
        rows = align_to_device(self._connector(self._parts.acoustic_connector, (latents + np.float32(bias)) * np.float32(scaling)), embeds)
        pieces, read, places = [], 0, iter(script.places)
        for voice, count in enumerate(script.frames):
            first = next(places)
            pieces += [embeds[:, read:first], rows[voice:voice + 1, :count].to(embeds.nbx_dtype)]
            read = first + count
            for _ in range(count - 1):
                next(places)
        return nbxtensor.cat([*pieces, embeds[:, read:]], 1)

    # ─── diffusion sampling (Tensor + zero-torch scheduler/CFG) ─────────────
    def _sample_speech_tokens(self, pos_cond_np, neg_cond_np, cfg_scale, ddpm_steps, vae_dim) -> Tensor:
        # the class and configuration the container declares (`shared_steps.declared_scheduler_config`)
        sched = TritonSchedulerFactory.create(*declared_scheduler_config(
            self.ctx.pkg.cache_path, self.ctx.pkg.manifest.get("model_name") or ""))
        sched.set_timesteps(ddpm_steps)

        if isinstance(pos_cond_np, Tensor):                               # the KV path: conditions on the device
            cond_nbx = nbxtensor.cat([pos_cond_np.to(DType.float32).contiguous(),
                                      neg_cond_np.to(DType.float32).contiguous()], 0)  # [2,H]
        else:
            cond_nbx = Tensor.from_numpy(np.concatenate([pos_cond_np, neg_cond_np], axis=0).astype(np.float32))  # [2,H]
        # The creator draws both rows of a token's noise from its one generator, token after token.
        speech = run_stream.normal((2, vae_dim), getattr(DType, sched.noise_dtype), cond_nbx.device).to(
            getattr(DType, sched.latents_dtype))                             # [2,vae]

        from neurobrix.core.cfg_steps import step_guidance_scale
        from neurobrix.core.runtime.resolution.denoiser_step import model_timestep, signed_prediction
        conv = self._step_convention()
        for step, t in enumerate(sched.timesteps):
            half = speech[:1]                                                # [1,vae]
            combined = nbxtensor.cat([half, half], 0)                        # [2,vae]
            value, t_dtype = model_timestep(t, conv)
            t_batch = Tensor.from_numpy(np.array([value, value], dtype=t_dtype))     # [2]
            eps = self._head_forward(combined.to(DType.float32), t_batch, cond_nbx)  # [2,vae]
            cond_eps = eps[:1]
            uncond_eps = eps[1:2]
            half_eps = signed_prediction(
                TritonCFGEngine.apply_guidance(
                    cond_eps, uncond_eps,
                    step_guidance_scale(conv["guidance_schedule"], cfg_scale, step, float(t), ddpm_steps),
                    conv["cfg_formula"]), conv)
            eps_full = nbxtensor.cat([half_eps, half_eps], 0)                # [2,vae]
            speech = sched.step(eps_full, speech)
        return speech[:1]                                                    # [1,vae]

    # ─── component invocations (executor.run, Tensor in/out) ────────────────
    def _head_forward(self, noisy_images, timesteps, condition) -> Tensor:
        out = self.ctx.executors[self._parts.diffusion_head].run(
            {"noisy_images": noisy_images, "timesteps": timesteps, "condition": condition})
        return sole_output(out, self._parts.diffusion_head)

    def _connector(self, comp_name, x_np) -> Tensor:
        """[B,T,D] -> [B,T,H], the creator's connectors' own form."""
        executor = self.ctx.executors[comp_name]
        out = executor.run({sole_input_name(executor, comp_name): Tensor.from_numpy(x_np.astype(np.float32))})
        return sole_output(out, comp_name)
