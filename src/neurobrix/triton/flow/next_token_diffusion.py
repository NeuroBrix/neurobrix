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
diffusion sampler is the zero-torch `TritonDPMSolverPPScheduler` + the
`TritonCFGEngine` guidance formula; init noise comes from a seeded numpy RNG
uploaded as an Tensor. numpy is used only for CPU coordination glue
(prompt assembly, embedding-table lookups, scalar latent scaling) exactly as the
sibling triton/flow/tts_llm.py does - numpy is not torch and never touches the
GPU compute path.

CFG mirrors the compiled engine: a prompt-free negative LM context, reopened on
every speech_start and run on the speech_diffusion steps only, takes there the
embedding the step before fed the LM; the batch=2 head output is split into cond/uncond and combined
via `uncond + scale*(cond - uncond)`. The head formula's neutral scale disables it (cfg_steps.NEUTRAL_SCALE).
"""

import time
import numpy as np
from typing import Any, Dict, List

import nbxtensor
from nbxtensor import DType, Tensor
from nbxtensor.memory import parse_device_idx, release_flow_memory
from neurobrix.core.cfg_steps import NEUTRAL_SCALE   # amendment 14: one pass at the formula's neutral scale
from neurobrix.triton.scheduler.factory import TritonSchedulerFactory
from neurobrix.triton.cfg.engine import TritonCFGEngine

# The rule and its history live in core.runtime_values.
from neurobrix.core.runtime_values import max_tokens_of, window_bound
from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.flow.shared_steps import (   # both branches
    _require_default, declared_scheduler_config, encode_nopad, sole_input_name, speech_latent_facts)
from neurobrix.triton.flow.prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.flow.base import ComponentFlowHandler   # the executor's four component callables, both branches
import logging
from neurobrix.core.flow.audio_utils import (refuses_a_cloned_voice_without_its_clip, speech_diffusion_ids,
                                              speech_diffusion_prompt_ids)
from nbxtensor import device as _nbx_device
from neurobrix.triton.dtype import out_of_graph_store_half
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


def speaker_prompt_ids(tok, prompt: str, defaults) -> List[int]:
    """The LM's prompt context, the creator processor's (`speech_diffusion_prompt_ids`, contract 2.7.5): the flow
    prefills it; the derived census keys its length from here."""
    return speech_diffusion_prompt_ids(
        lambda text, add_special: encode_nopad(tok, text, add_special=add_special), defaults, prompt, _WHERE)


class TritonNextTokenDiffusionEngine(StatesThePrefilledIds, ComponentFlowHandler):
    """Triton-mode VibeVoice next-token-diffusion TTS (Tensor end-to-end)."""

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

    # ─── public entry ──────────────────────────────────────────────────────────
    @refuses_a_cloned_voice_without_its_clip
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
        _seed = _ov.get("global.seed")
        self._rng = np.random.RandomState(int(_seed) if _seed is not None else 0)
        vae_dim, scaling, bias = speech_latent_facts(
            self.ctx.pkg.cache_path, self.ACOUSTIC_TOK, self.ctx.pkg.manifest.get("model_name") or "")

        prompt = _ov.get("global.prompt")
        if prompt is None or prompt == "":
            raise RuntimeError("ZERO FALLBACK: next_token_diffusion requires --prompt text.")

        prompt_ids = speaker_prompt_ids(tok, prompt, defaults)
        # The bound: the request's, else the container's; a null (the creator decodes to the window) is the window
        # the prompt leaves, tightened by the creator's max_length_times (contract 2.7.3/2.7.5, amendment 7)
        max_steps = int(max_tokens_of(_ov, defaults, open_bound=lambda: window_bound(
            defaults, len(prompt_ids),
            times=read_fact(defaults, "max_length_times", where=_WHERE, kind=int))))
        _log.debug(f"   [{self.LM}] prompt tokens ({len(prompt_ids)}): ...{prompt_ids[-12:]}")

        for comp in (self.LM, self.HEAD, self.ACOUSTIC_TOK, self.SEMANTIC_TOK,
                     self.ACOUSTIC_CONN, self.SEMANTIC_CONN):
            self._ensure_weights_loaded(comp)

        import os as _os_ntd
        with self.ctx.open_stream(self.ACOUSTIC_TOK, (1, 1)) as acoustic, self.ctx.open_stream(
                self.SEMANTIC_TOK, (acoustic.width("first", 1), acoustic.width("next", 1))) as semantic:
            emitted_tokens, audio_chunks, n_diffusion, step, _vv_latents, start = self._generate_kv(
                prompt_ids, speech_start_id, speech_end_id, speech_diffusion_id, eos_token_id,
                valid_arr, max_steps, ddpm_steps, cfg_scale, vae_dim, defaults, scaling, bias, acoustic, semantic)
        _vv_dump_path = _os_ntd.environ.get("NBX_VV_DUMP_LATENTS", "")
        elapsed = (time.perf_counter() - start) * 1000
        if _vv_dump_path and _vv_latents:
            np.save(_vv_dump_path, np.stack(_vv_latents))
            _log.debug(f"   [VV-DIAG] dumped {len(_vv_latents)} first-K latents → {_vv_dump_path}")
        _log.debug(f"   [{self.LM}] {step + 1} steps, {n_diffusion} speech_diffusion tokens in {elapsed:.0f}ms")
        _log.debug(f"   [{self.LM}] emitted histogram: start={emitted_tokens.count(speech_start_id)} "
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
            for comp in (self.LM, self.HEAD, self.ACOUSTIC_TOK, self.SEMANTIC_TOK,
                         self.ACOUSTIC_CONN, self.SEMANTIC_CONN):
                self._unload_component_weights(comp)
            release_flow_memory(self.ctx.primary_device)

        return self._resolved_with_the_prefilled_ids(prompt_ids)

    def _generate_kv(self, prompt_ids, speech_start_id, speech_end_id, speech_diffusion_id,
                     eos_token_id, valid_arr, max_steps, ddpm_steps, cfg_scale, vae_dim,
                     defaults, scaling, bias, acoustic, semantic):
        """Decoder plan: the LM as a KV-cached decoder (the autoregressive
        flow's session), one token per step per context, everything on the
        device. The CFG negative context (the open speech segment alone) is a
        second decode BRANCH of the same interceptor (kv_cache.KVBranch), run
        on the speech_diffusion steps only with what the step before fed the
        LM. The embedding table never leaves the device: the constrained
        argmax is a [1,H]x[H,n_valid] matmul on the device over the valid
        tokens' rows. `acoustic` and `semantic` are the two tokenizers' open
        streams (`temporal_stream_runner.Stream`)."""
        from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
        import os as _os_vv
        _vv_dump_path = _os_vv.environ.get("NBX_VV_DUMP_LATENTS", "")
        _vv_dump_k = int(_os_vv.environ.get("NBX_VV_DUMP_K", "4"))
        _vv_latents: list = []
        ar = TritonAutoregressiveHandler(self.ctx, self._execute_component,
                                         self._ensure_weights_loaded, self._unload_component_weights)
        session = ar._create_session({"lm_component": self.LM})
        executor = self.ctx.executors[self.LM]
        embed_w = executor.get_embed_tokens()
        if embed_w is None:
            raise RuntimeError("ZERO FALLBACK: could not locate tied embed weight in language_model.")
        _nbx_device.select(parse_device_idx(self.ctx.primary_device))
        valid_rows = nbxtensor.nn.functional.embedding(Tensor.from_numpy(np.asarray(valid_arr, dtype=np.int64)), embed_w)  # [n_valid, H]
        valid_rows_t = valid_rows.to(DType.float32).transpose(0, 1).contiguous()                     # [H, n_valid]
        use_cfg = cfg_scale != NEUTRAL_SCALE[self._guidance_formula()]
        pos_branch = session.branch_state()
        neg_branch = session.new_branch() if use_cfg else None
        _log.debug(f"   [{self.LM}] next-token-diffusion (max_steps={max_steps}, "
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
        last_hidden = self._last_hidden(session.prefill(ids(prompt_ids), 1))              # [1,H]
        seq = len(prompt_ids)
        dummy = ids([0])
        for step in range(max_steps):
            logits = nbxtensor.matmul(last_hidden.to(DType.float32), valid_rows_t,
                                      contract_half=out_of_graph_store_half())         # [1, n_valid]
            next_token = int(valid_arr[int(nbxtensor.argmax(logits, dim=-1).item())])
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
                _log.debug(f"   [{self.LM}] step {step}: tok={_tname} "
                           f"(diff_so_far={n_diffusion}, seq={seq})")
            if next_token == eos_token_id:
                break
            next_embed = nbxtensor.nn.functional.embedding(ids([next_token]), embed_w)                              # [1,1,H]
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
                    pos_cond, neg_cond, cfg_scale, ddpm_steps, vae_dim, defaults)         # Tensor [1,vae]
                latent_np = _to_numpy(speech_latent)                                          # [1,vae]
                if _vv_dump_path and n_diffusion <= _vv_dump_k:
                    _vv_latents.append(latent_np.astype(np.float32).reshape(-1))
                scaled_np = (latent_np / scaling - bias)[:, :, np.newaxis]                    # [1,vae,1]
                chunk = acoustic.step({acoustic.input_name: Tensor.from_numpy(scaled_np.astype(np.float32))})
                audio_chunks.append(chunk)                                                    # [1,1,samples]
                acoustic_embed = self._connector(self.ACOUSTIC_CONN, latent_np[:, np.newaxis, :])      # [1,1,H]
                # the encoder's run takes its input over: it is handed a copy of the chunk kept as audio
                features = semantic.step({semantic.input_name: chunk.clone()})                # [1,1,sem]
                semantic_embed = self._connector(self.SEMANTIC_CONN, _to_numpy(features))      # [1,1,H]
                next_embed = nbxtensor.add(acoustic_embed, semantic_embed)                    # [1,1,H]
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
        return emitted_tokens, audio_chunks, n_diffusion, step, _vv_latents, start

    @staticmethod
    def _last_hidden(hidden: Tensor) -> Tensor:
        """[B,S,H] -> the last position [B,H], contiguous, on the device."""
        if hidden.ndim == 3:
            return hidden.select(1, hidden.shape[1] - 1).contiguous()
        return hidden.contiguous()

    # ─── diffusion sampling (Tensor + zero-torch scheduler/CFG) ─────────────
    def _sample_speech_tokens(self, pos_cond_np, neg_cond_np, cfg_scale, ddpm_steps, vae_dim, defaults) -> Tensor:
        # the class and configuration the container declares (`shared_steps.declared_scheduler_config`)
        sched = TritonSchedulerFactory.create(declared_scheduler_config(
            self.ctx.pkg.cache_path, self.ctx.pkg.manifest.get("model_name") or ""))
        sched.set_timesteps(ddpm_steps)

        if isinstance(pos_cond_np, Tensor):                               # the KV path: conditions on the device
            cond_nbx = nbxtensor.cat([pos_cond_np.to(DType.float32).contiguous(),
                                      neg_cond_np.to(DType.float32).contiguous()], 0)  # [2,H]
        else:
            cond_nbx = Tensor.from_numpy(np.concatenate([pos_cond_np, neg_cond_np], axis=0).astype(np.float32))  # [2,H]
        speech = Tensor.from_numpy(self._rng.standard_normal((2, vae_dim)).astype(np.float32))               # [2,vae]

        from neurobrix.core.runtime.resolution.denoiser_step import (
            declared_timestep_dtype, model_timestep, signed_prediction, timestep_in)
        conv = self._step_convention()
        t_dtype = declared_timestep_dtype(self.ctx.pkg.cache_path, self.HEAD)
        for i, t in enumerate(sched.timesteps):
            half = speech[:1]                                                # [1,vae]
            combined = nbxtensor.cat([half, half], 0)                        # [2,vae]
            t_val = model_timestep(timestep_in(t_dtype, float(sched._ts_np[i])), conv)
            t_batch = Tensor.from_numpy(np.array([t_val, t_val], dtype=np.float32))  # [2]
            eps = self._head_forward(combined, t_batch, cond_nbx)            # [2,vae]
            cond_eps = eps[:1]
            uncond_eps = eps[1:2]
            half_eps = signed_prediction(
                TritonCFGEngine.apply_guidance(cond_eps, uncond_eps, cfg_scale, conv["cfg_formula"]), conv)
            eps_full = nbxtensor.cat([half_eps, half_eps], 0)                # [2,vae]
            out = sched.step(eps_full, t, speech)
            speech = out["prev_sample"] if isinstance(out, dict) else out
        return speech[:1]                                                    # [1,vae]

    # ─── component invocations (executor.run, Tensor in/out) ────────────────
    def _head_forward(self, noisy_images, timesteps, condition) -> Tensor:
        out = self.ctx.executors[self.HEAD].run(
            {"noisy_images": noisy_images, "timesteps": timesteps, "condition": condition})
        return self._require(out, self.HEAD)

    def _connector(self, comp_name, x_np) -> Tensor:
        """[B,T,D] -> [B,T,H], the creator's connectors' own form."""
        executor = self.ctx.executors[comp_name]
        out = executor.run({sole_input_name(executor, comp_name): Tensor.from_numpy(x_np.astype(np.float32))})
        return self._require(out, comp_name)

    # ─── helpers ───────────────────────────────────────────────────────────────
    def _require(self, out, comp_name: str) -> Tensor:
        t = self._primary(out)
        if t is None:
            raise RuntimeError(f"ZERO FALLBACK: {comp_name} produced no tensor output.")
        return t

    @staticmethod
    def _primary(out):
        if isinstance(out, Tensor):
            return out
        if isinstance(out, dict):
            for k in ("last_hidden_state", "output", "output_0"):
                if k in out and isinstance(out[k], Tensor):
                    return out[k]
            for v in out.values():
                if isinstance(v, Tensor):
                    return v
            return None
        return out
