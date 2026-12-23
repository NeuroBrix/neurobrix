"""Generative-speech leg, CFM class (P-OMNI-GEN model 3/3) - triton
engines (R33-pure).

Mirror of core/flow/speech_cfm.py over the SAME flow.speech contract and
the SAME component graphs - Tensor end-to-end, zero torch (R33). The
engines share BOTH seeded frontiers (nbxtensor/random/seeded_draw.py): the codec
draws (draw_chattts) and the CFM initial noise (seeded_gaussian) come
from one CPU fp64/np source, so codes and latents are byte-coupled
across engines; only the per-op numeric field differs (the Ming
iterative-process closure class: per-engine byte-determinism, never
cross-engine byte equality).

Structure is the compiled leg's, section for section:

  1. tts span over full_ids (python ints - engine-agnostic)
  2. condition: additive merge emb_text(ids) + L2norm(projector(hidden))
     - wrappers + Tensor operators, no torch
  3. codec AR, full-context re-run per step (the validated omni brick:
     component forwards hold no KV session between calls)
  4. token2wav (the public `token2wav`, which the speech-token TTS flow
     calls alone): per-speaker constants (package safetensors, numpy
     boundary) → flow_encoder → CFM Euler on the t_scheduler grid with
     batch-2 CFG (vendor combine (1+r)·c − r·u) → mel slice → vocoder
  5. waveform to resolved["global.output_audio"] (NBX fp32; the
     tts_llm/omni triton store idiom)

The contract readers (steps, schedule, finalize, speaker) are the
pure ones of core/flow/speech_cfm.py, which both branches share.

Every quantity comes from topology.flow.speech / pkg.defaults - no
model names, no literals (ZERO FALLBACK on missing contract keys).
"""

import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

import nbxtensor
from nbxtensor import DType, Tensor
from nbxtensor.random import SeededDrawStream, seeded_gaussian
from nbxtensor.memory import needs_move, transfer_tensor
from neurobrix.core.runtime.run_seed import seed_of
from neurobrix.core.flow.base import FlowLeg   # the leg's engine, ctx and resolver, both branches
from neurobrix.core.runtime.resolution.denoiser_step import creator_timestep_dtype, timestep_in
from neurobrix.core.flow.speech_cfm import (   # the token2wav contract's pure readers, both branches
    ENCODER_PROMPT_INPUT, backbone_extent, causal_backbone_max_positions, cfm_steps, cfm_time_grid, dump_leg, encoder_trim, graph_input_names,
    is_causal_backbone_dag, speaker_key, speech_contract, start_noise, watermarked,
)
from neurobrix.core.runtime.speech_model import spoken_samples
from neurobrix.core.flow.speech_ref_dsp import COPIED, ReferenceVoice, bound_inputs, reference_encoder, reference_voice, token_mel_inputs
from neurobrix.triton.flow.speech import _require
import logging
_log = logging.getLogger(__name__)


class SpeechCFMLeg(FlowLeg):
    """Triton-engine CFM speech leg over the flow.speech contract."""

    _dev: int = 0   # bound to lm_hidden's device in run(), to the caller's in token2wav()

    # ── component plumbing (dual-write + run, omni-leg idiom) ──

    def _run(self, comp: str, _direct: bool = False, **inputs):
        self.engine._ensure_weights_loaded(comp)
        if _direct:
            raw = self.ctx.executors[comp].run(self._at_component_dtype(comp, inputs))
            out_t = next(iter(raw.values())) if isinstance(raw, dict) else (raw[0] if isinstance(raw, (tuple, list)) else raw)
            if isinstance(self._dev, int) and needs_move(out_t, self._dev):
                out_t = transfer_tensor(out_t, self._dev)
            return out_t
        for name, val in self._at_component_dtype(comp, inputs).items():
            self.resolved[f"{comp}.{name}"] = val
            self.resolved[f"global.{name}"] = val
        self.engine._execute_component(comp, "forward", None)
        out = self.engine._get_component_output(comp)
        if out is None:
            raise RuntimeError(f"ZERO FALLBACK: {comp} produced no output.")
        if needs_move(out, self._dev):
            out = transfer_tensor(out, self._dev)
        # Multi-output components (flow_encoder h+spk(+conds), hift wav+source):
        # OutputExtractor stores output_1..N aliases alongside output_0.
        extras = []
        i = 1
        while isinstance(self.resolved.get(f"{comp}.output_{i}"), Tensor):
            e = self.resolved[f"{comp}.output_{i}"]
            if needs_move(e, self._dev):
                e = transfer_tensor(e, self._dev)
            extras.append(e)
            i += 1
        return (out, *extras) if extras else out

    def _load_speaker_constants_np(self) -> Dict[str, np.ndarray]:
        from pathlib import Path
        from safetensors import safe_open
        base = Path(self.ctx.pkg.cache_path
                    if hasattr(self.ctx.pkg, "cache_path")
                    else self.ctx.pkg.path)
        asset = base / "runtime" / "speech_constants.safetensors"
        if not asset.exists():
            raise RuntimeError(
                "ZERO FALLBACK: runtime/speech_constants.safetensors absent"
                " - rebuild with the speech contract (speaker constants).")
        out: Dict[str, np.ndarray] = {}
        with safe_open(str(asset), framework="np") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
        return out

    # ── the leg ──

    def _extract_tts_span(self, sp, full_ids: List[int], lm_hidden: Tensor):
        """The final tts-bos..tts-eos span: its ids and the LM's hidden rows [T, H_llm]."""
        tts_bos = int(_require(sp, "tts_bos_token_id", "tts span"))
        tts_eos = int(_require(sp, "tts_eos_token_id", "tts span"))
        _bos_pos = [i for i, t in enumerate(full_ids) if t == tts_bos]
        if not _bos_pos:
            raise RuntimeError(
                "ZERO FALLBACK: no tts-bos marker in the sequence - the "
                "audio-mode prompt assembly must append it (contract "
                "tts_bos_token_id).")
        lo = _bos_pos[-1] + 1
        hi = next((i for i in range(lo, len(full_ids))
                   if full_ids[i] == tts_eos), None)
        if hi is None:
            hi = len(full_ids)
            from neurobrix.core.module.tokenizer.contract import facts_of
            _eos_set = facts_of(self.ctx.modules.get("tokenizer"), "speech_cfm (triton)").eos_token_id
            _eos_set = set(_eos_set if isinstance(_eos_set, (list, tuple))
                           else [_eos_set])
            while hi > lo and full_ids[hi - 1] in _eos_set:
                hi -= 1
        if hi <= lo:
            raise RuntimeError(
                "ZERO FALLBACK: empty tts span - the LM generated no "
                "speakable text between the tts markers.")
        if int(lm_hidden.shape[1]) < hi:
            raise RuntimeError(
                f"ZERO FALLBACK: the final decode forward covers "
                f"{int(lm_hidden.shape[1])} positions but the tts span "
                f"ends at {hi} - hidden rows unavailable.")
        _log.debug(f"   [speech_cfm:triton] tts span [{lo}:{hi}) - "
                   f"{hi - lo} tokens")
        return full_ids[lo:hi], lm_hidden[0, lo:hi].contiguous()

    def _build_speech_prefix(self, sp, comps, span_ids: List[int], span_hidden: Tensor):
        """The additive text + L2norm(projected hidden) condition, then the [text_eos, audio_bos] embeds."""
        audio_bos = int(_require(sp, "audio_bos_token_id", "prefix ids"))
        text_eos = int(_require(sp, "text_eos_token_id", "prefix ids"))
        norm_proj = bool(_require(sp, "normalize_projected_hidden",
                                  "condition"))
        c_temb = _require(comps, "text_embedding", "speech components")
        c_hproj = _require(comps, "hidden_projection", "speech components")
        _ids_t = Tensor.from_numpy(
            np.asarray([span_ids], dtype=np.int64), device=self._dev)
        text_emb = self._run(c_temb, input=_ids_t)          # [1, T, H]
        proj = self._run(c_hproj,
                         audio_features=span_hidden)
        if len(proj.shape) == 2:
            proj = proj.reshape((1,) + tuple(proj.shape))   # [1, T, H]
        if norm_proj:
            # F.normalize(p=2, dim=-1) mirror: x / max(||x||2, eps).
            pf = proj.to(DType.float32)
            nrm = nbxtensor.sqrt(nbxtensor.sum(pf * pf, dim=-1, keepdim=True))
            nrm = nbxtensor.clamp(nrm, min=1e-12)
            proj = pf / nrm
        merged = text_emb.to(DType.float32) \
            + proj.to(DType.float32)                     # [1, T, H]
        _fix_t = Tensor.from_numpy(
            np.asarray([[text_eos, audio_bos]], dtype=np.int64), device=self._dev)
        fix_emb = self._run(c_temb, input=_fix_t)           # [1, 2, H]
        return nbxtensor.cat(
            [merged, fix_emb.to(DType.float32)], dim=1)

    def _run_codec_backbone_step(
        self, c_bb: str, context: Tensor, use_buckets: bool,
        pos_cache: Dict[int, Tensor], max_pos: int | None = None,
    ) -> Tensor:
        """Run one codec AR backbone step with optional power-of-two causal bucketing."""
        seq_len = int(context.shape[1])
        bucket = backbone_extent(seq_len, use_buckets, max_pos)
        if bucket > seq_len:
            pad = nbxtensor.zeros(
                (int(context.shape[0]), bucket - seq_len, int(context.shape[2])),
                dtype=context.dtype,
                device=self._dev,
            )
            feed = nbxtensor.cat([context, pad], dim=1)
        else:
            feed = context
        pos = pos_cache.get(bucket)
        if pos is None:
            pos = Tensor.from_numpy(
                np.arange(bucket, dtype=np.int64).reshape(1, -1), device=self._dev)
            if use_buckets:
                pos_cache[bucket] = pos
        hidden = self._run(c_bb, inputs_embeds=feed, position_ids=pos)
        return hidden[:, seq_len - 1 : seq_len].contiguous()

    def _generate_codec_codes(self, sp, comps, prefix: Tensor, seed: int) -> List[int]:
        """The codes the ChatTTS-class draw of the request's seed gives (shared seeded frontier), at least
        `min_new_token` of them."""
        codec_eos = int(_require(sp, "codec_eos_token_id", "codec eos"))
        min_new = int(_require(sp, "min_new_token", "AR bounds"))
        max_new = int(_require(sp, "max_new_token", "AR bounds"))
        samp = _require(sp, "talker_sampling", "sampling contract")
        stream = SeededDrawStream(seed)
        _temp = float(_require(samp, "temperature", "sampling"))
        _top_p = float(_require(samp, "top_p", "sampling"))
        _top_k = int(_require(samp, "top_k", "sampling"))
        _min_keep = int(_require(samp, "top_min_tokens_to_keep",
                                 "sampling"))
        _rep = float(_require(samp, "repetition_penalty", "sampling"))
        _rep_win = int(_require(samp, "repetition_window", "sampling"))

        def draw(z, codes):
            return stream.draw_chattts(
                z, _temp, _top_p, _top_k, min_tokens_to_keep=_min_keep,
                seen_ids=codes, repetition_penalty=_rep,
                penalty_window=_rep_win,
                eos_masked=(len(codes) < min_new), eos_id=codec_eos)
        codes = self._drawn_tokens(comps, prefix, draw, codec_eos, max_new)
        if not codes:
            raise RuntimeError(
                "ZERO FALLBACK: the codec AR emitted no speech codes.")
        return codes

    def _drawn_tokens(self, comps, prefix: Tensor, draw: Callable, end: int, max_new: int,
                      beside: Optional[Tensor] = None) -> List[int]:
        """The codec AR, full-context re-run per step - the validated omni-leg brick (component forwards hold no KV
        session between calls): the tokens `draw(logits [V] in fp64, the tokens so far)` gives after `prefix`, until `end`
        or `max_new` of them. `beside` [1, 1, H]: the row added to each drawn token's own."""
        c_bb = _require(comps, "backbone", "speech components")
        c_head = _require(comps, "codec_head", "speech components")
        c_cemb = _require(comps, "codec_embedding", "speech components")
        codes: List[int] = []
        dtype = self.ctx.compute_dtype(c_bb)   # the context is the backbone's input
        context = prefix.to(dtype)
        self.engine._ensure_weights_loaded(c_bb)
        _bb_exec = self.ctx.executors.get(c_bb)
        _bb_dag = getattr(_bb_exec, "_dag", None) if _bb_exec is not None else None
        _use_buckets = is_causal_backbone_dag(_bb_dag)
        _max_pos = causal_backbone_max_positions(_bb_dag) if _use_buckets else None
        _pos_cache: Dict[int, Tensor] = {}
        _log.debug(f"   [speech_cfm:triton] codec AR start ("
                   f"max {max_new}, causal_buckets={_use_buckets}, max_pos={_max_pos})...")
        for _ in range(max_new):
            last = self._run_codec_backbone_step(
                c_bb, context, _use_buckets, _pos_cache, _max_pos
            )
            logits = self._run(c_head, input=last)
            # bf16-safe boundary: exact into fp64 via fp32 (omni idiom).
            z = logits.to(DType.float32).numpy() \
                .reshape(-1).astype(np.float64)
            code = draw(z, codes)
            if code == end:
                break
            codes.append(code)
            row = self._run(c_cemb, input=Tensor.from_numpy(
                np.asarray([[code]], dtype=np.int64), device=self._dev))
            context = nbxtensor.cat(
                [context, (row if beside is None else row.to(DType.float32) + beside).to(dtype)], dim=1)
        _log.debug(f"   [speech_cfm:triton] {len(codes)} speech codes")
        return codes

    def _encode(self, c_fenc: str, all_tok: Tensor, xvec: Tensor, pmel_np: np.ndarray):
        """flow_encoder on the prompt + generated tokens: (h [1, Tm, mel] fp32, spks, conds [1, mel, Tm] or None).
        An encoder that declares the reference-mel input is handed `pmel[None]` and returns the condition itself."""
        inputs = {"token": all_tok, "embedding": xvec}
        takes_prompt = ENCODER_PROMPT_INPUT in graph_input_names(self.ctx.executors.get(c_fenc))
        if takes_prompt:
            inputs[ENCODER_PROMPT_INPUT] = Tensor.from_numpy(
                np.ascontiguousarray(pmel_np[None]), device=self._dev)
        _fe_out = self._run(c_fenc, **inputs)
        if not isinstance(_fe_out, (tuple, list)):
            raise RuntimeError(
                "ZERO FALLBACK: flow_encoder must return (h, spk) - "
                "rebuild the container's flow_encoder component.")
        if takes_prompt and len(_fe_out) < 3:
            raise RuntimeError(
                f"ZERO FALLBACK: flow_encoder takes '{ENCODER_PROMPT_INPUT}' but "
                f"returns no conds (third output) - rebuild its component.")
        conds = _fe_out[2].to(DType.float32) if takes_prompt else None
        return _fe_out[0].to(DType.float32), _fe_out[1], conds

    def _host_conds(self, pmel_np: np.ndarray, Tm: int, mel: int) -> Tensor:
        """[1, mel, Tm]: the prompt mel then zeros - host-constant work (numpy boundary, uploaded once; the Ming
        constants idiom), for an encoder that does not build it."""
        conds_np = np.zeros((1, Tm, mel), dtype=np.float32)
        conds_np[:, :int(pmel_np.shape[0])] = pmel_np
        return Tensor.from_numpy(
            np.ascontiguousarray(conds_np.transpose(0, 2, 1)), device=self._dev)

    def _solve_cfm_mel(self, slots, voc, all_tok: Tensor, xvec: Tensor, pmel_np: np.ndarray, seed: int):
        """flow_encoder, then the CFG CFM Euler integration on the t_scheduler grid: the mel [1, mel, Tm - prompt]."""
        n_steps = cfm_steps(self.resolved, voc)
        cfg_rate = float(_require(voc, "inference_cfg_rate", "CFM"))
        mel_bins = int(_require(voc, "mel_bins", "vocoder geometry"))
        h, spk_p, conds = self._encode(slots["flow_encoder"], all_tok, xvec, pmel_np)
        trim = encoder_trim(voc)
        if trim:
            h = h[:, :int(h.shape[1]) - trim].contiguous()
            conds = conds[:, :, :int(h.shape[1])].contiguous() if conds is not None else None
        mel_len1 = int(pmel_np.shape[0])
        _Tm = int(h.shape[1])
        if _Tm - mel_len1 <= 0:
            raise RuntimeError(
                f"ZERO FALLBACK: encoder mel extent {_Tm} "
                f"does not exceed the prompt mel {mel_len1}.")
        if conds is None:
            conds = self._host_conds(pmel_np, _Tm, int(h.shape[2]))
        mu = h.transpose(1, 2).contiguous()                 # [1, 80, Tm]
        mask = Tensor.from_numpy(
            np.ones((1, 1, _Tm), dtype=np.float32), device=self._dev)
        # CFM Euler on the t_scheduler grid; initial noise from the SHARED
        # frontier; CFG batch-2 with zeroed uncond mu/spks/cond
        # (vendor solve_euler verbatim, combine (1+r)*c − r*u).
        noise = start_noise(self.ctx, mel_bins, _Tm)
        noise = seeded_gaussian(seed, (1, mel_bins, _Tm)) if noise is None else noise
        x = Tensor.from_numpy(noise.astype(np.float32), device=self._dev)
        ts, t_dtype = cfm_time_grid(voc, n_steps), creator_timestep_dtype(self.ctx.pkg.cache_path, slots["flow_decoder"])
        spk_f = spk_p.to(DType.float32)
        mu_in = nbxtensor.cat(
            [mu, nbxtensor.zeros(tuple(mu.shape), dtype=mu.dtype)], dim=0)
        spks_in = nbxtensor.cat(
            [spk_f, nbxtensor.zeros(tuple(spk_f.shape),
                                    dtype=spk_f.dtype)], dim=0)
        cond_in = nbxtensor.cat(
            [conds, nbxtensor.zeros(tuple(conds.shape),
                                    dtype=conds.dtype)], dim=0)
        mask_in = nbxtensor.cat([mask, mask], dim=0)
        t_cur, dt = ts[0], ts[1] - ts[0]
        for stp in range(1, n_steps + 1):
            x_in = nbxtensor.cat([x, x], dim=0)
            t_in = Tensor.from_numpy(
                np.full((2,), timestep_in(t_dtype, float(t_cur)), dtype=np.float32), device=self._dev)
            dphi = self._run(
                slots["flow_decoder"], x=x_in, mask=mask_in,
                mu=mu_in, t=t_in,
                spks=spks_in, cond=cond_in)
            if isinstance(dphi, (tuple, list)):
                dphi = dphi[0]
            dphi = dphi.to(DType.float32)
            d_c = dphi[0:1].contiguous()
            d_u = dphi[1:2].contiguous()
            guided = (1.0 + cfg_rate) * d_c - cfg_rate * d_u
            x = x + dt * guided
            t_cur = t_cur + dt
            if stp < n_steps:
                dt = ts[stp + 1] - t_cur
        mel = x[:, :, mel_len1:].contiguous()               # [1, 80, Tg*up]
        _log.debug(f"   [speech_cfm:triton] CFM {n_steps} steps -> mel "
                   f"{list(mel.shape)}")
        return mel

    def _encode_reference_audio(self, sp, voice: ReferenceVoice):
        """The reference voice's fingerprint, its codes [1, T] and its mel [frames, mel_bins], by the container's own
        speaker encoder and speech tokenizer."""
        def run(role, inputs_of, features):
            comp = reference_encoder(sp, role, self.ctx.executors)
            outs = []
            for feature in features:
                bound = inputs_of(comp, self.ctx.executors[comp], feature)
                outs.append(self._run(comp, _direct=True, **{
                    name: Tensor.from_numpy(a, device=self._dev).to(getattr(DType, dt)) for name, a, dt in bound}))
            if not self.ctx.persistent_mode:
                self.engine.unload_component_weights(comp)
            return outs
        xvec, = run("speaker_encoder", bound_inputs, [voice.fingerprint_features()])
        runs = run("speech_tokenizer", token_mel_inputs, voice.token_mels())
        pmel, ptoks = voice.fitted_mel(voice.joined_tokens([codes.numpy() for codes in runs]))
        return xvec, ptoks, pmel

    def token2wav(self, codes: List[int], seed: int, dev: int, span_ids: List[int], dropped: int = 0) -> None:
        """The token2wav section, on speech codes (this leg's codec AR, or a speech-token TTS flow's speech LM): the
        speaker constants -> flow_encoder -> CFM -> vocoder on device `dev`; the waveform bound as
        `global.output_audio`, its rate as `global.audio_sample_rate`. `span_ids` are the text ids the codes speak
        (the diagnostic dump's); the sound of the `dropped` last codes is not given."""
        self._dev = dev
        sp = speech_contract(self.ctx)
        voice = self._voice(sp)
        self._bind_wave(sp, self._wave(sp, codes, voice, seed, span_ids)[:spoken_samples(sp["vocoder"], len(codes), dropped)])

    def _voice(self, sp, text: Optional[str] = None):
        """(fingerprint, codes [1, T], mel [frames, mel_bins], name) of the voice to speak in: the request's sound (its
        name is `COPIED`), else the container's voice asked, or the one the language of the `text` to say has."""
        voice = reference_voice(self.ctx)
        if voice is not None:
            return (*self._encode_reference_audio(sp, voice), COPIED)
        consts = self._load_speaker_constants_np()
        _kb, req_spk = speaker_key(sp, self.resolved, consts, text)
        return (Tensor.from_numpy(consts[f"{_kb}.xvector"].astype(np.float32), device=self._dev),
                consts[f"{_kb}.prompt_tokens"].astype(np.int64), consts[f"{_kb}.prompt_mel"].astype(np.float32), req_spk)

    def _wave(self, sp, codes: List[int], voice, seed: int, span_ids: List[int]) -> np.ndarray:
        """The sound [samples] of speech codes said in `voice` (`_voice`)."""
        comps = _require(sp, "components", "functional component slots")
        voc = _require(sp, "vocoder", "vocoder contract")
        slots = {k: _require(comps, k, "speech components") for k in ("flow_encoder", "flow_decoder", "vocoder")}
        xvec, ptoks_np, pmel_np, name = voice
        all_tok = Tensor.from_numpy(
            np.concatenate(
                [ptoks_np, np.asarray([codes], dtype=np.int64)], axis=1),
            device=self._dev)                                      # [1, Tp+Tg]
        mel = self._solve_cfm_mel(slots, voc, all_tok, xvec, pmel_np, seed)
        wav = self._run(slots["vocoder"], speech_feat=mel)
        if isinstance(wav, (tuple, list)):
            wav = wav[0]
        wave = wav.reshape((-1,)).to(DType.float32).numpy()
        dump_leg(span_ids, codes, mel.to(DType.float32).numpy(), wave, name)
        return wave

    def _bind_wave(self, sp, wave: np.ndarray) -> None:
        def marked(component, sound):
            out = self._run(component, _direct=True, **{
                name: Tensor.from_numpy(a, device=self._dev).to(getattr(DType, dt))
                for name, a, dt in bound_inputs(component, self.ctx.executors[component], sound)})
            return out.to(DType.float32).numpy()
        self.resolved["global.output_audio"] = Tensor.from_numpy(
            np.ascontiguousarray(watermarked(self.ctx, wave, marked)), device=self._dev)
        self.resolved["global.audio_sample_rate"] = int(_require(_require(sp, "vocoder", "vocoder contract"), "sample_rate", "vocoder output"))

    def run(self, state: Dict[str, Any]) -> None:
        sp = speech_contract(self.ctx)
        t0 = time.perf_counter()
        lm_hidden: Tensor = state["lm_hidden"]      # [1, S, H_llm]
        self._dev = int(lm_hidden.device.index)
        comps = _require(sp, "components", "functional component slots")
        # The request's seed (its --seed, else the container's): the codec draws and the solver noise.
        seed = seed_of(self.resolved)
        # ── 1. tts span over the full sequence ──────────────────────
        span_ids, span_hidden = self._extract_tts_span(sp, state["full_ids"], lm_hidden)
        # ── 2. condition: additive merge + prefix ────────────────────
        prefix = self._build_speech_prefix(sp, comps, span_ids, span_hidden)
        # ── 3. codec AR loop (shared seeded frontier) ────────────────
        codes = self._generate_codec_codes(sp, comps, prefix, seed)
        # ── 4. token2wav: constants → flow → CFM → vocoder ──────────
        self.token2wav(codes, seed, self._dev, span_ids)
        waveform = self.resolved["global.output_audio"]
        _log.debug(f"   [speech_cfm:triton] waveform {int(waveform.shape[0])} "
                   f"samples @ {self.resolved['global.audio_sample_rate']} Hz in "
                   f"{time.perf_counter() - t0:.1f}s")
