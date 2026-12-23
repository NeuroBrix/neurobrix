"""Generative-speech leg, CFM/token2wav class (P-OMNI-GEN model 3/3) -
compiled engine.

Second speech-leg VARIANT, dispatched DATA-DRIVEN on the contract's
condition_type (`hidden_text_merge`) - the tap+chatml class keeps
core/flow/speech.py. Vendor chain (_generate_speech_non_streaming of the
omni class):

  1. tts span over the FULL id sequence (prompt carries the tts-bos
     marker via the template; generation runs until the tts-eos or the
     text eos): span ids + their LAST-layer hidden rows from the final
     decode forward (causal ⇒ identical to the vendor's per-step
     hiddens).
  2. condition: text_embedding(ids) + L2norm(hidden_projection(hidden))
     - additive merge; prefix = [merged, text_eos, audio_bos] embeds
     (repurposed reserved slots, contract data).
  3. AR loop over the backbone component (prefill embeds+positions,
     then codec_embedding(prev) per step); codec head -> ChatTTS-class
     seeded draw (shared frontier draw_chattts: temperature -> window
     penalty -> TopP/TopK min-keep -> multinomial); min_new_token
     masks the codec EOS.
  4. token2wav: speaker constants (runtime/speech_constants.safetensors
     - BUILD-precomputed x-vector + prompt tokens + prompt mel; the
     runtime NEVER runs ONNX, R34) -> flow_encoder component on
     cat(prompt, generated) tokens -> CFM Euler loop (t_scheduler grid,
     CFG (1+r)*cond - r*uncond, initial noise from the SHARED
     seeded_gaussian frontier) over the flow_decoder component ->
     mel slice -> vocoder component -> 24 kHz waveform in
     resolved["global.output_audio"].

Every quantity from topology.flow.speech / pkg.defaults - ZERO
FALLBACK on missing contract keys; no model names anywhere.
"""
import time
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import torch
from neurobrix.pytorch.seeded_draw import SeededDrawStream, seeded_gaussian
from neurobrix.core.runtime.run_seed import seed_of
from neurobrix.core.flow.base import FlowLeg
from neurobrix.core.runtime.resolution.denoiser_step import creator_timestep_dtype, timestep_in
from neurobrix.core.flow.speech_cfm import (  # this file's pure names: one object, shared state
    ENCODER_PROMPT_INPUT, backbone_extent, causal_backbone_max_positions, cfm_steps,
    cfm_time_grid, dump_leg, encoder_trim, graph_input_names, is_causal_backbone_dag, log, require, speaker_key,
    speech_contract, start_noise, watermarked,
)
from neurobrix.core.runtime.speech_model import spoken_samples
from neurobrix.core.flow.speech_ref_dsp import COPIED, ReferenceVoice, bound_inputs, reference_encoder, reference_voice, token_mel_inputs


class SpeechCFMLeg(FlowLeg):
    """Compiled-engine CFM speech leg over the flow.speech contract."""

    def _run(self, comp: str, _direct: bool = False, **inputs):
        self.engine._ensure_weights_loaded(comp)
        if _direct:
            raw = self.ctx.executors[comp].run(self._at_component_dtype(comp, inputs))
            return next(iter(raw.values())) if isinstance(raw, dict) else (raw[0] if isinstance(raw, (tuple, list)) else raw)
        for name, val in self._at_component_dtype(comp, inputs).items():
            self.resolved[f"{comp}.{name}"] = val
            self.resolved[f"global.{name}"] = val
        self.engine._execute_component(comp, "forward", None)
        out = self.engine._get_component_output(comp)
        if out is None:
            raise RuntimeError(f"ZERO FALLBACK: {comp} produced no output.")
        # Multi-output components (flow_encoder h+spk, hift wav+source):
        # OutputExtractor stores output_1..N aliases alongside output_0 -
        # gather the full ordered tuple when present (keys are
        # comp-prefixed, so no cross-component staleness).
        extras = []
        i = 1
        while isinstance(self.resolved.get(f"{comp}.output_{i}"),
                         torch.Tensor):
            extras.append(self.resolved[f"{comp}.output_{i}"])
            i += 1
        return (out, *extras) if extras else out

    def _load_speaker_constants(self) -> Dict[str, torch.Tensor]:
        from pathlib import Path
        from neurobrix.pytorch.core.io.direct_safetensors import read_safetensors
        base = Path(self.ctx.pkg.cache_path
                    if hasattr(self.ctx.pkg, "cache_path")
                    else self.ctx.pkg.path)
        asset = base / "runtime" / "speech_constants.safetensors"
        if not asset.exists():
            raise RuntimeError(
                "ZERO FALLBACK: runtime/speech_constants.safetensors absent"
                " - rebuild with the speech contract (speaker constants).")
        return read_safetensors(asset)

    # ── the leg ──

    def _extract_tts_span(self, tts_bos: int, tts_eos: int, full_ids: List[int], lm_hidden: torch.Tensor, device):
        """Extract the final tts-bos..tts-eos span of token IDs and LM hidden states."""
        # full_ids: prompt + generated; lm_hidden: [1, S, H_llm] last fwd
        bos_pos = [i for i, t in enumerate(full_ids) if t == tts_bos]
        if not bos_pos:
            raise RuntimeError(
                "ZERO FALLBACK: no tts-bos marker in the sequence - the audio-mode prompt assembly must append it (contract tts_bos_token_id)."
            )
        lo = bos_pos[-1] + 1
        hi = next((i for i in range(lo, len(full_ids)) if full_ids[i] == tts_eos), None)
        if hi is None:
            # vendor: an un-emitted tts-eos ends the span at the last
            # non-eos generated token.
            hi = len(full_ids)
            from neurobrix.core.module.tokenizer.contract import facts_of
            eos_raw = facts_of(self.ctx.modules.get("tokenizer"), "speech_cfm (compiled)").eos_token_id
            eos_set = set(eos_raw if isinstance(eos_raw, (list, tuple)) else [eos_raw])
            while hi > lo and full_ids[hi - 1] in eos_set:
                hi -= 1
        if hi <= lo:
            raise RuntimeError("ZERO FALLBACK: empty tts span - the LM generated no speakable text between the tts markers.")
        if int(lm_hidden.shape[1]) < hi:
            raise RuntimeError(
                f"ZERO FALLBACK: the final decode forward covers {int(lm_hidden.shape[1])} positions but the tts span ends at {hi} - hidden rows unavailable."
            )
        return full_ids[lo:hi], lm_hidden[0, lo:hi].to(device), lo, hi

    def _build_speech_prefix(self, audio_bos: int, text_eos: int, norm_proj: bool, c_temb: str, c_hproj: str,
                             span_ids: List[int], span_hidden: torch.Tensor, device):
        """Build the additive text+hidden conditioning prefix for the codec AR."""
        # span_hidden: [T, H_llm]
        text_emb = self._run(c_temb, input=torch.tensor([span_ids], dtype=torch.long, device=device))  # [1, T, H]
        proj = self._run(c_hproj, audio_features=span_hidden)  # [1, T, H]
        if proj.dim() == 2:
            proj = proj.unsqueeze(0)
        if norm_proj:
            proj = torch.nn.functional.normalize(proj, p=2, dim=-1)
        merged = text_emb.to(device) + proj.to(device)  # [1, T, H]
        fix_emb = self._run(c_temb, input=torch.tensor([[text_eos, audio_bos]], dtype=torch.long, device=device))  # [1, 2, H]
        return torch.cat([merged, fix_emb.to(device)], dim=1)

    def _run_codec_backbone_step(
        self,
        c_bb: str,
        context: torch.Tensor,
        use_buckets: bool,
        pos_cache: Dict[int, torch.Tensor],
        device,
        max_pos: Optional[int] = None,
    ) -> torch.Tensor:
        """Run one codec AR backbone step with optional power-of-two causal bucketing."""
        seq_len = int(context.shape[1])
        bucket = backbone_extent(seq_len, use_buckets, max_pos)
        if bucket > seq_len:
            pad = torch.zeros(
                (int(context.shape[0]), bucket - seq_len, int(context.shape[2])),
                dtype=context.dtype,
                device=context.device,
            )
            feed = torch.cat([context, pad], dim=1)
        else:
            feed = context
        pos = pos_cache.get(bucket)
        if pos is None:
            pos = torch.arange(bucket, dtype=torch.long, device=device).unsqueeze(0)
            if use_buckets:
                pos_cache[bucket] = pos
        hidden = self._run(c_bb, inputs_embeds=feed, position_ids=pos)
        return hidden[:, seq_len - 1 : seq_len].contiguous()

    def _generate_codec_codes(self, codec_eos: int, min_new: int, max_new: int, samp_vals, slots,
                              prefix: torch.Tensor, seed: int, device) -> List[int]:
        """The codes the ChatTTS-class draw of the request's seed gives, at least `min_new` of them."""
        stream = SeededDrawStream(seed)
        temp, top_p, top_k, min_keep, rep, rep_win = samp_vals

        def draw(z, codes):
            return stream.draw_chattts(z, temp, top_p, top_k, min_tokens_to_keep=min_keep, seen_ids=codes, repetition_penalty=rep,
                                       penalty_window=rep_win, eos_masked=(len(codes) < min_new), eos_id=codec_eos)
        codes = self._drawn_tokens(slots, prefix, draw, codec_eos, max_new, device)
        if not codes:
            raise RuntimeError("ZERO FALLBACK: the codec AR emitted no speech codes.")
        return codes

    def _drawn_tokens(self, slots, prefix: torch.Tensor, draw: Callable, end: int, max_new: int, device,
                      beside: Optional[torch.Tensor] = None) -> List[int]:
        """The full-context codec AR loop: the tokens `draw(logits [V] in fp64, the tokens so far)` gives after `prefix`,
        until `end` or `max_new` of them. `beside` [1, 1, H]: the row added to each drawn token's own."""
        c_bb, c_head, c_cemb = slots["backbone"], slots["codec_head"], slots["codec_embedding"]
        codes: List[int] = []
        dtype = self.ctx.compute_dtype(c_bb)   # the context is the backbone's input
        context = prefix.to(dtype)
        bb_exec = self.ctx.executors.get(c_bb)
        bb_dag = getattr(bb_exec, "_dag", None) if bb_exec is not None else None
        use_buckets = is_causal_backbone_dag(bb_dag)
        max_pos = causal_backbone_max_positions(bb_dag) if use_buckets else None
        pos_cache: Dict[int, torch.Tensor] = {}
        log.debug(
            f"   [speech_cfm] codec AR start (max {max_new}, "
            f"causal_buckets={use_buckets}, max_pos={max_pos})..."
        )
        # Full-context re-run per step (the validated omni-leg brick,
        # speech.py:297-301): _execute_component calls are independent
        # forwards with NO KV session between them - a 1-token step would
        # see zero context (degenerate repetitive codes, adjudicated by
        # vendor token2wav replay 2026-08-02). For the last-row read the
        # growing-context forward is exactly the vendor's KV decode.
        for _ in range(max_new):
            last = self._run_codec_backbone_step(c_bb, context, use_buckets, pos_cache, device, max_pos)
            logits = self._run(c_head, input=last)
            z = logits.reshape(-1).float().cpu().numpy().astype(np.float64)
            code = draw(z, codes)
            if code == end:
                break
            codes.append(code)
            row = self._run(c_cemb, input=torch.tensor([[code]], dtype=torch.long, device=device))
            context = torch.cat([context, (row if beside is None else row.float() + beside).to(dtype)], dim=1)
        log.debug(f"   [speech_cfm] {len(codes)} speech codes")
        return codes

    def _encode(self, c_fenc: str, all_tok, xvec, pmel):
        """flow_encoder on the prompt + generated tokens: (h [1, Tm, mel] fp32, spks, conds [1, mel, Tm] or None).
        An encoder that declares the reference-mel input is handed `pmel[None]` and returns the condition itself."""
        inputs = {"token": all_tok, "embedding": xvec}
        takes_prompt = ENCODER_PROMPT_INPUT in graph_input_names(self.ctx.executors.get(c_fenc))
        if takes_prompt:
            inputs[ENCODER_PROMPT_INPUT] = pmel.unsqueeze(0)
        fe_out = self._run(c_fenc, **inputs)
        if not isinstance(fe_out, (tuple, list)):
            raise RuntimeError("ZERO FALLBACK: flow_encoder must return (h, spk) - rebuild the container's flow_encoder component.")
        if takes_prompt and len(fe_out) < 3:
            raise RuntimeError(f"ZERO FALLBACK: flow_encoder takes '{ENCODER_PROMPT_INPUT}' but returns no conds (third output) - rebuild its component.")
        return fe_out[0].float(), fe_out[1], (fe_out[2].float() if takes_prompt else None)

    def _solve_cfm_mel(self, slots, voc, all_tok, xvec, pmel, seed, device):
        """Run flow_encoder and the CFG CFM Euler integration on the t_scheduler grid to produce mel."""
        n_steps, cfg_rate = cfm_steps(self.resolved, voc), float(require(voc, "inference_cfg_rate", "CFM"))
        mel_bins = int(require(voc, "mel_bins", "vocoder geometry"))
        h, spk_p, conds = self._encode(slots["flow_encoder"], all_tok, xvec, pmel)
        trim = encoder_trim(voc)
        if trim:
            h = h[:, :int(h.shape[1]) - trim]
            conds = conds[:, :, :int(h.shape[1])] if conds is not None else None
        mel_len1 = int(pmel.shape[0])
        if int(h.shape[1]) - mel_len1 <= 0:
            raise RuntimeError(f"ZERO FALLBACK: encoder mel extent {int(h.shape[1])} does not exceed the prompt mel {mel_len1}.")
        if conds is None:
            conds = torch.zeros_like(h)
            conds[:, :mel_len1] = pmel.to(conds)
            conds = conds.transpose(1, 2)
        # [1, Tmel, 512→80] flow_encoder h; [1, 80, Tm] mel target
        conds, mu = conds.contiguous(), h.transpose(1, 2).contiguous()
        mask = torch.ones(1, 1, int(h.shape[1]), device=device, dtype=torch.float32)
        # CFM Euler on the t_scheduler grid; initial noise from the SHARED
        # frontier; CFG batch-2 with zeroed uncond mu/spks/cond
        # (vendor solve_euler verbatim, combine (1+r)*c − r*u).
        noise = start_noise(self.ctx, mel_bins, int(h.shape[1]))
        noise = seeded_gaussian(seed, (1, mel_bins, int(h.shape[1]))) if noise is None else noise
        x = torch.from_numpy(noise).to(device=device, dtype=torch.float32)  # [1, 80, Tm]
        ts, t_dtype = cfm_time_grid(voc, n_steps), creator_timestep_dtype(self.ctx.pkg.cache_path, slots["flow_decoder"])
        mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        spks_in = torch.cat([spk_p.float(), torch.zeros_like(spk_p.float())], dim=0)
        cond_in = torch.cat([conds, torch.zeros_like(conds)], dim=0)
        mask_in = torch.cat([mask, mask], dim=0)
        t_cur, dt = ts[0], ts[1] - ts[0]
        for stp in range(1, n_steps + 1):
            dphi = self._run(
                slots["flow_decoder"], x=torch.cat([x, x], dim=0), mask=mask_in,
                mu=mu_in, t=torch.full((2,), timestep_in(t_dtype, float(t_cur)), device=device, dtype=torch.float32),
                spks=spks_in, cond=cond_in,
            )
            dphi = (dphi[0] if isinstance(dphi, (tuple, list)) else dphi).float()
            d_c, d_u = dphi.chunk(2, dim=0)
            x = x + dt * ((1.0 + cfg_rate) * d_c - cfg_rate * d_u)
            t_cur += dt
            if stp < n_steps:
                dt = ts[stp + 1] - t_cur
        mel = x[:, :, mel_len1:]
        log.debug(f"   [speech_cfm] CFM {n_steps} steps -> mel {list(mel.shape)}")
        return mel

    def _encode_reference_audio(self, sp, voice: ReferenceVoice, device):
        """The reference voice's fingerprint, its codes [1, T] and its mel [frames, mel_bins], by the container's own
        speaker encoder and speech tokenizer."""
        def run(role, inputs_of, features):
            comp = reference_encoder(sp, role, self.ctx.executors)
            outs = []
            for feature in features:
                bound = inputs_of(comp, self.ctx.executors[comp], feature)
                outs.append(self._run(comp, _direct=True, **{
                    name: torch.from_numpy(a).to(device=device, dtype=getattr(torch, dt)) for name, a, dt in bound}))
            if not self.ctx.persistent_mode:
                self.engine.unload_component_weights(comp)
            return outs
        xvec, = run("speaker_encoder", bound_inputs, [voice.fingerprint_features()])
        runs = run("speech_tokenizer", token_mel_inputs, voice.token_mels())
        pmel, ptoks = voice.fitted_mel(voice.joined_tokens([codes.cpu().numpy() for codes in runs]))
        return (xvec.to(device=device), torch.from_numpy(ptoks).to(device=device, dtype=torch.long),
                torch.from_numpy(pmel).to(device=device, dtype=torch.float32))

    def token2wav(self, codes: List[int], seed: int, device, span_ids: List[int], dropped: int = 0) -> None:
        """The token2wav section, on speech codes (this leg's codec AR, or a speech-token TTS flow's speech LM): the
        speaker constants -> flow_encoder -> CFM -> vocoder; the waveform bound as `global.output_audio`, its rate
        as `global.audio_sample_rate`. `span_ids` are the text ids the codes speak (the diagnostic dump's); the
        sound of the `dropped` last codes is not given."""
        sp = speech_contract(self.ctx)
        voice = self._voice(sp, device)
        wave = self._wave(sp, codes, voice, seed, device, span_ids)
        self._bind_wave(sp, wave[:spoken_samples(sp["vocoder"], len(codes), dropped)], device)

    def _voice(self, sp, device, text: Optional[str] = None):
        """(fingerprint, codes [1, T], mel [frames, mel_bins], name) of the voice to speak in: the request's sound (its
        name is `COPIED`), else the container's voice asked, or the one the language of the `text` to say has."""
        voice = reference_voice(self.ctx)
        if voice is not None:
            return (*self._encode_reference_audio(sp, voice, device), COPIED)
        consts = self._load_speaker_constants()
        kb, req_spk = speaker_key(sp, self.resolved, consts, text)
        return (consts[f"{kb}.xvector"].to(device=device), consts[f"{kb}.prompt_tokens"].to(device=device, dtype=torch.long),
                consts[f"{kb}.prompt_mel"].to(device=device, dtype=torch.float32), req_spk)

    def _wave(self, sp, codes: List[int], voice, seed: int, device, span_ids: List[int]) -> np.ndarray:
        """The sound [samples] of speech codes said in `voice` (`_voice`)."""
        comps, voc = require(sp, "components", "functional component slots"), require(sp, "vocoder", "vocoder contract")
        slots = {k: require(comps, k, "speech components") for k in ("flow_encoder", "flow_decoder", "vocoder")}
        xvec, ptoks, pmel, name = voice
        all_tok = torch.cat([ptoks, torch.tensor([codes], dtype=torch.long, device=device)], dim=1)  # [1, Tp+Tg]
        mel = self._solve_cfm_mel(slots, voc, all_tok, xvec, pmel, seed, device)  # [1, 80, Tg*up]
        wav = self._run(slots["vocoder"], speech_feat=mel)
        wave = (wav[0] if isinstance(wav, (tuple, list)) else wav).detach().reshape(-1).float().cpu().numpy()
        dump_leg(span_ids, codes, mel.detach().float().cpu().numpy(), wave, name)
        return wave

    def _bind_wave(self, sp, wave: np.ndarray, device) -> None:
        def marked(component, sound):
            out = self._run(component, _direct=True, **{
                name: torch.from_numpy(a).to(device=device, dtype=getattr(torch, dt))
                for name, a, dt in bound_inputs(component, self.ctx.executors[component], sound)})
            return out.detach().float().cpu().numpy()
        self.resolved["global.output_audio"] = torch.from_numpy(watermarked(self.ctx, wave, marked)).to(device)
        self.resolved["global.audio_sample_rate"] = int(require(require(sp, "vocoder", "vocoder contract"), "sample_rate", "vocoder output"))

    def run(self, state: Dict[str, Any]) -> None:
        sp = speech_contract(self.ctx)
        t0 = time.perf_counter()
        device = state["device"]
        comps = require(sp, "components", "functional component slots")
        tts_bos, tts_eos = int(require(sp, "tts_bos_token_id", "tts span")), int(require(sp, "tts_eos_token_id", "tts span"))
        audio_bos, text_eos = int(require(sp, "audio_bos_token_id", "prefix ids")), int(require(sp, "text_eos_token_id", "prefix ids"))
        norm_proj = bool(require(sp, "normalize_projected_hidden", "condition"))
        codec_eos = int(require(sp, "codec_eos_token_id", "codec eos"))
        min_new, max_new = int(require(sp, "min_new_token", "AR bounds")), int(require(sp, "max_new_token", "AR bounds"))
        samp = require(sp, "talker_sampling", "sampling contract")
        samp_vals = (
            float(require(samp, "temperature", "sampling")), float(require(samp, "top_p", "sampling")),
            int(require(samp, "top_k", "sampling")), int(require(samp, "top_min_tokens_to_keep", "sampling")),
            float(require(samp, "repetition_penalty", "sampling")), int(require(samp, "repetition_window", "sampling")),
        )
        slots = {k: require(comps, k, "speech components") for k in (
            "text_embedding", "hidden_projection", "backbone", "codec_head", "codec_embedding",
        )}
        # The request's seed (its --seed, else the container's): the codec draws and the solver noise.
        seed = seed_of(self.resolved)
        # ── 1. tts span over the full sequence ──────────────────────
        span_ids, span_hidden, lo, hi = self._extract_tts_span(tts_bos, tts_eos, state["full_ids"], state["lm_hidden"], device)
        log.debug(f"   [speech_cfm] tts span [{lo}:{hi}) - {len(span_ids)} tokens, seed={seed}")
        # ── 2. condition: additive merge + prefix ────────────────────
        prefix = self._build_speech_prefix(audio_bos, text_eos, norm_proj, slots["text_embedding"], slots["hidden_projection"], span_ids, span_hidden, device)
        # ── 3. codec AR loop (shared seeded frontier) ────────────────
        codes = self._generate_codec_codes(codec_eos, min_new, max_new, samp_vals, slots, prefix, seed, device)
        # ── 4. token2wav: constants → flow → CFM → vocoder ──────────
        self.token2wav(codes, seed, device, span_ids)
        log.debug(f"   [speech_cfm] waveform {int(self.resolved['global.output_audio'].numel())} samples @ "
                  f"{self.resolved['global.audio_sample_rate']} Hz in {time.perf_counter() - t0:.1f}s")
