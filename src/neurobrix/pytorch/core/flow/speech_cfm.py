"""Generative-speech leg, CFM/token2wav class (P-OMNI-GEN model 3/3) -
compiled engine.

Second speech-leg VARIANT, dispatched DATA-DRIVEN on the contract's
condition_type (`hidden_text_merge`) - the tap+chatml class keeps
core/flow/speech.py. Vendor chain (MiniCPM-o class,
_generate_speech_non_streaming):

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
     cat(prompt, generated) tokens -> CFM Euler loop (cosine t_span,
     CFG (1+r)*cond - r*uncond, initial noise from the SHARED
     seeded_gaussian frontier) over the flow_decoder component ->
     mel slice -> vocoder component -> 24 kHz waveform in
     resolved["global.output_audio"].

Every quantity from topology.flow.speech / pkg.defaults - ZERO
FALLBACK on missing contract keys; no model names anywhere.
"""
import math
import time
from typing import Any, Dict, List
import numpy as np
import torch
from neurobrix.pytorch.seeded_draw import SeededDrawStream, seeded_gaussian
from neurobrix.core.flow.base import FlowLeg
from neurobrix.core.flow.speech_cfm import log, require  # this file's pure names: one object, shared state


class SpeechCFMLeg(FlowLeg):
    """Compiled-engine CFM speech leg over the flow.speech contract."""

    def _run(self, comp: str, **inputs):
        self.engine._ensure_weights_loaded(comp)
        for name, val in inputs.items():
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
        from safetensors import safe_open
        base = Path(self.ctx.pkg.cache_path
                    if hasattr(self.ctx.pkg, "cache_path")
                    else self.ctx.pkg.path)
        asset = base / "runtime" / "speech_constants.safetensors"
        if not asset.exists():
            raise RuntimeError(
                "ZERO FALLBACK: runtime/speech_constants.safetensors absent"
                " \u2014 rebuild with the speech contract (speaker constants).")
        out: Dict[str, torch.Tensor] = {}
        with safe_open(str(asset), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
        return out

    # ── the leg ──

    def _extract_tts_span(self, tts_bos: int, tts_eos: int, full_ids: List[int], lm_hidden: torch.Tensor, device):
        """Extract the final tts-bos..tts-eos span of token IDs and LM hidden states."""
        # full_ids: prompt + generated; lm_hidden: [1, S, H_llm] last fwd
        bos_pos = [i for i, t in enumerate(full_ids) if t == tts_bos]
        if not bos_pos:
            raise RuntimeError(
                "ZERO FALLBACK: no tts-bos marker in the sequence \u2014 the audio-mode prompt assembly must append it (contract tts_bos_token_id)."
            )
        lo = bos_pos[-1] + 1
        hi = next((i for i in range(lo, len(full_ids)) if full_ids[i] == tts_eos), None)
        if hi is None:
            # vendor: an un-emitted tts-eos ends the span at the last
            # non-eos generated token.
            hi = len(full_ids)
            eos_raw = self.ctx.pkg.defaults.get("eos_token_id")
            eos_set = set(eos_raw if isinstance(eos_raw, (list, tuple)) else [eos_raw])
            while hi > lo and full_ids[hi - 1] in eos_set:
                hi -= 1
        if hi <= lo:
            raise RuntimeError("ZERO FALLBACK: empty tts span \u2014 the LM generated no speakable text between the tts markers.")
        if int(lm_hidden.shape[1]) < hi:
            raise RuntimeError(
                f"ZERO FALLBACK: the final decode forward covers {int(lm_hidden.shape[1])} positions but the tts span ends at {hi} \u2014 hidden rows unavailable."
            )
        return full_ids[lo:hi], lm_hidden[0, lo:hi].to(device), lo, hi

    def _build_speech_prefix(self, audio_bos: int, text_eos: int, norm_proj: bool, c_temb: str, c_hproj: str,
                             span_ids: List[int], span_hidden: torch.Tensor, device, dtype):
        """Build the additive text+hidden conditioning prefix for the codec AR."""
        # span_hidden: [T, H_llm]
        text_emb = self._run(c_temb, input=torch.tensor([span_ids], dtype=torch.long, device=device))  # [1, T, H]
        proj = self._run(c_hproj, audio_features=span_hidden.to(dtype))  # [1, T, H]
        if proj.dim() == 2:
            proj = proj.unsqueeze(0)
        if norm_proj:
            proj = torch.nn.functional.normalize(proj, p=2, dim=-1)
        merged = text_emb.to(device) + proj.to(device)  # [1, T, H]
        fix_emb = self._run(c_temb, input=torch.tensor([[text_eos, audio_bos]], dtype=torch.long, device=device))  # [1, 2, H]
        return torch.cat([merged, fix_emb.to(device)], dim=1).to(dtype)

    def _generate_codec_codes(self, codec_eos: int, min_new: int, max_new: int, samp_vals, slots,
                              prefix: torch.Tensor, seed: int, device, dtype) -> List[int]:
        """Run the full-context codec AR loop using SeededDrawStream."""
        c_bb, c_head, c_cemb = slots["backbone"], slots["codec_head"], slots["codec_embedding"]
        stream = SeededDrawStream(seed)
        temp, top_p, top_k, min_keep, rep, rep_win = samp_vals
        codes: List[int] = []
        context = prefix
        log.debug(f"   [speech_cfm] codec AR start (min {min_new}, max {max_new})...")
        # Full-context re-run per step (the validated omni-leg brick,
        # speech.py:297-301): _execute_component calls are independent
        # forwards with NO KV session between them - a 1-token step would
        # see zero context (degenerate repetitive codes, adjudicated by
        # vendor token2wav replay 2026-08-02). For the last-row read the
        # growing-context forward is exactly the vendor's KV decode.
        for t in range(max_new):
            pos = torch.arange(int(context.shape[1]), dtype=torch.long, device=device).unsqueeze(0)
            hidden = self._run(c_bb, inputs_embeds=context, position_ids=pos)
            logits = self._run(c_head, input=hidden[:, -1:].to(dtype))
            z = logits.reshape(-1).float().cpu().numpy().astype(np.float64)
            code = stream.draw_chattts(z, temp, top_p, top_k, min_tokens_to_keep=min_keep, seen_ids=codes, repetition_penalty=rep, penalty_window=rep_win, eos_masked=(t < min_new), eos_id=codec_eos)
            if code == codec_eos:
                break
            codes.append(code)
            context = torch.cat([context, self._run(c_cemb, input=torch.tensor([[code]], dtype=torch.long, device=device)).to(dtype)], dim=1)
        if not codes:
            raise RuntimeError("ZERO FALLBACK: the codec AR emitted no speech codes.")
        log.debug(f"   [speech_cfm] {len(codes)} speech codes")
        return codes

    def _solve_cfm_mel(self, c_fenc, c_fdec, all_tok, xvec, pmel, n_steps, cfg_rate, mel_bins, seed, device, dtype):
        """Run flow_encoder and cosine-grid CFG CFM Euler integration to produce mel."""
        fe_out = self._run(c_fenc, token=all_tok, embedding=xvec)
        if not isinstance(fe_out, (tuple, list)):
            raise RuntimeError("ZERO FALLBACK: flow_encoder must return (h, spk) \u2014 rebuild the container's flow_encoder component.")
        h, spk_p = fe_out[0].float(), fe_out[1]
        mel_len1 = int(pmel.shape[0])
        if int(h.shape[1]) - mel_len1 <= 0:
            raise RuntimeError(f"ZERO FALLBACK: encoder mel extent {int(h.shape[1])} does not exceed the prompt mel {mel_len1}.")
        conds = torch.zeros_like(h)
        conds[:, :mel_len1] = pmel.to(conds)
        # [1, Tmel, 512→80] flow_encoder h; [1, 80, Tm] mel target
        conds, mu = conds.transpose(1, 2).contiguous(), h.transpose(1, 2).contiguous()
        mask = torch.ones(1, 1, int(h.shape[1]), device=device, dtype=torch.float32)
        # CFM Euler on the cosine grid; initial noise from the SHARED
        # frontier; CFG batch-2 with zeroed uncond mu/spks/cond
        # (vendor solve_euler verbatim, combine (1+r)*c − r*u).
        x = torch.from_numpy(seeded_gaussian(seed, (1, mel_bins, int(h.shape[1])))).to(device=device, dtype=torch.float32)  # [1, 80, Tm]
        ts = [1.0 - math.cos(v * 0.5 * math.pi) for v in np.linspace(0.0, 1.0, n_steps + 1)]
        mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        spks_in = torch.cat([spk_p.float(), torch.zeros_like(spk_p.float())], dim=0)
        cond_in = torch.cat([conds, torch.zeros_like(conds)], dim=0)
        mask_in = torch.cat([mask, mask], dim=0)
        t_cur, dt = ts[0], ts[1] - ts[0]
        for stp in range(1, n_steps + 1):
            dphi = self._run(
                c_fdec, x=torch.cat([x, x], dim=0).to(dtype), mask=mask_in.to(dtype),
                mu=mu_in.to(dtype), t=torch.full((2,), float(t_cur), device=device, dtype=torch.float32).to(dtype),
                spks=spks_in.to(dtype), cond=cond_in.to(dtype),
            )
            dphi = (dphi[0] if isinstance(dphi, (tuple, list)) else dphi).float()
            d_c, d_u = dphi.chunk(2, dim=0)
            x = x + dt * ((1.0 + cfg_rate) * d_c - cfg_rate * d_u)
            t_cur += dt
            if stp < n_steps:
                dt = ts[stp + 1] - t_cur
        return x[:, :, mel_len1:]

    def _run_cfm_vocoder(self, spk_prefix: str, req_spk: str, n_steps: int, cfg_rate: float, mel_bins: int, sample_rate: int,
                         slots, span_ids: List[int], codes: List[int], seed: int, device, dtype):
        """Load speaker constants, run CFM mel synthesis, and vocode to audio waveform."""
        consts = self._load_speaker_constants()
        declared = sorted({k.split(".")[1] for k in consts if k.startswith(f"{spk_prefix}.")})
        if req_spk not in declared:
            raise RuntimeError(f"ZERO FALLBACK: unknown speaker '{req_spk}' \u2014 declared speakers: {declared}.")
        kb = f"{spk_prefix}.{req_spk}"
        xvec = consts[f"{kb}.xvector"].to(device=device, dtype=dtype)
        ptoks = consts[f"{kb}.prompt_tokens"].to(device=device, dtype=torch.long)
        pmel = consts[f"{kb}.prompt_mel"].to(device=device, dtype=torch.float32)
        all_tok = torch.cat([ptoks, torch.tensor([codes], dtype=torch.long, device=device)], dim=1)  # [1, Tp+Tg]
        mel = self._solve_cfm_mel(
            slots["flow_encoder"], slots["flow_decoder"],
            all_tok, xvec, pmel, n_steps, cfg_rate, mel_bins, seed, device, dtype,
        )  # [1, 80, Tg*up]
        log.debug(f"   [speech_cfm] CFM {n_steps} steps -> mel {list(mel.shape)}")
        wav = self._run(slots["vocoder"], speech_feat=mel.to(dtype))
        wav = wav[0] if isinstance(wav, (tuple, list)) else wav
        import os as _os_sd
        # §8 diagnostic (default-off): NBX_SPEECH_DUMP=<dir> saves the
        # leg's bisection points (span ids, speech codes, mel, wav) for
        # vendor-replay adjudication (codes → vendor token2wav decides
        # whether a defect is upstream conditioning/AR or our token2wav).
        dump_dir = _os_sd.environ.get("NBX_SPEECH_DUMP")
        if dump_dir:
            from pathlib import Path as _P_sd
            _P_sd(dump_dir).mkdir(parents=True, exist_ok=True)
            np.savez(
                str(_P_sd(dump_dir) / "speech_leg_dump.npz"),
                span_ids=np.asarray(span_ids, dtype=np.int64),
                codes=np.asarray(codes, dtype=np.int64),
                mel=mel.detach().float().cpu().numpy(),
                wav=wav.detach().reshape(-1).float().cpu().numpy(),
                speaker=np.asarray([req_spk]),
            )
            log.debug(f"   [speech_cfm] NBX_SPEECH_DUMP -> {dump_dir}/speech_leg_dump.npz")
        return wav, sample_rate

    def run(self, state: Dict[str, Any]) -> None:
        sp = self.ctx.pkg.topology.get("flow", {}).get("speech")
        if not sp:
            raise RuntimeError("ZERO FALLBACK: CFM speech leg invoked without topology.flow.speech.")
        t0 = time.perf_counter()
        device, dtype = state["device"], state["dtype"]
        comps = require(sp, "components", "functional component slots")
        tts_bos, tts_eos = int(require(sp, "tts_bos_token_id", "tts span")), int(require(sp, "tts_eos_token_id", "tts span"))
        audio_bos, text_eos = int(require(sp, "audio_bos_token_id", "prefix ids")), int(require(sp, "text_eos_token_id", "prefix ids"))
        norm_proj = bool(require(sp, "normalize_projected_hidden", "condition"))
        codec_eos = int(require(sp, "codec_eos_token_id", "codec eos"))
        min_new, max_new = int(require(sp, "min_new_token", "AR bounds")), int(require(sp, "max_new_token", "AR bounds"))
        samp, voc = require(sp, "talker_sampling", "sampling contract"), require(sp, "vocoder", "vocoder contract")
        samp_vals = (
            float(require(samp, "temperature", "sampling")), float(require(samp, "top_p", "sampling")),
            int(require(samp, "top_k", "sampling")), int(require(samp, "top_min_tokens_to_keep", "sampling")),
            float(require(samp, "repetition_penalty", "sampling")), int(require(samp, "repetition_window", "sampling")),
        )
        spk_prefix = str(require(sp, "speaker_constants", "speaker constants"))
        req_spk = str(self.resolved.get("global.speaker") or require(sp, "default_speaker", "speaker selection")).lower()
        n_steps, cfg_rate = int(require(voc, "n_timesteps", "CFM")), float(require(voc, "inference_cfg_rate", "CFM"))
        mel_bins, sample_rate = int(require(voc, "mel_bins", "vocoder geometry")), int(require(voc, "sample_rate", "vocoder output"))
        slots = {k: require(comps, k, "speech components") for k in (
            "text_embedding", "hidden_projection", "backbone", "codec_head",
            "codec_embedding", "flow_encoder", "flow_decoder", "vocoder",
        )}
        seed_v = self.resolved.get("global.seed")
        if seed_v is None:
            seed_v = self.ctx.pkg.defaults.get("seed")
        if seed_v is None:
            raise RuntimeError("ZERO FALLBACK: no RNG seed \u2014 the build must emit generation.seed into defaults.json.")
        seed = int(seed_v)
        # ── 1. tts span over the full sequence ──────────────────────
        span_ids, span_hidden, lo, hi = self._extract_tts_span(tts_bos, tts_eos, state["full_ids"], state["lm_hidden"], device)
        log.debug(f"   [speech_cfm] tts span [{lo}:{hi}) \u2014 {len(span_ids)} tokens, seed={seed}")
        # ── 2. condition: additive merge + prefix ────────────────────
        prefix = self._build_speech_prefix(audio_bos, text_eos, norm_proj, slots["text_embedding"], slots["hidden_projection"], span_ids, span_hidden, device, dtype)
        # ── 3. codec AR loop (shared seeded frontier) ────────────────
        codes = self._generate_codec_codes(codec_eos, min_new, max_new, samp_vals, slots, prefix, seed, device, dtype)
        # ── 4. token2wav: constants → flow → CFM → vocoder ──────────
        wav, sample_rate = self._run_cfm_vocoder(spk_prefix, req_spk, n_steps, cfg_rate, mel_bins, sample_rate, slots, span_ids, codes, seed, device, dtype)
        self.resolved["global.output_audio"] = wav.reshape(-1).float()
        self.resolved["global.audio_sample_rate"] = sample_rate
        log.debug(f"   [speech_cfm] waveform {int(wav.numel())} samples @ {sample_rate} Hz in {time.perf_counter() - t0:.1f}s")
