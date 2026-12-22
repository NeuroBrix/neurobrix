"""Generative-speech leg (P-OMNI-GEN §1) - compiled engine.

Runs AFTER the vlm text loop when the request asks --mode audio and the
container declares topology.flow.speech (the registry-emitted contract:
R15 hidden tap, codec ids, sampling contracts, vocoder windowing). The
leg mirrors the vendor pipeline op-for-op:

  thinker per-position hiddens (embeds + tap layer, both available from
  the LAST full re-forward - causal attention makes earlier positions
  invariant to appended tokens)
    -> chatml segmentation by im_start (system skipped, user parts mix
       text_projection(word embeds) with hidden_projection(tap hiddens)
       at multimodal positions, assistant part built from tts specials
       + codec specials with the speaker id)
    -> talker outer codec AR (full re-forward tier, dual_ar precedent):
       codec_head logits -> seeded draw (talker_sampling contract)
    -> per frame, the MTP code_predictor inner AR: prefill
       [past_hidden, last_id_embed] -> head[0]; step g embeds via
       codec_embedding[g-1] -> head[g] (15 residual codes, predictor
       sampling contract)
    -> next talker embed = sum of the 16 group embeds
       (+ trailing_text_hidden[step] | tts_pad_embed)
    -> code2wav chunked decode (chunk/left_context from the contract,
       trim left_context * total_upsample per chunk)
    -> resolved["global.output_audio"]  (the CLI writes the WAV; the
       flow never writes files)

Sampling runs on the PyTorch seeded CPU fp64 draw frontier
(pytorch/seeded_draw.py) - mirror of the Triton seeded_draw frontier (R30/R34).

Every quantity is read from topology.flow.speech / pkg.defaults - no
model names, no literals (ZERO FALLBACK on missing contract keys).
"""
import time
from typing import Any, Dict, List
import torch
from neurobrix.pytorch.seeded_draw import SeededDrawStream
from neurobrix.pytorch.core.flow.table_gather import gather_rows
from neurobrix.core.flow.base import FlowLeg
from neurobrix.core.flow.speech import log, require  # this file's pure names: one object, shared state


class SpeechLeg(FlowLeg):
    """Compiled-engine speech leg over the flow.speech contract."""


    @staticmethod
    def _mrope_positions(seq_len: int, device) -> torch.Tensor:
        # Text-style positions on all three M-RoPE planes (the talker
        # consumes projected hiddens - no spatial grid exists for TTS).
        base = torch.arange(seq_len, dtype=torch.long, device=device)
        return base.view(1, 1, -1).expand(3, 1, -1).contiguous()

    # ── the leg ──

    def _resolve_speech_cfg(self, sp, comps, voc):
        """Validate speaker, RNG seed, contract keys, and component slots at entry."""
        talker_s = require(sp, "talker_sampling", "talker contract")
        pred_s = require(sp, "predictor", "predictor contract")
        speakers = require(sp, "speakers", "speaker map")
        default_speaker = str(sp.get("default_speaker", "")).lower()
        # Request-level knobs (defaults merged by the executor).
        req_speaker = str(self.resolved.get("global.speaker") or default_speaker).lower()
        speaker_map = {k.lower(): v for k, v in speakers.items()}
        if req_speaker not in speaker_map:
            raise RuntimeError(f"ZERO FALLBACK: unknown speaker '{req_speaker}' - declared speakers: {sorted(speakers)}.")
        # Registry-driven seed (generation.seed → defaults.json at build);
        # CLI `--set global.seed` overrides per request. `is None` checks -
        # seed 0 is a legitimate value, never a missing one.
        seed_v = self.resolved.get("global.seed")
        if seed_v is None:
            seed_v = self.ctx.pkg.defaults.get("seed")
        if seed_v is None:
            raise RuntimeError("ZERO FALLBACK: no RNG seed - the build must emit generation.seed into defaults.json (registry-driven); re-import a current build or pass --set global.seed.")
        max_frames = int(self.resolved.get("global.max_audio_frames") or require(talker_s, "max_new_tokens", "talker sampling contract"))
        tts_ids = [int(require(sp, k, "tts specials")) for k in ("tts_bos_token_id", "tts_eos_token_id", "tts_pad_token_id")]
        chatml_ids = tuple(int(require(sp, k, "chatml")) for k in ("im_start_token_id", "system_token_id", "user_token_id", "assistant_token_id"))
        slots = {k: require(comps, k, "speech components") for k in (
            "text_projection", "hidden_projection", "codec_embedding",
            "backbone", "codec_head", "predictor", "predictor_embedding", "vocoder",
        )}
        num_groups, codec_eos = int(require(sp, "num_code_groups", "codec groups")), int(require(sp, "codec_eos_token_id", "codec eos"))
        # Every sampling key is _required - a silent temperature default
        # (1.0 = unscaled multinomial) is the Ming sampling-class trap.
        t_samp = (
            float(require(talker_s, "temperature", "talker sampling")),
            int(require(talker_s, "top_k", "talker sampling")),
            float(require(talker_s, "top_p", "talker sampling")),
            float(require(talker_s, "repetition_penalty", "talker sampling")),
        )
        p_samp = (
            float(require(pred_s, "temperature", "predictor sampling")),
            int(require(pred_s, "top_k", "predictor sampling")),
            float(require(pred_s, "top_p", "predictor sampling")),
        )
        voc_cfg = (
            int(require(voc, "chunk_size", "vocoder windowing")),
            int(require(voc, "left_context_size", "vocoder windowing")),
            list(require(voc, "upsample_rates", "vocoder")) + list(require(voc, "upsampling_ratios", "vocoder")),
            int(require(voc, "sample_rate", "vocoder contract")),
        )
        return req_speaker, int(speaker_map[req_speaker]), int(seed_v), max_frames, tts_ids, chatml_ids, slots, num_groups, codec_eos, t_samp, p_samp, voc_cfg

    def _prepare_tts_special_embeds(self, c_tproj, tts_ids, state, device):
        """Extract thinker tts special embeddings, unload thinker LM if non-persistent, and project specials."""
        # ── 1. thinker-side sequences ─────────────────────────────────
        thinker_embed_w = self.engine._get_embed_weight(state["lm_name"])
        if thinker_embed_w is None:
            raise RuntimeError("ZERO FALLBACK: thinker embed weight not found.")
        # tts specials: thinker word embeds -> text_projection (vendor).
        tts_embeds = gather_rows(thinker_embed_w, tts_ids, device=device, dtype=self.ctx.compute_dtype(c_tproj)).unsqueeze(0)  # [1, 3, 2048]
        # The thinker LM (the placement giant) is finished once its embed
        # rows are extracted - the tap/context activations are plain
        # tensors, independent of the weights. Release it BEFORE loading
        # the talker branch so the two never coexist in VRAM.
        if not self.ctx.persistent_mode:
            from neurobrix.core.memory.manager import release_flow_memory
            self.engine._unload_component_weights(state["lm_name"])
            release_flow_memory(self.ctx.primary_device)
        tts_proj = self._run(c_tproj, hidden_state=tts_embeds)  # [1, 3, 1024]
        return tts_proj[:, 0:1], tts_proj[:, 1:2], tts_proj[:, 2:3]

    def _build_talker_context(self, sp, slots, chatml_ids, state, speaker_id, tts_ids, tts_bos_e, tts_eos_e, tts_pad_e, device, dtype):
        """Segment ChatML turns and build talker_context, talker_ids, and trailing_text_hidden."""
        input_ids, generated_ids = list(state["input_ids"]), list(state["generated_ids"])
        sequences = input_ids + generated_ids
        # [1, S0+n-1, 2048] (embedded context) and [1, S0+n-1, 2048] (thinker hidden tap)
        thinker_embed, thinker_hidden = state["context_embeds"].to(device), state["hidden_tap"].to(device)
        lm_cfg = self.ctx.pkg.defaults.get("lm_config", {})
        mm_ids = {int(lm_cfg.get(k)) for k in ("audio_token_id", "image_token_id", "video_token_id") if lm_cfg.get(k) is not None}
        im_start, system_tok, user_tok, assistant_tok = chatml_ids
        c_tproj, c_hproj, c_cemb = slots["text_projection"], slots["hidden_projection"], slots["codec_embedding"]
        im_starts = [i for i, t in enumerate(input_ids) if t == im_start] + [len(sequences)]
        mm_mask_full = torch.tensor([1 if t in mm_ids else 0 for t in sequences], dtype=torch.bool, device=device).unsqueeze(0)
        s_avail, talker_embeds, talker_ids, trailing_text_hidden = thinker_embed.shape[1], [], [], None
        for i in range(len(im_starts) - 1):
            a, b_c = im_starts[i], min(im_starts[i + 1], s_avail)
            role = sequences[a + 1]
            if role == system_tok:
                continue
            if role == user_tok:
                seg_mask = mm_mask_full[:, a:b_c]
                part = torch.empty((1, b_c - a, tts_pad_e.shape[-1]), device=device, dtype=dtype)
                if bool(seg_mask.any()):
                    part[seg_mask] = self._run(c_hproj, hidden_state=thinker_hidden[:, a:b_c][seg_mask].unsqueeze(0)).squeeze(0).to(dtype)
                part[~seg_mask] = self._run(c_tproj, hidden_state=thinker_embed[:, a:b_c][~seg_mask].unsqueeze(0)).squeeze(0).to(dtype)
                talker_embeds.append(part)
                talker_ids.extend(sequences[a:b_c])
            elif role == assistant_tok and i == len(im_starts) - 2:
                assistant_hidden = self._run(c_tproj, hidden_state=thinker_embed[:, a:b_c])
                lay = require(sp, "assistant_layout", "assistant layout")
                kp, pc, fti, tf, zp = (int(require(lay, k, "assistant layout")) for k in ("keep_prefix", "pad_count", "first_text_index", "trailing_from", "codec_zeros_prefix"))
                codec_specials = [speaker_id if name == "SPEAKER" else int(require(sp, name, "codec specials")) for name in require(lay, "codec_specials_order", "assistant layout")]
                codec_emb = self._run(c_cemb, input=torch.tensor([codec_specials], dtype=torch.long, device=device)).to(device=device, dtype=dtype)  # [1, 6, 1024]
                a_txt = torch.cat((assistant_hidden[:, :kp], tts_pad_e.expand(-1, pc, -1), tts_bos_e, assistant_hidden[:, fti:fti + 1]), dim=1)
                a_cdc = torch.cat((torch.zeros((1, zp, tts_pad_e.shape[-1]), device=device, dtype=dtype), codec_emb), dim=1)
                trailing_text_hidden = torch.cat((assistant_hidden[:, tf:], tts_eos_e), dim=1)
                talker_embeds.append(a_txt + a_cdc)
                talker_ids.extend([tts_ids[2]] * a_txt.shape[1])
            # history assistant parts: vendor skips them
        if trailing_text_hidden is None:
            raise RuntimeError("ZERO FALLBACK: no assistant segment found in the chatml sequence - speech needs a chat-templated prompt (global.chat_mode).")
        return torch.cat(talker_embeds, dim=1).to(dtype), talker_ids, trailing_text_hidden

    def _run_mtp_step(self, c_pred, c_pemb, last_hidden, last_id_embed, c0: int, num_groups: int, stream, p_temp, p_topk, p_topp, device, dtype):
        """Run the inner MTP predictor loop for groups 1..num_groups-1."""
        # predictor MTP: prefill [past_hidden, last_id_embed]
        pred_embeds = torch.cat((last_hidden.to(dtype), last_id_embed), dim=1)  # [1, 2, 1024]
        frame, group_embeds = [c0], [last_id_embed]
        for g in range(num_groups - 1):
            pos = torch.arange(pred_embeds.shape[1], dtype=torch.long, device=device).unsqueeze(0)
            # Mono-step predictor: backbone + in-graph head_index
            # gather -> logits (vendor lm_head[g] applied on every
            # position; the last-position slice below is the AR read).
            pred_logits = self._run(c_pred, inputs_embeds=pred_embeds, position_ids=pos, head_index=torch.tensor([g], dtype=torch.long, device=device))
            # VENDOR PARITY: logits arrive in the model compute dtype;
            # the fp64 conversion below is the seeded-draw frontier
            # boundary, not a compute upcast. The triton leg mirrors
            # this frontier by construction (same graph, same draw -
            # P-OMNI-GEN §1). (No hardcoded fp32 - DtypeEngine doctrine.)
            zg = pred_logits[:, -1, :].reshape(-1).to(torch.float64).cpu().numpy()
            cg = stream.draw(zg, temperature=p_temp, top_k=p_topk, top_p=p_topp)
            frame.append(cg)
            step_embed = self._run(c_pemb, input=torch.tensor([[cg]], dtype=torch.long, device=device), table_index=torch.tensor([g], dtype=torch.long, device=device)).to(device=device, dtype=dtype)
            group_embeds.append(step_embed)
            pred_embeds = torch.cat((pred_embeds, step_embed), dim=1)
        return frame, group_embeds

    def _generate_speech_frames(self, sp, slots, num_groups, codec_eos, t_samp, p_samp, talker_context, talker_ids, trailing_text_hidden, tts_pad_embed, max_frames: int, stream, device, dtype):
        """Run talker outer AR and predictor MTP inner AR to emit codec frames."""
        c_backbone, c_head, c_pred = slots["backbone"], slots["codec_head"], slots["predictor"]
        c_cemb, c_pemb = slots["codec_embedding"], slots["predictor_embedding"]
        # Declared-MoE late fusion for the talker backbone (the same
        # set_moe_config path the thinker uses): the built expert unroll
        # is superseded wholesale in all modes; routing params come from
        # the flow.speech.talker_moe contract.
        talker_moe = sp.get("talker_moe") or {}
        if int(talker_moe.get("num_experts") or 0) > 1:
            texec = self.ctx.executors.get(c_backbone)
            if texec is not None and hasattr(texec, "set_moe_config"):
                texec.set_moe_config(norm_topk_prob=bool(require(talker_moe, "norm_topk_prob", "talker MoE contract")))
        t_temp, t_topk, t_topp, t_pen = t_samp
        p_temp, p_topk, p_topp = p_samp
        frames, seen_codes, gen_step = [], list(talker_ids), 0
        while gen_step < max_frames:
            hidden = self._run(c_backbone, inputs_embeds=talker_context, position_ids=self._mrope_positions(talker_context.shape[1], device))
            last_hidden = hidden[:, -1:, :]  # [1, 1, 1024]
            z = self._run(c_head, input=last_hidden).reshape(-1).to(torch.float64).cpu().numpy()
            c0 = stream.draw(z, temperature=t_temp, top_k=t_topk, top_p=t_topp, seen_ids=seen_codes, repetition_penalty=t_pen)
            if c0 == codec_eos:
                break
            seen_codes.append(c0)
            last_id_embed = self._run(c_cemb, input=torch.tensor([[c0]], dtype=torch.long, device=device)).to(device=device, dtype=dtype)  # [1, 1, 1024]
            frame, group_embeds = self._run_mtp_step(c_pred, c_pemb, last_hidden, last_id_embed, c0, num_groups, stream, p_temp, p_topk, p_topp, device, dtype)
            frames.append(frame)
            inj = trailing_text_hidden[:, gen_step].unsqueeze(1) if gen_step < trailing_text_hidden.shape[1] else tts_pad_embed
            # next talker input: sum of the 16 group embeds (+ text inj)
            next_embed = torch.cat(group_embeds, dim=1).sum(1, keepdim=True) + inj  # [1, 1, 1024]
            talker_context = torch.cat((talker_context, next_embed.to(dtype)), dim=1)
            gen_step += 1
            if gen_step % 25 == 0:
                log.debug(f"   [speech] {gen_step} codec frames ({stream.draws} draws)")
        if not frames:
            raise RuntimeError("ZERO FALLBACK: talker produced zero codec frames (eos at step 0) - inspect the prefill construction.")
        log.debug(f"   [speech] talker done: {len(frames)} frames, {stream.draws} draws")
        return frames

    def _decode_code2wav(self, chunk, left_ctx, ratios, c_voc, frames: List[List[int]], device):
        """Chunked code2wav vocoder decode over generated codec frames."""
        total_upsample = 1
        for r in ratios:
            total_upsample *= int(r)
        codes = torch.tensor(frames, dtype=torch.long, device=device).transpose(0, 1).unsqueeze(0)  # [1, 16, T]
        wavs, start, total_t = [], 0, codes.shape[-1]
        while start < total_t:
            end = min(start + chunk, total_t)
            ctx_sz = left_ctx if start - left_ctx > 0 else start
            wav_chunk = self._run(c_voc, codes=codes[..., start - ctx_sz:end])
            wavs.append(wav_chunk[..., ctx_sz * total_upsample:])
            start = end
        return torch.cat(wavs, dim=-1).float()

    def run(self, state: Dict[str, Any]) -> None:
        sp = self.ctx.pkg.topology.get("flow", {}).get("speech")
        if not sp:
            raise RuntimeError("ZERO FALLBACK: speech leg invoked without topology.flow.speech.")
        t0 = time.perf_counter()
        device = state["hidden_tap"].device
        self._device = device
        comps, voc = require(sp, "components", "functional component slots"), require(sp, "vocoder", "vocoder contract")
        req_speaker, speaker_id, seed, max_frames, tts_ids, chatml_ids, slots, num_groups, codec_eos, t_samp, p_samp, voc_cfg = (
            self._resolve_speech_cfg(sp, comps, voc)
        )
        chunk, left_ctx, ratios, sr = voc_cfg
        dtype = self.ctx.compute_dtype(slots["backbone"])   # the talker's context is the talker's
        stream = SeededDrawStream(seed)
        log.debug(f"   [speech] leg start: speaker={req_speaker}({speaker_id}) seed={seed} max_frames={max_frames}")
        # ── 2. projections + special embeds ──────────────────────────
        tts_bos_e, tts_eos_e, tts_pad_e = self._prepare_tts_special_embeds(slots["text_projection"], tts_ids, state, device)
        # ── 3. chatml segmentation (vendor lines 3975-4035) ──────────
        talker_context, talker_ids, trailing_text_hidden = self._build_talker_context(sp, slots, chatml_ids, state, speaker_id, tts_ids, tts_bos_e, tts_eos_e, tts_pad_e, device, dtype)
        # ── 4. talker outer AR + predictor MTP inner AR ──────────────
        # MTP componentization (maintainer pattern 2026-07-30): every codec
        # embedding lookup and the per-step head projection are GRAPH work
        # (codec_embedding / predictor_embedding lookup components + the
        # mono-step predictor's in-graph head_index gather). The flow owns
        # only the loops, the context concats and the seeded draws (WHEN).
        frames = self._generate_speech_frames(sp, slots, num_groups, codec_eos, t_samp, p_samp, talker_context, talker_ids, trailing_text_hidden, tts_pad_e, max_frames, stream, device, dtype)
        # ── 5. code2wav chunked decode (vendor 3752) ─────────────────
        waveform = self._decode_code2wav(chunk, left_ctx, ratios, slots["vocoder"], frames, device)
        self.resolved["global.output_audio"] = waveform
        log.debug(f"   [speech] waveform {list(waveform.shape)} ({waveform.shape[-1] / sr:.2f}s @ {sr} Hz) in {time.perf_counter() - t0:.1f}s")
