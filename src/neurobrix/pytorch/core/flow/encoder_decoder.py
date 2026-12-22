"""
EncoderDecoderEngine - Encoder-Decoder with Cross-Attention Flow

Handles models like Whisper: encoder processes input features,
decoder generates tokens autoregressively with cross-attention
from encoder output.

ZERO SEMANTIC: No knowledge of "Whisper" or "speech".
ZERO HARDCODE: All parameters from NBX container.
"""
import time
from neurobrix.pytorch.flow.decoder_call import decoder_call   # the decoder call, once per branch
from neurobrix import decode_progress, decode_stop
import torch
from neurobrix.pytorch.core.device_utils import device_multinomial
from neurobrix.core.memory.manager import release_flow_memory
from typing import Any, Dict, List, Optional
from neurobrix.core.flow.base import register_flow
from neurobrix.pytorch.core.flow.base import TorchComponentFlowHandler   # its components' outputs read as torch tensors
from neurobrix.core.flow.shared_steps import effective_sampling as _effective_sampling   # both branches read the sampling alike
from neurobrix.core.flow.shared_steps import maybe_log_topk   # both branches
from neurobrix.core.flow.shared_steps import (
    inject_tied_embed_weight, prepare_logits_head, require_logits_head,
    run_head_executor, unload_encoder_decoder_components,
)
from neurobrix.core.flow.encoder_decoder import log  # this file's pure names: one object, shared state


@register_flow("encoder_decoder")
class EncoderDecoderEngine(TorchComponentFlowHandler):
    """
    Encoder-decoder cross-attention flow.

    topology.flow.audio:
        direction: stt
        stages:
          - component: model.encoder
            execution: forward
          - component: model.decoder
            execution: autoregressive
            cross_attention_from: model.encoder
            logits_source: embed_weight_tied | tied | self | lm_head | head
    """

    def _resolve_stages_and_seek(self, stages, defaults):
        """Resolve encoder/decoder stages (last match per role) and long-form timestamp-seek state."""
        encoder_stage, decoder_stage = None, None
        for s in stages:
            ex = s.get("execution", "forward")
            if ex == "forward":
                encoder_stage = s
            elif ex == "autoregressive":
                decoder_stage = s
        if encoder_stage is None or decoder_stage is None:
            raise RuntimeError("ZERO FALLBACK: encoder_decoder flow requires one 'forward' stage (encoder) and one 'autoregressive' stage (decoder).")
        # Long-form (D-STT-LONGFORM-CHUNKING): audio longer than one
        # window runs the vendor's timestamp-seek algorithm - decode a
        # window with timestamps, seek to the end of its last complete
        # segment, decode again from there (rules in
        # core/module/audio/stt_longform.py, shared with the triton
        # mirror). One window == the exact pre-change path. Weights stay
        # loaded across windows and unload once after the loop.
        seek_ctx = getattr(self.ctx, "_stt_seek", None)
        ts_ids = None
        if seek_ctx:
            from neurobrix.core.module.audio.stt_longform import whisper_timestamp_ids
            ts_ids = whisper_timestamp_ids(defaults)
            if ts_ids is None:
                raise RuntimeError(
                    "Long-form audio needs the model's timestamp token data (no_timestamps_token_id) in defaults.json; "
                    f"this container was built before the toolchain copied it. Rebuild it with the current toolchain, or pass audio no longer than one window ({seek_ctx['chunk_s']:.0f} s)."
                )
            log.debug(f"   [Audio] Long-form: timestamp seek over {len(seek_ctx['audio']) / seek_ctx['sr']:.1f} s")
        return encoder_stage, decoder_stage, seek_ctx, ts_ids

    def _run_encoder_window(self, enc_name: str, n_win: int, seek: int, seek_ctx):
        """Run the encoder on the current window and store its output for cross-attention."""
        log.debug("%s", f"   [{enc_name}] Running encoder..." + (f" (window {n_win} at {seek / seek_ctx['sr']:.2f} s)" if seek_ctx else ""))
        start = time.perf_counter()
        self._ensure_weights_loaded(enc_name)
        self._execute_component(enc_name, "forward", None)
        log.debug(f"   [{enc_name}] Done in {(time.perf_counter() - start) * 1000:.0f}ms")
        encoder_output = self._get_component_output(enc_name)
        if encoder_output is not None:
            # Store encoder output for cross-attention
            self.ctx.variable_resolver.resolved[f"{enc_name}.output_0"] = encoder_output
        # gated diagnostic - compiled encoder ref
        prog0 = __import__("os").environ.get("NBX_DECODE_PROGRESS")
        if prog0 and encoder_output is not None:
            try:
                import numpy as _np
                eo = encoder_output.detach().float().cpu().numpy()
                with open(prog0, "w", encoding="utf-8") as pf:
                    pf.write(
                        f"ENCODER shape={eo.shape} l2={float(_np.linalg.norm(eo)):.3f} "
                        f"mean={float(eo.mean()):.5f} std={float(eo.std()):.5f} "
                        f"nan={bool(_np.isnan(eo).any())} head={_np.round(eo.flatten()[:6], 4).tolist()}\n"
                    )
                    pf.flush()
            except Exception:
                pass
        return encoder_output

    def execute(self) -> Dict[str, Any]:
        """Execute encoder-decoder pipeline."""
        flow = self.ctx.pkg.topology.get("flow", {})
        audio_config = flow.get("audio", {})
        stages, defaults = audio_config.get("stages", []), self.ctx.pkg.defaults
        # ── Step 1: Preprocess audio input ──
        from neurobrix.pytorch.core.flow.audio_utils import preprocess_audio_input, postprocess_text_output
        preprocess_audio_input(self.ctx, audio_config, stages)
        # ── Step 2: Forward encoder ──
        encoder_stage, decoder_stage, seek_ctx, ts_ids = self._resolve_stages_and_seek(stages, defaults)
        enc_name, dec_name = encoder_stage["component"], decoder_stage["component"]
        feat_var = audio_config.get("input", {}).get("variable", "global.input_features")
        feat_short = feat_var.split(".")[-1]
        all_ids, all_texts, seek, n_win = [], [], 0, 0
        seek_total = len(seek_ctx["audio"]) if seek_ctx else 0
        while True:
            if seek_ctx and n_win > 0:
                from neurobrix.core.module.audio.mel_dsp import whisper_window_mel
                wf = seek_ctx["build"](whisper_window_mel(seek_ctx, seek))
                self.ctx.variable_resolver.resolved[feat_var] = wf
                self.ctx.variable_resolver.resolved[feat_short] = wf
            n_win += 1
            mel_frames = int(self.ctx.variable_resolver.resolved[feat_var].shape[-1])
            encoder_output = self._run_encoder_window(enc_name, n_win, seek, seek_ctx)
            enc_frames = int(encoder_output.shape[1]) if encoder_output is not None else None
            adv = self._decode_one_window(
                decoder_stage, dec_name, defaults, all_ids, all_texts,
                seek_ctx=seek_ctx, ts_ids=ts_ids, mel_frames=mel_frames, encoder_frames=enc_frames,
            )
            if not seek_ctx or decode_stop.honoured_at() is not None:
                break  # a stop ended this window: no further window is decoded
            seek += adv if adv else seek_ctx["nsamp"]
            if seek >= seek_total:
                break
        if not self.ctx.persistent_mode:
            unload_encoder_decoder_components(self.ctx, self._unload_component_weights, release_flow_memory, flow, decoder_stage, enc_name, dec_name)
        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = all_ids
        if n_win > 1:
            text = " ".join(t.strip() for t in all_texts if t and t.strip())
            self.ctx.variable_resolver.resolved["global.transcription"] = text
            log.debug(f"   [Output] Transcription ({n_win} windows): {text[:100]}{'...' if len(text) > 100 else ''}")
        else:
            postprocess_text_output(self.ctx)
        return self.ctx.variable_resolver.resolve_all()

    def _decoder_kv_wrapper(self, dec_name: str, max_tokens: int):
        """The decoder's KV cache for one window - the shared opener of every decoding flow
        (`core/flow/decoder_cache.py`), or None (recompute oracle, or no self-attention)."""
        from neurobrix.core.flow.decoder_cache import open_decoder_cache
        return open_decoder_cache(self.ctx, dec_name, max_tokens)

    def _prepare_decoder_params(self, decoder_stage, defaults, seek_ctx, ts_ids):
        """Validate decoder sampling config and return forced token map and bounds."""
        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        from neurobrix.core.module.sampling_contract import enforce_sampling_support
        from neurobrix.core.module.audio.stt_longform import whisper_begin_index, whisper_forced_map
        max_tokens = decode_bound(defaults.get("max_tokens"))
        if max_tokens is None:
            raise RuntimeError("ZERO FALLBACK: max_tokens missing from defaults.json.")
        temperature = defaults.get("temperature")
        if temperature is None:
            raise RuntimeError("ZERO FALLBACK: temperature missing from defaults.json.")
        from neurobrix.core.module.tokenizer.contract import facts_of
        from neurobrix.core.config.container_contract import read_fact
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "encoder_decoder (compiled)").require("eos_token_id")
        # contract 2.7.5 (amendment 4): the decoder's first id is the creator's generation fact, never the EOS id
        decoder_start_token_id = read_fact(defaults, "decoder_start_token_id",
                                           where="encoder_decoder runtime/defaults.json", kind=int)
        # Sampling-parameter contract: this path implements temperature
        # and the repetition penalty only. Anything else configured here
        # would be silently dropped, so refuse instead. See
        # core/module/sampling_contract.py.
        samp_cfg, samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support("encoder_decoder (compiled)", ("temperature", "repetition_penalty"), samp_cfg, explicit=samp_explicit)
        # Forced decoder positions (language/task tokens) and the prompt
        # length - in long-form the vendor drops a forced
        # <|notimestamps|> (stt_longform.whisper_forced_map).
        from neurobrix.core.module.sampling_contract import sampling_value
        _res = self.ctx.variable_resolver.resolved
        forced_map = whisper_forced_map(
            defaults, ts_ids, timestamps=seek_ctx is not None,
            language=_res.get("global.language") or _res.get("language"),
            task=_res.get("global.task") or _res.get("task"),
            tokenizer=self.ctx.modules.get("tokenizer"),
        )
        return (
            max_tokens, temperature, eos_token_id,
            decoder_start_token_id,
            decoder_stage.get("logits_source", "embed_weight_tied"),
            sampling_value(_res, defaults, "repetition_penalty", "encoder_decoder (compiled)"),
            forced_map, whisper_begin_index(forced_map),
        )

    @staticmethod
    def _log_decode_step(step: int, next_token: int, decoder_output) -> None:
        """Write optional NBX_DECODE_PROGRESS diagnostic line for a decoder step."""
        # gated diagnostic - compiled decoder ref trajectory
        prog = __import__("os").environ.get("NBX_DECODE_PROGRESS")
        if not prog:
            return
        stat = ""
        try:
            import numpy as _np
            do = decoder_output.detach().float().cpu().numpy()
            lt = do.reshape(-1, do.shape[-1])[-1]
            stat = f" dec_l2={float(_np.linalg.norm(lt)):.4f} dec_mean={float(lt.mean()):.5f} dec_head={_np.round(lt[:4],4).tolist()}"
        except Exception as _e:
            stat = f" (dec-stat err: {_e})"
        with open(prog, "a", encoding="utf-8") as pf:
            pf.write(f"step={step} last={next_token}{stat}\n")
            pf.flush()

    def _finish_window_seek(self, dec_name, generated_ids, begin, ts_ids, eos_token_id, seek_ctx, mel_frames, encoder_frames, _all_ids, _all_texts):
        """Trim unfinished trailing long-form segment and append decoded window output."""
        advance_samples = None
        if seek_ctx is not None:
            from neurobrix.core.module.audio.stt_longform import whisper_advance_samples, whisper_seek
            adv_idx, keep = whisper_seek(generated_ids, begin, ts_ids[1], eos_token_id)
            if adv_idx is not None and not encoder_frames:
                raise RuntimeError("ZERO FALLBACK: long-form seek needs the encoder output frame count.")
            # Timestamp seek - the vendor's rule (stt_longform.whisper_seek):
            # an unfinished trailing segment is dropped and decoded again
            # from the last complete segment's end in the next window; a
            # single stamp at the very end, or no stamp pairs, consume the
            # whole window. The advance is measured in samples from the
            # run's own mel/encoder frame ratio, never assumed.
            if adv_idx is not None and adv_idx > 0:
                generated_ids = generated_ids[:keep]
                advance_samples = whisper_advance_samples(adv_idx, mel_frames, encoder_frames, seek_ctx["hop"])
                log.debug(f"   [{dec_name}] seek +{advance_samples / seek_ctx['sr']:.2f} s (end of the last complete segment)")
            else:
                log.debug(f"   [{dec_name}] seek: whole window")
        # Per-window text (timestamp tokens stripped by form); joined by
        # the caller. Single-window callers still run the classic
        # postprocess for byte-identical output.
        _all_ids.extend(generated_ids)
        tokenizer = self.ctx.modules.get("tokenizer")
        if tokenizer is not None:
            from neurobrix.pytorch.core.module.audio.output_processor import AudioOutputProcessor
            _all_texts.append(AudioOutputProcessor.decode_tokens(generated_ids, tokenizer))
        else:
            _all_texts.append(str(generated_ids))
        return advance_samples

    def _decode_one_window(self, decoder_stage, dec_name, defaults,
                           _all_ids, _all_texts, seek_ctx=None, ts_ids=None,
                           mel_frames=None, encoder_frames=None):
        """Decode one window; in long-form returns the seek advance in samples (None = consume the whole window)."""
        # ── Step 3: Autoregressive decode with cross-attention ──
        max_tokens, temperature, eos_token_id, start_id, logits_source, repetition_penalty, forced_map, begin = self._prepare_decoder_params(decoder_stage, defaults, seek_ctx, ts_ids)
        log.debug(f"   [{dec_name}] Generating tokens (max={max_tokens})...")
        start = time.perf_counter()
        self._ensure_weights_loaded(dec_name)
        head_name = prepare_logits_head(self.ctx, self._ensure_weights_loaded, decoder_stage)
        # Get embed weight for weight-tied logits
        embed_weight = self._get_embed_weight(dec_name)
        inject_tied_embed_weight(self.ctx, dec_name, embed_weight)
        device, generated_ids = self.ctx.primary_device, [start_id]
        # Decoder KV cache (the text flow's brick, adopted here): the
        # self-attentions cache their keys/values, the cross-attentions keep
        # the native path (their K/V are the encoder's, constant per window),
        # the positional arange is offset by the cache length, and every step
        # feeds ONE token - the prompt is forced token by token, so the first
        # step is a one-token prefill. Without it the decoder re-ran the whole
        # growing sequence every token (31 passes for 31 tokens, 2026-09-05).
        # NBX_KV_RECOMPUTE=1 keeps the recompute path as the oracle.
        kv = self._decoder_kv_wrapper(dec_name, max_tokens)
        for step in range(1, max_tokens):
            if kv is not None and step > 1:
                kv.update_position_offset()
            token_ids = [generated_ids[-1:]] if kv is not None else [generated_ids]
            input_ids = torch.tensor(token_ids, dtype=torch.long, device=device)
            self.ctx.variable_resolver.resolved["global.input_ids"] = input_ids
            self.ctx.variable_resolver.resolved["input_ids"] = input_ids
            embed_weight = decoder_call(self.ctx, self._execute_component, dec_name, embed_weight, lambda: self._get_embed_weight(dec_name))
            if kv is not None and step == 1:
                kv.set_decode_mode(actual_seq_len=1)
            decoder_output = self._get_component_output(dec_name)
            if decoder_output is None:
                break
            logits = self._compute_logits(decoder_output, embed_weight, logits_source, head_name=head_name) if head_name else self._compute_logits(decoder_output, embed_weight, logits_source)
            pos = len(generated_ids)
            next_token = (
                forced_map[pos] if pos in forced_map and forced_map[pos] is not None
                else self._sample_token(
                    logits, temperature, generated_ids=generated_ids,
                    repetition_penalty=repetition_penalty, defaults=defaults,
                    ts_ids=ts_ids, begin=begin, timestamps=seek_ctx is not None,
                    eos_token_id=eos_token_id,
                )
            )
            generated_ids.append(next_token)
            # the per-token event every decoding flow emits (listener, run tally,
            # flow.first_token); the file line below keeps its decoder statistics
            decode_progress.emit(step - 1, step, int(next_token), next_token == eos_token_id)
            self._log_decode_step(step, next_token, decoder_output)
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            if next_token == eos_token_id or decode_stop.requested(len(generated_ids)):
                break
        log.debug(f"   [{dec_name}] Generated {len(generated_ids)} tokens in {(time.perf_counter() - start) * 1000:.0f}ms")
        return self._finish_window_seek(dec_name, generated_ids, begin, ts_ids, eos_token_id, seek_ctx, mel_frames, encoder_frames, _all_ids, _all_texts)

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _get_embed_weight(self, comp_name: str) -> Optional[torch.Tensor]:
        """Get TOKEN embedding weight for weight-tied logits.

        NeuroTax standard: token_embed.weight (token embeddings).
        Must NOT match embed_positions.weight (positional embeddings)
        which has a different shape and purpose.
        """
        executor = self.ctx.executors.get(comp_name)
        if executor is not None:
            # Priority: exact token_embed match first
            for key in executor._weights:
                if "token_embed" in key:
                    return executor._weights[key]
            # Fallback: largest 2D embed weight (vocab_size > pos_table)
            best = None
            for key in executor._weights:
                if "embed" in key and executor._weights[key].ndim == 2:
                    w = executor._weights[key]
                    if best is None or w.shape[0] > best.shape[0]:
                        best = w
            return best
        return None

    def _compute_logits(
        self, hidden_states: torch.Tensor, embed_weight: Optional[torch.Tensor],
        logits_source: str, head_name: Optional[str] = None,
    ) -> torch.Tensor:
        """Compute logits from hidden states."""
        last_hidden = hidden_states[:, -1:, :]

        if logits_source in ("head", "lm_head"):
            resolved_head = require_logits_head(self.ctx, logits_source, head_name)
            self._ensure_weights_loaded(resolved_head)
            executor = self.ctx.executors[resolved_head]
            return run_head_executor(executor, last_hidden)

        if logits_source in ("embed_weight_tied", "tied") and embed_weight is not None:
            w = embed_weight.to(dtype=last_hidden.dtype)
            return torch.matmul(last_hidden, w.T)

        return last_hidden

    def _sample_token(
        self, logits: torch.Tensor, temperature: float,
        generated_ids: Optional[List[int]] = None,
        repetition_penalty: float = 1.0,
        defaults: Optional[dict] = None, ts_ids=None, begin: int = 1,
        timestamps: bool = False, eos_token_id: Optional[int] = None,
    ) -> int:
        """Sample next token from logits."""
        last_logits = logits[:, -1, :].clone()

        if repetition_penalty != 1.0 and generated_ids:
            for tid in set(generated_ids):
                if last_logits[0, tid] > 0:
                    last_logits[0, tid] /= repetition_penalty
                else:
                    last_logits[0, tid] *= repetition_penalty

        # Vendor logit rules (suppression lists; the timestamp grammar
        # in long-form) - data the build carries; a container without
        # them keeps the exact device argmax path.
        if defaults is not None and (timestamps or defaults.get("suppress_tokens")
                                     or defaults.get("begin_suppress_tokens")):
            from neurobrix.core.module.audio.stt_longform import apply_whisper_logit_rules
            import numpy as _np
            _row = last_logits[0].detach().float().cpu().numpy()
            maybe_log_topk(_row, len(generated_ids or []), "torch", "raw")
            apply_whisper_logit_rules(_row, generated_ids or [], defaults, ts_ids,
                                      begin, timestamps=timestamps, eos_token_id=eos_token_id)
            maybe_log_topk(_row, len(generated_ids or []), "torch", "rules")
            if temperature == 0.0:
                return int(_np.argmax(_row))
            last_logits = torch.from_numpy(_row).to(
                device=last_logits.device, dtype=last_logits.dtype)[None]

        if temperature == 0.0:
            if __import__("os").environ.get("NBX_DECODE_TOPK"):
                maybe_log_topk(last_logits[0].detach().float().cpu().numpy(),
                                len(generated_ids or []), "torch", "raw")
            return last_logits.argmax(dim=-1).item()
        probs = torch.softmax(last_logits / temperature, dim=-1)
        return device_multinomial(probs, 1).item()
