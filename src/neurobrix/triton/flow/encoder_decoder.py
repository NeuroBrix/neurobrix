"""Triton EncoderDecoderEngine - zero torch encoder-decoder flow.

Ported from core/flow/encoder_decoder.py. Handles models like Whisper:
encoder processes input features, decoder generates tokens autoregressively
with cross-attention from encoder output.

No torch imports in this file (except at audio preprocessing boundary).
"""

from neurobrix.core.module.sampling_contract import sampling_value as _sampling_value
import time

from neurobrix.triton.flow.decoder_call import decoder_call   # the decoder call, once per branch
from neurobrix import decode_progress, decode_stop
from neurobrix.core.config.container_contract import read_fact   # contract facts, read by name
from neurobrix.core.flow.shared_steps import effective_sampling as _effective_sampling   # both branches read the sampling alike
from neurobrix.core.flow.shared_steps import maybe_log_topk   # both branches
from neurobrix.core.flow.shared_steps import (
    inject_tied_embed_weight, prepare_logits_head, require_logits_head,
    run_head_executor, unload_encoder_decoder_components,
)
import numpy as np
from typing import Any, Dict, Optional

import nbxtensor
from nbxtensor import DType, Tensor
from nbxtensor.memory import parse_device_idx, release_flow_memory, transfer_tensor
from nbxtensor.random import apply_repetition_penalty, draw_from_probabilities
from neurobrix.core.flow.base import ComponentFlowHandler   # the executor's four component callables, both branches
import logging
from nbxtensor import device as _nbx_device
from neurobrix.triton.dtype import out_of_graph_store_half
_log = logging.getLogger(__name__)


class TritonEncoderDecoderEngine(ComponentFlowHandler):
    """
    Triton-mode encoder-decoder cross-attention flow.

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

    def execute(self) -> Dict[str, Any]:
        """Execute encoder-decoder pipeline."""
        flow = self.ctx.pkg.topology.get("flow", {})
        audio_config = flow.get("audio", {})
        stages = audio_config.get("stages", [])
        defaults = self.ctx.pkg.defaults

        # -- Step 1: Preprocess audio input (zero-torch numpy front-end) --
        from neurobrix.triton.audio_frontend import preprocess_audio_input_np
        preprocess_audio_input_np(self.ctx, audio_config, stages)

        # -- Step 2: Forward encoder --
        encoder_stage = None
        decoder_stage = None
        for s in stages:
            exec_type = s.get("execution", "forward")
            if exec_type == "forward":
                encoder_stage = s
            elif exec_type == "autoregressive":
                decoder_stage = s

        if encoder_stage is None or decoder_stage is None:
            raise RuntimeError(
                "ZERO FALLBACK: encoder_decoder flow requires one 'forward' stage "
                "(encoder) and one 'autoregressive' stage (decoder)."
            )

        enc_name = encoder_stage["component"]
        dec_name = decoder_stage["component"]

        # Long-form (D-STT-LONGFORM-CHUNKING, R30 mirror of the compiled
        # flow): audio longer than one window runs the vendor's
        # timestamp-seek algorithm (rules in
        # core/module/audio/stt_longform.py, numpy, shared). One window
        # == the exact pre-change path.
        _seek_ctx = getattr(self.ctx, "_stt_seek", None)
        _all_ids: list = []
        _all_texts: list = []
        _feat_var = audio_config.get("input", {}).get(
            "variable", "global.input_features")
        _feat_short = _feat_var.split(".")[-1]
        _seek = 0
        _seek_total = len(_seek_ctx["audio"]) if _seek_ctx else 0
        _ts_ids = None
        if _seek_ctx:
            from neurobrix.core.module.audio.stt_longform import whisper_timestamp_ids
            _ts_ids = whisper_timestamp_ids(defaults)
            if _ts_ids is None:
                raise RuntimeError(
                    "Long-form audio needs the model's timestamp token data "
                    "(no_timestamps_token_id) in defaults.json; this container "
                    "was built before the toolchain copied it. Rebuild it with "
                    "the current toolchain, or pass audio no longer than one "
                    f"window ({_seek_ctx['chunk_s']:.0f} s).")
            _log.debug(f"   [Audio·np] Long-form: timestamp seek over "
                       f"{_seek_total / _seek_ctx['sr']:.1f} s")

        _n_win = 0
        while True:
            if _seek_ctx and _n_win > 0:
                from neurobrix.core.module.audio.mel_dsp import whisper_window_mel
                _wf = _seek_ctx["build"](whisper_window_mel(_seek_ctx, _seek))
                self.ctx.variable_resolver.resolved[_feat_var] = _wf
                self.ctx.variable_resolver.resolved[_feat_short] = _wf
            _n_win += 1
            _mel_frames = int(self.ctx.variable_resolver.resolved[_feat_var].shape[-1])

            _log.debug("%s", f"   [{enc_name}] Running encoder..." +
                             (f" (window {_n_win} at {_seek / _seek_ctx['sr']:.2f} s)"
                              if _seek_ctx else ""))
            start = time.perf_counter()
            self._ensure_weights_loaded(enc_name)
            self._execute_component(enc_name, "forward", None)
            enc_elapsed = (time.perf_counter() - start) * 1000
            _log.debug(f"   [{enc_name}] Done in {enc_elapsed:.0f}ms")

            # Store encoder output for cross-attention
            encoder_output = _get_component_output(self.ctx, enc_name)
            if encoder_output is not None:
                self.ctx.variable_resolver.resolved[f"{enc_name}.output_0"] = encoder_output
            _prog0 = __import__("os").environ.get("NBX_DECODE_PROGRESS")
            if _prog0 and encoder_output is not None:  # gated diagnostic - encoder sanity
                try:
                    import numpy as _np
                    _eo = encoder_output.numpy()
                    with open(_prog0, "w", encoding="utf-8") as _pf:
                        _pf.write(f"ENCODER shape={_eo.shape} l2={float(_np.linalg.norm(_eo)):.3f} "
                                  f"mean={float(_eo.mean()):.5f} std={float(_eo.std()):.5f} "
                                  f"nan={bool(_np.isnan(_eo).any())} "
                                  f"head={_np.round(_eo.flatten()[:6],4).tolist()}\n")
                        _pf.flush()
                except Exception:
                    pass

            _adv = self._decode_one_window(
                decoder_stage, dec_name, defaults, _all_ids, _all_texts,
                seek_ctx=_seek_ctx, ts_ids=_ts_ids, mel_frames=_mel_frames,
                encoder_frames=(int(encoder_output.shape[1])
                                if encoder_output is not None else None))
            if not _seek_ctx:
                break
            if decode_stop.honoured_at() is not None:
                break   # a stop ended this window: no further window is decoded
            _seek += _adv if _adv else _seek_ctx["nsamp"]
            if _seek >= _seek_total:
                break

        if not self.ctx.persistent_mode:
            unload_encoder_decoder_components(
                self.ctx, self._unload_component_weights, release_flow_memory,
                flow, decoder_stage, enc_name, dec_name)

        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = _all_ids
        if _n_win > 1:
            text = " ".join(t.strip() for t in _all_texts if t and t.strip())
            self.ctx.variable_resolver.resolved["global.transcription"] = text
            _log.debug(f"   [Output] Transcription ({_n_win} windows): "
                       f"{text[:100]}{'...' if len(text) > 100 else ''}")
        else:
            from neurobrix.triton.audio_frontend import postprocess_text_output_np
            postprocess_text_output_np(self.ctx)

        return self.ctx.variable_resolver.resolve_all()

    def _decoder_kv_interceptor(self, dec_name: str, max_tokens: int):
        """The decoder's Tensor KV cache for one window - the shared opener of every decoding
        flow (`triton/flow/decoder_cache.py`), or None (recompute oracle, or no self-attention)."""
        from neurobrix.triton.flow.decoder_cache import open_decoder_cache
        return open_decoder_cache(self.ctx, dec_name, max_tokens)

    def _forced_map_for_window(self, defaults, ts_ids, timestamps: bool):
        from neurobrix.core.module.audio.stt_longform import whisper_forced_map
        res = self.ctx.variable_resolver.resolved
        return whisper_forced_map(
            defaults, ts_ids, timestamps=timestamps,
            language=res.get("global.language") or res.get("language"),
            task=res.get("global.task") or res.get("task"),
            tokenizer=self.ctx.modules.get("tokenizer"),
        )

    def _decode_one_window(self, decoder_stage, dec_name, defaults,
                           _all_ids, _all_texts, seek_ctx=None, ts_ids=None,
                           mel_frames=None, encoder_frames=None):
        """Decode one window; in long-form returns the seek advance in
        samples (None = consume the whole window). Mirror of the
        compiled flow."""
        # -- Step 3: Autoregressive decode with cross-attention --
        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        max_tokens = decode_bound(defaults.get("max_tokens"))
        if max_tokens is None:
            raise RuntimeError("ZERO FALLBACK: max_tokens missing from defaults.json.")
        temperature = defaults.get("temperature")
        if temperature is None:
            raise RuntimeError("ZERO FALLBACK: temperature missing from defaults.json.")
        from neurobrix.core.module.tokenizer.contract import facts_of
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "encoder_decoder (triton)").require("eos_token_id")
        # contract 2.7.5 (amendment 4): the decoder's first id is the creator's generation fact, never the EOS id
        decoder_start_token_id = read_fact(defaults, "decoder_start_token_id",
                                           where="encoder_decoder runtime/defaults.json", kind=int)
        logits_source = decoder_stage.get("logits_source", "embed_weight_tied")
        repetition_penalty = _sampling_value(self.ctx.variable_resolver.resolved, defaults, "repetition_penalty", "encoder_decoder")

        # Sampling-parameter contract: this path implements temperature
        # and the repetition penalty only. Anything else configured here
        # would be silently dropped, so refuse instead. See
        # core/module/sampling_contract.py.
        from neurobrix.core.module.sampling_contract import (
            enforce_sampling_support)
        _samp_cfg, _samp_explicit = _effective_sampling(
            self.ctx, defaults)
        enforce_sampling_support(
            "encoder_decoder (triton)", ("temperature", "repetition_penalty"),
            _samp_cfg, explicit=_samp_explicit)

        # Forced decoder positions and the prompt length (mirror of the
        # compiled flow; long-form drops a forced <|notimestamps|>).
        from neurobrix.core.module.audio.stt_longform import (
            whisper_begin_index)
        forced_map = self._forced_map_for_window(defaults, ts_ids, seek_ctx is not None)
        begin = whisper_begin_index(forced_map)

        _log.debug(f"   [{dec_name}] Generating tokens (max={max_tokens})...")
        start = time.perf_counter()
        self._ensure_weights_loaded(dec_name)
        head_name = prepare_logits_head(self.ctx, self._ensure_weights_loaded, decoder_stage)

        # Get embed weight for weight-tied logits
        embed_weight = _get_embed_weight(self.ctx, dec_name)

        inject_tied_embed_weight(self.ctx, dec_name, embed_weight)

        device_idx = parse_device_idx(self.ctx.primary_device)
        _nbx_device.select(device_idx)
        generated_ids = [decoder_start_token_id]

        # R30 mirror of the compiled flow's decoder KV cache (Tensor brick):
        # self-attentions cached, cross-attentions native, positional arange
        # offset, one token per step. NBX_KV_RECOMPUTE=1 = the recompute oracle.
        kv = self._decoder_kv_interceptor(dec_name, max_tokens)
        for step in range(1, max_tokens):
            if kv is not None:
                if step > 1:
                    kv.update_position_offset()
                ids_np = np.array([generated_ids[-1:]], dtype=np.int64)
            else:
                ids_np = np.array([generated_ids], dtype=np.int64)
            input_ids = Tensor.from_numpy(ids_np)
            self.ctx.variable_resolver.resolved["global.input_ids"] = input_ids
            self.ctx.variable_resolver.resolved["input_ids"] = input_ids

            embed_weight = decoder_call(self.ctx, self._execute_component, dec_name, embed_weight, lambda: _get_embed_weight(self.ctx, dec_name))
            if kv is not None and step == 1:
                kv.set_decode_mode()

            decoder_output = _get_component_output(self.ctx, dec_name)
            if decoder_output is None:
                break

            logits = (_compute_logits(self.ctx, decoder_output, embed_weight, logits_source, head_name=head_name, ensure_weights_fn=self._ensure_weights_loaded)
                      if head_name else _compute_logits(self.ctx, decoder_output, embed_weight, logits_source))

            current_pos = len(generated_ids)
            if current_pos in forced_map and forced_map[current_pos] is not None:
                next_token = forced_map[current_pos]
            else:
                next_token = _sample_token_nbx(
                    logits, temperature,
                    generated_ids=generated_ids,
                    repetition_penalty=repetition_penalty,
                    defaults=defaults, ts_ids=ts_ids, begin=begin,
                    timestamps=seek_ctx is not None, eos_token_id=eos_token_id,
                )

            generated_ids.append(next_token)
            # the per-token event every decoding flow emits (listener, run tally,
            # flow.first_token); the file line below keeps its decoder statistics
            decode_progress.emit(step - 1, step, int(next_token), next_token == eos_token_id)
            _prog = __import__("os").environ.get("NBX_DECODE_PROGRESS")
            if _prog:  # gated, off by default - file write is immune to stdout buffering
                _stat = ""
                try:
                    import numpy as _np
                    _do = decoder_output.numpy()
                    _lt = _do.reshape(-1, _do.shape[-1])[-1]  # last-token hidden (drives logits)
                    _stat = (f" dec_l2={float(_np.linalg.norm(_lt)):.4f}"
                             f" dec_mean={float(_lt.mean()):.5f}"
                             f" dec_head={_np.round(_lt[:4],4).tolist()}")
                except Exception as _e:
                    _stat = f" (dec-stat err: {_e})"
                with open(_prog, "a", encoding="utf-8") as _pf:
                    _pf.write(f"step={step} last={next_token}{_stat}\n")
                    _pf.flush()
            if next_token == eos_token_id:
                break
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            if decode_stop.requested(len(generated_ids)):
                break

        dec_elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{dec_name}] Generated {len(generated_ids)} tokens in {dec_elapsed:.0f}ms")

        # Timestamp seek - the vendor's rule (stt_longform.whisper_seek),
        # mirror of the compiled flow: drop the unfinished trailing
        # segment, advance to the last complete segment's end; the
        # advance is measured from the run's own mel/encoder frame ratio.
        advance_samples = None
        if seek_ctx is not None:
            from neurobrix.core.module.audio.stt_longform import (
                whisper_advance_samples, whisper_seek)
            _adv_idx, _keep = whisper_seek(generated_ids, begin, ts_ids[1], eos_token_id)
            if _adv_idx is not None and not encoder_frames:
                raise RuntimeError("ZERO FALLBACK: long-form seek needs the encoder output frame count.")
            if _adv_idx is not None and _adv_idx > 0:
                generated_ids = generated_ids[:_keep]
                advance_samples = whisper_advance_samples(
                    _adv_idx, mel_frames, encoder_frames, seek_ctx["hop"])
                _log.debug(f"   [{dec_name}] seek +{advance_samples / seek_ctx['sr']:.2f} s "
                           f"(end of the last complete segment)")
            else:
                _log.debug(f"   [{dec_name}] seek: whole window")
        _all_ids.extend(generated_ids)
        tokenizer = self.ctx.modules.get("tokenizer")
        if tokenizer is not None:
            from neurobrix.triton.core.module.audio.output_processor import AudioOutputProcessor
            _all_texts.append(
                AudioOutputProcessor.decode_tokens(generated_ids, tokenizer))
        else:
            _all_texts.append(str(generated_ids))
        return advance_samples


# -----------------------------------------------------------------
# Module-level helpers (zero torch)
# -----------------------------------------------------------------

def _get_component_output(ctx, comp_name) -> Optional[Tensor]:
    """Get a component's primary output tensor."""
    resolved = ctx.variable_resolver.resolved
    for key in [f"{comp_name}.output_0", f"{comp_name}.last_hidden_state", f"{comp_name}.output"]:
        if key in resolved:
            val = resolved[key]
            if isinstance(val, Tensor) or _is_tensor(val):
                return val
    return None


def tied_embedding_name(shapes):
    """The weight the weight-tied logits read, from {weight name: shape} in the component's order: the first name holding
    `token_embed` (NeuroTax), else the 2-D `embed` weight with the most rows; None when there is none. One rule for the
    flow (`_get_embed_weight`) and the derived census (`tools/derived_census._encoder_decoder_sites`)."""
    for key in shapes:
        if "token_embed" in key:
            return key
    best = None
    for key, shp in shapes.items():
        if "embed" in key and len(shp) == 2 and (best is None or shp[0] > shapes[best][0]):
            best = key
    return best


def _get_embed_weight(ctx, comp_name):
    """Get TOKEN embedding weight for weight-tied logits (`tied_embedding_name`)."""
    executor = ctx.executors.get(comp_name)
    if executor is not None and hasattr(executor, '_weights'):
        # every weight by name, a shape where it has one (an entry without one is no embedding: its name is seen,
        # its rows never compared - the whisper decoder holds such entries, 2026-10-22 gate)
        name = tied_embedding_name({k: tuple(getattr(w, "shape", ()) or ()) for k, w in executor._weights.items()})
        return None if name is None else executor._weights[name]
    return None


def _compute_logits(
    ctx, hidden_states, embed_weight, logits_source,
    head_name: Optional[str] = None, ensure_weights_fn=None,
):
    """Compute logits from hidden states.

    For triton mode, head components run through executor.run() and
    weight-tied logits use a manual matmul via the kernel dispatcher.
    """
    # Extract last hidden state
    if hasattr(hidden_states, 'shape') and len(hidden_states.shape) >= 3:
        # hidden_states[:, -1:, :]
        last_dim = hidden_states.shape[1]
        # Use select to get last position
        last_hidden = hidden_states.select(1, last_dim - 1).unsqueeze(1)
    else:
        last_hidden = hidden_states

    if logits_source in ("head", "lm_head"):
        resolved_head = require_logits_head(ctx, logits_source, head_name)
        if ensure_weights_fn is not None:
            ensure_weights_fn(resolved_head)
        executor = ctx.executors[resolved_head]
        head_dev_str = getattr(executor, "device", None)
        if head_dev_str and hasattr(last_hidden, "device") and hasattr(last_hidden.device, "index"):
            head_dev = parse_device_idx(head_dev_str)
            if last_hidden.device.kind == "cpu" or last_hidden.device.index != head_dev:
                last_hidden = transfer_tensor(last_hidden, head_dev)
        if hasattr(last_hidden, "is_contiguous") and not last_hidden.is_contiguous():
            last_hidden = last_hidden.contiguous()
        return run_head_executor(executor, last_hidden)

    if logits_source in ("embed_weight_tied", "tied") and embed_weight is not None:
        # matmul: last_hidden @ embed_weight.T
        # Use the graph executor's run for the matmul if available,
        # otherwise fall back to kernel dispatch
        w_t = embed_weight.transpose(0, 1) if embed_weight.ndim == 2 else embed_weight
        if last_hidden.ndim > 2:
            # lm_head over [..., H]: the 2-D `mm` kernel needs flat [M, H].
            lead, hdim = last_hidden.shape[:-1], last_hidden.shape[-1]
            m = 1
            for d in lead:
                m *= d
            out = nbxtensor.mm(last_hidden.reshape(m, hdim), w_t, contract_half=out_of_graph_store_half())
            return out.reshape(*lead, out.shape[-1])
        return nbxtensor.mm(last_hidden, w_t, contract_half=out_of_graph_store_half())

    return last_hidden


def _sample_token_nbx(logits, temperature, generated_ids=None, repetition_penalty=1.0,
                      defaults=None, ts_ids=None, begin=1, timestamps=False, eos_token_id=None) -> int:
    """Sample next token from logits.

    For sampling we need argmax or multinomial. In triton mode,
    we read logits to CPU via numpy for sampling (small tensor).
    `defaults`/`ts_ids`/`timestamps`: the vendor logit rules (suppression
    lists; the timestamp grammar in long-form) applied on the numpy row -
    shared with the compiled flow through stt_longform.
    """
    # Read last position logits
    if hasattr(logits, 'shape') and len(logits.shape) >= 3:
        last_logits_tensor = logits.select(1, logits.shape[1] - 1)
    else:
        last_logits_tensor = logits

    has_rules = defaults is not None and (
        timestamps or defaults.get("suppress_tokens") or defaults.get("begin_suppress_tokens")
    )
    if (
        isinstance(last_logits_tensor, Tensor)
        and temperature == 0
        and (repetition_penalty == 1.0 or not generated_ids)
        and not has_rules
    ):
        return int(np.asarray(nbxtensor.argmax(last_logits_tensor, dim=-1).numpy()).reshape(-1)[0])

    # Transfer to CPU via numpy for sampling: read at its width once, then penalty, rules, temperature and draw in fp32
    # whatever the head stored, as vLLM (the owner, 2026-10-26 19:21) - never computed in half.
    if isinstance(last_logits_tensor, Tensor) and last_logits_tensor.nbx_dtype != DType.float32:
        last_logits_tensor = last_logits_tensor.to(DType.float32)   # bf16 has no numpy type: widened on the device
    last_logits_np = np.array(_to_numpy(last_logits_tensor), dtype=np.float32, copy=True)

    if last_logits_np.ndim > 1:
        last_logits_np = last_logits_np[0]  # First batch

    apply_repetition_penalty(last_logits_np, generated_ids, repetition_penalty)
    maybe_log_topk(last_logits_np, len(generated_ids or []), "triton", "raw")
    if has_rules:
        from neurobrix.core.module.audio.stt_longform import apply_whisper_logit_rules
        # Each step receives a fresh np.ndarray from _to_numpy(last_logits_t) / float32_host,
        # so in-place logit masking cannot alias across steps or tensors.
        apply_whisper_logit_rules(last_logits_np, generated_ids or [], defaults, ts_ids,
                                  begin, timestamps=timestamps, eos_token_id=eos_token_id)
        maybe_log_topk(last_logits_np, len(generated_ids or []), "triton", "rules")

    return draw_from_probabilities(last_logits_np, temperature)        # greedy at 0, else numpy's global stream


def _to_numpy(tensor) -> np.ndarray:
    """Convert any tensor to numpy array."""
    if isinstance(tensor, np.ndarray):
        return tensor
    if isinstance(tensor, Tensor):
        return tensor.numpy()
    return np.array(tensor)


def _is_tensor(val) -> bool:
    """Check if val is any tensor type."""
    return hasattr(val, 'shape') and hasattr(val, 'dtype')
