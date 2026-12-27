"""Triton DualAR Engine - zero torch DualAR flow.

Ported from core/flow/dual_ar.py. Handles DualAR architecture:
backbone generates semantic tokens from 3D input [B, N+1, T],
then embeds tokens for codec decoder -> waveform.

No torch imports in hot path.
"""

from neurobrix.core.runtime.run_seed import seed_of
from neurobrix.core.flow.audio_utils import (bind_waveform, creator_nucleus_mask, creator_penalty_window,
                                              creator_slow_penalty_window, dual_ar_ids, dual_ar_prompt_ids,
                                              dual_ar_sampling, ends_turn, request_voice_from_resolved)
from neurobrix.core.module.tokenizer.contract import facts_of
import time
import numpy as np
from typing import Any, Dict, List, Optional

from nbxtensor import DType, Tensor
from nbxtensor.memory import parse_device_idx, release_flow_memory
from nbxtensor.random import (apply_repetition_penalty,
                              draw_from_probabilities as _sample_token_np)   # a census shadow replaces it

# The rule and its history live in core.runtime_values.
from neurobrix.core.runtime_values import max_tokens_of, window_bound
from neurobrix.triton.flow.prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.flow.base import ComponentFlowHandler   # the executor's four component callables, both branches
from neurobrix.core.flow.shared_steps import sole_output
from neurobrix.triton.core.flow.shared_steps import float32_host   # this branch's host read of a tensor
import logging
from neurobrix.core.flow.dual_ar import prompt_columns, reference_turns
from nbxtensor import device as _nbx_device
from neurobrix.triton import census as _triton_census   # the shadow's pace and extent walk (the Triton branch's census)
_log = logging.getLogger(__name__)


class TritonDualAREngine(StatesThePrefilledIds, ComponentFlowHandler):
    """
    Triton-mode DualAR semantic token generation + codec decoding.

    topology.flow.audio:
        direction: tts
        stages:
          - component: model
            execution: dual_ar
          - component: codec.decoder
            execution: forward
    """

    @staticmethod
    def _draw_slow_token(slow_logits: np.ndarray, temperature: float, top_p: float, sampling: Dict[str, Any],
                         seen_ids, sampler_rng) -> int:
        """The slow head's draw, matching fish-speech `logits_to_probs` and `decode_one_token_ar`
        (`inference.py:50-78,120-130`): no vocab mask, repetition penalty on `seen_ids` (`None` at prefill, else
        `creator_slow_penalty_window`), top-p nucleus cut on the unscaled softmax (`cum_probs > top_p`, first kept),
        then temperature scaling and draw. R30 mirror of the PyTorch twin."""
        z = np.array(slow_logits, dtype=np.float64, copy=True)
        apply_repetition_penalty(z, seen_ids, sampling["repetition_penalty"])
        return _sample_token_np(creator_nucleus_mask(z, top_p), temperature, top_p=1.0, seen_ids=None, repetition_penalty=1.0, rng=sampler_rng)

    @staticmethod
    def _run_fast_codebooks(fast_exec, hidden_pos: np.ndarray, slow_token: int, semantic_begin_id: int,
                            num_codebooks: int, temperature: float, top_p: float, sampler_rng, step_idx: int, *,
                            sampling: Dict[str, Any], residual_history: Optional[List[List[int]]]) -> List[int]:
        """The N-1 residual codebooks via the fast/depth transformer, matching fish-speech `logits_to_probs` and
        `decode_one_token_ar` (`inference.py:50-78,145-167`): no penalty at prefill (`residual_history is None`),
        else each codebook penalized on its own `creator_penalty_window`, top-p nucleus cut on the unscaled
        softmax, then temperature scaling and draw. R30 mirror of the PyTorch twin."""
        from neurobrix.triton.flow.decode_topk import log_topk
        ctx = [max(0, slow_token - semantic_begin_id)]
        for _ in range(1, num_codebooks):
            ctx_arr = np.zeros((1, num_codebooks - 1), dtype=np.int64)
            for j, v in enumerate(ctx):
                ctx_arr[0, j] = v
            fout = fast_exec.run({"hidden": Tensor.from_numpy(hidden_pos), "codebook_context": Tensor.from_numpy(ctx_arr)})
            flogits = fout.get("output") if isinstance(fout, dict) else fout
            read_pos = len(ctx)
            cb_logits = float32_host(flogits)[0, read_pos, :sampling["residual_codebook_size"]]
            log_topk(cb_logits, step_idx, tag=f"codebook:{read_pos}")
            z = np.array(cb_logits, dtype=np.float64, copy=True)
            seen = None if residual_history is None else creator_penalty_window(
                residual_history[read_pos], sampling["repetition_window"])
            apply_repetition_penalty(z, seen, sampling["repetition_penalty"])
            sampled = _sample_token_np(creator_nucleus_mask(z, top_p), temperature, top_p=1.0, seen_ids=None, repetition_penalty=1.0, rng=sampler_rng)
            if residual_history is not None:
                residual_history[read_pos].append(sampled)
            ctx.append(sampled)
        return ctx

    def _reference_codes(self, component: str, sounds) -> List[np.ndarray]:
        """The codes [1, codebooks, frames] of each reference sound, by the container's own encoder, loaded once."""
        self._ensure_weights_loaded(component)
        codes = [sole_output(self.ctx.executors[component].run(
            {name: Tensor.from_numpy(a).to(getattr(DType, dt)) for name, a, dt in inputs}), component).numpy()
            for inputs in sounds]
        if not self.ctx.persistent_mode:
            self._unload_component_weights(component)
            release_flow_memory(self.ctx.primary_device)
        return codes

    def execute(self) -> Dict[str, Any]:
        """Execute DualAR pipeline."""
        stages = self.ctx.pkg.topology.get("flow", {}).get("audio", {}).get("stages", [])
        defaults = self.ctx.pkg.defaults

        if not stages:
            raise RuntimeError("ZERO FALLBACK: dual_ar flow requires at least one stage.")

        # -- Step 1: Tokenize text input --
        from neurobrix.triton.core.flow.audio_utils import preprocess_text_input
        preprocess_text_input(self.ctx)

        # -- Step 2: DualAR generation --
        backbone_stage = stages[0]
        comp_name = backbone_stage["component"]
        device_idx = parse_device_idx(self.ctx.primary_device)
        _nbx_device.select(device_idx)

        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        # CLI sampling overrides (global.*) take precedence over the embedded
        # defaults, mirroring the compiled dual_ar flow (R30) - --temperature 0 ⇒
        # greedy. Without this the triton flow silently sampled at the default 0.7.
        _ov = self.ctx.variable_resolver.resolved
        sampling = dual_ar_sampling(_ov, defaults)
        temperature, top_p = sampling["temperature"], sampling["top_p"]
        # Deterministic shared-seed sampler RNG (R27/R28). Same seed + identical
        # numpy sampling algorithm as the pytorch dual_ar path ⇒ all 4 modes draw
        # the same randoms, so equal (fp16-close) logits sample equal tokens →
        # reproducible 4/4 under sampling (greedy --temperature 0 is the floor).
        sampler_rng = np.random.RandomState(seed_of(_ov))

        turns = reference_turns(self.ctx, self._reference_codes)   # before the slow model takes its memory
        start = time.perf_counter()

        self._ensure_weights_loaded(comp_name)
        executor = self.ctx.executors[comp_name]

        # Slow model input shape [B, N+1, T] - read the codebook-row count (N+1).
        # The full-grid generation feeds variable length, so the build seq dim is
        # not needed (symbolic seq); only the row count is structural.
        dag = getattr(executor, '_dag', None)
        n_codebooks = None
        if dag:
            for spec in dag.get("tensors", {}).values():
                if spec.get("input_name") == "inp":
                    shape = spec.get("shape", [])
                    if len(shape) >= 2 and isinstance(shape[1], int):
                        n_codebooks = shape[1]
                    break
        if n_codebooks is None:
            raise RuntimeError(f"ZERO FALLBACK (red line 23): the graph of '{comp_name}' declares no fixed codebook-row "
                               f"count on its 'inp' input; the dual-AR grid cannot be built.")

        # Get tokenized input
        input_ids = self.ctx.variable_resolver.resolved.get("global.input_ids")
        if input_ids is None:
            raise RuntimeError("ZERO FALLBACK: DualAR requires tokenized input_ids.")

        input_ids_np = float32_host(input_ids).astype(np.int64)
        if input_ids_np.ndim > 1:
            input_ids_np = input_ids_np.squeeze(0)

        # Full DualAR generation (slow backbone + fast/depth transformer) - R30
        # mirror of core/flow/dual_ar.py (replaces the slow-AR-only + numpy
        # embedding shortcut). Coordination in numpy, COMPUTE via executor.run on
        # Tensors (R33 - the flow handler may use numpy, never torch).
        num_codebooks = n_codebooks - 1      # the acoustic codebooks: the grid's rows hold one semantic row before them

        # The control ids: creator facts the container declares (contract 2.6 and 2.7.3, amendment 15).
        semantic_begin_id, modality_id, stop_ids = dual_ar_ids(self.ctx.pkg.topology, defaults, "dual_ar (triton)")

        fast_exec = self.ctx.executors.get("model.fast")
        if fast_exec is None:
            raise RuntimeError("ZERO FALLBACK: DualAR requires 'model.fast' (rebuild its container with the fast split).")
        self._ensure_weights_loaded("model.fast")

        prompt_ids = dual_ar_prompt_ids(np.asarray(input_ids_np).reshape(-1).tolist(), facts_of(self.ctx.modules.get("tokenizer"), "dual_ar (triton)").bos_token_id, modality_id, self.ctx.modules.get("tokenizer"), voice=request_voice_from_resolved(_ov), defaults=defaults)
        grid_cols = prompt_columns(self.ctx, prompt_ids, turns, num_codebooks, semantic_begin_id)
        prompt_ids = [col[0] for col in grid_cols]
        _log.debug(f"   [{comp_name}] prompt tokens ({len(prompt_ids)}): {prompt_ids[:16]}")
        # The bound: the request's, else the container's; a null (the creator decodes to its max_seq_len) is the
        # window the prompt leaves (contract 2.7.3, amendment 7, fish-speech inference.py:264-266)
        max_tokens = decode_bound(max_tokens_of(_ov, defaults,
                                                open_bound=lambda: window_bound(defaults, len(prompt_ids), plan=self.ctx.plan)))
        _log.debug(f"   [{comp_name}] DualAR generation (max_tokens={max_tokens})...")

        # Post-prefill decode frames (`previous_tokens` in fish-speech `decode_n_tokens`): the prefill step
        # (`step_idx == 0`) is drawn with `previous_tokens=None` and never enters `decode_frames` or `residual_history`.
        acoustic_codes: List[List[int]] = []
        decode_frames: List[List[int]] = []
        residual_history: List[List[int]] = [[] for _ in range(num_codebooks)]   # index 0 unused: codebook 0 is derived

        # The slow decoder decodes on its KV cache (triton/flow/decoder_cache): the whole code
        # grid at the prefill, the one new column afterwards, its position counted by the
        # graph's cumsum and offset by the cache. NBX_KV_RECOMPUTE=1 keeps the whole-grid oracle.
        from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache
        _steps = DecodeSteps(open_decoder_cache(self.ctx, comp_name, max_tokens))
        for step_idx in range(max_tokens):
            clen = len(grid_cols)
            inp = np.zeros((1, n_codebooks, clen), dtype=np.int64)
            for ci, col in enumerate(grid_cols):
                inp[0, :len(col), ci] = col
            for first, past in _steps.passes(clen):      # the grid in chunks past the cache's share of the card
                feed = np.ascontiguousarray(_steps.feed(inp, inp[:, :, -1:], axis=2))
                pos = past - first - 1
                with _steps:
                    out = executor.run({"inp": Tensor.from_numpy(feed)})
            logits, hidden = (out.get("logits"), out.get("hidden_states")) if isinstance(out, dict) else (None, None)
            if logits is None or hidden is None:
                raise RuntimeError("ZERO FALLBACK: slow model must output logits + hidden_states.")
            logits_np = float32_host(logits)
            slow_logits = logits_np[0, pos, :].astype(np.float64)
            hidden_np = float32_host(hidden)            # [1, clen, dim]
            from neurobrix.triton.flow.decode_topk import log_topk
            log_topk(slow_logits, len(acoustic_codes))
            is_prefill = step_idx == 0
            slow_seen = None if is_prefill else creator_slow_penalty_window(decode_frames, sampling["repetition_window"])
            slow_token = self._draw_slow_token(slow_logits, temperature, top_p, sampling, slow_seen, sampler_rng)
            if ends_turn(slow_token, stop_ids):
                break

            ctx = self._run_fast_codebooks(fast_exec, hidden_np[:, pos, :], slow_token, semantic_begin_id,
                                           num_codebooks, temperature, top_p, sampler_rng, len(acoustic_codes) + 1,
                                           sampling=sampling,
                                           residual_history=None if is_prefill else residual_history)
            frame = [slow_token] + ctx
            acoustic_codes.append(ctx)
            grid_cols.append(frame)
            if not is_prefill:
                decode_frames.append(frame)
            # A census shadow walks the grid by bucket classes, not by columns (the
            # positions up to the bucket's top produce this step's keys): triton/census.py.
            _skip = min(_triton_census.pace(len(grid_cols)), max_tokens - len(acoustic_codes))
            if _skip:
                grid_cols.extend([list(frame)] * _skip)
                decode_frames.extend([list(frame)] * _skip)
                for k in range(1, num_codebooks):
                    residual_history[k].extend([ctx[k]] * _skip)
                acoustic_codes.extend([list(ctx)] * _skip)
            if len(acoustic_codes) >= max_tokens:
                break

        elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{comp_name}] Generated {len(acoustic_codes)} positions in {elapsed:.0f}ms")
        if not acoustic_codes:
            raise RuntimeError("ZERO FALLBACK: DualAR produced no audio frames.")

        # -- Step 3: acoustic codes -> codec.quantizer.decode (RVQ) -> features --
        # Build the code grid [1, num_codebooks, T] and dequantize via the codec's
        # residual-VQ decoder (R30 mirror of core/flow/dual_ar.py). Replaces the old
        # numpy embedding shortcut that fed *semantic embeddings* to the decoder
        # instead of true RVQ features - the root of the near-silent triton audio.
        T = len(acoustic_codes)
        codes_np = np.zeros((1, num_codebooks, T), dtype=np.int64)
        for t, ac in enumerate(acoustic_codes):
            for r, v in enumerate(ac):
                codes_np[0, r, t] = int(v)

        codec_q = "codec.quantizer"
        if codec_q not in self.ctx.executors:
            raise RuntimeError(f"ZERO FALLBACK: DualAR requires '{codec_q}' for RVQ decode.")
        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = [int(c[0]) for c in acoustic_codes]

        self._decode_codes(codes_np, comp_name, stages, max_tokens)

        # -- Step 5: Output waveform --
        bind_waveform(self.ctx.variable_resolver.resolved, stages[-1]["component"])

        return self._resolved_with_the_prefilled_ids(prompt_ids)

    def _decode_codes(self, codes_np: np.ndarray, comp_name: str, stages: list, max_tokens: int) -> None:
        """Steps 3 and 4: the acoustic code grid [1, num_codebooks, T] through the RVQ decode and the
        codec stages - at T, or, in a census shadow, at every key class of T up to max_tokens."""
        codec_q = "codec.quantizer"
        T = codes_np.shape[2]

        def _decode(codes: np.ndarray) -> None:
            self._ensure_weights_loaded(codec_q)
            q_out = self.ctx.executors[codec_q].run({"indices": Tensor.from_numpy(codes)})
            z = q_out.get("output") if isinstance(q_out, dict) else q_out
            if z is None:
                raise RuntimeError("ZERO FALLBACK: codec.quantizer.decode produced no features.")
            _log.debug(f"   [{codec_q}] decode codes {list(codes.shape)} -> features {list(z.shape)}")

            # Bind RVQ features to the decoder input (topology connects
            # model.output_0 -> codec.decoder.x; mirror the compiled binding set).
            for key in ("global.x", "x", "codec.decoder.x", "model.output_0", f"{comp_name}.output_0"):
                self.ctx.variable_resolver.resolved[key] = z

            if not self.ctx.persistent_mode:
                self._unload_component_weights(comp_name)
                self._unload_component_weights("model.fast")
                self._unload_component_weights(codec_q)
                release_flow_memory(self.ctx.primary_device)

            # -- Step 4: Codec decoder (forward stages) --
            for stage in stages[1:]:
                codec_name = stage["component"]
                _log.debug(f"   [{codec_name}] Running forward pass...")
                codec_start = time.perf_counter()
                self._ensure_weights_loaded(codec_name)

                # DAC decoder is fully symbolic (born-at-source seq) - single pass, no
                # build-seq chunking (R30 mirror of core/flow/dual_ar.py).
                self._execute_component(codec_name, "forward", None)

                codec_elapsed = (time.perf_counter() - codec_start) * 1000
                _log.debug(f"   [{codec_name}] Done in {codec_elapsed:.0f}ms")

                if not self.ctx.persistent_mode:
                    self._unload_component_weights(codec_name)
                    release_flow_memory(self.ctx.primary_device)

        from neurobrix.kernels import census as _census
        if _census.walks_extents():
            # The codec's extent is the number of frames generated before the end token - a
            # value a shadow does not have: it decodes the one length its draws happened to
            # reach, and openaudio's run decoded others (26 misses, 2026-09-28). The census
            # meets every key class of that extent up to the request's token bound.
            _triton_census.walk_extent(1, max_tokens, lambda n: _decode(
                np.ascontiguousarray(codes_np[:, :, np.arange(n) % T])),
                name=f"{codec_q} frames")
        else:
            _decode(codes_np)
