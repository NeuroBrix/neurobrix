"""Triton DualAR Engine - zero torch DualAR flow.

Ported from core/flow/dual_ar.py. Handles DualAR architecture:
backbone generates semantic tokens from 3D input [B, N+1, T],
then embeds tokens for codec decoder -> waveform.

No torch imports in hot path.
"""

from neurobrix.core.flow.audio_utils import (dual_ar_prompt_ids, request_voice_from_resolved, dual_ar_sampling,
                                              creator_penalty_window)
from neurobrix.core.module.tokenizer.contract import facts_of
import time
import numpy as np
from typing import Any, Dict, List

from nbxtensor import Tensor
from nbxtensor.memory import parse_device_idx, release_flow_memory
from nbxtensor.random import draw_from_probabilities as _sample_token_np   # a census shadow replaces it

# The rule and its history live in core.runtime_values.
from neurobrix.core.runtime_values import max_tokens_of, window_bound
from neurobrix.triton.flow.prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.flow.base import ComponentFlowHandler   # the executor's four component callables, both branches
from neurobrix.core.flow.shared_steps import _is_tensor   # dual_ar and tts_llm, the same
from neurobrix.triton.core.flow.shared_steps import float32_host   # this branch's host read of a tensor
import logging
from neurobrix.core.flow.audio_utils import refuses_a_cloned_voice_without_its_clip
from nbxtensor import device as _nbx_device
from neurobrix.triton import census as _triton_census   # the shadow's pace and extent walk (the Triton branch's census)
_log = logging.getLogger(__name__)


# Shared default sampler seed (R27/R28). The pytorch dual_ar path
# (core/flow/dual_ar.py) MUST use this same literal so the two separate code
# paths draw identical randoms when --seed is not passed.
_DUALAR_SEED = 1234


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
    def _draw_slow_token(slow_logits: np.ndarray, sem_lo: int, sem_hi: int, im_end_id: int, temperature: float,
                         top_p: float, sampling: Dict[str, Any], slow_history: List[int], sampler_rng) -> int:
        """The slow head's draw: only semantic ids or the turn end (the creator masks the rest), penalized on the
        creator's window of the semantic history. R30 mirror of the PyTorch twin."""
        masked = np.full_like(slow_logits, -np.inf)
        masked[sem_lo:sem_hi] = slow_logits[sem_lo:sem_hi]
        masked[im_end_id] = slow_logits[im_end_id]
        return _sample_token_np(masked, temperature, top_p=top_p, repetition_penalty=sampling["repetition_penalty"],
                                seen_ids=creator_penalty_window(slow_history, sampling["repetition_window"]),
                                rng=sampler_rng)

    @staticmethod
    def _run_fast_codebooks(fast_exec, hidden_pos: np.ndarray, slow_token: int, semantic_begin_id: int,
                            num_codebooks: int, temperature: float, top_p: float, sampler_rng, step_idx: int, *,
                            sampling: Dict[str, Any], residual_history: List[List[int]]) -> List[int]:
        """The N-1 residual codebooks via the fast/depth transformer, each penalized on its own last
        repetition_window codes as the creator does (fish-speech inference.py:154-164); each drawn code joins its
        codebook's history here. R30 mirror of the PyTorch twin."""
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
            sampled = _sample_token_np(cb_logits.astype(np.float64), temperature, top_p=top_p,
                                       repetition_penalty=sampling["repetition_penalty"],
                                       seen_ids=creator_penalty_window(residual_history[read_pos],
                                                                       sampling["repetition_window"]),
                                       rng=sampler_rng)
            residual_history[read_pos].append(sampled)
            ctx.append(sampled)
        return ctx

    @refuses_a_cloned_voice_without_its_clip
    def execute(self) -> Dict[str, Any]:
        """Execute DualAR pipeline."""
        flow = self.ctx.pkg.topology.get("flow", {})
        audio_config = flow.get("audio", {})
        stages = audio_config.get("stages", [])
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
        _seed = _ov.get("global.seed")
        sampler_rng = np.random.RandomState(int(_seed) if _seed is not None else _DUALAR_SEED)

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
        import json as _json
        from pathlib import Path as _Path
        n_rows = n_codebooks                 # grid rows: 1 semantic + N acoustic
        num_codebooks = n_rows - 1           # acoustic codebooks (codec quantizer)

        st_path = _Path(self.ctx.nbx_path_str) / "modules" / "tokenizer" / "special_tokens.json"
        special = _json.load(open(st_path, encoding="utf-8")) if st_path.exists() else {}
        semantic_begin_id = special.get("<|semantic:0|>")
        if semantic_begin_id is None:
            raise RuntimeError("ZERO FALLBACK: '<|semantic:0|>' missing from tokenizer special_tokens.")
        im_end_id = special.get("<|im_end|>")        # the turn end the slow model stops on (fish_speech)
        if im_end_id is None:
            raise RuntimeError("ZERO FALLBACK: '<|im_end|>' missing from tokenizer special_tokens; "
                               "the dual-AR slow model has no turn end to stop on.")

        fast_exec = self.ctx.executors.get("model.fast")
        if fast_exec is None:
            raise RuntimeError("ZERO FALLBACK: DualAR requires 'model.fast' (rebuild its container with the fast split).")
        self._ensure_weights_loaded("model.fast")

        prompt_ids = dual_ar_prompt_ids(np.asarray(input_ids_np).reshape(-1).tolist(), facts_of(self.ctx.modules.get("tokenizer"), "dual_ar (triton)").bos_token_id, special.get("<|interleave|>"), self.ctx.modules.get("tokenizer"), voice=request_voice_from_resolved(_ov), defaults=defaults)
        _log.debug(f"   [{comp_name}] prompt tokens ({len(prompt_ids)}): {prompt_ids[:16]}")
        # The bound: the request's, else the container's; a null (the creator decodes to its max_seq_len) is the
        # window the prompt leaves (contract 2.7.3, amendment 7, fish-speech inference.py:264-266)
        max_tokens = decode_bound(max_tokens_of(_ov, defaults,
                                                open_bound=lambda: window_bound(defaults, len(prompt_ids))))
        _log.debug(f"   [{comp_name}] DualAR generation (max_tokens={max_tokens})...")

        # the slow head emits only the semantic codebook_size ids or the stop token (contract 2.7.5)
        sem_lo, sem_hi = semantic_begin_id, semantic_begin_id + sampling["codebook_size"]

        import os as _os_dbg
        _fixed_codes_env = _os_dbg.environ.get("NBX_DUALAR_FIXED_CODES", "")

        grid_cols = [[pid] + [0] * num_codebooks for pid in prompt_ids]
        acoustic_codes: List[List[int]] = []
        slow_history: List[int] = []
        residual_history: List[List[int]] = [[] for _ in range(num_codebooks)]   # index 0 unused: codebook 0 is derived

        if _fixed_codes_env:
            # Codec-isolation diagnostic: skip slow+fast AR; codes injected in Step 3.
            # The codec path is then validated independently of the generation (the
            # 4-mode kernel-oracle method - verify each half against its own oracle).
            _log.debug(f"   [{comp_name}] FIXED codes mode - generation skipped (codec isolation).")
        else:
            # The slow decoder decodes on its KV cache (triton/flow/decoder_cache): the whole code
            # grid at the prefill, the one new column afterwards, its position counted by the
            # graph's cumsum and offset by the cache. NBX_KV_RECOMPUTE=1 keeps the whole-grid oracle.
            from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache
            _steps = DecodeSteps(open_decoder_cache(self.ctx, comp_name, max_tokens))
            for _ in range(max_tokens):
                clen = len(grid_cols)
                inp = np.zeros((1, n_rows, clen), dtype=np.int64)
                for ci, col in enumerate(grid_cols):
                    for ri, val in enumerate(col):
                        inp[0, ri, ci] = val
                feed = _steps.feed(inp, np.ascontiguousarray(inp[:, :, -1:]))
                pos = feed.shape[2] - 1
                _steps.before_run()
                out = executor.run({"inp": Tensor.from_numpy(feed)})
                _steps.after_run()
                logits = out.get("logits") if isinstance(out, dict) else None
                hidden = out.get("hidden_states") if isinstance(out, dict) else None
                if logits is None or hidden is None:
                    raise RuntimeError("ZERO FALLBACK: slow model must output logits + hidden_states.")
                logits_np = float32_host(logits)
                hidden_np = float32_host(hidden)            # [1, clen, dim]
                slow_logits = logits_np[0, pos, :].astype(np.float64)
                from neurobrix.triton.flow.decode_topk import log_topk
                log_topk(slow_logits, len(slow_history))
                _dsl = _os_dbg.environ.get("NBX_DUALAR_DUMP_SLOGITS", "")
                if _dsl and len(slow_history) == 0:
                    np.save(_dsl, slow_logits)
                slow_token = self._draw_slow_token(slow_logits, sem_lo, sem_hi, im_end_id, temperature, top_p,
                                                   sampling, slow_history, sampler_rng)
                if _os_dbg.environ.get("NBX_DEBUG_DECODE") == "1" and len(slow_history) < 16:
                    _log.debug(f"  [DBG-DUALAR] step={len(slow_history)} sem_token={int(slow_token)}")
                if slow_token == im_end_id:
                    break
                slow_history.append(slow_token)

                ctx = self._run_fast_codebooks(fast_exec, hidden_np[:, pos, :], slow_token, semantic_begin_id,
                                               num_codebooks, temperature, top_p, sampler_rng, len(slow_history),
                                               sampling=sampling, residual_history=residual_history)
                acoustic_codes.append(ctx)
                grid_cols.append([slow_token] + ctx)
                # A census shadow walks the grid by bucket classes, not by columns (the
                # positions up to the bucket's top produce this step's keys): triton/census.py.
                _skip = min(_triton_census.pace(len(grid_cols)), max(0, max_tokens - len(grid_cols)))
                if _skip:
                    grid_cols.extend([[slow_token] + list(ctx)] * _skip)
                    slow_history.extend([slow_token] * _skip)
                    for k in range(1, num_codebooks):
                        residual_history[k].extend([ctx[k]] * _skip)
                    acoustic_codes.extend([list(ctx)] * _skip)
                    if len(grid_cols) >= max_tokens:
                        break

        elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{comp_name}] Generated {len(acoustic_codes)} positions in {elapsed:.0f}ms")
        if not acoustic_codes and not _fixed_codes_env:
            raise RuntimeError("ZERO FALLBACK: DualAR produced no audio frames.")

        # -- Step 3: acoustic codes -> codec.quantizer.decode (RVQ) -> features --
        # Build the code grid [1, num_codebooks, T] and dequantize via the codec's
        # residual-VQ decoder (R30 mirror of core/flow/dual_ar.py). Replaces the old
        # numpy embedding shortcut that fed *semantic embeddings* to the decoder
        # instead of true RVQ features - the root of the near-silent triton audio.
        import os as _os_diag
        T = len(acoustic_codes)
        codes_np = np.zeros((1, num_codebooks, T), dtype=np.int64)
        for t, ac in enumerate(acoustic_codes):
            for r, v in enumerate(ac):
                codes_np[0, r, t] = int(v)

        _dump_codes = _os_diag.environ.get("NBX_DUALAR_DUMP_CODES", "")
        if _dump_codes:
            np.save(_dump_codes, codes_np)
            _log.debug(f"   [diag] dumped codes {list(codes_np.shape)} -> {_dump_codes}")
        _fixed_codes = _os_diag.environ.get("NBX_DUALAR_FIXED_CODES", "")
        if _fixed_codes:
            codes_np = np.load(_fixed_codes).astype(np.int64)
            T = codes_np.shape[2]
            _log.debug(f"   [diag] FIXED codes injected {list(codes_np.shape)} <- {_fixed_codes}")

        codec_q = "codec.quantizer"
        if codec_q not in self.ctx.executors:
            raise RuntimeError(f"ZERO FALLBACK: DualAR requires '{codec_q}' for RVQ decode.")
        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = [int(c[0]) for c in acoustic_codes]

        self._decode_codes(codes_np, comp_name, stages, max_tokens)

        # -- Step 5: Output waveform --
        from neurobrix.triton.core.flow.audio_utils import postprocess_audio_output
        postprocess_audio_output(self.ctx)

        return self._resolved_with_the_prefilled_ids(prompt_ids)

    def _decode_codes(self, codes_np: np.ndarray, comp_name: str, stages: list, max_tokens: int) -> None:
        """Steps 3 and 4: the acoustic code grid [1, num_codebooks, T] through the RVQ decode and the
        codec stages - at T, or, in a census shadow, at every key class of T up to max_tokens."""
        import os as _os_diag
        codec_q = "codec.quantizer"
        T = codes_np.shape[2]

        def _decode(codes: np.ndarray) -> None:
            self._ensure_weights_loaded(codec_q)
            q_out = self.ctx.executors[codec_q].run({"indices": Tensor.from_numpy(codes)})
            z = q_out.get("output") if isinstance(q_out, dict) else q_out
            if z is None:
                raise RuntimeError("ZERO FALLBACK: codec.quantizer.decode produced no features.")
            _log.debug(f"   [{codec_q}] decode codes {list(codes.shape)} -> features {list(z.shape)}")

            _dump_z = _os_diag.environ.get("NBX_DUALAR_DUMP_Z", "")
            if _dump_z:
                np.save(_dump_z, float32_host(z).astype(np.float32))
                _log.debug(f"   [diag] dumped z {list(z.shape)} -> {_dump_z}")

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
                if codec_name not in self.ctx.executors:
                    _log.debug(f"   [{codec_name}] Skipped (not in executors)")
                    continue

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

    def _try_chunked_forward(self, comp_name: str) -> bool:
        """Run chunked forward if input seq_len exceeds graph's build-time seq_len."""
        executor = self.ctx.executors.get(comp_name)
        if executor is None:
            return False

        dag = getattr(executor, '_dag', None)
        if dag is None:
            return False

        graph_input_name = None
        graph_seq_len = None
        for _tid, spec in dag.get("tensors", {}).items():
            iname = spec.get("input_name")
            if iname:
                shape = spec.get("shape", [])
                if len(shape) == 3:
                    graph_seq_len = shape[2]
                    if isinstance(graph_seq_len, dict):
                        graph_seq_len = graph_seq_len.get("trace_value", graph_seq_len)
                    graph_input_name = iname
                break

        if graph_input_name is None or not isinstance(graph_seq_len, int):
            return False

        # Find actual input tensor
        resolved = self.ctx.variable_resolver.resolved
        actual_input = None
        for key in [f"global.{graph_input_name}", graph_input_name]:
            val = resolved.get(key)
            if _is_tensor(val) and len(val.shape) == 3:
                actual_input = val
                break

        if actual_input is None:
            connections = self.ctx.pkg.topology.get("connections", [])
            for conn in connections:
                if conn.get("to", "") == f"{comp_name}.{graph_input_name}":
                    val = resolved.get(conn.get("from", ""))
                    if _is_tensor(val) and len(val.shape) == 3:
                        actual_input = val
                        break

        if actual_input is None:
            return False

        actual_seq = actual_input.shape[2]
        if actual_seq <= graph_seq_len:
            return False

        _log.debug(f"   [{comp_name}] Chunked: {actual_seq} frames -> {graph_seq_len}-frame blocks")
        waveform_chunks = []

        actual_np = float32_host(actual_input)

        for chunk_start in range(0, actual_seq, graph_seq_len):
            chunk_end = min(chunk_start + graph_seq_len, actual_seq)
            chunk = actual_np[:, :, chunk_start:chunk_end]

            if chunk.shape[2] < graph_seq_len:
                pad_width = ((0, 0), (0, 0), (0, graph_seq_len - chunk.shape[2]))
                chunk = np.pad(chunk, pad_width, mode='constant')

            chunk_nbx = Tensor.from_numpy(chunk.astype(np.float32))
            output = executor.run({graph_input_name: chunk_nbx})

            if isinstance(output, dict):
                out_tensor = next(iter(output.values()))
            elif _is_tensor(output):
                out_tensor = output
            else:
                out_tensor = None

            if out_tensor is not None:
                out_np = float32_host(out_tensor)
                if chunk_end - chunk_start < graph_seq_len and out_np.ndim >= 2:
                    ratio = (chunk_end - chunk_start) / graph_seq_len
                    trim_len = int(out_np.shape[-1] * ratio)
                    out_np = out_np[..., :trim_len]
                waveform_chunks.append(out_np)

        if waveform_chunks:
            full_output_np = np.concatenate(waveform_chunks, axis=-1)
            full_output = Tensor.from_numpy(full_output_np.astype(np.float32))
            self.ctx.variable_resolver.resolved[f"{comp_name}.output_0"] = full_output
            self.ctx.variable_resolver.resolved["global.output_audio"] = full_output
            _log.debug(f"   [{comp_name}] Waveform: {list(full_output.shape)}")

        return True

