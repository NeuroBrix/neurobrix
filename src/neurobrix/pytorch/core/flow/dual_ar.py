"""
DualAR Engine - Fish-Speech/OpenAudio DualAR Flow

Handles DualAR architecture: backbone generates semantic tokens from
3D input [B, N+1, T], then embeds tokens for codec decoder → waveform.

ZERO SEMANTIC: No knowledge of "Fish-Speech" or "OpenAudio".
ZERO HARDCODE: All parameters from NBX container.
"""
from neurobrix.core.memory.manager import release_flow_memory
import time
import torch
import numpy as np
from typing import Any, Dict, List
from neurobrix.pytorch.seeded_draw import draw_from_probabilities   # PyTorch twin of the seeded draw frontier (R30/R34)
from neurobrix.pytorch.core.flow.prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.flow.base import ComponentFlowHandler, register_flow
from neurobrix.core.runtime_values import max_tokens_of, window_bound
from neurobrix.core.flow.audio_utils import (refuses_a_cloned_voice_without_its_clip, dual_ar_sampling,
                                              creator_penalty_window)
from neurobrix.core.flow.dual_ar import DUALAR_SEED, log  # this file's pure names: one object, shared state


@register_flow("dual_ar")
class DualAREngine(StatesThePrefilledIds, ComponentFlowHandler):
    """
    DualAR semantic token generation + codec decoding.

    topology.flow.audio:
        direction: tts
        stages:
          - component: model
            execution: dual_ar
          - component: codec.decoder
            execution: forward
    """

    def _setup_dual_ar(self, stages: List[Dict[str, Any]], defaults: Dict[str, Any]):
        """Resolve sampling overrides, special tokens, model executors, and prompt IDs."""
        import json as _json
        from pathlib import Path as _Path
        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        from neurobrix.core.flow.audio_utils import dual_ar_prompt_ids
        from neurobrix.core.module.tokenizer.contract import facts_of
        comp_name, device = stages[0]["component"], self.ctx.primary_device  # "model"
        # CLI sampling overrides (global.*) take precedence over the embedded
        # defaults, mirroring the autoregressive flow - --temperature 0 ⇒ greedy.
        _ov = self.ctx.variable_resolver.resolved
        sampling = dual_ar_sampling(_ov, defaults)
        temperature, top_p = sampling["temperature"], sampling["top_p"]
        # Special token ids from the embedded tokenizer (no hardcode): the
        # semantic-codebook offset and the stop token.
        st_path = _Path(self.ctx.nbx_path_str) / "modules" / "tokenizer" / "special_tokens.json"
        special = _json.load(open(st_path, encoding="utf-8")) if st_path.exists() else {}
        semantic_begin_id = special.get("<|semantic:0|>")
        if semantic_begin_id is None:
            raise RuntimeError("ZERO FALLBACK: '<|semantic:0|>' missing from tokenizer special_tokens.")
        im_end_id = special.get("<|im_end|>")        # the turn end the slow model stops on (fish_speech)
        if im_end_id is None:
            raise RuntimeError("ZERO FALLBACK: '<|im_end|>' missing from tokenizer special_tokens; "
                               "the dual-AR slow model has no turn end to stop on.")
        self._ensure_weights_loaded(comp_name)
        slow_exec = self.ctx.executors[comp_name]
        fast_exec = self.ctx.executors.get("model.fast")
        if fast_exec is None:
            raise RuntimeError("ZERO FALLBACK: DualAR requires the 'model.fast' component (rebuild its container with the fast-transformer split).")
        self._ensure_weights_loaded("model.fast")
        # Slow model input shape [B, N+1, T]
        dag = getattr(slow_exec, '_dag', None)
        n_rows = None
        if dag:
            for _tid, spec in dag.get("tensors", {}).items():
                if spec.get("input_name") == "inp":
                    shape = spec.get("shape", [])
                    if len(shape) >= 3 and isinstance(shape[1], int):
                        n_rows = shape[1]
                    break
        if n_rows is None:
            raise RuntimeError(f"ZERO FALLBACK (red line 23): the graph of '{comp_name}' declares no fixed codebook-row "
                               f"count on its 'inp' input; the dual-AR grid cannot be built.")
        num_codebooks = n_rows - 1  # acoustic codebooks (semantic + residual)
        input_ids = _ov.get("global.input_ids")
        if input_ids is None:
            raise RuntimeError("ZERO FALLBACK: DualAR requires tokenized input_ids.")
        # Vendor builds ContentSequence(modality="interleave").append([TextPart(text)],
        # speaker=0): <|interleave|> + "<|speaker:0|>" (TEXT subwords) + the text tokens, no
        # leading BOS (fish_speech ContentSequence.encode_for_inference) - `dual_ar_prompt_ids`.
        from neurobrix.core.flow.audio_utils import request_voice_from_resolved
        prompt_ids = dual_ar_prompt_ids(
            input_ids.squeeze(0).tolist(), facts_of(self.ctx.modules.get("tokenizer"), "dual_ar (compiled)").bos_token_id,
            special.get("<|interleave|>"), self.ctx.modules.get("tokenizer"),
            voice=request_voice_from_resolved(_ov), defaults=defaults,
        )
        log.debug(f"   [{comp_name}] prompt tokens ({len(prompt_ids)}): {prompt_ids[:16]}")
        # The bound: the request's, else the container's; a null (the creator decodes to its max_seq_len) is the
        # window the prompt leaves (contract 2.7.3, amendment 7, fish-speech inference.py:264-266)
        max_tokens = decode_bound(max_tokens_of(_ov, defaults,
                                                open_bound=lambda: window_bound(defaults, len(prompt_ids))))
        return comp_name, device, max_tokens, temperature, top_p, semantic_begin_id, im_end_id, slow_exec, fast_exec, n_rows, num_codebooks, prompt_ids

    @staticmethod
    def _run_fast_codebooks(fast_exec, hidden_pos: torch.Tensor, slow_token: int, semantic_begin_id: int,
                            num_codebooks: int, temperature: float, top_p: float, sampler_rng, step_idx: int,
                            device, *, sampling: Dict[str, Any], residual_history: List[List[int]]) -> List[int]:
        """Generate the N-1 residual codebooks via the fast/depth transformer, each penalized on its own last
        repetition_window codes as the creator does (fish-speech inference.py:154-164); each drawn code joins its
        codebook's history here."""
        from neurobrix.pytorch.core.flow.decode_topk import log_topk
        # codebook 0 (semantic VQ code) is the slow token mapped into [0, 4096);
        # the fast/depth transformer then generates the N-1 residual codebooks
        # autoregressively, conditioned on the growing codebook context.
        ctx = [max(0, slow_token - semantic_begin_id)]
        for _ in range(1, num_codebooks):
            ctx_t = torch.zeros(1, num_codebooks - 1, dtype=torch.long, device=device)
            for j, v in enumerate(ctx):
                ctx_t[0, j] = v
            fout = fast_exec.run({"hidden": hidden_pos, "codebook_context": ctx_t})
            flogits = fout.get("output") if isinstance(fout, dict) else fout
            read_pos = len(ctx)  # depth position predicting the next codebook
            cb_logits = flogits[:, read_pos, :sampling["residual_codebook_size"]]
            log_topk(cb_logits, step_idx, tag=f"codebook:{read_pos}")
            seen = creator_penalty_window(residual_history[read_pos], sampling["repetition_window"])
            sampled = draw_from_probabilities(
                cb_logits[0].detach().float().cpu().numpy().astype(np.float64), temperature,
                top_p=top_p, repetition_penalty=sampling["repetition_penalty"], seen_ids=seen, rng=sampler_rng)
            residual_history[read_pos].append(sampled)
            ctx.append(sampled)
        return ctx

    @staticmethod
    def _draw_slow_token(slow_logits: torch.Tensor, sem_lo: int, sem_hi: int, im_end_id: int, temperature: float,
                         top_p: float, sampling: Dict[str, Any], slow_history: List[int], sampler_rng) -> int:
        """The slow head's draw: only semantic ids or the turn end (the creator masks the rest), penalized on the
        creator's window of the semantic history."""
        mask = torch.full_like(slow_logits, float("-inf"))
        mask[:, sem_lo:sem_hi] = slow_logits[:, sem_lo:sem_hi]
        mask[:, im_end_id] = slow_logits[:, im_end_id]
        return draw_from_probabilities(
            mask[0].detach().float().cpu().numpy().astype(np.float64), temperature, top_p=top_p,
            repetition_penalty=sampling["repetition_penalty"],
            seen_ids=creator_penalty_window(slow_history, sampling["repetition_window"]), rng=sampler_rng)

    def _run_dual_ar_loop(self, comp_name: str, slow_exec, fast_exec, prompt_ids: List[int], n_rows: int,
                          num_codebooks: int, semantic_begin_id: int, im_end_id, max_tokens: int,
                          temperature: float, top_p: float, defaults: Dict[str, Any], device):
        """Run the slow+fast DualAR generation loop and pack acoustic codes into `[1, N, T]`."""
        import os as _os_diag
        from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
        from neurobrix.pytorch.core.flow.decode_topk import log_topk
        log.debug(f"   [{comp_name}] DualAR generation (max_tokens={max_tokens}, N={num_codebooks})...")
        start = time.perf_counter()
        # Grid columns: each is [semantic, cb_1..cb_N]. Prompt columns carry the
        # text token in row 0 and zero acoustic codes.
        grid_cols = [[pid] + [0] * num_codebooks for pid in prompt_ids]
        acoustic_codes: List[List[int]] = []
        # The creator's sampling facts (penalty, window, codebook sizes: contract 2.7.5, amendment 7).
        _ov = self.ctx.variable_resolver.resolved
        sampling = dual_ar_sampling(_ov, defaults)
        slow_history: List[int] = []
        residual_history: List[List[int]] = [[] for _ in range(num_codebooks)]   # index 0 unused: codebook 0 is derived
        # Deterministic shared-seed sampler RNG (R27/R28) - same seed + same numpy
        # algorithm as the triton dual_ar path, so the 4 modes draw identical
        # randoms and (at fp16-close logits) sample identical tokens. Greedy
        # (--temperature 0) remains the deterministic floor.
        _seed = _ov.get("global.seed")
        sampler_rng = np.random.RandomState(int(_seed) if _seed is not None else DUALAR_SEED)
        # Constrained decoding: the slow head may only emit semantic tokens or the
        # stop token (vendor masks non-semantic logits): the semantic codebook_size ids (contract 2.7.5).
        sem_lo, sem_hi = semantic_begin_id, semantic_begin_id + sampling["codebook_size"]
        # The slow decoder decodes on its KV cache (core/flow/decoder_cache); NBX_KV_RECOMPUTE=1 keeps
        # the whole-grid oracle.
        _steps = DecodeSteps(open_decoder_cache(self.ctx, comp_name, max_tokens))
        for _ in range(max_tokens):
            # Feed the FULL grid (variable length). The slow model's seq dim is
            # symbolic (audio_token_grid convention), so it accepts any length and
            # sees the complete prompt+generation context (no fixed 23-window) -
            # this is what lets it emit im_end at the right time. O(n) re-forward
            # per step (the accepted decode_step "re-run full context" tier).
            inp_t = torch.zeros(1, n_rows, len(grid_cols), dtype=torch.long, device=device)
            for ci, col in enumerate(grid_cols):
                for ri, val in enumerate(col):
                    inp_t[0, ri, ci] = val
            # A cached step hands the slow decoder the one new column, its position counted by the
            # graph's cumsum and offset by the cache; the prefill (and the recompute oracle) the grid.
            feed_t = _steps.feed(inp_t, inp_t[:, :, -1:])
            pos = int(feed_t.shape[2]) - 1
            _steps.before_run()
            out = slow_exec.run({"inp": feed_t})
            _steps.after_run()
            logits = out.get("logits") if isinstance(out, dict) else out
            hidden = out.get("hidden_states") if isinstance(out, dict) else None
            if logits is None or hidden is None:
                raise RuntimeError("ZERO FALLBACK: slow model must output logits + hidden_states.")
            slow_logits = logits[:, pos, :].clone()
            log_topk(slow_logits, len(slow_history))
            _dsl = _os_diag.environ.get("NBX_DUALAR_DUMP_SLOGITS", "")
            if _dsl and len(slow_history) == 0:
                np.save(_dsl, slow_logits.detach().float().cpu().numpy())
            slow_token = self._draw_slow_token(slow_logits, sem_lo, sem_hi, im_end_id, temperature, top_p, sampling,
                                               slow_history, sampler_rng)
            if _os_diag.environ.get("NBX_DEBUG_DECODE") == "1" and len(slow_history) < 16:
                log.debug(f"  [DBG-DUALAR] step={len(slow_history)} sem_token={int(slow_token)}")
            if slow_token == im_end_id:
                break
            slow_history.append(slow_token)
            ctx = self._run_fast_codebooks(fast_exec, hidden[:, pos, :], slow_token, semantic_begin_id,
                                          num_codebooks, temperature, top_p, sampler_rng, len(slow_history), device,
                                          sampling=sampling, residual_history=residual_history)
            acoustic_codes.append(ctx)
            grid_cols.append([slow_token] + ctx)
        log.debug(f"   [{comp_name}] Generated {len(acoustic_codes)} positions in {(time.perf_counter() - start) * 1000:.0f}ms")
        if not acoustic_codes:
            raise RuntimeError("ZERO FALLBACK: DualAR produced no audio frames.")
        if not self.ctx.persistent_mode:
            self._unload_component_weights(comp_name)
            self._unload_component_weights("model.fast")
            release_flow_memory(device)
        return acoustic_codes

    def _dequantize_and_decode(self, stages: List[Dict[str, Any]], num_codebooks: int, acoustic_codes: List[List[int]], device) -> None:
        """Run codec.quantizer.decode and codec.decoder over generated acoustic codes."""
        import os as _os_diag
        codes = torch.zeros(1, num_codebooks, len(acoustic_codes), dtype=torch.long, device=device)
        for t_idx, ac in enumerate(acoustic_codes):
            for r, v in enumerate(ac):
                codes[0, r, t_idx] = v
        # ── Diagnostic harness (default-off, §8 retained-diag class) - fixed-codes
        # injection for op-level cross-engine (compiled vs sequential) codec diffs.
        # The backbone emits different codes per engine even at fixed seed, so a
        # plain fingerprint diff of the codec is confounded; dump once, then replay
        # IDENTICAL codes into both engines to isolate the codec compute divergence.
        _dump_codes = _os_diag.environ.get("NBX_DUALAR_DUMP_CODES", "")
        _fixed_codes = _os_diag.environ.get("NBX_DUALAR_FIXED_CODES", "")
        if _dump_codes:
            np.save(_dump_codes, codes.detach().cpu().numpy())
            log.debug(f"   [diag] dumped codes {list(codes.shape)} -> {_dump_codes}")
        if _fixed_codes:
            _arr = np.load(_fixed_codes)
            codes = torch.as_tensor(_arr, dtype=torch.long, device=device)
            acoustic_codes = [[int(codes[0, r, t_i]) for r in range(codes.shape[1])] for t_i in range(codes.shape[2])]
            log.debug(f"   [diag] FIXED codes injected {list(codes.shape)} <- {_fixed_codes}")
        self._ensure_weights_loaded("codec.quantizer")
        q_exec = self.ctx.executors["codec.quantizer"]
        # codec.quantizer.decode is fully symbolic in the .nbx (born-at-source seq:
        # the WindowLimitedTransformer mask/positions and the RVQ codebook gather are
        # symbol-tracked, the SDPA mask alignment slice recovers the seq symbol). The
        # variable-length code sequence runs in a single pass - no fixed q_seq window
        # chunking, which would have broken the window_size=128 cross-frame attention.
        z = q_exec.run({"indices": codes})
        z = z.get("output") if isinstance(z, dict) else z
        log.debug(f"   [codec.quantizer] decode codes {list(codes.shape)} -> features {list(z.shape)}")
        _dump_z = _os_diag.environ.get("NBX_DUALAR_DUMP_Z", "")
        if _dump_z:
            _zc = z.detach().float().cpu().numpy()
            np.save(_dump_z, _zc)
            log.debug(f"   [diag] z stats mean={_zc.mean():.5f} std={_zc.std():.5f} absmax={abs(_zc).max():.5f} -> {_dump_z}")
        # Bind features as the decoder input. The topology reconcile wires the
        # decoder input via the connection `model.output_0 -> codec.decoder.x`
        # (the quantizer is inserted by this handler, so the decoder's InputResolver
        # follows that connection back to `model.output_0`); bind there too so a
        # single full-sequence `_execute_component` forward resolves its input
        # (the old chunked path injected `executor.run({x: chunk})` directly and
        # bypassed this resolution).
        for key in ("global.x", "x", "codec.decoder.x", "model.output_0"):
            self.ctx.variable_resolver.resolved[key] = z
        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = [c[0] for c in acoustic_codes]
        if not self.ctx.persistent_mode:
            self._unload_component_weights("codec.quantizer")
            release_flow_memory(device)
        # ── Step 4: codec.decoder (features -> waveform), single symbolic-seq pass ──
        # The DAC decoder is fully symbolic (unpad1d negative-end slice keeps the
        # upsampled length symbolic), so it runs the whole feature sequence at once -
        # no build-seq chunking, no inter-block seams.
        for stage in stages[1:]:
            codec_name = stage["component"]
            if codec_name not in self.ctx.executors:
                continue
            self._ensure_weights_loaded(codec_name)
            log.debug(f"   [{codec_name}] Running forward pass...")
            self._execute_component(codec_name, "forward", None)
            if not self.ctx.persistent_mode:
                self._unload_component_weights(codec_name)
                release_flow_memory(device)

    @refuses_a_cloned_voice_without_its_clip
    def execute(self) -> Dict[str, Any]:
        """Execute DualAR pipeline."""
        flow = self.ctx.pkg.topology.get("flow", {})
        stages, defaults = flow.get("audio", {}).get("stages", []), self.ctx.pkg.defaults
        if not stages:
            raise RuntimeError("ZERO FALLBACK: dual_ar flow requires at least one stage.")
        # ── Step 1: Tokenize text input ──
        from neurobrix.pytorch.core.flow.audio_utils import postprocess_audio_output, preprocess_text_input
        preprocess_text_input(self.ctx)
        # ── Step 2: DualAR generation (slow backbone + fast/depth transformer) ──
        # Per position: slow backbone -> semantic token + hidden; then the fast
        # transformer (separate `model.fast` component) generates the N acoustic
        # codebooks by re-forwarding the growing codebook context under a causal
        # mask (mirror of vendor decode_one_token_ar, no KV cache). The N codes
        # per position are dequantized (codec.quantizer.decode) into the features
        # the codec decoder consumes. Replaces the old text-embedding shortcut
        # that fed the codec garbage (the 689 Hz carrier-tone bug).
        comp_name, device, max_tokens, temperature, top_p, semantic_begin_id, im_end_id, slow_exec, fast_exec, n_rows, num_codebooks, prompt_ids = (
            self._setup_dual_ar(stages, defaults)
        )
        acoustic_codes = self._run_dual_ar_loop(
            comp_name, slow_exec, fast_exec, prompt_ids, n_rows, num_codebooks,
            semantic_begin_id, im_end_id, max_tokens, temperature, top_p, defaults, device,
        )
        # ── Step 3 & 4: codes -> codec.quantizer.decode -> codec.decoder ──
        self._dequantize_and_decode(stages, num_codebooks, acoustic_codes, device)
        # ── Step 5: Output waveform ──
        postprocess_audio_output(self.ctx)
        return self._resolved_with_the_prefilled_ids(prompt_ids)

    def _find_chunked_target(self, comp_name: str, dag: dict):
        """Return `(graph_input_name, graph_seq_len, actual_input)` if input exceeds build-time seq_len, else None."""
        graph_input_name, graph_seq_len = None, None
        for _tid, spec in dag.get("tensors", {}).items():
            iname = spec.get("input_name")
            if not iname:
                continue
            shape = spec.get("shape", [])
            if len(shape) == 3:
                graph_seq_len = shape[2].get("trace_value", shape[2]) if isinstance(shape[2], dict) else shape[2]
                graph_input_name = iname
            break
        if graph_input_name is None or not isinstance(graph_seq_len, int):
            return None
        # Find actual input tensor
        resolved = self.ctx.variable_resolver.resolved
        candidates = [resolved.get(f"global.{graph_input_name}"), resolved.get(graph_input_name)]
        candidates.extend(
            resolved.get(c.get("from", ""))
            for c in self.ctx.pkg.topology.get("connections", [])
            if c.get("to", "") == f"{comp_name}.{graph_input_name}"
        )
        actual_input = next((v for v in candidates if isinstance(v, torch.Tensor) and v.dim() == 3), None)
        if actual_input is None or actual_input.shape[2] <= graph_seq_len:
            return None
        return graph_input_name, graph_seq_len, actual_input

    def _run_chunked_waveform(self, comp_name: str, executor, graph_input_name: str, graph_seq_len: int, actual_input: torch.Tensor) -> None:
        """Run `executor` over `graph_seq_len`-frame chunks and store the concatenated output waveform."""
        actual_seq = actual_input.shape[2]
        log.debug(f"   [{comp_name}] Chunked: {actual_seq} frames → {graph_seq_len}-frame blocks (actual_input shape={list(actual_input.shape)})")
        waveform_chunks = []
        for chunk_start in range(0, actual_seq, graph_seq_len):
            chunk_end = min(chunk_start + graph_seq_len, actual_seq)
            chunk = actual_input[:, :, chunk_start:chunk_end]
            if chunk.shape[2] < graph_seq_len:
                chunk = torch.nn.functional.pad(chunk, (0, graph_seq_len - chunk.shape[2]))
            log.debug(f"     chunk [{chunk_start}:{chunk_end}] shape={list(chunk.shape)} dtype={chunk.dtype}")
            output = executor.run({graph_input_name: chunk})
            out_tensor = next(iter(output.values())) if isinstance(output, dict) else (output if isinstance(output, torch.Tensor) else None)
            if out_tensor is not None:
                if chunk_end - chunk_start < graph_seq_len and out_tensor.dim() >= 2:
                    out_tensor = out_tensor[..., :int(out_tensor.shape[-1] * ((chunk_end - chunk_start) / graph_seq_len))]
                waveform_chunks.append(out_tensor)
        if waveform_chunks:
            full_output = torch.cat(waveform_chunks, dim=-1)
            self.ctx.variable_resolver.resolved[f"{comp_name}.output_0"] = full_output
            self.ctx.variable_resolver.resolved["global.output_audio"] = full_output
            log.debug(f"   [{comp_name}] Waveform: {list(full_output.shape)}")

    def _try_chunked_forward(self, comp_name: str) -> bool:
        """Run chunked forward if input seq_len exceeds graph's build-time seq_len."""
        executor = self.ctx.executors.get(comp_name)
        if executor is None:
            return False

        dag = getattr(executor, '_dag', None)
        if dag is None:
            return False

        target = self._find_chunked_target(comp_name, dag)
        if target is None:
            return False
        graph_input_name, graph_seq_len, actual_input = target
        self._run_chunked_waveform(comp_name, executor, graph_input_name, graph_seq_len, actual_input)

        return True
