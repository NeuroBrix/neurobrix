"""
DualAR Engine - Fish-Speech/OpenAudio DualAR Flow

Handles DualAR architecture: backbone generates semantic tokens from
3D input [B, N+1, T], then embeds tokens for codec decoder → waveform.

ZERO SEMANTIC: No knowledge of "Fish-Speech" or "OpenAudio".
ZERO HARDCODE: All parameters from NBX container.
"""
from neurobrix.core.runtime.run_seed import seed_of
from neurobrix.core.memory.manager import release_flow_memory
import time
import torch
import numpy as np
from typing import Any, Dict, List, Optional
from neurobrix.pytorch.seeded_draw import (apply_repetition_penalty,
                                           draw_from_probabilities)   # PyTorch twin of the seeded draw frontier (R30/R34)
from neurobrix.pytorch.core.flow.prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.flow.base import ComponentFlowHandler, register_flow
from neurobrix.core.runtime_values import max_tokens_of, window_bound
from neurobrix.core.flow.audio_utils import (bind_waveform, creator_nucleus_mask, creator_penalty_window,
                                              creator_slow_penalty_window, dual_ar_sampling, ends_turn)
from neurobrix.core.flow.shared_steps import sole_output
from neurobrix.core.flow.dual_ar import log, prompt_columns, reference_turns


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

    def _reference_codes(self, component: str, sounds) -> List[np.ndarray]:
        """The codes [1, codebooks, frames] of each reference sound, by the container's own encoder, loaded once."""
        self._ensure_weights_loaded(component)
        device = self.ctx.primary_device
        codes = [sole_output(self.ctx.executors[component].run(
            {name: torch.from_numpy(a).to(device=device, dtype=getattr(torch, dt)) for name, a, dt in inputs}),
            component).cpu().numpy() for inputs in sounds]
        if not self.ctx.persistent_mode:
            self._unload_component_weights(component)
            release_flow_memory(device)
        return codes

    def _setup_dual_ar(self, stages: List[Dict[str, Any]], defaults: Dict[str, Any]):
        """Resolve sampling overrides, the control ids, model executors, and prompt IDs."""
        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        from neurobrix.core.flow.audio_utils import dual_ar_ids, dual_ar_prompt_ids
        from neurobrix.core.module.tokenizer.contract import facts_of
        comp_name, device = stages[0]["component"], self.ctx.primary_device  # "model"
        # CLI sampling overrides (global.*) take precedence over the embedded
        # defaults, mirroring the autoregressive flow - --temperature 0 ⇒ greedy.
        _ov = self.ctx.variable_resolver.resolved
        sampling = dual_ar_sampling(_ov, defaults)
        temperature, top_p = sampling["temperature"], sampling["top_p"]
        # The control ids: creator facts the container declares (contract 2.6 and 2.7.3, amendment 15).
        semantic_begin_id, modality_id, stop_ids = dual_ar_ids(self.ctx.pkg.topology, defaults,
                                                               "dual_ar (compiled)")
        turns = reference_turns(self.ctx, self._reference_codes)   # before the slow model takes its memory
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
        # speaker=0): the modality id (<|interleave|>) + "<|speaker:0|>" (TEXT subwords) + the text tokens, no
        # leading BOS (fish_speech ContentSequence.encode_for_inference) - `dual_ar_prompt_ids`.
        from neurobrix.core.flow.audio_utils import request_voice_from_resolved
        prompt_ids = dual_ar_prompt_ids(
            input_ids.squeeze(0).tolist(), facts_of(self.ctx.modules.get("tokenizer"), "dual_ar (compiled)").bos_token_id,
            modality_id, self.ctx.modules.get("tokenizer"),
            voice=request_voice_from_resolved(_ov), defaults=defaults,
        )
        grid_cols = prompt_columns(self.ctx, prompt_ids, turns, num_codebooks, semantic_begin_id)
        prompt_ids = [col[0] for col in grid_cols]
        log.debug(f"   [{comp_name}] prompt tokens ({len(prompt_ids)}): {prompt_ids[:16]}")
        # The bound: the request's, else the container's; a null (the creator decodes to its max_seq_len) is the
        # window the prompt leaves (contract 2.7.3, amendment 7, fish-speech inference.py:264-266)
        max_tokens = decode_bound(max_tokens_of(_ov, defaults,
                                                open_bound=lambda: window_bound(defaults, len(prompt_ids), plan=self.ctx.plan)))
        return comp_name, device, max_tokens, temperature, top_p, semantic_begin_id, stop_ids, slow_exec, fast_exec, n_rows, num_codebooks, grid_cols

    @staticmethod
    def _run_fast_codebooks(fast_exec, hidden_pos: torch.Tensor, slow_token: int, semantic_begin_id: int,
                            num_codebooks: int, temperature: float, top_p: float, sampler_rng, step_idx: int,
                            device, *, sampling: Dict[str, Any],
                            residual_history: Optional[List[List[int]]]) -> List[int]:
        """Generate the N-1 residual codebooks via the fast/depth transformer, matching fish-speech
        `logits_to_probs` and `decode_one_token_ar` (`inference.py:50-78,145-167`): no penalty at prefill
        (`residual_history is None`), else each codebook penalized on its own `creator_penalty_window`, top-p
        nucleus cut on the unscaled softmax, then temperature scaling and draw."""
        from neurobrix.pytorch.core.flow.decode_topk import log_topk
        # codebook 0 (semantic VQ code) is max(0, slow_token - semantic_begin_id);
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
            z = cb_logits[0].detach().float().cpu().numpy().astype(np.float64, copy=True)
            seen = None if residual_history is None else creator_penalty_window(
                residual_history[read_pos], sampling["repetition_window"])
            apply_repetition_penalty(z, seen, sampling["repetition_penalty"])
            sampled = draw_from_probabilities(creator_nucleus_mask(z, top_p), temperature, top_p=1.0, seen_ids=None, repetition_penalty=1.0, rng=sampler_rng)
            if residual_history is not None:
                residual_history[read_pos].append(sampled)
            ctx.append(sampled)
        return ctx

    @staticmethod
    def _draw_slow_token(slow_logits: torch.Tensor, temperature: float, top_p: float, sampling: Dict[str, Any],
                         seen_ids, sampler_rng) -> int:
        """The slow head's draw, matching fish-speech `logits_to_probs` and `decode_one_token_ar`
        (`inference.py:50-78,120-130`): no vocab mask, repetition penalty on `seen_ids` (`None` at prefill, else
        `creator_slow_penalty_window`), top-p nucleus cut on the unscaled softmax (`cum_probs > top_p`, first kept),
        then temperature scaling and draw."""
        z = slow_logits[0].detach().float().cpu().numpy().astype(np.float64, copy=True)
        apply_repetition_penalty(z, seen_ids, sampling["repetition_penalty"])
        return draw_from_probabilities(creator_nucleus_mask(z, top_p), temperature, top_p=1.0, seen_ids=None, repetition_penalty=1.0, rng=sampler_rng)

    def _run_dual_ar_loop(self, comp_name: str, slow_exec, fast_exec, grid_cols: List[List[int]], n_rows: int,
                          num_codebooks: int, semantic_begin_id: int, stop_ids: tuple, max_tokens: int,
                          temperature: float, top_p: float, defaults: Dict[str, Any], device):
        """Run the slow+fast DualAR generation loop and pack acoustic codes into `[1, N, T]`."""
        from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
        from neurobrix.pytorch.core.flow.decode_topk import log_topk
        log.debug(f"   [{comp_name}] DualAR generation (max_tokens={max_tokens}, N={num_codebooks})...")
        start = time.perf_counter()
        # `grid_cols` opens with the prompt (`prompt_columns`); each drawn position adds its own column.
        acoustic_codes: List[List[int]] = []
        # The creator's sampling facts (penalty, window, codebook sizes: contract 2.7.5, amendment 7).
        _ov = self.ctx.variable_resolver.resolved
        sampling = dual_ar_sampling(_ov, defaults)
        # Post-prefill decode frames (`previous_tokens` in fish-speech `decode_n_tokens`): the prefill step
        # (`step_idx == 0`) is drawn with `previous_tokens=None` and never enters `decode_frames` or `residual_history`.
        decode_frames: List[List[int]] = []
        residual_history: List[List[int]] = [[] for _ in range(num_codebooks)]   # index 0 unused: codebook 0 is derived
        # Deterministic shared-seed sampler RNG (R27/R28) - same seed + same numpy
        # algorithm as the triton dual_ar path, so the 4 modes draw identical
        # randoms and (at fp16-close logits) sample identical tokens. Greedy
        # (--temperature 0) remains the deterministic floor.
        sampler_rng = np.random.RandomState(seed_of(_ov))
        # The slow decoder decodes on its KV cache (core/flow/decoder_cache); NBX_KV_RECOMPUTE=1 keeps
        # the whole-grid oracle.
        _steps = DecodeSteps(open_decoder_cache(self.ctx, comp_name, max_tokens))
        for step_idx in range(max_tokens):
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
            # graph's cumsum and offset by the cache; the prefill (and the recompute oracle) the grid,
            # in chunks past the cache's share of the card.
            for first, past in _steps.passes(len(grid_cols)):
                feed_t = _steps.feed(inp_t, inp_t[:, :, -1:], axis=2)
                pos = past - first - 1
                with _steps:
                    out = slow_exec.run({"inp": feed_t})
            logits = out.get("logits") if isinstance(out, dict) else out
            hidden = out.get("hidden_states") if isinstance(out, dict) else None
            if logits is None or hidden is None:
                raise RuntimeError("ZERO FALLBACK: slow model must output logits + hidden_states.")
            slow_logits = logits[:, pos, :].clone()
            log_topk(slow_logits, len(acoustic_codes))
            is_prefill = step_idx == 0
            slow_seen = None if is_prefill else creator_slow_penalty_window(decode_frames, sampling["repetition_window"])
            slow_token = self._draw_slow_token(slow_logits, temperature, top_p, sampling, slow_seen, sampler_rng)
            if ends_turn(slow_token, stop_ids):
                break
            ctx = self._run_fast_codebooks(fast_exec, hidden[:, pos, :], slow_token, semantic_begin_id,
                                          num_codebooks, temperature, top_p, sampler_rng, len(acoustic_codes) + 1,
                                          device, sampling=sampling,
                                          residual_history=None if is_prefill else residual_history)
            frame = [slow_token] + ctx
            acoustic_codes.append(ctx)
            grid_cols.append(frame)
            if not is_prefill:
                decode_frames.append(frame)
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
        codes = torch.zeros(1, num_codebooks, len(acoustic_codes), dtype=torch.long, device=device)
        for t_idx, ac in enumerate(acoustic_codes):
            for r, v in enumerate(ac):
                codes[0, r, t_idx] = v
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
        # Bind features as the decoder input. The topology reconcile wires the
        # decoder input via the connection `model.output_0 -> codec.decoder.x`
        # (the quantizer is inserted by this handler, so the decoder's InputResolver
        # follows that connection back to `model.output_0`); bind there too so a
        # single full-sequence `_execute_component` forward resolves its input.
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
            self._ensure_weights_loaded(codec_name)
            log.debug(f"   [{codec_name}] Running forward pass...")
            self._execute_component(codec_name, "forward", None)
            if not self.ctx.persistent_mode:
                self._unload_component_weights(codec_name)
                release_flow_memory(device)

    def execute(self) -> Dict[str, Any]:
        """Execute DualAR pipeline."""
        flow = self.ctx.pkg.topology.get("flow", {})
        stages, defaults = flow.get("audio", {}).get("stages", []), self.ctx.pkg.defaults
        if not stages:
            raise RuntimeError("ZERO FALLBACK: dual_ar flow requires at least one stage.")
        # ── Step 1: Tokenize text input ──
        from neurobrix.pytorch.core.flow.audio_utils import preprocess_text_input
        preprocess_text_input(self.ctx)
        # ── Step 2: DualAR generation (slow backbone + fast/depth transformer) ──
        # Per position: slow backbone -> semantic token + hidden; then the fast
        # transformer (separate `model.fast` component) generates the N acoustic
        # codebooks by re-forwarding the growing codebook context under a causal
        # mask (mirror of vendor decode_one_token_ar, no KV cache). The N codes
        # per position are dequantized (codec.quantizer.decode) into the features
        # the codec decoder consumes. Replaces the old text-embedding shortcut
        # that fed the codec garbage (the 689 Hz carrier-tone bug).
        comp_name, device, max_tokens, temperature, top_p, semantic_begin_id, stop_ids, slow_exec, fast_exec, n_rows, num_codebooks, grid_cols = (
            self._setup_dual_ar(stages, defaults)
        )
        prompt_ids = [col[0] for col in grid_cols]
        acoustic_codes = self._run_dual_ar_loop(
            comp_name, slow_exec, fast_exec, grid_cols, n_rows, num_codebooks,
            semantic_begin_id, stop_ids, max_tokens, temperature, top_p, defaults, device,
        )
        # ── Step 3 & 4: codes -> codec.quantizer.decode -> codec.decoder ──
        self._dequantize_and_decode(stages, num_codebooks, acoustic_codes, device)
        # ── Step 5: Output waveform ──
        bind_waveform(self.ctx.variable_resolver.resolved, stages[-1]["component"])
        return self._resolved_with_the_prefilled_ids(prompt_ids)
