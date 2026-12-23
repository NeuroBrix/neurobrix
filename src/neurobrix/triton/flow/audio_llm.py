"""Triton AudioLLMEngine - zero-torch audio-conditioned LLM flow.

R33-pure port of core/flow/audio_llm.py (AudioLLMEngine). Pattern:
encoder(audio) → projector → LLM(inputs_embeds) → text.

All compute is Tensor + kernel wrappers; ZERO torch on the compute
path. Audio preprocessing and text decoding are imported from
`triton/audio_frontend.py` (`preprocess_audio_input_np` - pure numpy
mel/FFT bound as Tensor, zero torch - and `postprocess_text_output_np`,
pure text decode); the model forward, embedding, concat, logits and
sampling are all Tensor/Triton.

ZERO SEMANTIC: no model-specific knowledge. ZERO HARDCODE: all
parameters from the NBX container / defaults.json.
"""

from neurobrix.core.flow.audio_llm import adapter_scale, heard_prompt, own_vectors
from neurobrix.core.flow.audio_utils import pooled_frames_shape
from neurobrix.core.flow.conversation import sounds_of
import time
import numpy as np
from typing import Any, Dict, List, Optional

from neurobrix import decode_progress, decode_stop
from neurobrix.core.flow.shared_steps import effective_sampling as _effective_sampling   # both branches read the sampling alike
from neurobrix.core.flow.shared_steps import AudioLLMSteps, stage_execution   # the steps both branches share
import nbxtensor
from nbxtensor import Tensor
from nbxtensor.memory import release_flow_memory
from neurobrix.core.runtime.lm_facts import head_component, lm_component, token_table
from neurobrix.triton.flow.logits_head import LogitsHead
from neurobrix.triton.flow.table_gather import TokenRows
from neurobrix.triton.flow.vlm_placed import joined
from neurobrix.core.flow.base import ComponentFlowHandler   # the executor's four component callables, both branches
import logging
_log = logging.getLogger(__name__)


class TritonAudioLLMEngine(AudioLLMSteps, ComponentFlowHandler):
    """Audio-conditioned LLM (R33): encode audio → project → LLM
    autoregressive decode with audio embeddings. Mirror of
    core/flow/audio_llm.py AudioLLMEngine."""

    def _beams(self, defaults) -> int:
        """The sequences the decode follows: the request's --beam-size, else the container's, one under a constraint."""
        from neurobrix.core.state.constraint import one_sequence
        beams = int(self.ctx.variable_resolver.resolved.get("global.beam_size") or defaults.get("num_beams") or 1)
        one_sequence(self.ctx.constraint, beams)
        return beams

    def _run_audio_ar_beam(self, lm_name, dtype, max_tokens, sampler, eos_token_id, token_rows,
                           context_embeds, logits_of, forward_stages, defaults, beam_size: int):
        from nbxtensor import DType as _NbxDType
        from neurobrix.core.config.container_contract import ContractRefusal
        from neurobrix.core.module.audio.beam_search import beam_decode_ar
        from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache
        res = self.ctx.variable_resolver.resolved
        req_lp = res.get("global.length_penalty")
        gen = defaults.get("generation") if isinstance(defaults.get("generation"), dict) else {}
        scfg = gen.get("search") if isinstance(gen.get("search"), dict) else {}
        lp = req_lp if req_lp is not None else scfg.get("length_penalty", defaults.get("length_penalty"))
        if lp is None:
            raise ContractRefusal("ZERO FALLBACK (red line 23): runtime/defaults.json declares no `length_penalty` (or `generation.search.length_penalty`) for audio_llm beam search.")
        wrapper = open_decoder_cache(self.ctx, lm_name, max_tokens)
        beam_steps = [DecodeSteps(wrapper, wrapper.branch_state() if wrapper is not None else None)] + [None] * (beam_size - 1)
        beam_contexts = [context_embeds] * beam_size

        def _run_one(b_idx: int, ctx_emb: Tensor) -> np.ndarray:
            st = beam_steps[b_idx]
            s_len = int(ctx_emb.shape[1])
            feed = st.feed(ctx_emb, ctx_emb.narrow(1, s_len - 1, 1))
            pos = Tensor.from_numpy(np.arange(s_len - int(feed.shape[1]), s_len, dtype=np.int64).reshape(1, -1))
            res["global.inputs_embeds"] = res["inputs_embeds"] = feed
            res["global.position_ids"] = res["position_ids"] = pos
            st.before_run()
            self._execute_component(lm_name, "forward", None)
            st.after_run()
            lg = logits_of(self._get_component_output(lm_name)[:, -1:, :])
            return np.asarray((lg.to(_NbxDType.float32) if lg.nbx_dtype != _NbxDType.float32 else lg).numpy(), dtype=np.float32).reshape(-1)

        def _rearrange(src_indices):
            nonlocal beam_steps, beam_contexts
            if wrapper is None:
                beam_steps = [DecodeSteps(None) for _ in src_indices]
            else:
                old_s, new_s, used = beam_steps, [], set()
                for s_i in src_indices:
                    if s_i not in used:
                        used.add(s_i)
                        new_s.append(old_s[s_i])
                    else:
                        sc = DecodeSteps(wrapper, wrapper.clone_branch(old_s[s_i].branch))
                        sc.runs = old_s[s_i].runs
                        new_s.append(sc)
                beam_steps = new_s
            beam_contexts = [beam_contexts[s_i] for s_i in src_indices]

        def _step_fn(b_idx: int, last_tok: int, _off: int) -> np.ndarray:
            beam_contexts[b_idx] = nbxtensor.cat([beam_contexts[b_idx], token_rows([[last_tok]], dtype=dtype)], dim=1)
            return _run_one(b_idx, beam_contexts[b_idx])

        res["global.generated_token_ids"] = beam_decode_ar(
            max_tokens=max_tokens, eos_token_id=eos_token_id, beam_size=beam_size, length_penalty=float(lp),
            prefill_logits=lambda: _run_one(0, beam_contexts[0]), step_logits=_step_fn, rearrange_kv=_rearrange, never=sampler.suppress_tokens,
            repetition_penalty=float(getattr(sampler, "repetition_penalty", 1.0) or 1.0),
        )
        if not self.ctx.persistent_mode:
            for name in [st["component"] for st in forward_stages] + [lm_name, head_component(self.ctx.pkg.topology)]:
                if name:
                    self._unload_component_weights(name)
            release_flow_memory(self.ctx.primary_device)
        from neurobrix.triton.audio_frontend import postprocess_text_output_np as postprocess_text_output
        postprocess_text_output(self.ctx)
        return self.ctx.variable_resolver.resolve_all()

    def _heard_vectors(self, audio_config: Dict[str, Any], forward_stages: List[Dict], last: bool) -> Tensor:
        """The vectors [1, n, hidden] of a sound: the forward stages (encoder, projector) on each of its windows; the
        `last` sound of the request lets the stages go."""
        # Long-form (D-AUDIOLLM-LONGFORM) - R30 mirror of the compiled flow:
        # every fixed 30 s window on ctx._audio_windows runs the unchanged
        # single-window stages; the last stage's outputs are concatenated
        # along the sequence axis (nbxtensor.cat, R33). One window = the
        # classic path, byte for byte.
        _windows = getattr(self.ctx, "_audio_windows", None) or [None]
        _audio_variable = audio_config.get("input", {}).get(
            "variable", "global.input_features")
        _window_outputs = []
        for _wi, _win in enumerate(_windows):
            if _win is not None:
                for _k in (_audio_variable, _audio_variable.split(".")[-1]):
                    self.ctx.variable_resolver.resolved[_k] = _win
                if len(_windows) > 1:
                    _log.debug(f"   [Audio] window {_wi + 1}/{len(_windows)}")
            for stage in forward_stages:
                comp_name = stage["component"]
                if comp_name not in self.ctx.executors:
                    _log.debug(f"   [{comp_name}] Skipped (not in executors)")
                    continue
                _log.debug(f"   [{comp_name}] Running forward pass...")
                start = time.perf_counter()
                self._ensure_weights_loaded(comp_name)
                self._execute_component(comp_name, "forward", None)
                _log.debug(f"   [{comp_name}] Done in "
                           f"{(time.perf_counter() - start) * 1000:.0f}ms")
                self._store_output(comp_name)
                self._reshape_output_for_connections(comp_name)
                if last and not self.ctx.persistent_mode and _wi == len(_windows) - 1:
                    self._unload_component_weights(comp_name)
                    release_flow_memory(self.ctx.primary_device)
            _window_outputs.append(self._audio_vectors(forward_stages))
        audio_embeds = _window_outputs[0]
        if len(_window_outputs) > 1:
            audio_embeds = nbxtensor.cat(_window_outputs, dim=1)
            _log.debug(f"   [Audio] {len(_window_outputs)} windows → audio embeddings "
                       f"{tuple(audio_embeds.shape)}")
        return audio_embeds

    def execute(self) -> Dict[str, Any]:
        flow = self.ctx.pkg.topology.get("flow", {})
        audio_config = flow.get("audio", {})
        stages = audio_config.get("stages", [])
        defaults = self.ctx.pkg.defaults

        forward_stages: List[Dict] = [s for s in stages if stage_execution(s) == "forward"]

        # ── Step 1: Preprocess audio (zero-torch numpy front-end) ──
        from neurobrix.triton.audio_frontend import (
            preprocess_audio_input_np as preprocess_audio_input,
            postprocess_text_output_np as postprocess_text_output,
        )
        # ── Step 2: Forward stages (encoder, projector); once a sound; a request without one runs none ──
        sounds, heard = sounds_of(self.ctx.variable_resolver.resolved), []
        for sound, own in zip(sounds, own_vectors(self.ctx, sounds)):
            preprocess_audio_input(self.ctx, audio_config, stages, sound)
            heard.append(self._heard_vectors(audio_config, forward_stages, last=len(heard) + 1 == len(sounds))[:, :own])

        # ── Step 3: Autoregressive LLM decode with audio embeddings ──
        topology = self.ctx.pkg.topology
        lm_name = lm_component(topology)
        token_rows = TokenRows(self.ctx, self._ensure_weights_loaded, token_table(topology, lm_name))
        logits_of = LogitsHead(self.ctx, self._ensure_weights_loaded, head_component(topology))
        dtype = self.ctx.compute_dtype(lm_name)

        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > refusal - core/module/sampling_contract.resolve_sampling); the request's --temperature,
        # --top-k, --top-p and --repetition-penalty are read, as every other decode reads them.
        from neurobrix.triton.samplers import CombinedSampler, sample_next_id
        from neurobrix.core.module.sampling_contract import sampler_config
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "audio_llm (triton)"))
        from neurobrix.core.module.tokenizer.contract import facts_of
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "audio_llm (triton)").require("eos_token_id")

        # Sampling-parameter contract: what the sampler does not implement (min_p) is refused when asked, reported
        # when inherited (core/module/sampling_contract).
        from neurobrix.core.module.sampling_contract import (
            enforce_sampling_support, SAMPLER_IMPLEMENTS)
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support(
            "audio_llm (triton)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)

        self._ensure_weights_loaded(lm_name)
        counts = [int(one.shape[1]) for one in heard]
        heard = joined(heard, 1).to(dtype) if heard else None
        prompt = heard_prompt(self.ctx, counts)
        parts: List[Tensor] = [token_rows([prompt.ids[start:end]], dtype=dtype) if sense == "text" else heard[:, start:end]
                               for sense, start, end in prompt.pieces()]
        context_embeds = nbxtensor.cat(parts, dim=1)
        adapter = adapter_scale(defaults, heard is not None)
        if adapter is not None:
            scale = Tensor.from_numpy(np.array([adapter.value], np.float32)).to(self.ctx.compute_dtype(adapter.component))
            for name in (f"global.{adapter.input}", adapter.input):
                self.ctx.variable_resolver.resolved[name] = scale
        # The bound: the request's global.max_tokens, else the container's; a null (the creator fixes no number,
        # contract 2.7.3, amendment 15) is the window the prompt leaves - the order of every flow of both branches
        # (core/runtime_values.max_tokens_of). A 600 s recording needs ~2,000 tokens; a fixed 448 truncated the
        # long-form transcript (2026-09-03 gate).
        from neurobrix.core.runtime_values import max_tokens_of, window_bound
        max_tokens = decode_bound(max_tokens_of(self.ctx.variable_resolver.resolved, defaults,
                                                open_bound=lambda: window_bound(defaults, int(context_embeds.shape[1]), plan=self.ctx.plan)))

        if (beams := self._beams(defaults)) > 1:
            return self._run_audio_ar_beam(lm_name, dtype, max_tokens, sampler, eos_token_id, token_rows, context_embeds, logits_of, forward_stages, defaults, beams)
        _log.debug(f"   [{lm_name}] Generating tokens (max={max_tokens})...")
        start = time.perf_counter()
        from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache

        generated_ids: List[int] = []
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        for _step in range(max_tokens):
            seq_len = int(context_embeds.shape[1])
            # A cached step hands the LM the one new token at its absolute position seq_len - 1;
            # the prefill (and the recompute oracle) the whole context (triton/flow/decoder_cache).
            feed_embeds = _steps.feed(context_embeds, context_embeds.narrow(1, seq_len - 1, 1))
            position_ids = Tensor.from_numpy(
                np.arange(seq_len - int(feed_embeds.shape[1]), seq_len, dtype=np.int64).reshape(1, -1))

            res = self.ctx.variable_resolver.resolved
            res["global.inputs_embeds"] = res["inputs_embeds"] = feed_embeds
            res["global.position_ids"] = res["position_ids"] = position_ids

            _steps.before_run()
            self._execute_component(lm_name, "forward", None)
            _steps.after_run()

            output = self._get_component_output(lm_name)
            if output is None:
                break

            logits = logits_of(output[:, -1:, :])
            from neurobrix.triton.flow.decode_topk import log_topk
            log_topk(logits, _step)
            next_token = sample_next_id(sampler, logits, generated_ids, constraint=self.ctx.constraint)
            generated_ids.append(next_token)
            _done = next_token == eos_token_id or _step + 1 >= max_tokens
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = not _done and decode_stop.requested(len(generated_ids))
            decode_progress.record(_step, len(generated_ids), next_token, _done or _stop)
            if next_token == eos_token_id or _stop:
                break

            context_embeds = nbxtensor.cat([context_embeds, token_rows([[next_token]], dtype=dtype)], dim=1)

        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in {(time.perf_counter() - start) * 1000:.0f}ms")

        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = generated_ids

        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        # ── Step 4: Decode tokens → text (BOUNDARY: tokenizer) ──
        postprocess_text_output(self.ctx)

        return self.ctx.variable_resolver.resolve_all()

    # ─── Helpers (Tensor mirrors of the core helpers) ──────────────

    def _get_component_output(self, comp_name: str) -> Optional[Tensor]:
        resolved = self.ctx.variable_resolver.resolved
        for key in (f"{comp_name}.output_0",
                    f"{comp_name}.last_hidden_state",
                    f"{comp_name}.output"):
            v = resolved.get(key)
            if isinstance(v, Tensor):
                return v
        return None

    def _store_output(self, comp_name: str) -> None:
        resolved = self.ctx.variable_resolver.resolved
        for key in (f"{comp_name}.output_0",
                    f"{comp_name}.last_hidden_state"):
            if key in resolved:
                return

    def _reshape_output_for_connections(self, comp_name: str) -> None:
        """Multimodal frame pooling (DATA-DRIVEN), Tensor mirror of
        the core helper: audio_tower [B,T,D] → MMP-expected [B,T/p,D*p]."""
        connections = self.ctx.pkg.topology.get("connections", [])
        resolved = self.ctx.variable_resolver.resolved
        for conn in connections:
            src_key = conn.get("from", "")
            if not src_key.startswith(f"{comp_name}."):
                continue
            src = resolved.get(src_key)
            if not isinstance(src, Tensor) or src.ndim != 3:
                continue
            target_str = conn.get("to", "")
            parts = target_str.split(".")
            if len(parts) < 2:
                continue
            target_comp = parts[0]
            target_input = ".".join(parts[1:])
            target_executor = self.ctx.executors.get(target_comp)
            if target_executor is None:
                continue
            dag = getattr(target_executor, "_dag", None)
            if dag is None:
                continue
            target_feat = None
            for _tid, spec in dag.get("tensors", {}).items():
                if spec.get("input_name") == target_input:
                    shape = spec.get("shape", [])
                    if len(shape) >= 3:
                        feat = shape[-1]
                        if isinstance(feat, dict):
                            feat = feat.get("trace_value", feat)
                        if isinstance(feat, int):
                            target_feat = feat
                    break
            if target_feat is None:
                continue
            pooled = pooled_frames_shape(list(src.shape), target_feat)
            if pooled is None:
                continue
            B, T, D = src.shape
            new_T = pooled[1]
            reshaped = src[:, :new_T * (target_feat // D), :].reshape(B, new_T, target_feat)
            resolved[src_key] = reshaped
            _log.debug(f"   [Reshape] {comp_name}: [{B}, {T}, {D}] "
                       f"→ [{B}, {new_T}, {target_feat}]")
