"""
AudioLLMEngine - Audio-Conditioned LLM Flow

Handles models where audio is encoded, projected, and fed as embeddings
to an autoregressive LLM decoder: Voxtral, Granite Speech, Canary-Qwen.

Pattern: encoder(audio) → projector → LLM(inputs_embeds) → text

ZERO SEMANTIC: No knowledge of specific models.
ZERO HARDCODE: All parameters from NBX container.
"""
import time
import torch
from typing import Any, Dict, List, Optional
from neurobrix import decode_progress, decode_stop
from neurobrix.core.flow.base import register_flow
from neurobrix.pytorch.core.flow.base import TorchComponentFlowHandler   # its components' outputs read as torch tensors
from neurobrix.pytorch.core.flow.logits_head import LogitsHead
from neurobrix.pytorch.core.flow.table_gather import TokenRows
from neurobrix.pytorch.core.flow.vlm_placed import joined
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.core.runtime.lm_facts import head_component, lm_component, token_table
from neurobrix.core.flow.shared_steps import effective_sampling as _effective_sampling   # both branches read the sampling alike
from neurobrix.core.flow.shared_steps import AudioLLMSteps, stage_execution   # the steps both branches share
from neurobrix.core.flow.audio_utils import pooled_frames_shape
from neurobrix.core.flow.conversation import sounds_of
from neurobrix.core.flow.audio_llm import adapter_scale, heard_prompt, log, own_vectors  # this file's pure names: one object, shared state


@register_flow("audio_llm")
class AudioLLMEngine(AudioLLMSteps, TorchComponentFlowHandler):
    """
    Audio-conditioned LLM: encode audio → project → LLM autoregressive decode.

    topology.flow.audio:
        direction: stt
        stages:
          - component: encoder (or audio_tower)
            execution: forward
          - component: projector (or multi_modal_projector)
            execution: forward
          - component: language_model (or llm)
            execution: autoregressive
    topology.flow.generation: {lm_component, head_component}
    """

    def _run_audio_forward_windows(self, audio_config: Dict[str, Any], forward_stages: List[Dict[str, Any]], last: bool) -> torch.Tensor:
        """Run encoder/projector forward stages across the windows of a sound: its vectors, the windows' in order; the
        `last` sound of the request lets the stages go."""
        # Long-form (D-AUDIOLLM-LONGFORM): `preprocess_audio_input` leaves
        # the recording's fixed 30 s windows on ctx._audio_windows; each
        # window runs the unchanged single-window stages in turn, and the
        # last stage's outputs are concatenated along the sequence axis -
        # the vendor contract (windows stacked through the encoder, one
        # prompt with every window's embeddings). One window = the classic
        # path, byte for byte.
        _windows = getattr(self.ctx, "_audio_windows", None) or [None]
        _audio_variable = audio_config.get("input", {}).get(
            "variable", "global.input_features")
        _window_outputs = []
        for _wi, _win in enumerate(_windows):
            if _win is not None:
                for _k in (_audio_variable, _audio_variable.split(".")[-1]):
                    self.ctx.variable_resolver.resolved[_k] = _win
                if len(_windows) > 1:
                    log.debug(f"   [Audio] window {_wi + 1}/{len(_windows)}")
            for stage in forward_stages:
                comp_name = stage["component"]
                if comp_name not in self.ctx.executors:
                    log.debug(f"   [{comp_name}] Skipped (not in executors)")
                    continue
                log.debug(f"   [{comp_name}] Running forward pass...")
                start = time.perf_counter()
                self._ensure_weights_loaded(comp_name)
                self._execute_component(comp_name, "forward", None)
                elapsed = (time.perf_counter() - start) * 1000
                log.debug(f"   [{comp_name}] Done in {elapsed:.0f}ms")
                # Store output for downstream
                self._store_output(comp_name)
                self._reshape_output_for_connections(comp_name)
                if last and not self.ctx.persistent_mode and _wi == len(_windows) - 1:
                    self._unload_component_weights(comp_name)
                    release_flow_memory(self.ctx.primary_device)
            _window_outputs.append(self._audio_vectors(forward_stages))
        if len(_window_outputs) == 1:
            return _window_outputs[0]
        _cat = torch.cat(_window_outputs, dim=1)
        log.debug(f"   [Audio] {len(_window_outputs)} windows → audio embeddings {tuple(_cat.shape)}")
        return _cat

    def _prepare_ar_decoder(self, heard: List[torch.Tensor], defaults: Dict[str, Any]):
        """Resolve AR sampling bounds/contract, load LM weights, and build the prompt's rows around the
        vectors `heard` of each sound."""
        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        from neurobrix.core.runtime_values import max_tokens_of, window_bound
        from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler
        from neurobrix.core.module.sampling_contract import enforce_sampling_support, SAMPLER_IMPLEMENTS, sampler_config
        topology = self.ctx.pkg.topology
        lm_name = lm_component(topology)
        token_rows = TokenRows(self.ctx, self._ensure_weights_loaded, token_table(topology, lm_name))
        dtype, device = self.ctx.compute_dtype(lm_name), self.ctx.primary_device
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > refusal - core/module/sampling_contract.resolve_sampling); the request's --temperature and
        # --repetition-penalty are read, as every other decode reads them.
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "audio_llm (compiled)"))
        from neurobrix.core.module.tokenizer.contract import facts_of
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "audio_llm (compiled)").require("eos_token_id")
        # Sampling-parameter contract: the sampler implements temperature, top-k, top-p and the repetition penalty;
        # anything else configured (min_p) is refused when asked, reported when inherited (core/module/sampling_contract).
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support("audio_llm (compiled)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)
        self._ensure_weights_loaded(lm_name)
        prompt = heard_prompt(self.ctx, [int(one.shape[1]) for one in heard])
        heard = joined(heard, 1).to(dtype=dtype) if heard else None
        # Every lookup in the table goes through `TokenRows`: gathered where
        # the table lives (the host, under a `zero3` placement of the language
        # model - granite-speech on a 16 GB card), delivered where the context
        # lives. One rule for the prompt and for every decoded token.
        reads_at = device if heard is None else heard.device
        parts = [token_rows([prompt.ids[start:end]], device=reads_at, dtype=dtype) if sense == "text" else heard[:, start:end]
                 for sense, start, end in prompt.pieces()]
        context_embeds = torch.cat(parts, dim=1)
        adapter = adapter_scale(defaults, heard is not None)
        if adapter is not None:
            scale = torch.tensor([adapter.value], dtype=self.ctx.compute_dtype(adapter.component), device=reads_at)
            for name in (f"global.{adapter.input}", adapter.input):
                self.ctx.variable_resolver.resolved[name] = scale
        # The bound: the request's global.max_tokens, else the container's; a null (the creator fixes no number,
        # contract 2.7.3, amendment 15) is the window the prompt leaves - the order of every flow of both branches
        # (core/runtime_values.max_tokens_of). A 600 s recording needs ~2,000 tokens; a fixed 448 truncated the
        # long-form transcript (2026-09-03 gate).
        max_tokens = decode_bound(max_tokens_of(self.ctx.variable_resolver.resolved, defaults,
                                                open_bound=lambda: window_bound(defaults, int(context_embeds.shape[1]), plan=self.ctx.plan)))
        return lm_name, dtype, device, max_tokens, sampler, eos_token_id, token_rows, context_embeds

    def _run_audio_ar_beam(self, lm_name, dtype, device, max_tokens, sampler, eos_token_id,
                           token_rows, context_embeds, logits_of, beam_size: int, length_penalty: float, start: float):
        from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
        from neurobrix.core.module.audio.beam_search import beam_decode_ar
        resolved = self.ctx.variable_resolver.resolved
        wrapper = open_decoder_cache(self.ctx, lm_name, max_tokens)
        beam_steps = [DecodeSteps(wrapper, wrapper.branch_state() if wrapper is not None else None)] + [None] * (beam_size - 1)
        beam_contexts = [context_embeds] * beam_size

        def _run_one(b_idx: int, ctx_emb: torch.Tensor):
            st = beam_steps[b_idx]
            s_len = ctx_emb.shape[1]
            feed = st.feed(ctx_emb, ctx_emb[:, -1:])
            pos = torch.arange(s_len - feed.shape[1], s_len, dtype=torch.long, device=device).unsqueeze(0)
            resolved["global.inputs_embeds"] = resolved["inputs_embeds"] = feed
            resolved["global.position_ids"] = resolved["position_ids"] = pos
            st.before_run()
            self._execute_component(lm_name, "forward", None)
            st.after_run()
            return logits_of(self._get_component_output(lm_name)[:, -1:, :])[0, -1].detach().float().cpu().numpy()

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

        def _step_fn(b_idx: int, last_tok: int, _off: int):
            emb = token_rows([[last_tok]], device=beam_contexts[b_idx].device, dtype=dtype)
            beam_contexts[b_idx] = torch.cat([beam_contexts[b_idx], emb], dim=1)
            return _run_one(b_idx, beam_contexts[b_idx])

        generated_ids = beam_decode_ar(
            max_tokens=max_tokens, eos_token_id=eos_token_id, beam_size=beam_size, length_penalty=length_penalty,
            prefill_logits=lambda: _run_one(0, beam_contexts[0]), step_logits=_step_fn, rearrange_kv=_rearrange, never=sampler.suppress_tokens,
            repetition_penalty=float(getattr(sampler, "repetition_penalty", 1.0) or 1.0),
        )
        log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens (beam={beam_size}) in {(time.perf_counter() - start) * 1000:.0f}ms")
        return lm_name, generated_ids

    @staticmethod
    def _resolve_length_penalty(resolved: Dict[str, Any], defaults: Dict[str, Any]) -> float:
        req_lp = resolved.get("global.length_penalty")
        if req_lp is not None:
            return float(req_lp)
        gen = defaults.get("generation") if isinstance(defaults.get("generation"), dict) else {}
        scfg = gen.get("search") if isinstance(gen.get("search"), dict) else {}
        lp = scfg.get("length_penalty", defaults.get("length_penalty"))
        if lp is None:
            from neurobrix.core.config.container_contract import ContractRefusal
            raise ContractRefusal("ZERO FALLBACK (red line 23): runtime/defaults.json declares no `length_penalty` (or `generation.search.length_penalty`) for audio_llm beam search.")
        return float(lp)

    def _run_audio_ar_loop(self, heard: List[torch.Tensor],
                           defaults: Dict[str, Any]):
        """Prepare decoder context and run KV-cached autoregressive decode loop (owning table lifetime)."""
        from neurobrix.pytorch.core.module.autoregressive.samplers import sample_next_id
        from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
        from neurobrix.core.state.constraint import one_sequence
        from neurobrix.pytorch.core.flow.decode_topk import log_topk
        lm_name, dtype, device, max_tokens, sampler, eos_token_id, token_rows, context_embeds = (
            self._prepare_ar_decoder(heard, defaults)
        )
        logits_of = LogitsHead(self.ctx, self._ensure_weights_loaded, head_component(self.ctx.pkg.topology))
        resolved = self.ctx.variable_resolver.resolved
        req_beams = resolved.get("global.beam_size")
        beam_size = int(req_beams) if req_beams is not None else int(defaults.get("num_beams") or 1)
        one_sequence(self.ctx.constraint, beam_size)
        length_penalty = self._resolve_length_penalty(resolved, defaults) if beam_size > 1 else None
        log.debug(f"   [{lm_name}] Generating tokens (max={max_tokens}, beams={beam_size})...")
        start = time.perf_counter()
        if beam_size > 1:
            return self._run_audio_ar_beam(
                lm_name, dtype, device, max_tokens, sampler, eos_token_id,
                token_rows, context_embeds, logits_of, beam_size, length_penalty, start,
            )

        generated_ids: list = []
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        for step in range(max_tokens):
            seq_len = context_embeds.shape[1]
            # A cached step hands the LM the one new token at its absolute position seq_len - 1;
            # the prefill (and the recompute oracle) the whole context (core/flow/decoder_cache).
            feed_embeds = _steps.feed(context_embeds, context_embeds[:, -1:])
            position_ids = torch.arange(seq_len - feed_embeds.shape[1], seq_len,
                                        dtype=torch.long, device=device).unsqueeze(0)
            self.ctx.variable_resolver.resolved["global.inputs_embeds"] = feed_embeds
            self.ctx.variable_resolver.resolved["inputs_embeds"] = feed_embeds
            self.ctx.variable_resolver.resolved["global.position_ids"] = position_ids
            self.ctx.variable_resolver.resolved["position_ids"] = position_ids
            _steps.before_run()
            self._execute_component(lm_name, "forward", None)
            _steps.after_run()
            output = self._get_component_output(lm_name)
            if output is None:
                break
            logits = logits_of(output[:, -1:, :])
            log_topk(logits, step)
            next_token = sample_next_id(sampler, logits, generated_ids, constraint=self.ctx.constraint)
            generated_ids.append(next_token)
            _done = next_token == eos_token_id or step + 1 >= max_tokens
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = not _done and decode_stop.requested(len(generated_ids))
            decode_progress.record(step, len(generated_ids), next_token, _done or _stop)
            if next_token == eos_token_id or _stop:
                break
            # Append new token embedding to context
            context_embeds = torch.cat([context_embeds, token_rows([[next_token]], device=context_embeds.device, dtype=dtype)], dim=1)
        elapsed = (time.perf_counter() - start) * 1000
        log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in {elapsed:.0f}ms")
        return lm_name, generated_ids

    def execute(self) -> Dict[str, Any]:
        """Execute audio-LLM pipeline."""
        flow = self.ctx.pkg.topology.get("flow", {})
        audio_config = flow.get("audio", {})
        stages, defaults = audio_config.get("stages", []), self.ctx.pkg.defaults
        forward_stages = [s for s in stages if stage_execution(s) == "forward"]
        # ── Step 1: Preprocess audio input ──
        from neurobrix.pytorch.core.flow.audio_utils import preprocess_audio_input, postprocess_text_output
        # ── Step 2: Forward stages (encoder, projector); once a sound; a request without one runs none ──
        sounds, heard = sounds_of(self.ctx.variable_resolver.resolved), []
        for sound, own in zip(sounds, own_vectors(self.ctx, sounds)):
            preprocess_audio_input(self.ctx, audio_config, stages, sound)
            heard.append(self._run_audio_forward_windows(audio_config, forward_stages, last=len(heard) + 1 == len(sounds))[:, :own])
        # ── Step 3: Autoregressive LLM decode with audio embeddings ──
        lm_name, generated_ids = self._run_audio_ar_loop(heard, defaults)
        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = generated_ids
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)
        # ── Step 4: Decode tokens to text ──
        postprocess_text_output(self.ctx)
        return self.ctx.variable_resolver.resolve_all()

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _store_output(self, comp_name: str) -> None:
        """Ensure component output is stored in variable resolver."""
        resolved = self.ctx.variable_resolver.resolved
        for key in [f"{comp_name}.output_0", f"{comp_name}.last_hidden_state"]:
            if key in resolved:
                return

    @staticmethod
    def _find_target_feature_dim(dag: dict, target_input: str) -> Optional[int]:
        """Return the integer trailing feature dimension for `target_input` in `dag`, if any."""
        for _tid, spec in dag.get("tensors", {}).items():
            if spec.get("input_name") != target_input:
                continue
            shape = spec.get("shape", [])
            if len(shape) < 3:
                return None
            feat = shape[-1]
            if isinstance(feat, dict):
                feat = feat.get("trace_value", feat)
            return feat if isinstance(feat, int) else None
        return None

    def _reshape_output_for_connections(self, comp_name: str) -> None:
        """Reshape component output if downstream expects different feature dim.

        Handles multimodal frame pooling (DATA-DRIVEN):
          audio_tower [B, T, 1280] → MMP expects [B, T/4, 5120]
        """
        connections = self.ctx.pkg.topology.get("connections", [])
        resolved = self.ctx.variable_resolver.resolved

        for conn in connections:
            src_key = conn.get("from", "")
            if not src_key.startswith(f"{comp_name}."):
                continue
            src_tensor = resolved.get(src_key)
            if not isinstance(src_tensor, torch.Tensor) or src_tensor.dim() != 3:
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
            dag = getattr(target_executor, '_dag', None)
            if dag is None:
                continue

            target_feat = self._find_target_feature_dim(dag, target_input)

            if target_feat is None:
                continue

            pooled = pooled_frames_shape(list(src_tensor.shape), target_feat)
            if pooled is None:
                continue
            B, T, D = src_tensor.shape
            new_T = pooled[1]
            resolved[src_key] = src_tensor[:, :new_T * (target_feat // D), :].reshape(B, new_T, target_feat)
            log.debug(f"   [Reshape] {comp_name}: [{B}, {T}, {D}] → [{B}, {new_T}, {target_feat}]")
