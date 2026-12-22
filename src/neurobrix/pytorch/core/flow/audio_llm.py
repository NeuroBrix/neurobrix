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
from neurobrix.pytorch.flow.decoder_call import decoder_call   # the decoder call, once per branch
from neurobrix import decode_progress, decode_stop
from neurobrix.core.flow.base import register_flow
from neurobrix.pytorch.core.flow.base import TorchComponentFlowHandler   # its components' outputs read as torch tensors
from neurobrix.pytorch.core.flow.table_gather import gather_rows
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.core.flow.shared_steps import effective_sampling as _effective_sampling   # both branches read the sampling alike
from neurobrix.core.flow.shared_steps import AudioLLMSteps   # the steps both branches share
from neurobrix.core.flow.audio_llm import log  # this file's pure names: one object, shared state


# A token table and the context it feeds may live on different devices: under a
# host placement of the language model (granite-speech on a 16 GB card) the
# table is on the CPU while the context is on the GPU, and torch refuses an op
# across devices - the prompt's lookup (calibration campaign, 2026-09-05), the
# join (Voxtral-Mini-3B on mps, 2026-09-21), then the decode step's lookup
# (granite-speech compiled on 16 GB, 2026-10-04). So every table op runs where
# the table lives and its result joins where the context lives; each `.to` is a
# no-op when the devices agree, and the table itself never moves.
def project_on_table(hidden: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``hidden @ table.T`` in ``hidden``'s dtype, computed on the table's device,
    returned on ``hidden``'s."""
    w = table.to(dtype=hidden.dtype)
    return torch.matmul(hidden.to(device=w.device), w.T).to(device=hidden.device)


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
            logits_source: lm_head | self
    """

    def _run_audio_forward_windows(self, audio_config: Dict[str, Any], forward_stages: List[Dict[str, Any]]) -> None:
        """Run encoder/projector forward stages across audio windows and concatenate projector outputs."""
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
                if not self.ctx.persistent_mode and _wi == len(_windows) - 1:
                    self._unload_component_weights(comp_name)
                    release_flow_memory(self.ctx.primary_device)
            if len(_windows) > 1:
                _out = self._get_last_forward_output(forward_stages)
                if _out is None:
                    raise RuntimeError(
                        "ZERO FALLBACK: long-form audio_llm window produced no "
                        "projector output.")
                _window_outputs.append(_out)
        if _window_outputs:
            _cat = torch.cat(_window_outputs, dim=1)
            _last = forward_stages[-1]["component"]
            self.ctx.variable_resolver.resolved[f"{_last}.output_0"] = _cat
            log.debug(f"   [Audio] {len(_window_outputs)} windows → audio embeddings "
                       f"{tuple(_cat.shape)}")

    def _prepare_ar_decoder(self, ar_stage: Dict[str, Any], forward_stages: List[Dict[str, Any]], defaults: Dict[str, Any]):
        """Resolve AR sampling bounds/contract, load LM weights, and build [prefix, audio, suffix] context."""
        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler
        from neurobrix.core.module.sampling_contract import enforce_sampling_support, SAMPLER_IMPLEMENTS, sampler_config
        from neurobrix.pytorch.core.flow.audio_utils import get_compute_dtype
        lm_name = ar_stage["component"]
        logits_source = ar_stage.get("logits_source", "lm_head")
        dtype, device = get_compute_dtype(self.ctx), self.ctx.primary_device
        # The request's own budget first (global.max_tokens from the CLI /
        # serve request), the container default after - the mirror of the
        # autoregressive generator's resolver cascade (R30). A 600 s
        # recording needs ~2,000 tokens; the default 448 truncated the
        # long-form transcript (2026-09-03 gate).
        _mt = self.ctx.variable_resolver.resolved.get("global.max_tokens")
        if _mt is None:
            _mt = self.ctx.variable_resolver.resolved.get("max_tokens")
        if _mt is None:
            _mt = defaults.get("max_tokens")
        max_tokens = decode_bound(_mt)
        if max_tokens is None:
            raise RuntimeError("ZERO FALLBACK: max_tokens missing from defaults.json.")
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > family file - core/module/sampling_contract.resolve_sampling); the request's --temperature and
        # --repetition-penalty are read, as every other decode reads them.
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "audio_llm (compiled)"))
        from neurobrix.core.module.tokenizer.contract import facts_of
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "audio_llm (compiled)").require("eos_token_id")
        # Sampling-parameter contract: the sampler implements temperature, top-k, top-p and the repetition penalty;
        # anything else configured (min_p) is refused when asked, reported when inherited (core/module/sampling_contract).
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support("audio_llm (compiled)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)
        self._ensure_weights_loaded(lm_name)
        embed_weight = self._get_embed_weight(lm_name)
        # Inject embed weight for weight-tied models (a table streamed from disk is no weight the graph can bind)
        if embed_weight is not None and not hasattr(embed_weight, "stream_logits"):
            executor = self.ctx.executors.get(lm_name)
            dag = getattr(executor, '_dag', None) if (executor is not None and hasattr(executor, '_weights')) else None
            if dag:
                tensors = dag.get("tensors", {})
                for tied_name in ("head.weight", "model.token_embed.weight"):
                    if tied_name not in executor._weights and f"param::{tied_name}" in tensors:
                        executor._weights[tied_name] = embed_weight
        # Get audio embeddings from last forward stage
        audio_embeds = self._get_last_forward_output(forward_stages)
        if audio_embeds is None:
            raise RuntimeError(f"ZERO FALLBACK: Audio-LLM stage '{lm_name}' requires projected audio embeddings from forward stages, but none found.")
        if embed_weight is None:
            raise RuntimeError(f"ZERO FALLBACK: Audio-LLM stage '{lm_name}' requires embed_tokens weight.")
        audio_embeds = audio_embeds.to(dtype=dtype)
        log.debug(f"   [{lm_name}] Audio-LLM mode: audio_embeds {audio_embeds.shape}")
        # Build prompt: prefix_embeds + audio_embeds + suffix_embeds
        # Every lookup in the table goes through `gather_rows`: gathered where
        # the table lives (the host, under a `zero3` placement of the language
        # model - granite-speech on a 16 GB card), delivered where the context
        # lives. One rule for the prompt and for every decoded token.
        from neurobrix.core.flow.audio_utils import resolve_audio_llm_prompt_ids
        _tok = (getattr(self.ctx, "modules", None) or {}).get("tokenizer")
        prefix_ids, suffix_ids = resolve_audio_llm_prompt_ids(
            self.ctx.variable_resolver.resolved, defaults, _tok)
        parts = []
        if prefix_ids:
            parts.append(gather_rows(embed_weight, [prefix_ids], device=audio_embeds.device, dtype=dtype))
        parts.append(audio_embeds)
        if suffix_ids:
            parts.append(gather_rows(embed_weight, [suffix_ids], device=audio_embeds.device, dtype=dtype))
        context_embeds = torch.cat(parts, dim=1) if len(parts) > 1 else audio_embeds
        return lm_name, logits_source, dtype, device, max_tokens, sampler, eos_token_id, embed_weight, context_embeds

    def _run_audio_ar_loop(self, ar_stage: Dict[str, Any], forward_stages: List[Dict[str, Any]],
                           defaults: Dict[str, Any]):
        """Prepare decoder context and run KV-cached autoregressive decode loop (owning table lifetime)."""
        from neurobrix.pytorch.core.module.autoregressive.samplers import sample_next_id
        from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
        from neurobrix.pytorch.core.flow.decode_topk import log_topk
        lm_name, logits_source, dtype, device, max_tokens, sampler, eos_token_id, embed_weight, context_embeds = (
            self._prepare_ar_decoder(ar_stage, forward_stages, defaults)
        )
        log.debug(f"   [{lm_name}] Generating tokens (max={max_tokens})...")
        start = time.perf_counter()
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
            embed_weight = decoder_call(self.ctx, self._execute_component, lm_name, embed_weight, lambda: self._get_embed_weight(lm_name))
            _steps.after_run()
            output = self._get_component_output(lm_name)
            if output is None:
                break
            logits = self._compute_logits(output, embed_weight, logits_source)
            log_topk(logits, step)
            next_token = sample_next_id(sampler, logits, generated_ids)
            generated_ids.append(next_token)
            _done = next_token == eos_token_id or step + 1 >= max_tokens
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = not _done and decode_stop.requested(len(generated_ids))
            decode_progress.record(step, len(generated_ids), next_token, _done or _stop)
            if next_token == eos_token_id or _stop:
                break
            # Append new token embedding to context
            context_embeds = torch.cat([context_embeds, gather_rows(embed_weight, [[next_token]], device=context_embeds.device, dtype=dtype)], dim=1)
        elapsed = (time.perf_counter() - start) * 1000
        log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in {elapsed:.0f}ms")
        return lm_name, generated_ids

    def execute(self) -> Dict[str, Any]:
        """Execute audio-LLM pipeline."""
        flow = self.ctx.pkg.topology.get("flow", {})
        audio_config = flow.get("audio", {})
        stages, defaults = audio_config.get("stages", []), self.ctx.pkg.defaults
        # Separate stages by role
        forward_stages = []
        ar_stage = None
        for s in stages:
            if s.get("execution", "forward") == "autoregressive":
                ar_stage = s
            else:
                forward_stages.append(s)
        if ar_stage is None:
            raise RuntimeError("ZERO FALLBACK: audio_llm flow requires at least one 'autoregressive' stage.")
        # ── Step 1: Preprocess audio input ──
        from neurobrix.pytorch.core.flow.audio_utils import preprocess_audio_input, postprocess_text_output
        preprocess_audio_input(self.ctx, audio_config, stages)
        # ── Step 2: Forward stages (encoder, projector) ──
        self._run_audio_forward_windows(audio_config, forward_stages)
        # ── Step 3: Autoregressive LLM decode with audio embeddings ──
        lm_name, generated_ids = self._run_audio_ar_loop(ar_stage, forward_stages, defaults)
        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = generated_ids
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)
        # ── Step 4: Decode tokens to text ──
        postprocess_text_output(self.ctx)
        return self.ctx.variable_resolver.resolve_all()

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _compute_logits(
        self, hidden_states: torch.Tensor, embed_weight: Optional[torch.Tensor],
        logits_source: str,
    ) -> torch.Tensor:
        last_hidden = hidden_states[:, -1:, :]

        if logits_source == "lm_head" and "lm_head" in self.ctx.executors:
            self._ensure_weights_loaded("lm_head")
            executor = self.ctx.executors["lm_head"]
            for key, tensor in executor._weights.items():
                if tensor is not None and tensor.ndim == 2:
                    return project_on_table(last_hidden, tensor)
            return last_hidden

        if logits_source == "embed_weight_tied" and embed_weight is not None:
            if hasattr(embed_weight, "stream_logits"):
                return embed_weight.stream_logits(last_hidden)
            return project_on_table(last_hidden, embed_weight)

        return last_hidden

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

            src_feat = src_tensor.shape[-1]
            if target_feat == src_feat:
                continue

            if target_feat > src_feat and target_feat % src_feat == 0:
                pool_factor = target_feat // src_feat
                B, T, D = src_tensor.shape
                new_T = T // pool_factor
                if new_T * pool_factor <= T:
                    reshaped = src_tensor[:, :new_T * pool_factor, :].reshape(B, new_T, target_feat)
                    resolved[src_key] = reshaped
                    log.debug(f"   [Reshape] {comp_name}: [{B}, {T}, {D}] → [{B}, {new_T}, {target_feat}]")
