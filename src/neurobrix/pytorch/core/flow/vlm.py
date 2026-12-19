"""
VLMEngine - Vision-Conditioned LLM Flow (image+text → text)

Handles models where an image is patch-encoded and fed as embeddings to an
autoregressive LLM decoder alongside text: GLM-4.1V, Qwen-VL lineage.

Pattern: vision_encoder(pixel_values, grid_thw) → merge with text embeds
         at the image-placeholder span → LLM(inputs_embeds, mrope
         position_ids) → text

Mirror of AudioLLMEngine (audio_llm.py). Vendor-equivalence note that
carries over verbatim: the vendor scatters vision embeddings over
placeholder token positions with masked_scatter; this flow CONCATENATES
prefix-embeds + vision-embeds + suffix-embeds, which is equivalent for a
CONTIGUOUS placeholder block (a single image span is contiguous by
construction of the chat template).

M-RoPE position_ids (the get_rope_index contract, re-implemented
NeuroBrix-internal per R34): positions have 3 planes [3, B, S]
(temporal/height/width). Text segments advance all three planes
sequentially from the running offset; an image segment of llm-grid
t×h×w (grid_thw with h,w divided by spatial_merge_size) gets
t/h/w meshgrid indices + the running offset; each following segment
starts at max(previous positions) + 1.

Second contract handled by the same engine - the STAGED-SPLICE chain
(MiniCPM-o class), detected data-driven from the vision graph's declared
inputs (input::all_pixel_values): vision tower → projection component →
LM whose modality splice is IN-GRAPH (bool-mask masked_scatter over
placeholder-token runs), with plain 1-D positions (no M-RoPE). See
_execute_staged_splice.

ZERO SEMANTIC: no model-name knowledge - everything reads topology.flow.vlm.
ZERO FALLBACK: missing schema fields raise.
"""

import os
import time
import os as _os_vlm
import torch
from typing import Any, Dict, List, Optional, Tuple

from .prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.flow.base import register_flow, requests_speech, tts_template
from neurobrix.pytorch.core.flow.base import TorchComponentFlowHandler   # its components' outputs read as torch tensors
from neurobrix.pytorch.core.flow.table_gather import gather_rows
from neurobrix import decode_progress, decode_stop
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.core.flow.shared_steps import VLMSteps, keep_hidden_tap   # the steps both branches share
from neurobrix.core.runtime.prompt_length import image_positions   # the merged patch count Prism prices too
from .vlm_longest_edge import run_longest_edge_vision, validate_visual_inputs
from neurobrix.core.flow.vlm_fixed_square import is_fixed_square_vlm
from .vlm_fixed_square import run_fixed_square_vision
from neurobrix.core.flow.shared_steps import effective_sampling as _effective_sampling   # both branches read the sampling alike
import logging
_log = logging.getLogger(__name__)


def _maybe_log_topk(logits, step: int) -> None:
    """NBX_DECODE_TOPK=<jsonl>: per-step top-4 logits + top-2 margin.

    The measuring tool for the greedy first-token flip class: at every
    cross-engine token divergence, the top-2 margin says near-tie
    (legitimate rank flip within numeric drift) vs large-margin flip
    (a real bug). Default-off diagnostic, NBX_DECODE_PROGRESS class;
    buffer-immune append per step. Mirrored in the triton vlm flow so
    engine records pair by (step) on identical inputs.
    """
    path = os.environ.get("NBX_DECODE_TOPK")
    if not path:
        return
    import json as _json
    _l = logits.reshape(-1).float()
    _top = torch.topk(_l, 4)
    vals = [float(x) for x in _top.values]
    rec = {"engine": "torch", "step": int(step),
           "ids": [int(i) for i in _top.indices],
           "vals": [round(v, 6) for v in vals],
           "margin12": round(vals[0] - vals[1], 6)}
    with open(path, "a", encoding="utf-8") as f:
        _json.dump(rec, f)
        f.write("\n")


def _joined_tap(rows, cat):
    """The kept tap rows, concatenated; refuses when no forward exposed one."""
    if not rows:
        raise RuntimeError(
            "ZERO FALLBACK: the LM graph exposes no hidden_tap "
            "output - rebuild the container with the speech contract (R15 "
            "registry-driven tap).")
    return rows.joined(cat)


def _keep_forward_rows(rows, resolved, output, was_whole) -> None:
    """Keep this forward's hidden rows for the speech leg, when the request asks for speech."""
    if requests_speech(resolved.get("global.mode")):
        rows.keep(output, was_whole)


class _ContextEmbedsBuffer:
    """Pre-allocated `[B, init_len + max_tokens, D]` buffer eliminating O(S^2) cat copies in decode.

    The torch twin of the triton flow's buffer: the context is written once into a buffer sized by the
    decode bound, each new token embed lands in its slice, and the LM reads a narrow view; the bytes it
    reads are the bytes a cat of the whole context would have built.
    """

    def __init__(self, initial: torch.Tensor, max_tokens: int) -> None:
        if int(max_tokens) < 0:
            raise ValueError(f"_ContextEmbedsBuffer max_tokens must be non-negative, got {max_tokens}")
        b, init_len, d = int(initial.shape[0]), int(initial.shape[1]), int(initial.shape[2])
        self._len = init_len
        self._cap = init_len + int(max_tokens)
        self._buf = torch.zeros(
            (b, self._cap, d), dtype=initial.dtype, device=initial.device
        )
        if init_len > 0:
            self._buf[:, :init_len, :] = initial

    @property
    def seq_len(self) -> int:
        return self._len

    def view(self) -> torch.Tensor:
        return self._buf.narrow(1, 0, self._len)

    def last(self) -> torch.Tensor:
        return self._buf.narrow(1, self._len - 1, 1)

    def append(self, token_embed: torch.Tensor) -> None:
        step = int(token_embed.shape[1])
        if self._len + step > self._cap:
            raise ValueError(
                f"_ContextEmbedsBuffer capacity {self._cap} exceeded by append of {step} at len {self._len}"
            )
        self._buf.narrow(1, self._len, step).copy_(token_embed)
        self._len += step


@register_flow("vlm")
class VLMEngine(StatesThePrefilledIds, VLMSteps, TorchComponentFlowHandler):
    """Vision-conditioned LLM: encode image → merge embeds → decode text.

    topology.flow.vlm:
        input:  {preprocessing, image_variable, grid_variable, prompt_variable}
        output: {variable}
        vision_component / lm_component / head_component
        image_token_id / image_start_token_id / image_end_token_id
        mrope_section / spatial_merge_size
        stages: [{component, execution: forward},
                 {component, execution: autoregressive, logits_source}]
    """

    # ─── main ────────────────────────────────────────────────────────────

    def _dispatch_alt_vlm_contract(self, vlm: Dict[str, Any], vision_name, lm_name):
        _vis_exec = self.ctx.executors.get(vision_name) if vision_name else None
        _vis_tensors = (getattr(_vis_exec, "_dag", None) or {}).get("tensors", {})
        if "input::all_pixel_values" in _vis_tensors:
            return self._execute_staged_splice(vlm), _vis_tensors
        _lm_exec0 = self.ctx.executors.get(lm_name) if lm_name else None
        _lm_tensors = (getattr(_lm_exec0, "_dag", None) or {}).get("tensors", {})
        if "input::image_pos_masks" in _lm_tensors:
            return self._execute_mrope_masked_splice(vlm), _vis_tensors
        if "input::pixel_position_ids" in _vis_tensors or "input::per_layer_inputs" in _lm_tensors:
            return self._execute_patch_pos_ple_vlm(vlm, _vis_tensors, _lm_tensors), _vis_tensors
        return None, _vis_tensors

    def execute(self) -> Dict[str, Any]:
        flow = self.ctx.pkg.topology.get("flow", {})
        vlm = flow.get("vlm", {})
        if not vlm:
            raise RuntimeError("ZERO FALLBACK: vlm flow requires topology.flow.vlm.")
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved

        vision_name = vlm.get("vision_component")
        lm_name = vlm.get("lm_component")
        head_name = vlm.get("head_component")

        # ── Staged-splice contract detection (data-driven from the DAG) ──
        # A MiniCPM-o-class vision graph declares the packed NaViT inputs
        # (input::all_pixel_values + patch_attention_mask + tgt_sizes) and
        # chains into a projection component (perceiver resampler); its LM
        # graph splices modality embeds IN-GRAPH via bool-mask
        # masked_scatter. The omni contract (vision graph fed
        # hidden_states + grid_thw) keeps the legacy path below
        # bit-for-bit - its graphs never declare all_pixel_values.
        alt, _vis_tensors = self._dispatch_alt_vlm_contract(vlm, vision_name, lm_name)
        if alt is not None:
            return alt

        _fs = is_fixed_square_vlm(vlm)
        image_token_id = vlm.get("image_token_id")
        merge = vlm.get("spatial_merge_size")
        if not vision_name or not lm_name or image_token_id is None or (not merge and not _fs):
            raise RuntimeError(
                "ZERO FALLBACK: topology.flow.vlm must declare vision_component, "
                "lm_component, image_token_id and spatial_merge_size.")

        dtype = self._get_compute_dtype()
        device = self.ctx.primary_device

        # ── Step 1: request modality (image XOR audio, plus text) ──
        in_cfg = vlm.get("input", {})
        pixel_values = resolved.get(in_cfg.get("image_variable", "global.pixel_values"))
        grid_thw = resolved.get(in_cfg.get("grid_variable", "global.image_grid_thw"))
        pixel_values_videos = resolved.get("global.pixel_values_videos")
        video_grid_thw = resolved.get("global.video_grid_thw")
        video_spg = resolved.get("global.video_second_per_grid")
        audio_path = resolved.get("global.audio_path")
        audio_name = vlm.get("audio_component")
        prompt = resolved.get(in_cfg.get("prompt_variable", "global.prompt"))
        if not prompt:
            raise RuntimeError("ZERO FALLBACK: vlm flow requires a text prompt.")
        has_image = pixel_values is not None
        has_video = pixel_values_videos is not None
        _le = validate_visual_inputs(vlm, resolved, has_image, has_video, grid_thw, video_grid_thw)
        has_visual = has_image or has_video
        # Text-only→speech form (deepstack class): a --mode audio
        # request on a build declaring the generative-speech contract
        # needs NO modality INPUT - the LM runs the empty-stub
        # deepstack form (all-False mask + zero-length embeds, exactly
        # the audio-request stubs below) and the speech leg consumes
        # the generated ids + hidden tap as usual. The splice class has
        # carried its inert-stub text form since v3; this closes the
        # same gap for deepstack (2026-08-08 finding: text-only
        # prompt→speech had NO path - vlm refused the missing modality
        # while the AR flow has no speech leg).
        # The same form serves a plain text request (the LM alone over
        # the chat-templated prompt): shared_steps.VLMSteps.
        text_only = self._text_only_request(has_visual, audio_path)
        if not has_visual and not text_only and not audio_name:
            raise RuntimeError(
                "ZERO FALLBACK: this build declares no audio_component - "
                "audio understanding needs a container built with the audio "
                "tower.")

        # ── DeepStack detection (data-driven from the LM graph spec) ──
        # A Qwen3-VL/omni-lineage LM graph declares visual_pos_masks +
        # deepstack_visual_embeds.N as inputs: the vision encoder's
        # multi-scale features are injected into the first N decoder
        # layers via bool-mask indexing. Read the DAG input spec - no
        # family/model branch (R15); GLM-class graphs (no such inputs)
        # keep the legacy path bit-for-bit.
        lm_exec = self.ctx.executors.get(lm_name)
        _dag_tensors = (getattr(lm_exec, "_dag", None) or {}).get("tensors", {})
        has_deepstack = "input::visual_pos_masks" in _dag_tensors
        ds_input_names = sorted(
            (tid[len("input::"):] for tid in _dag_tensors
             if tid.startswith("input::deepstack_visual_embeds.")),
            key=lambda n: int(n.rsplit(".", 1)[1]))
        if has_deepstack and not ds_input_names:
            raise RuntimeError(
                "ZERO FALLBACK: LM graph declares visual_pos_masks but no "
                "deepstack_visual_embeds.N inputs - inconsistent container graph.")

        deepstack_embeds: List[torch.Tensor] = []
        if text_only:
            # ── Step 2 (text-only→speech): no modality tower runs. The
            # LM sees the plain chat-templated prompt; the deepstack
            # injection rides the empty-stub form built in the decode
            # loop below (all-False mask + zero-length embeds - the
            # exact audio-request stubs). ──
            _log.debug("   [vlm] text-only\u2192speech form engaged - "
                       "no modality input; deepstack rides the empty stubs")
            n_modal = 0
            modal_embeds = None
            span_token_id = None
            span_content_type = None
        elif has_image and _le:
            _ops = (self._ensure_weights_loaded, self._execute_component, self._get_component_output, self._unload_component_weights)
            modal_embeds, n_modal, (t, h, w) = run_longest_edge_vision(self.ctx, _ops, vlm, vision_name, _vis_tensors, pixel_values, resolved.get("global.image_sizes"), device, dtype, merge)
            span_token_id, span_content_type = image_token_id, "image"
        elif has_image and _fs:
            _ops = (self._ensure_weights_loaded, self._execute_component, self._get_component_output, self._unload_component_weights)
            modal_embeds, n_modal, (t, h, w) = run_fixed_square_vision(self.ctx, _ops, vlm, vision_name, _vis_tensors, pixel_values, device, dtype)
            span_token_id, span_content_type = image_token_id, "image"
        elif has_visual:
            # ── Step 2 (visual): vision encoder forward - the video path
            # rides the SAME tower with its own patch stream and grid
            # (temporal dim > 1); only the placeholder token and the
            # M-RoPE temporal scale differ downstream. ──
            vis_pixels = pixel_values if has_image else pixel_values_videos
            vis_grid = grid_thw if has_image else video_grid_thw
            _log.debug(f"   [{vision_name}] Running vision forward...")
            start = time.perf_counter()
            self._ensure_weights_loaded(vision_name)
            resolved[f"{vision_name}.hidden_states"] = vis_pixels.to(device=device, dtype=dtype)
            resolved["global.hidden_states"] = resolved[f"{vision_name}.hidden_states"]
            resolved[f"{vision_name}.grid_thw"] = vis_grid.to(device=device)
            resolved["global.grid_thw"] = resolved[f"{vision_name}.grid_thw"]
            self._execute_component(vision_name, "forward", None)
            modal_embeds = self._get_component_output(vision_name)
            if modal_embeds is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: vision component '{vision_name}' produced no output.")
            if modal_embeds.dim() == 2:
                modal_embeds = modal_embeds.unsqueeze(0)        # [1, n_merged, H]
            modal_embeds = modal_embeds.to(dtype=dtype)
            n_modal = modal_embeds.shape[1]
            if has_deepstack:
                # The builder names the vision tuple's flattened extras
                # output_1..N ((hidden, [deepstack x3]) return); each is
                # [n_modal, H_text], row-aligned with the merged hidden.
                for k in range(1, len(ds_input_names) + 1):
                    t_ds = resolved.get(f"{vision_name}.output_{k}")
                    if t_ds is None:
                        raise RuntimeError(
                            f"ZERO FALLBACK: LM graph declares "
                            f"{len(ds_input_names)} deepstack inputs but vision "
                            f"component '{vision_name}' produced no output_{k}.")
                    deepstack_embeds.append(t_ds.to(device=device, dtype=dtype))
            elapsed = (time.perf_counter() - start) * 1000
            _log.debug("%s", f"   [{vision_name}] {n_modal} vision tokens in {elapsed:.0f}ms"
                             + (f" (+{len(deepstack_embeds)} deepstack levels)"
                                if deepstack_embeds else ""))
            if not self.ctx.persistent_mode:
                self._unload_component_weights(vision_name)
                release_flow_memory(self.ctx.primary_device)

            # merged-token sanity: placeholder count must equal t*h*w/merge²
            t, h, w = (int(x) for x in vis_grid.reshape(-1)[:3])
            expected = image_positions([(t, h, w)], merge)
            if n_modal != expected and not has_deepstack:
                # Vision towers returning BaseModelOutputWithPooling(last_hidden_state, pooler_output)
                # emit unmerged patch tokens on output_0 and merged LM-dim tokens on output_1.
                alt = resolved.get(f"{vision_name}.output_1")
                if alt is not None and hasattr(alt, "dim") and alt.dim() in (2, 3):
                    alt_n = alt.shape[0] if alt.dim() == 2 else alt.shape[1]
                    if alt_n == expected:
                        modal_embeds = (alt.unsqueeze(0) if alt.dim() == 2 else alt).to(dtype=dtype)
                        n_modal = modal_embeds.shape[1]
            if n_modal != expected:
                raise RuntimeError(
                    f"ZERO FALLBACK: vision output has {n_modal} tokens but "
                    f"grid {t}x{h}x{w} / merge {merge} expects {expected}.")
            if has_image:
                span_token_id = image_token_id
                span_content_type = "image"
            else:
                span_token_id = vlm.get("video_token_id")
                if span_token_id is None:
                    raise RuntimeError(
                        "ZERO FALLBACK: topology.flow.vlm carries no "
                        "video_token_id - video understanding needs it.")
                span_content_type = "video"
        else:
            # ── Step 2 (audio): mel features → audio tower forward ──
            _log.debug(f"   [{audio_name}] Running audio forward...")
            start = time.perf_counter()
            self._ensure_weights_loaded(audio_name)
            aud_exec = self.ctx.executors.get(audio_name)
            _aud_spec = (getattr(aud_exec, "_dag", None) or {}).get(
                "tensors", {}).get("input::input_features", {})
            _in_shape = _aud_spec.get("shape")
            _ap = vlm.get("audio_preprocessing") or {}
            # Registry naming → runtime DSP naming (the flow.audio
            # precedent's map, e.g. whisper_mel → mel_spectrogram).
            _ptype = {"whisper_mel": "mel_spectrogram"}.get(
                _ap.get("type", "whisper_mel"), _ap.get("type"))
            from pathlib import Path as _Path
            from neurobrix.pytorch.core.module.audio.input_processor import (
                AudioInputProcessor,
            )
            feats = AudioInputProcessor.process(
                _ptype, str(audio_path), _Path(self.ctx.pkg.cache_path),
                device, dtype,
                tuple(_in_shape) if _in_shape else None,
                params=_ap)
            while feats.dim() > 2:
                feats = feats.squeeze(0)                       # [mel, L]
            L = int(feats.shape[1])
            # Windowed-stem length arithmetic (the vendor signature's
            # aftercnn contract): W = 2*n_window; each stride-2 conv
            # keeps (x+1)//2 positions, applied three times per chunk.
            lm_cfg_a = self.ctx.pkg.defaults.get("lm_config", {})
            _n_window = lm_cfg_a.get("audio_n_window")
            if _n_window is None:
                raise RuntimeError(
                    "ZERO FALLBACK: audio_n_window missing from lm_config "
                    "- the registry must map it for audio understanding.")
            _W = 2 * int(_n_window)

            def _aftercnn(x: int) -> int:
                return (((x + 1) // 2 + 1) // 2 + 1) // 2

            _nc = (L + _W - 1) // _W
            _tail = L - (_nc - 1) * _W
            n_modal = _aftercnn(_W) * (_nc - 1) + _aftercnn(_tail)
            resolved[f"{audio_name}.input_features"] = feats
            resolved["global.input_features"] = feats
            _flens = torch.tensor([L], dtype=torch.long, device=device)
            resolved[f"{audio_name}.feature_lens"] = _flens
            resolved["global.feature_lens"] = _flens
            _alens = torch.tensor([n_modal], dtype=torch.long, device=device)
            resolved[f"{audio_name}.aftercnn_lens"] = _alens
            resolved["global.aftercnn_lens"] = _alens
            self._execute_component(audio_name, "forward", None)
            modal_embeds = self._get_component_output(audio_name)
            if modal_embeds is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: audio component '{audio_name}' produced no output.")
            if modal_embeds.dim() == 2:
                modal_embeds = modal_embeds.unsqueeze(0)        # [1, S, H]
            modal_embeds = modal_embeds.to(dtype=dtype)
            if modal_embeds.shape[1] != n_modal:
                raise RuntimeError(
                    f"ZERO FALLBACK: audio output has {modal_embeds.shape[1]} "
                    f"tokens but aftercnn({L}) expects {n_modal}.")
            elapsed = (time.perf_counter() - start) * 1000
            _log.debug(f"   [{audio_name}] {n_modal} audio tokens "
                       f"(L={L} mel frames) in {elapsed:.0f}ms")
            if not self.ctx.persistent_mode:
                self._unload_component_weights(audio_name)
                release_flow_memory(self.ctx.primary_device)
            span_token_id = vlm.get("audio_token_id")
            if span_token_id is None:
                raise RuntimeError(
                    "ZERO FALLBACK: topology.flow.vlm carries no "
                    "audio_token_id - audio understanding needs it.")
            span_content_type = "audio"

        # ── Step 3: tokenize prompt around the modality span ──
        if text_only:
            prefix_ids = self._tokenize_text_only(str(prompt))
            suffix_ids = []
        else:
            prefix_ids, suffix_ids = self._tokenize_around_span(
                str(prompt), span_token_id, span_content_type)

        # ── Step 4: LM decode with merged embeds + mrope positions ──
        from neurobrix.core.runtime.decode_bound import decode_bound
        # CLI overrides first (mirror of the AR flow's _CLI_OVERRIDES):
        # the request's --max-tokens/--temperature land in the resolver as
        # global.* variables; pkg.defaults holds only the build defaults.
        max_tokens = decode_bound(
            int(resolved["global.max_tokens"])
            if resolved.get("global.max_tokens") is not None
            else defaults.get("max_tokens"))
        if max_tokens is None:
            raise RuntimeError("ZERO FALLBACK: max_tokens missing from defaults.json.")
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > family file - core/module/sampling_contract.resolve_sampling).
        from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler, sample_next_id
        from neurobrix.core.module.sampling_contract import sampler_config
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "vlm (compiled)"))
        eos_token_id = defaults.get("eos_token_id") if defaults.get("eos_token_id") is not None else (defaults.get("special_token_ids") or {}).get("eos")
        if eos_token_id is None:
            raise RuntimeError("ZERO FALLBACK: eos_token_id missing from defaults.json.")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple))
                      else [eos_token_id])

        # Sampling-parameter contract: the sampler implements temperature, top-k, top-p and the repetition penalty;
        # anything else configured (min_p) is refused when asked, reported when inherited (core/module/sampling_contract).
        from neurobrix.core.module.sampling_contract import (
            enforce_sampling_support, SAMPLER_IMPLEMENTS)
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support(
            "vlm (compiled)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)

        # Declared-MoE fusion (mirror of the AR flow's setup - the Stage-1
        # wall-5 class: without it only the build-fired experts of a
        # 128-expert MoE run and the logits go near-uniform ⇒ degenerate
        # single-token repetition; proven again on the first vlm-path run).
        lm_cfg = self.ctx.pkg.defaults.get("lm_config", {})
        _n_exp = lm_cfg.get("num_experts")
        if _n_exp is not None and _n_exp > 1 and lm_exec is not None:
            _norm_topk = lm_cfg.get("norm_topk_prob")
            if _norm_topk is None:
                raise RuntimeError(
                    "ZERO FALLBACK: norm_topk_prob missing from lm_config "
                    "for MoE model - add moe.norm_topk_prob to the registry.")
            lm_exec.set_moe_config(norm_topk_prob=_norm_topk)
        # The MoE is declared first: the load reads the graph that runs (an expert-files plan reads the routed
        # experts off the FUSED graph - Qwen3-Omni on unified memory, 2026-10-14).
        self._ensure_weights_loaded(lm_name)
        embed_weight = self._get_embed_weight(lm_name)
        _embed = self._embed_fn(lm_name, embed_weight, device, dtype)

        parts = []
        if prefix_ids:
            parts.append(_embed(prefix_ids))
        if modal_embeds is not None:
            parts.append(modal_embeds.to(device=device))
        if suffix_ids:
            parts.append(_embed(suffix_ids))
        if not parts:
            raise RuntimeError(
                "ZERO FALLBACK: vlm flow assembled an empty context "
                "(no prompt tokens and no modality embeds).")
        context_embeds = torch.cat(parts, dim=1)

        # segment layout for mrope positions: (kind, length,
        # (t, h, w, t_scale) or None). Visual spans get the 3-D grid
        # planes with a temporal scale; audio spans use 1-D text-style
        # positions on all three planes - the vendor get_rope_index's
        # audio-only branch is arange().expand(3, -1).
        # Temporal scale (vendor get_rope_index): omni-lineage configs
        # declare position_id_per_seconds - image t_index scales by it
        # (1 s per grid step), video by second_per_grid × it; legacy
        # mrope configs (no such key) keep the plain +1-per-grid index.
        _t_scale = 1.0
        if has_visual:
            _pids = lm_cfg.get("position_id_per_seconds")
            if _pids is not None:
                _spg = 1.0
                if has_video:
                    if video_spg is None:
                        raise RuntimeError(
                            "ZERO FALLBACK: video request missing "
                            "global.video_second_per_grid.")
                    _spg = float(video_spg.reshape(-1)[0])
                _t_scale = _spg * float(_pids)
        segments: List[Tuple[str, int, Optional[Tuple[int, int, int, float]]]] = []
        if prefix_ids:
            segments.append(("text", len(prefix_ids), None))
        if has_visual and merge is not None:
            segments.append(("visual", n_modal,
                             (t, h // merge, w // merge, _t_scale)))
        elif n_modal:
            segments.append(("text", n_modal, None))
        if suffix_ids:
            segments.append(("text", len(suffix_ids), None))
        # The positions take the form the LM graph declares (rank 2: one
        # index per token over the whole context; rank 3: the M-RoPE planes).
        _pos_rank = self._lm_position_rank(_dag_tensors)
        if _pos_rank == 3:
            base_positions, next_pos = self._build_mrope_positions(segments, device)
        else:
            next_pos = int(context_embeds.shape[1])
            base_positions = torch.arange(next_pos, dtype=torch.long, device=device).view(1, -1)

        logits_source = "lm_head" if (head_name and head_name in self.ctx.executors) \
            else "embed_weight_tied"
        _log.debug(f"   [{lm_name}] Generating (max={max_tokens}, "
                   f"context={context_embeds.shape[1]}, logits={logits_source})...")
        start = time.perf_counter()
        generated_ids: List[int] = []

        img_span_start = len(prefix_ids)
        if has_deepstack and not has_visual:
            # Audio (and any non-visual) requests on a DeepStack graph
            # feed the empty-stub form: all-False mask + zero-length
            # embeds - the injection ops become exact no-ops (the vendor
            # `is None` skip; visual_pos_masks is the IMAGE mask only).
            _h_ds = context_embeds.shape[2]
            deepstack_embeds = [
                torch.zeros(0, _h_ds, dtype=context_embeds.dtype,
                            device=device)
                for _ in ds_input_names]
        from neurobrix.core.flow.decoder_cache import DecodeSteps, KeptRows, open_decoder_cache
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        # The tap rows of every position the LM has run, kept as each forward happens (the speech leg reads
        # the whole context, and a cached step covers one position): the prefill's rows, then one row per
        # cached step, in position order.
        _tap_rows = KeptRows()
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)
        for step in range(max_tokens):
            n_gen = len(generated_ids)
            if n_gen:
                gen_pos = torch.arange(next_pos, next_pos + n_gen, dtype=torch.long, device=device)
                gen_pos = (gen_pos.view(1, 1, -1).expand(3, 1, -1) if _pos_rank == 3
                           else gen_pos.view(1, -1))
                position_ids = torch.cat([base_positions, gen_pos], dim=-1)
            else:
                position_ids = base_positions

            # A cached step hands the LM the one new token at its absolute position; the prefill
            # (and the recompute oracle) the whole context - core/flow/decoder_cache.DecodeSteps.
            feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
            feed_positions = _steps.feed(position_ids, position_ids[..., -1:])
            if _os_vlm.environ.get("NBX_DEBUG") == "1":
                _log.debug(f"[vlm] handing the LM inputs_embeds {tuple(feed_embeds.shape)} "
                           f"position_ids {tuple(feed_positions.shape)} (step {step})")
            resolved["global.inputs_embeds"] = feed_embeds
            resolved["inputs_embeds"] = feed_embeds
            resolved["global.position_ids"] = feed_positions
            resolved["position_ids"] = feed_positions
            if has_deepstack:
                # visual_pos_masks travels in the wrapper's expanded
                # [B, S, H] masked_scatter form (the graph reduces it via
                # [..., 0]). True exactly over the IMAGE span (all-False
                # for audio requests); generated tokens extend the mask
                # with False, so the per-step full re-forward matches
                # vendor semantics (deepstack adds only at visual
                # positions).
                _s = feed_embeds.shape[1]
                _mask2d = torch.zeros(1, _s, dtype=torch.bool, device=device)
                if has_visual and not _steps.one_token:
                    _mask2d[0, img_span_start:img_span_start + n_modal] = True
                # Mask RANK follows the graph's declared input: the omni
                # wrapper takes the expanded [B, S, H] masked_scatter form,
                # the Qwen3-VL-MoE text model indexes with a flat [B, S]
                # mask. Read the contract, never assume it.
                _mask_rank = len(
                    (_dag_tensors.get("input::visual_pos_masks") or {})
                    .get("shape") or [1, 1, 1])
                _mask_in = (_mask2d if _mask_rank == 2
                            else _mask2d.unsqueeze(-1).expand(
                                -1, -1, context_embeds.shape[2]).contiguous())
                resolved["visual_pos_masks"] = _mask_in
                resolved["global.visual_pos_masks"] = _mask_in
                for _i, _t in enumerate(deepstack_embeds):
                    _t = _t[:0] if _steps.one_token else _t   # no visual row lands in a decoded token
                    resolved[f"deepstack_visual_embeds.{_i}"] = _t
                    resolved[f"global.deepstack_visual_embeds.{_i}"] = _t

            _was_whole = not _steps.one_token
            _steps.before_run()
            self._execute_component(lm_name, "forward", None)
            _steps.after_run()
            output = self._get_component_output(lm_name)
            if output is None:
                break
            keep_hidden_tap(_tap_rows, resolved, lm_name, _was_whole)

            logits = self._compute_logits(output, embed_weight, logits_source, head_name)
            _maybe_log_topk(logits, len(generated_ids))
            if step == 0 and os.environ.get("NBX_DEBUG"):
                _l = logits.reshape(-1).float()
                _top = torch.topk(_l, 5)
                _ds_norms = [round(float(t.float().norm()), 3)
                             for t in deepstack_embeds]
                _log.debug(f"   [vlm-diag] context_norm="
                           f"{float(context_embeds.float().norm()):.4f} "
                           f"hidden_norm={float(output.float().norm()):.4f} "
                           f"ds_norms={_ds_norms} "
                           f"pos_head={position_ids[..., :3].tolist()} "
                           f"top5_ids={_top.indices.tolist()} "
                           f"top5_logits={[round(float(x), 3) for x in _top.values]}")
            next_token = sample_next_id(sampler, logits, generated_ids)
            generated_ids.append(next_token)
            # In-process per-token event (same site as the autoregressive
            # generators): feeds the daemon's streaming RPC for real TTFT.
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            _ctx_buf.append(_embed([next_token]).to(device=device))

        elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in {elapsed:.0f}ms")
        resolved["global.generated_token_ids"] = generated_ids

        # ── Generative-speech leg (P-OMNI-GEN §1) ──
        # Activates on the request mode + the container's declared
        # contract (topology.flow.speech) - data only, no model names.
        # Runs BEFORE the LM unload: the leg reads the thinker embed
        # weight and the hidden_tap rows kept from each forward.
        if requests_speech(resolved.get("global.mode")):
            if not self.ctx.pkg.topology.get("flow", {}).get("speech"):
                raise RuntimeError(
                    "ZERO FALLBACK: --mode audio on a build without "
                    "topology.flow.speech (P-OMNI-GEN speech leg).")
            _tap = _joined_tap(_tap_rows, torch.cat)
            from neurobrix.pytorch.core.flow.speech import SpeechLeg
            SpeechLeg(self).run({
                "input_ids": (list(prefix_ids)
                              + ([int(span_token_id)] * int(n_modal)
                                 if n_modal else [])
                              + list(suffix_ids)),
                "generated_ids": generated_ids,
                "context_embeds": _ctx_buf.view(),
                "hidden_tap": _tap,
                "lm_name": lm_name,
            })

        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        # ── Step 5: decode tokens to text ──
        from neurobrix.pytorch.core.flow.audio_utils import postprocess_text_output
        postprocess_text_output(self.ctx)
        out_var = vlm.get("output", {}).get("variable", "global.generated_text")
        if out_var and resolved.get("global.transcription") is not None:
            resolved[out_var] = resolved["global.transcription"]
        return self._resolved_with_the_prefilled_ids(prefix_ids + [span_token_id] * n_modal + suffix_ids)

    # ─── staged-splice contract (MiniCPM-o class) ────────────────────────

    def _run_cfm_speech_leg(self, kept_rows, ids, generated_ids, **extra) -> None:
        """The CFM-class speech leg, when the request asks for speech: refuses a build without the speech contract
        or a condition_type this splice class has no leg for; else conditions the leg on the kept hidden rows."""
        resolved = self.ctx.variable_resolver.resolved
        if not requests_speech(resolved.get("global.mode")):
            return
        _sp_c = self.ctx.pkg.topology.get("flow", {}).get("speech")
        if not _sp_c:
            raise RuntimeError(
                "ZERO FALLBACK: --mode audio on a build without "
                "topology.flow.speech (P-OMNI-GEN speech leg).")
        if str(_sp_c.get("condition_type") or "") != "hidden_text_merge":
            raise RuntimeError(
                "ZERO FALLBACK: this splice class has no leg for "
                f"condition_type={_sp_c.get('condition_type')!r} - "
                "the tap+chatml class rides the M-RoPE branch.")
        if not kept_rows:
            raise RuntimeError(
                "ZERO FALLBACK: no decode forward output to "
                "condition the speech leg on.")
        from neurobrix.pytorch.core.flow.speech_cfm import SpeechCFMLeg
        SpeechCFMLeg(self).run({
            "full_ids": list(ids) + list(generated_ids),
            "lm_hidden": kept_rows.joined(torch.cat),
            **extra,
        })

    def _execute_staged_splice(self, vlm: Dict[str, Any]) -> Dict[str, Any]:
        """Staged VLM contract: vision tower → projection chain, audio
        tower → projection chain, LM with IN-GRAPH bool-mask splice.

        Grounded on the MiniCPM-o-4_5 build (first consumer) - graph
        input contracts read from the built DAGs:
          vpm(all_pixel_values [1,N,588] , patch_attention_mask [1,1,N]
              bool, tgt_sizes [[gh,gw]] int32) → [1, N, 1152]
          resampler(x [1,N,1152], tgt_sizes) → [1, 64, 4096]
          apm(input_features [1,80,L], attention_mask [1,1,S,S] additive
              chunked, S=(L-1)//2+1) → [1, S, 1024]
          audio_projection_layer(audio_features [1,S,1024]) →
              [1, (S-pool)//pool+1, 4096] (avg-pool in-graph)
          llm.model(inputs_embeds [B,S,4096], position_ids [B,S] int64
              (plain 1-D - no M-RoPE), visual_pos_masks /
              audio_pos_masks [B,S,4096] bool expanded,
              vision_hidden_states / audio_hidden_states [n,4096]
              flattened) → hidden → llm.lm_head.

        Placeholder ids (unk runs between image/audio start-end markers)
        come from topology.flow.vlm.preprocessing /
        .audio_preprocessing - ZERO FALLBACK when absent. v1 request
        contract: one modality per request (image XOR audio) plus
        text-only; requests without a modality feed all-False masks +
        one zero source row (masked_scatter consumes zero rows - inert,
        and keeps the graph's n >= 1 symbol constraint).
        """
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved
        dtype = self._get_compute_dtype()
        device = self.ctx.primary_device

        vision_name = vlm.get("vision_component")
        proj_name = vlm.get("vision_projection_component")
        lm_name = vlm.get("lm_component")
        head_name = vlm.get("head_component")
        audio_name = vlm.get("audio_component")
        aproj_name = vlm.get("audio_projection_component")
        pre = vlm.get("preprocessing") or {}
        apre = vlm.get("audio_preprocessing") or {}
        if not lm_name:
            raise RuntimeError(
                "ZERO FALLBACK: staged vlm contract requires lm_component.")

        # Positions discriminator (data-driven, the mandate's gate): the
        # staged builder emits plain [B, S] positions; an M-RoPE LM graph
        # declares rank-3 position_ids and needs its own builder.
        lm_exec = self.ctx.executors.get(lm_name)
        _lm_tensors = (getattr(lm_exec, "_dag", None) or {}).get("tensors", {})
        _pos_rank = len((_lm_tensors.get("input::position_ids", {})
                         .get("shape")) or [])
        if _pos_rank != 2:
            raise RuntimeError(
                "ZERO FALLBACK: staged splice expects plain 1-D positions "
                f"(position_ids rank 2 [B, S]); this LM graph declares rank "
                f"{_pos_rank} - an M-RoPE staged variant needs its own "
                "position builder.")

        in_cfg = vlm.get("input", {})
        prompt = resolved.get(in_cfg.get("prompt_variable", "global.prompt"))
        if not prompt:
            raise RuntimeError(
                "ZERO FALLBACK: vlm flow requires a text prompt.")
        all_pixel_values = resolved.get("global.all_pixel_values")
        patch_mask = resolved.get("global.patch_attention_mask")
        tgt_sizes = resolved.get("global.tgt_sizes")
        audio_path = resolved.get("global.audio_path")
        has_image = all_pixel_values is not None
        has_audio = audio_path is not None
        if has_image and has_audio:
            raise RuntimeError(
                "ZERO FALLBACK: staged vlm v1 accepts one modality per "
                "request - image XOR audio (mixed-modality lands with a "
                "multi-span splice extension).")
        if has_image and (patch_mask is None or tgt_sizes is None):
            raise RuntimeError(
                "ZERO FALLBACK: image request missing patch_attention_mask "
                "/ tgt_sizes - the declared image preprocessing emits all "
                "three vision inputs.")

        # ── Stage 1 (image): vision tower → projection ──
        modal_embeds: Optional[torch.Tensor] = None   # [n_modal, H] flattened
        span_ids: Tuple[Optional[int], Optional[int]] = (None, None)
        span_kind: Optional[str] = None
        if has_image:
            if not proj_name:
                raise RuntimeError(
                    "ZERO FALLBACK: staged vision chain requires "
                    "vision_projection_component in topology.flow.vlm.")
            _log.debug(f"   [{vision_name}] Running vision forward...")
            start = time.perf_counter()
            self._ensure_weights_loaded(vision_name)
            # Write BOTH the component-scoped and the global slots (the
            # topology connections route global.* - omni precedent).
            _apv = all_pixel_values.to(device=device, dtype=dtype)
            _pam = patch_mask.to(device=device)
            _tgt = tgt_sizes.to(device=device)
            resolved[f"{vision_name}.all_pixel_values"] = _apv
            resolved["global.all_pixel_values"] = _apv
            resolved[f"{vision_name}.patch_attention_mask"] = _pam
            resolved["global.patch_attention_mask"] = _pam
            resolved[f"{vision_name}.tgt_sizes"] = _tgt
            resolved["global.tgt_sizes"] = _tgt
            self._execute_component(vision_name, "forward", None)
            vis_hidden = self._get_component_output(vision_name)
            if vis_hidden is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: vision component '{vision_name}' "
                    f"produced no output.")
            if not self.ctx.persistent_mode:
                self._unload_component_weights(vision_name)
                release_flow_memory(self.ctx.primary_device)

            self._ensure_weights_loaded(proj_name)
            resolved[f"{proj_name}.x"] = vis_hidden.to(dtype=dtype)
            resolved["global.x"] = resolved[f"{proj_name}.x"]
            resolved[f"{proj_name}.tgt_sizes"] = \
                resolved[f"{vision_name}.tgt_sizes"]
            self._execute_component(proj_name, "forward", None)
            proj_out = self._get_component_output(proj_name)
            if proj_out is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: projection component '{proj_name}' "
                    f"produced no output.")
            modal_embeds = proj_out.reshape(
                -1, proj_out.shape[-1]).to(device=device, dtype=dtype)
            elapsed = (time.perf_counter() - start) * 1000
            _log.debug(f"   [{vision_name}->{proj_name}] {modal_embeds.shape[0]} "
                       f"vision tokens in {elapsed:.0f}ms")
            if not self.ctx.persistent_mode:
                self._unload_component_weights(proj_name)
                release_flow_memory(self.ctx.primary_device)
            span_ids = (pre.get("image_start_token_id"),
                        pre.get("image_end_token_id"))
            span_kind = "image"

        # ── Stage 1 (audio): mel → audio tower → projection(+pool) ──
        elif has_audio:
            if not audio_name or not aproj_name:
                raise RuntimeError(
                    "ZERO FALLBACK: audio request needs audio_component + "
                    "audio_projection_component in topology.flow.vlm.")
            _log.debug(f"   [{audio_name}] Running audio forward...")
            start = time.perf_counter()
            _ptype = {"whisper_mel": "mel_spectrogram"}.get(
                apre.get("type", "whisper_mel"), apre.get("type"))
            from pathlib import Path as _Path
            from neurobrix.pytorch.core.module.audio.input_processor import (
                AudioInputProcessor,
            )
            feats = AudioInputProcessor.process(
                _ptype, str(audio_path), _Path(self.ctx.pkg.cache_path),
                device, dtype, None, params=apre)
            while feats.dim() > 2:
                feats = feats.squeeze(0)                        # [mel, L]
            L = int(feats.shape[1])
            s_cnn = (L - 1) // 2 + 1        # stride-2 conv stem length
            # Chunked additive encoder mask - the vendor
            # get_audio_embedding contract: the padding mask is all-False
            # at batch 1 (no padding), the chunk mask
            # (subsequent_chunk_mask closed form, full left context:
            # allowed[i, j] = j < ((i // chunk) + 1) * chunk) fills the
            # rest with -inf. chunk = audio_chunk_length seconds of
            # post-stem frames = chunk_len * ((sample_rate/hop_length)//2).
            _lm_cfg_a = defaults.get("lm_config", {})
            chunk_len = _lm_cfg_a.get("audio_chunk_length")
            sr_a = apre.get("sample_rate")
            hop_a = apre.get("hop_length")
            pool_k = _lm_cfg_a.get("audio_pool_step")
            if (chunk_len is None or sr_a is None or hop_a is None
                    or pool_k is None):
                raise RuntimeError(
                    "ZERO FALLBACK: audio chain needs "
                    "lm_config.audio_chunk_length + audio_pool_step and "
                    "audio_preprocessing.sample_rate/hop_length - "
                    "registry-emitted, missing from this build.")
            chunk = int(float(chunk_len) * ((int(sr_a) // int(hop_a)) // 2))
            idx = torch.arange(s_cnn, device=device)
            allowed = (idx.view(1, -1)
                       < ((idx.view(-1, 1) // chunk) + 1) * chunk)
            attn = torch.zeros(1, 1, s_cnn, s_cnn, dtype=dtype, device=device)
            attn = attn.masked_fill(~allowed.view(1, 1, s_cnn, s_cnn),
                                    float("-inf"))
            self._ensure_weights_loaded(audio_name)
            resolved[f"{audio_name}.input_features"] = feats.unsqueeze(0)
            resolved["global.input_features"] = \
                resolved[f"{audio_name}.input_features"]
            resolved[f"{audio_name}.attention_mask"] = attn
            resolved["global.attention_mask"] = attn
            self._execute_component(audio_name, "forward", None)
            aud_hidden = self._get_component_output(audio_name)
            if aud_hidden is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: audio component '{audio_name}' "
                    f"produced no output.")
            if not self.ctx.persistent_mode:
                self._unload_component_weights(audio_name)
                release_flow_memory(self.ctx.primary_device)

            self._ensure_weights_loaded(aproj_name)
            resolved[f"{aproj_name}.audio_features"] = \
                aud_hidden.to(dtype=dtype)
            resolved["global.audio_features"] = \
                resolved[f"{aproj_name}.audio_features"]
            self._execute_component(aproj_name, "forward", None)
            aproj_out = self._get_component_output(aproj_name)
            if aproj_out is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: audio projection component "
                    f"'{aproj_name}' produced no output.")
            n_expected = (s_cnn - int(pool_k)) // int(pool_k) + 1
            if aproj_out.shape[1] != n_expected:
                raise RuntimeError(
                    f"ZERO FALLBACK: audio projection produced "
                    f"{aproj_out.shape[1]} tokens but the pooling "
                    f"arithmetic ((({L}-1)//2+1 - {pool_k})//{pool_k}+1) "
                    f"expects {n_expected}.")
            modal_embeds = aproj_out.reshape(
                -1, aproj_out.shape[-1]).to(device=device, dtype=dtype)
            elapsed = (time.perf_counter() - start) * 1000
            _log.debug(f"   [{audio_name}->{aproj_name}] {modal_embeds.shape[0]} "
                       f"audio tokens (L={L} mel frames) in {elapsed:.0f}ms")
            if not self.ctx.persistent_mode:
                self._unload_component_weights(aproj_name)
                release_flow_memory(self.ctx.primary_device)
            span_ids = (apre.get("audio_start_token_id"),
                        apre.get("audio_end_token_id"))
            span_kind = "audio"

        # ── Stage 2: token ids with the placeholder run ──
        ids, span_lo, span_hi = self._tokenize_with_placeholder_run(
            str(prompt), span_kind, span_ids, pre.get("unk_token_id"),
            0 if modal_embeds is None else int(modal_embeds.shape[0]))

        # ── Stage 3: LM decode (full re-forward, in-graph splice) ──
        from neurobrix.core.runtime.decode_bound import decode_bound
        max_tokens = decode_bound(
            int(resolved["global.max_tokens"])
            if resolved.get("global.max_tokens") is not None
            else defaults.get("max_tokens"))
        if max_tokens is None:
            raise RuntimeError(
                "ZERO FALLBACK: max_tokens missing from defaults.json.")
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > family file - core/module/sampling_contract.resolve_sampling).
        from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler, sample_next_id
        from neurobrix.core.module.sampling_contract import sampler_config
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "vlm (compiled)"))
        eos_token_id = defaults.get("eos_token_id")
        if eos_token_id is None:
            raise RuntimeError(
                "ZERO FALLBACK: eos_token_id missing from defaults.json.")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple))
                      else [eos_token_id])

        # Sampling-parameter contract: the sampler implements temperature, top-k, top-p and the repetition penalty;
        # anything else configured (min_p) is refused when asked, reported when inherited (core/module/sampling_contract).
        from neurobrix.core.module.sampling_contract import (
            enforce_sampling_support, SAMPLER_IMPLEMENTS)
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support(
            "vlm (compiled)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)

        # Declared-MoE fusion mirror (data-driven; no-op on dense builds).
        lm_cfg = defaults.get("lm_config", {})
        _n_exp = lm_cfg.get("num_experts")
        if _n_exp is not None and _n_exp > 1 and lm_exec is not None:
            _norm_topk = lm_cfg.get("norm_topk_prob")
            if _norm_topk is None:
                raise RuntimeError(
                    "ZERO FALLBACK: norm_topk_prob missing from lm_config "
                    "for MoE model - add moe.norm_topk_prob to the registry.")
            lm_exec.set_moe_config(norm_topk_prob=_norm_topk)
        # The MoE is declared first: the load reads the graph that runs (an expert-files plan reads the routed
        # experts off the FUSED graph - Qwen3-Omni on unified memory, 2026-10-14).
        self._ensure_weights_loaded(lm_name)
        embed_weight = self._get_embed_weight(lm_name)
        _embed = self._embed_fn(lm_name, embed_weight, device, dtype)

        # The speech contract's tts template (`core.flow.base.tts_template`): the tts-bos marker ends the assistant
        # prefix on a request for speech or carrying audio, and a text answer to audio ends at the tts-eos marker.
        _tts_tail, _tts_stops = tts_template(self.ctx.pkg.topology.get("flow", {}).get("speech") or {},
                                             resolved.get("global.mode"), span_kind)
        ids = list(ids) + _tts_tail
        eos_ids |= _tts_stops

        # The placeholder rows of the context embedding are overwritten
        # IN-GRAPH by masked_scatter - the vendor embeds the full ids
        # (unk placeholders included) and scatters over them.
        context_embeds = _embed(ids)
        hidden_size = context_embeds.shape[2]
        _zero_stub = torch.zeros(1, hidden_size, dtype=dtype, device=device)
        vis_src = modal_embeds if span_kind == "image" else _zero_stub
        aud_src = modal_embeds if span_kind == "audio" else _zero_stub

        logits_source = ("lm_head"
                         if (head_name and head_name in self.ctx.executors)
                         else "embed_weight_tied")
        _log.debug(f"   [{lm_name}] Generating (max={max_tokens}, "
                   f"context={context_embeds.shape[1]}, logits={logits_source})...")
        start = time.perf_counter()
        generated_ids: List[int] = []
        from neurobrix.core.flow.decoder_cache import DecodeSteps, KeptRows, open_decoder_cache
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        # The hidden rows of every position the LM has run, kept as each forward happens (the speech leg
        # reads the whole tts span, and a cached step covers one position): the prefill's rows, then one
        # row per cached step, in position order.
        _kept_rows = KeptRows()
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)
        for step in range(max_tokens):
            S = _ctx_buf.seq_len
            # A cached step hands the LM the one new token at its absolute position S - 1, no
            # modal span in it; the prefill (and the recompute oracle) the whole context.
            feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
            _s = feed_embeds.shape[1]
            vis_mask = torch.zeros(1, _s, hidden_size, dtype=torch.bool,
                                   device=device)
            aud_mask = torch.zeros(1, _s, hidden_size, dtype=torch.bool,
                                   device=device)
            if not _steps.one_token:
                if span_kind == "image":
                    vis_mask[0, span_lo:span_hi, :] = True
                elif span_kind == "audio":
                    aud_mask[0, span_lo:span_hi, :] = True
            position_ids = torch.arange(
                S - _s, S, dtype=torch.long, device=device).view(1, -1)
            for _key, _value in (
                    ("inputs_embeds", feed_embeds),
                    ("position_ids", position_ids),
                    ("visual_pos_masks", vis_mask),
                    ("audio_pos_masks", aud_mask),
                    ("vision_hidden_states", vis_src),
                    ("audio_hidden_states", aud_src)):
                resolved[_key] = _value
                resolved[f"global.{_key}"] = _value

            _was_whole = not _steps.one_token
            _steps.before_run()
            self._execute_component(lm_name, "forward", None)
            _steps.after_run()
            output = self._get_component_output(lm_name)
            if output is None:
                break
            _keep_forward_rows(_kept_rows, resolved, output, _was_whole)
            logits = self._compute_logits(output, embed_weight,
                                          logits_source, head_name)
            _maybe_log_topk(logits, len(generated_ids))
            next_token = sample_next_id(sampler, logits, generated_ids)
            generated_ids.append(next_token)
            # In-process per-token event (same site as the autoregressive
            # generators): feeds the daemon's streaming RPC for real TTFT.
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            _ctx_buf.append(_embed([next_token]))

        elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens "
                   f"in {elapsed:.0f}ms")
        resolved["global.generated_token_ids"] = generated_ids

        # ── Generative-speech leg, CFM class (P-OMNI-GEN model 3/3) ──
        # Activates on the request mode + the container's declared
        # contract; the condition_type key dispatches the leg VARIANT
        # (hidden_text_merge = additive last-hidden merge + token2wav
        # CFM) - data only, no model names. `_kept_rows` are the
        # hidden rows kept from each forward (prefill + one per cached
        # step), concatenated to [1, S, H]: causal ⇒ row p equals
        # the vendor's per-step hidden for the token at p.
        self._run_cfm_speech_leg(_kept_rows, ids, generated_ids, device=device, dtype=dtype)

        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        from neurobrix.pytorch.core.flow.audio_utils import postprocess_text_output
        postprocess_text_output(self.ctx)
        out_var = vlm.get("output", {}).get("variable",
                                            "global.generated_text")
        if out_var and resolved.get("global.transcription") is not None:
            resolved[out_var] = resolved["global.transcription"]
        return self._resolved_with_the_prefilled_ids(ids)

    def _tokenize_with_placeholder_run(
            self, prompt: str, span_kind: Optional[str],
            span_ids: Tuple[Optional[int], Optional[int]],
            unk_id: Optional[int], n_modal: int
    ) -> Tuple[List[int], int, int]:
        """Build the id sequence carrying the vendor placeholder run.

        Vendor (_convert_omni_to_inputs): the modality marker inside the
        user content is replaced by start + unk*n + end BEFORE encoding;
        the splice bound is (start_idx + 1, end_idx). Runtime mirror:
        the placeholder STRING is rebuilt from the topology's token ids
        via single-id decode (added tokens round-trip exactly), placed
        modality-first + "\\n" + prompt (the vendor chat() content
        join), then chat-templated and encoded in one pass. The vendor
        default adds an <image_id>N</image_id> text prefix
        (use_image_id); the registry emits no image_id token ids, so
        this flow runs the vendor's use_image_id=False mode.

        Returns (ids, span_lo, span_hi) with [span_lo, span_hi) covering
        the unk run; (ids, 0, 0) for text-only requests."""
        tokenizer = self._get_tokenizer()
        if span_kind is None:
            content = prompt
        else:
            if unk_id is None or span_ids[0] is None or span_ids[1] is None:
                raise RuntimeError(
                    "ZERO FALLBACK: staged splice needs unk_token_id + "
                    f"{span_kind} start/end token ids in the topology "
                    "preprocessing blocks (registry-emitted).")
            if n_modal <= 0:
                raise RuntimeError(
                    f"ZERO FALLBACK: {span_kind} chain produced no tokens.")
            # skip_special_tokens=False is MANDATORY: the engine-internal
            # tokenizer runner (HFTokenizer/sp_tokenizer) defaults to
            # skipping special ids on decode - the placeholder markers ARE
            # special ids and would decode to "" (proven on the first
            # audio probe: '0 unk positions, expected 95').
            s_start = tokenizer.decode([int(span_ids[0])],
                                       skip_special_tokens=False)
            s_unk = tokenizer.decode([int(unk_id)],
                                     skip_special_tokens=False)
            s_end = tokenizer.decode([int(span_ids[1])],
                                     skip_special_tokens=False)
            content = s_start + s_unk * n_modal + s_end + "\n" + prompt
        messages = [{"role": "user", "content": content}]
        from neurobrix.core.module.tokenizer.chat_template import vlm_thinking_template_kwargs
        _tk = vlm_thinking_template_kwargs(self.ctx, tokenizer)
        try:
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, **_tk)
        except Exception as e:
            raise RuntimeError(
                "ZERO FALLBACK: the embedded tokenizer could not apply its "
                "chat template - the staged vlm flow requires a text chat "
                "template.") from e
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        ids = list(ids[0] if ids and isinstance(ids[0], (list, tuple))
                   else ids)
        if span_kind is None:
            return ids, 0, 0
        positions = [i for i, tid in enumerate(ids) if tid == int(unk_id)]
        first, last = (positions[0], positions[-1]) if positions else (0, -1)
        if (len(positions) != n_modal
                or positions != list(range(first, last + 1))):
            raise RuntimeError(
                "ZERO FALLBACK: placeholder run not recovered after "
                f"templating ({len(positions)} unk positions, expected a "
                f"contiguous run of {n_modal}) - the embedded tokenizer "
                "did not round-trip the placeholder tokens.")
        return ids, first, last + 1

    # ─── M-RoPE masked-splice contract (bailingmm class) ────────────────

    def _execute_mrope_masked_splice(self, vlm: Dict[str, Any]) -> Dict[str, Any]:
        """Third staged contract: two projection chains, TWO in-graph
        modality mask/embed pairs, 3-D M-RoPE positions.

        Grounded on the Ming-Lite-Omni-1.5 build (first consumer) - the
        built DAG contracts, quoted from the graphs:

          vision(hidden_states [n_patch, C*Tp*P*P], grid_thw [1, 3])
              -> [t*(h/2)*(w/2), vision_out_hidden]
          linear_proj(image_embeds [n, vision_out_hidden])
              -> [n, H]                     (in-graph F.normalize)
          audio(x [1, T_mel, n_mels])
              -> [1, (T_mel-1)//2+1, d_audio]
          linear_proj_audio(audio_feats [1, L1, d_audio])
              -> [1, (L1-1)//2+1, H]        (ds conv k3 s2 + in-graph
                                             F.normalize)
          model.model(inputs_embeds [B, S, H],
                      position_ids [3, B, S] int64,
                      image_pos_masks / audio_pos_masks [B, S, H] bool,
                      image_embeds / audio_embeds [n, H])
              -> hidden -> lm_head

        The LM graph's first two ops are
        `masked_scatter(inputs_embeds, image_pos_masks, image_embeds)`
        then the same for audio, and `select(mask, dim=2, index=0)`
        rebuilds the [B, S] router masks that gate the per-modality MoE
        gates - so the expanded [B, S, H] mask form is the contract, not
        a convenience. Absent modalities feed an all-False mask plus ONE
        zero source row (masked_scatter consumes zero rows - inert, and
        it keeps the graph's n >= 1 symbol constraint), exactly the
        deepstack/staged stub pattern.

        Positions follow the vendor get_rope_index: text runs advance the
        three planes together from the running offset, a visual run gets
        the t/h/w meshgrid of the llm grid (h, w divided by
        spatial_merge_size, no temporal scaling - the vendor calls
        get_rope_index without second_per_grid_ts), audio runs are
        text-like on all three planes, and every run starts at
        max(previous) + 1. The [16, 24, 24] section split is applied
        IN-GRAPH by the built rotary; the flow only supplies positions.

        ZERO FALLBACK: every id, token count and template comes from the
        topology / the request; a missing one raises by name.
        """
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved
        dtype = self._get_compute_dtype()
        device = self.ctx.primary_device

        vision_name = vlm.get("vision_component")
        vproj_name = vlm.get("vision_projection_component")
        audio_name = vlm.get("audio_component")
        aproj_name = vlm.get("audio_projection_component")
        lm_name = vlm.get("lm_component")
        head_name = vlm.get("head_component")
        pre = vlm.get("preprocessing") or {}
        apre = vlm.get("audio_preprocessing") or {}
        merge = vlm.get("spatial_merge_size")
        if not lm_name or not merge:
            raise RuntimeError(
                "ZERO FALLBACK: the M-RoPE masked-splice contract requires "
                "topology.flow.vlm.lm_component and spatial_merge_size.")

        lm_exec = self.ctx.executors.get(lm_name)
        lm_tensors = (getattr(lm_exec, "_dag", None) or {}).get("tensors", {})
        _missing = [n for n in ("inputs_embeds", "position_ids",
                                "image_pos_masks", "image_embeds",
                                "audio_pos_masks", "audio_embeds")
                    if f"input::{n}" not in lm_tensors]
        if _missing:
            raise RuntimeError(
                "ZERO FALLBACK: the M-RoPE masked-splice LM graph must "
                f"declare all six splice inputs - missing {_missing}.")
        _pos_rank = len((lm_tensors["input::position_ids"].get("shape")) or [])
        if _pos_rank != 3:
            raise RuntimeError(
                "ZERO FALLBACK: this contract expects M-RoPE positions "
                f"(position_ids rank 3 [3, B, S]); the graph declares rank "
                f"{_pos_rank}.")

        in_cfg = vlm.get("input", {})
        prompt = resolved.get(in_cfg.get("prompt_variable", "global.prompt"))
        if not prompt:
            raise RuntimeError("ZERO FALLBACK: vlm flow requires a text prompt.")
        pixel_values = resolved.get(
            in_cfg.get("image_variable", "global.pixel_values"))
        grid_thw = resolved.get(
            in_cfg.get("grid_variable", "global.image_grid_thw"))
        pixel_values_videos = resolved.get("global.pixel_values_videos")
        video_grid_thw = resolved.get("global.video_grid_thw")
        audio_path = resolved.get("global.audio_path")
        has_image = pixel_values is not None
        has_video = pixel_values_videos is not None
        has_audio = audio_path is not None
        if has_image and has_video:
            raise RuntimeError(
                "ZERO FALLBACK: one visual modality per request - provide "
                "--input-image or --input-video, not both.")
        if has_image and grid_thw is None:
            raise RuntimeError(
                "ZERO FALLBACK: image request missing the grid input "
                f"({in_cfg.get('grid_variable')}).")
        if has_video and video_grid_thw is None:
            raise RuntimeError(
                "ZERO FALLBACK: video request missing the grid input "
                "(global.video_grid_thw).")
        has_visual = has_image or has_video

        img_embeds: Optional[torch.Tensor] = None      # [n_img, H]
        aud_embeds: Optional[torch.Tensor] = None      # [n_aud, H]
        vis_grid_llm: Optional[Tuple[int, int, int]] = None

        # ── Stage 1 (visual): vision tower → projection ──
        if has_visual:
            if not vision_name or not vproj_name:
                raise RuntimeError(
                    "ZERO FALLBACK: the visual chain needs vision_component "
                    "+ vision_projection_component in topology.flow.vlm.")
            vis_pixels = pixel_values if has_image else pixel_values_videos
            vis_grid = grid_thw if has_image else video_grid_thw
            _log.debug(f"   [{vision_name}] Running vision forward...")
            start = time.perf_counter()
            self._ensure_weights_loaded(vision_name)
            _px = vis_pixels.to(device=device, dtype=dtype)
            _gr = vis_grid.to(device=device)
            resolved[f"{vision_name}.hidden_states"] = _px
            resolved["global.hidden_states"] = _px
            resolved[f"{vision_name}.grid_thw"] = _gr
            resolved["global.grid_thw"] = _gr
            self._execute_component(vision_name, "forward", None)
            vis_out = self._get_component_output(vision_name)
            if vis_out is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: vision component '{vision_name}' "
                    f"produced no output.")
            if not self.ctx.persistent_mode:
                self._unload_component_weights(vision_name)
                release_flow_memory(self.ctx.primary_device)

            self._ensure_weights_loaded(vproj_name)
            # NOTE: `global.image_embeds` is the topology's connection
            # source for BOTH the projection input (raw tower output) and
            # the LM input (projected rows). The slot carries the tower
            # output here and is rewritten with the projected rows before
            # every LM forward below.
            _vin = vis_out.reshape(-1, vis_out.shape[-1]).to(dtype=dtype)
            resolved[f"{vproj_name}.image_embeds"] = _vin
            resolved["global.image_embeds"] = _vin
            self._execute_component(vproj_name, "forward", None)
            proj_out = self._get_component_output(vproj_name)
            if proj_out is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: vision projection component "
                    f"'{vproj_name}' produced no output.")
            img_embeds = proj_out.reshape(
                -1, proj_out.shape[-1]).to(device=device, dtype=dtype)
            t, h, w = (int(x) for x in vis_grid.reshape(-1)[:3])
            vis_grid_llm = (t, h // merge, w // merge)
            expected = image_positions([(t, h, w)], merge)
            if int(img_embeds.shape[0]) != expected:
                raise RuntimeError(
                    f"ZERO FALLBACK: the visual chain produced "
                    f"{int(img_embeds.shape[0])} tokens but grid {t}x{h}x{w} "
                    f"/ merge {merge} expects {expected}.")
            _log.debug(f"   [{vision_name}->{vproj_name}] {expected} vision "
                       f"tokens in {(time.perf_counter() - start) * 1000:.0f}ms")
            if not self.ctx.persistent_mode:
                self._unload_component_weights(vproj_name)
                release_flow_memory(self.ctx.primary_device)

        # ── Stage 1 (audio): mel → audio tower → projection ──
        if has_audio:
            if not audio_name or not aproj_name:
                raise RuntimeError(
                    "ZERO FALLBACK: audio request needs audio_component + "
                    "audio_projection_component in topology.flow.vlm.")
            _log.debug(f"   [{audio_name}] Running audio forward...")
            start = time.perf_counter()
            _ptype = {"whisper_mel": "mel_spectrogram"}.get(
                apre.get("type", "whisper_mel"), apre.get("type"))
            from pathlib import Path as _Path
            from neurobrix.pytorch.core.module.audio.input_processor import (
                AudioInputProcessor,
            )
            feats = AudioInputProcessor.process(
                _ptype, str(audio_path), _Path(self.ctx.pkg.cache_path),
                device, dtype, None, params=apre)
            while feats.dim() > 2:
                feats = feats.squeeze(0)                        # [n_mels, L]
            L = int(feats.shape[1])
            # Vendor encode_audio_segments length arithmetic, verbatim:
            # whisper stem conv (k3 s2 p1) then the projection ds conv
            # (kernel/stride declared by the registry-emitted lm_config).
            _lm_cfg_a = defaults.get("lm_config", {})
            _k = _lm_cfg_a.get("audio_ds_kernel_size")
            _s = _lm_cfg_a.get("audio_ds_stride")
            if _k is None or _s is None:
                raise RuntimeError(
                    "ZERO FALLBACK: audio_ds_kernel_size / audio_ds_stride "
                    "missing from lm_config - the registry must map them "
                    "for audio understanding.")
            _l1 = (L - 1) // 2 + 1
            _l2 = (_l1 - int(_k) + 2 * (int(_k) // 2)) // int(_s) + 1
            self._ensure_weights_loaded(audio_name)
            _x = feats.transpose(0, 1).unsqueeze(0).contiguous()  # [1, L, mel]
            resolved[f"{audio_name}.x"] = _x
            resolved["global.x"] = _x
            self._execute_component(audio_name, "forward", None)
            aud_hidden = self._get_component_output(audio_name)
            if aud_hidden is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: audio component '{audio_name}' "
                    f"produced no output.")
            if not self.ctx.persistent_mode:
                self._unload_component_weights(audio_name)
                release_flow_memory(self.ctx.primary_device)

            self._ensure_weights_loaded(aproj_name)
            _ain = aud_hidden.to(dtype=dtype)
            resolved[f"{aproj_name}.audio_feats"] = _ain
            resolved["global.audio_feats"] = _ain
            self._execute_component(aproj_name, "forward", None)
            aproj_out = self._get_component_output(aproj_name)
            if aproj_out is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: audio projection component "
                    f"'{aproj_name}' produced no output.")
            aud_embeds = aproj_out.reshape(
                -1, aproj_out.shape[-1]).to(device=device, dtype=dtype)
            if int(aud_embeds.shape[0]) != _l2:
                raise RuntimeError(
                    f"ZERO FALLBACK: the audio chain produced "
                    f"{int(aud_embeds.shape[0])} tokens but the vendor "
                    f"length arithmetic on {L} mel frames "
                    f"(({L}-1)//2+1 then k={_k} s={_s}) expects {_l2}.")
            _log.debug(f"   [{audio_name}->{aproj_name}] {_l2} audio tokens "
                       f"(L={L} mel frames) in "
                       f"{(time.perf_counter() - start) * 1000:.0f}ms")
            if not self.ctx.persistent_mode:
                self._unload_component_weights(aproj_name)
                release_flow_memory(self.ctx.primary_device)

        # ── Stage 2: prompt ids with both placeholder runs ──
        ids, img_span, aud_span = self._build_masked_splice_ids(
            str(prompt), vlm, pre, apre,
            0 if img_embeds is None else int(img_embeds.shape[0]),
            0 if aud_embeds is None else int(aud_embeds.shape[0]),
            is_video=has_video)

        # ── Stage 3: LM decode (full re-forward, in-graph splice) ──
        from neurobrix.core.runtime.decode_bound import decode_bound
        max_tokens = decode_bound(
            int(resolved["global.max_tokens"])
            if resolved.get("global.max_tokens") is not None
            else defaults.get("max_tokens"))
        if max_tokens is None:
            raise RuntimeError("ZERO FALLBACK: max_tokens missing from defaults.json.")
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > family file - core/module/sampling_contract.resolve_sampling).
        from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler, sample_next_id
        from neurobrix.core.module.sampling_contract import sampler_config
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "vlm (compiled)"))
        eos_token_id = defaults.get("eos_token_id") if defaults.get("eos_token_id") is not None else (defaults.get("special_token_ids") or {}).get("eos")
        if eos_token_id is None:
            raise RuntimeError("ZERO FALLBACK: eos_token_id missing from defaults.json.")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple))
                      else [eos_token_id])

        # Sampling-parameter contract: the sampler implements temperature, top-k, top-p and the repetition penalty;
        # anything else configured (min_p) is refused when asked, reported when inherited (core/module/sampling_contract).
        from neurobrix.core.module.sampling_contract import (
            enforce_sampling_support, SAMPLER_IMPLEMENTS)
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support(
            "vlm (compiled)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)

        # Declared-MoE fusion (data-driven; no-op on dense builds) - same
        # call as every other branch of this engine.
        lm_cfg = defaults.get("lm_config", {})
        _n_exp = lm_cfg.get("num_experts")
        if _n_exp is not None and _n_exp > 1 and lm_exec is not None:
            _norm_topk = lm_cfg.get("norm_topk_prob")
            if _norm_topk is None:
                raise RuntimeError(
                    "ZERO FALLBACK: norm_topk_prob missing from lm_config "
                    "for MoE model - add moe.norm_topk_prob to the registry.")
            lm_exec.set_moe_config(norm_topk_prob=_norm_topk)
        # The MoE is declared first: the load reads the graph that runs (an expert-files plan reads the routed
        # experts off the FUSED graph - Qwen3-Omni on unified memory, 2026-10-14).
        self._ensure_weights_loaded(lm_name)
        embed_weight = self._get_embed_weight(lm_name)
        _embed = self._embed_fn(lm_name, embed_weight, device, dtype)

        # Placeholder rows are overwritten IN-GRAPH by masked_scatter -
        # the context embeds the full ids, placeholders included.
        context_embeds = _embed(ids)
        hidden_size = int(context_embeds.shape[2])
        _zero_stub = torch.zeros(1, hidden_size, dtype=dtype, device=device)
        img_src = img_embeds if img_embeds is not None else _zero_stub
        aud_src = aud_embeds if aud_embeds is not None else _zero_stub

        # ── Generative-image leg (P-OMNI-GEN model 2/3) ──
        # --mode image on a build declaring topology.flow.image_gen:
        # the condition rides THE SPLICE CONTRACT ITSELF - per-scale
        # gen spans [start, patch×s², end] append to the ids, the
        # QUERY-TOKEN CONSTANTS enter as image_embeds (the graph's
        # masked_scatter splices them - the vendor
        # get_condition_embeds path verbatim), positions extend with
        # per-scale visual strips (grid rows [1, 2, s·s·2] → llm
        # 1×1×s²), ONE encoder pass replaces the decode, and the
        # diffusion leg (connector → FlowMatchEuler + 2-chunk CFG →
        # vae) produces the image.
        if str(resolved.get("global.mode") or "") == "image":
            ig_c = self.ctx.pkg.topology.get("flow", {}).get("image_gen")
            if not ig_c:
                raise RuntimeError(
                    "ZERO FALLBACK: --mode image on a build without "
                    "topology.flow.image_gen (P-OMNI-GEN image leg).")
            from neurobrix.pytorch.core.flow.image_gen import ImageGenLeg
            from neurobrix.core.flow.image_gen import require as _ig_req
            _scales = [int(s) for s in
                       _ig_req(ig_c, "img_gen_scales", "condition layout")]
            _ptok = int(_ig_req(ig_c, "patch_token_id", "condition layout"))
            _stok = int(_ig_req(ig_c, "gen_start_token_id",
                                "condition layout"))
            _etok = int(_ig_req(ig_c, "gen_end_token_id",
                                "condition layout"))
            _qtp = str(_ig_req(ig_c, "query_tokens_constant",
                               "query tokens"))
            _gen_ids = list(ids)
            _gen_pos: List[int] = []
            _segments = [("text", len(ids), None)]
            for _s in _scales:
                _gen_ids.append(_stok)
                _segments.append(("text", 1, None))
                _b0 = len(_gen_ids)
                _gen_ids.extend([_ptok] * (_s * _s))
                _gen_pos.extend(range(_b0, _b0 + _s * _s))
                _segments.append(("visual", _s * _s, (1, 1, _s * _s, 1.0)))
                _gen_ids.append(_etok)
                _segments.append(("text", 1, None))
            _ctx_ig = _embed(_gen_ids)
            _S_ig = int(_ctx_ig.shape[1])
            _leg = ImageGenLeg(self)
            _qts = _leg._load_query_tokens()
            try:
                _img_src_ig = torch.cat(
                    [_qts[f"{_qtp}.{_s}x{_s}"]
                     .to(device=device, dtype=dtype) for _s in _scales],
                    dim=0)                                   # [Σs², H]
            except KeyError as _ke:
                raise RuntimeError(
                    f"ZERO FALLBACK: query-token constant {_ke} absent "
                    f"from the container asset.") from _ke
            _m2d = torch.zeros(1, _S_ig, dtype=torch.bool, device=device)
            _m2d[0, torch.tensor(_gen_pos, device=device)] = True
            _img_mask_ig = _m2d.unsqueeze(-1) \
                .expand(-1, -1, hidden_size).contiguous()
            _aud_mask_ig = torch.zeros(1, _S_ig, hidden_size,
                                       dtype=torch.bool, device=device)
            _pos_ig, _ = self._build_mrope_positions(_segments, device)
            for _key, _value in (
                    ("inputs_embeds", _ctx_ig),
                    ("position_ids", _pos_ig),
                    ("image_pos_masks", _img_mask_ig),
                    ("audio_pos_masks", _aud_mask_ig),
                    ("image_embeds", _img_src_ig),
                    ("audio_embeds", aud_src)):
                resolved[_key] = _value
                resolved[f"global.{_key}"] = _value
            _log.debug(f"   [{lm_name}] Image-gen ENCODER pass "
                       f"(S={_S_ig}, gen tokens={len(_gen_pos)})...")
            self._execute_component(lm_name, "forward", None)
            _lm_out = self._get_component_output(lm_name)
            if _lm_out is None:
                raise RuntimeError(
                    "ZERO FALLBACK: the condition LM produced no output "
                    "on the image-gen encoder pass.")
            _last_s = _scales[-1]
            _last_pos0 = _gen_pos[-_last_s * _last_s]
            _gen_hidden = _lm_out[:, _last_pos0:_last_pos0
                                  + _last_s * _last_s].to(dtype)
            if not self.ctx.persistent_mode:
                self._unload_component_weights(lm_name)
                release_flow_memory(self.ctx.primary_device)
            _leg.run({
                "gen_hidden": _gen_hidden,
                "device": device,
                "dtype": dtype,
            })
            return self._resolved_with_the_prefilled_ids(_gen_ids)

        base_positions, next_pos = self._build_mrope_positions(
            self._mrope_segments(len(ids), img_span, aud_span, vis_grid_llm),
            device)

        logits_source = ("lm_head"
                         if (head_name and head_name in self.ctx.executors)
                         else "embed_weight_tied")
        _log.debug(f"   [{lm_name}] Generating (max={max_tokens}, "
                   f"context={context_embeds.shape[1]}, logits={logits_source})...")
        start = time.perf_counter()
        generated_ids: List[int] = []
        from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
        from neurobrix.pytorch.core.module.autoregressive.samplers import sample_next_id
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)
        for _step in range(max_tokens):
            n_gen = len(generated_ids)
            if n_gen:
                gen_pos = torch.arange(next_pos, next_pos + n_gen,
                                       dtype=torch.long, device=device)\
                    .view(1, 1, -1).expand(3, 1, -1)
                position_ids = torch.cat([base_positions, gen_pos], dim=2)
            else:
                position_ids = base_positions
            # A cached step hands the LM the one new token at its absolute position, no modal span
            # in it; the prefill (and the recompute oracle) the whole context.
            feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
            feed_positions = _steps.feed(position_ids, position_ids[..., -1:])
            _s = feed_embeds.shape[1]
            img_mask = torch.zeros(1, _s, hidden_size, dtype=torch.bool,
                                   device=device)
            aud_mask = torch.zeros(1, _s, hidden_size, dtype=torch.bool,
                                   device=device)
            if not _steps.one_token:
                if img_span[1] > img_span[0]:
                    img_mask[0, img_span[0]:img_span[1], :] = True
                if aud_span[1] > aud_span[0]:
                    aud_mask[0, aud_span[0]:aud_span[1], :] = True
            for _key, _value in (
                    ("inputs_embeds", feed_embeds),
                    ("position_ids", feed_positions),
                    ("image_pos_masks", img_mask),
                    ("audio_pos_masks", aud_mask),
                    ("image_embeds", img_src),
                    ("audio_embeds", aud_src)):
                resolved[_key] = _value
                resolved[f"global.{_key}"] = _value

            _steps.before_run()
            self._execute_component(lm_name, "forward", None)
            _steps.after_run()
            output = self._get_component_output(lm_name)
            if output is None:
                break
            logits = self._compute_logits(output, embed_weight,
                                          logits_source, head_name)
            _maybe_log_topk(logits, len(generated_ids))
            next_token = sample_next_id(sampler, logits, generated_ids)
            generated_ids.append(next_token)
            # In-process per-token event (same site as the autoregressive
            # generators): feeds the daemon's streaming RPC for real TTFT.
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            _ctx_buf.append(_embed([next_token]))

        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in "
                   f"{(time.perf_counter() - start) * 1000:.0f}ms")
        resolved["global.generated_token_ids"] = generated_ids

        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        from neurobrix.pytorch.core.flow.audio_utils import postprocess_text_output
        postprocess_text_output(self.ctx)
        out_var = vlm.get("output", {}).get("variable",
                                            "global.generated_text")
        if out_var and resolved.get("global.transcription") is not None:
            resolved[out_var] = resolved["global.transcription"]
        return self._resolved_with_the_prefilled_ids(ids)

    def _build_masked_splice_ids(
            self, prompt: str, vlm: Dict[str, Any], pre: Dict[str, Any],
            apre: Dict[str, Any], n_img: int, n_aud: int, is_video: bool
    ) -> Tuple[List[int], Tuple[int, int], Tuple[int, int]]:
        """Assemble the prompt id sequence carrying both placeholder runs.

        Vendor renderer (processing_bailingmm): the modality marker inside
        the user turn is replaced by start + patch*N + end BEFORE
        encoding, the visual block adding a trailing newline; the turn is
        then wrapped by the role markers. Runtime mirror: the placeholder
        STRINGS are rebuilt from the topology-declared token ids via
        single-id decode (added tokens round-trip exactly), and the role
        wrapper comes from the build's declared prompt template - the
        engine holds no role/marker semantics of its own.

        Template source cascade (both data-driven, both named in the
        error): the request's `global.prompt_template` (a legitimate CLI
        input via --set) then `topology.flow.vlm.prompt_template`. The
        template must carry `{modality}` and `{text}`; substitution is by
        replace(), never format(), so braces inside the user prompt are
        literal.

        Returns (ids, image_span, audio_span) with each span a
        half-open [lo, hi) over the placeholder run - (0, 0) when the
        modality is absent."""
        tokenizer = self._get_tokenizer()
        resolved = self.ctx.variable_resolver.resolved

        def _tok_str(tid: Optional[int], what: str) -> str:
            if tid is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: {what} missing from the topology "
                    "preprocessing block - the registry must emit it.")
            # skip_special_tokens=False is MANDATORY: the placeholder
            # markers ARE special ids and would decode to "".
            return tokenizer.decode([int(tid)], skip_special_tokens=False)

        blocks = ""
        if n_img > 0:
            if is_video:
                _start = pre.get("video_start_token_id")
                _end = pre.get("video_end_token_id")
                _patch = vlm.get("video_token_id")
                _what = "video start/end/patch token id"
            else:
                _start = pre.get("image_start_token_id")
                _end = pre.get("image_end_token_id")
                _patch = vlm.get("image_token_id")
                _what = "image start/end/patch token id"
            blocks += (_tok_str(_start, _what)
                       + _tok_str(_patch, _what) * n_img
                       + _tok_str(_end, _what) + "\n")
        if n_aud > 0:
            _a_start = apre.get("audio_start_token_id")
            _a_end = apre.get("audio_end_token_id")
            _a_patch = vlm.get("audio_token_id")
            _what_a = "audio start/end/patch token id"
            blocks += (_tok_str(_a_start, _what_a)
                       + _tok_str(_a_patch, _what_a) * n_aud
                       + _tok_str(_a_end, _what_a))

        template = resolved.get("global.prompt_template")
        if not template:
            template = vlm.get("prompt_template")
        if not template:
            raise RuntimeError(
                "ZERO FALLBACK: this build declares no prompt template and "
                "its tokenizer embeds no chat template - the masked-splice "
                "contract cannot invent role markers. Provide "
                "topology.flow.vlm.prompt_template (registry-emitted) or "
                "the request input global.prompt_template "
                "(--set global.prompt_template='...'), carrying the "
                "{modality} and {text} markers.")
        template = str(template)
        if "{modality}" not in template or "{text}" not in template:
            raise RuntimeError(
                "ZERO FALLBACK: the prompt template must carry both the "
                "{modality} and the {text} marker; got: "
                f"{template[:120]!r}")
        text = template.replace("{modality}", blocks).replace("{text}", prompt)
        # padding=False is MANDATORY (the embedded tokenizer pads to its
        # declared model_max_length otherwise); the build's tokenizer
        # config drives BOS/EOS, which this contract never adds.
        ids = tokenizer.encode(text, padding=False, add_special_tokens=False)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        ids = [int(i) for i in (ids[0] if ids and isinstance(ids[0], (list, tuple))
                                else ids)]

        def _span(patch_id: Optional[int], n: int, kind: str
                  ) -> Tuple[int, int]:
            if n <= 0:
                return (0, 0)
            positions = [i for i, tid in enumerate(ids)
                         if tid == int(patch_id)]
            first = positions[0] if positions else 0
            last = positions[-1] if positions else -1
            if (len(positions) != n
                    or positions != list(range(first, last + 1))):
                raise RuntimeError(
                    f"ZERO FALLBACK: the {kind} placeholder run was not "
                    f"recovered after templating ({len(positions)} "
                    f"positions, expected a contiguous run of {n}) - the "
                    "embedded tokenizer did not round-trip the placeholder "
                    "token.")
            return (first, last + 1)

        img_span = _span(vlm.get("video_token_id") if is_video
                         else vlm.get("image_token_id"), n_img,
                         "video" if is_video else "image")
        aud_span = _span(vlm.get("audio_token_id"), n_aud, "audio")
        if (img_span[1] > img_span[0] and aud_span[1] > aud_span[0]
                and not (img_span[1] <= aud_span[0]
                         or aud_span[1] <= img_span[0])):
            raise RuntimeError(
                "ZERO FALLBACK: the image and audio placeholder runs "
                f"overlap ({img_span} vs {aud_span}) - the two masks must "
                "be disjoint (the vendor asserts the same).")
        return ids, img_span, aud_span

    # ─── mrope positions (internal get_rope_index port) ─────────────────

    @staticmethod
    def _build_mrope_positions(segments, device) -> Tuple[torch.Tensor, int]:
        """[3, 1, S] positions per the vendor get_rope_index contract.

        Text segment of length L: all three planes = offset + arange(L).
        Visual segment of llm grid (t, h, w, t_scale): temporal/height/
        width meshgrid indices + offset, the temporal index scaled by
        t_scale (position_id_per_seconds × second-per-grid semantics;
        1.0 for legacy mrope). Every segment starts at max(previous) + 1.
        Returns (positions, next_offset_for_decode)."""
        planes: List[torch.Tensor] = []
        offset = 0
        for kind, length, grid in segments:
            if kind == "text":
                pos = torch.arange(length, dtype=torch.long, device=device)
                seg = pos.view(1, -1).expand(3, -1) + offset
            else:
                gt, gh, gw, t_scale = grid
                t_idx = (torch.arange(gt, dtype=torch.float32, device=device)
                         * float(t_scale)).long()\
                    .view(-1, 1).expand(-1, gh * gw).flatten()
                h_idx = torch.arange(gh, dtype=torch.long, device=device)\
                    .view(1, -1, 1).expand(gt, -1, gw).flatten()
                w_idx = torch.arange(gw, dtype=torch.long, device=device)\
                    .view(1, 1, -1).expand(gt, gh, -1).flatten()
                seg = torch.stack([t_idx, h_idx, w_idx]) + offset
            planes.append(seg)
            offset = int(seg.max().item()) + 1
        positions = torch.cat(planes, dim=1).unsqueeze(1)      # [3, 1, S]
        return positions, offset

    # ─── tokenization around the image span ─────────────────────────────

    def _tokenize_around_span(self, prompt: str, span_token_id: int,
                              content_type: str) -> Tuple[List[int], List[int]]:
        """Chat-template the prompt with a modality content part
        ("image" or "audio"), encode, and split at the (single,
        contiguous) placeholder span.

        The placeholder span's ids are REPLACED by the modality embeds
        (start/end markers stay in the text halves when the template
        emits them outside the span)."""
        tokenizer = self._get_tokenizer()
        vlm = (self.ctx.pkg.topology.get("flow") or {}).get("vlm") or {}
        if isinstance(vlm.get("prompt_template"), str) and vlm["prompt_template"]:
            from neurobrix.core.flow.vlm_fixed_square import tokenize_fixed_square
            return tokenize_fixed_square(tokenizer, prompt, vlm, self.ctx.pkg.defaults, has_visual=True,
                                         messages=self.ctx.variable_resolver.resolved.get("global.messages"))
        messages = [{
            "role": "user",
            "content": [
                {"type": content_type},
                {"type": "text", "text": prompt},
            ],
        }]
        from neurobrix.core.module.tokenizer.chat_template import vlm_thinking_template_kwargs
        _tk = vlm_thinking_template_kwargs(self.ctx, tokenizer)
        try:
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, **_tk)
        except Exception as e:
            # Templates that only accept string content: placing the
            # modality token literally via its special-token string is
            # model-specific knowledge - refuse instead of guessing.
            raise RuntimeError(
                "ZERO FALLBACK: the embedded tokenizer could not apply its "
                f"chat template to a {content_type}+text message; the vlm "
                "flow requires a multimodal chat template.") from e
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        ids = list(ids[0] if ids and isinstance(ids[0], (list, tuple)) else ids)
        positions = [i for i, tid in enumerate(ids) if tid == span_token_id]
        if not positions:
            raise RuntimeError(
                f"ZERO FALLBACK: chat template produced no {content_type} "
                f"placeholder (token id {span_token_id}) - cannot merge "
                "modality embeddings.")
        first, last = positions[0], positions[-1]
        if positions != list(range(first, last + 1)):
            raise RuntimeError(
                f"ZERO FALLBACK: {content_type} placeholder span is not "
                "contiguous - concat-merge equivalence does not hold.")
        return ids[:first], ids[last + 1:]

    def _tokenize_text_only(self, prompt: str) -> List[int]:
        """Chat-template a PLAIN-TEXT prompt (no modality span) - the
        text-only→speech form of the deepstack class. Same template
        machinery as _tokenize_around_span, text content only."""
        tokenizer = self._get_tokenizer()
        vlm = (self.ctx.pkg.topology.get("flow") or {}).get("vlm") or {}
        if isinstance(vlm.get("prompt_template"), str) and vlm["prompt_template"]:
            from neurobrix.core.flow.vlm_fixed_square import tokenize_fixed_square
            return tokenize_fixed_square(tokenizer, prompt, vlm, self.ctx.pkg.defaults, has_visual=False,
                                         messages=self.ctx.variable_resolver.resolved.get("global.messages"))[0]
        messages = [{
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }]
        from neurobrix.core.module.tokenizer.chat_template import vlm_thinking_template_kwargs
        _tk = vlm_thinking_template_kwargs(self.ctx, tokenizer)
        try:
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, **_tk)
        except Exception:
            # Templates that only accept string content take the plain
            # form - same fallback shape as the AR flow's chat path.
            try:
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True, add_generation_prompt=True, **_tk)
            except Exception as e:
                raise RuntimeError(
                    "ZERO FALLBACK: the embedded tokenizer could not "
                    "apply its chat template to a text-only message."
                ) from e
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        return list(ids[0] if ids and isinstance(ids[0], (list, tuple))
                    else ids)

    def _get_tokenizer(self):
        tok = self.ctx.modules.get("tokenizer")
        if tok is None:
            raise RuntimeError("ZERO FALLBACK: vlm flow requires the embedded tokenizer.")
        return tok

    # ─── helpers (mirrors of audio_llm) ──────────────────────────────────

    def _get_compute_dtype(self) -> torch.dtype:
        from neurobrix.pytorch.core.flow.audio_utils import get_compute_dtype
        return get_compute_dtype(self.ctx)

    @staticmethod
    def _embed_fn(lm_name: str, embed_weight, device: torch.device, dtype: torch.dtype):
        """The lookup of token ids in `embed_weight` (`gather_rows`: the held table, or the handle of the table the
        plan streams from disk); refused when the stage holds neither."""
        if embed_weight is None:
            raise RuntimeError(f"ZERO FALLBACK: vlm stage '{lm_name}' requires embed_tokens weight.")
        return lambda ids: gather_rows(embed_weight, [ids], device=device, dtype=dtype)

    @staticmethod
    def _head_logits(last_hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The projection at the head weight's dtype - the one the DtypeEngine placed it at - the hidden row cast to
        it, never the weight to the hidden's (a whole fp32 copy of the head at every token, 2.4 GB on MiniCPM-o-4_5,
        2026-11-01); the logits back at the hidden's dtype. The Triton flow's `_proj` is the same rule."""
        w = weight.to(device=last_hidden.device)
        return torch.matmul(last_hidden.to(w.dtype), w.T).to(last_hidden.dtype)

    def _compute_logits(self, hidden_states: torch.Tensor,
                        embed_weight: Optional[torch.Tensor],
                        logits_source: str, head_name: Optional[str]) -> torch.Tensor:
        last_hidden = hidden_states[:, -1:, :]
        if logits_source == "lm_head" and head_name and head_name in self.ctx.executors:
            self._ensure_weights_loaded(head_name)
            executor = self.ctx.executors[head_name]
            for key, tensor in (executor._weights or {}).items():
                if tensor is not None and tensor.ndim == 2:
                    return self._head_logits(last_hidden, tensor)
            ds_specs = getattr(executor, "disk_stream_specs", None)
            ds_strat = getattr(executor, "disk_stream_strategy", None)
            if ds_specs and ds_strat is not None:
                B, S, H = last_hidden.shape
                out = ds_strat.run_disk_stream_tensors(head_name, {"input": last_hidden.reshape(B * S, H)},
                                                       device=str(last_hidden.device),
                                                       compute_dtype=getattr(executor, "dtype", None))
                return next(iter(out.values())).to(last_hidden.dtype).reshape(B, S, -1)
            # ZERO FALLBACK: the flow names this head as the logits' source; a head executor that
            # holds no 2-D weight is a load defect, not a tied model. Falling through to the token
            # embedding decoded garbage with GLM-4.1V and MiniCPM-o streamed (2026-10-08: the head's
            # streamed base held nothing; `flow_reads_by_name`).
            raise RuntimeError(
                f"ZERO FALLBACK: logits_source is '{logits_source}' and head component "
                f"'{head_name}' holds no 2-D weight (held: {sorted(executor._weights or {})}); "
                f"projecting with the token embedding instead would decode another model's logits.")
        if embed_weight is not None:
            emb_shape = getattr(embed_weight, "shape", None)
            if emb_shape is not None and len(emb_shape) == 2:
                vocab_dim, hidden_dim = int(emb_shape[0]), int(emb_shape[1])
                if int(last_hidden.shape[-1]) == vocab_dim and vocab_dim != hidden_dim:
                    return last_hidden
            if hasattr(embed_weight, "stream_logits"):
                return embed_weight.stream_logits(last_hidden)
            return self._head_logits(last_hidden, embed_weight)
        raise RuntimeError(
            "ZERO FALLBACK: no lm_head weight and no embed weight - "
            "cannot project hidden states to logits.")

    def _execute_patch_pos_ple_vlm(
        self, vlm: Dict[str, Any], vis_tensors: Dict[str, Any], lm_tensors: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Data-driven patch-position vision + optional Per-Layer Embeddings (PLE) VLM flow.

        PyTorch twin of TritonVLMEngine._execute_patch_pos_ple_vlm.
        """
        import json
        import math
        from pathlib import Path
        from neurobrix.pytorch.core.module.autoregressive.samplers import sample_next_id
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved
        dtype = self._get_compute_dtype()
        device = self.ctx.primary_device

        vision_name = vlm.get("vision_component")
        proj_name = vlm.get("vision_projection_component")
        lm_name = vlm.get("lm_component")
        head_name = vlm.get("head_component")
        image_token_id = vlm.get("image_token_id")
        if not lm_name:
            raise RuntimeError("ZERO FALLBACK: patch-pos/PLE vlm flow requires lm_component.")

        in_cfg = vlm.get("input", {})
        prompt = resolved.get(in_cfg.get("prompt_variable", "global.prompt"))
        if not prompt:
            raise RuntimeError("ZERO FALLBACK: vlm flow requires a text prompt.")
        pixel_values = resolved.get(in_cfg.get("image_variable", "global.pixel_values"))
        pixel_pos_ids = resolved.get("global.pixel_position_ids")
        has_image = pixel_values is not None

        modal_embeds: Optional[torch.Tensor] = None
        n_soft = 0
        if has_image:
            if not vision_name or not proj_name:
                raise RuntimeError(
                    "ZERO FALLBACK: patch-pos image path requires vision_component and vision_projection_component."
                )
            if pixel_pos_ids is None:
                raise RuntimeError(
                    "ZERO FALLBACK: vision graph declares pixel_position_ids but preprocessing emitted none."
                )
            self._ensure_weights_loaded(vision_name)
            resolved["global.pixel_values"] = pixel_values
            resolved[f"{vision_name}.pixel_values"] = pixel_values
            resolved["global.pixel_position_ids"] = pixel_pos_ids
            resolved[f"{vision_name}.pixel_position_ids"] = pixel_pos_ids
            self._execute_component(vision_name, "forward", None)
            vis_hidden = self._get_component_output(vision_name)
            if vis_hidden is None:
                raise RuntimeError(f"ZERO FALLBACK: vision component '{vision_name}' produced no output.")
            if vis_hidden.ndim == 2:
                vis_hidden = vis_hidden.unsqueeze(0)
            if not self.ctx.persistent_mode:
                self._unload_component_weights(vision_name)
                release_flow_memory(device)

            self._ensure_weights_loaded(proj_name)
            resolved["global.inputs_embeds"] = vis_hidden
            resolved[f"{proj_name}.inputs_embeds"] = vis_hidden
            self._execute_component(proj_name, "forward", None)
            modal_embeds = self._get_component_output(proj_name)
            if modal_embeds is None:
                raise RuntimeError(f"ZERO FALLBACK: vision projection '{proj_name}' produced no output.")
            if modal_embeds.ndim == 2:
                modal_embeds = modal_embeds.unsqueeze(0)
            n_soft = int(modal_embeds.shape[1])
            if not self.ctx.persistent_mode:
                self._unload_component_weights(proj_name)
                release_flow_memory(device)

        tokenizer = self.ctx.modules.get("tokenizer")
        if tokenizer is None:
            raise RuntimeError("ZERO FALLBACK: vlm flow requires the embedded tokenizer.")
        tc_path = Path(self.ctx.pkg.cache_path) / "modules" / "tokenizer" / "tokenizer_config.json"
        tc = json.loads(tc_path.read_text(encoding="utf-8")) if tc_path.exists() else {}
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None and tc.get("pad_token"):
            _pt = tokenizer.encode(tc["pad_token"], add_special_tokens=False)
            if isinstance(_pt, list) and len(_pt) == 1:
                pad_id = int(_pt[0])
        if pad_id is None:
            _rp = defaults.get("pad_token_id", 0)
            pad_id = int(_rp[0] if isinstance(_rp, list) and _rp else (_rp or 0))
        if has_image:
            if image_token_id is None:
                raise RuntimeError("ZERO FALLBACK: topology.flow.vlm must declare image_token_id.")
            img_tok_str = tc.get("image_token") or tokenizer.decode([int(image_token_id)], skip_special_tokens=False)
            boi = tc.get("boi_token") or ""
            eoi = tc.get("eoi_token") or ""
            content = f"{boi}{img_tok_str * n_soft}{eoi}{prompt}"
        else:
            content = prompt

        messages = [{"role": "user", "content": content}]
        from neurobrix.core.module.tokenizer.chat_template import vlm_thinking_template_kwargs
        _tk = vlm_thinking_template_kwargs(self.ctx, tokenizer)
        ids_raw = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **_tk)
        if hasattr(ids_raw, "input_ids"):
            ids_raw = ids_raw.input_ids
        ids = [int(x) for x in (ids_raw[0] if ids_raw and isinstance(ids_raw[0], (list, tuple)) else ids_raw)]

        span_lo, span_hi = 0, 0
        if has_image:
            pos = [i for i, tid in enumerate(ids) if tid == int(image_token_id)]
            if len(pos) != n_soft or pos != list(range(pos[0], pos[-1] + 1)):
                raise RuntimeError(
                    f"ZERO FALLBACK: expected contiguous run of {n_soft} image_token_id={image_token_id}, "
                    f"got {len(pos)} positions after chat templating."
                )
            span_lo, span_hi = pos[0], pos[-1] + 1

        max_tokens = int(resolved.get("global.max_tokens") or defaults.get("max_new_tokens") or 128)
        from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler
        from neurobrix.core.module.sampling_contract import (
            sampler_config, enforce_sampling_support, SAMPLER_IMPLEMENTS,
        )
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "vlm (compiled)"))
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support("vlm (compiled)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)
        eos_token_id = defaults.get("eos_token_id") if defaults.get("eos_token_id") is not None else (defaults.get("special_token_ids") or {}).get("eos")
        if eos_token_id is None:
            raise RuntimeError("ZERO FALLBACK: eos_token_id missing from defaults.json.")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])

        self._ensure_weights_loaded(lm_name)
        embed_weight = self._get_embed_weight(lm_name)
        if embed_weight is None:
            raise RuntimeError(f"ZERO FALLBACK: vlm stage '{lm_name}' requires token_embed weight.")

        has_ple = "input::per_layer_inputs" in lm_tensors
        ple_weight = None
        ple_layers, ple_dim = 0, 0
        if has_ple:
            ple_weight = self._get_ple_embed_weight(lm_name)
            if ple_weight is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: LM graph declares input::per_layer_inputs but '{lm_name}' "
                    "has no ple_token_embed.weight."
                )
            ple_shape = lm_tensors["input::per_layer_inputs"].get("shape") or []
            if len(ple_shape) != 4:
                raise RuntimeError(f"ZERO FALLBACK: expected 4D per_layer_inputs shape, got {ple_shape}.")
            ple_layers, ple_dim = int(ple_shape[2]), int(ple_shape[3])

        from neurobrix.core.flow.shared_steps import resolve_vlm_embed_scale
        hidden_size = int(embed_weight.shape[1])
        embed_scale = resolve_vlm_embed_scale(
            lm_tensors,
            "param::token_embed.embed_scale",
            default_when_present=math.sqrt(float(hidden_size)),
            fallback_if_missing=math.sqrt(float(hidden_size)) if has_ple else 1.0,
        )
        ple_scale = (
            resolve_vlm_embed_scale(
                lm_tensors,
                "param::ple_token_embed.embed_scale",
                default_when_present=math.sqrt(float(ple_dim)),
                fallback_if_missing=math.sqrt(float(ple_dim)),
            )
            if has_ple
            else 1.0
        )

        def _embed_text(tok_ids: List[int]) -> torch.Tensor:
            if hasattr(embed_weight, "stream_ids"):
                e = embed_weight.stream_ids(tok_ids).to(device=device, dtype=dtype)
            else:
                idx = torch.tensor([tok_ids], dtype=torch.long, device=embed_weight.device)
                e = torch.nn.functional.embedding(idx, embed_weight).to(device=device, dtype=dtype)
            if embed_scale != 1.0:
                e = e * embed_scale
            return e.to(dtype)

        def _embed_ple(tok_ids: List[int]) -> torch.Tensor:
            if hasattr(ple_weight, "stream_ids"):
                pe = ple_weight.stream_ids(tok_ids).to(device=device, dtype=dtype)
            else:
                idx = torch.tensor([tok_ids], dtype=torch.long, device=ple_weight.device)
                pe = torch.nn.functional.embedding(idx, ple_weight).to(device=device, dtype=dtype)
            if ple_scale != 1.0:
                pe = pe * ple_scale
            return pe.reshape(1, len(tok_ids), ple_layers, ple_dim).to(dtype)

        if has_image:
            parts: List[torch.Tensor] = []
            if span_lo > 0:
                parts.append(_embed_text(ids[:span_lo]))
            parts.append(modal_embeds.to(device=device, dtype=dtype))
            if span_hi < len(ids):
                parts.append(_embed_text(ids[span_hi:]))
            context_embeds = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        else:
            context_embeds = _embed_text(ids)

        ple_hist: Optional[List[torch.Tensor]] = None
        if has_ple:
            ple_ids = [pad_id if (has_image and span_lo <= i < span_hi) else t for i, t in enumerate(ids)]
            ple_hist = [_embed_ple(ple_ids)]

        logits_source = ("lm_head" if (head_name and head_name in self.ctx.executors) else "embed_weight_tied")
        generated_ids: List[int] = []
        from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)

        for _step in range(max_tokens):
            S = _ctx_buf.seq_len
            feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
            _s = int(feed_embeds.shape[1])
            position_ids = torch.arange(S - _s, S, dtype=torch.long, device=device).unsqueeze(0)
            resolved["inputs_embeds"] = feed_embeds
            resolved["global.inputs_embeds"] = feed_embeds
            resolved["position_ids"] = position_ids
            resolved["global.position_ids"] = position_ids
            if has_ple and ple_hist is not None:
                feed_ple = ple_hist[-1] if _steps.one_token else (
                    torch.cat(ple_hist, dim=1) if len(ple_hist) > 1 else ple_hist[0]
                )
                resolved["per_layer_inputs"] = feed_ple
                resolved["global.per_layer_inputs"] = feed_ple

            _steps.before_run()
            self._execute_component(lm_name, "forward", None)
            _steps.after_run()
            output = self._get_component_output(lm_name)
            if output is None:
                break
            logits = self._compute_logits(output, embed_weight, logits_source, head_name)
            _maybe_log_topk(logits, len(generated_ids))
            next_token = sample_next_id(sampler, logits, generated_ids)
            generated_ids.append(next_token)
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            _ctx_buf.append(_embed_text([next_token]))
            if has_ple and ple_hist is not None:
                ple_hist.append(_embed_ple([next_token]))

        resolved["global.generated_token_ids"] = generated_ids
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(device)

        from neurobrix.pytorch.core.flow.audio_utils import postprocess_text_output
        postprocess_text_output(self.ctx)
        out_var = vlm.get("output", {}).get("variable", "global.generated_text")
        if out_var and resolved.get("global.transcription") is not None:
            resolved[out_var] = resolved["global.transcription"]
        return self._resolved_with_the_prefilled_ids(ids)
