"""Thin Triton executor for live full-duplex and half-duplex streaming
conversations (Contract 2.6.1 / Amendment 57).

Zero-torch mirror of `pytorch/core/flow/duplex.py` (Red Lines 1, 2, 4).
Calls ONLY the public API of `nbxtensor`. Streaming vocoder execution lives in
`neurobrix.triton.flow.duplex_vocoder`.

Zero model names, zero invented defaults, zero hardcoded sample rates.
"""
from __future__ import annotations

import copy
import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

import nbxtensor
from nbxtensor import DType, Tensor
from nbxtensor.memory import needs_move, parse_device_idx, release_flow_memory, transfer_tensor

from neurobrix.core.config.container_contract import read_count, read_fact, read_member
from neurobrix.core.config.duplex_contract import (
    DuplexContract,
    read_duplex_contract,
    resolve_full_duplex_options,
)
from neurobrix.core.flow.duplex_session import (
    BasicEvictionPlan,
    ContextRebuildPlan,
    FullDuplexSession,
    FullDuplexUnitResult,
    HalfDuplexSession,
    HalfDuplexSessionManager,
    MelChunkPlan,
    run_voice_chunk,
    score_half_duplex_logits,
)
from neurobrix.core.flow.shared_steps import bind_inputs
from neurobrix.core.flow.speech_cfm import require as speech_require
from neurobrix.core.module.tokenizer.contract import facts_of
from neurobrix.core.module.vision.visual import Visual, read_visual
from neurobrix.core.module.vision.visual_detail import takes
from neurobrix.core.module.vision.visual_facts import visual_facts
from neurobrix.core.state.rotary_spec import read_rotary_spec
from neurobrix.triton.flow.duplex_vocoder import (
    DuplexVocoder,
    graph_json,
    input_dtype_name,
    input_shape,
    is_float_dtype,
    load_audio_from_path_or_pcm,
    nbx_dtype_from_name,
)
from neurobrix.triton.flow.vlm_placed import visual_vectors

_log = logging.getLogger(__name__)


def _read_audio_preprocessor_facts(cache_path: Path) -> Tuple[int, int, int, int]:
    """Read (sample_rate, n_fft, hop_length, n_mels) strictly from preprocessor_config.json :: audio."""
    cfg = read_member(f"{cache_path}/modules/processor/preprocessor_config.json")
    audio = read_fact(cfg, "audio", where="preprocessor_config.json", kind=dict)
    where = "preprocessor_config.json audio"
    return (
        read_count(audio, "sample_rate", where),
        read_count(audio, "n_fft", where),
        read_count(audio, "hop_length", where),
        read_count(audio, "n_mels", where),
    )


def _first_kv_entry(topology: Mapping[str, Any], comp_name: str) -> Optional[Mapping[str, Any]]:
    state = topology.get("state")
    if isinstance(state, Mapping):
        entries = state.get(comp_name)
        if isinstance(entries, list) and entries and isinstance(entries[0], Mapping):
            return entries[0]
    return None


class DuplexRunner:
    """Triton zero-torch thin executor for full-duplex and half-duplex streaming conversations."""

    def __init__(self, vlm_flow) -> None:
        self.flow = vlm_flow
        self.ctx = vlm_flow.ctx
        self.device = self.ctx.primary_device
        self.dev: int = -1 if str(self.device).lower().startswith("cpu") else parse_device_idx(self.device)
        self.cache_path = Path(
            self.ctx.pkg.cache_path if hasattr(self.ctx.pkg, "cache_path") else self.ctx.pkg.path
        )
        topology = self.ctx.pkg.topology
        self.contract: DuplexContract = read_duplex_contract(topology)
        flow_cfg = read_fact(topology, "flow", where="topology.json", kind=dict)
        self.speech_contract: Dict[str, Any] = read_fact(flow_cfg, "speech", where="topology.json flow", kind=dict)
        self.vlm_contract: Dict[str, Any] = read_fact(flow_cfg, "vlm", where="topology.json flow", kind=dict)
        self.vocoder_contract: Dict[str, Any] = read_fact(
            self.speech_contract, "vocoder", where="topology.json flow.speech", kind=dict
        )
        self.speech_comps: Dict[str, Any] = read_fact(
            self.speech_contract, "components", where="topology.json flow.speech", kind=dict
        )
        self.input_sample_rate, self.n_fft, self.hop_length, self.n_mels = _read_audio_preprocessor_facts(
            self.cache_path
        )
        self.output_sample_rate: int = self.contract.output_sample_rate
        self.lm_name, self._token_rows, self._logits_of, self.lm_dtype = vlm_flow.duplex_decoder_spec()
        self.tts_backbone: str = str(speech_require(self.speech_comps, "backbone", "speech components"))
        self.tts_dtype = self.ctx.compute_dtype(self.tts_backbone)
        self._init_graph_specs(topology)
        self._init_runtime_state()

    def _init_graph_specs(self, topology: Mapping[str, Any]) -> None:
        self.apm_stream_comp = self.contract.components.audio_encoder
        self.audio_proj_comp: Optional[str] = read_fact(
            self.vlm_contract, "audio_projection_component", where="topology.json flow.vlm", kind=str, nullable=True
        )
        lm_graph = graph_json(self.cache_path, self.lm_name)
        lm_tensors = lm_graph.get("tensors", {})
        self._lm_has_splice_inputs = "input::visual_pos_masks" in lm_tensors and "input::audio_pos_masks" in lm_tensors
        lm_cfg = self._load_lm_config()
        kv_entry = _first_kv_entry(topology, self.lm_name)
        head_dim = (kv_entry.get("k_dim") if kv_entry is not None else None) or (
            lm_cfg.get("head_dim") if isinstance(lm_cfg, Mapping) else None
        )
        constants_dir = self.cache_path / "components" / self.lm_name
        self._llm_rotary = read_rotary_spec(
            lm_graph,
            constants_dir=constants_dir if constants_dir.exists() else None,
            lm_config=lm_cfg,
            kv_entry=kv_entry,
            head_dim=int(head_dim) if head_dim is not None else None,
            where=self.lm_name,
        )
        apm_graph = graph_json(self.cache_path, self.apm_stream_comp)
        apm_k_shape = input_shape(apm_graph, "key_cache", self.apm_stream_comp)
        self._apm_cache_dims = (int(apm_k_shape[0]), int(apm_k_shape[2]), int(apm_k_shape[4]))
        self._apm_dtype = nbx_dtype_from_name(
            input_dtype_name(apm_graph, "input_features"), self.ctx.compute_dtype(self.apm_stream_comp)
        )
        self._vocoder = DuplexVocoder(
            ctx=self.ctx,
            cache_path=self.cache_path,
            contract=self.contract,
            speech_contract=self.speech_contract,
            vocoder_contract=self.vocoder_contract,
            input_sample_rate=self.input_sample_rate,
            dev=self.dev,
            from_np=self._from_np,
            run_comp=self._run_comp,
        )

    def _init_runtime_state(self) -> None:
        self.tokenizer = self.ctx.modules.get("tokenizer")
        self._image_start_id = self._token_id_for("<image>")
        self._image_end_id = self._token_id_for("</image>")
        self._slice_start_id = self._token_id_for("<slice>")
        self._slice_end_id = self._token_id_for("</slice>")
        self._previous_marker_ids = self._encode_text(self.contract.window.previous_marker)
        self._special_token_ids = self._collect_special_token_ids()

        self._rng: np.random.Generator = np.random.default_rng(0)
        self._session: Optional[FullDuplexSession] = None
        self._llm_kv = None
        self._tts_kv = None
        self._apm_key_cache: Optional[Tensor] = None
        self._apm_val_cache: Optional[Tensor] = None
        self._pending_unit_len: int = 0
        self._pending_unit_type: str = "audio"
        self._pending_unit_embeds: List[np.ndarray] = []
        self._context_prefix_branch = None
        self._context_unit_embeds: Dict[int, List[np.ndarray]] = {}
        self._token2wav_ready: bool = False

        self._hd_manager = HalfDuplexSessionManager(
            self.contract,
            sample_rate=self.input_sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            generation=(getattr(self.ctx.pkg, "defaults", None) or {}).get("generation"),
        )
        self._hd_kv_branches: Dict[str, Any] = {}
        self._hd_apm_caches: Dict[str, Tuple[Optional[Tensor], Optional[Tensor]]] = {}
        self._hd_snapshots: Dict[str, Dict[str, Any]] = {}
        self._hd_vocoder_ready: Dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Config / tokenizer / tensor / component execution helpers
    # ------------------------------------------------------------------

    def _load_lm_config(self) -> Optional[Dict[str, Any]]:
        cfg_path = self.cache_path / "components" / self.lm_name / "config.json"
        if cfg_path.exists():
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        return None

    def _encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        tok = self.tokenizer
        if tok is None or not hasattr(tok, "encode"):
            raise RuntimeError("ZERO FALLBACK: duplex runner requires a loaded tokenizer module with encode().")
        try:
            ids = tok.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tok.encode(text)
        return [int(x) for x in ids]

    def decode_ids(self, ids: Sequence[int]) -> str:
        if not ids or self.tokenizer is None or not hasattr(self.tokenizer, "decode"):
            return ""
        try:
            return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))
        except TypeError:
            return str(self.tokenizer.decode(list(ids)))

    def _token_id_for(self, token_str: str) -> int:
        tok = self.tokenizer
        if tok is not None and hasattr(tok, "convert_tokens_to_ids"):
            tid = tok.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid >= 0:
                return tid
        encoded = self._encode_text(token_str)
        return int(encoded[0]) if encoded else 0

    def _collect_special_token_ids(self) -> List[int]:
        tok = self.tokenizer
        raw = getattr(tok, "all_special_ids", None) if tok is not None else None
        return [int(x) for x in raw] if isinstance(raw, (list, tuple, set)) else []

    def _to_dev(self, t: Tensor, dtype: Optional[DType] = None) -> Tensor:
        if needs_move(t, self.dev):
            t = transfer_tensor(t, self.dev)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t

    def _from_np(self, arr: np.ndarray, dtype: Optional[DType] = None) -> Tensor:
        t = nbxtensor.from_numpy(np.ascontiguousarray(arr), device=self.dev)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t

    def _at_component_dtype(self, comp: str, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        graph = graph_json(self.cache_path, comp)
        default_dt = self.ctx.compute_dtype(comp)
        out: Dict[str, Any] = {}
        for name, val in inputs.items():
            if isinstance(val, Tensor):
                if is_float_dtype(val.dtype):
                    dt = nbx_dtype_from_name(input_dtype_name(graph, name), default_dt)
                    out[name] = self._to_dev(val, dt)
                else:
                    out[name] = self._to_dev(val)
            else:
                out[name] = val
        return out

    def _run_comp(self, comp: str, **inputs) -> Any:
        casted = self._at_component_dtype(comp, inputs)
        out = self.flow.run_component_forward(comp, casted)
        resolved = self.ctx.variable_resolver.resolved
        extras: List[Tensor] = []
        idx = 1
        while isinstance(resolved.get(f"{comp}.output_{idx}"), Tensor):
            extras.append(resolved[f"{comp}.output_{idx}"])
            idx += 1
        return (out, *extras) if extras else out

    def _embed_llm_tokens(self, token_ids: Sequence[int]) -> Tensor:
        return self._to_dev(self._token_rows([list(int(t) for t in token_ids)], dtype=self.lm_dtype), self.lm_dtype)

    def _ensure_llm_kv(self):
        if self._llm_kv is None:
            max_ctx = max(self.contract.window.high_tokens, self.contract.half_duplex.window.high_tokens) + 512
            self._llm_kv = self.flow.open_component_kv(self.lm_name, max_ctx)
        return self._llm_kv

    def _ensure_tts_kv(self):
        if self._tts_kv is None:
            max_tts = max(2048, self.contract.voice.max_new_tokens * 64)
            self._tts_kv = self.flow.open_component_kv(self.tts_backbone, max_tts)
        return self._tts_kv

    def _kv_len(self, interceptor) -> int:
        return 0 if interceptor is None else int(interceptor.cache.get_cache_len())

    def _llm_forward_embeds(
        self,
        embeds: Tensor,
        *,
        return_logits: bool = False,
    ) -> Tuple[Tensor, Optional[np.ndarray]]:
        interceptor = self._ensure_llm_kv()
        embeds = self._to_dev(embeds, self.lm_dtype)
        seq_len, hidden_size = int(embeds.shape[1]), int(embeds.shape[2])
        cur_len = self._kv_len(interceptor)
        pos_ids = self._from_np(np.arange(cur_len, cur_len + seq_len, dtype=np.int64).reshape(1, -1), DType.int64)
        payload: Dict[str, Any] = {"inputs_embeds": embeds, "position_ids": pos_ids}
        if self._lm_has_splice_inputs:
            zero_mask = self._from_np(np.zeros((1, seq_len, hidden_size), dtype=np.bool_), DType.bool_)
            zero_stub = nbxtensor.zeros((1, hidden_size), dtype=self.lm_dtype, device=self.dev)
            payload.update(
                visual_pos_masks=zero_mask, audio_pos_masks=zero_mask,
                vision_hidden_states=zero_stub, audio_hidden_states=zero_stub,
            )
        bind_inputs(self.ctx.variable_resolver.resolved, **payload)

        executor = self.ctx.executors.get(self.lm_name)
        is_decode = interceptor.begin_forward_step(seq_len)
        if executor is not None:
            executor.decode_step = 1 if is_decode else False
        try:
            hidden = self._to_dev(self.flow.run_component_forward(self.lm_name))
        finally:
            if executor is not None:
                executor.decode_step = False
            interceptor.end_forward_step()

        logits_np: Optional[np.ndarray] = None
        if return_logits:
            logits_t = self._logits_of(hidden[:, -1:, :])
            logits_np = np.asarray(logits_t.to(DType.float32).numpy(), dtype=np.float32).reshape(-1)
        return hidden, logits_np

    def _tts_forward_embeds(self, embeds: Tensor, *, start_pos: int) -> Tensor:
        interceptor = self._ensure_tts_kv()
        embeds = self._to_dev(embeds, self.tts_dtype)
        seq_len = int(embeds.shape[1])
        pos_ids = self._from_np(np.arange(start_pos, start_pos + seq_len, dtype=np.int64).reshape(1, -1), DType.int64)
        inputs = {"inputs_embeds": embeds, "position_ids": pos_ids}

        executor = self.ctx.executors.get(self.tts_backbone)
        is_decode = interceptor.begin_forward_step(seq_len)
        if executor is not None:
            executor.decode_step = 1 if is_decode else False
        try:
            return self._to_dev(self.flow.run_component_forward(self.tts_backbone, inputs))
        finally:
            if executor is not None:
                executor.decode_step = False
            interceptor.end_forward_step()

    # ------------------------------------------------------------------
    # Audio encoder (`apm_stream`) & vision encoder (`vpm -> resampler`)
    # ------------------------------------------------------------------

    def _empty_apm_cache(self) -> Tuple[Tensor, Tensor]:
        n_layers, n_heads, head_dim = self._apm_cache_dims
        k = nbxtensor.zeros((n_layers, 1, n_heads, 0, head_dim), dtype=self._apm_dtype, device=self.dev)
        v = nbxtensor.zeros((n_layers, 1, n_heads, 0, head_dim), dtype=self._apm_dtype, device=self.dev)
        return k, v

    def _encode_audio_plan(
        self,
        plan: MelChunkPlan,
        key_cache: Optional[Tensor],
        val_cache: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if plan.reset_apm_cache or key_cache is None or val_cache is None:
            key_cache, val_cache = self._empty_apm_cache()
        apm_out = self._run_comp(
            self.apm_stream_comp,
            input_features=self._from_np(plan.mel, self._apm_dtype),
            frame_index=self._from_np(plan.frame_index, DType.int64),
            position_ids=self._from_np(plan.position_ids, DType.int64),
            key_cache=key_cache,
            value_cache=val_cache,
        )
        if not isinstance(apm_out, tuple) or len(apm_out) < 3:
            raise RuntimeError(
                f"ZERO FALLBACK: '{self.apm_stream_comp}' must return (hidden, new_key_cache, new_value_cache)."
            )
        hidden, new_k, new_v = apm_out[0], apm_out[1], apm_out[2]
        if self.audio_proj_comp is not None:
            proj = self._run_comp(self.audio_proj_comp, audio_features=hidden)
            embeds = proj[0] if isinstance(proj, tuple) else proj
        else:
            embeds = hidden
        return self._to_dev(embeds, self.lm_dtype), new_k, new_v

    def _encode_heard_audio_whole(self, waveform: np.ndarray) -> Tensor:
        """Encode a reference voice waveform as heard by the LLM during system prompt prepare."""
        ext = FullDuplexSession(
            self.contract,
            sample_rate=self.input_sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        ).mel_extractor
        wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if len(wave) < self.n_fft:
            wave = np.pad(wave, (0, self.n_fft - len(wave)), mode="constant")
        mel_out, info = ext.process_mel_chunk(wave, is_last_chunk=True, extra_frames_override=0)
        plan = ext.plan_apm_step(mel_out, prefix_extra_frames=0, suffix_extra_frames=0, info=info)
        embeds, _, _ = self._encode_audio_plan(plan, None, None)
        return embeds

    def _to_pil_frames(self, frame_list: Sequence[Any], stack_frames: int) -> List[Any]:
        from PIL import Image
        from neurobrix.core.module.vision.heard_video import on_one_sheet

        pil_frames: List[Any] = []
        for item in frame_list:
            if isinstance(item, (str, Path)):
                pil_frames.append(Image.open(str(item)).convert("RGB"))
            elif isinstance(item, np.ndarray):
                arr = item if item.dtype == np.uint8 else np.clip(item, 0, 255).astype(np.uint8)
                pil_frames.append(Image.fromarray(arr).convert("RGB"))
            else:
                pil_frames.append(item.convert("RGB") if hasattr(item, "convert") else item)
        if stack_frames > 1 and len(pil_frames) > 1:
            mosaic_cfg = (self.vlm_contract.get("video_with_sound") or {}).get("mosaic")
            if mosaic_cfg is not None:
                grouped: List[Any] = []
                for idx in range(0, len(pil_frames), int(stack_frames)):
                    batch = pil_frames[idx : idx + int(stack_frames)]
                    grouped.append(batch[0] if len(batch) == 1 else on_one_sheet(batch, mosaic_cfg))
                return grouped
        return pil_frames

    def _encode_frame_list(
        self,
        frame_list: Sequence[Any],
        *,
        max_slice_nums: Union[int, Sequence[int]] = 1,
        stack_frames: int = 1,
    ) -> Tuple[List[Tensor], List[int]]:
        """Encode a list of PIL Images / numpy frames / paths via `vpm -> resampler`."""
        pil_frames = self._to_pil_frames(frame_list, stack_frames)
        if isinstance(max_slice_nums, int):
            slice_limits = [int(max_slice_nums)] * len(pil_frames)
        else:
            slice_limits = [int(x) for x in max_slice_nums]
            if len(slice_limits) != len(pil_frames):
                raise ValueError(
                    f"max_slice_nums list length ({len(slice_limits)}) must match frame_list length ({len(pil_frames)})."
                )
        base_facts = visual_facts(self.cache_path, "image", beside_a_video=False)
        supports_slices = takes(base_facts, "max_slices")
        all_embeds: List[Tensor] = []
        slice_counts: List[int] = []
        for frame, max_s in zip(pil_frames, slice_limits):
            buf = io.BytesIO()
            frame.save(buf, format="PNG")
            buf.seek(0)
            detail = {"max_slices": max_s} if supports_slices else None
            vis: Visual = read_visual(self.cache_path, "image", buf, detail=detail)
            vec = self._to_dev(visual_vectors(self.flow, self.vlm_contract, [vis]).main, self.lm_dtype)
            per_slice = int(vis.facts.get("image_seq_length", 64))
            n_slices = max(1, int(vec.shape[1]) // per_slice)
            for s_idx in range(n_slices):
                all_embeds.append(vec[:, s_idx * per_slice : (s_idx + 1) * per_slice, :])
            slice_counts.append(n_slices)
        return all_embeds, slice_counts

    # ------------------------------------------------------------------
    # Incremental TTS voice code generation
    # ------------------------------------------------------------------

    def _build_tts_condition(self, voice_items: Sequence[Tuple[int, Any, bool]]) -> Tensor:
        c_temb = str(speech_require(self.speech_comps, "text_embedding", "speech components"))
        c_hproj = str(speech_require(self.speech_comps, "hidden_projection", "speech components"))
        audio_bos_id = int(speech_require(self.speech_contract, "audio_bos_token_id", "flow.speech"))
        norm_proj = bool(speech_require(self.speech_contract, "normalize_projected_hidden", "flow.speech"))

        audio_bos = self._run_comp(c_temb, input=self._from_np(np.asarray([[audio_bos_id]], dtype=np.int64), DType.int64))
        audio_bos = audio_bos[0] if isinstance(audio_bos, tuple) else audio_bos
        if not voice_items:
            return self._to_dev(audio_bos, self.tts_dtype)

        tok_ids = [int(item[0]) for item in voice_items]
        hiddens = [self._to_dev(item[1]).reshape((-1, int(item[1].shape[-1]))) for item in voice_items]
        text_emb = self._run_comp(c_temb, input=self._from_np(np.asarray([tok_ids], dtype=np.int64), DType.int64))
        text_emb = text_emb[0] if isinstance(text_emb, tuple) else text_emb
        proj = self._run_comp(c_hproj, audio_features=nbxtensor.cat(hiddens, dim=0))
        proj = proj[0] if isinstance(proj, tuple) else proj
        if len(proj.shape) == 2:
            proj = proj.unsqueeze(0)
        if norm_proj:
            p_np = proj.to(DType.float32).numpy()
            norms = np.linalg.norm(p_np, axis=-1, keepdims=True)
            proj = self._from_np(p_np / np.maximum(norms, 1e-12), self.tts_dtype)
        merged = self._to_dev(text_emb, self.tts_dtype) + self._to_dev(proj, self.tts_dtype)
        return nbxtensor.cat([merged, self._to_dev(audio_bos, self.tts_dtype)], dim=1)

    def _run_tts_chunk(
        self,
        condition: Tensor,
        *,
        start_pos: int,
        min_new_tokens: int,
        max_new_tokens: int,
        temperature: float,
        repetition_penalty: float,
    ) -> List[int]:
        c_head = str(speech_require(self.speech_comps, "codec_head", "speech components"))
        c_cemb = str(speech_require(self.speech_comps, "codec_embedding", "speech components"))
        codec_eos = int(speech_require(self.speech_contract, "codec_eos_token_id", "flow.speech"))
        cond_len = int(condition.shape[1])

        def _step_logits(t_idx: int, prev_code: Optional[int]) -> np.ndarray:
            if t_idx == 0:
                hidden = self._tts_forward_embeds(condition, start_pos=start_pos)
            else:
                code_emb = self._run_comp(
                    c_cemb, input=self._from_np(np.asarray([[int(prev_code)]], dtype=np.int64), DType.int64)
                )
                code_emb = code_emb[0] if isinstance(code_emb, tuple) else code_emb
                hidden = self._tts_forward_embeds(code_emb, start_pos=start_pos + cond_len + t_idx - 1)
            logits = self._run_comp(c_head, input=hidden[:, -1:, :])
            logits = logits[0] if isinstance(logits, tuple) else logits
            return np.asarray(logits.to(DType.float32).numpy(), dtype=np.float32).reshape(-1)

        return run_voice_chunk(
            _step_logits,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            eos_token_id=codec_eos,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            repetition_window=self.contract.voice.repetition_window,
            rng=self._rng,
        )

    # ------------------------------------------------------------------
    # Sliding window execution (`basic` and `context`)
    # ------------------------------------------------------------------

    def _apply_window_action(self, action: Optional[Union[BasicEvictionPlan, ContextRebuildPlan]]) -> None:
        if action is None:
            return
        interceptor = self._ensure_llm_kv()
        if isinstance(action, BasicEvictionPlan):
            interceptor.evict_span(action.start, action.count, rotary=self._llm_rotary)
            return
        if isinstance(action, ContextRebuildPlan):
            for uid in action.dropped_unit_ids:
                self._context_unit_embeds.pop(uid, None)
            if self._context_prefix_branch is None:
                return
            interceptor.use_branch(interceptor.clone_branch(self._context_prefix_branch))
            mid_ids = list(action.previous_token_ids) + list(action.suffix_token_ids)
            if mid_ids:
                self._llm_forward_embeds(self._embed_llm_tokens(mid_ids), return_logits=False)
            for uid in action.kept_unit_ids:
                for emb_np in self._context_unit_embeds.get(uid, ()):
                    self._llm_forward_embeds(self._from_np(emb_np, self.lm_dtype), return_logits=False)

    # ------------------------------------------------------------------
    # Full-duplex public API
    # ------------------------------------------------------------------

    def _prefill_system_prompt(self, opts: Any, llm_kv: Any, heard_wave: Optional[np.ndarray]) -> None:
        assert self._session is not None
        sp = self.contract.system_prompt
        prefix_text = f"{sp.before}{opts.system_prompt_text}"
        if heard_wave is not None:
            prefix_text = f"{prefix_text}{sp.before_voice}"
        prefix_ids = self._encode_text(prefix_text)
        if prefix_ids:
            self._llm_forward_embeds(self._embed_llm_tokens(prefix_ids), return_logits=False)
        if heard_wave is not None:
            self._llm_forward_embeds(self._encode_heard_audio_whole(heard_wave), return_logits=False)
            suffix_text = f"{sp.after_voice}{sp.after}"
        else:
            suffix_text = sp.after

        prefix_len = self._kv_len(llm_kv)
        suffix_ids = self._encode_text(suffix_text)
        if opts.window_mode == "context":
            self._context_prefix_branch = llm_kv.clone_branch(llm_kv.branch_state())
            self._session.window.register_system_prompt(
                prefix_len + len(suffix_ids), prefix_length=prefix_len, suffix_token_ids=suffix_ids
            )
            if suffix_ids:
                self._llm_forward_embeds(self._embed_llm_tokens(suffix_ids), return_logits=False)
        else:
            if suffix_ids:
                self._llm_forward_embeds(self._embed_llm_tokens(suffix_ids), return_logits=False)
            self._session.window.register_system_prompt(self._kv_len(llm_kv))

    def prepare(
        self,
        *,
        system_prompt: Optional[str] = None,
        ref_audio_path: Optional[str] = None,
        ref_audio_pcm: Optional[np.ndarray] = None,
        ref_audio_sr: Optional[int] = None,
        vocoder_ref_audio_path: Optional[str] = None,
        vocoder_ref_audio_pcm: Optional[np.ndarray] = None,
        vocoder_ref_audio_sr: Optional[int] = None,
        overrides: Optional[Mapping[str, Any]] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        ov = dict(overrides or {})
        if system_prompt is not None:
            ov["system_prompt"] = system_prompt
        if ref_audio_path is not None:
            ov["ref_audio_path"] = ref_audio_path
        if vocoder_ref_audio_path is not None:
            ov["vocoder_voice_audio"] = vocoder_ref_audio_path

        self._rng = np.random.default_rng(0 if seed is None else int(seed))
        self._session = FullDuplexSession(
            self.contract, ov, sample_rate=self.input_sample_rate, n_fft=self.n_fft,
            hop_length=self.hop_length, n_mels=self.n_mels, special_token_ids=self._special_token_ids,
            previous_marker_token_ids=self._previous_marker_ids, rng=self._rng,
        )
        opts = self._session.options
        llm_kv = self._ensure_llm_kv()
        llm_kv.reset()
        if self._tts_kv is not None:
            self._tts_kv.reset()
        self._apm_key_cache, self._apm_val_cache = self._empty_apm_cache()
        self._pending_unit_len, self._pending_unit_embeds = 0, []
        self._context_prefix_branch = None
        self._context_unit_embeds.clear()

        heard_path = ref_audio_path or (opts.heard_voice_audio if isinstance(opts.heard_voice_audio, str) else None)
        heard_wave = load_audio_from_path_or_pcm(
            path=heard_path, pcm=ref_audio_pcm, sr=ref_audio_sr,
            target_sr=self.input_sample_rate, cache_path=self.cache_path,
        )
        self._prefill_system_prompt(opts, llm_kv, heard_wave)

        voc_path = vocoder_ref_audio_path or (
            opts.vocoder_voice_audio if isinstance(opts.vocoder_voice_audio, str) else None
        )
        voc_pcm, voc_sr = vocoder_ref_audio_pcm, vocoder_ref_audio_sr
        if voc_path is None and voc_pcm is None:
            voc_path, voc_pcm, voc_sr = heard_path, ref_audio_pcm, ref_audio_sr

        self._token2wav_ready = False
        if opts.generate_audio:
            self._token2wav_ready = self._vocoder.setup_cache(
                self._session.token2wav, path=voc_path, pcm=voc_pcm, sr=voc_sr, n_timesteps=opts.n_timesteps
            )
        return {
            "prepared": True,
            "system_preserve_length": self._session.window.system_preserve_length,
            "token2wav_ready": self._token2wav_ready,
            "input_sample_rate": int(self.input_sample_rate),
            "output_sample_rate": int(self.output_sample_rate),
            "unit_ms": int(opts.unit_ms),
            "first_unit_ms": int(opts.first_unit_ms),
        }

    def _execute_prefill_ops(
        self, ops: Sequence[Any], img_embeds: Sequence[Tensor], mel_plan: Optional[MelChunkPlan], record_ctx: bool
    ) -> Tuple[int, List[np.ndarray], Optional[np.ndarray]]:
        unit_len, unit_embeds, pending_logits = 0, [], None
        for op in ops:
            if op.kind == "token":
                emb = self._embed_llm_tokens([int(op.payload)])
            elif op.kind in ("image", "slice"):
                emb = img_embeds[int(op.payload)]
            elif op.kind == "audio":
                assert mel_plan is not None
                emb, self._apm_key_cache, self._apm_val_cache = self._encode_audio_plan(
                    mel_plan, self._apm_key_cache, self._apm_val_cache
                )
            elif op.kind == "text":
                emb = self._embed_llm_tokens(op.payload)
            else:
                raise ValueError(f"Unknown prefill op kind: {op.kind!r}")
            _, logits_np = self._llm_forward_embeds(emb, return_logits=op.return_logits)
            unit_len += int(emb.shape[1])
            if record_ctx:
                unit_embeds.append(emb.to(DType.float32).numpy())
            if op.return_logits and logits_np is not None:
                pending_logits = logits_np
        return unit_len, unit_embeds, pending_logits

    def streaming_prefill(
        self,
        *,
        audio_waveform: Optional[np.ndarray] = None,
        frame_list: Optional[Sequence[Any]] = None,
        text_list: Optional[Sequence[str]] = None,
        max_slice_nums: Optional[Union[int, Sequence[int]]] = None,
        stack_frames: int = 1,
    ) -> Dict[str, Any]:
        if self._session is None:
            self.prepare()
        assert self._session is not None
        if self._session.session_stop or self._session.break_event:
            return {"success": False, "reason": "stopped_or_broken"}

        has_frames = frame_list is not None and len(frame_list) > 0
        has_audio = audio_waveform is not None and len(audio_waveform) > 0
        has_text = text_list is not None and len(text_list) > 0
        if not (has_frames or has_audio or has_text):
            return {"success": False, "reason": "empty_input"}

        mel_plan: Optional[MelChunkPlan] = None
        if has_audio:
            mel_plan = self._session.mel_extractor.push_duplex_audio(np.asarray(audio_waveform, dtype=np.float32))
            if mel_plan is None and not has_frames and not has_text:
                return {"success": False, "reason": "buffering_audio"}

        img_embeds, slice_counts = ([], [])
        if has_frames:
            ms = self._session.options.max_slice_nums if max_slice_nums is None else max_slice_nums
            img_embeds, slice_counts = self._encode_frame_list(frame_list, max_slice_nums=ms, stack_frames=int(stack_frames))
        text_ids = self._encode_text("".join(str(x) for x in text_list)) if has_text else []
        ops = self._session.build_unit_prefill_plan(
            image_slice_counts=slice_counts, has_audio=mel_plan is not None, text_token_ids=text_ids,
            image_start_token_id=self._image_start_id, image_end_token_id=self._image_end_id,
            slice_start_token_id=self._slice_start_id, slice_end_token_id=self._slice_end_id,
        )
        unit_len, unit_embeds, pending_logits = self._execute_prefill_ops(
            ops, img_embeds, mel_plan, self._session.options.window_mode == "context"
        )
        self._session.pending_logits = pending_logits
        self._pending_unit_len = unit_len
        self._pending_unit_type = (
            "omni" if (has_frames and mel_plan is not None)
            else ("vision" if has_frames else ("audio" if mel_plan is not None else "text"))
        )
        self._pending_unit_embeds = unit_embeds
        return {"success": True, "prefill_tokens": unit_len}

    def _synthesize_unit_audio(self, result: FullDuplexUnitResult) -> FullDuplexUnitResult:
        assert self._session is not None
        tts_cond = self._build_tts_condition(result.voice_items)
        codes = self._run_tts_chunk(
            tts_cond,
            start_pos=self._session.tts_text_start_pos,
            min_new_tokens=result.tts_min_new_tokens,
            max_new_tokens=result.tts_max_new_tokens,
            temperature=self._session.options.tts_temperature,
            repetition_penalty=self._session.options.tts_repetition_penalty,
        )
        wav = self._vocoder.run_tokens(
            self._session.token2wav,
            codes,
            is_last_chunk=result.end_of_turn,
            force_flush=result.force_flush,
            n_timesteps=self._session.options.n_timesteps,
        )
        if result.end_of_turn and self._tts_kv is not None:
            self._tts_kv.reset()
        self._session.advance_tts_state(
            condition_len=int(tts_cond.shape[1]),
            generated_codes_count=len(codes),
            end_of_turn=result.end_of_turn,
        )
        return FullDuplexUnitResult(
            is_listen=result.is_listen, end_of_turn=result.end_of_turn, token_ids=result.token_ids,
            voice_items=result.voice_items, fed_token_ids=result.fed_token_ids, audio_waveform=wav,
            force_flush=result.force_flush, tts_min_new_tokens=result.tts_min_new_tokens,
            tts_max_new_tokens=result.tts_max_new_tokens, window_action=result.window_action,
        )

    def streaming_generate(
        self,
        *,
        overrides: Optional[Mapping[str, Any]] = None,
        generate_audio: Optional[bool] = None,
    ) -> FullDuplexUnitResult:
        if self._session is None:
            raise RuntimeError("ZERO FALLBACK: call prepare() before streaming_generate().")
        if overrides:
            self._session.options = resolve_full_duplex_options(self.contract, overrides)
        want_audio = self._session.options.generate_audio if generate_audio is None else bool(generate_audio)
        record_ctx = self._session.options.window_mode == "context"
        gen_embeds: List[np.ndarray] = []

        def _step_fn(tok_id: int, need_logits: bool) -> Tuple[Optional[np.ndarray], Tensor]:
            emb = self._embed_llm_tokens([tok_id])
            if record_ctx:
                gen_embeds.append(emb.to(DType.float32).numpy())
            hidden, logits_np = self._llm_forward_embeds(emb, return_logits=need_logits)
            return logits_np, hidden[:, -1:, :]

        result = self._session.step_generate(
            self._session.pending_logits, _step_fn,
            prefill_unit_len=self._pending_unit_len, unit_type=self._pending_unit_type, rng=self._rng,
        )
        if record_ctx and self._session.window.unit_history:
            last_uid = int(self._session.window.unit_history[-1]["unit_id"])
            self._context_unit_embeds[last_uid] = [*self._pending_unit_embeds, *gen_embeds]
        self._pending_unit_len, self._pending_unit_embeds = 0, []
        self._apply_window_action(result.window_action)
        if result.is_listen or not want_audio:
            return result
        return self._synthesize_unit_audio(result)

    def push_unit(
        self,
        *,
        audio_waveform: Optional[np.ndarray] = None,
        frame_list: Optional[Sequence[Any]] = None,
        text_list: Optional[Sequence[str]] = None,
        max_slice_nums: Optional[Union[int, Sequence[int]]] = None,
        stack_frames: int = 1,
        overrides: Optional[Mapping[str, Any]] = None,
        generate_audio: Optional[bool] = None,
    ) -> FullDuplexUnitResult:
        self.streaming_prefill(
            audio_waveform=audio_waveform, frame_list=frame_list, text_list=text_list,
            max_slice_nums=max_slice_nums, stack_frames=stack_frames,
        )
        return self.streaming_generate(overrides=overrides, generate_audio=generate_audio)

    def set_break_event(self) -> None:
        if self._session is not None:
            self._session.set_break_event()
        if self._tts_kv is not None:
            self._tts_kv.reset()

    def clear_break_event(self) -> None:
        if self._session is not None:
            self._session.clear_break_event()
            self._session.clear_session_stop()

    def set_session_stop(self) -> None:
        if self._session is not None:
            self._session.set_session_stop()
        if self._tts_kv is not None:
            self._tts_kv.reset()

    def reset(self, *, reset_token2wav_cache: bool = True) -> None:
        if self._session is not None:
            self._session.reset()
            self._session.clear_session_stop()
            if not reset_token2wav_cache:
                self._session.token2wav.reset_for_new_turn()
        if self._llm_kv is not None:
            self._llm_kv.reset()
        if self._tts_kv is not None:
            self._tts_kv.reset()
        self._apm_key_cache, self._apm_val_cache = self._empty_apm_cache()
        self._pending_unit_len, self._pending_unit_embeds = 0, []
        self._context_prefix_branch = None
        self._context_unit_embeds.clear()

    def close(self) -> None:
        self.reset(reset_token2wav_cache=True)
        self._session = None
        for sid in list(self._hd_kv_branches):
            self._hd_manager.drop_session(sid)
        self._hd_kv_branches.clear()
        self._hd_apm_caches.clear()
        self._hd_snapshots.clear()
        self._hd_vocoder_ready.clear()
        if not self.ctx.persistent_mode:
            release_flow_memory(self.dev)

    def _write_offline_output(
        self,
        *,
        input_path: str,
        output_path: str,
        has_video: bool,
        audio_chunks: Sequence[np.ndarray],
        unit_records: List[Dict[str, Any]],
        opts: Any,
    ) -> Dict[str, Any]:
        from neurobrix.core.flow import duplex_media

        full_audio = np.concatenate(audio_chunks) if audio_chunks else np.zeros(0, dtype=np.float32)
        if has_video and str(output_path).lower().endswith(".mp4"):
            media_path, json_path = duplex_media.write_duplex_mp4_output(
                output_path, source_video_path=input_path, audio=full_audio,
                sample_rate=self.output_sample_rate, units=unit_records,
                unit_ms=opts.unit_ms, first_unit_ms=opts.first_unit_ms,
            )
        else:
            media_path, json_path = duplex_media.write_duplex_wav_output(
                output_path, audio=full_audio, sample_rate=self.output_sample_rate, units=unit_records,
                unit_ms=opts.unit_ms, first_unit_ms=opts.first_unit_ms,
            )
        return {
            "input_path": str(input_path), "output_path": str(media_path),
            "sidecar_path": str(json_path), "sample_rate": self.output_sample_rate,
            "has_video": bool(has_video), "units": unit_records,
        }

    def run_offline_duplex(
        self,
        *,
        input_path: str,
        output_path: str,
        ref_audio_path: Optional[str] = None,
        system_prompt: Optional[str] = None,
        overrides: Optional[Mapping[str, Any]] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run an offline audio/video file through the full-duplex pipeline via `duplex_media.py`."""
        from neurobrix.core.flow import duplex_media

        self.prepare(system_prompt=system_prompt, ref_audio_path=ref_audio_path, overrides=overrides, seed=seed)
        assert self._session is not None
        opts = self._session.options
        chunks, has_video = duplex_media.extract_duplex_media_chunks(
            input_path, sample_rate=self.input_sample_rate,
            first_unit_ms=opts.first_unit_ms, unit_ms=opts.unit_ms,
        )
        unit_records: List[Dict[str, Any]] = []
        audio_chunks: List[np.ndarray] = []
        t_cursor = 0.0
        for chunk in chunks:
            res = self.push_unit(audio_waveform=chunk.audio, frame_list=chunk.frames if chunk.frames else None)
            if res.audio_waveform is not None and res.audio_waveform.size > 0:
                audio_chunks.append(res.audio_waveform)
            unit_records.append({
                "index": int(chunk.index), "t_start": round(t_cursor, 4),
                "t_end": round(t_cursor + float(chunk.duration_s), 4),
                "is_listen": bool(res.is_listen), "end_of_turn": bool(res.end_of_turn),
                "token_ids": list(res.token_ids), "text": self.decode_ids(res.token_ids),
                "audio_samples": int(res.audio_waveform.size) if res.audio_waveform is not None else 0,
            })
            t_cursor += float(chunk.duration_s)
        return self._write_offline_output(
            input_path=input_path, output_path=output_path, has_video=has_video,
            audio_chunks=audio_chunks, unit_records=unit_records, opts=opts,
        )

    # ------------------------------------------------------------------
    # Half-duplex public API (`session_id`)
    # ------------------------------------------------------------------

    def _activate_hd_branch(self, session_id: str) -> HalfDuplexSession:
        llm_kv = self._ensure_llm_kv()
        if session_id not in self._hd_kv_branches:
            self._hd_kv_branches[session_id] = llm_kv.new_branch()
        llm_kv.use_branch(self._hd_kv_branches[session_id])
        return self._hd_manager.get_or_create(session_id, rng=self._rng)

    def half_duplex_prefill(
        self,
        *,
        session_id: str,
        audio_waveform: Optional[np.ndarray] = None,
        frame_list: Optional[Sequence[Any]] = None,
        text_list: Optional[Sequence[str]] = None,
        is_last_chunk: bool = False,
        max_slice_nums: Optional[Union[int, Sequence[int]]] = None,
        stack_frames: int = 1,
        ref_audio_path: Optional[str] = None,
        ref_audio_pcm: Optional[np.ndarray] = None,
        ref_audio_sr: Optional[int] = None,
        overrides: Optional[Mapping[str, Any]] = None,
        omni_mode: bool = False,
        use_tts_template: bool = True,
        enable_thinking: bool = False,
    ) -> Dict[str, Any]:
        ov = dict(overrides or {})
        ov.setdefault("is_last_chunk", is_last_chunk)
        ov.setdefault("omni_mode", omni_mode)
        ov.setdefault("use_tts_template", use_tts_template)
        ov.setdefault("enable_thinking", enable_thinking)
        sess = self._hd_manager.get_or_create(session_id, ov, rng=self._rng)
        self._activate_hd_branch(session_id)

        if sess.options.generate_audio and not self._hd_vocoder_ready.get(session_id, False):
            self._hd_vocoder_ready[session_id] = self._vocoder.setup_cache(
                sess.token2wav, path=ref_audio_path, pcm=ref_audio_pcm, sr=ref_audio_sr,
                n_timesteps=self.contract.n_timesteps,
            )
        prefilled = 0
        if frame_list:
            ms = 1 if max_slice_nums is None else max_slice_nums
            img_embeds, _ = self._encode_frame_list(frame_list, max_slice_nums=ms, stack_frames=int(stack_frames))
            for emb in img_embeds:
                self._llm_forward_embeds(emb, return_logits=False)
                prefilled += int(emb.shape[1])
        if audio_waveform is not None and len(audio_waveform) > 0:
            plan = sess.mel_extractor.push_half_duplex_audio(
                np.asarray(audio_waveform, dtype=np.float32), is_last_chunk=bool(is_last_chunk)
            )
            k_c, v_c = self._hd_apm_caches.get(session_id, (None, None))
            aud_emb, k_c, v_c = self._encode_audio_plan(plan, k_c, v_c)
            self._hd_apm_caches[session_id] = (k_c, v_c)
            self._llm_forward_embeds(aud_emb, return_logits=False)
            prefilled += int(aud_emb.shape[1])
        if text_list:
            txt_ids = self._encode_text("".join(str(x) for x in text_list))
            if txt_ids:
                self._llm_forward_embeds(self._embed_llm_tokens(txt_ids), return_logits=False)
                prefilled += len(txt_ids)
        chunk_type = "system" if sess.cache_len == 0 and sess.next_round_id == 0 else "user"
        sess.register_chunk(prefilled, chunk_type, round_id=sess.next_round_id)
        return {"session_id": session_id, "prefill_tokens": prefilled, "cache_len": sess.cache_len}

    def _handle_hd_snapshots(
        self, session_id: str, sess: HalfDuplexSession, llm_kv: Any, enable: bool, restore: bool
    ) -> None:
        if restore and session_id in self._hd_snapshots:
            snap = self._hd_snapshots.pop(session_id)
            sess.restore_speculative_snapshot()
            llm_kv.use_branch(snap["kv_branch"])
            self._hd_kv_branches[session_id] = snap["kv_branch"]
            k_np, v_np = snap["apm_cache"]
            self._hd_apm_caches[session_id] = (
                None if k_np is None else self._from_np(k_np, self._apm_dtype),
                None if v_np is None else self._from_np(v_np, self._apm_dtype),
            )
            sess.token2wav.flow_cache_live = copy.deepcopy(snap["flow_cache_live"])
            sess.token2wav.hift_cache_live = copy.deepcopy(snap["hift_cache_live"])
            sess.token2wav.token2wav_buffer = list(snap["token2wav_buffer"])
        if enable:
            sess.save_speculative_snapshot()
            k_c, v_c = self._hd_apm_caches.get(session_id, (None, None))
            self._hd_snapshots[session_id] = {
                "kv_branch": llm_kv.clone_branch(llm_kv.branch_state()),
                "apm_cache": (
                    None if k_c is None else k_c.to(DType.float32).numpy(),
                    None if v_c is None else v_c.to(DType.float32).numpy(),
                ),
                "flow_cache_live": copy.deepcopy(sess.token2wav.flow_cache_live),
                "hift_cache_live": copy.deepcopy(sess.token2wav.hift_cache_live),
                "token2wav_buffer": list(sess.token2wav.token2wav_buffer),
            }

    def _run_hd_chunk(
        self,
        sess: HalfDuplexSession,
        logits_np: Optional[np.ndarray],
        chunk_len: int,
        forced_row: Optional[Tuple[int, ...]],
        eos_ids: Sequence[int],
        eos_set: set,
    ) -> Tuple[List[int], List[Tuple[int, Tensor, bool]], Optional[np.ndarray], Optional[str], bool]:
        chunk_ids: List[int] = []
        voice_items: List[Tuple[int, Tensor, bool]] = []
        finish_reason: Optional[str] = None
        finished = False
        for step_in_chunk in range(chunk_len):
            if forced_row is not None:
                tok = int(forced_row[step_in_chunk])
            else:
                assert logits_np is not None
                tok, _ = score_half_duplex_logits(
                    logits_np,
                    forbidden_token_ids=self.contract.half_duplex.forbidden_token_ids,
                    prev_token_ids=sess.generated_token_ids,
                    current_chunk_token_ids=chunk_ids,
                    terminator_ids=eos_ids,
                    repetition_penalty=sess.options.repetition_penalty,
                    repetition_window=self.contract.half_duplex.repetition_window,
                    length_penalty=sess.options.length_penalty,
                    temperature=1.0 if sess.options.temperature is None else sess.options.temperature,
                    do_sample=sess.options.do_sample,
                    top_k=sess.options.top_k,
                    top_p=sess.options.top_p,
                    rng=self._rng,
                )
            is_eos = tok in eos_set
            hidden, logits_np = self._llm_forward_embeds(self._embed_llm_tokens([tok]), return_logits=not is_eos)
            sess.register_chunk(1, "assistant", round_id=sess.next_round_id)
            sess.generated_token_ids.append(tok)
            if is_eos:
                finish_reason, finished = "stop", True
                break
            chunk_ids.append(tok)
            voice_items.append((tok, hidden[:, -1:, :], False))
        return chunk_ids, voice_items, logits_np, finish_reason, finished

    def _synthesize_hd_chunk(
        self, sess: HalfDuplexSession, voice_items: Sequence[Tuple[int, Any, bool]],
        tts_pos: int, chunk_idx: int, is_last: bool
    ) -> Tuple[Optional[np.ndarray], int]:
        if not (sess.options.generate_audio and (voice_items or is_last)):
            return None, tts_pos
        tts_cond = self._build_tts_condition(voice_items)
        codes = self._run_tts_chunk(
            tts_cond, start_pos=tts_pos,
            min_new_tokens=0 if is_last else self.contract.voice.min_new_tokens,
            max_new_tokens=self.contract.voice.max_new_tokens,
            temperature=self.contract.voice.temperature,
            repetition_penalty=self.contract.voice.repetition_penalty,
        )
        wav = self._vocoder.run_tokens(
            sess.token2wav, codes, is_last_chunk=is_last,
            force_flush=(chunk_idx == 0), n_timesteps=self.contract.n_timesteps,
        )
        return wav, tts_pos + int(tts_cond.shape[1]) + len(codes)

    def half_duplex_generate(
        self,
        *,
        session_id: str,
        generate_audio: bool = True,
        overrides: Optional[Mapping[str, Any]] = None,
        teacher_forcing_text: Optional[str] = None,
        enable_speculative_snapshot: bool = False,
        restore_speculative_snapshot: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        ov = dict(overrides or {})
        ov["generate_audio"] = generate_audio
        if teacher_forcing_text is not None:
            ov["teacher_forcing"] = teacher_forcing_text
        ov["enable_speculative_snapshot"] = enable_speculative_snapshot
        ov["restore_speculative_snapshot"] = restore_speculative_snapshot

        sess = self._hd_manager.get_or_create(session_id, ov, rng=self._rng)
        llm_kv = self._ensure_llm_kv()
        self._activate_hd_branch(session_id)
        self._handle_hd_snapshots(session_id, sess, llm_kv, enable_speculative_snapshot, restore_speculative_snapshot)

        eos_raw = facts_of(self.tokenizer, "duplex_hd (triton)").require("eos_token_id")
        eos_ids = (list(eos_raw) if isinstance(eos_raw, (list, tuple)) else [int(eos_raw)]) + [
            self.contract.tokens.turn_eos
        ]
        eos_set = set(int(x) for x in eos_ids)
        forced = sess.teacher_forcing_chunks(self._encode_text(sess.options.teacher_forcing)) if sess.options.teacher_forcing else None
        schedule = tuple(len(c) for c in forced) if forced is not None else sess.chunk_schedule(sess.options.max_tokens)

        _, logits_np = self._llm_forward_embeds(self._embed_llm_tokens([self.contract.tokens.tts_bos]), return_logits=True)
        sess.register_chunk(1, "assistant", round_id=sess.next_round_id)
        tts_pos = 0
        if self._tts_kv is not None:
            self._tts_kv.reset()

        for chunk_idx, chunk_len in enumerate(schedule):
            chunk_ids, voice_items, logits_np, finish_reason, finished = self._run_hd_chunk(
                sess, logits_np, chunk_len, forced[chunk_idx] if forced is not None else None, eos_ids, eos_set
            )
            is_last = finished or (chunk_idx == len(schedule) - 1)
            if is_last and finish_reason is None:
                finish_reason = "length"
            wav, tts_pos = self._synthesize_hd_chunk(sess, voice_items, tts_pos, chunk_idx, is_last)
            yield {
                "text": self.decode_ids(chunk_ids), "audio": wav,
                "sample_rate": self.output_sample_rate, "finish_reason": finish_reason, "chunk_index": chunk_idx,
            }
            if finished:
                break

        sess.finalize_round()
        eviction = sess.enforce_window()
        if eviction is not None:
            llm_kv.evict_span(eviction.start, eviction.count, rotary=self._llm_rotary)
        if self._tts_kv is not None:
            self._tts_kv.reset()

    def half_duplex_reset(self, *, session_id: str, reset_token2wav_cache: bool = False) -> None:
        self._hd_manager.reset_session(session_id, reset_token2wav_cache=reset_token2wav_cache)
        self._hd_kv_branches.pop(session_id, None)
        self._hd_apm_caches.pop(session_id, None)
        self._hd_snapshots.pop(session_id, None)
        if reset_token2wav_cache:
            self._hd_vocoder_ready.pop(session_id, None)
        if self._tts_kv is not None:
            self._tts_kv.reset()
