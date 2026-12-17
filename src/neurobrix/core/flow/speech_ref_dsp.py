"""Pure-Python multi-encoder reference-audio DSP contract helpers (zero Torch, zero librosa).

Shared by `pytorch/core/flow/{tts_llm,speech_cfm}.py` and `triton/flow/{tts_llm,speech_cfm}.py`.
Reads per-encoder DSP blocks declared in `topology.flow.speech`:
  - `voice_encoder_dsp` (e.g. `ve_linear_mel`)
  - `speaker_encoder_dsp` (e.g. `kaldi_fbank`)
  - `speech_tokenizer_dsp` (e.g. `whisper_log_mel` + optional `t3_cond_prompt_len`)
Falls back cleanly to `topology.flow.speech.vocoder` for existing mono-DSP containers.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np


def resolve_encoder_dsp(sp_cfg: Optional[Mapping[str, Any]], dsp_key: str) -> Dict[str, Any]:
    """Return per-encoder DSP block from `topology.flow.speech`, else mono-DSP `vocoder` block."""
    if not isinstance(sp_cfg, Mapping):
        return {}
    block = sp_cfg.get(dsp_key)
    if isinstance(block, Mapping) and block:
        return dict(block)
    voc = sp_cfg.get("vocoder")
    return dict(voc) if isinstance(voc, Mapping) else {}


def _ordered_graph_inputs(dag: Optional[Mapping[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    """Return declared `(input_name, tensor_meta)` pairs in graph declaration order."""
    if not isinstance(dag, Mapping):
        return []
    tensors = dag.get("tensors") or {}
    in_ids = dag.get("input_tensor_ids") or []
    seen = set()
    out: List[Tuple[str, Dict[str, Any]]] = []
    for tid in in_ids:
        meta = tensors.get(tid) or {}
        name = str(meta.get("input_name") or (tid[len("input::"):] if str(tid).startswith("input::") else tid))
        if name not in seen:
            seen.add(name)
            out.append((name, meta))
    for tid, meta in tensors.items():
        if not isinstance(meta, Mapping):
            continue
        iname = meta.get("input_name")
        if not iname and str(tid).startswith("input::"):
            iname = str(tid)[len("input::"):]
        if iname and str(iname) not in seen:
            seen.add(str(iname))
            out.append((str(iname), dict(meta)))
    return out


def extract_graph_audio_inputs(
    wav_path: str,
    dag: Optional[Mapping[str, Any]],
    dsp_cfg: Mapping[str, Any],
) -> List[Tuple[str, np.ndarray, str]]:
    """Build 1 or 2 named numpy inputs for a reference-audio encoder graph from its declared DSP block."""
    from neurobrix.core.module.audio import mel_dsp
    from neurobrix.core.flow.speech_cfm import extract_graph_audio_input

    dsp_type = str(dsp_cfg.get("type") or "").strip().lower()
    if not dsp_type:
        return [extract_graph_audio_input(wav_path, dict(dag or {}), dict(dsp_cfg))]

    inputs = _ordered_graph_inputs(dag)
    if not inputs:
        raise RuntimeError(f"ZERO FALLBACK: reference encoder graph declares no named input tensor for DSP {dsp_type!r}.")
    in0_name, in0_meta = inputs[0]
    in0_dtype = str(in0_meta.get("dtype") or "float32")

    if dsp_type == "ve_linear_mel":
        arr = mel_dsp.ve_linear_mel_partials_np(wav_path, dict(dsp_cfg))
        return [(in0_name, arr, in0_dtype)]

    if dsp_type == "kaldi_fbank":
        arr = mel_dsp.kaldi_fbank_np(wav_path, dict(dsp_cfg))
        return [(in0_name, arr, in0_dtype)]

    if dsp_type == "whisper_log_mel":
        mel, n_frames = mel_dsp.whisper_log_mel_ref_np(wav_path, dict(dsp_cfg))
        res: List[Tuple[str, np.ndarray, str]] = [(in0_name, mel, in0_dtype)]
        if len(inputs) >= 2:
            in1_name, in1_meta = inputs[1]
            in1_dtype = str(in1_meta.get("dtype") or "int32")
            np_dt = np.int64 if "64" in in1_dtype else np.int32
            res.append((in1_name, np.asarray([n_frames], dtype=np_dt), in1_dtype))
        return res

    raise RuntimeError(f"ZERO FALLBACK: unknown reference-audio DSP type {dsp_type!r}.")


def align_prompt_mel_and_tokens(
    pmel_2d: np.ndarray,
    ptoks_2d: np.ndarray,
    up_rate: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Align `prompt_mel` [T_mel, M] and `prompt_tokens` [B, T_tok] so `T_mel == up_rate * T_tok`."""
    if up_rate is None or int(up_rate) <= 0:
        return pmel_2d, ptoks_2d
    rate = int(up_rate)
    tok_len = min(int(ptoks_2d.shape[1]), int(pmel_2d.shape[0]) // rate)
    if tok_len <= 0:
        raise RuntimeError(
            f"ZERO FALLBACK: reference audio too short to align prompt_mel {pmel_2d.shape} "
            f"with prompt_tokens {ptoks_2d.shape} at up_rate={rate}."
        )
    return (
        np.ascontiguousarray(pmel_2d[: tok_len * rate, :]),
        np.ascontiguousarray(ptoks_2d[:, :tok_len]),
    )


def l2_mean_partials_np(embeds: np.ndarray) -> np.ndarray:
    """Average partial embeddings `[N, D]` across axis 0 and L2-normalize to `[1, D]`."""
    arr = np.asarray(embeds, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    mean_v = arr.mean(axis=0, keepdims=True)
    norm = float(np.linalg.norm(mean_v))
    if norm > 1e-12:
        mean_v = mean_v / norm
    return np.ascontiguousarray(mean_v, dtype=np.float32)
