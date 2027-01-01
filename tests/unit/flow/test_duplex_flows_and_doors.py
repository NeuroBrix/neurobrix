"""CPU parity, streaming vocoder, door integration, and mutant-killing tests for
full-duplex & half-duplex flows and doors (Card #4095).

Covers:
1. Branch separation (RL 1 / RL 2), public `nbxtensor` API only, zero model
   names, and zero hardcoded sample rates across all new duplex `src/` modules.
2. Two-chunk streaming vocoder proof (`flow_encoder_stream -> flow_dit_stream
   -> hift_stream`) with `force_flush`, `cat(cache[:r], cache[-100:])`
   truncation, CFG `inference_cfg_rate`, 7680-sample Hamming crossfade,
   `cache_source`, and `int16 / 32768.0` round-trip, matched against the
   creator's `Token2wav.stream` reference in both PyTorch and Triton branches.
3. Local integration tests for all 3 doors:
   - WebSocket `/v1/duplex/ws` on a real loopback `HttpDoor` (401, 422, 101,
     409 concurrency lock, RFC 6455 ping/pong, prepare, listen/speak push with
     base64 + binary PCM16, break, resume, reset, close + lock release).
   - Half-duplex SSE on `/v1/chat/completions` (`session_id`, `reset_session`,
     `is_last_chunk=False` prefill-only, `is_last_chunk=True` SSE text+audio
     and text-only, speculative snapshot save/restore).
   - CLI `--duplex` option wiring and `duplex_media.py` FFmpeg I/O (`.wav` and
     `.mp4` creation, chunking at `first_unit_ms=1035` / `unit_ms=1000`, and
     output + `.duplex.json` verification via `ffmpeg_library()`).
4. Explicit tests killing the 5 required mutants (M1..M5).

Runs cleanly in both `nbx_t214` (full suite) and `nbx_notorch` (all `core/`,
`triton/`, `serving/`, and `cli/` tests execute; PyTorch-specific tests skip
via `pytest.importorskip('torch')`).
"""
from __future__ import annotations

import ast
import base64
import json
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from neurobrix.core.components.ffmpeg import ffmpeg_library
from neurobrix.core.config.duplex_contract import read_duplex_contract
from neurobrix.core.flow import duplex_media
from neurobrix.core.flow.duplex_media import (
    bind_duplex_inputs,
    finish_duplex_run,
    resolve_duplex_io,
)
from neurobrix.core.flow.duplex_session import (
    FullDuplexUnitResult,
    StreamingMelExtractor,
    Token2WavStreamState,
)
from neurobrix.serving.openai_api.door import HttpDoor
from neurobrix.serving.openai_api.duplex_ws import (
    OP_BINARY,
    OP_CLOSE,
    OP_PING,
    OP_PONG,
    OP_TEXT,
    compute_accept_key,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

NEW_DUPLEX_SRC_FILES = (
    "src/neurobrix/core/flow/duplex_media.py",
    "src/neurobrix/pytorch/core/flow/duplex.py",
    "src/neurobrix/pytorch/core/flow/duplex_vocoder.py",
    "src/neurobrix/triton/flow/duplex.py",
    "src/neurobrix/triton/flow/duplex_vocoder.py",
    "src/neurobrix/serving/openai_api/duplex_ws.py",
)

ZERO_TORCH_SRC_FILES = (
    "src/neurobrix/core/flow/duplex_media.py",
    "src/neurobrix/triton/flow/duplex.py",
    "src/neurobrix/triton/flow/duplex_vocoder.py",
    "src/neurobrix/serving/openai_api/duplex_ws.py",
)


# ---------------------------------------------------------------------------
# Shared synthetic container / runner builders (CPU only, zero real weights)
# ---------------------------------------------------------------------------

def _synthetic_topology() -> Dict[str, Any]:
    return {
        "components": {
            "llm": {},
            "apm_stream": {},
            "tts_backbone": {},
            "tts_text_emb": {},
            "tts_hproj": {},
            "tts_codec_emb": {},
            "tts_codec_head": {},
            "flow_encoder_stream": {},
            "flow_dit_stream": {},
            "hift_stream": {},
        },
        "flow": {
            "type": "vlm",
            "vlm": {
                "vision_component": "vpm",
                "audio_projection_component": None,
            },
            "speech": {
                "codec_eos_token_id": 6561,
                "components": {
                    "backbone": "tts_backbone",
                    "text_embedding": "tts_text_emb",
                    "hidden_projection": "tts_hproj",
                    "codec_embedding": "tts_codec_emb",
                    "codec_head": "tts_codec_head",
                },
                "vocoder": {
                    "sample_rate": 24000,
                    "mel_bins": 80,
                    "pre_lookahead_len": 3,
                    "inference_cfg_rate": 0.7,
                    "t_scheduler": "cosine",
                },
            },
            "duplex": {
                "components": {
                    "audio_encoder": "apm_stream",
                    "flow_encoder": "flow_encoder_stream",
                    "flow_decoder": "flow_dit_stream",
                    "vocoder": "hift_stream",
                },
                "tokens": {
                    "unit_start": 100,
                    "unit_end": 101,
                    "listen": 102,
                    "speak": 103,
                    "tts_bos": 104,
                    "chunk_eos": 105,
                    "chunk_tts_eos": 106,
                    "turn_eos": 107,
                    "tts_pad": 108,
                },
                "forbidden_token_ids": [7, 8, 105, 108],
                "system_prompt": {
                    "before": "<sys>",
                    "text": "Assistant.",
                    "before_voice": "<aud>",
                    "after_voice": "</aud>",
                    "after": "</sys>",
                },
                "hearing": {
                    "unit_ms": 1000,
                    "first_unit_ms": 1035,
                    "extra_frames": 2,
                    "log_floor": -10.0,
                    "log_floor_below_seconds": 5,
                    "dynamic_range": 8.0,
                    "slide_at_seconds": 30,
                    "slide_seconds": 10,
                    "max_positions": 1500,
                },
                "drawing": {
                    "mode": "greedy",
                    "temperature": 0.7,
                    "top_k": 100,
                    "top_p": 0.8,
                    "repetition_penalty": 1.0,
                    "repetition_window": 512,
                    "listen_scale": 1.0,
                    "listen_top_k": None,
                    "scaled_token_id": 99,
                    "force_listen_count": 0,
                    "max_tokens_per_unit": 4,
                    "end_of_unit": "explicit",
                },
                "voice": {
                    "temperature": 0.8,
                    "repetition_penalty": 1.0,
                    "repetition_window": 16,
                    "max_new_tokens": 6,
                    "min_new_tokens": 2,
                    "chunk_tokens": 25,
                    "flush_min_tokens": 8,
                    "silence_prefix": [42, 42, 42],
                    "pcm16": True,
                    "min_seconds": 1.0,
                },
                "vocoder_cache": {
                    "mel_frames": 8,
                    "samples_per_frame": 480,
                    "attention_tail_frames": 100,
                    "crossfade": "hamming",
                    "noise_frames": 4000,
                },
                "n_timesteps": 4,
                "window": {
                    "mode": "off",
                    "high_tokens": 8000,
                    "low_tokens": 6000,
                    "max_units": 24,
                    "previous_max_tokens": 500,
                    "previous_marker": "\nprevious: ",
                },
                "half_duplex": {
                    "text_chunk_tokens": 10,
                    "audio_chunk_tokens": 25,
                    "extra_frames": 0,
                    "max_tokens": 64,
                    "length_penalty": 1.0,
                    "repetition_penalty": 1.02,
                    "repetition_window": 128,
                    "window": {
                        "high_tokens": 8000,
                        "low_tokens": 6000,
                    },
                    "forbidden_token_ids": [2, 3, 5, 7, 8],
                },
            },
        },
    }


def _write_synthetic_cache(
    root: Path,
    *,
    mel_bins: int = 80,
    spk_dim: int = 16,
    fe_layers: int = 2,
    fe_heads: int = 2,
    fe_head_dim: int = 8,
    fe_cnn_c: int = 8,
    fe_cnn_k: int = 4,
    dit_depth: int = 2,
    dit_heads: int = 2,
    dit_head_dim: int = 8,
    dit_cnn_c: int = 8,
    dit_cnn_k: int = 3,
    apm_layers: int = 2,
    apm_heads: int = 2,
    apm_head_dim: int = 8,
) -> Path:
    """Create minimal graph.json + preprocessor_config.json on disk for DuplexRunner."""
    root.mkdir(parents=True, exist_ok=True)
    preproc = root / "modules" / "processor" / "preprocessor_config.json"
    preproc.parent.mkdir(parents=True, exist_ok=True)
    preproc.write_text(
        json.dumps(
            {
                "audio": {
                    "sample_rate": 16000,
                    "n_fft": 400,
                    "hop_length": 160,
                    "n_mels": mel_bins,
                }
            }
        ),
        encoding="utf-8",
    )

    def _put_graph(comp: str, tensors: Dict[str, Any], ops: Optional[Dict[str, Any]] = None) -> None:
        cdir = root / "components" / comp
        cdir.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {"tensors": tensors, "nodes": []}
        if ops is not None:
            payload["ops"] = ops
        (cdir / "graph.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    _put_graph(
        "llm",
        {
            "input::inputs_embeds": {"shape": [1, "seq", 16], "dtype": "float32"},
            "input::position_ids": {"shape": [1, "seq"], "dtype": "int64"},
        },
        ops={"rope0": {"op": "custom::rope_fused", "op_type": "custom::rope_fused", "inputs": [], "outputs": []}},
    )
    (root / "components" / "llm" / "config.json").write_text(
        json.dumps({"head_dim": 8, "rope_theta": 10000.0, "hidden_size": 16, "num_attention_heads": 2}),
        encoding="utf-8",
    )
    _put_graph(
        "apm_stream",
        {
            "input::input_features": {"shape": [1, mel_bins, "t"], "dtype": "float32"},
            "input::key_cache": {
                "shape": [apm_layers, 1, apm_heads, "t_prev", apm_head_dim],
                "dtype": "float32",
            },
        },
    )
    _put_graph(
        "flow_encoder_stream",
        {
            "input::token": {"shape": [1, "n_tok"], "dtype": "int64"},
            "input::token_mask": {"shape": [1, "n_tok"], "dtype": "int64"},
            "input::embedding": {"shape": [1, spk_dim], "dtype": "float32"},
            "input::cnn_cache": {"shape": [fe_layers, fe_cnn_c, fe_cnn_k], "dtype": "float32"},
            "input::att_cache": {
                "shape": [fe_layers, 1, fe_heads, "t_att", fe_head_dim],
                "dtype": "float32",
            },
        },
    )
    _put_graph(
        "flow_dit_stream",
        {
            "input::x": {"shape": [2, mel_bins, "t_mel"], "dtype": "float32"},
            "input::mu": {"shape": [2, mel_bins, "t_mel"], "dtype": "float32"},
            "input::cond": {"shape": [2, mel_bins, "t_mel"], "dtype": "float32"},
            "input::spks": {"shape": [2, spk_dim], "dtype": "float32"},
            "input::t": {"shape": [2], "dtype": "float32"},
            "input::cnn_cache": {"shape": [dit_depth, 2, dit_cnn_c, dit_cnn_k], "dtype": "float32"},
            "input::att_cache": {
                "shape": [dit_depth, 2, dit_heads, "t_att", dit_head_dim],
                "dtype": "float32",
            },
        },
    )
    (root / "components" / "flow_dit_stream" / "profile.json").write_text(
        json.dumps({"config": {"timestep_dtype": "float32"}}),
        encoding="utf-8",
    )
    _put_graph(
        "hift_stream",
        {
            "input::speech_feat": {"shape": [1, mel_bins, "t_mel"], "dtype": "float32"},
            "input::cache_source": {"shape": [1, 1, "t_src"], "dtype": "float32"},
        },
    )
    return root


class _SimpleTokenizer:
    """Minimal deterministic tokenizer for synthetic DuplexRunner tests."""

    def __init__(self) -> None:
        self._special = {
            "<image>": 50,
            "</image>": 51,
            "<slice>": 52,
            "</slice>": 53,
        }
        self._vocab = {
            10: "hello",
            11: " world",
            12: " again",
            13: "!",
            100: "<u_s>",
            101: "<u_e>",
            102: "<listen>",
            103: "<speak>",
            104: "<tts_bos>",
            105: "<c_eos>",
            106: "<ct_eos>",
            107: "<t_eos>",
            108: "<tts_pad>",
        }
        self.all_special_ids = [50, 51, 52, 53, 100, 101, 102, 103, 104, 105, 106, 107, 108]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        return [20 + (ord(ch) % 20) for ch in text[:6]]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        special = set(self.all_special_ids)
        for tid in ids:
            if skip_special_tokens and int(tid) in special:
                continue
            out.append(self._vocab.get(int(tid), f"t{int(tid)}"))
        return "".join(out)


# ---------------------------------------------------------------------------
# 1. RL 1 / RL 2 separation, public nbxtensor API, zero model names & rates
# ---------------------------------------------------------------------------

def test_zero_torch_import_in_core_triton_and_ws_modules():
    """`duplex_media`, `triton/flow/duplex`, and `duplex_ws` must import cleanly
    with `sys.modules['torch'] = None` and contain zero AST imports of `torch`."""
    for rel in ZERO_TORCH_SRC_FILES:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "torch", f"Forbidden torch import in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "torch", f"Forbidden torch from-import in {rel}"

    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
        "sys.modules['torch'] = None; "
        "import neurobrix.core.flow.duplex_media as dm; "
        "import neurobrix.triton.flow.duplex as td; "
        "import neurobrix.triton.flow.duplex_vocoder as tdv; "
        "import neurobrix.serving.openai_api.duplex_ws as ws; "
        "assert hasattr(dm, 'extract_duplex_media_chunks'); "
        "assert hasattr(td, 'DuplexRunner'); "
        "assert hasattr(tdv, 'DuplexVocoder'); "
        "assert hasattr(ws, 'handle_duplex_ws')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Zero-torch subprocess import failed:\n{proc.stderr}"


def test_triton_duplex_uses_public_nbxtensor_api_only():
    """Zero calls to private `nbxtensor._*` symbols in `src/neurobrix/triton/flow/duplex*.py`."""
    triton_dir = REPO_ROOT / "src/neurobrix/triton/flow"
    files = sorted(triton_dir.glob("duplex*.py"))
    assert files, "Expected at least src/neurobrix/triton/flow/duplex.py"
    for path in files:
        src = path.read_text(encoding="utf-8")
        assert re.search(r"\bnbxtensor\._", src) is None, f"Private nbxtensor._ call in {path}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "nbxtensor" and node.attr.startswith("_"):
                    pytest.fail(f"Private nbxtensor.{node.attr} accessed in {path}:{node.lineno}")


def test_new_duplex_src_modules_have_no_model_names_or_hardcoded_sample_rates():
    """Zero model names and zero hardcoded audio sample rates in all new duplex `src/` files."""
    model_name_re = re.compile(r"(minicpm|qwen|whisper|cosyvoice|stepaudio)", re.IGNORECASE)
    sample_rate_re = re.compile(r"\b(16000|22050|24000|44100|48000)\b")
    for rel in NEW_DUPLEX_SRC_FILES:
        path = REPO_ROOT / rel
        if not path.exists() and rel not in ZERO_TORCH_SRC_FILES:
            continue
        src = path.read_text(encoding="utf-8")
        # Ignore only the existing public helper name `whisper_log_mel` from speech_ref_dsp if referenced
        sanitized = src.replace("whisper_log_mel", "log_mel_fn")
        m_name = model_name_re.search(sanitized)
        assert m_name is None, f"Forbidden model name {m_name.group(0)!r} in {rel}"
        m_sr = sample_rate_re.search(src)
        assert m_sr is None, f"Forbidden hardcoded sample rate {m_sr.group(0)!r} in {rel}"


# ---------------------------------------------------------------------------
# 2. Streaming vocoder proof on 2 consecutive chunks (Creator vs PyTorch & Triton)
# ---------------------------------------------------------------------------

class _SyntheticVocoderOps:
    """Deterministic NumPy implementation of the 3 streaming vocoder graphs:
    `flow_encoder_stream`, `flow_dit_stream`, and `hift_stream`.

    Shared identically by the creator reference, the PyTorch runner, and the
    Triton (`nbxtensor`) runner so every difference reflects flow logic alone.
    """

    def __init__(
        self,
        *,
        mel_bins: int = 80,
        spk_dim: int = 16,
        fe_layers: int = 2,
        fe_heads: int = 2,
        fe_head_dim: int = 8,
        fe_cnn_c: int = 8,
        fe_cnn_k: int = 4,
        dit_depth: int = 2,
        dit_heads: int = 2,
        dit_head_dim: int = 8,
        dit_cnn_c: int = 8,
        dit_cnn_k: int = 3,
        samples_per_frame: int = 480,
    ) -> None:
        self.mel_bins = mel_bins
        self.spk_dim = spk_dim
        self.fe_layers = fe_layers
        self.fe_heads = fe_heads
        self.fe_head_dim = fe_head_dim
        self.fe_cnn_c = fe_cnn_c
        self.fe_cnn_k = fe_cnn_k
        self.dit_depth = dit_depth
        self.dit_heads = dit_heads
        self.dit_head_dim = dit_head_dim
        self.dit_cnn_c = dit_cnn_c
        self.dit_cnn_k = dit_cnn_k
        self.samples_per_frame = samples_per_frame

        rng = np.random.default_rng(20261229)
        self.tok_table = rng.standard_normal((128, mel_bins)).astype(np.float32) * 0.15
        self.spk_proj = rng.standard_normal((spk_dim, mel_bins)).astype(np.float32) * 0.05
        self.hift_basis = np.sin(
            np.linspace(0.0, 2.0 * np.pi, samples_per_frame, endpoint=False, dtype=np.float32)
        )[None, :]  # (1, 480)

    def flow_encoder_stream(
        self,
        token: np.ndarray,
        token_mask: np.ndarray,
        embedding: np.ndarray,
        cnn_cache: np.ndarray,
        att_cache: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tok = np.asarray(token, dtype=np.int64)
        mask = np.asarray(token_mask, dtype=np.float32)
        emb = np.asarray(embedding, dtype=np.float32)
        c_cnn = np.asarray(cnn_cache, dtype=np.float32)
        c_att = np.asarray(att_cache, dtype=np.float32)

        # Upsample 2x (mel frames = 2 * token_len), matching 25 tok/s -> 50 mel/s
        tok_idx = tok[0] % self.tok_table.shape[0]
        base = self.tok_table[tok_idx] * mask[0, :, None]  # (T_tok, mel_bins)
        mu_tok = np.repeat(base, 2, axis=0)  # (2*T_tok, mel_bins)
        t_mel = int(mu_tok.shape[0])

        # Incorporate speaker embedding and incoming caches so cache order matters
        att_bias = float(np.mean(c_att)) if c_att.size > 0 else 0.0
        cnn_bias = float(np.mean(c_cnn)) if c_cnn.size > 0 else 0.0
        spk_term = (emb @ self.spk_proj)[0]  # (mel_bins,)
        mu = (mu_tok + 0.1 * spk_term[None, :] + 0.05 * att_bias + 0.03 * cnn_bias)[None, :, :].astype(np.float32)
        spks = (emb * 0.9 + 0.01 * cnn_bias).astype(np.float32)

        new_cnn = (c_cnn * 0.5 + float(np.mean(mu)) * 0.1).astype(np.float32)
        frame_vals = np.mean(mu[0], axis=1, keepdims=True)  # (t_mel, 1)
        new_att_delta = np.broadcast_to(
            frame_vals[None, None, None, :, :],
            (self.fe_layers, 1, self.fe_heads, t_mel, self.fe_head_dim),
        ).astype(np.float32).copy()
        new_att = np.concatenate([c_att, new_att_delta], axis=3).astype(np.float32)
        return mu, spks, new_cnn, new_att

    def flow_dit_stream(
        self,
        x: np.ndarray,
        mu: np.ndarray,
        cond: np.ndarray,
        spks: np.ndarray,
        t: np.ndarray,
        cnn_cache: np.ndarray,
        att_cache: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_a = np.asarray(x, dtype=np.float32)          # (2, mel, T)
        mu_a = np.asarray(mu, dtype=np.float32)        # (2, mel, T)
        cond_a = np.asarray(cond, dtype=np.float32)    # (2, mel, T)
        spks_a = np.asarray(spks, dtype=np.float32)    # (2, spk_dim)
        t_a = np.asarray(t, dtype=np.float32)          # (2,)
        c_cnn = np.asarray(cnn_cache, dtype=np.float32)
        c_att = np.asarray(att_cache, dtype=np.float32)

        t_mel = int(x_a.shape[2])
        spk_scalar = np.mean(spks_a, axis=1, keepdims=True)[:, :, None]  # (2, 1, 1)
        att_scalar = (
            np.mean(c_att, axis=(0, 2, 3, 4))[:, None, None]
            if c_att.shape[3] > 0
            else np.zeros((2, 1, 1), dtype=np.float32)
        )
        cnn_scalar = np.mean(c_cnn, axis=(0, 2, 3))[:, None, None]
        t_scale = (0.35 + 0.25 * t_a)[:, None, None]
        v = (
            0.25 * mu_a
            + 0.15 * cond_a
            - 0.10 * x_a
            + 0.08 * spk_scalar
            + 0.04 * att_scalar
            + 0.02 * cnn_scalar
        ) * t_scale
        v = v.astype(np.float32)

        new_cnn = (c_cnn * 0.6 + float(np.mean(v)) * 0.05).astype(np.float32)
        frame_sig = np.mean(v, axis=1)  # (2, T)
        new_att_delta = np.broadcast_to(
            frame_sig[None, :, None, :, None],
            (self.dit_depth, 2, self.dit_heads, t_mel, self.dit_head_dim),
        ).astype(np.float32).copy()
        new_att = np.concatenate([c_att, new_att_delta], axis=3).astype(np.float32)
        return v, new_cnn, new_att

    def hift_stream(
        self,
        speech_feat: np.ndarray,
        cache_source: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        mel = np.asarray(speech_feat, dtype=np.float32)  # (1, mel_bins, T)
        src_in = np.asarray(cache_source, dtype=np.float32)  # (1, 1, T_src)
        amp = np.tanh(np.mean(mel[0], axis=0)) * 0.45  # (T,)
        frames_wav = amp[:, None] * self.hift_basis  # (T, 480)
        wav = frames_wav.reshape(1, -1).astype(np.float32)
        src_bias = float(np.mean(src_in)) if src_in.size > 0 else 0.0
        wav = np.clip(wav + 0.05 * src_bias, -0.95, 0.95).astype(np.float32)
        source = (
            wav[:, None, :] * 0.5
            + 0.01 * np.linspace(0.0, 1.0, wav.shape[1], dtype=np.float32)[None, None, :]
        ).astype(np.float32)
        return wav, source


def _creator_token2wav_stream_reference(
    ops: _SyntheticVocoderOps,
    *,
    token_chunks: Sequence[Tuple[Sequence[int], bool]],
    spk_emb: np.ndarray,
    ref_frames: int,
    flow_cache_init: Dict[str, np.ndarray],
    hift_cache_init: Dict[str, np.ndarray],
    rand_noise: np.ndarray,
    cfg_rate: float,
    n_timesteps: int,
    mel_cache_len: int = 8,
    source_cache_len: int = 3840,
    attention_tail_frames: int = 100,
    output_sample_rate: int = 24000,
    min_seconds: float = 1.0,
) -> Tuple[List[np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Exact creator `Token2wav.stream` + `_generate_waveform_from_tokens` reference
    for a sequence of `(chunk_tokens, is_last_chunk)` chunks."""
    flow_cache = {k: np.array(v, copy=True) for k, v in flow_cache_init.items()}
    hift_cache = {k: np.array(v, copy=True) for k, v in hift_cache_init.items()}
    speech_window = np.hamming(2 * source_cache_len).astype(np.float32)

    t_lin = np.linspace(0.0, 1.0, n_timesteps + 1, dtype=np.float64)
    ts = 1.0 - np.cos(0.5 * np.pi * t_lin)

    out_waves: List[np.ndarray] = []
    for chunk_tokens, chunk_mask, is_last_chunk in token_chunks:
        tok = np.asarray([list(chunk_tokens)], dtype=np.int64)
        mask = np.asarray([list(chunk_mask)], dtype=np.int64)
        mu, spks, new_conf_cnn, new_conf_att = ops.flow_encoder_stream(
            tok, mask, spk_emb, flow_cache["conformer_cnn_cache"], flow_cache["conformer_att_cache"]
        )
        mu_t = np.transpose(mu, (0, 2, 1))
        tm = int(mu_t.shape[2])
        zero_cond = np.zeros_like(mu_t)

        est_att_in = flow_cache["estimator_att_cache"]
        est_cnn_in = flow_cache["estimator_cnn_cache"]
        offset = int(est_att_in.shape[4])
        x = np.array(rand_noise[:, :, offset : offset + tm], dtype=np.float32, copy=True)

        mu_in = np.concatenate([mu_t, np.zeros_like(mu_t)], axis=0)
        spks_in = np.concatenate([spks, np.zeros_like(spks)], axis=0)
        cond_in = np.concatenate([zero_cond, np.zeros_like(zero_cond)], axis=0)

        new_est_cnn_list: List[np.ndarray] = []
        new_est_att_list: List[np.ndarray] = []
        t_cur = float(ts[0])
        dt = float(ts[1] - ts[0])
        for step in range(n_timesteps):
            x_in = np.concatenate([x, x], axis=0)
            t_in = np.full((2,), t_cur, dtype=np.float32)
            v_both, s_cnn, s_att = ops.flow_dit_stream(
                x_in, mu_in, cond_in, spks_in, t_in, est_cnn_in[step], est_att_in[step]
            )
            v_cfg = (1.0 + cfg_rate) * v_both[:1] - cfg_rate * v_both[1:]
            x = x + dt * v_cfg
            t_cur = t_cur + dt
            if step + 1 < n_timesteps:
                dt = float(ts[step + 2] - t_cur)
            new_est_cnn_list.append(s_cnn)
            new_est_att_list.append(s_att)

        new_est_cnn = np.stack(new_est_cnn_list, axis=0)
        new_est_att = np.stack(new_est_att_list, axis=0)

        # Truncate caches: cat(cache[:r], cache[-100:])
        limit = ref_frames + attention_tail_frames
        if new_conf_att.shape[3] > limit:
            new_conf_att = np.concatenate(
                [new_conf_att[:, :, :, :ref_frames, :], new_conf_att[:, :, :, -attention_tail_frames:, :]],
                axis=3,
            )
        if new_est_att.shape[4] > limit:
            new_est_att = np.concatenate(
                [new_est_att[:, :, :, :, :ref_frames], new_est_att[:, :, :, :, -attention_tail_frames:]],
                axis=4,
            )

        flow_cache = {
            "conformer_cnn_cache": new_conf_cnn,
            "conformer_att_cache": new_conf_att,
            "estimator_cnn_cache": new_est_cnn,
            "estimator_att_cache": new_est_att,
        }

        mel_in = np.concatenate([hift_cache["mel"], x], axis=2)
        speech, source = ops.hift_stream(mel_in, hift_cache["source"])

        # Hamming 7680 overlap-add crossfade
        prev_speech = hift_cache["speech"]
        is_first = prev_speech.shape[-1] == 0
        speech_cf = np.array(speech, dtype=np.float32, copy=True)
        if not is_first:
            win_in = speech_window[:source_cache_len]
            win_out = speech_window[source_cache_len:]
            speech_cf[..., :source_cache_len] = (
                speech_cf[..., :source_cache_len] * win_in + prev_speech[..., -source_cache_len:] * win_out
            ).astype(np.float32)
        hift_cache = {
            "mel": np.array(mel_in[..., -mel_cache_len:], dtype=np.float32, copy=True),
            "source": np.array(source[:, :, -source_cache_len:], dtype=np.float32, copy=True),
            "speech": np.array(speech[:, -source_cache_len:], dtype=np.float32, copy=True),
        }
        if not is_last_chunk:
            if is_first:
                speech_out = np.concatenate(
                    [np.zeros((speech_cf.shape[0], source_cache_len), dtype=np.float32), speech_cf[:, :-source_cache_len]],
                    axis=1,
                )
            else:
                speech_out = speech_cf[:, :-source_cache_len]
        else:
            speech_out = speech_cf

        # PCM16 round-trip + left zero-pad to min_seconds for non-final chunks
        merged = speech_out.reshape(-1)
        pcm_int16 = (np.clip(merged, -1.0, 1.0) * 32767.0).astype("<i2")
        wav = pcm_int16.astype(np.float32) / 32768.0
        min_samples = int(round(min_seconds * output_sample_rate))
        if not is_last_chunk and len(wav) < min_samples:
            wav = np.pad(wav, (min_samples - len(wav), 0), mode="constant", constant_values=0.0)
        out_waves.append(wav)

    return out_waves, flow_cache, hift_cache


def _build_initial_vocoder_state(
    ops: _SyntheticVocoderOps,
    *,
    n_timesteps: int,
    ref_frames: int = 6,
    init_att_len: int = 92,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Build deterministic initial speaker embedding, caches, and flow noise.

    `init_att_len=92` with `ref_frames=6` and `attention_tail_frames=100` means
    limit=106: chunk 1 (12 tokens -> 24 mel frames) pushes length to 116 > 106,
    triggering `cat(cache[:6], cache[-100:])` on chunk 1 AND again on chunk 2.
    """
    rng = np.random.default_rng(777)
    spk_emb = rng.standard_normal((1, ops.spk_dim)).astype(np.float32) * 0.2
    flow_cache_init = {
        "conformer_cnn_cache": rng.standard_normal((ops.fe_layers, ops.fe_cnn_c, ops.fe_cnn_k)).astype(np.float32) * 0.1,
        "conformer_att_cache": rng.standard_normal((ops.fe_layers, 1, ops.fe_heads, init_att_len, ops.fe_head_dim)).astype(np.float32) * 0.1,
        "estimator_cnn_cache": rng.standard_normal((n_timesteps, ops.dit_depth, 2, ops.dit_cnn_c, ops.dit_cnn_k)).astype(np.float32) * 0.1,
        "estimator_att_cache": rng.standard_normal((n_timesteps, ops.dit_depth, 2, ops.dit_heads, init_att_len, ops.dit_head_dim)).astype(np.float32) * 0.1,
    }
    hift_cache_init = {
        "mel": np.zeros((1, ops.mel_bins, 0), dtype=np.float32),
        "source": np.zeros((1, 1, 0), dtype=np.float32),
        "speech": np.zeros((1, 0), dtype=np.float32),
    }
    rand_noise = rng.standard_normal((1, ops.mel_bins, 4000)).astype(np.float32) * 0.25
    return spk_emb, flow_cache_init, hift_cache_init, rand_noise


class _CpuNbxTensor:
    """Tiny CPU-backed tensor stand-in for `nbxtensor.Tensor` so Triton flow
    unit tests run deterministically on CPU-only machines (`CUDA_VISIBLE_DEVICES=''`)."""

    def __init__(self, arr: np.ndarray, dtype: Any = None) -> None:
        self._arr = np.ascontiguousarray(arr)
        self.dtype = dtype

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self._arr.shape)

    def transpose(self, d0: int, d1: int) -> "_CpuNbxTensor":
        axes = list(range(self._arr.ndim))
        axes[d0], axes[d1] = axes[d1], axes[d0]
        return _CpuNbxTensor(np.transpose(self._arr, axes), self.dtype)

    def contiguous(self) -> "_CpuNbxTensor":
        return _CpuNbxTensor(np.ascontiguousarray(self._arr), self.dtype)

    def to(self, dtype: Any) -> "_CpuNbxTensor":
        from nbxtensor import DType

        np_dt = np.float32 if dtype == DType.float32 else (np.int64 if dtype == DType.int64 else self._arr.dtype)
        return _CpuNbxTensor(self._arr.astype(np_dt, copy=False), dtype)

    def numpy(self) -> np.ndarray:
        return self._arr.copy()

    def __getitem__(self, item: Any) -> "_CpuNbxTensor":
        return _CpuNbxTensor(self._arr[item], self.dtype)

    def __mul__(self, other: Any) -> "_CpuNbxTensor":
        o = other._arr if isinstance(other, _CpuNbxTensor) else other
        return _CpuNbxTensor(self._arr * o, self.dtype)

    def __rmul__(self, other: Any) -> "_CpuNbxTensor":
        o = other._arr if isinstance(other, _CpuNbxTensor) else other
        return _CpuNbxTensor(o * self._arr, self.dtype)

    def __add__(self, other: Any) -> "_CpuNbxTensor":
        o = other._arr if isinstance(other, _CpuNbxTensor) else other
        return _CpuNbxTensor(self._arr + o, self.dtype)

    def __sub__(self, other: Any) -> "_CpuNbxTensor":
        o = other._arr if isinstance(other, _CpuNbxTensor) else other
        return _CpuNbxTensor(self._arr - o, self.dtype)


def _patch_triton_nbxtensor_cpu(monkeypatch) -> None:
    """Bind `nbxtensor` factory/cat ops on `triton.flow.duplex*` to `_CpuNbxTensor`."""
    from nbxtensor import DType
    from neurobrix.triton.flow import duplex as triton_duplex
    from neurobrix.triton.flow import duplex_vocoder as triton_vocoder

    def _np_dt(dt: Any):
        return np.int64 if dt == DType.int64 else np.float32

    fake_ns = SimpleNamespace(
        DType=DType,
        zeros=lambda shape, dtype=DType.float32, device=None: _CpuNbxTensor(np.zeros(shape, dtype=_np_dt(dtype)), dtype),
        full=lambda shape, val, dtype=DType.float32, device=None: _CpuNbxTensor(np.full(shape, val, dtype=_np_dt(dtype)), dtype),
        cat=lambda seq, dim=0: _CpuNbxTensor(np.concatenate([x._arr for x in seq], axis=dim), seq[0].dtype),
        from_numpy=lambda arr, device=None: _CpuNbxTensor(np.ascontiguousarray(arr)),
    )
    monkeypatch.setattr(triton_vocoder, "nbxtensor", fake_ns)
    monkeypatch.setattr(triton_duplex, "nbxtensor", fake_ns)


def _make_triton_runner_for_vocoder(tmp_path: Path, ops: _SyntheticVocoderOps, monkeypatch):
    from nbxtensor import DType
    from neurobrix.triton.flow.duplex import DuplexRunner as TritonDuplexRunner

    _patch_triton_nbxtensor_cpu(monkeypatch)
    cache_path = _write_synthetic_cache(tmp_path)
    topo = _synthetic_topology()
    pkg = SimpleNamespace(cache_path=cache_path, topology=topo)
    ctx = SimpleNamespace(
        primary_device="cpu",
        pkg=pkg,
        modules={"tokenizer": _SimpleTokenizer()},
        variable_resolver=SimpleNamespace(resolved={}),
        executors={},
        persistent_mode=False,
        compute_dtype=lambda _name: DType.float32,
    )
    vlm_flow = SimpleNamespace(
        ctx=ctx,
        _decoder=lambda: ("llm", None, None),
        duplex_decoder_spec=lambda: ("llm", None, None, DType.float32),
        _ensure_weights_loaded=lambda _c: None,
        _execute_component=lambda _c, _m, _a: None,
        _get_component_output=lambda _c: None,
    )
    runner = TritonDuplexRunner(vlm_flow)
    runner.dev = "cpu"
    runner._vocoder.dev = "cpu"

    def _run_comp(comp: str, **inputs):
        if comp == runner._vocoder.flow_enc_comp:
            mu, spks, cnn, att = ops.flow_encoder_stream(
                inputs["token"].numpy(),
                inputs["token_mask"].numpy(),
                inputs["embedding"].numpy(),
                inputs["cnn_cache"].numpy(),
                inputs["att_cache"].numpy(),
            )
            return tuple(_CpuNbxTensor(a, DType.float32) for a in (mu, spks, cnn, att))
        if comp == runner._vocoder.flow_dit_comp:
            v, cnn, att = ops.flow_dit_stream(
                inputs["x"].numpy(),
                inputs["mu"].numpy(),
                inputs["cond"].numpy(),
                inputs["spks"].numpy(),
                inputs["t"].numpy(),
                inputs["cnn_cache"].numpy(),
                inputs["att_cache"].numpy(),
            )
            return tuple(_CpuNbxTensor(a, DType.float32) for a in (v, cnn, att))
        if comp == runner._vocoder.hift_comp:
            wav, src = ops.hift_stream(
                inputs["speech_feat"].numpy(),
                inputs["cache_source"].numpy(),
            )
            return tuple(_CpuNbxTensor(a, DType.float32) for a in (wav, src))
        raise AssertionError(f"Unexpected component: {comp}")

    runner._run_comp = _run_comp  # type: ignore[method-assign]
    runner._vocoder._run_comp = _run_comp  # type: ignore[method-assign]
    return runner


def _make_pytorch_runner_for_vocoder(tmp_path: Path, ops: _SyntheticVocoderOps):
    import torch
    from neurobrix.pytorch.core.flow.duplex import DuplexRunner as TorchDuplexRunner

    cache_path = _write_synthetic_cache(tmp_path)
    topo = _synthetic_topology()
    pkg = SimpleNamespace(cache_path=cache_path, topology=topo)
    ctx = SimpleNamespace(
        primary_device=torch.device("cpu"),
        pkg=pkg,
        modules={"tokenizer": _SimpleTokenizer()},
        variable_resolver=SimpleNamespace(resolved={}),
        executors={},
        persistent_mode=False,
        compute_dtype=lambda _name: torch.float32,
    )
    vlm_flow = SimpleNamespace(
        ctx=ctx,
        _decoder=lambda: ("llm", None, None),
        duplex_decoder_spec=lambda: ("llm", None, None, torch.float32),
        _ensure_weights_loaded=lambda _c: None,
        _execute_component=lambda _c, _m, _a: None,
        _get_component_output=lambda _c: None,
    )
    runner = TorchDuplexRunner(vlm_flow)

    def _run_comp(comp: str, **inputs):
        if comp == runner._vocoder.flow_enc_comp:
            mu, spks, cnn, att = ops.flow_encoder_stream(
                inputs["token"].detach().cpu().numpy(),
                inputs["token_mask"].detach().cpu().numpy(),
                inputs["embedding"].detach().cpu().numpy(),
                inputs["cnn_cache"].detach().cpu().numpy(),
                inputs["att_cache"].detach().cpu().numpy(),
            )
            return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (mu, spks, cnn, att))
        if comp == runner._vocoder.flow_dit_comp:
            v, cnn, att = ops.flow_dit_stream(
                inputs["x"].detach().cpu().numpy(),
                inputs["mu"].detach().cpu().numpy(),
                inputs["cond"].detach().cpu().numpy(),
                inputs["spks"].detach().cpu().numpy(),
                inputs["t"].detach().cpu().numpy(),
                inputs["cnn_cache"].detach().cpu().numpy(),
                inputs["att_cache"].detach().cpu().numpy(),
            )
            return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (v, cnn, att))
        if comp == runner._vocoder.hift_comp:
            wav, src = ops.hift_stream(
                inputs["speech_feat"].detach().cpu().numpy(),
                inputs["cache_source"].detach().cpu().numpy(),
            )
            return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (wav, src))
        raise AssertionError(f"Unexpected component: {comp}")

    runner._run_comp = _run_comp  # type: ignore[method-assign]
    runner._vocoder._run_comp = _run_comp  # type: ignore[method-assign]
    return runner


def test_vocoder_stream_two_chunks_triton_matches_creator(tmp_path: Path, monkeypatch):
    """Criterion 1c (Triton / nbxtensor branch): two consecutive streaming
    chunks (`force_flush=True`, then `is_last_chunk=True`) match the creator's
    `Token2wav.stream` reference numerically (`max_abs_diff < 1e-4`), including
    cache truncation `cat(cache[:r], cache[-100:])`, CFG, 7680 Hamming
    crossfade, `cache_source`, and `int16 / 32768.0`."""
    from nbxtensor import DType

    ops = _SyntheticVocoderOps()
    runner = _make_triton_runner_for_vocoder(tmp_path, ops, monkeypatch)
    n_timesteps = runner.contract.n_timesteps
    ref_frames = 6
    spk_emb, flow_cache_init, hift_cache_init, rand_noise = _build_initial_vocoder_state(
        ops, n_timesteps=n_timesteps, ref_frames=ref_frames
    )

    chunk1_codes = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]  # 12 >= flush_min_tokens(8)
    chunk2_codes = [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
    # Creator prepends silence_prefix ([42, 42, 42]) on first chunk and keeps pre_lookahead overlap (3)
    sil = list(runner.contract.voice.silence_prefix)
    look = int(runner.vocoder_contract["pre_lookahead_len"])
    c1_toks = sil + chunk1_codes
    c1_mask = [1] * len(c1_toks)
    c2_rem = chunk1_codes[-look:] + chunk2_codes
    c2_toks = c2_rem + [0] * look
    c2_mask = [1] * len(c2_rem) + [0] * look
    ref_waves, ref_flow_cache, ref_hift_cache = _creator_token2wav_stream_reference(
        ops,
        token_chunks=[
            (c1_toks, c1_mask, False),
            (c2_toks, c2_mask, True),
        ],
        spk_emb=spk_emb,
        ref_frames=ref_frames,
        flow_cache_init=flow_cache_init,
        hift_cache_init=hift_cache_init,
        rand_noise=rand_noise,
        cfg_rate=float(runner.vocoder_contract["inference_cfg_rate"]),
        n_timesteps=n_timesteps,
    )

    t2w = Token2WavStreamState(runner.contract, pcm16=True)
    t2w.flow_noise = rand_noise.copy()
    t2w.set_base_caches(flow_cache_init)
    runner._vocoder.spk_emb = _CpuNbxTensor(spk_emb, DType.float32)
    runner._vocoder.ref_frames = ref_frames

    wav1 = runner._vocoder.run_tokens(
        t2w, chunk1_codes, is_last_chunk=False, force_flush=True, n_timesteps=n_timesteps
    )
    assert wav1 is not None
    assert t2w.flow_cache_live is not None
    assert t2w.flow_cache_live["conformer_att_cache"].shape[3] == ref_frames + 100
    assert t2w.flow_cache_live["estimator_att_cache"].shape[4] == ref_frames + 100

    wav2 = runner._vocoder.run_tokens(
        t2w, chunk2_codes, is_last_chunk=True, force_flush=False, n_timesteps=n_timesteps
    )
    assert wav2 is not None
    assert t2w.flow_cache_live["conformer_att_cache"].shape[3] == ref_frames + 100
    assert t2w.flow_cache_live["estimator_att_cache"].shape[4] == ref_frames + 100

    assert wav1.shape == ref_waves[0].shape
    assert wav2.shape == ref_waves[1].shape
    assert float(np.max(np.abs(wav1 - ref_waves[0]))) < 1e-4
    assert float(np.max(np.abs(wav2 - ref_waves[1]))) < 1e-4
    for key in ref_flow_cache:
        assert np.allclose(t2w.flow_cache_live[key], ref_flow_cache[key], atol=1e-4, rtol=1e-4)
    for key in ref_hift_cache:
        assert np.allclose(t2w.hift_cache_live[key], ref_hift_cache[key], atol=1e-4, rtol=1e-4)


def test_vocoder_stream_two_chunks_pytorch_matches_creator(tmp_path: Path):
    """Criterion 1c (PyTorch branch): two consecutive streaming chunks
    (`force_flush=True`, then `is_last_chunk=True`) match the creator's
    `Token2wav.stream` reference numerically (`max_abs_diff < 1e-4`)."""
    torch = pytest.importorskip("torch")

    ops = _SyntheticVocoderOps()
    runner = _make_pytorch_runner_for_vocoder(tmp_path, ops)
    n_timesteps = runner.contract.n_timesteps
    ref_frames = 6
    spk_emb, flow_cache_init, hift_cache_init, rand_noise = _build_initial_vocoder_state(
        ops, n_timesteps=n_timesteps, ref_frames=ref_frames
    )

    chunk1_codes = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    chunk2_codes = [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
    sil = list(runner.contract.voice.silence_prefix)
    look = int(runner.vocoder_contract["pre_lookahead_len"])
    c1_toks = sil + chunk1_codes
    c1_mask = [1] * len(c1_toks)
    c2_rem = chunk1_codes[-look:] + chunk2_codes
    c2_toks = c2_rem + [0] * look
    c2_mask = [1] * len(c2_rem) + [0] * look
    ref_waves, ref_flow_cache, ref_hift_cache = _creator_token2wav_stream_reference(
        ops,
        token_chunks=[
            (c1_toks, c1_mask, False),
            (c2_toks, c2_mask, True),
        ],
        spk_emb=spk_emb,
        ref_frames=ref_frames,
        flow_cache_init=flow_cache_init,
        hift_cache_init=hift_cache_init,
        rand_noise=rand_noise,
        cfg_rate=float(runner.vocoder_contract["inference_cfg_rate"]),
        n_timesteps=n_timesteps,
    )

    t2w = Token2WavStreamState(runner.contract, pcm16=True)
    t2w.flow_noise = rand_noise.copy()
    t2w.set_base_caches(flow_cache_init)
    runner._vocoder.spk_emb = torch.from_numpy(np.ascontiguousarray(spk_emb))
    runner._vocoder.ref_frames = ref_frames

    wav1 = runner._vocoder.run_tokens(
        t2w, chunk1_codes, is_last_chunk=False, force_flush=True, n_timesteps=n_timesteps
    )
    wav2 = runner._vocoder.run_tokens(
        t2w, chunk2_codes, is_last_chunk=True, force_flush=False, n_timesteps=n_timesteps
    )

    assert wav1 is not None and wav2 is not None
    assert float(np.max(np.abs(wav1 - ref_waves[0]))) < 1e-4
    assert float(np.max(np.abs(wav2 - ref_waves[1]))) < 1e-4
    assert t2w.flow_cache_live is not None
    for key in ref_flow_cache:
        assert np.allclose(t2w.flow_cache_live[key], ref_flow_cache[key], atol=1e-4, rtol=1e-4)
    for key in ref_hift_cache:
        assert np.allclose(t2w.hift_cache_live[key], ref_hift_cache[key], atol=1e-4, rtol=1e-4)


def test_vocoder_stream_two_chunks_pytorch_and_triton_parity(tmp_path: Path, monkeypatch):
    """Criterion 1c (PyTorch + Triton parity): both branches match the creator
    `Token2wav.stream` reference and each other (`max_abs_diff < 1e-4`) across
    two consecutive streaming chunks."""
    torch = pytest.importorskip("torch")
    from nbxtensor import DType

    ops = _SyntheticVocoderOps()
    pt_runner = _make_pytorch_runner_for_vocoder(tmp_path / "pt", ops)
    tr_runner = _make_triton_runner_for_vocoder(tmp_path / "tr", ops, monkeypatch)

    n_timesteps = pt_runner.contract.n_timesteps
    ref_frames = 6
    spk_emb, flow_cache_init, hift_cache_init, rand_noise = _build_initial_vocoder_state(
        ops, n_timesteps=n_timesteps, ref_frames=ref_frames
    )

    chunk1_codes = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    chunk2_codes = [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
    sil = list(pt_runner.contract.voice.silence_prefix)
    look = int(pt_runner.vocoder_contract["pre_lookahead_len"])
    c1_toks = sil + chunk1_codes
    c1_mask = [1] * len(c1_toks)
    c2_rem = chunk1_codes[-look:] + chunk2_codes
    c2_toks = c2_rem + [0] * look
    c2_mask = [1] * len(c2_rem) + [0] * look
    ref_waves, ref_flow_cache, _ = _creator_token2wav_stream_reference(
        ops,
        token_chunks=[
            (c1_toks, c1_mask, False),
            (c2_toks, c2_mask, True),
        ],
        spk_emb=spk_emb,
        ref_frames=ref_frames,
        flow_cache_init=flow_cache_init,
        hift_cache_init=hift_cache_init,
        rand_noise=rand_noise,
        cfg_rate=float(pt_runner.vocoder_contract["inference_cfg_rate"]),
        n_timesteps=n_timesteps,
    )

    # PyTorch run
    pt_t2w = Token2WavStreamState(pt_runner.contract, pcm16=True)
    pt_t2w.flow_noise = rand_noise.copy()
    pt_t2w.set_base_caches(flow_cache_init)
    pt_runner._vocoder.spk_emb = torch.from_numpy(np.ascontiguousarray(spk_emb))
    pt_runner._vocoder.ref_frames = ref_frames
    pt_w1 = pt_runner._vocoder.run_tokens(
        pt_t2w, chunk1_codes, is_last_chunk=False, force_flush=True, n_timesteps=n_timesteps
    )
    pt_w2 = pt_runner._vocoder.run_tokens(
        pt_t2w, chunk2_codes, is_last_chunk=True, force_flush=False, n_timesteps=n_timesteps
    )

    # Triton run
    tr_t2w = Token2WavStreamState(tr_runner.contract, pcm16=True)
    tr_t2w.flow_noise = rand_noise.copy()
    tr_t2w.set_base_caches(flow_cache_init)
    tr_runner._vocoder.spk_emb = _CpuNbxTensor(spk_emb, DType.float32)
    tr_runner._vocoder.ref_frames = ref_frames
    tr_w1 = tr_runner._vocoder.run_tokens(
        tr_t2w, chunk1_codes, is_last_chunk=False, force_flush=True, n_timesteps=n_timesteps
    )
    tr_w2 = tr_runner._vocoder.run_tokens(
        tr_t2w, chunk2_codes, is_last_chunk=True, force_flush=False, n_timesteps=n_timesteps
    )

    assert pt_w1 is not None and pt_w2 is not None
    assert tr_w1 is not None and tr_w2 is not None
    assert float(np.max(np.abs(pt_w1 - ref_waves[0]))) < 1e-4
    assert float(np.max(np.abs(pt_w2 - ref_waves[1]))) < 1e-4
    assert float(np.max(np.abs(pt_w1 - tr_w1))) < 1e-4
    assert float(np.max(np.abs(pt_w2 - tr_w2))) < 1e-4
    assert pt_t2w.flow_cache_live is not None and tr_t2w.flow_cache_live is not None
    for key in ref_flow_cache:
        assert np.allclose(pt_t2w.flow_cache_live[key], tr_t2w.flow_cache_live[key], atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Local integration tests of the 3 doors (WebSocket, Half-Duplex SSE, CLI)
# ---------------------------------------------------------------------------

class _FakeDoorDuplexRunner:
    """Fake DuplexRunner exercising the exact WebSocket and half-duplex SSE contracts."""

    def __init__(
        self,
        sample_rate: int = 24000,
        input_sample_rate: int = 16000,
        unit_ms: int = 1000,
        first_unit_ms: int = 1035,
    ) -> None:
        self.input_sample_rate = input_sample_rate
        self.output_sample_rate = sample_rate
        self.unit_ms = unit_ms
        self.first_unit_ms = first_unit_ms
        self.broken = False
        self.stopped = False
        self.prepared_calls: List[Dict[str, Any]] = []
        self.reset_calls: List[bool] = []
        self.close_count = 0
        self.push_count = 0
        self.hd_prefill_calls: List[Dict[str, Any]] = []
        self.hd_generate_calls: List[Dict[str, Any]] = []
        self.hd_reset_calls: List[Tuple[str, bool]] = []
        self.hd_snapshots: Dict[str, int] = {}

    def prepare(self, **kwargs) -> Dict[str, Any]:
        self.prepared_calls.append(dict(kwargs))
        self.broken = False
        self.stopped = False
        self.push_count = 0
        ov = kwargs.get("overrides") or {}
        u_ms = int(ov.get("unit_ms", self.unit_ms))
        fu_ms = int(ov.get("first_unit_ms", self.first_unit_ms))
        return {
            "prepared": True,
            "input_sample_rate": int(self.input_sample_rate),
            "output_sample_rate": int(self.output_sample_rate),
            "sample_rate": int(self.output_sample_rate),
            "unit_ms": u_ms,
            "first_unit_ms": fu_ms,
        }

    def push_unit(self, **kwargs) -> Dict[str, Any]:
        self.push_count += 1
        if self.broken:
            silence = np.zeros(480, dtype=np.float32)
            return {
                "text": "",
                "is_listen": True,
                "end_of_turn": True,
                "audio": silence,
                "sample_rate": self.output_sample_rate,
            }
        if self.push_count == 1:
            return {
                "text": "",
                "is_listen": True,
                "end_of_turn": False,
                "audio": np.zeros(480, dtype=np.float32),
                "sample_rate": self.output_sample_rate,
            }
        tone = np.linspace(-0.25, 0.25, 480, dtype=np.float32)
        return {
            "text": f"unit-{self.push_count}",
            "is_listen": False,
            "end_of_turn": False,
            "audio": tone,
            "sample_rate": self.output_sample_rate,
        }

    def set_break_event(self) -> None:
        self.broken = True

    def clear_break_event(self) -> None:
        self.broken = False

    def set_session_stop(self) -> None:
        self.stopped = True

    def reset(self, *, reset_token2wav_cache: bool = True) -> None:
        self.reset_calls.append(bool(reset_token2wav_cache))
        self.broken = False

    def close(self) -> None:
        self.close_count += 1

    def half_duplex_reset(self, *, session_id: str, reset_token2wav_cache: bool = False) -> None:
        self.hd_reset_calls.append((session_id, bool(reset_token2wav_cache)))

    def half_duplex_prefill(self, **kwargs) -> Dict[str, Any]:
        self.hd_prefill_calls.append(dict(kwargs))
        return {"session_id": kwargs.get("session_id"), "prefill_tokens": 4, "cache_len": 4}

    def half_duplex_generate(self, **kwargs):
        self.hd_generate_calls.append(dict(kwargs))
        sid = str(kwargs.get("session_id") or "default")
        if kwargs.get("enable_speculative_snapshot"):
            self.hd_snapshots[sid] = len(self.hd_prefill_calls)
        if kwargs.get("restore_speculative_snapshot") and sid in self.hd_snapshots:
            self.hd_snapshots.pop(sid)
        want_audio = bool(kwargs.get("generate_audio", True))
        pcm_a = np.linspace(0.0, 0.2, 240, dtype=np.float32) if want_audio else None
        pcm_b = np.linspace(0.2, 0.0, 240, dtype=np.float32) if want_audio else None
        yield {
            "text": "Hello ",
            "audio": pcm_a,
            "sample_rate": self.output_sample_rate,
            "finish_reason": None,
        }
        yield {
            "text": "world!",
            "audio": pcm_b,
            "sample_rate": self.output_sample_rate,
            "finish_reason": "stop",
        }


class _FakeDoorEngine:
    def __init__(self, runner: _FakeDoorDuplexRunner, *, duplex_supported: bool = True) -> None:
        self.runner = runner
        self._duplex_supported = duplex_supported
        self.pkg = SimpleNamespace(topology=_synthetic_topology() if duplex_supported else {"flow": {"type": "vlm"}})

    def has_duplex_support(self) -> bool:
        return self._duplex_supported

    def get_duplex_runner(self, *, duplex_window: Optional[str] = None):
        return self.runner


class _FakeDoorDaemon:
    def __init__(self, engine: _FakeDoorEngine, model_name: str = "fake-duplex") -> None:
        self._engine = engine
        self._model_name = model_name

    @property
    def duplex_engine(self):
        return self._engine

    def served_name(self) -> str:
        return self._model_name

    def has_duplex_support(self) -> bool:
        return self._engine.has_duplex_support()

    def call_on_worker(self, fn, _name: str):
        return fn()

    def slow_plan_consent_pending(self):
        return None

    def slow_plan_label(self):
        return None


def _ws_raw_handshake(
    port: int,
    *,
    api_key: Optional[str] = None,
    ws_key: str = "dGhlIHNhbXBsZSBub25jZQ==",
) -> Tuple[socket.socket, int, Dict[str, str], bytes]:
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    lines = [
        "GET /v1/duplex/ws HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {ws_key}",
        "Sec-WebSocket-Version: 13",
    ]
    if api_key is not None:
        lines.append(f"Authorization: Bearer {api_key}")
    req = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
    sock.sendall(req)

    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
    head, _, rest = bytes(buf).partition(b"\r\n\r\n")
    head_lines = head.decode("iso-8859-1").split("\r\n")
    status = int(head_lines[0].split(" ", 2)[1])
    headers: Dict[str, str] = {}
    for ln in head_lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return sock, status, headers, rest


def _ws_send_masked(sock: socket.socket, opcode: int, payload: bytes) -> None:
    mask = b"\x12\x34\x56\x78"
    first = 0x80 | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        header = struct.pack("!BB", first, 0x80 | length)
    elif length < 65536:
        header = struct.pack("!BBH", first, 0x80 | 126, length)
    else:
        header = struct.pack("!BBQ", first, 0x80 | 127, length)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    sock.sendall(header + mask + masked)


def _ws_recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        assert chunk, "Unexpected EOF on WebSocket"
        buf.extend(chunk)
    return bytes(buf)


def _ws_recv_frame(sock: socket.socket) -> Tuple[bool, int, bytes]:
    b1, b2 = _ws_recv_exact(sock, 2)
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _ws_recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _ws_recv_exact(sock, 8))[0]
    mask = _ws_recv_exact(sock, 4) if masked else None
    payload = _ws_recv_exact(sock, length)
    if mask is not None:
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return fin, opcode, payload


def _ws_recv_json(sock: socket.socket) -> Dict[str, Any]:
    fin, opcode, payload = _ws_recv_frame(sock)
    assert fin and opcode == OP_TEXT
    return json.loads(payload.decode("utf-8"))


def test_websocket_duplex_door_full_lifecycle_and_guards(tmp_path: Path):
    """Real loopback `HttpDoor` WebSocket `/v1/duplex/ws` integration test:
    - 401 without Bearer token
    - 422 when container lacks `flow.duplex`
    - 101 Switching Protocols + RFC 6455 accept key
    - 409 on a second simultaneous connection
    - Ping/Pong RFC 6455
    - `session.prepare`, `unit.push` (listen + speak with base64 and binary PCM16)
    - `session.break` -> silence & `is_listen=True, end_of_turn=True`
    - `session.resume`, `session.reset(reset_token2wav_cache=False)`
    - `session.close` releases the lock so a new connection succeeds (101).
    """
    # 1. Refusal 422 when container has no flow.duplex
    runner_no_dup = _FakeDoorDuplexRunner()
    daemon_no_dup = _FakeDoorDaemon(_FakeDoorEngine(runner_no_dup, duplex_supported=False))
    door_no_dup = HttpDoor(daemon_no_dup, host="127.0.0.1", port=0, api_key="secret-key")
    door_no_dup.spool_root = tmp_path / "spool_nodup"
    info_nd = door_no_dup.open()
    try:
        s422, st422, _, _ = _ws_raw_handshake(info_nd["port"], api_key="secret-key")
        s422.close()
        assert st422 == 422
    finally:
        door_no_dup.close()

    # 2. Full lifecycle on a duplex-enabled door with Bearer auth
    runner = _FakeDoorDuplexRunner(sample_rate=24000)
    daemon = _FakeDoorDaemon(_FakeDoorEngine(runner, duplex_supported=True))
    door = HttpDoor(daemon, host="127.0.0.1", port=0, api_key="secret-key")
    door.spool_root = tmp_path / "spool_dup"
    info = door.open()
    port = info["port"]
    try:
        # 401 without Bearer token
        s401, st401, _, _ = _ws_raw_handshake(port, api_key=None)
        s401.close()
        assert st401 == 401

        # 101 Switching Protocols
        ws_key = "dGhlIHNhbXBsZSBub25jZQ=="
        sock, status, headers, _ = _ws_raw_handshake(port, api_key="secret-key", ws_key=ws_key)
        try:
            assert status == 101
            assert headers.get("sec-websocket-accept") == compute_accept_key(ws_key)

            # 409 on a second concurrent WebSocket connection
            s409, st409, _, _ = _ws_raw_handshake(port, api_key="secret-key")
            s409.close()
            assert st409 == 409

            # RFC 6455 Ping / Pong
            _ws_send_masked(sock, OP_PING, b"nbx-ping")
            fin, op, payload = _ws_recv_frame(sock)
            assert fin and op == OP_PONG and payload == b"nbx-ping"

            # session.prepare
            _ws_send_masked(
                sock,
                OP_TEXT,
                json.dumps({"type": "session.prepare", "binary_audio": True, "seed": 7}).encode("utf-8"),
            )
            ready = _ws_recv_json(sock)
            assert ready["type"] == "session.ready"
            assert ready["input_sample_rate"] == 16000
            assert ready["output_sample_rate"] == 24000
            assert ready["sample_rate"] == 24000
            assert ready["unit_ms"] == 1000
            assert ready["first_unit_ms"] == 1035

            # unit.push #1 -> listen (is_listen=True, silence)
            pcm_in = (np.zeros(1600, dtype="<i2")).tobytes()
            _ws_send_masked(
                sock,
                OP_TEXT,
                json.dumps({"type": "unit.push", "audio_b64": base64.b64encode(pcm_in).decode("ascii")}).encode("utf-8"),
            )
            res1 = _ws_recv_json(sock)
            assert res1["type"] == "unit.result"
            assert res1["is_listen"] is True
            assert res1["text"] == ""
            pcm1 = np.frombuffer(base64.b64decode(res1["audio_pcm16_b64"]), dtype="<i2")
            assert pcm1.size == 480 and int(np.max(np.abs(pcm1))) == 0
            fin_b1, op_b1, bin1 = _ws_recv_frame(sock)
            assert fin_b1 and op_b1 == OP_BINARY and bin1 == base64.b64decode(res1["audio_pcm16_b64"])

            # unit.push #2 -> speak (is_listen=False, text + PCM16 base64 + binary frame)
            _ws_send_masked(sock, OP_TEXT, json.dumps({"type": "unit.push", "text": "hi"}).encode("utf-8"))
            res2 = _ws_recv_json(sock)
            assert res2["type"] == "unit.result"
            assert res2["is_listen"] is False
            assert res2["text"] == "unit-2"
            raw_b64_2 = base64.b64decode(res2["audio_pcm16_b64"])
            pcm2 = np.frombuffer(raw_b64_2, dtype="<i2")
            assert pcm2.size == 480 and int(np.max(np.abs(pcm2))) > 0
            fin_b2, op_b2, bin2 = _ws_recv_frame(sock)
            assert fin_b2 and op_b2 == OP_BINARY and bin2 == raw_b64_2

            # session.break -> next unit yields is_listen=True, end_of_turn=True, silence
            _ws_send_masked(sock, OP_TEXT, json.dumps({"type": "session.break"}).encode("utf-8"))
            ack_brk = _ws_recv_json(sock)
            assert ack_brk == {"type": "session.ack", "action": "break"}

            _ws_send_masked(sock, OP_TEXT, json.dumps({"type": "unit.push", "binary_audio": False}).encode("utf-8"))
            res_brk = _ws_recv_json(sock)
            assert res_brk["is_listen"] is True
            assert res_brk["end_of_turn"] is True
            assert res_brk["text"] == ""
            pcm_brk = np.frombuffer(base64.b64decode(res_brk["audio_pcm16_b64"]), dtype="<i2")
            assert int(np.max(np.abs(pcm_brk))) == 0

            # session.resume -> speaks again
            _ws_send_masked(sock, OP_TEXT, json.dumps({"type": "session.resume"}).encode("utf-8"))
            assert _ws_recv_json(sock) == {"type": "session.ack", "action": "resume"}
            _ws_send_masked(sock, OP_TEXT, json.dumps({"type": "unit.push", "binary_audio": False}).encode("utf-8"))
            res_res = _ws_recv_json(sock)
            assert res_res["is_listen"] is False and res_res["text"].startswith("unit-")

            # session.reset(reset_token2wav_cache=False)
            _ws_send_masked(
                sock,
                OP_TEXT,
                json.dumps({"type": "session.reset", "reset_token2wav_cache": False}).encode("utf-8"),
            )
            assert _ws_recv_json(sock) == {"type": "session.ack", "action": "reset"}
            assert runner.reset_calls == [False]

            # session.close -> frees lock
            _ws_send_masked(sock, OP_TEXT, json.dumps({"type": "session.close"}).encode("utf-8"))
            assert _ws_recv_json(sock) == {"type": "session.closed"}
            fin_c, op_c, _ = _ws_recv_frame(sock)
            assert fin_c and op_c == OP_CLOSE
        finally:
            sock.close()

        # Wait briefly for handler cleanup to release lock, then reconnect -> 101
        reconnected = False
        for _ in range(20):
            s2, st2, _, _ = _ws_raw_handshake(port, api_key="secret-key")
            s2.close()
            if st2 == 101:
                reconnected = True
                break
            time.sleep(0.05)
        assert reconnected, "Expected a new WebSocket connection to succeed after session.close"
    finally:
        door.close()


def _http_post_raw(port: int, path: str, body: Dict[str, Any], *, api_key: str) -> Tuple[int, str, bytes]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read()


def _parse_sse_events(raw: bytes) -> List[Any]:
    events: List[Any] = []
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: "):].strip()
        if payload == "[DONE]":
            events.append("[DONE]")
        else:
            events.append(json.loads(payload))
    return events


def test_half_duplex_sse_chat_completions_door(tmp_path: Path):
    """Real loopback `HttpDoor` half-duplex `/v1/chat/completions` integration test:
    - `session_id`, `reset_session=True`, `is_last_chunk=False` (prefill only)
    - `is_last_chunk=True` + `stream=True` + `generate_audio=True` (SSE text + PCM16 base64 + sample_rate)
    - `is_last_chunk=True` + `stream=True` + `generate_audio=False` (text only)
    - `enable_speculative_snapshot` / `restore_speculative_snapshot` wired to runner.
    """
    runner = _FakeDoorDuplexRunner(sample_rate=24000)
    daemon = _FakeDoorDaemon(_FakeDoorEngine(runner, duplex_supported=True))
    door = HttpDoor(daemon, host="127.0.0.1", port=0, api_key="hd-key")
    door.spool_root = tmp_path / "spool_hd"
    info = door.open()
    port = info["port"]
    try:
        # 1. Prefill only: reset_session=True, is_last_chunk=False
        st1, _, raw1 = _http_post_raw(
            port,
            "/v1/chat/completions",
            {
                "model": "fake-duplex",
                "session_id": "sess-1",
                "reset_session": True,
                "is_last_chunk": False,
                "messages": [{"role": "user", "content": "chunk one"}],
            },
            api_key="hd-key",
        )
        assert st1 == 200
        body1 = json.loads(raw1.decode("utf-8"))
        assert body1["session_id"] == "sess-1"
        assert body1["choices"][0]["finish_reason"] is None
        assert runner.hd_reset_calls == [("sess-1", True)]
        assert len(runner.hd_prefill_calls) == 1
        assert len(runner.hd_generate_calls) == 0

        # 2. Final chunk with stream=True, generate_audio=True, enable_speculative_snapshot=True
        st2, ct2, raw2 = _http_post_raw(
            port,
            "/v1/chat/completions",
            {
                "model": "fake-duplex",
                "session_id": "sess-1",
                "is_last_chunk": True,
                "stream": True,
                "generate_audio": True,
                "enable_speculative_snapshot": True,
                "messages": [{"role": "user", "content": "chunk two"}],
            },
            api_key="hd-key",
        )
        assert st2 == 200
        assert "text/event-stream" in ct2
        ev2 = _parse_sse_events(raw2)
        assert ev2[-1] == "[DONE]"
        audio_deltas = [
            e["choices"][0]["delta"]["audio"]
            for e in ev2
            if isinstance(e, dict) and "audio" in e["choices"][0]["delta"]
        ]
        text_parts = [
            e["choices"][0]["delta"]["content"]
            for e in ev2
            if isinstance(e, dict) and e["choices"][0]["delta"].get("content")
        ]
        assert "".join(text_parts) == "Hello world!"
        assert len(audio_deltas) == 2
        assert audio_deltas[0]["sample_rate"] == 24000
        assert audio_deltas[0]["format"] == "pcm16"
        assert len(base64.b64decode(audio_deltas[0]["data"])) == 240 * 2
        assert runner.hd_generate_calls[-1]["enable_speculative_snapshot"] is True

        # 3. Text-only SSE + restore_speculative_snapshot=True
        st3, _, raw3 = _http_post_raw(
            port,
            "/v1/chat/completions",
            {
                "model": "fake-duplex",
                "session_id": "sess-1",
                "is_last_chunk": True,
                "stream": True,
                "generate_audio": False,
                "restore_speculative_snapshot": True,
                "messages": [{"role": "user", "content": "retry"}],
            },
            api_key="hd-key",
        )
        assert st3 == 200
        ev3 = _parse_sse_events(raw3)
        assert ev3[-1] == "[DONE]"
        assert all(
            "audio" not in e["choices"][0]["delta"]
            for e in ev3
            if isinstance(e, dict)
        )
        assert runner.hd_generate_calls[-1]["generate_audio"] is False
        assert runner.hd_generate_calls[-1]["restore_speculative_snapshot"] is True
    finally:
        door.close()


def _create_synthetic_wav_and_mp4(tmp_path: Path, *, sr: int = 16000, duration_s: float = 2.5) -> Tuple[Path, Path]:
    ffmpeg_exe = ffmpeg_library().get_ffmpeg_exe()
    wav_path = tmp_path / "input.wav"
    t = np.arange(int(round(sr * duration_s)), dtype=np.float32) / float(sr)
    sig = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    pcm16 = np.round(np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    mp4_path = tmp_path / "input.mp4"
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=blue:s=64x64:r=2:d={duration_s}",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(mp4_path),
    ]
    done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    assert done.returncode == 0, f"ffmpeg synthetic mp4 failed: {done.stderr.decode('utf-8', 'replace')}"
    return wav_path, mp4_path


def test_cli_duplex_options_and_ffmpeg_media_io(tmp_path: Path, capsys):
    """CLI `--duplex` binding + `duplex_media.py` FFmpeg I/O for `.wav` and `.mp4`."""
    wav_in, mp4_in = _create_synthetic_wav_and_mp4(tmp_path, sr=16000, duration_s=2.5)

    # CLI option resolution & binding
    args_wav = SimpleNamespace(
        duplex=True,
        audio=[str(wav_in)],
        input_video=None,
        output=None,
        duplex_window="basic",
        reference_audio=None,
    )
    in_w, out_w = resolve_duplex_io(args_wav)
    assert in_w == str(wav_in) and out_w == "duplex_output.wav"
    bound: Dict[str, Any] = {}
    bind_duplex_inputs(args_wav, bound)
    assert bound["duplex"] is True and bound["global.duplex_window"] == "basic"

    args_mp4 = SimpleNamespace(
        duplex=True,
        audio=None,
        input_video=[str(mp4_in)],
        output=None,
        duplex_window=None,
        reference_audio=None,
    )
    in_v, out_v = resolve_duplex_io(args_mp4)
    assert in_v == str(mp4_in) and out_v == "duplex_output.mp4"

    with pytest.raises(ValueError, match="requires an input media file"):
        resolve_duplex_io(SimpleNamespace(duplex=True, audio=None, input_video=None, output=None))
    with pytest.raises(ValueError, match="must have extension .wav or .mp4"):
        resolve_duplex_io(SimpleNamespace(duplex=True, audio=str(wav_in), input_video=None, output="bad.ogg"))

    # Media chunking: first_unit_ms=1035 -> 16560 samples, then unit_ms=1000 -> 16000 samples
    wav_chunks, has_vid_w = duplex_media.extract_duplex_media_chunks(
        wav_in, sample_rate=16000, first_unit_ms=1035, unit_ms=1000
    )
    assert has_vid_w is False
    assert len(wav_chunks) == 3
    assert wav_chunks[0].audio.shape == (16560,)
    assert wav_chunks[1].audio.shape == (16000,)
    assert wav_chunks[2].audio.shape == (16000,)
    assert all(len(c.frames) == 0 for c in wav_chunks)

    mp4_chunks, has_vid_m = duplex_media.extract_duplex_media_chunks(
        mp4_in, sample_rate=16000, first_unit_ms=1035, unit_ms=1000
    )
    assert has_vid_m is True
    assert len(mp4_chunks) >= 2
    assert mp4_chunks[0].audio.shape == (16560,)
    assert len(mp4_chunks[0].frames) >= 1

    # Output writing (.wav + .duplex.json and .mp4 + .duplex.json)
    out_sr = 24000
    resp_audio = (0.2 * np.sin(2.0 * np.pi * 330.0 * np.arange(out_sr * 2, dtype=np.float32) / out_sr)).astype(np.float32)
    units = [
        {"index": 0, "is_listen": True, "end_of_turn": False, "text": ""},
        {"index": 1, "is_listen": False, "end_of_turn": True, "text": "Hello duplex"},
    ]

    wav_out, wav_json = duplex_media.write_duplex_wav_output(
        tmp_path / "out.wav", audio=resp_audio, sample_rate=out_sr, units=units
    )
    assert wav_out.is_file() and wav_json.is_file()
    assert wav_out.read_bytes()[:4] == b"RIFF"
    decoded_w = duplex_media.load_audio_mono_via_ffmpeg(wav_out, sample_rate=out_sr)
    assert decoded_w.shape[0] == resp_audio.shape[0]
    wj = json.loads(wav_json.read_text(encoding="utf-8"))
    assert wj["sample_rate"] == out_sr and len(wj["units"]) == 2

    mp4_out, mp4_json = duplex_media.write_duplex_mp4_output(
        tmp_path / "out.mp4",
        source_video_path=mp4_in,
        audio=resp_audio,
        sample_rate=out_sr,
        units=units,
        unit_ms=1000,
        first_unit_ms=1035,
    )
    assert mp4_out.is_file() and mp4_json.is_file()
    assert b"ftyp" in mp4_out.read_bytes()[:32]
    assert duplex_media._has_video_stream(mp4_out) is True
    decoded_m = duplex_media.load_audio_mono_via_ffmpeg(mp4_out, sample_rate=out_sr)
    assert decoded_m.size > 0
    mj = json.loads(mp4_json.read_text(encoding="utf-8"))
    assert mj["sample_rate"] == out_sr and mj["units"][1]["text"] == "Hello duplex"

    rc = finish_duplex_run({"global.duplex_output": str(wav_out), "global.duplex_json": str(wav_json), "global.duplex_units": units})
    assert rc == 0
    captured = capsys.readouterr().out
    assert f"SAVED: {wav_out}" in captured and f"SAVED: {wav_json}" in captured


# ---------------------------------------------------------------------------
# 4. Explicit tests killing the 5 required mutants (M1..M5)
# ---------------------------------------------------------------------------

def test_mutant_m1_truncate_flow_caches_order_and_side():
    """Kill M1: `truncate_flow_caches` must keep `cat(cache[:r], cache[-100:])`.
    Swapping tail before ref (`cat(cache[-100:], cache[:r])`) or keeping the
    wrong side (`cache[:r+100]`) changes the cache and fails the check."""
    contract = read_duplex_contract(_synthetic_topology())
    t2w = Token2WavStreamState(contract)
    ref_frames = 6
    tail = 100
    total = ref_frames + tail + 24  # 130 > 106

    positions = np.arange(total, dtype=np.float32)
    conf_att = np.broadcast_to(positions[None, None, None, :, None], (2, 1, 2, total, 4)).copy()
    est_att = np.broadcast_to(positions[None, None, None, None, :, None], (3, 2, 2, 2, total, 4)).copy()

    conf_tr, est_tr = t2w.truncate_flow_caches(conf_att, est_att, ref_frames)
    expected_pos = np.concatenate([np.arange(ref_frames, dtype=np.float32), np.arange(total - tail, total, dtype=np.float32)])

    assert np.array_equal(conf_tr[0, 0, 0, :, 0], expected_pos)
    assert np.array_equal(est_tr[0, 0, 0, 0, :, 0], expected_pos)

    # Mutant M1a: swapped order (tail before ref)
    mutant_swapped = np.concatenate([conf_att[:, :, :, -tail:, :], conf_att[:, :, :, :ref_frames, :]], axis=3)
    assert not np.array_equal(mutant_swapped[0, 0, 0, :, 0], expected_pos)

    # Mutant M1b: truncated wrong side (kept stale middle frames `[:r+100]`)
    mutant_wrong_side = conf_att[:, :, :, : ref_frames + tail, :]
    assert not np.array_equal(mutant_wrong_side[0, 0, 0, :, 0], expected_pos)


class _SpyKVWrapper:
    """Minimal KV cache spy counting resets and tracking appended length."""

    def __init__(self) -> None:
        self.seq_len = 0
        self.reset_count = 0
        self._is_prefill = False
        self._whole_pages = False
        self._call_count = 0
        self._position_offset = 0
        self._chunk_real = None
        self._chunk_start = 0
        self._chunk_masks: Dict[int, Any] = {}
        self.cache = self

    def get_seq_len(self) -> int:
        return self.seq_len

    def get_cache_len(self) -> int:
        return self.seq_len

    def reset(self) -> None:
        self.seq_len = 0
        self.reset_count += 1

    def set_decode_mode(self, **_kwargs) -> None:
        pass

    def update_position_offset(self) -> None:
        pass

    def begin_chunk(self, cur_len: int, seq_len: int, **_kwargs) -> None:
        pass


def _make_triton_runner_for_turn_mutants(tmp_path: Path):
    """Build a Triton `DuplexRunner` with spy KV caches and controllable spoken units."""
    import nbxtensor
    from nbxtensor import DType
    from neurobrix.triton.flow.duplex import DuplexRunner as TritonDuplexRunner

    cache_path = _write_synthetic_cache(tmp_path)
    topo = _synthetic_topology()
    pkg = SimpleNamespace(cache_path=cache_path, topology=topo)
    ctx = SimpleNamespace(
        primary_device="cpu",
        pkg=pkg,
        modules={"tokenizer": _SimpleTokenizer()},
        variable_resolver=SimpleNamespace(resolved={}),
        executors={},
        persistent_mode=False,
        compute_dtype=lambda _name: DType.float32,
    )
    vlm_flow = SimpleNamespace(
        ctx=ctx,
        _decoder=lambda: ("llm", None, None),
        duplex_decoder_spec=lambda: ("llm", None, None, DType.float32),
        _ensure_weights_loaded=lambda _c: None,
        _execute_component=lambda _c, _m, _a: None,
        _get_component_output=lambda _c: None,
    )
    runner = TritonDuplexRunner(vlm_flow)
    runner.dev = "cpu"
    runner._vocoder.dev = "cpu"

    llm_kv = _SpyKVWrapper()
    tts_kv = _SpyKVWrapper()
    runner._llm_kv = llm_kv
    runner._tts_kv = tts_kv

    scripted_tokens: List[int] = []
    tts_start_positions: List[int] = []

    def _embed(ids: Sequence[int]):
        return nbxtensor.zeros((1, len(ids), 16), dtype=DType.float32, device="cpu")

    def _llm_fwd(embeds, *, return_logits: bool = False):
        seq_len = int(embeds.shape[1])
        llm_kv.seq_len += seq_len
        hidden = nbxtensor.zeros((1, seq_len, 16), dtype=DType.float32, device="cpu")
        if not return_logits:
            return hidden, None
        logits = np.full((256,), -10.0, dtype=np.float32)
        nxt = scripted_tokens.pop(0) if scripted_tokens else runner.contract.tokens.listen
        logits[nxt] = 10.0
        return hidden, logits

    def _build_tts_cond(voice_items):
        return nbxtensor.zeros((1, max(1, len(voice_items) + 1), 16), dtype=DType.float32, device="cpu")

    def _run_tts(cond, *, start_pos: int, **_kw):
        tts_start_positions.append(int(start_pos))
        tts_kv.seq_len += int(cond.shape[1]) + 3
        return [10, 11, 12]

    def _run_t2w(_t2w, codes, **_kw):
        return np.full((480,), 0.25, dtype=np.float32) if codes else None

    runner._embed_llm_tokens = _embed  # type: ignore[method-assign]
    runner._llm_forward_embeds = _llm_fwd  # type: ignore[method-assign]
    runner._build_tts_condition = _build_tts_cond  # type: ignore[method-assign]
    runner._run_tts_chunk = _run_tts  # type: ignore[method-assign]
    runner._vocoder.run_tokens = _run_t2w  # type: ignore[method-assign]
    runner._vocoder.setup_cache = lambda *_a, **_kw: True  # type: ignore[method-assign]
    return runner, llm_kv, tts_kv, scripted_tokens, tts_start_positions


def test_mutant_m2_tts_kv_preserved_mid_turn_and_reset_only_on_eot_or_break(tmp_path: Path):
    """Kill M2: `tts.model` KV cache must be preserved across consecutive spoken
    units within the same turn (`end_of_turn=False`) and reset ONLY when
    `end_of_turn=True` or `set_break_event()` is called."""
    runner, _llm_kv, tts_kv, scripted, tts_positions = _make_triton_runner_for_turn_mutants(tmp_path)
    tok = runner.contract.tokens
    runner.prepare(overrides={"generate_audio": True})
    resets_after_prepare = tts_kv.reset_count

    # Unit 1: speak token 10, then chunk_eos -> end_of_turn=False
    scripted[:] = [tok.speak, 10, tok.chunk_eos]
    runner.streaming_prefill(text_list=["u1"])
    r1 = runner.streaming_generate()
    assert r1.is_listen is False and r1.end_of_turn is False
    assert tts_kv.reset_count == resets_after_prepare, "M2: tts KV was wrongly reset mid-turn!"
    assert tts_kv.seq_len > 0
    assert tts_positions[-1] == 0

    # Unit 2: speak token 11, then chunk_eos -> still same turn, KV preserved and start_pos advances
    scripted[:] = [tok.speak, 11, tok.chunk_eos]
    runner.streaming_prefill(text_list=["u2"])
    r2 = runner.streaming_generate()
    assert r2.is_listen is False and r2.end_of_turn is False
    assert tts_kv.reset_count == resets_after_prepare, "M2: tts KV was wrongly reset mid-turn on unit 2!"
    assert tts_positions[-1] > 0

    # Unit 3: speak token 12, then turn_eos -> end_of_turn=True -> tts KV resets now
    scripted[:] = [tok.speak, 12, tok.turn_eos]
    runner.streaming_prefill(text_list=["u3"])
    r3 = runner.streaming_generate()
    assert r3.is_listen is False and r3.end_of_turn is True
    assert tts_kv.reset_count == resets_after_prepare + 1
    assert tts_kv.seq_len == 0

    # New turn unit 4 (mid-turn), then session.break -> resets tts KV
    scripted[:] = [tok.speak, 10, tok.chunk_eos]
    runner.streaming_prefill(text_list=["u4"])
    r4 = runner.streaming_generate()
    assert r4.end_of_turn is False and tts_kv.seq_len > 0
    runner.set_break_event()
    assert tts_kv.reset_count == resets_after_prepare + 2
    assert tts_kv.seq_len == 0


def test_mutant_m3_session_break_yields_listen_eot_silence_and_resume_recovers(tmp_path: Path):
    """Kill M3: `set_break_event()` forces the next unit to return
    `is_listen=True`, `end_of_turn=True`, empty text, and silence;
    `clear_break_event()` restores speaking."""
    runner, _llm_kv, _tts_kv, scripted, _ = _make_triton_runner_for_turn_mutants(tmp_path)
    tok = runner.contract.tokens
    runner.prepare(overrides={"generate_audio": True})

    scripted[:] = [tok.speak, 10, tok.chunk_eos]
    r_before = runner.push_unit(text_list=["a"])
    assert r_before.is_listen is False and list(r_before.token_ids) == [10]

    runner.set_break_event()
    scripted[:] = [tok.speak, 11, tok.chunk_eos]
    r_brk = runner.push_unit(text_list=["b"])
    assert r_brk.is_listen is True
    assert r_brk.end_of_turn is True
    assert list(r_brk.token_ids) == []
    assert r_brk.audio_waveform is not None
    assert float(np.max(np.abs(r_brk.audio_waveform))) == 0.0

    runner.clear_break_event()
    scripted[:] = [tok.speak, 12, tok.turn_eos]
    r_after = runner.push_unit(text_list=["c"])
    assert r_after.is_listen is False
    assert r_after.end_of_turn is True
    assert 12 in r_after.token_ids
    assert "again" in runner.decode_ids(r_after.token_ids)
    assert r_after.audio_waveform is not None
    assert float(np.max(np.abs(r_after.audio_waveform))) > 0.0


def test_mutant_m4_half_duplex_last_chunk_right_pads_to_sample_rate():
    """Kill M4: in half-duplex, a final audio chunk shorter than `sample_rate`
    (1.0 s = 16000 samples at 16 kHz) must be right-padded with zeros to
    exactly `sample_rate` samples."""
    contract = read_duplex_contract(_synthetic_topology())
    sr = 16000
    ext = StreamingMelExtractor(
        contract,
        sample_rate=sr,
        n_fft=400,
        hop_length=160,
        n_mels=80,
    )
    first_wave = np.full(sr, 0.05, dtype=np.float32)
    ext.push_half_duplex_audio(first_wave, is_last_chunk=False)

    short_tail = np.full(4000, 0.1, dtype=np.float32)
    plan_padded = ext.push_half_duplex_audio(short_tail, is_last_chunk=True)
    assert plan_padded.mel.shape[2] == 100

    ext_mutant = StreamingMelExtractor(
        contract,
        sample_rate=sr,
        n_fft=400,
        hop_length=160,
        n_mels=80,
    )
    ext_mutant.push_half_duplex_audio(first_wave, is_last_chunk=False)
    plan_unpadded = ext_mutant.push_half_duplex_audio(short_tail, is_last_chunk=False)
    assert plan_unpadded.mel.shape[2] < 100
    assert plan_padded.mel.shape[2] != plan_unpadded.mel.shape[2]


def test_mutant_m5_run_offline_duplex_dispatches_wav_vs_mp4(tmp_path: Path, monkeypatch):
    """Kill M5: `run_offline_duplex` must dispatch `.wav` outputs to
    `write_duplex_wav_output` (valid RIFF WAVE + `.duplex.json`) and `.mp4`
    outputs (with video input) to `write_duplex_mp4_output` (valid `ftyp` MP4
    + `.duplex.json`)."""
    wav_in, mp4_in = _create_synthetic_wav_and_mp4(tmp_path, sr=16000, duration_s=1.5)
    runner, _, _, _, _ = _make_triton_runner_for_turn_mutants(tmp_path / "runner")

    def _fake_push_unit(**_kw):
        return FullDuplexUnitResult(
            is_listen=False,
            end_of_turn=True,
            token_ids=(10, 11),
            voice_items=(),
            fed_token_ids=(),
            audio_waveform=np.linspace(-0.2, 0.2, 24000, dtype=np.float32),
            force_flush=False,
            tts_min_new_tokens=0,
            tts_max_new_tokens=0,
            window_action=None,
        )

    runner.push_unit = _fake_push_unit  # type: ignore[method-assign]

    calls: List[str] = []
    orig_wav = duplex_media.write_duplex_wav_output
    orig_mp4 = duplex_media.write_duplex_mp4_output

    def _spy_wav(*args, **kwargs):
        calls.append("wav")
        return orig_wav(*args, **kwargs)

    def _spy_mp4(*args, **kwargs):
        calls.append("mp4")
        return orig_mp4(*args, **kwargs)

    monkeypatch.setattr(duplex_media, "write_duplex_wav_output", _spy_wav)
    monkeypatch.setattr(duplex_media, "write_duplex_mp4_output", _spy_mp4)

    out_wav_path = tmp_path / "result.wav"
    res_w = runner.run_offline_duplex(input_path=str(wav_in), output_path=str(out_wav_path))
    assert calls == ["wav"]
    assert Path(res_w["output_path"]).read_bytes()[:4] == b"RIFF"
    assert Path(res_w["output_path"]).read_bytes()[8:12] == b"WAVE"
    assert Path(res_w["sidecar_path"]).is_file()

    out_mp4_path = tmp_path / "result.mp4"
    res_m = runner.run_offline_duplex(input_path=str(mp4_in), output_path=str(out_mp4_path))
    assert calls == ["wav", "mp4"]
    assert b"ftyp" in Path(res_m["output_path"]).read_bytes()[:32]
    assert duplex_media._has_video_stream(Path(res_m["output_path"])) is True
    assert Path(res_m["sidecar_path"]).is_file()


def test_is_purely_tied_contract_and_duplex_settle_preserves_media_and_ref_audio(tmp_path: Path):
    from neurobrix.core.runtime.tied_weights import is_purely_tied
    from neurobrix.core.runtime.request_options import model_of, settle

    topo = {
        "components": {
            "apm": {}, "vpm": {}, "speaker_encoder": {}, "speech_tokenizer": {}, "hift": {},
            "apm_stream": {
                "tied_weights": [
                    {"param": "w0", "source_component": "apm", "source_weight": "w0"}
                ]
            },
        },
        "flow": {
            "type": "vlm",
            "vlm": {"vision_component": "vpm", "audio_component": "apm"},
            "speech": {"components": {"speaker_encoder": "speaker_encoder", "speech_tokenizer": "speech_tokenizer", "vocoder": "hift"}, "reference_turn": {"before": "", "after": ""}, "vocoder": {"sample_rate": 24000}},
            "duplex": {
                "components": {
                    "audio_encoder": "apm_stream",
                    "flow_encoder": "flow_encoder_stream",
                    "flow_decoder": "flow_dit_stream",
                    "vocoder": "hift_stream",
                }
            },
        },
    }
    comp_dir = tmp_path / "components" / "apm_stream"
    comp_dir.mkdir(parents=True)
    (comp_dir / "weights_index.json").write_text(json.dumps({"shards": {}, "tensors": {}}), encoding="utf-8")
    assert is_purely_tied(topo, tmp_path, "apm_stream") is True
    assert is_purely_tied(topo, tmp_path, "apm") is False

    (comp_dir / "weights_index.json").write_text(json.dumps({"shards": {"0": "s.safetensors"}, "tensors": {"a": {}}}), encoding="utf-8")
    assert is_purely_tied(topo, tmp_path, "apm_stream") is False

    proc_dir = tmp_path / "modules" / "processor"
    proc_dir.mkdir(parents=True)
    (proc_dir / "preprocessor_config.json").write_text(json.dumps({"video": {"kind": "frames"}, "image": {"kind": "frames"}}), encoding="utf-8")
    m = model_of(tmp_path, {"family": "multimodal", "model_name": "fake"}, topo, {"lm_config": {}})
    settled = settle(m, {"duplex": True, "input_video": "/tmp/a.mp4", "reference_audio": "/tmp/r.wav"})
    assert "reference_audio" not in settled.unread
    assert "input_video" not in settled.unread
    assert "input_video" not in settled.runs_as


def test_ffmpeg_mp4_mux_omits_shortest_and_enforces_timeout(tmp_path: Path, monkeypatch):
    cmd_burn = duplex_media._build_mp4_mux_cmd(
        "ffmpeg", tmp_path / "in.mp4", tmp_path / "a.wav", tmp_path / "out.mp4",
        srt_tmp=tmp_path / "subs.srt", burn_subs=True,
    )
    cmd_copy = duplex_media._build_mp4_mux_cmd(
        "ffmpeg", tmp_path / "in.mp4", tmp_path / "a.wav", tmp_path / "out.mp4",
        srt_tmp=tmp_path / "subs.srt", burn_subs=False,
    )
    assert "-shortest" not in cmd_burn
    assert "-shortest" not in cmd_copy

    seen = {}
    def _fake_run(cmd, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")
    monkeypatch.setattr(duplex_media.subprocess, "run", _fake_run)
    duplex_media._run_ffmpeg_mux(cmd_burn, tmp_path)
    assert seen["timeout"] is not None and seen["timeout"] > 0

    def _timeout_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 1))
    monkeypatch.setattr(duplex_media.subprocess, "run", _timeout_run)
    with pytest.raises(RuntimeError, match="timed out"):
        duplex_media._run_ffmpeg_mux(cmd_burn, tmp_path)


# =============================================================================
# Real DuplexRunner (PyTorch + Triton) door & warm-serve integration tests (#4095 QA 3896)
# =============================================================================

def _make_real_runner_for_doors(tmp_path: Path, backend: str, *, defaults: Optional[Dict[str, Any]] = None):
    """Build a real PyTorch or Triton `DuplexRunner` wired with lightweight component spies."""
    from neurobrix.core.module.tokenizer.contract import TokenizerFacts
    cache_path = _write_synthetic_cache(tmp_path)
    topo = _synthetic_topology()
    pkg = SimpleNamespace(cache_path=cache_path, topology=topo, defaults=defaults or {})
    tok = _SimpleTokenizer()
    tok.facts = TokenizerFacts(
        where="synthetic", config={}, tokenizer_class="Synthetic",
        bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
        bos_token_id=1, eos_token_id=2, pad_token_id=0, unk_token_id=0,
        add_bos_token=False, add_eos_token=False, model_max_length=None,
        padding_side="right", truncation_side="right", legacy=False,
        do_lower_case=False, added_tokens_decoder={}, chat_template=None,
    )

    if backend == "pytorch":
        import torch
        from neurobrix.pytorch.core.flow.duplex import DuplexRunner as RunnerCls
        ctx = SimpleNamespace(
            primary_device="cpu",
            pkg=pkg,
            modules={"tokenizer": tok},
            variable_resolver=SimpleNamespace(resolved={}),
            executors={},
            persistent_mode=False,
            compute_dtype=lambda _name: torch.float32,
        )
        vlm_flow = SimpleNamespace(
            ctx=ctx,
            _decoder=lambda: ("llm", None, None),
            duplex_decoder_spec=lambda: ("llm", None, None, torch.float32),
            _ensure_weights_loaded=lambda _c: None,
            _execute_component=lambda _c, _m, _a: None,
            _get_component_output=lambda _c: None,
        )
        runner = RunnerCls(vlm_flow)
        runner.device = torch.device("cpu")
        runner.dtype = torch.float32
        runner._vocoder.device = torch.device("cpu")
        runner._vocoder.dtype = torch.float32
        zeros_fn = lambda shape: torch.zeros(shape, dtype=torch.float32)
    else:
        import nbxtensor
        from nbxtensor import DType
        from neurobrix.triton.flow.duplex import DuplexRunner as RunnerCls
        ctx = SimpleNamespace(
            primary_device="cpu",
            pkg=pkg,
            modules={"tokenizer": tok},
            variable_resolver=SimpleNamespace(resolved={}),
            executors={},
            persistent_mode=False,
            compute_dtype=lambda _name: DType.float32,
        )
        vlm_flow = SimpleNamespace(
            ctx=ctx,
            _decoder=lambda: ("llm", None, None),
            duplex_decoder_spec=lambda: ("llm", None, None, DType.float32),
            _ensure_weights_loaded=lambda _c: None,
            _execute_component=lambda _c, _m, _a: None,
            _get_component_output=lambda _c: None,
        )
        runner = RunnerCls(vlm_flow)
        runner.dev = "cpu"
        runner._vocoder.dev = "cpu"
        runner._to_dev = lambda x: x
        zeros_fn = lambda shape: nbxtensor.zeros(shape, dtype=DType.float32, device="cpu")

    class _DoorSpyKV(_SpyKVWrapper):
        def __init__(self):
            super().__init__()
            self._branches = {}
            self._next_b = 0

        def new_branch(self):
            b = self._next_b
            self._next_b += 1
            self._branches[b] = 0
            return b

        def use_branch(self, b):
            self.seq_len = self._branches.get(b, 0)

        def branch_state(self):
            return self.seq_len

        def clone_branch(self, state=None):
            return self.seq_len if state is None else state

        def drop_branch(self, _b):
            pass

        def truncate(self, n):
            self.seq_len = int(n)

        def reset_for_new_sequence(self):
            self.reset()

    llm_kv = _DoorSpyKV()
    tts_kv = _DoorSpyKV()
    runner._llm_kv = llm_kv
    runner._tts_kv = tts_kv
    scripted: List[int] = []

    def _embed(ids: Sequence[int]):
        return zeros_fn((1, len(ids), 16))

    def _llm_fwd(embeds, *, return_logits: bool = False):
        seq_len = int(embeds.shape[1])
        llm_kv.seq_len += seq_len
        hidden = zeros_fn((1, seq_len, 16))
        if not return_logits:
            return hidden, None
        logits = np.full((256,), -10.0, dtype=np.float32)
        nxt = scripted.pop(0) if scripted else runner.contract.tokens.listen
        logits[nxt] = 10.0
        return hidden, logits

    def _encode_frames(frame_list, **_kw):
        return [zeros_fn((1, 4, 16)) for _ in frame_list], [1 for _ in frame_list]

    def _encode_audio(_plan, k_cache, v_cache):
        return zeros_fn((1, 2, 16)), k_cache, v_cache

    def _build_tts_cond(voice_items):
        return zeros_fn((1, max(1, len(voice_items) + 1), 16))

    def _run_tts(cond, *, start_pos: int = 0, **_kw):
        tts_kv.seq_len += int(cond.shape[1]) + 3
        return [101, 102, 103, 104]

    def _setup_vocoder(_t2w, **_kw):
        return True

    def _run_vocoder(_t2w, audio_tokens, **_kw):
        if not audio_tokens:
            return np.zeros(0, dtype=np.float32)
        return np.linspace(-0.25, 0.25, 240, dtype=np.float32)

    runner._embed_llm_tokens = _embed
    runner._llm_forward_embeds = _llm_fwd
    runner._encode_frame_list = _encode_frames
    runner._encode_audio_plan = _encode_audio
    runner._build_tts_condition = _build_tts_cond
    runner._run_tts_chunk = _run_tts
    runner._vocoder.setup_cache = _setup_vocoder
    runner._vocoder.run_tokens = _run_vocoder
    return runner, scripted


@pytest.mark.parametrize("backend", ["triton", "pytorch"])
def test_ws_and_half_duplex_doors_on_real_duplex_runner(tmp_path: Path, backend: str):
    """QA 3896 Blocker 1: exercise real HttpDoor /v1/duplex/ws and half-duplex /v1/chat/completions on REAL DuplexRunner."""
    if backend == "pytorch":
        pytest.importorskip("torch")
    import io
    from PIL import Image
    from neurobrix.serving.openai_api import duplex_ws
    from neurobrix.serving.openai_api.door import HttpDoor

    runner, scripted = _make_real_runner_for_doors(tmp_path / backend, backend)
    daemon = _FakeDoorDaemon(_FakeDoorEngine(runner, duplex_supported=True), model_name=f"real-{backend}")
    door = HttpDoor(daemon, host="127.0.0.1", port=0, api_key="secret-key")
    door.open()
    try:
        # --- 1. Full-duplex WebSocket on REAL DuplexRunner ---
        sock, status, _hdrs, _ = _ws_raw_handshake(door.port, api_key="secret-key")
        assert status == 101
        try:
            raw_pcm16 = np.zeros(1600, dtype=np.int16).tobytes()
            raw_pcm16_b64 = base64.b64encode(raw_pcm16).decode("ascii")
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "session.prepare",
                "system_prompt": "hi",
                "ref_audio_b64": raw_pcm16_b64,
                "ref_audio_sr": 16000,
                "vocoder_ref_audio_b64": raw_pcm16_b64,
                "vocoder_ref_audio_sr": 16000,
                "generate_audio": True,
                "seed": 7,
            }).encode("utf-8"))
            ready = _ws_recv_json(sock)
            assert ready["type"] == "session.ready"
            assert ready["input_sample_rate"] == 16000
            assert ready["output_sample_rate"] == 24000
            assert ready["sample_rate"] == 24000
            assert ready["unit_ms"] == 1000
            assert ready["first_unit_ms"] == 1035

            buf = io.BytesIO()
            Image.new("RGB", (8, 8), color=(10, 20, 30)).save(buf, format="PNG")
            frame_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            scripted[:] = [runner.contract.tokens.speak, 42, 43, runner.contract.tokens.unit_end]
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "unit.push",
                "audio_b64": raw_pcm16_b64,
                "frames_b64": [frame_b64],
                "text": "hello",
                "temperature": 0.5,
                "top_p": 0.8,
                "generate_audio": True,
            }).encode("utf-8"))
            res = _ws_recv_json(sock)
            assert res["type"] == "unit.result"
            assert res["is_listen"] is False
            assert res["text"] == "t42t43"
            assert res["audio_pcm16_b64"] != ""
            assert len(base64.b64decode(res["audio_pcm16_b64"])) == 240 * 2

            # Binary WebSocket audio frame -> push_unit(audio_waveform=...)
            scripted[:] = [runner.contract.tokens.listen]
            _ws_send_masked(sock, duplex_ws.OP_BINARY, raw_pcm16)
            res_bin = _ws_recv_json(sock)
            assert res_bin["type"] == "unit.result"
            assert res_bin["is_listen"] is True

            # session.break -> listen + end_of_turn, then resume, close
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({"type": "session.break"}).encode("utf-8"))
            assert _ws_recv_json(sock)["action"] == "break"
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({"type": "unit.push", "audio_b64": raw_pcm16_b64}).encode("utf-8"))
            res_brk = _ws_recv_json(sock)
            assert res_brk["is_listen"] is True and res_brk["end_of_turn"] is True
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({"type": "session.resume"}).encode("utf-8"))
            assert _ws_recv_json(sock)["action"] == "resume"
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({"type": "session.close"}).encode("utf-8"))
            assert _ws_recv_json(sock)["type"] == "session.closed"
        finally:
            sock.close()

        # --- 2. Half-duplex /v1/chat/completions on REAL DuplexRunner ---
        st1, _ct1, b1 = _http_post_raw(
            door.port, "/v1/chat/completions",
            {
                "model": f"real-{backend}", "session_id": f"hd-{backend}",
                "is_last_chunk": False, "omni_mode": True,
                "messages": [{"role": "user", "content": "chunk one"}],
            },
            api_key="secret-key",
        )
        assert st1 == 200
        assert json.loads(b1.decode("utf-8")).get("prefilled") is True

        scripted[:] = [10, 11, runner.contract.tokens.turn_eos]
        st2, ct2, b2 = _http_post_raw(
            door.port, "/v1/chat/completions",
            {
                "model": f"real-{backend}", "session_id": f"hd-{backend}",
                "is_last_chunk": True, "stream": True, "generate_audio": True,
                "max_tokens": 8, "temperature": 0.6, "top_p": 0.85,
                "length_penalty": 1.1, "audio_chunk_tokens": 2,
                "enable_speculative_snapshot": True,
                "messages": [{"role": "user", "content": "chunk two"}],
            },
            api_key="secret-key",
        )
        assert st2 == 200
        assert "text/event-stream" in ct2
        sse_events = [
            json.loads(line[6:])
            for line in b2.decode("utf-8").splitlines()
            if line.startswith("data: ") and line.strip() != "data: [DONE]"
        ]
        combined_text = "".join(
            ev["choices"][0]["delta"].get("content", "")
            for ev in sse_events if ev.get("choices")
        )
        assert "hello" in combined_text and "world" in combined_text
        assert any("audio" in ev["choices"][0]["delta"] for ev in sse_events if ev.get("choices"))
    finally:
        door.close()


def test_warm_serve_path_for_duplex_run(tmp_path: Path, monkeypatch, capsys):
    """QA 3896 Blocker 2: warm serve InferenceEngine accepts duplex_input/duplex_output, skips prepare_video_inputs, and returns duplex_result without outputs."""
    from neurobrix.serving.engine import InferenceEngine, _ReadKeys

    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    sidecar = tmp_path / "out.duplex.json"
    duplex_media._write_pcm16_wav(in_wav, np.zeros(8000, dtype=np.float32), 16000)

    eng = InferenceEngine.__new__(InferenceEngine)
    eng._pkg = SimpleNamespace(
        topology=_synthetic_topology(),
        manifest={"model_name": "synthetic-omni", "family": "multimodal"},
        defaults={},
    )
    cache_path = _write_synthetic_cache(tmp_path / "cache")
    pp = cache_path / "modules" / "processor" / "preprocessor_config.json"
    cfg = json.loads(pp.read_text(encoding="utf-8"))
    cfg["video"] = {"frame_sampling": "fps"}
    pp.write_text(json.dumps(cfg), encoding="utf-8")
    eng._container = SimpleNamespace(cache_path=cache_path, _cache_path=cache_path)
    eng._family = "multimodal"

    called_video = []
    import neurobrix.core.module.vision.input_processor as ip_mod
    monkeypatch.setattr(ip_mod, "prepare_video_inputs", lambda *a, **k: called_video.append(a) or {})

    args = SimpleNamespace(duplex=True, input_video=str(in_wav), audio=None, output=str(out_wav))
    warm_kw: Dict[str, Any] = {"input_video": str(in_wav), "mode": "audio"}
    assert duplex_media.prepare_warm_duplex_kwargs(args, warm_kw) is True
    warm_kw.pop("output_path", None)

    rk = _ReadKeys(warm_kw)
    inputs, _ = eng._request_inputs("", rk, dict(warm_kw))
    assert inputs["global.duplex"] is True
    assert inputs["global.duplex_input"] == str(in_wav.resolve())
    assert inputs["global.duplex_output"] == str(out_wav.resolve())
    assert called_video == [], "prepare_video_inputs must not run on duplex=True"

    fake_dr = {
        "output_path": str(out_wav),
        "sidecar_path": str(sidecar),
        "units": [{"index": 0, "is_listen": False, "text": "hello"}],
    }
    assert duplex_media.finish_duplex_run({"global.duplex_result": fake_dr}) == 0
    out_cold = capsys.readouterr().out
    assert f"SAVED: {out_wav}" in out_cold and f"SAVED: {sidecar}" in out_cold

    assert duplex_media.finish_duplex_run({"duplex_result": fake_dr}) == 0
    out_warm = capsys.readouterr().out
    assert f"SAVED: {out_wav}" in out_warm and f"SAVED: {sidecar}" in out_warm


def test_wav_sidecar_preserves_t_start_t_end_and_first_unit_ms(tmp_path: Path):
    """QA 3896 Blocker 3: WAV sidecar preserves t_start/t_end and first_unit_ms/unit_ms."""
    audio = np.zeros(2400, dtype=np.float32)
    units_t = [
        {"index": 0, "t_start": 0.0, "t_end": 1.035, "is_listen": True, "end_of_turn": False, "text": ""},
        {"index": 1, "t_start": 1.035, "t_end": 2.035, "is_listen": False, "end_of_turn": True, "text": "hi"},
    ]
    _, j1 = duplex_media.write_duplex_wav_output(
        tmp_path / "a.wav", audio=audio, sample_rate=24000, units=units_t,
    )
    d1 = json.loads(j1.read_text(encoding="utf-8"))
    assert d1["units"][0]["start_s"] == pytest.approx(0.0)
    assert d1["units"][0]["end_s"] == pytest.approx(1.035)
    assert d1["units"][1]["start_s"] == pytest.approx(1.035)
    assert d1["units"][1]["end_s"] == pytest.approx(2.035)

    units_bare = [
        {"index": 0, "is_listen": True, "end_of_turn": False, "text": ""},
        {"index": 1, "is_listen": False, "end_of_turn": True, "text": "ok"},
    ]
    _, j2 = duplex_media.write_duplex_wav_output(
        tmp_path / "b.wav", audio=audio, sample_rate=24000, units=units_bare,
        first_unit_ms=1035, unit_ms=1000,
    )
    d2 = json.loads(j2.read_text(encoding="utf-8"))
    assert d2["units"][0]["start_s"] == pytest.approx(0.0)
    assert d2["units"][0]["end_s"] == pytest.approx(1.035)
    assert d2["units"][1]["start_s"] == pytest.approx(1.035)
    assert d2["units"][1]["end_s"] == pytest.approx(2.035)


@pytest.mark.parametrize("backend", ["triton", "pytorch"])
def test_duplex_runner_forwards_pkg_defaults_generation_to_half_duplex_manager(tmp_path: Path, backend: str):
    """QA 3896 Blocker 4: DuplexRunner forwards pkg.defaults.generation to HalfDuplexSessionManager."""
    if backend == "pytorch":
        pytest.importorskip("torch")
    defaults = {"generation": {"temperature": 0.42, "top_k": 17, "top_p": 0.77}}
    runner, _ = _make_real_runner_for_doors(tmp_path / backend, backend, defaults=defaults)
    sess = runner._hd_manager.get_or_create("s1")
    assert sess.options.temperature == pytest.approx(0.42)
    assert sess.options.top_k == 17
    assert sess.options.top_p == pytest.approx(0.77)


def _make_wav_bytes(samples: np.ndarray, sr: int) -> bytes:
    """Encode a float32 mono waveform into an in-memory 16-bit PCM RIFF/WAVE payload."""
    import io
    buf = io.BytesIO()
    pcm16 = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


@pytest.mark.parametrize("backend", ["triton", "pytorch"])
def test_ws_session_ready_facts_overrides_and_zero_fallback_refusals(tmp_path: Path, backend: str):
    """Card #4266: `session.ready` exposes all 4 container audio/cadence facts + `sample_rate`
    alias, honors `session.prepare` overrides (`unit_ms`, `first_unit_ms`), and refuses any
    missing or non-positive fact with `ZERO FALLBACK` (no hardcoded defaults).
    """
    if backend == "pytorch":
        pytest.importorskip("torch")
    from neurobrix.serving.openai_api import duplex_ws
    from neurobrix.serving.openai_api.door import HttpDoor

    runner, _scripted = _make_real_runner_for_doors(tmp_path / backend, backend)
    # 0. Direct DuplexRunner.prepare() contract on both branches (kills M1 if prepare omits unit_ms/first_unit_ms)
    prep_direct = runner.prepare(overrides={"unit_ms": 600, "first_unit_ms": 800, "generate_audio": False}, seed=1)
    assert prep_direct["input_sample_rate"] == 16000
    assert prep_direct["output_sample_rate"] == 24000
    assert prep_direct["unit_ms"] == 600
    assert prep_direct["first_unit_ms"] == 800

    daemon = _FakeDoorDaemon(_FakeDoorEngine(runner, duplex_supported=True), model_name=f"facts-{backend}")
    door = HttpDoor(daemon, host="127.0.0.1", port=0, api_key="secret-key")
    door.open()
    try:
        sock, status, _hdrs, _ = _ws_raw_handshake(door.port, api_key="secret-key")
        assert status == 101
        try:
            # 1. Default container facts in session.ready
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "session.prepare",
                "system_prompt": "hi",
                "generate_audio": False,
                "seed": 3,
            }).encode("utf-8"))
            ready1 = _ws_recv_json(sock)
            assert ready1["type"] == "session.ready"
            assert ready1["input_sample_rate"] == 16000
            assert ready1["output_sample_rate"] == 24000
            assert ready1["sample_rate"] == 24000
            assert ready1["unit_ms"] == 1000
            assert ready1["first_unit_ms"] == 1035

            # 2. Overrides for unit_ms and first_unit_ms reflected in session.ready
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "session.prepare",
                "system_prompt": "hi",
                "generate_audio": False,
                "unit_ms": 500,
                "first_unit_ms": 750,
                "seed": 4,
            }).encode("utf-8"))
            ready2 = _ws_recv_json(sock)
            assert ready2["type"] == "session.ready"
            assert ready2["input_sample_rate"] == 16000
            assert ready2["output_sample_rate"] == 24000
            assert ready2["sample_rate"] == 24000
            assert ready2["unit_ms"] == 500
            assert ready2["first_unit_ms"] == 750

            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({"type": "session.close"}).encode("utf-8"))
            assert _ws_recv_json(sock)["type"] == "session.closed"
        finally:
            sock.close()
    finally:
        door.close()

    # 3. Direct resolve_duplex_session_facts fallback to container contract + preprocessor
    empty_runner = SimpleNamespace()
    pkg_with_cache = SimpleNamespace(topology=_synthetic_topology(), cache_path=runner.cache_path)
    eng_with_cache = SimpleNamespace(package=pkg_with_cache)
    resolved = duplex_ws.resolve_duplex_session_facts(empty_runner, eng_with_cache, {})
    assert resolved == {
        "input_sample_rate": 16000,
        "output_sample_rate": 24000,
        "unit_ms": 1000,
        "first_unit_ms": 1035,
    }

    # 4. ZERO FALLBACK refusal for each missing or non-positive fact
    full_prep = {
        "input_sample_rate": 16000,
        "output_sample_rate": 24000,
        "unit_ms": 1000,
        "first_unit_ms": 1035,
    }
    empty_engine = SimpleNamespace()
    for missing_key in ("input_sample_rate", "output_sample_rate", "unit_ms", "first_unit_ms"):
        incomplete = {k: v for k, v in full_prep.items() if k != missing_key}
        with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*{missing_key}"):
            duplex_ws.resolve_duplex_session_facts(empty_runner, empty_engine, incomplete)

        non_pos = dict(full_prep)
        non_pos[missing_key] = 0
        with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*{missing_key}"):
            duplex_ws.resolve_duplex_session_facts(empty_runner, empty_engine, non_pos)

        bool_val = dict(full_prep)
        bool_val[missing_key] = True
        with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*{missing_key}"):
            duplex_ws.resolve_duplex_session_facts(empty_runner, empty_engine, bool_val)

    # 5. WebSocket session.prepare refuses with JSON error frame when a required fact is missing
    class _BrokenFactsRunner:
        def prepare(self, **_kw):
            return {"prepared": True, "output_sample_rate": 24000, "unit_ms": 1000, "first_unit_ms": 1035}

        def close(self):
            pass

    broken_engine = _FakeDoorEngine(_BrokenFactsRunner(), duplex_supported=True)
    broken_door = HttpDoor(_FakeDoorDaemon(broken_engine, model_name="broken-facts"), host="127.0.0.1", port=0, api_key="secret-key")
    broken_door.open()
    try:
        sock, status, _hdrs, _ = _ws_raw_handshake(broken_door.port, api_key="secret-key")
        assert status == 101
        try:
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({"type": "session.prepare"}).encode("utf-8"))
            err = _ws_recv_json(sock)
            assert err["type"] == "error"
            assert err["code"] == "duplex_error"
            assert "ZERO FALLBACK" in err["message"]
            assert "input_sample_rate" in err["message"]
        finally:
            sock.close()
    finally:
        broken_door.close()


@pytest.mark.parametrize("backend", ["triton", "pytorch"])
def test_ws_wav_sample_rate_resampling_and_mismatch_refusal(tmp_path: Path, backend: str):
    """Card #4266: WAV frames with a sample rate != input_sample_rate on `/v1/duplex/ws`
    are NEVER silently fed at the wrong rate:
    - without a declared container resampler -> refused via `sample_rate_mismatch` naming both rates;
    - with a declared container resampler (`sound_loading.resampler`) -> resampled via `sound_loading.resampled`.
    """
    if backend == "pytorch":
        pytest.importorskip("torch")
    from neurobrix.serving.openai_api import duplex_ws
    from neurobrix.serving.openai_api.door import HttpDoor

    # --- Case A: No container sound_loading.resampler -> explicit sample_rate_mismatch ---
    runner_no_rs, scripted_no_rs = _make_real_runner_for_doors(tmp_path / f"{backend}_no_rs", backend)
    received_lens_a: List[int] = []
    orig_push_a = runner_no_rs.push_unit

    def _spy_push_a(**kwargs):
        if kwargs.get("audio_waveform") is not None:
            received_lens_a.append(len(kwargs["audio_waveform"]))
        return orig_push_a(**kwargs)

    runner_no_rs.push_unit = _spy_push_a
    door_a = HttpDoor(
        _FakeDoorDaemon(_FakeDoorEngine(runner_no_rs, duplex_supported=True), model_name=f"wav-no-rs-{backend}"),
        host="127.0.0.1", port=0, api_key="secret-key",
    )
    door_a.open()
    try:
        sock, status, _hdrs, _ = _ws_raw_handshake(door_a.port, api_key="secret-key")
        assert status == 101
        try:
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "session.prepare", "generate_audio": False, "seed": 1,
            }).encode("utf-8"))
            assert _ws_recv_json(sock)["type"] == "session.ready"

            wav_48k = _make_wav_bytes(np.linspace(-0.2, 0.2, 4800, dtype=np.float32), sr=48000)
            wav_16k = _make_wav_bytes(np.linspace(-0.2, 0.2, 1600, dtype=np.float32), sr=16000)

            # OP_BINARY with 48 kHz WAV -> refused with sample_rate_mismatch
            _ws_send_masked(sock, duplex_ws.OP_BINARY, wav_48k)
            err_bin = _ws_recv_json(sock)
            assert err_bin["type"] == "error"
            assert err_bin["code"] == "sample_rate_mismatch"
            assert "48000" in err_bin["message"] and "16000" in err_bin["message"]
            assert received_lens_a == []

            # unit.push with 48 kHz WAV -> refused with sample_rate_mismatch
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "unit.push",
                "audio_b64": base64.b64encode(wav_48k).decode("ascii"),
            }).encode("utf-8"))
            err_push = _ws_recv_json(sock)
            assert err_push["type"] == "error"
            assert err_push["code"] == "sample_rate_mismatch"
            assert "48000" in err_push["message"] and "16000" in err_push["message"]
            assert received_lens_a == []

            # Matching 16 kHz WAV on OP_BINARY -> accepted
            scripted_no_rs[:] = [runner_no_rs.contract.tokens.listen]
            _ws_send_masked(sock, duplex_ws.OP_BINARY, wav_16k)
            res_ok = _ws_recv_json(sock)
            assert res_ok["type"] == "unit.result"
            assert received_lens_a == [1600]

            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({"type": "session.close"}).encode("utf-8"))
            assert _ws_recv_json(sock)["type"] == "session.closed"
        finally:
            sock.close()
    finally:
        door_a.close()

    # --- Case B: Container declares sound_loading.resampler (soxr) -> resamples 48k -> 16k ---
    runner_rs, scripted_rs = _make_real_runner_for_doors(tmp_path / f"{backend}_with_rs", backend)
    preproc = runner_rs.cache_path / "modules" / "processor" / "preprocessor_config.json"
    cfg = json.loads(preproc.read_text(encoding="utf-8"))
    cfg["audio"]["sound_loading"] = {
        "reader": "soundfile",
        "ffmpeg_args": None,
        "channels": "mean",
        "resampler": {"tool": "soxr", "quality": "HQ", "length": "ceil"},
        "other_formats": None,
    }
    preproc.write_text(json.dumps(cfg), encoding="utf-8")

    received_lens_b: List[int] = []
    orig_push_b = runner_rs.push_unit

    def _spy_push_b(**kwargs):
        if kwargs.get("audio_waveform") is not None:
            received_lens_b.append(len(kwargs["audio_waveform"]))
        return orig_push_b(**kwargs)

    runner_rs.push_unit = _spy_push_b
    door_b = HttpDoor(
        _FakeDoorDaemon(_FakeDoorEngine(runner_rs, duplex_supported=True), model_name=f"wav-rs-{backend}"),
        host="127.0.0.1", port=0, api_key="secret-key",
    )
    door_b.open()
    try:
        sock, status, _hdrs, _ = _ws_raw_handshake(door_b.port, api_key="secret-key")
        assert status == 101
        try:
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "session.prepare", "generate_audio": False, "seed": 2,
            }).encode("utf-8"))
            assert _ws_recv_json(sock)["type"] == "session.ready"

            wav_48k = _make_wav_bytes(np.linspace(-0.2, 0.2, 4800, dtype=np.float32), sr=48000)

            # OP_BINARY with 48 kHz WAV -> resampled to 1600 samples at 16 kHz
            scripted_rs[:] = [runner_rs.contract.tokens.listen]
            _ws_send_masked(sock, duplex_ws.OP_BINARY, wav_48k)
            res_bin = _ws_recv_json(sock)
            assert res_bin["type"] == "unit.result"

            # unit.push with 48 kHz WAV -> resampled to 1600 samples at 16 kHz
            scripted_rs[:] = [runner_rs.contract.tokens.listen]
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "unit.push",
                "audio_b64": base64.b64encode(wav_48k).decode("ascii"),
            }).encode("utf-8"))
            res_push = _ws_recv_json(sock)
            assert res_push["type"] == "unit.result"
            assert received_lens_b == [1600, 1600]

            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({"type": "session.close"}).encode("utf-8"))
            assert _ws_recv_json(sock)["type"] == "session.closed"
        finally:
            sock.close()
    finally:
        door_b.close()


@pytest.mark.parametrize("backend", ["triton", "pytorch"])
def test_duplex_multi_unit_listening_state_preserved_post_4299(tmp_path: Path, backend: str):
    """Card #4266 (base eba7007bb post-#4299): pushing consecutive listening slices via
    `unit.push` and `OP_BINARY` preserves all duplex session listening state (`_session`,
    `mel_extractor` counters/buffers, `_apm_key_cache`/`_apm_val_cache`, monotonic LLM KV)
    with zero premature purge between slices.
    """
    if backend == "pytorch":
        pytest.importorskip("torch")
    from neurobrix.serving.openai_api import duplex_ws
    from neurobrix.serving.openai_api.door import HttpDoor

    runner, scripted = _make_real_runner_for_doors(tmp_path / f"{backend}_multi", backend)
    door = HttpDoor(
        _FakeDoorDaemon(_FakeDoorEngine(runner, duplex_supported=True), model_name=f"multi-{backend}"),
        host="127.0.0.1", port=0, api_key="secret-key",
    )
    door.open()
    try:
        sock, status, _hdrs, _ = _ws_raw_handshake(door.port, api_key="secret-key")
        assert status == 101
        try:
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "session.prepare",
                "system_prompt": "listen closely",
                "generate_audio": False,
                "unit_ms": 100,
                "first_unit_ms": 135,
                "seed": 5,
            }).encode("utf-8"))
            ready = _ws_recv_json(sock)
            assert ready["type"] == "session.ready"
            assert ready["unit_ms"] == 100 and ready["first_unit_ms"] == 135

            session_id_obj = id(runner._session)
            kv0 = runner._kv_len(runner._llm_kv)

            # Slice 1 (unit.push with 135 ms raw PCM16 = 2160 samples at 16 kHz -> emits first unit frames)
            pcm_first = (np.linspace(-0.15, 0.15, 2160, dtype=np.float32) * 32767.0).astype("<i2").tobytes()
            pcm_slice = (np.linspace(-0.15, 0.15, 1600, dtype=np.float32) * 32767.0).astype("<i2").tobytes()
            scripted[:] = [runner.contract.tokens.listen]
            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({
                "type": "unit.push",
                "audio_b64": base64.b64encode(pcm_first).decode("ascii"),
            }).encode("utf-8"))
            r1 = _ws_recv_json(sock)
            assert r1["type"] == "unit.result" and r1["is_listen"] is True

            assert id(runner._session) == session_id_obj
            mel = runner._session.mel_extractor
            assert mel.total_samples_processed == 2080
            assert mel.chunk_count == 1
            assert mel.last_emitted_T > 0
            assert mel.mel_buffer.size > 0
            assert runner._apm_key_cache is not None and runner._apm_val_cache is not None
            kv1 = runner._kv_len(runner._llm_kv)
            assert kv1 > kv0
            last_T_1 = mel.last_emitted_T

            # Slice 2 (OP_BINARY with 100 ms raw PCM16)
            scripted[:] = [runner.contract.tokens.listen]
            _ws_send_masked(sock, duplex_ws.OP_BINARY, pcm_slice)
            r2 = _ws_recv_json(sock)
            assert r2["type"] == "unit.result" and r2["is_listen"] is True

            assert id(runner._session) == session_id_obj
            assert mel.total_samples_processed == 3680
            assert mel.chunk_count == 2
            assert mel.last_emitted_T > last_T_1
            assert mel.mel_buffer.size > 0
            assert runner._session.options.unit_ms == 100
            assert runner._session.options.first_unit_ms == 135
            kv2 = runner._kv_len(runner._llm_kv)
            assert kv2 > kv1
            last_T_2 = mel.last_emitted_T

            # Slice 3 (OP_BINARY with 100 ms matching 16 kHz WAV -> speak)
            wav_16k = _make_wav_bytes(np.linspace(-0.15, 0.15, 1600, dtype=np.float32), sr=16000)
            scripted[:] = [runner.contract.tokens.speak, 10, runner.contract.tokens.unit_end]
            _ws_send_masked(sock, duplex_ws.OP_BINARY, wav_16k)
            r3 = _ws_recv_json(sock)
            assert r3["type"] == "unit.result" and r3["is_listen"] is False
            assert r3["text"] == "hello"

            assert id(runner._session) == session_id_obj
            assert mel.total_samples_processed == 5280
            assert mel.chunk_count == 3
            assert mel.last_emitted_T > last_T_2
            kv3 = runner._kv_len(runner._llm_kv)
            assert kv3 > kv2

            _ws_send_masked(sock, duplex_ws.OP_TEXT, json.dumps({"type": "session.close"}).encode("utf-8"))
            assert _ws_recv_json(sock)["type"] == "session.closed"
        finally:
            sock.close()
    finally:
        door.close()
