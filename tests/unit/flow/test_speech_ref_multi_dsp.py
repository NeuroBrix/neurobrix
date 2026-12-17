"""Unit tests for #3525: data-driven multi-encoder reference-audio DSP & cond_prompt_speech_tokens."""
from __future__ import annotations

import importlib.util
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow.speech_cfm import extract_reference_mel_np
from neurobrix.core.flow.speech_ref_dsp import (
    align_prompt_mel_and_tokens,
    extract_graph_audio_inputs,
    l2_mean_partials_np,
    resolve_encoder_dsp,
)
from neurobrix.core.module.audio import mel_dsp


def _write_sine_wav(tmp_path, sr: int = 24000, sec: float = 2.5, amp: float = 0.8) -> str:
    p = tmp_path / "ref.wav"
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    pcm = np.clip(amp * np.sin(2.0 * np.pi * 440.0 * t), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return str(p)


def _chatterbox_dsp() -> dict:
    return {
        "vocoder": {
            "ref_sample_rate": 24000, "mel_bins": 80, "ref_n_fft": 1920,
            "ref_hop_length": 480, "ref_fmin": 0.0, "ref_fmax": 8000.0, "up_rate": 2,
        },
        "voice_encoder_dsp": {
            "type": "ve_linear_mel", "sample_rate": 16000, "mel_bins": 40,
            "n_fft": 400, "hop_length": 160, "partial_frames": 160,
            "partial_hop_frames": 80, "trim_top_db": 20,
        },
        "speaker_encoder_dsp": {
            "type": "kaldi_fbank", "sample_rate": 16000, "mel_bins": 80,
        },
        "speech_tokenizer_dsp": {
            "type": "whisper_log_mel", "sample_rate": 16000, "mel_bins": 128,
            "n_fft": 400, "hop_length": 160, "t3_cond_prompt_len": 12,
        },
    }


def test_ve_linear_mel_kaldi_fbank_and_whisper_log_mel_contracts(tmp_path):
    wav = _write_sine_wav(tmp_path)
    dsp = _chatterbox_dsp()

    # 1. ve_linear_mel: unnormalized linear power mel (ZERO log10, ZERO [0, 1] clip)
    ve_partials = mel_dsp.ve_linear_mel_partials_np(wav, dsp["voice_encoder_dsp"])
    assert ve_partials.ndim == 3 and ve_partials.shape[1:] == (160, 40)
    assert ve_partials.dtype == np.float32
    assert float(ve_partials.min()) >= 0.0
    assert float(ve_partials.max()) > 1.0  # kills [0, 1] dB-clipped mutants
    l2 = l2_mean_partials_np(np.asarray([[3.0, 0.0], [1.0, 4.0]], dtype=np.float32))
    assert l2.shape == (1, 2) and np.isclose(np.linalg.norm(l2), 1.0, atol=1e-6)

    # ZERO FALLBACK on missing required DSP keys
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        mel_dsp.ve_linear_mel_partials_np(wav, {"type": "ve_linear_mel", "sample_rate": 16000})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        mel_dsp.kaldi_fbank_np(wav, {"type": "kaldi_fbank", "sample_rate": 16000})

    # 2. kaldi_fbank: 16kHz, 80 bins, per-bin mean-centered
    kf = mel_dsp.kaldi_fbank_np(wav, dsp["speaker_encoder_dsp"])
    assert kf.ndim == 3 and kf.shape[0] == 1 and kf.shape[2] == 80 and kf.shape[1] > 100
    assert np.allclose(kf[0].mean(axis=0), 0.0, atol=1e-4)

    # 3. whisper_log_mel + 2-input speech_tokenizer graph (mels + mel_lens)
    dag2 = {
        "input_tensor_ids": ["input::mels", "input::mel_lens"],
        "tensors": {
            "input::mels": {"input_name": "mels", "dtype": "float32"},
            "input::mel_lens": {"input_name": "mel_lens", "dtype": "int32"},
        },
    }
    pairs = extract_graph_audio_inputs(wav, dag2, dsp["speech_tokenizer_dsp"])
    assert len(pairs) == 2
    assert pairs[0][0] == "mels" and pairs[0][1].shape[:2] == (1, 128)
    assert pairs[1][0] == "mel_lens" and pairs[1][1].dtype == np.int32
    assert int(pairs[1][1][0]) == int(pairs[0][1].shape[2])


def test_ref_fmin_fmax_alignment_and_mono_dsp_fallback(tmp_path):
    wav = _write_sine_wav(tmp_path)
    voc = _chatterbox_dsp()["vocoder"]
    _pcm, pmel = extract_reference_mel_np(wav, voc)
    assert pmel.ndim == 2 and pmel.shape[1] == 80
    ptoks = np.arange(80, dtype=np.int64)[None, :]
    am, at = align_prompt_mel_and_tokens(pmel, ptoks, up_rate=2)
    assert am.shape[0] == 2 * at.shape[1] and at.shape[1] > 0

    sp = {"vocoder": voc, "speaker_encoder_dsp": {"type": "kaldi_fbank", "mel_bins": 80}}
    assert resolve_encoder_dsp(sp, "speaker_encoder_dsp")["type"] == "kaldi_fbank"
    assert resolve_encoder_dsp(sp, "voice_encoder_dsp") == voc


def test_pytorch_speech_cfm_and_tts_llm_multi_dsp_cache_and_cold_unload(tmp_path):
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    import torch
    from neurobrix.pytorch.core.flow.speech_cfm import SpeechCFMLeg
    from neurobrix.pytorch.core.flow.tts_llm import TTSLLMEngine

    wav = _write_sine_wav(tmp_path)
    sp = {"components": {"speaker_encoder": "s3gen_sp", "speech_tokenizer": "s3_tok"}, **_chatterbox_dsp()}
    sp_dag = {"input_tensor_ids": ["input::x"], "tensors": {"input::x": {"input_name": "x", "dtype": "float32"}}}
    st_dag = {
        "input_tensor_ids": ["input::mels", "input::mel_lens"],
        "tensors": {
            "input::mels": {"input_name": "mels", "dtype": "float32"},
            "input::mel_lens": {"input_name": "mel_lens", "dtype": "int32"},
        },
    }
    ve_dag = {"input_tensor_ids": ["input::mels"], "tensors": {"input::mels": {"input_name": "mels", "dtype": "float32"}}}

    # 1. TTSLLMEngine._run_voice_encoder + _resolve_cond_prompt_tokens (caches full ptoks + cold unloads s3_tok)
    eng = object.__new__(TTSLLMEngine)
    resolved = {"global.reference_audio": wav}
    unloaded_eng: list[str] = []
    eng.ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={"flow": {"speech": sp}}),
        variable_resolver=SimpleNamespace(resolved=resolved),
        executors={
            "ve": SimpleNamespace(_dag=ve_dag, device="cpu"),
            "s3gen_sp": SimpleNamespace(_dag=sp_dag),
            "s3_tok": SimpleNamespace(_dag=st_dag),
        },
        persistent_mode=False,
        primary_device="cpu",
    )
    eng._ensure_weights_loaded = lambda name: None
    eng._unload_component_weights = lambda name: unloaded_eng.append(name)
    eng._execute_component = lambda name, phase, step: None
    eng._get_component_output = lambda name: (
        torch.tensor([[3.0, 0.0], [1.0, 4.0]]) if name == "ve" else torch.arange(50, dtype=torch.long).unsqueeze(0)
    )
    spk = eng._run_voice_encoder({"component": "ve"})
    assert spk.shape == (1, 2) and torch.isclose(spk.norm(), torch.tensor(1.0), atol=1e-5)
    assert resolved["ve.mels"].shape[1:] == (160, 40)

    default_conds = {"t3.cond_prompt_speech_tokens": torch.full((1, 150), 999, dtype=torch.long)}
    cond_toks = eng._resolve_cond_prompt_tokens(default_conds, "cpu")
    assert cond_toks.shape == (1, 12)
    assert torch.equal(cond_toks, torch.arange(12, dtype=torch.long).unsqueeze(0))
    assert "s3_tok" in unloaded_eng
    assert "_ref_speech_tokenizer_tokens" in resolved

    # 2. SpeechCFMLeg._encode_reference_audio reuses cached s3_tok (0 duplicate forward) + cold unloads s3gen_sp
    leg = object.__new__(SpeechCFMLeg)
    unloaded_leg: list[str] = []
    leg.resolved = resolved
    leg.engine = SimpleNamespace(unload_component_weights=lambda name: unloaded_leg.append(name))
    leg.ctx = SimpleNamespace(
        executors={"s3gen_sp": SimpleNamespace(_dag=sp_dag), "s3_tok": SimpleNamespace(_dag=st_dag)},
        persistent_mode=False,
    )
    seen_calls: dict[str, dict] = {}
    def _fake_run(comp, **kw):
        seen_calls[comp] = kw
        if comp == "s3gen_sp":
            return torch.ones(1, 192)
        return torch.arange(50, dtype=torch.long).unsqueeze(0)
    leg._run = _fake_run
    xvec, ptoks, pmel, req_spk = leg._encode_reference_audio(sp, sp["components"], sp["vocoder"], wav, "cpu", torch.float32)
    assert req_spk == "reference_audio"
    assert seen_calls["s3gen_sp"]["x"].shape[-1] == 80
    assert "s3_tok" not in seen_calls  # cached from TTSLLMEngine, zero duplicate forward
    assert unloaded_leg == ["s3gen_sp"]
    assert pmel.shape[0] == 2 * ptoks.shape[1]

    # 3. Cold SpeechCFMLeg without cache runs s3_tok once and unloads both encoders
    leg.resolved = {}
    unloaded_leg.clear()
    seen_calls.clear()
    leg._encode_reference_audio(sp, sp["components"], sp["vocoder"], wav, "cpu", torch.float32)
    assert set(seen_calls["s3_tok"].keys()) == {"mels", "mel_lens"}
    assert unloaded_leg == ["s3gen_sp", "s3_tok"]
