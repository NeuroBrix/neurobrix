"""Zero-Torch Triton twin tests for #3525: multi-encoder reference-audio DSP & cond_prompt_speech_tokens."""
from __future__ import annotations

import wave
from types import SimpleNamespace

import numpy as np
from nbxtensor import DType, Tensor
from neurobrix.triton.flow.speech_cfm import SpeechCFMLeg
from neurobrix.triton.flow.tts_llm import TritonTTSLLMEngine


def _write_sine_wav(tmp_path, sr: int = 24000, sec: float = 2.5, amp: float = 0.8) -> str:
    p = tmp_path / "ref.wav"
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    pcm16 = (np.clip(amp * np.sin(2.0 * np.pi * 440.0 * t), -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return str(p)


def test_triton_speech_cfm_and_tts_llm_multi_dsp_cache_and_cold_unload(tmp_path):
    wav = _write_sine_wav(tmp_path)
    sp = {
        "components": {"speaker_encoder": "s3gen_sp", "speech_tokenizer": "s3_tok"},
        "vocoder": {
            "ref_sample_rate": 24000, "mel_bins": 80, "ref_n_fft": 1920,
            "ref_hop_length": 480, "ref_fmin": 0.0, "ref_fmax": 8000.0, "up_rate": 2,
        },
        "speaker_encoder_dsp": {
            "type": "kaldi_fbank", "sample_rate": 16000, "mel_bins": 80,
        },
        "speech_tokenizer_dsp": {
            "type": "whisper_log_mel", "sample_rate": 16000, "mel_bins": 128,
            "n_fft": 400, "hop_length": 160, "t3_cond_prompt_len": 12,
        },
    }
    sp_dag = {"input_tensor_ids": ["input::x"], "tensors": {"input::x": {"input_name": "x", "dtype": "float32"}}}
    st_dag = {
        "input_tensor_ids": ["input::mels", "input::mel_lens"],
        "tensors": {
            "input::mels": {"input_name": "mels", "dtype": "float32"},
            "input::mel_lens": {"input_name": "mel_lens", "dtype": "int32"},
        },
    }

    # 1. TritonTTSLLMEngine._resolve_cond_prompt_tokens_np caches full ptoks + cold unloads s3_tok
    eng = object.__new__(TritonTTSLLMEngine)
    resolved = {"global.reference_audio": wav}
    unloaded_eng: list[str] = []
    eng.ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={"flow": {"speech": sp}}),
        variable_resolver=SimpleNamespace(resolved=resolved),
        executors={"s3gen_sp": SimpleNamespace(_dag=sp_dag), "s3_tok": SimpleNamespace(_dag=st_dag)},
        persistent_mode=False,
        primary_device="cpu",
    )
    eng._ensure_weights_loaded = lambda name: None
    eng._unload_component_weights = lambda name: unloaded_eng.append(name)
    eng._execute_component = lambda name, phase, step: None
    eng._get_component_output = lambda name: Tensor.from_numpy(np.arange(50, dtype=np.int64)[None, :], device="cpu")
    default_conds = {"t3.cond_prompt_speech_tokens": np.full((1, 150), 999, dtype=np.int64)}
    cond_toks = eng._resolve_cond_prompt_tokens_np(default_conds)
    assert cond_toks.shape == (1, 12)
    assert np.array_equal(cond_toks, np.arange(12, dtype=np.int64)[None, :])
    assert "s3_tok" in unloaded_eng
    assert "_ref_speech_tokenizer_tokens" in resolved

    # 2. SpeechCFMLeg._encode_reference_audio reuses cached s3_tok (0 duplicate forward) + cold unloads s3gen_sp
    leg = object.__new__(SpeechCFMLeg)
    leg._dev = "cpu"
    leg.resolved = resolved
    unloaded_leg: list[str] = []
    leg.engine = SimpleNamespace(unload_component_weights=lambda name: unloaded_leg.append(name))
    leg.ctx = SimpleNamespace(
        executors={"s3gen_sp": SimpleNamespace(_dag=sp_dag), "s3_tok": SimpleNamespace(_dag=st_dag)},
        persistent_mode=False,
    )
    seen_calls: dict[str, dict] = {}
    def _fake_run(comp, **kw):
        seen_calls[comp] = kw
        if comp == "s3gen_sp":
            return Tensor.from_numpy(np.ones((1, 192), dtype=np.float32), device="cpu")
        return Tensor.from_numpy(np.arange(50, dtype=np.int64)[None, :], device="cpu")
    leg._run = _fake_run
    xvec, ptoks_np, pmel_np, req_spk = leg._encode_reference_audio(sp, sp["components"], sp["vocoder"], wav, DType.float32)
    assert req_spk == "reference_audio"
    assert tuple(seen_calls["s3gen_sp"]["x"].shape)[-1] == 80
    assert "s3_tok" not in seen_calls
    assert unloaded_leg == ["s3gen_sp"]
    assert pmel_np.shape[0] == 2 * ptoks_np.shape[1]

    # 3. Cold SpeechCFMLeg without cache runs s3_tok once and unloads both encoders
    leg.resolved = {}
    unloaded_leg.clear()
    seen_calls.clear()
    leg._encode_reference_audio(sp, sp["components"], sp["vocoder"], wav, DType.float32)
    assert set(seen_calls["s3_tok"].keys()) == {"mels", "mel_lens"}
    assert unloaded_leg == ["s3gen_sp", "s3_tok"]
