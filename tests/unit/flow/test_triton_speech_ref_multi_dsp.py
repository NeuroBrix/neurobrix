"""Zero-Torch Triton twin tests for #3525/#3540: multi-encoder reference-audio DSP & direct comp_exec.run."""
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
        "components": {"speaker_encoder": "s3gen_speaker_encoder", "speech_tokenizer": "s3gen_tokenizer"},
        "vocoder": {
            "ref_sample_rate": 24000, "mel_bins": 80, "ref_n_fft": 1920,
            "ref_hop_length": 480, "ref_fmin": 0.0, "ref_fmax": 8000.0, "up_rate": 2,
        },
        "voice_encoder_dsp": {
            "type": "ve_linear_mel", "sample_rate": 16000, "mel_bins": 40,
            "n_fft": 400, "hop_length": 160, "partial_frames": 160, "partial_hop_frames": 80,
        },
        "speaker_encoder_dsp": {
            "type": "kaldi_fbank", "sample_rate": 16000, "mel_bins": 80,
        },
        "speech_tokenizer_dsp": {
            "type": "whisper_log_mel", "sample_rate": 16000, "mel_bins": 128,
            "n_fft": 400, "hop_length": 160, "t3_cond_prompt_len": 12,
        },
    }
    ve_dag = {"input_tensor_ids": ["input::mels"], "tensors": {"input::mels": {"input_name": "mels", "dtype": "float32"}}}
    sp_dag = {"input_tensor_ids": ["input::x"], "tensors": {"input::x": {"input_name": "x", "dtype": "float32"}}}
    st_dag = {
        "input_tensor_ids": ["input::mel", "input::mel_len"],
        "tensors": {
            "input::mel": {"input_name": "mel", "dtype": "float32"},
            "input::mel_len": {"input_name": "mel_len", "dtype": "int64"},
        },
    }

    seen_calls: dict[str, dict] = {}

    class _RealisticExec:
        def __init__(self, name: str, dag: dict, out_fn):
            self._name = name
            self._dag = dag
            self._out_fn = out_fn

        def run(self, inputs: dict):
            assert isinstance(inputs, dict) and inputs, f"{self._name}.run received empty inputs"
            expected = {self._dag["tensors"][tid]["input_name"] for tid in self._dag["input_tensor_ids"]}
            assert set(inputs.keys()) == expected, f"{self._name} expected {expected}, got {set(inputs.keys())}"
            seen_calls[self._name] = inputs
            return self._out_fn(inputs)

    def _forbid_execute_component(*_a, **_kw):
        raise AssertionError("unrouted reference-audio encoders must call comp_exec.run(inputs), not _execute_component")

    execs = {
        "ve": _RealisticExec("ve", ve_dag, lambda _in: {"aten.div::0::out_0": Tensor.from_numpy(np.array([[3.0, 0.0], [1.0, 4.0]], dtype=np.float32), device="cpu")}),
        "s3gen_speaker_encoder": _RealisticExec("s3gen_speaker_encoder", sp_dag, lambda _in: {"aten.batch_norm::121::out_0": Tensor.from_numpy(np.ones((1, 192), dtype=np.float32), device="cpu")}),
        "s3gen_tokenizer": _RealisticExec("s3gen_tokenizer", st_dag, lambda _in: {"aten.to::145::out_0": Tensor.from_numpy(np.arange(50, dtype=np.int32)[None, :], device="cpu")}),
    }

    # 1. TritonTTSLLMEngine._run_voice_encoder + _resolve_cond_prompt_tokens_np pass explicit input dicts to .run()
    eng = object.__new__(TritonTTSLLMEngine)
    resolved = {"global.reference_audio": wav}
    unloaded_eng: list[str] = []
    eng.ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={"flow": {"speech": sp}}),
        variable_resolver=SimpleNamespace(resolved=resolved),
        executors=execs,
        persistent_mode=False,
        primary_device="cpu",
        compute_dtype={c: DType.float32 for c in execs}.__getitem__,
    )
    eng._ensure_weights_loaded = lambda name: None
    eng._unload_component_weights = lambda name: unloaded_eng.append(name)
    eng._execute_component = _forbid_execute_component

    spk = eng._run_voice_encoder({"component": "ve"}, device_idx="cpu")
    assert tuple(spk.shape) == (1, 2)
    assert tuple(seen_calls["ve"]["mels"].shape)[1:] == (160, 40)

    default_conds = {"t3.cond_prompt_speech_tokens": np.full((1, 150), 999, dtype=np.int64)}
    cond_toks = eng._resolve_cond_prompt_tokens_np(default_conds)
    assert cond_toks.shape == (1, 12)
    assert np.array_equal(cond_toks, np.arange(12, dtype=np.int64)[None, :])
    assert set(seen_calls["s3gen_tokenizer"].keys()) == {"mel", "mel_len"}
    assert "s3gen_tokenizer" in unloaded_eng
    assert "_ref_speech_tokenizer_tokens" in resolved

    # 2. SpeechCFMLeg._encode_reference_audio reuses cached s3gen_tokenizer + runs s3gen_speaker_encoder via .run()
    seen_calls.clear()
    leg = object.__new__(SpeechCFMLeg)
    leg._dev = "cpu"
    leg.resolved = resolved
    unloaded_leg: list[str] = []
    leg.engine = SimpleNamespace(
        _ensure_weights_loaded=lambda name: None,
        unload_component_weights=lambda name: unloaded_leg.append(name),
        _execute_component=_forbid_execute_component,
    )
    leg.ctx = SimpleNamespace(executors=execs, persistent_mode=False,
                              compute_dtype={c: DType.float32 for c in execs}.__getitem__)
    xvec, ptoks_np, pmel_np, req_spk = leg._encode_reference_audio(sp, sp["components"], sp["vocoder"], wav)
    assert req_spk == "reference_audio"
    assert tuple(seen_calls["s3gen_speaker_encoder"]["x"].shape)[-1] == 80
    assert "s3gen_tokenizer" not in seen_calls
    assert unloaded_leg == ["s3gen_speaker_encoder"]
    assert pmel_np.shape[0] == 2 * ptoks_np.shape[1]

    # 3. Cold SpeechCFMLeg without cache runs s3gen_tokenizer via .run({"mel", "mel_len"}) and unloads both
    leg.resolved = {}
    unloaded_leg.clear()
    seen_calls.clear()
    leg._encode_reference_audio(sp, sp["components"], sp["vocoder"], wav)
    assert set(seen_calls["s3gen_speaker_encoder"].keys()) == {"x"}
    assert set(seen_calls["s3gen_tokenizer"].keys()) == {"mel", "mel_len"}
    assert unloaded_leg == ["s3gen_speaker_encoder", "s3gen_tokenizer"]
