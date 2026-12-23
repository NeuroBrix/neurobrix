"""The voice a speech leg copies from the request's sound, on both branches: each network receives what its creator gives
it (chatterbox-tts 0.1.7 `tts.py:182-216`, `s3gen.py:120-175`; minicpmo-utils 1.0.6 `stepaudio2/token2wav.py:100-130`).
`CREATORS` holds the shape, mean, deviation and a few values of what the creators' own functions made of `voice_sound`."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.speech_ref_dsp import ReferenceVoice, bound_inputs, mean_voice, reference_voice
from neurobrix.core.module.audio import vlm_sound
from neurobrix.core.module.audio.sound_loading import sound_loading
from tests.unit.sound_facts import OMNI_VOICE, RESAMPY, TTS_VOICE, WHOLE_PROMPT_VOICE, loading, voice_sound

sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")

CREATORS = {
    'tts|24|windows': ((12, 160, 40), 0.6349, 3.9234, {24188: 0.076, 40695: 4.829, 15848: 47.576, 27811: 57.77}),
    'tts|24|mel': ((500, 80), -9.8943, 2.9821, {28432: -5.802, 39415: -1.267, 4088: 2.328, 12338: 2.509}),
    'tts|24|fbank': ((998, 80), -0.0, 4.0788, {67234: 4.129, 47151: 12.381, 77640: 17.183, 77961: 19.101}),
    'tts|24|token_mel': ((128, 1000), -0.2966, 0.3935, {31440: 0.237, 41505: 1.006, 40448: 1.473, 11075: 1.542}),
    'tts|24|prompt_mel': ((128, 600), -0.2827, 0.4063, {52564: 0.289, 15858: 1.051, 17107: 1.489, 6675: 1.542}),
    'omni|16|token_mel': ((128, 3300), -0.3508, 0.3358, {62989: -0.183, 296935: 0.88, 261977: 1.436, 36375: 1.542}),
    'omni|16|fbank': ((3298, 80), -0.0, 4.2927, {73394: 4.466, 80603: 13.896, 206225: 20.76, 259352: 22.385}),
    'omni|16|mel': ((1650, 80), -9.9252, 2.4408, {95983: -7.914, 19655: -1.267, 32198: 2.043, 8253: 2.509}),
    'omni|16s|token_mel': ((128, 321), -0.3175, 0.368, {4735: 0.119, 28698: 0.88, 8266: 1.478, 3606: 1.542}),
    'omni|16s|fbank': ((319, 80), -0.0, 3.7403, {21145: 4.19, 8012: 9.148, 21628: 13.582, 21540: 14.764}),
    'omni|16s|mel': ((162, 80), -9.6959, 2.8501, {4492: -5.487, 2695: -1.267, 4328: 2.383, 8253: 2.509}),
}
SOUNDS = {"24": (24000, 11.3), "16": (16000, 33.0), "16s": (16000, 3.21)}
FEATURES = {"windows": lambda v: v.voice_windows(), "prompt_mel": lambda v: v.prompt_mel()[0][:, :, :600],
            "fbank": lambda v: v.fingerprint_features(), "token_mel": lambda v: _joined(v.token_mels()),
            "mel": lambda v: v.fitted_mel(np.zeros((1, v_codes(v)), np.int64))[0]}
BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])


def v_codes(voice):
    """The codes a speech tokenizer makes of the voice: one for four frames, the runs joined."""
    return voice.joined_tokens([np.zeros((m.shape[2] + 3) // 4) for m in voice.token_mels()]).shape[1]


def _joined(mels):
    return np.concatenate([m[:, :, :2600] for m in mels[:-1]] + mels[-1:], axis=2)


def _voice(tmp_path, monkeypatch, branch, kind, sound, **changed):
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    monkeypatch.setattr(vlm_sound, "loading_of", lambda cache: (sound_loading({"sound_loading": loading(RESAMPY)}, "t"), 16000))
    rate, seconds = SOUNDS[sound]
    path = tmp_path / "voice.wav"
    sf.write(str(path), voice_sound(rate, seconds), rate, subtype="FLOAT")
    speech = {**copy.deepcopy(TTS_VOICE if kind == "tts" else OMNI_VOICE), **changed}
    return ReferenceVoice(str(path), {"flow": {"type": "tts_llm" if kind == "tts" else "vlm", "speech": speech}}, tmp_path)


@BRANCHES
@pytest.mark.parametrize("case", sorted(CREATORS))
def test_each_network_receives_what_its_creator_gives_it(branch, case, tmp_path, monkeypatch):
    kind, sound, feature = case.split("|")
    shape, mean, deviation, values = CREATORS[case]
    got = np.squeeze(FEATURES[feature](_voice(tmp_path, monkeypatch, branch, kind, sound)))
    assert got.shape == shape and got.dtype == np.float32
    assert abs(got.mean() - mean) < 2e-3 and abs(got.std() - deviation) < 2e-3
    for place, value in values.items():
        assert abs(got.reshape(-1)[place] - value) < 2e-3 * max(1.0, abs(value)), place


@BRANCHES
def test_the_codes_and_the_mel_of_a_voice_are_of_one_length(branch, tmp_path, monkeypatch):
    """The speech-token TTS cuts its codes to the mel; the omni model fits its mel to the codes, its last frame repeated."""
    codes = np.arange(300)[None]
    mel, kept = _voice(tmp_path, monkeypatch, branch, "tts", "24").fitted_mel(codes)
    assert mel.shape == (500, 80) and kept.tolist() == [list(range(250))]
    omni = _voice(tmp_path, monkeypatch, branch, "omni", "16s")
    mel, kept = omni.fitted_mel(codes)
    assert mel.shape == (600, 80) and kept is codes
    assert (mel[161:] == mel[-1]).all() and not (mel[100] == mel[-1]).all()
    assert omni.fitted_mel(codes[:, :50])[0].shape == (100, 80)


def test_a_mel_too_short_ends_on_its_own_last_frame(tmp_path, monkeypatch):
    voice = _voice(tmp_path, monkeypatch, "triton", "omni", "16s")
    monkeypatch.setattr("neurobrix.core.module.audio.mel_dsp.sound_engine_mel", lambda wave, facts: np.arange(6.0).reshape(2, 3))
    assert voice.fitted_mel(np.zeros((1, 2), np.int64))[0].tolist() == [[0, 3], [1, 4], [2, 5], [2, 5]]


def test_the_speech_lm_reads_the_first_codes_of_the_first_seconds(tmp_path, monkeypatch):
    mel, kept = _voice(tmp_path, monkeypatch, "triton", "tts", "24", t3_reference_max_seconds=2).prompt_mel()
    assert mel.shape == (1, 128, 200) and kept == 150


def test_a_long_voice_is_read_in_windows_whose_inner_ends_are_dropped(tmp_path, monkeypatch):
    voice = _voice(tmp_path, monkeypatch, "triton", "omni", "16")
    assert [m.shape[2] for m in voice.token_mels()] == [3000, 700]
    runs = [np.arange(750), np.arange(175) + 10000]
    assert voice.joined_tokens(runs).tolist() == [list(range(700)) + list(range(10050, 10175))]
    assert voice.joined_tokens([np.arange(3000)[:750]] * 3).shape == (1, 700 + 650 + 700)


def test_the_voice_of_several_windows_is_their_mean_at_length_one():
    got = mean_voice(np.array([[3.0, 0.0], [1.0, 4.0]], np.float32))
    assert np.allclose(got, [[2 ** -0.5, 2 ** -0.5]]) and got.shape == (1, 2)


@pytest.mark.parametrize("kind, block, key", [
    ("tts", block, key) for block in ("voice_encoder_dsp", "speaker_encoder_dsp", "speech_tokenizer_dsp") for key in TTS_VOICE[block]
] + [("omni", "speech_tokenizer_dsp", key) for key in ("window_frames", "stride_frames", "drop_tokens")])
def test_a_missing_fact_of_a_network_is_refused_by_name(kind, block, key, tmp_path, monkeypatch):
    voice = _voice(tmp_path, monkeypatch, "triton", kind, "16")
    del voice.speech[block][key]
    with pytest.raises(ContractRefusal, match=f"{block} has no '{key}'"):
        voice.voice_windows() if block == "voice_encoder_dsp" else voice.fingerprint_features() if block == "speaker_encoder_dsp" \
            else (voice.prompt_mel(), voice.token_mels()) if kind == "tts" else voice.joined_tokens([np.arange(9)] * len(voice.token_mels()))


@pytest.mark.parametrize("key", ["reference_resamplers", "reference_pcm16", "reference_fit", "s3gen_reference_max_seconds",
                                 "t3_reference_max_seconds", "sound_loading", "vocoder"])
def test_a_missing_fact_of_the_voice_is_refused_by_name(key, tmp_path, monkeypatch):
    voice = _voice(tmp_path, monkeypatch, "triton", "tts", "24")
    del voice.speech[key]
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        voice.prompt_mel()
        voice.fitted_mel(np.zeros((1, 9), np.int64))


def test_a_request_without_a_voice_has_none_and_a_component_takes_as_many_arrays_as_its_graph_names():
    ctx = SimpleNamespace(variable_resolver=SimpleNamespace(resolved={}))
    assert reference_voice(ctx) is None
    graph = SimpleNamespace(_dag={"input_tensor_ids": ["b", "a"], "tensors": {
        "a": {"input_name": "mel_len", "dtype": "int32"}, "b": {"input_name": "mel", "dtype": "float16"}}})
    bound = bound_inputs("tok", graph, np.zeros((1, 2)), np.ones(1))
    assert [(name, a.shape, dtype) for name, a, dtype in bound] == [("mel", (1, 2), "float16"), ("mel_len", (1,), "int32")]
    with pytest.raises(RuntimeError, match="takes 2 inputs"):
        bound_inputs("tok", graph, np.zeros(1))


# -- the voice of a talker conditioned on the whole question ------------------------------------------------------

def _whole_prompt_voice(tmp_path, monkeypatch, branch="triton", sound=None, rate=48000, **changed):
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    one = voice_sound(rate, 4.3) if sound is None else sound
    sf.write(str(tmp_path / "voice.wav"), one, rate, subtype="FLOAT")
    speech = {**copy.deepcopy(WHOLE_PROMPT_VOICE), **changed}
    return ReferenceVoice(str(tmp_path / "voice.wav"), {"flow": {"type": "vlm", "speech": speech}}, tmp_path)


@BRANCHES
def test_a_talker_of_a_whole_prompt_copies_the_whole_sound_once(branch, tmp_path, monkeypatch):
    """Its creator's `load_wav` then `_extract_spk_embedding` on two channels at 48 kHz, their mean brought to 16 kHz."""
    one = voice_sound(48000, 4.3)
    voice = _whole_prompt_voice(tmp_path, monkeypatch, branch, np.stack([one, one[::-1] * 0.5], 1))
    got = np.squeeze(voice.fingerprint_features())
    assert got.shape == (428, 80) and abs(got.mean()) < 2e-3 and abs(got.std() - 3.5302) < 2e-3
    for place, value in {29125: 2.362, 21809: 0.467, 17501: -0.112, 9237: -0.27, 10540: -0.113, 1402: -0.114}.items():
        assert abs(got.reshape(-1)[place] - value) < 2e-3 * max(1.0, abs(value)), place
    (mel,), codes = voice.token_mels(), np.arange(215)[None]
    assert mel.shape == (1, 128, 430)
    prompt, kept = voice.fitted_mel(codes)
    assert prompt.shape == (0, 80) and prompt.dtype == np.float32 and kept is codes


def test_a_sound_too_slow_or_too_long_for_its_creator_is_refused(tmp_path, monkeypatch):
    slow = _whole_prompt_voice(tmp_path, monkeypatch, rate=8000)
    with pytest.raises(RuntimeError, match="sampled 8000 times per second.*no less than 16000"):
        slow.fingerprint_features()
    least = _whole_prompt_voice(tmp_path, monkeypatch, rate=16000)
    assert least.token_mels()[0].shape == (1, 128, 430)
    for seconds in (4, 5):
        voice = _whole_prompt_voice(tmp_path, monkeypatch, rate=16000)
        voice.speech["speech_tokenizer_dsp"]["max_seconds"] = seconds
        if seconds == 5:
            assert len(voice.token_mels()) == 1
            continue
        with pytest.raises(RuntimeError, match="lasts 4.3 seconds.*from 4 at most"):
            voice.token_mels()


@pytest.mark.parametrize("block,key", [(None, "reference_min_sample_rate"), (None, "sound_loading"), (None, "flow_prompt"),
                                       ("speech_tokenizer_dsp", "max_seconds"), ("speaker_encoder_dsp", "sample_rate"),
                                       ("vocoder", "mel_bins")])
def test_a_missing_fact_of_a_whole_prompt_s_voice_is_refused_by_name(block, key, tmp_path, monkeypatch):
    voice = _whole_prompt_voice(tmp_path, monkeypatch)
    del (voice.speech[block] if block else voice.speech)[key]
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        voice.token_mels()
        voice.fitted_mel(np.zeros((1, 9), np.int64))


# -- the flows of both branches ----------------------------------------------------------------------------------

def _graph(*inputs):
    return {"input_tensor_ids": [n for n, _ in inputs], "tensors": {n: {"input_name": n, "dtype": d} for n, d in inputs}}


GRAPHS = {"ve": _graph(("mels", "float32")), "spk": _graph(("x", "float32")), "tok": _graph(("mel", "float32"), ("mel_len", "int64"))}


def _flow(tmp_path, monkeypatch, branch, kind="tts", held=("ve", "spk", "tok")):
    """(the TTS flow, its speech leg's encoding of a voice, what each component heard) with components that only record."""
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.speech_cfm import SpeechCFMLeg
        from neurobrix.pytorch.core.flow.tts_llm import TTSLLMEngine as Engine
        tensor, floating = torch.from_numpy, torch.float32
        tail = ("cpu",)
    else:
        from nbxtensor import DType, Tensor
        from neurobrix.triton.flow import tts_llm as module
        from neurobrix.triton.flow.speech_cfm import SpeechCFMLeg
        from neurobrix.triton.flow.tts_llm import TritonTTSLLMEngine as Engine
        tensor, floating = (lambda a: Tensor.from_numpy(a, device="cpu")), DType.float32
        monkeypatch.setattr(module, "parse_device_idx", lambda d: "cpu")
        tail = ()
    voice = _voice(tmp_path, monkeypatch, branch, kind, "24" if kind == "tts" else "16")
    heard, unloaded = [], []
    answers = {"ve": lambda i: np.array([[3.0, 0.0], [1.0, 4.0]], np.float32), "spk": lambda i: np.ones((1, 192), np.float32),
               "tok": lambda i: np.arange((i["mel"].shape[2] + 3) // 4, dtype=np.int32)[None]}

    def executor(name):
        def run(inputs):
            assert set(inputs) == set(GRAPHS[name]["input_tensor_ids"])
            got = {k: np.asarray(v.numpy()) for k, v in inputs.items()}
            heard.append((name, got))
            return {"out": tensor(answers[name](got))}
        return SimpleNamespace(_dag=GRAPHS[name], run=run, device="cpu")
    topology = {"flow": {"type": "tts_llm" if kind == "tts" else "vlm", "speech": voice.speech}}
    ctx = SimpleNamespace(pkg=SimpleNamespace(topology=topology, cache_path=tmp_path), executors={n: executor(n) for n in held},
                          variable_resolver=SimpleNamespace(resolved={"global.reference_audio": voice._path}),
                          persistent_mode=False, primary_device="cpu", compute_dtype=lambda c: floating)
    flow = object.__new__(Engine)
    flow.ctx = ctx
    flow._ensure_weights_loaded = lambda c: None
    flow._unload_component_weights = unloaded.append
    leg = object.__new__(SpeechCFMLeg)
    leg.ctx, leg._dev = ctx, "cpu"
    leg.engine = SimpleNamespace(_ensure_weights_loaded=lambda c: None, unload_component_weights=unloaded.append)
    return flow, lambda: leg._encode_reference_audio(voice.speech, voice, *tail), heard, unloaded, voice


@BRANCHES
def test_the_speech_lm_hears_the_voice_through_its_own_components(branch, tmp_path, monkeypatch):
    flow, _, heard, unloaded, voice = _flow(tmp_path, monkeypatch, branch)
    embedding = np.asarray(flow._run_voice_encoder({"component": "ve"}))
    assert np.allclose(embedding, [[2 ** -0.5, 2 ** -0.5]])
    own = {"t3.cond_prompt_speech_tokens": None}
    codes = flow._resolve_cond_prompt_tokens(own, "cpu") if branch == "pytorch" else flow._resolve_cond_prompt_tokens_np(own)
    assert np.asarray(codes).tolist() == [list(range(150))]
    (_, ve), (_, tok) = heard
    assert np.array_equal(ve["mels"], voice.voice_windows()) and np.array_equal(tok["mel"], voice.prompt_mel()[0])
    assert tok["mel_len"].tolist() == [tok["mel"].shape[2]] and unloaded == ["ve", "tok"]


@BRANCHES
@pytest.mark.parametrize("kind, runs", [("tts", 1), ("omni", 2)])
def test_the_sound_engine_hears_the_voice_through_its_own_components(branch, kind, runs, tmp_path, monkeypatch):
    _, encode, heard, unloaded, voice = _flow(tmp_path, monkeypatch, branch, kind)
    xvec, codes, mel = (np.asarray(x) if not hasattr(x, "numpy") else np.asarray(x.numpy()) for x in encode())
    assert xvec.shape == (1, 192) and [name for name, _ in heard] == ["spk"] + ["tok"] * runs
    assert np.array_equal(heard[0][1]["x"], voice.fingerprint_features())
    assert all(np.array_equal(got["mel"], want) for (_, got), want in zip(heard[1:], voice.token_mels()))
    assert mel.shape == (2 * codes.shape[1], 80) and unloaded == ["spk", "tok"]


@BRANCHES
@pytest.mark.parametrize("missing", ["ve", "spk", "tok"])
def test_a_voice_is_not_copied_without_each_component_that_hears_it(branch, missing, tmp_path, monkeypatch):
    flow, encode, *_ = _flow(tmp_path, monkeypatch, branch, held=[n for n in ("ve", "spk", "tok") if n != missing])
    with pytest.raises(ContractRefusal, match=f"names '{missing}'"):
        flow._run_voice_encoder({"component": "ve"})
        encode()


@BRANCHES
def test_without_a_voice_the_container_s_own_speaks(branch, tmp_path, monkeypatch):
    flow, _, heard, *_ = _flow(tmp_path, monkeypatch, branch)
    flow.ctx.variable_resolver.resolved.clear()
    assert flow._run_voice_encoder({"component": "ve"}) is None
    own = np.full((1, 4), 9)
    if branch == "pytorch":
        import torch
        codes = flow._resolve_cond_prompt_tokens({"t3.cond_prompt_speech_tokens": torch.from_numpy(own)}, "cpu")
    else:
        codes = flow._resolve_cond_prompt_tokens_np({"t3.cond_prompt_speech_tokens": own})
    assert np.asarray(codes).tolist() == [[9] * 4] and heard == []
