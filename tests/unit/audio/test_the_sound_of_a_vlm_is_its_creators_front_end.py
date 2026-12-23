"""The sound a model that also reads images takes (contract 2.5 `audio` block), against its creator's own numbers.

`FRAMES` and the masks were made by `transformers` 5.5.1 `Gemma4AudioFeatureExtractor(padding_side=...)`, given the clip
of `_clip` in a list. A missing or mistyped fact, and a setting the engine does not compute, is refused by name."""
import json

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.audio.vlm_sound import FRAMES as FRAME_TYPES, one_window, read_sound, sound_facts, whisper_windows
from tests.unit.sound_facts import loading
from tests.unit.vlm_container import FRONT_ENDS, front_end

MEL = {"type": "semicausal_log_mel", "sample_rate": 16000, "n_fft": 512, "win_length": 320, "hop_length": 160,
       "n_mels": 128, "dither": 0.0, "preemphasis": 0.0, "mel_floor": 0.001, "fmin": 0.0, "fmax": 8000.0,
       "padding_side": "right", "max_samples": 480000, "pad_to_multiple_of": 128, "sound_loading": loading()}
RAW = {"type": "waveform_frames", "sample_rate": 16000, "samples_per_token": 640, "sound_loading": loading()}
SAMPLES = 3340
AT = ((0, 1, 10, 19, 20), (0, 3, 17, 40, 99))            # the frames and the mel bins of FRAMES
FRAMES = {
    "right": [[-6.90776, 1.84907, -0.58899, -2.30622, -1.37189], [-6.90776, 1.06877, -2.89373, -5.9577, -6.83145],
              [-6.90776, -3.20764, 0.35118, -5.52545, -6.82403], [-6.90776, -2.90528, 2.18574, -5.54551, -6.81057],
              [0.0, 0.0, 0.0, 0.0, 0.0]],
    "left": [[-6.90776, -1.44535, -2.39335, -4.16925, -3.06605], [-6.90776, 1.89594, -0.62312, -2.44292, -1.57036],
             [-6.90776, -1.9913, 0.02225, -5.60085, -6.84958], [-6.90776, -3.06327, 2.15756, -5.61422, -6.80305],
             [-6.90776, -2.81018, 2.19223, -5.61837, -6.82439]]}


def _container(root, audio):
    path = root / "modules" / "processor" / "preprocessor_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "patch_pos_grid", "audio": audio}))
    return root


def _clip(root, samples=SAMPLES):
    t = np.arange(samples)
    path = root / "clip.wav"
    pytest.importorskip("soundfile").write(
        path, (0.3 * np.sin(0.05 * t + 1e-5 * t * t) + 0.1 * np.cos(0.9 * t)).astype(np.float32), 16000, subtype="FLOAT")
    return path


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_frames_and_their_mask_are_the_creators(side, tmp_path):
    sound = read_sound(_clip(tmp_path), sound_facts(_container(tmp_path, {**MEL, "padding_side": side}), FRAME_TYPES))
    assert sound.frames.shape == (1, 21, 128) and sound.frames.dtype == np.float32
    assert np.abs(sound.frames[0][np.ix_(*AT)] - np.array(FRAMES[side])).max() < 1e-4
    assert sound.real.dtype == bool and sound.real.tolist() == [[True] * 20 + [side == "left"]]


@pytest.mark.parametrize("samples,frames", [(640, 3), (641, 4), (768, 4)])
def test_a_frame_is_cut_with_the_sample_after_it(samples, frames, tmp_path):
    """The creator cuts windows of one sample more than the frame, so a last frame that ends the sound is not one."""
    facts = sound_facts(_container(tmp_path, {**MEL, "max_samples": 480000}), FRAME_TYPES)
    assert read_sound(_clip(tmp_path, samples), facts).frames.shape[1] == frames


def test_a_long_sound_is_cut_at_the_container_s_bound(tmp_path):
    facts = sound_facts(_container(tmp_path, {**MEL, "max_samples": 1600}), FRAME_TYPES)
    long, short = read_sound(_clip(tmp_path), facts), read_sound(_clip(tmp_path, 1600), facts)
    assert np.array_equal(long.frames, short.frames)


@pytest.mark.parametrize("change", [{"fmin": 300.0}, {"fmax": 4000.0}, {"mel_floor": 0.1}, {"n_fft": 1024}])
def test_each_setting_of_the_mel_is_the_container_s(change, tmp_path):
    clip = _clip(tmp_path)
    plain = read_sound(clip, sound_facts(_container(tmp_path, MEL), FRAME_TYPES)).frames
    assert not np.allclose(plain, read_sound(clip, sound_facts(_container(tmp_path, {**MEL, **change}), FRAME_TYPES)).frames)


def test_raw_samples_are_cut_in_rows_and_only_the_last_is_filled(tmp_path):
    sound = read_sound(_clip(tmp_path), sound_facts(_container(tmp_path, RAW), FRAME_TYPES))
    assert sound.real is None and sound.frames.shape == (1, 6, 640) and sound.frames.dtype == np.float32
    flat = sound.frames.reshape(-1)
    assert flat[SAMPLES - 1] != 0 and not flat[SAMPLES:].any()
    assert read_sound(_clip(tmp_path, 1280), sound_facts(_container(tmp_path, RAW), FRAME_TYPES)).frames.shape == (1, 2, 640)


@pytest.mark.parametrize("audio", [MEL, RAW], ids=lambda a: a["type"])
def test_every_fact_the_front_end_reads_is_refused_when_absent(audio, tmp_path):
    for key in audio:
        with pytest.raises(ContractRefusal, match=f"'{key}'"):
            sound_facts(_container(tmp_path, {k: v for k, v in audio.items() if k != key}), FRAME_TYPES)


@pytest.mark.parametrize("change", [{"type": "whisper_mel"}, {"hop_length": 0}, {"padding_side": "both"},
                                    {"dither": 0.0001}, {"preemphasis": 0.97}], ids=lambda c: next(iter(c)))
def test_a_value_the_engine_does_not_compute_is_refused_by_name(change, tmp_path):
    with pytest.raises(ContractRefusal, match=f"'{next(iter(change))}'"):
        sound_facts(_container(tmp_path, {**MEL, **change}), FRAME_TYPES)


def test_a_model_that_takes_no_sound_and_a_sound_without_a_frame_are_refused(tmp_path):
    with pytest.raises(ContractRefusal, match="'audio' is null"):
        sound_facts(_container(tmp_path, None), FRAME_TYPES)
    with pytest.raises(RuntimeError, match="no sample"):
        read_sound(_clip(tmp_path, 0), sound_facts(_container(tmp_path, RAW), FRAME_TYPES))
    with pytest.raises(RuntimeError, match="no frame"):
        read_sound(_clip(tmp_path, 100), sound_facts(_container(tmp_path, MEL), FRAME_TYPES))


# -- Whisper's log-mel, against `transformers` 5.5.1 `WhisperFeatureExtractor` on the same clip -------------------------

BINS, INSTANTS = (0, 3, 40, 79), (0, 1, 10, 19)
WHISPER = {
    "qwen3_omni": [[1.11325, 0.54048, -0.00637, -0.55521], [1.24073, 0.99549, 0.23283, -0.33352],
                   [0.3203, -0.18739, -0.60727, -0.60727], [-0.02333, -0.02755, -0.0381, -0.03798]],
    "minicpm": [[1.18901, 0.61624, 0.06939, -0.47945], [1.16625, 1.29133, 1.07554, 0.11768],
                [0.02519, -0.48102, -0.68412, -0.68412], [-0.46239, -0.68412, -0.68412, -0.68412]]}


@pytest.mark.parametrize("creator,samples,windows", [
    ("qwen3_omni", 3340, [(128, 20)]), ("minicpm", 3340, [(80, 21)]), ("qwen3_omni", 700000, [(128, 4375)]),
    ("minicpm", 700000, [(80, 3000), (80, 1375)]), ("minicpm", 480000, [(80, 3000)])])
def test_a_sound_is_heard_whole_or_in_windows_as_its_creator_hears_it(creator, samples, windows, tmp_path):
    """Over its own length the last piece of a frame is dropped; in a window filled with zeros it is one more frame."""
    front_end(tmp_path, creator)
    heard = whisper_windows(tmp_path, str(_clip(tmp_path, samples)))
    assert [mel.shape for mel in heard] == windows and all(mel.dtype == np.float32 for mel in heard)
    if samples == SAMPLES:
        assert np.abs(heard[0][np.ix_(BINS, INSTANTS)] - np.array(WHISPER[creator])).max() < 1e-4


def test_a_model_that_reads_one_window_refuses_two(tmp_path):
    front_end(tmp_path, "minicpm")
    assert one_window(tmp_path, str(_clip(tmp_path))).shape == (80, 21)
    with pytest.raises(RuntimeError, match="makes 2 windows"):
        one_window(tmp_path, str(_clip(tmp_path, 480001)))


@pytest.mark.parametrize("key", ["type", "windowing", "sample_rate", "n_fft", "hop_length", "n_mels", "n_samples"])
def test_every_fact_of_the_windows_is_refused_when_absent(key, tmp_path):
    front_end(tmp_path, "minicpm", audio={k: v for k, v in FRONT_ENDS["minicpm"]["audio"].items() if k != key})
    with pytest.raises(ContractRefusal, match=f"'{key}'"):
        whisper_windows(tmp_path, str(_clip(tmp_path)))


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_plan_sizes_the_tower_at_the_request_s_own_sound(branch, tmp_path):
    """A tower whose graph leaves the time open was priced at its build's extent, whatever the sound given."""
    import importlib
    if branch == "pytorch":
        pytest.importorskip("torch")
    Bindings = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings
    topology = {"flow": {"type": "vlm", "vlm": {"audio_component": "ears", "vision_component": "eyes"},
                         "generation": {"lm_component": "language_model", "head_component": None}}, "components": {"language_model": {}}}
    root, clip = _container(tmp_path, MEL), str(_clip(tmp_path))
    facts = {"components/ears/graph.json": {"tensors": {"w": {"input_name": "samples", "is_input": True}}},
             "components/eyes/graph.json": {"tensors": {}}, "components/language_model/graph.json": {"tensors": {}},
             "runtime/defaults.json": {}}
    for place, held in facts.items():
        (root / place).parent.mkdir(parents=True, exist_ok=True)
        (root / place).write_text(json.dumps(held))
    assert Bindings(topology, root, "m", sound_path=clip).sound_inputs("ears") == {
        "input_features": (1, 21, 128), "input_features_mask": (1, 21)}
    assert Bindings(topology, root, "m", sound_path=clip).sound_inputs("language_model") == {}
    assert Bindings(topology, root, "m").sound_inputs("ears") == {}
    _container(tmp_path, RAW)
    assert Bindings(topology, root, "m", sound_path=clip).sound_inputs("ears") == {"samples": (1, 6, 640)}


def test_a_way_to_window_no_creator_has_is_refused(tmp_path):
    front_end(tmp_path, "minicpm", audio={**FRONT_ENDS["minicpm"]["audio"], "windowing": "third"})
    with pytest.raises(ContractRefusal, match="'windowing' = 'third'"):
        whisper_windows(tmp_path, str(_clip(tmp_path)))


def test_the_last_window_is_filled_up_to_the_windows_length(tmp_path, monkeypatch):
    from neurobrix.core.module.audio import vlm_sound
    front_end(tmp_path, "minicpm")
    handed = []
    monkeypatch.setattr(vlm_sound.mel_dsp, "whisper_log_mel", lambda samples, *_a: handed.append(samples) or np.zeros((80, 3000)))
    whisper_windows(tmp_path, str(_clip(tmp_path, 480100)))
    assert [len(samples) for samples in handed] == [480000, 480000] and not handed[1][100:].any()
