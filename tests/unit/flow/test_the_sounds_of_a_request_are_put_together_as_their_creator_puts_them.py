"""Several sounds in one request, in both branches: a creator completes the shorter ones with silence, before or after their
mel, or joins those of one message, and his tower, which hides none of that silence, gives other vectors than for each sound
alone (contract 2.5 `several_sounds`: granite and Qwen3-Omni, Ming, MiniCPM-o). What the towers are handed was compared
with the creators' own programs on four sounds; here are the rules, whichever sound is the longer."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import audio_llm, sound_passes
from neurobrix.core.flow.conversation import MESSAGES, SaidIn, sounds_of
from neurobrix.core.module.audio import mel_dsp
from neurobrix.core.runtime.prompt_rows import media_asked
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.sound_facts import loading
from tests.unit.vlm_container import FRONT_ENDS, front_end

LM_CONFIG = {"audio_n_window": 50, "audio_ds_kernel_size": 3, "audio_ds_stride": 2, "audio_chunk_length": 1.0, "audio_pool_step": 5}
READ = {"qwen3_omni": sound_passes.windowed_stem_pass, "ming": sound_passes.strided_projection_pass,
        "minicpm": sound_passes.chunked_attention_passes}
ORDERS = pytest.mark.parametrize("lengths", [(8080, 32000), (32000, 8080)])       # samples; 50.5 and 200 frames


def _wave(samples):
    return np.sin(np.arange(samples) / 9).astype(np.float32)


def _file(root, samples, turn=0):
    path = root / f"{samples}.wav"
    pytest.importorskip("soundfile").write(path, _wave(samples), 16000, subtype="FLOAT")
    return SaidIn(str(path), turn, False, None, False)


def _mel(samples, bins=128):
    return mel_dsp.whisper_log_mel(samples, 16000, 400, 160, bins)


def _asked(root, creator, sounds, **audio):
    block = {k: v for k, v in {**FRONT_ENDS[creator]["audio"], **audio}.items() if v is not ...}
    front_end(root, creator, audio=block)
    return READ[creator](SimpleNamespace(pkg=SimpleNamespace(cache_path=str(root), defaults={"lm_config": LM_CONFIG})), sounds)


# ---- what the towers are handed ----------------------------------------------------------------------------------------

@ORDERS
def test_sounds_completed_before_their_mel_keep_the_frames_that_are_their_own(lengths, tmp_path):
    heard = _asked(tmp_path, "qwen3_omni", [_file(tmp_path, n) for n in lengths])
    for one, n in zip(heard.passes, lengths):
        frames = {8080: 51, 32000: 200}[n]                               # alone, the shorter one has 50
        assert np.array_equal(one.inputs["input_features"], _mel(np.pad(_wave(n), (0, 32000 - n)))[:, :frames])
        assert one.inputs["feature_lens"].tolist() == [frames] and one.made == one.count
    assert heard.counts == [one.count for one in heard.passes] == [{8080: 7, 32000: 26}[n] for n in lengths]
    alone = _asked(tmp_path, "qwen3_omni", [_file(tmp_path, 8080)])
    assert alone.passes[0].inputs["feature_lens"].tolist() == [50]
    heard = _asked(tmp_path, "qwen3_omni", [_file(tmp_path, n) for n in (41234, 41281, 41290)])
    assert [one.inputs["feature_lens"].tolist() for one in heard.passes] == [[258]] * 3, "258.06 frames make 258"


@ORDERS
def test_mels_completed_with_zeros_are_read_whole_and_their_own_vectors_kept(lengths, tmp_path):
    heard = _asked(tmp_path, "ming", [_file(tmp_path, n) for n in lengths])
    for one, n in zip(heard.passes, lengths):
        mel, read = _mel(_wave(n)), one.inputs["x"][0].T
        assert read.shape == (128, 200) and np.array_equal(read[:, :mel.shape[1]], mel) and not read[:, mel.shape[1]:].any()
    assert [one.made for one in heard.passes] == [50, 50] and heard.counts == [{8080: 13, 32000: 50}[n] for n in lengths]


@ORDERS
def test_the_sounds_of_a_message_are_heard_end_to_end(lengths, tmp_path):
    first, second = (_file(tmp_path, n) for n in lengths)
    heard = _asked(tmp_path, "minicpm", [first, second, _file(tmp_path, 16000, turn=2)])
    whole = mel_dsp.whisper_log_mel(np.pad(np.concatenate([_wave(n) for n in lengths]), (0, 480000 - 40080)), 16000, 400, 160, 80)
    joined, other = (one.inputs["input_features"][0] for one in heard.passes)
    assert np.array_equal(joined, whole[:, :251]) and other.shape == (80, 251) and not other[:, 100:].any()
    assert heard.counts == [{8080: 5, 32000: 20}[n] for n in lengths] + [10] and [one.count for one in heard.passes] == [25, 10]
    assert [one.made for one in heard.passes] == [25, 25]
    seen = np.isfinite(heard.passes[1].inputs["attention_mask"][0, 0])
    assert seen[0].sum() == 50 and seen[125].sum() == 100, "the silence is hidden from the frame count of the sound on"


def test_two_messages_are_not_joined_nor_a_voice_with_a_message(tmp_path):
    heard = _asked(tmp_path, "minicpm", [_wave(16000), _file(tmp_path, 8080, turn=0), _file(tmp_path, 32000, turn=1)])
    assert [one.count for one in heard.passes] == heard.counts == [10, 5, 20]
    heard = _asked(tmp_path, "minicpm", [_file(tmp_path, 8080, turn=1), _file(tmp_path, 16000, turn=2), _file(tmp_path, 32000, turn=2)])
    assert [one.count for one in heard.passes] == [5, 30] and heard.counts == [5, 10, 20]


def test_sounds_whose_places_the_joined_one_does_not_fill_are_not_joined(tmp_path):
    """2320 samples make one vector, 4640 make three and not two: his program stops there."""
    heard = _asked(tmp_path, "minicpm", [_file(tmp_path, 2320), _file(tmp_path, 2320), _file(tmp_path, 32000, turn=2)])
    assert heard.counts == [one.count for one in heard.passes] == [1, 1, 20]
    assert {one.inputs["input_features"].shape for one in heard.passes} == {(1, 80, 200)}


def test_a_sound_too_short_for_a_vector_is_refused_beside_another(tmp_path):
    with pytest.raises(RuntimeError, match="1000.wav is too short"):
        _asked(tmp_path, "minicpm", [_file(tmp_path, 32000), _file(tmp_path, 1000)])


@pytest.mark.parametrize("creator", sorted(READ))
def test_a_creator_that_hears_each_sound_alone_is_handed_each_alone(creator, tmp_path):
    sounds = [_file(tmp_path, 8080), _file(tmp_path, 32000)]
    heard = _asked(tmp_path, creator, sounds, several_sounds="apart")
    for one, sound in zip(heard.passes, sounds):
        alone, = _asked(tmp_path, creator, [sound], several_sounds="apart").passes
        assert one.count == alone.count == alone.made and all(np.array_equal(one.inputs[k], alone.inputs[k]) for k in alone.inputs)


@pytest.mark.parametrize("creator", sorted(READ))
def test_the_way_is_asked_of_the_container_when_there_is_more_than_one_run(creator, tmp_path):
    sounds = [_file(tmp_path, 8080), _file(tmp_path, 32000)]
    assert _asked(tmp_path, creator, sounds[:1], several_sounds=...).counts
    with pytest.raises(ContractRefusal, match="'several_sounds'"):
        _asked(tmp_path, creator, sounds, several_sounds=...)
    with pytest.raises(ContractRefusal, match="'several_sounds' = 'mixed'"):
        _asked(tmp_path, creator, sounds, several_sounds="mixed")


def test_a_sound_of_two_windows_asks_it_too(tmp_path):
    with pytest.raises(ContractRefusal, match="'several_sounds'"):
        _asked(tmp_path, "minicpm", [_file(tmp_path, 480800)], several_sounds=...)


def test_a_sound_knows_the_message_it_stands_in():
    turns = [{"role": "user", "content": [{"type": "audio", "path": "a"}, {"type": "text", "text": "x"}, {"type": "audio", "path": "b"}]},
             {"role": "assistant", "content": "y"}, {"role": "user", "content": [{"type": "audio", "path": "a"}]}]
    for sounds in (sounds_of({MESSAGES: turns}), media_asked(turns)[1]):
        assert sounds == ["a", "b", "a"] and [sound.turn for sound in sounds] == [0, 0, 2]
        assert not any(sound.of_a_video or sound.last or sound.span for sound in sounds)


# ---- the vectors, in each branch ---------------------------------------------------------------------------------------

@SIDES
def test_the_vectors_of_the_runs_are_cut_to_their_own_and_shared_out(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    if side.name == "pytorch":
        from neurobrix.pytorch.core.flow import vlm_placed as brick
    else:
        from neurobrix.triton.flow import vlm_placed as brick
    made = iter([np.arange(5.0), np.arange(10.0, 13.0)])
    monkeypatch.setattr(brick, "_runs_of", lambda flow, component, runs, *_: [
        [side.tensor(np.repeat(next(made)[None, :, None], 2, 2).astype(np.float32))] for _ in runs])
    vlm = {"audio_component": "ear", "audio_projection_component": None}
    read = lambda ctx, sounds: sound_passes.HeardSounds([sound_passes.SoundPass({}, 5, 3), sound_passes.SoundPass({}, 3, 3)], [2, 4])   # noqa: E731
    vectors, counts = brick.sound_vectors(SimpleNamespace(ctx=None), vlm, ["a", "b"], read)
    assert counts == [2, 4] and np.asarray(vectors.numpy())[0, :, 0].tolist() == [0, 1, 2, 10, 11, 12]
    made = iter([np.arange(3.0), np.arange(3.0)])
    with pytest.raises(RuntimeError, match="made 3 vectors of a sound its tower's settings count 5 for"):
        brick.sound_vectors(SimpleNamespace(ctx=None), vlm, ["a", "b"], read)


# ---- a model that hears without seeing ---------------------------------------------------------------------------------

CONFORMER = {"type": "conformer_mel", "sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160, "n_mels": 80,
             "frame_stack": 2, "sound_loading": loading()}


def _conformer(root, **facts):
    folder = root / "modules" / "processor"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "preprocessor_config.json").write_text(json.dumps({**CONFORMER, **facts}))
    return folder


def _read(side, root, monkeypatch, sounds):
    """The reader of a sound of a request over `sounds`, its context and what it leaves the first part."""
    part = lambda sound: {"type": "audio", "path": str(sound)}   # noqa: E731
    resolved = {MESSAGES: [{"role": "user", "content": [part(sound) for sound in sounds]}]}
    ctx = SimpleNamespace(pkg=SimpleNamespace(topology={"flow": {"type": "audio_llm"}}, cache_path=root, defaults={}),
                          variable_resolver=SimpleNamespace(resolved=resolved), executors={}, primary_device="cpu", nbx_path_str=str(root))
    if side == "pytorch":
        torch = pytest.importorskip("torch")
        import neurobrix.pytorch.core.flow.audio_utils as front
        ctx.compute_dtype, read = lambda name: torch.float32, front.preprocess_audio_input
    else:
        import neurobrix.triton.audio_frontend as front
        monkeypatch.setattr(front, "Tensor", SimpleNamespace(from_numpy=lambda a: a))
        monkeypatch.setattr(front, "_nbx_device", SimpleNamespace(select=lambda d: None))
        read = front.preprocess_audio_input_np
    monkeypatch.setattr(front, "get_component_input_shape", lambda c, comp: None)
    return lambda sound: read(ctx, {}, [{"component": "ear"}], sound), ctx, resolved


@SIDES
@ORDERS
def test_the_first_part_reads_each_sound_with_the_silence_that_completes_it(side, lengths, tmp_path, monkeypatch):
    folder, sounds = _conformer(tmp_path, several_sounds="padded_sounds"), [_file(tmp_path, n) for n in lengths]
    read, _, resolved = _read(side, tmp_path, monkeypatch, sounds)
    facts = mel_dsp.audio_front_end(folder)
    for sound, n in zip(sounds, lengths):
        read(sound)
        whole = _file(tmp_path, 32001)
        pytest.importorskip("soundfile").write(str(whole), np.pad(_wave(n), (0, 32000 - n)), 16000, subtype="FLOAT")
        assert np.array_equal(np.asarray(resolved["global.input_features"]), mel_dsp.extract_features_np(facts, str(whole))[0])


@SIDES
def test_a_sound_longer_than_the_window_stays_whole_beside_another(side, tmp_path, monkeypatch):
    """Each of its windows is heard in its turn, and the sound that follows has none of them."""
    sizes = {"type": "whisper_mel", "sample_rate": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 80, "n_samples": 480000, "chunk_length": 30}
    _conformer(tmp_path, several_sounds="apart", **sizes)
    read, ctx, resolved = _read(side, tmp_path, monkeypatch, [_file(tmp_path, n) for n in (480800, 8080)])
    for sound, windows in ((480800, 2), (8080, 0), (480800, 2)):
        read(str(tmp_path / f"{sound}.wav"))
        assert len(ctx._audio_windows or ()) == windows and tuple(resolved["global.input_features"].shape) == (1, 80, 3000)
        if windows:
            assert not np.array_equal(*(np.asarray(one) for one in ctx._audio_windows))


def test_a_sound_alone_asks_nothing_of_the_others(tmp_path):
    folder = _conformer(tmp_path)
    assert mel_dsp.front_end_for(folder, [_file(tmp_path, 8080)]) == mel_dsp.front_end_for(folder, []) == mel_dsp.audio_front_end(folder)


@ORDERS
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_plan_counts_the_vectors_of_every_sound_and_sizes_the_longest_run(branch, lengths, tmp_path):
    from neurobrix.core.runtime.heard_sounds import tower_vectors
    from tests.unit.flow._vlm_walk import AUDIO
    from tests.unit.prism.test_a_plan_sizes_what_a_sound_or_a_voice_reaches import _seeing
    turns = [{"role": "user", "content": [{"type": "audio", "path": str(_file(tmp_path, n))} for n in lengths]}]
    plan = _seeing(branch, tmp_path, "minicpm", messages=turns)
    assert plan.sound_inputs(AUDIO)["input_features"] == (1, 80, 251)
    assert tower_vectors(plan.topology, tmp_path, plan.graph, plan.heard, {}) == [{8080: 5, 32000: 20}[n] for n in lengths]
    assert tower_vectors(plan.topology, tmp_path, plan.graph, [], {}) == []


def test_only_a_creator_that_completes_its_sounds_has_vectors_to_leave(tmp_path, monkeypatch):
    import neurobrix.core.runtime.prompt_rows as rows
    monkeypatch.setattr(rows, "listened_stages", lambda topology, cache, graph, sound: ({}, 3 if "8080" in sound else 9))
    ctx = SimpleNamespace(pkg=SimpleNamespace(topology={}, cache_path=str(tmp_path)), nbx_path_str=str(tmp_path))
    sounds = [_file(tmp_path, 8080), _file(tmp_path, 32000)]
    _conformer(tmp_path, several_sounds="padded_sounds")
    assert audio_llm.own_vectors(ctx, sounds) == [3, 9] and audio_llm.own_vectors(ctx, sounds[:1]) == [None]
    _conformer(tmp_path, several_sounds="apart")
    assert audio_llm.own_vectors(ctx, sounds) == [None, None]
    for facts, said in (({}, "has no 'several_sounds'"), ({"several_sounds": "padded_features"}, "'several_sounds' = 'padded_features'")):
        with pytest.raises(ContractRefusal, match=said):
            audio_llm.own_vectors(ctx, sounds if _conformer(tmp_path, **facts) else ())


@SIDES
def test_the_language_model_reads_the_own_vectors_of_each_sound(side, tmp_path, monkeypatch):
    from tests.unit.flow import test_a_model_that_hears_answers_a_sound_a_text_or_both as heard
    asked = heard._Asked(side, tmp_path, monkeypatch)
    if side == "pytorch":
        import neurobrix.pytorch.core.flow.audio_llm as module
    else:
        import neurobrix.triton.flow.audio_llm as module
    monkeypatch.setattr(module, "own_vectors", lambda ctx, sounds: [2, 5])
    part = [{"type": "audio", "path": "a.wav"}, {"type": "text", "text": "x"}, {"type": "audio", "path": "b.wav"}]
    passes, ran = asked.ask({MESSAGES: [{"role": "user", "content": part}]})
    row = passes[0][0]
    apart = next(i for i, v in enumerate(row) if v == -1)
    assert ran[:2] == ["ear", "ear"] and row.count(-1) == 7 and row[apart:apart + 3] != [-1] * 3
