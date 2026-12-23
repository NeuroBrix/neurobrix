"""A sound file becomes a model's wave by the container's `sound_loading` (contract 2.5): who opens it, how its channels
become one, who changes its rate and how long that comes out. The lengths and values are the creators' tools' own."""
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.audio import sound_loading as S
from tests.unit.sound_facts import RESAMPY, SOXR, loading, sinc, voice_sound

sf = pytest.importorskip("soundfile")
FFMPEG_ARGS = ["-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", "16000", "-"]
BY_FFMPEG = dict(reader="ffmpeg", ffmpeg_args=FFMPEG_ARGS, resampler={"tool": "ffmpeg"})
SOUND = voice_sound(22050, 1.3016)[:, None] * np.array([[1.0, 0.25]], np.float32)       # 28700 samples of two channels


def _facts(**kw):
    return S.sound_loading({"sound_loading": loading(**kw)}, "the container")


def _file(tmp_path, samples=SOUND, rate=22050, name="s.wav", **kw):
    path = tmp_path / name
    sf.write(str(path), samples, rate, **({"subtype": "FLOAT"} | kw))
    return path


@pytest.mark.parametrize("channels, want", [("mean", SOUND.T.mean(axis=0)), ("first", SOUND[:, 0])])
def test_the_channels_become_one_as_the_creator_makes_them(channels, want, tmp_path):
    got = S.read_sound(_file(tmp_path), _facts(channels=channels), 22050)
    assert got.dtype == np.float32 and np.array_equal(got, want)


def test_a_creator_that_takes_one_channel_refuses_two(tmp_path):
    with pytest.raises(RuntimeError, match="has 2 channels and this model's creator takes one"):
        S.read_sound(_file(tmp_path), _facts(channels="one"), 22050)
    assert len(S.read_sound(_file(tmp_path, SOUND[:, :1]), _facts(channels="one"), 22050)) == 28700


EXACT = 28700 * 16000 / 22050            # 20825.39...


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("how, length", [
    (SOXR, math.ceil(EXACT)), ({**SOXR, "length": "tool"}, round(EXACT)), (RESAMPY, math.ceil(EXACT)),
    (sinc("tool"), math.ceil(EXACT)), (sinc("round_half_up"), 20825)])
def test_the_rate_is_changed_by_the_creator_s_tool_at_its_length(branch, how, length, tmp_path, monkeypatch):
    pytest.importorskip(how["tool"] if how["tool"] != "torchaudio" or branch == "pytorch" else "nbxtensor")
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    got = S.read_sound(_file(tmp_path), _facts(channels="first", resampler=how), 16000)
    assert got.shape == (length,) and got.dtype == np.float32
    want = voice_sound(16000, 1.3016)
    assert np.abs(got[9000:11000] - want[9000:11000]).max() < 2e-2, "the same sound, at the other rate"


def test_the_resamplers_are_told_apart(tmp_path, monkeypatch):
    """Each tool's own filter: three answers for one sound."""
    pytest.importorskip("soxr"), pytest.importorskip("resampy")
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    waves = [S.resampled(SOUND[:, 0], 22050, 16000, how, "t") for how in (SOXR, RESAMPY, sinc())]
    assert min(np.abs(a - b).max() for a, b in ((waves[0], waves[1]), (waves[0], waves[2]), (waves[1], waves[2]))) > 1e-6


def test_each_tool_runs_at_the_quality_the_container_names():
    soxr, resampy = pytest.importorskip("soxr"), pytest.importorskip("resampy")
    wave = SOUND[:, 0]
    assert np.array_equal(S.resampled(wave, 22050, 16000, {**SOXR, "length": "tool"}, "t"), soxr.resample(wave, 22050, 16000, quality="HQ"))
    best = resampy.resample(wave, 22050, 16000, filter="kaiser_best")
    assert np.array_equal(S.resampled(wave, 22050, 16000, RESAMPY, "t")[:len(best)], best)


def test_a_sound_at_the_model_s_rate_meets_no_tool_and_another_rate_is_refused_without_one(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "_tool", lambda name, where: pytest.fail("a tool was called"))
    path = _file(tmp_path)
    assert len(S.read_sound(path, _facts(resampler=SOXR), 22050)) == 28700
    with pytest.raises(RuntimeError, match="its creator changes no rate"):
        S.read_sound(path, _facts(), 16000)


def test_a_platform_without_the_creator_s_tool_is_told_so(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "soxr", None)
    with pytest.raises(RuntimeError, match="which its creator makes with 'soxr'.*package is not here"):
        S.read_sound(_file(tmp_path), _facts(resampler=SOXR), 16000)


def test_ffmpeg_reads_with_the_creator_s_options_alone(tmp_path, monkeypatch):
    seen = []

    def run(command, **kw):
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, np.array([16384, -32768], "<i2").tobytes(), b"")
    monkeypatch.setattr(S, "ffmpeg_library", lambda: SimpleNamespace(get_ffmpeg_exe=lambda: "the-ffmpeg"))
    monkeypatch.setattr(S.subprocess, "run", run)
    path = _file(tmp_path)
    assert S.read_sound(path, _facts(**BY_FFMPEG), 16000).tolist() == [0.5, -1.0]
    (command,) = seen
    assert command[0] == "the-ffmpeg" and command[-len(FFMPEG_ARGS):] == FFMPEG_ARGS and str(path) in command
    with pytest.raises(ContractRefusal, match="ask for 16000 samples per second and the model reads 24000"):
        S.read_sound(path, _facts(**BY_FFMPEG), 24000)


def test_ffmpeg_opens_a_file_and_nothing_a_name_or_a_list_points_to(tmp_path, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    monkeypatch.chdir(tmp_path)
    _file(tmp_path, SOUND, 16000, name="concat:s.wav")
    assert len(S.read_sound("concat:s.wav", _facts(**BY_FFMPEG), 16000)) == 28700
    command = []
    monkeypatch.setattr(S.subprocess, "run", lambda c, **kw: command.extend(c) or subprocess.CompletedProcess(c, 0, b"\0\0", b""))
    S.read_sound("concat:s.wav", _facts(**BY_FFMPEG), 16000)
    assert command[command.index("-protocol_whitelist") + 1] == "file" and command.index("-protocol_whitelist") < command.index("-i")


def test_a_file_ffmpeg_does_not_read_is_refused_with_its_words(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    (tmp_path / "s.wav").write_bytes(b"not a sound")
    with pytest.raises(RuntimeError, match="ffmpeg does not read .*s.wav"):
        S.read_sound(tmp_path / "s.wav", _facts(**BY_FFMPEG), 16000)


def test_a_block_of_an_odd_size_before_the_samples_is_passed_over():
    fmt = b"fmt " + (16).to_bytes(4, "little") + b"\1\0\1\0" + (8000).to_bytes(4, "little") + bytes(8)
    raw = b"RIFF\xff\xff\xff\xffWAVE" + fmt + b"LIST\3\0\0\0abc\0" + b"data\xff\xff\xff\xff" + np.array([8192, -16384], "<i2").tobytes()
    samples, rate = S._wav16(raw, "s")
    assert rate == 8000 and samples.tolist() == [[0.25], [-0.5]]


def test_a_file_the_reader_does_not_open_goes_to_ffmpeg_only_when_the_container_says_so(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    path = tmp_path / "s.m4a"
    done = subprocess.run([S.ffmpeg_library().get_ffmpeg_exe(), "-y", "-i", str(_file(tmp_path)), "-c:a", "aac", str(path)], capture_output=True)
    assert done.returncode == 0, done.stderr[-300:]
    got = S.read_sound(path, _facts(channels="first", other_formats="ffmpeg"), 22050)
    assert abs(len(got) - 28700) < 3000 and 0.4 < np.abs(got).max() < 0.8
    with pytest.raises(RuntimeError, match="is not a sound file this model's creator opens"):
        S.read_sound(path, _facts(), 22050)


@pytest.mark.parametrize("facts", [dict(other_formats="ffmpeg"), BY_FFMPEG])
def test_the_sound_of_a_video_is_refused_by_name(facts, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    path = tmp_path / "v.mp4"
    done = subprocess.run([S.ffmpeg_library().get_ffmpeg_exe(), "-y", "-f", "lavfi", "-i", "testsrc=d=0.4:s=64x64", "-i", str(_file(tmp_path)), "-shortest",
                           str(path)], capture_output=True)
    assert done.returncode == 0, done.stderr[-300:]
    with pytest.raises(RuntimeError, match="is a video"):
        S.read_sound(path, _facts(**facts), 16000)


@pytest.mark.parametrize("address", ["http://a.b/c.wav", "https://a.b/c.wav", "s3://a/c.wav"])
def test_a_web_address_is_refused_by_name(address):
    with pytest.raises(RuntimeError, match="is a web address"):
        S.read_sound(address, _facts(), 16000)


def test_an_absent_file_and_a_sound_without_a_sample_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        S.read_sound(tmp_path / "none.wav", _facts(), 16000)
    with pytest.raises(RuntimeError, match="holds no sample"):
        S.read_sound(_file(tmp_path, SOUND[:0]), _facts(), 22050)


@pytest.mark.parametrize("key", list(loading()))
def test_a_missing_fact_is_refused_by_name(key):
    with pytest.raises(ContractRefusal, match=f"sound_loading has no '{key}'"):
        S.sound_loading({"sound_loading": {k: v for k, v in loading().items() if k != key}}, "the container")


@pytest.mark.parametrize("how, key", [(how, key) for how in (SOXR, RESAMPY, sinc()) for key in how])
def test_a_missing_fact_of_a_resampler_is_refused_by_name(how, key):
    with pytest.raises(ContractRefusal, match=f"resampler has no '{key}'"):
        _facts(resampler={k: v for k, v in how.items() if k != key})


@pytest.mark.parametrize("wrong", [
    dict(reader="librosa"), dict(channels="last"), dict(other_formats="gstreamer"), dict(resampler={"tool": "scipy"}),
    dict(resampler={**SOXR, "quality": "VHQ"}), dict(resampler={**sinc(), "length": "ceil"}),
    dict(reader="ffmpeg"), dict(ffmpeg_args=FFMPEG_ARGS), dict(resampler={"tool": "ffmpeg"}),
    {**BY_FFMPEG, "ffmpeg_args": ["-ar", "16000", "-"]}, {**BY_FFMPEG, "ffmpeg_args": ["-f", "s16le", "-"]}])
def test_facts_the_engine_does_not_compute_or_that_disagree_are_refused(wrong):
    with pytest.raises(ContractRefusal):
        _facts(**wrong)


def test_sixteen_bits_are_what_a_file_keeps(tmp_path):
    draws = np.random.default_rng(0).uniform(-1.1, 1.1, 50000).astype(np.float32)
    for wave in (draws, draws * 1e-4, np.array([1, -1, 0, -1e-12, 0.5 - 1e-7], np.float32)):
        path = _file(tmp_path, wave, 16000, subtype="PCM_16")
        assert np.array_equal(S.through_pcm16(wave), sf.read(str(path), dtype="float32")[0])


def test_the_kaldi_filterbank_is_one_in_both_branches(monkeypatch):
    pytest.importorskip("torchaudio")
    banks = []
    for branch in ("pytorch", "triton"):
        monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
        fbank, = branch_door.names("sound_tools", "", "kaldi_fbank")
        banks.append(fbank(voice_sound(16000, 1.5), sample_rate=16000, mel_bins=80, frame_length_ms=25.0, frame_shift_ms=10.0,
                           low_freq=20.0, high_freq=0.0, preemphasis=0.97, window="povey", snip_edges=True, remove_dc_offset=True))
    assert banks[0].shape == (148, 80) and np.abs(banks[0] - banks[1])[60:90].max() < 5e-2
