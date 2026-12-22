"""An audio front end is its container's (contract 2.5; red line 23).

The whisper mel of both branches read `n_fft` 400, `hop_length` 160, a rate of 16000, 80 mels and a 30 s window when
the container's preprocessor_config.json named none of them; the Granite conformer front end carried 16000, 512, 400,
160, 80 mels and a stack of 2 in the code, and its container's file was empty, so every value came from the engine;
the raw waveform loaded at 16000; and the extractor was chosen, and its mel count overridden, from the shape of the
first stage's graph input. Now the container's `type` names the front end, every fact that type needs is read at its
contract type, and a missing, mistyped or impossible fact is refused by name; the graph's shape only fits the time
axis. A vlm's audio block gives its whisper mel the same way and keeps the clip's own length.
Mutations (each seen red): a default put back in the whisper facts, the n_samples identity dropped, the zero guard
dropped, the type read with a fallback word, the vlm mel cut to a window.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.audio import mel_dsp

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"

WHISPER = {"type": "whisper_mel", "sample_rate": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 80,
           "chunk_length": 2, "n_samples": 32000}
CONFORMER = {"type": "conformer_mel", "sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160,
             "n_mels": 80, "frame_stack": 2}
RAW = {"type": "raw_waveform", "sample_rate": 16000}
FRONT_ENDS = {"whisper_mel": WHISPER, "conformer_mel": CONFORMER, "raw_waveform": RAW}


def _container(tmp_path, cfg):
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(cfg))
    return tmp_path


def _clip(tmp_path, seconds, rate=16000):
    sf = pytest.importorskip("soundfile")
    t = np.arange(int(seconds * rate)) / rate
    wav = tmp_path / "clip.wav"
    sf.write(str(wav), (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate)
    return str(wav)


@pytest.mark.parametrize("kind", sorted(FRONT_ENDS))
def test_a_front_end_reads_every_fact_from_its_container(tmp_path, kind):
    front = mel_dsp.audio_front_end(_container(tmp_path, FRONT_ENDS[kind]))
    assert front == FRONT_ENDS[kind]


@pytest.mark.parametrize("kind,key", [(k, key) for k, cfg in sorted(FRONT_ENDS.items()) for key in cfg])
def test_a_missing_fact_is_refused_by_name(tmp_path, kind, key):
    cfg = {k: v for k, v in FRONT_ENDS[kind].items() if k != key}
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        mel_dsp.audio_front_end(_container(tmp_path, cfg))


def test_a_creator_file_under_its_own_names_is_refused(tmp_path):
    """The whisper extractor's own file (sampling_rate, feature_size, no type) is not the contract's."""
    vendor = {"chunk_length": 30, "feature_size": 128, "hop_length": 160, "n_fft": 400, "n_samples": 480000,
              "sampling_rate": 16000}
    with pytest.raises(ContractRefusal, match="has no 'type'"):
        mel_dsp.audio_front_end(_container(tmp_path, vendor))
    with pytest.raises(ContractRefusal, match="has no 'sample_rate'"):
        mel_dsp.audio_front_end(_container(tmp_path, {**vendor, "type": "whisper_mel"}))


def test_an_absent_file_and_a_word_outside_the_set_are_refused(tmp_path):
    with pytest.raises(ContractRefusal, match="preprocessor_config.json is absent"):
        mel_dsp.audio_front_end(tmp_path)
    with pytest.raises(ContractRefusal, match="outside its closed set"):
        mel_dsp.audio_front_end(_container(tmp_path, {**WHISPER, "type": "mel_spectrogram"}))


@pytest.mark.parametrize("bad", [0, -160, True, 160.0])
def test_a_fact_that_is_no_positive_count_is_refused(tmp_path, bad):
    with pytest.raises(ContractRefusal, match="'hop_length'"):
        mel_dsp.audio_front_end(_container(tmp_path, {**WHISPER, "hop_length": bad}))


def test_a_whisper_window_is_its_chunk_at_its_rate(tmp_path):
    with pytest.raises(ContractRefusal, match="'n_samples' = 480000 is not chunk_length x sample_rate"):
        mel_dsp.audio_front_end(_container(tmp_path, {**WHISPER, "n_samples": 480000}))


@pytest.mark.parametrize("n_mels", [80, 128])
def test_the_whisper_mel_is_cut_by_its_container_s_facts(tmp_path, n_mels):
    front = mel_dsp.audio_front_end(_container(tmp_path, {**WHISPER, "n_mels": n_mels}))
    feats, valid = mel_dsp.extract_features_np(front, _clip(tmp_path, 3.3), (None, 999, None))
    assert feats.shape == (1, n_mels, WHISPER["n_samples"] // WHISPER["hop_length"]), \
        "the mel count is the container's, the graph's shape is not read"
    assert mel_dsp.time_extent(feats.shape, "whisper_mel") == valid == 200


def test_the_conformer_stacks_by_its_container_s_facts(tmp_path):
    wav = _clip(tmp_path, 1.0)
    two, two_valid = mel_dsp.extract_features_np(mel_dsp.audio_front_end(_container(tmp_path, CONFORMER)), wav)
    three, _ = mel_dsp.extract_features_np(
        mel_dsp.audio_front_end(_container(tmp_path, {**CONFORMER, "frame_stack": 3, "n_mels": 64})), wav)
    frames = 16000 // 160 + 1
    assert two.shape == (1, frames // 2, 2 * 80)
    assert three.shape == (1, frames // 3, 3 * 64)
    assert mel_dsp.time_extent(two.shape, "conformer_mel") == two_valid == frames // 2


def test_the_type_is_never_read_off_the_graph():
    assert not hasattr(mel_dsp, "resolve_preprocessing")


def test_a_vlm_audio_block_gives_its_mel_over_the_whole_clip(tmp_path):
    block = {"type": "whisper_mel", "sample_rate": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 128}
    for seconds in (3.0, 41.0):
        mel = mel_dsp.vlm_audio_mel(_clip(tmp_path, seconds), block, "vlm block")
        assert mel.shape == (128, int(seconds * 16000) // 160), "the clip keeps its own length, no 30 s window"
    with pytest.raises(ContractRefusal, match="vlm block has no 'n_mels'"):
        mel_dsp.vlm_audio_mel(_clip(tmp_path, 1.0), {k: v for k, v in block.items() if k != "n_mels"}, "vlm block")
    with pytest.raises(ContractRefusal, match="vlm block has no 'type'"):
        mel_dsp.vlm_audio_mel(_clip(tmp_path, 1.0), {k: v for k, v in block.items() if k != "type"}, "vlm block")


#: what the front ends used to carry or read; none may come back
_LITERALS = [r"\b(16000|22050|24000|44100|48000)\b", r"\bfeature_size\b", r"\bsampling_rate\b",
             r"\bresolve_preprocessing\b", r"\bn_mels_override\b"]


@pytest.mark.parametrize("pattern", _LITERALS)
def test_no_engine_file_carries_an_audio_front_end_default(pattern):
    hits = [f"{p.relative_to(SRC)}:{i}" for p in SRC.rglob("*.py")
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if re.search(pattern, line)]
    assert not hits, hits
