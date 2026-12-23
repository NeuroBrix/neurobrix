"""What the towers that read Whisper's log-mel are handed, and how many vectors come out of each pass (core/flow/
sound_passes.py), against the creators' own formulas (transformers `_get_feat_extract_output_lengths` of Qwen3-Omni,
Ming-Lite-Omni 1.5's `encoder_feats_lengths`, MiniCPM-o 4.5's `_get_feat_extract_output_lengths` and
`subsequent_chunk_mask`)."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import sound_passes as brick
from tests.unit.vlm_container import front_end

READERS = {
    "qwen3_omni": (brick.windowed_stem_pass, {"audio_n_window": 50}),
    "ming": (brick.strided_projection_pass, {"audio_ds_kernel_size": 3, "audio_ds_stride": 2}),
    "minicpm": (brick.chunked_attention_passes, {"audio_chunk_length": 1.0, "audio_pool_step": 5}),
}


def _heard(root, creator, samples, **settings):
    """The passes that hear a clip of `samples` samples, for a container of `creator` whose lm_config holds `settings` too."""
    front_end(root, creator)
    read, config = READERS[creator]
    config = {k: v for k, v in {**config, **settings}.items() if v is not ...}
    ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path=str(root), defaults={"lm_config": config}))
    path = root / "clip.wav"
    pytest.importorskip("soundfile").write(path, np.sin(np.arange(samples) / 9).astype(np.float32), 16000)
    heard = read(ctx, [str(path)])
    assert heard.counts == [sum(one.count for one in heard.passes)]
    return heard.passes


@pytest.mark.parametrize("samples,frames,count", [(3340, 20, 3), (48000, 300, 39), (700000, 4375, 569), (16160, 101, 14)])
def test_a_stem_run_over_windows_is_told_what_goes_in_and_comes_out(samples, frames, count, tmp_path):
    (one,) = _heard(tmp_path, "qwen3_omni", samples)
    assert one.count == count and one.inputs["input_features"].shape == (128, frames)
    assert one.inputs["feature_lens"].tolist() == [frames] and one.inputs["aftercnn_lens"].tolist() == [count]
    assert {v.dtype for k, v in one.inputs.items() if k != "input_features"} == {np.dtype(np.int64)}


@pytest.mark.parametrize("samples,frames,count", [(3340, 20, 5), (48000, 300, 75), (700000, 4375, 1094), (3520, 22, 6)])
def test_a_tower_before_a_strided_projection_reads_frames_then_mels(samples, frames, count, tmp_path):
    (one,) = _heard(tmp_path, "ming", samples)
    assert one.count == count and set(one.inputs) == {"x"} and one.inputs["x"].shape == (1, frames, 128)


@pytest.mark.parametrize("samples,windows", [(3340, [(21, 2)]), (48000, [(300, 30)]), (700000, [(3000, 300), (1375, 137)]),
                                             (480160, [(3000, 300)])])
def test_a_tower_that_sees_chunks_runs_once_a_window(samples, windows, tmp_path):
    """A last window too short for a vector is not run; each position sees the 50 of its second and those before."""
    passes = _heard(tmp_path, "minicpm", samples)
    longest = windows[0][0]
    assert [(one.inputs["input_features"].shape, one.count) for one in passes] == [((1, 80, longest), n) for _, n in windows]
    for one, (frames, _) in zip(passes, windows):
        assert not one.inputs["input_features"][0, :, frames:].any() and one.made == ((longest - 1) // 2 + 1 - 5) // 5 + 1
        mask, stem = one.inputs["attention_mask"], (longest - 1) // 2 + 1
        assert mask.shape == (1, 1, stem, stem) and mask.dtype == np.float32
        for row in (0, stem // 2, stem - 1):
            seen = min((row // 50 + 1) * 50, stem, frames)
            assert (mask[0, 0, row, :seen] == 0).all() and np.isneginf(mask[0, 0, row, seen:]).all()


def test_the_chunk_of_a_tower_is_the_containers(tmp_path):
    (one,) = _heard(tmp_path, "minicpm", 48000, audio_chunk_length=0.5)
    assert np.isfinite(one.inputs["attention_mask"][0, 0, 0]).sum() == 25


@pytest.mark.parametrize("creator,samples", [("minicpm", 1000), ("qwen3_omni", 100)])
def test_a_sound_too_short_for_a_vector_is_refused(creator, samples, tmp_path):
    with pytest.raises(RuntimeError, match="too short"):
        _heard(tmp_path, creator, samples)


@pytest.mark.parametrize("creator,key", [(c, k) for c, (_, config) in READERS.items() for k in config])
def test_a_setting_of_a_tower_the_container_does_not_give_is_refused(creator, key, tmp_path):
    with pytest.raises(ContractRefusal, match=f"'{key}'"):
        _heard(tmp_path, creator, 48000, **{key: ...})
    with pytest.raises(ContractRefusal, match=f"'{key}' = 0"):
        _heard(tmp_path, creator, 48000, **{key: 0.0 if key == "audio_chunk_length" else 0})
