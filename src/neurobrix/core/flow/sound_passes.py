"""What the component that reads a sound is handed, and how many vectors its chain must give back, for the three towers
that read Whisper's log-mel, both branches: host arrays by the input names of the towers' graphs. The settings of the
sound are the container's `audio` block, those of the towers its `lm_config` (contract 2.5, 2.7.2)."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, NamedTuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.module.audio.vlm_sound import one_window, sound_facts, whisper_windows

LM_CONFIG = "runtime/defaults.json lm_config"


class SoundPass(NamedTuple):
    """One run of the sound's component: its `inputs`, and the `count` of vectors that come out of its chain."""
    inputs: Dict[str, np.ndarray]
    count: int


#: the passes of the sound at a path, for the container of a flow's context
SoundReader = Callable[[Any, str], List[SoundPass]]


def _tower_count(ctx, key: str, kind: Any = int):
    value = read_fact(read_fact(ctx.pkg.defaults, "lm_config", where="runtime/defaults.json", kind=dict), key,
                      where=LM_CONFIG, kind=kind)
    if value <= 0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {LM_CONFIG} '{key}' = {value}; it is a count.")
    return value


def _heard(passes: List[SoundPass], audio_path: str) -> List[SoundPass]:
    """The passes that give a vector (the last window of a sound may be too short for one); none is a refusal."""
    heard = [one for one in passes if one.count > 0]
    if not heard:
        raise RuntimeError(f"ZERO FALLBACK: {audio_path} is too short for this model: its tower gives no vector.")
    return heard


def windowed_stem_pass(ctx, audio_path: str) -> List[SoundPass]:
    """A tower that runs its three stride-2 convolutions over windows of `2 * audio_n_window` frames, and is told the
    length of the sound and of what comes out."""
    mel = one_window(ctx.pkg.cache_path, audio_path)
    frames, window = int(mel.shape[1]), 2 * _tower_count(ctx, "audio_n_window")
    after = lambda n: (((n + 1) // 2 + 1) // 2 + 1) // 2
    whole, rest = divmod(frames, window)
    count = whole * after(window) + after(rest)
    return _heard([SoundPass({"input_features": mel, "feature_lens": np.array([frames], dtype=np.int64),
                              "aftercnn_lens": np.array([count], dtype=np.int64)}, count)], audio_path)


def strided_projection_pass(ctx, audio_path: str) -> List[SoundPass]:
    """A tower that reads [1, frames, mels] through one stride-2 convolution, before a strided projection."""
    mel = one_window(ctx.pkg.cache_path, audio_path)
    frames, kernel = int(mel.shape[1]), _tower_count(ctx, "audio_ds_kernel_size")
    stem = (frames - 1) // 2 + 1
    count = (stem - kernel + 2 * (kernel // 2)) // _tower_count(ctx, "audio_ds_stride") + 1
    return _heard([SoundPass({"x": np.ascontiguousarray(mel.T[None])}, count)], audio_path)


def chunked_attention_passes(ctx, audio_path: str) -> List[SoundPass]:
    """A tower whose positions see the chunks before theirs and their own (`audio_chunk_length` seconds), a pass a
    window of the sound, before a projection that averages `audio_pool_step` positions into one vector."""
    facts = sound_facts(ctx.pkg.cache_path, ("whisper_mel",))
    chunk = int(float(_tower_count(ctx, "audio_chunk_length", float))
                * ((facts["sample_rate"] // facts["hop_length"]) // 2))
    pool, passes = _tower_count(ctx, "audio_pool_step"), []
    for mel in whisper_windows(ctx.pkg.cache_path, audio_path):
        stem = (int(mel.shape[1]) - 1) // 2 + 1
        at = np.arange(stem)
        seen = at[None, :] < (at[:, None] // chunk + 1) * chunk
        mask = np.where(seen, np.float32(0), np.float32(-np.inf)).reshape(1, 1, stem, stem)
        passes.append(SoundPass({"input_features": mel[None], "attention_mask": mask}, (stem - pool) // pool + 1))
    return _heard(passes, audio_path)
