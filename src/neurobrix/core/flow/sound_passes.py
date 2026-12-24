"""What the component that reads a sound is handed, and how many vectors its chain must give back, for the three towers
that read Whisper's log-mel, both branches: host arrays by the input names of the towers' graphs. The settings of the
sound are the container's `audio` block, those of the towers its `lm_config` (contract 2.5, 2.7.2)."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Sequence

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.flow.conversation import SaidIn
from neurobrix.core.flow.placed_prompt import ORDER_WHERE, places_patches_and_sounds
from neurobrix.core.module.audio.vlm_sound import Mel, named, sound_facts, whisper_mels

log = logging.getLogger(__name__)

LM_CONFIG = "runtime/defaults.json lm_config"


class SoundPass(NamedTuple):
    """One run of the sound's component: its `inputs`, the vectors `made` that come out of its chain, and the `count` of
    the first of them that are the sound's own."""
    inputs: Dict[str, np.ndarray]
    made: int
    count: int


class HeardSounds(NamedTuple):
    """The runs of the component that hears for all the sounds of a request, and how many vectors each sound takes: the
    own vectors of the runs, end to end, are those of the sounds in order."""
    passes: List[SoundPass]
    counts: List[int]


#: the runs for the sounds of a request (each its path, or its samples at the model's rate) and a flow's context
SoundReader = Callable[[Any, Sequence[Any]], HeardSounds]


def _tower_count(ctx, key: str, kind: Any = int):
    value = read_fact(read_fact(ctx.pkg.defaults, "lm_config", where="runtime/defaults.json", kind=dict), key,
                      where=LM_CONFIG, kind=kind)
    if value <= 0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {LM_CONFIG} '{key}' = {value}; it is a count.")
    return value


def _heard(ctx, sounds: Sequence[Any], run: Callable[[Mel], SoundPass]) -> HeardSounds:
    """`run` of each mel of `sounds`, without those that give no vector (the last window of a sound may be too short for
    one); a sound of none is a refusal. Sounds their creator joins take the places each takes by itself; where what the
    joined sound gives is another number, which his program stops at, they are not joined (his own other setting)."""
    cache_path = ctx.pkg.cache_path
    made = [[run(mel) for mel in of_one] for of_one in whisper_mels(cache_path, sounds)]
    if len(made) == len(sounds):
        counts = [sum(one.count for one in of_one) for of_one in made]
    else:
        apart = [[run(mel) for mel in of_one] for of_one in whisper_mels(cache_path, [
            sound.by_itself() if isinstance(sound, SaidIn) else sound for sound in sounds])]
        counts = [sum(one.count for one in of_one) for of_one in apart]
        if sum(counts) != sum(one.count for of_one in made for one in of_one):
            log.info("the sounds of a message, end to end, give another number of vectors than its places: heard one by one")
            made = apart
    for sound, count in zip(sounds, counts):
        if not count and getattr(sound, "span", None) is None:       # a video may outlast its sound: nothing is heard then
            raise RuntimeError(f"ZERO FALLBACK: {named(sound)} is too short for this model: its tower gives no vector.")
    return HeardSounds([one for of_one in made for one in of_one if one.count], counts)


def windowed_stem_pass(ctx, sounds: Sequence[Any]) -> HeardSounds:
    """A tower that runs its three stride-2 convolutions over windows of `2 * audio_n_window` frames, and is told the
    length of the sound and of what comes out."""
    window = 2 * _tower_count(ctx, "audio_n_window")
    after = lambda n: (((n + 1) // 2 + 1) // 2 + 1) // 2

    def run(mel: Mel) -> SoundPass:
        whole, rest = divmod(mel.real, window)
        count = whole * after(window) + after(rest)
        return SoundPass({"input_features": mel.frames, "feature_lens": np.array([mel.real], dtype=np.int64),
                          "aftercnn_lens": np.array([count], dtype=np.int64)}, count, count)
    return _heard(ctx, sounds, run)


def strided_projection_pass(ctx, sounds: Sequence[Any]) -> HeardSounds:
    """A tower that reads [1, frames, mels] through one stride-2 convolution, before a strided projection."""
    kernel, stride = _tower_count(ctx, "audio_ds_kernel_size"), _tower_count(ctx, "audio_ds_stride")
    after = lambda frames: ((frames - 1) // 2 + 1 - kernel + 2 * (kernel // 2)) // stride + 1
    return _heard(ctx, sounds, lambda mel: SoundPass({"x": np.ascontiguousarray(mel.frames.T[None])},
                                                     after(mel.frames.shape[1]), after(mel.real)))


def chunked_attention_passes(ctx, sounds: Sequence[Any]) -> HeardSounds:
    """A tower whose positions see the chunks before theirs and their own (`audio_chunk_length` seconds), a pass a
    window of the sound, before a projection that averages `audio_pool_step` positions into one vector. A window
    completed with silence hides the positions past its own frames' number, as its creator counts them: one position is
    two frames, so some of the silence is seen."""
    facts = sound_facts(ctx.pkg.cache_path, ("whisper_mel",))
    chunk = int(float(_tower_count(ctx, "audio_chunk_length", float))
                * ((facts["sample_rate"] // facts["hop_length"]) // 2))
    pool = _tower_count(ctx, "audio_pool_step")
    after = lambda frames: ((frames - 1) // 2 + 1 - pool) // pool + 1

    def run(mel: Mel) -> SoundPass:
        stem = (mel.frames.shape[1] - 1) // 2 + 1
        at = np.arange(stem)
        seen = (at[None, :] < (at[:, None] // chunk + 1) * chunk) & (at < mel.real)
        mask = np.where(seen, np.float32(0), np.float32(-np.inf)).reshape(1, 1, stem, stem)
        return SoundPass({"input_features": mel.frames[None], "attention_mask": mask}, after(mel.frames.shape[1]), after(mel.real))
    return _heard(ctx, sounds, run)


#: How a language model of a `vlm` flow receives the vectors of what it sees and hears. STAGED and MASKED: its graph puts
#: them in its context itself; POSED: they stand at places of a context it is handed, its images patches at stated
#: positions; WHOLE: at places of a context it is handed whole.
STAGED, MASKED, POSED, WHOLE = "staged", "masked", "posed", "whole"
#: the reader of a sound for each form whose tower reads Whisper's log-mel
READERS: Dict[str, SoundReader] = {STAGED: chunked_attention_passes, MASKED: strided_projection_pass,
                                   WHOLE: windowed_stem_pass}


def form_of(vlm: Mapping[str, Any], language_model: str, tensors: Callable[[str], Mapping[str, Any]], cache_path) -> str:
    """The form of a container's `flow.vlm`, read off the inputs its graphs declare (`tensors`, of a component by name)."""
    if "input::all_pixel_values" in tensors(read_fact(vlm, "vision_component", where=ORDER_WHERE, kind=str)):
        return STAGED
    if "input::image_pos_masks" in tensors(language_model):
        return MASKED
    return POSED if places_patches_and_sounds(cache_path) else WHOLE
