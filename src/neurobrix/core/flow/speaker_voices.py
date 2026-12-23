"""Who speaks in the text of a next-token diffusion, and in which voices (contract 2.6 `flow.next_token_diffusion`, 2.7.5
`tts_*`, amendment 47): the lines of the script, the voice of each speaker, and the prompt that holds both. Pure Python and
numpy, for both branches, their plan and the census.

  1. `script_lines` cuts the text: a line `Speaker N: ...` opens a speaker's turn, the lines after it belong to it; a text
     without any is one speaker's, line by line. Numbers that all start at one count from zero, as the creator writes them.
  2. `voices_of` gives each speaker a sound: the Nth given with the request (`--reference-audio`, then `--speaker`), else the
     container's own voice. `--no-voice`: none, the model finds its voice alone.
  3. `spoken_script` writes the prompt, with the places the voices' rows take in it.

The creator: vibevoice-community/VibeVoice@d5895e76, demo/inference_from_file.py and processor/vibevoice_processor.py."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_count, read_fact, read_member

log = logging.getLogger(__name__)

DEFAULTS = "runtime/defaults.json"
FLOW = "topology.json flow.next_token_diffusion"
PROCESSOR = "modules/processor/preprocessor_config.json"
_TURN = re.compile(r"Speaker\s+(\d+)\s*:\s*(.*)", re.IGNORECASE)


class Line(NamedTuple):
    speaker: int
    text: str


class SpokenScript(NamedTuple):
    """The prompt's ids; the voices, one row each, filled up with silence to the longest ([voices, 1, samples], None when
    there is none); the rows each voice gives the prompt, and where they stand in it, voice after voice."""
    ids: List[int]
    sounds: Optional[np.ndarray]
    frames: Tuple[int, ...]
    places: List[int]


def script_lines(prompt: str, replacements=()) -> List[Line]:
    """The turns of `prompt`, after the `replacements` ([before, after] pairs) its creator makes in it."""
    for before, after in replacements:
        prompt = prompt.replace(before, after)
    turns: List[List[Any]] = []
    opened = False
    for written in filter(None, map(str.strip, prompt.split("\n"))):
        turn = _TURN.fullmatch(written)
        if turn:
            turns.append([int(turn.group(1)), turn.group(2).strip()])
            opened = True
        elif opened:
            turns[-1][1] = f"{turns[-1][1]} {written}".strip()
        else:
            turns.append([1, written])
    turns = [turn for turn in turns if turn[1]]
    if not turns:
        raise RuntimeError("ZERO FALLBACK: the prompt gives nobody a word to say.")
    first = 1 if min(speaker for speaker, _ in turns) > 0 else 0
    return [Line(speaker - first, text) for speaker, text in turns]


def several(value: Any) -> List[str]:
    """What a repeatable option was given, as a list: nothing, one value, or several."""
    return [] if value in (None, "") else [str(v) for v in value] if isinstance(value, (list, tuple)) else [str(value)]


def _asked(request: Mapping[str, Any], name: str) -> Any:
    return request.get(f"global.{name}")


def _known_voice(name: str, named: List[str]) -> str:
    """The container's voice `name` stands for, as its creator finds it: its whole name, else the first whose name holds
    `name` or is held by it, whatever the case, else the first of all, said."""
    if name in named:
        return name
    found = next((voice for voice in named if name.lower() in voice.lower() or voice.lower() in name.lower()), None)
    if found is None:
        log.info(f"no voice of this model is called {name!r} ({', '.join(named)}): {named[0]} speaks in its place")
    return found or named[0]


def _levelled(sound: np.ndarray, member: Mapping[str, Any]) -> np.ndarray:
    """`sound` at the level its creator brings every voice to, then under one where a sample goes past it."""
    if not read_fact(member, "db_normalize", where=PROCESSOR, kind=bool):
        return sound
    target, eps = (read_fact(member, key, where=PROCESSOR, kind=float) for key in ("target_dB_FS", "db_normalize_eps"))
    sound = sound * (10 ** (target / 20) / (np.sqrt(np.mean(sound ** 2)) + eps))
    peak = np.max(np.abs(sound))
    return sound / (peak + eps if peak > 1.0 else 1.0)


def _provided(cache_path, prefix: str, voice: str) -> np.ndarray:
    from neurobrix.core.flow.speech_cfm import speech_constant
    return speech_constant(cache_path, f"{prefix}.{voice}.sound", "I16", 1).astype(np.float32) / np.float32(32768.0)


def voices_of(topology: Mapping[str, Any], cache_path, defaults: Mapping[str, Any], request: Mapping[str, Any],
              speakers: List[int]) -> List[Tuple[int, np.ndarray]]:
    """[(speaker, its sound at the model's rate and level)] for `speakers`, in their order; empty when the request asks for
    no voice. The Nth sound or name of the request is the voice of speaker N, counted from the first the creator counts."""
    from neurobrix.core.module.audio.sound_loading import read_sound, sound_loading
    if _asked(request, "no_voice"):
        return []
    block = read_fact(read_fact(topology, "flow", where="topology.json", kind=dict), "next_token_diffusion",
                      where="topology.json flow", kind=dict)
    prefix = read_fact(block, "voice_constants", where=FLOW, kind=str)
    named = read_fact(defaults, "voices", where=DEFAULTS, kind=list)
    member = read_member(Path(cache_path) / PROCESSOR)
    rate = read_count(member, "sample_rate", PROCESSOR)
    readers: List[Callable[[], np.ndarray]] = [
        lambda path=path: read_sound(path, sound_loading(member, PROCESSOR), rate)
        for path in several(_asked(request, "reference_audio"))]
    readers += [lambda voice=_known_voice(name, named): _provided(cache_path, prefix, voice)
                for name in several(_asked(request, "speaker"))]
    if unheard := [n + 1 for n in range(len(readers)) if n not in speakers]:
        log.info(f"voice {', '.join(map(str, unheard))} of the request: no speaker of the text has that number, ignored")
    own = read_fact(defaults, "voice", where=DEFAULTS, kind=str)
    if readers and (without := [n + 1 for n in speakers if n >= len(readers)]):
        log.info(f"no voice is given for speaker {', '.join(map(str, without))}: {own} speaks for each")
    return [(speaker, _levelled(readers[speaker]() if speaker < len(readers) else _provided(cache_path, prefix, own), member))
            for speaker in speakers]


def frames_of(sounds: List[np.ndarray], cache_path) -> Tuple[int, ...]:
    """The rows of the prompt each of `sounds` takes: one for as many samples as its creator says, the last one partly full."""
    each = read_count(read_member(Path(cache_path) / PROCESSOR), "speech_tok_compress_ratio", PROCESSOR)
    return tuple(-(-len(sound) // each) for sound in sounds)


def asked_lines(defaults: Mapping[str, Any], request: Mapping[str, Any]) -> List[Line]:
    return script_lines(str(_asked(request, "prompt")), read_fact(defaults, "text_replacements", where=DEFAULTS, kind=list))


def voices_shape(topology: Mapping[str, Any], cache_path, request: Mapping[str, Any]) -> Tuple[int, int, int]:
    """(voices, samples of the longest, rows of the longest) the encoder of the voices is handed at `request`; a plan made
    before any request counts one speaker in the container's own voice."""
    from neurobrix.core.runtime.heard_sounds import container_defaults
    defaults = container_defaults(cache_path)
    speakers = sorted({line.speaker for line in asked_lines(defaults, request)}) if _asked(request, "prompt") else [0]
    sounds = [sound for _, sound in voices_of(topology, cache_path, defaults, request, speakers)]
    return len(sounds), max(map(len, sounds), default=0), max(frames_of(sounds, cache_path), default=0)


def spoken_script(tok, topology: Mapping[str, Any], cache_path, defaults: Mapping[str, Any],
                  request: Mapping[str, Any]) -> SpokenScript:
    """The context the language model reads for `request`: the system prompt WITH the tokenizer's special tokens; the voices,
    each between a speech start and a speech end; the lines; the speech start the answer goes on from. Every text is the
    container's, each piece is tokenized alone, as the creator's processor does."""
    from neurobrix.core.flow.audio_utils import speech_diffusion_ids
    from neurobrix.core.flow.shared_steps import encode_nopad
    text = {key: read_fact(defaults, key, where=DEFAULTS, kind=str) for key in (
        "tts_system_prompt", "tts_voice_header", "tts_voice_line", "tts_text_header", "tts_speaker_line", "tts_speech_header")}
    for key, place in (("tts_voice_line", "{voice}"), ("tts_speaker_line", "{text}")):
        if place not in text[key]:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {DEFAULTS} '{key}' = {text[key]!r} has no {place} place.")
    start, end, row = speech_diffusion_ids(defaults, DEFAULTS)

    def said(piece: str, special: bool = False) -> List[int]:
        return [int(x) for x in encode_nopad(tok, piece, add_special=special)]
    lines = asked_lines(defaults, request)
    voices = voices_of(topology, cache_path, defaults, request, sorted({line.speaker for line in lines}))
    sounds = [sound for _, sound in voices]
    frames = frames_of(sounds, cache_path)
    ids, places = said(text["tts_system_prompt"], True), []
    if voices:
        ids += said(text["tts_voice_header"])
        before, after = text["tts_voice_line"].split("{voice}")
        for (speaker, _), count in zip(voices, frames):
            ids += [*said(before.replace("{speaker}", str(speaker))), start]
            places += range(len(ids), len(ids) + count)
            ids += [*[row] * count, end, *said(after)]
    ids += said(text["tts_text_header"])
    for line in lines:
        ids += said(text["tts_speaker_line"].replace("{speaker}", str(line.speaker)).replace("{text}", line.text))
    ids += [*said(text["tts_speech_header"]), start]
    return SpokenScript(ids, _side_by_side(sounds), frames, places)


def _side_by_side(sounds: List[np.ndarray]) -> Optional[np.ndarray]:
    if not sounds:
        return None
    out = np.zeros((len(sounds), 1, max(map(len, sounds))), np.float32)
    for row, sound in zip(out, sounds):
        row[0, :len(sound)] = sound
    return out


def voice_draws(topology: Mapping[str, Any], cache_path, encoder: str) -> Tuple[str, float]:
    """(the dtype the creator draws the voices' noise in, that of its `encoder`; how far a voice's latents are drawn from
    their mean, times one normal a voice)."""
    from neurobrix.core.dtype.creator import creator_dtype
    drawn_in = creator_dtype(read_member(Path(cache_path) / "components" / encoder / "profile.json"), encoder)
    return drawn_in, read_fact(topology["flow"]["next_token_diffusion"], "voice_noise_scale", where=FLOW, kind=float)
