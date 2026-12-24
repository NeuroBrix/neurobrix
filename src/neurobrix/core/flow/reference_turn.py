"""The voice a language model hears before it speaks in it (contract 2.6 `flow.speech.reference_turn`), for both branches:
a request for speech opens with a system turn that holds, in order, a text, the sound of the voice and a text.

The sound is the request's (`--reference-audio`), opened as any sound its model hears, or the one the creator provides
with the voice asked (`runtime/speech_constants.safetensors`, `<speaker_constants>.<voice>.sound`, 16-bit samples). A
system text of the request stands in the place of the second text. Host values only; a fact a container lacks is a
refusal that names it.

A request may name one of the ways its creator words that turn (`--task`; contract 2.7.3 `generation.voice_prompts`, one
wording a language, and `generation.read_aloud`, which reads a text as it is written). Such a turn has a wording of its own
for a request that names no voice. A request for speech that names neither a voice nor a task and gives a sound opens with
no turn: it is spoken in the voice of the first sound the model hears, as its creator speaks it."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.flow.audio_utils import reference_audio_path
from neurobrix.core.flow.base import hears_its_voice
from neurobrix.core.flow.conversation import system_text
from neurobrix.core.flow.speech_cfm import CONSTANTS, speaker_key, speech_constant

WHERE = "topology.json flow.speech"
DEFAULTS = "runtime/defaults.json"
#: the task that says a text as it is written, beside those of `voice_prompts`
READ_ALOUD = "read_aloud"
#: set beside the voice of a request when that voice is a sound of its own conversation: heard there, never said twice
OWN_VOICE = "own_voice"


class ReferenceTurn(NamedTuple):
    """`sound`: the path of the voice's sound, or its samples at the rate the model hears, None for a turn of words
    alone; `before` and `after`, the texts around it, in their order."""
    before: Tuple[str, ...]
    sound: Union[None, str, np.ndarray]
    after: Tuple[str, ...]

    @property
    def sounds(self) -> List[Union[str, np.ndarray]]:
        """The sounds the turn holds: the voice's, or none."""
        return [] if self.sound is None else [self.sound]

    def parts(self, mark: str) -> List[str]:
        """What the turn says, in order, `mark` standing for the sound."""
        return [*self.before, *(mark for _ in self.sounds), *self.after]


def voice_tasks(defaults: Mapping[str, Any]) -> Dict[str, Tuple[str, ...]]:
    """{task: the languages its creator words it in} a request may name, a task worded once for every language having none
    to choose; empty for a model whose creator words no turn of the kind."""
    if "voice_prompts" not in defaults:
        return {}
    where = f"{DEFAULTS} voice_prompts"
    tasks = read_fact(read_fact(defaults, "voice_prompts", where=DEFAULTS, kind=dict), "tasks", where=where, kind=dict)
    said = {name: tuple(worded) if any(one != next(iter(worded.values())) for one in worded.values()) else ()
            for name, worded in tasks.items()}
    return {**said, READ_ALOUD: ()} if READ_ALOUD in defaults else said


def _wording(defaults: Mapping[str, Any], task: str, language: Optional[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...], Optional[Tuple[str, ...]]]:
    """(the texts before the sound, those after it, those said where there is no sound, None where one is needed)."""
    languages = voice_tasks(defaults)[task]
    if task == READ_ALOUD:
        block, where = read_fact(defaults, READ_ALOUD, where=DEFAULTS, kind=dict), f"{DEFAULTS} {READ_ALOUD}"
        return (read_fact(block, "before", where=where, kind=str),), (read_fact(block, "after", where=where, kind=str),), None
    worded = defaults["voice_prompts"]["tasks"][task]
    where = f"{DEFAULTS} voice_prompts.tasks.{task}"
    block = worded[language] if languages else next(iter(worded.values()))
    before, after = (read_fact(block, key, where=where, kind=str, nullable=True) for key in ("before", "after"))
    alone = read_fact(block, "without_sound", where=where, kind=list, nullable=True)
    return tuple(t for t in (before,) if t is not None), tuple(t for t in (after,) if t is not None), None if alone is None else tuple(alone)


def refused_task(defaults: Mapping[str, Any], asked: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    """(the option at fault, what to give) of a task the request names and cannot run, `asked` its options; None for one
    it can."""
    task, tasks = asked.get("task"), voice_tasks(defaults)
    if not task or not tasks:
        return None
    if task not in tasks:
        return "task", f"--task {task}: this model's are {', '.join(tasks)}."
    if tasks[task] and asked.get("language") not in tasks[task]:
        return "language", f"--task {task} is worded in {' or '.join(tasks[task])}: name one with --language."
    named = not asked.get(OWN_VOICE) and (asked.get("reference_audio") or asked.get("speaker"))
    if _wording(defaults, task, asked.get("language"))[2] is None and not named:
        return "reference_audio", f"--task {task} speaks in a voice given: pass its sound with --reference-audio, or name one with --speaker."
    return None


def text_to_say(defaults: Mapping[str, Any], resolved: Mapping[str, Any], text: Optional[str]) -> Optional[str]:
    """`text` as the user's turn asks it said: in the words of its creator for a text read aloud, else as it is."""
    if resolved.get("global.task") != READ_ALOUD or not voice_tasks(defaults) or text is None:
        return text
    form = read_fact(read_fact(defaults, READ_ALOUD, where=DEFAULTS, kind=dict), "user", where=f"{DEFAULTS} {READ_ALOUD}", kind=str)
    before, _, after = form.partition("{text}")
    return f"{before}{text}{after}"


def reference_turn(topology: Mapping[str, Any], cache_path, resolved: Mapping[str, Any]) -> Optional[ReferenceTurn]:
    """The turn a request opens with, `resolved` its variables; None for one that names no task and asks no speech, or
    speaks in the voice of a sound of its own, or whose model does not hear the voice."""
    from neurobrix.core.runtime.heard_sounds import container_defaults
    speech = (topology.get("flow") or {}).get("speech") or {}
    task = resolved.get("global.task")
    if task and voice_tasks(defaults := container_defaults(cache_path)):
        return _turn_of_a_task(defaults, speech, cache_path, resolved)
    if not hears_its_voice(speech, resolved.get("global.mode")) or resolved.get(f"global.{OWN_VOICE}"):
        return None
    turn, where = read_fact(speech, "reference_turn", where=WHERE, kind=dict), f"{WHERE}.reference_turn"
    before, after = (read_fact(turn, key, where=where, kind=str) for key in ("before", "after"))
    asked = system_text(resolved)
    path = reference_audio_path(resolved)
    return ReferenceTurn((before,), path if path is not None else _provided_sound(speech, cache_path, resolved),
                         (str(asked) if asked else after,))


def _turn_of_a_task(defaults: Mapping[str, Any], speech: Mapping[str, Any], cache_path, resolved: Mapping[str, Any]) -> ReferenceTurn:
    """The turn of the task named: around the voice named, or in the words of a request that names none. A task whose
    creator words nothing around a voice does not hear it: it is only spoken in."""
    if (wrong := refused_task(defaults, {name[len("global."):]: value for name, value in resolved.items() if name.startswith("global.")})):
        raise RuntimeError(f"ZERO FALLBACK: {wrong[1]}")
    before, after, alone = _wording(defaults, resolved["global.task"], resolved.get("global.language"))
    own, asked = system_text(resolved), not resolved.get(f"global.{OWN_VOICE}")
    path = reference_audio_path(resolved) if asked else None
    if (path is None and not (asked and resolved.get("global.speaker"))) or not (before or after):
        return ReferenceTurn((*alone[:-1], str(own)) if own else alone, None, ())
    return ReferenceTurn(before, path if path is not None else _provided_sound(speech, cache_path, resolved), (str(own),) if own else after)


def _provided_sound(speech: Mapping[str, Any], cache_path, resolved: Mapping[str, Any]) -> np.ndarray:
    """The samples of the sound the creator provides with the voice asked, at the rate its model hears."""
    from neurobrix.core.module.audio.vlm_sound import loading_of
    from neurobrix.nbx.weight_presence import read_safetensors_header
    path = Path(cache_path) / CONSTANTS
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the container holds no {CONSTANTS}, the voices its creator "
                              f"provides.")
    name = f"{speaker_key(speech, resolved, read_safetensors_header(str(path))[0])[0]}.sound"
    samples = speech_constant(cache_path, name, "I16", 1)
    where = f"{WHERE}.speaker_encoder_dsp"
    own = read_fact(read_fact(speech, "speaker_encoder_dsp", where=WHERE, kind=dict), "sample_rate", where=where, kind=int)
    if (heard := loading_of(cache_path)[1]) != own:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): '{name}' is at {own} Hz ({where}) and the model hears at "
                              f"{heard} Hz; the container names no resampler between the two.")
    return samples.astype(np.float32) / 32768.0
