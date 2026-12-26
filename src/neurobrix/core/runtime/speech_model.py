"""Which speech model of a speech-token voice (`tts_llm`) a request runs, for the plan and for both branches. Pure Python.

A container holds one speech model on its stages, and may hold others that read many languages (contract 2.6
`flow.multilingual`, amendment 48): a request that says a language, or names one of those models, is spoken by one of
them; every other one by the stage's. A request that gives a sound to say again in another voice runs none: the sound's
own codes are spoken."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

#: the component that turns a voice into the first rows of the stage's speech model (its speaker projection and resampler)
COND_ENCODER = "cond_enc"
#: the flow a sound said again in another voice runs, as the plan reads it: no token is drawn
VOICE_CONVERSION = "voice_conversion"
#: the flows whose sound is made from the codes of a speech model, or from a sound's own
SPEAKS_CODES = ("tts_llm", VOICE_CONVERSION)
#: in the topology as a request runs it (`as_asked`): the components that request never runs
NOT_RUN = "not_run"
WHERE = "topology.json flow.multilingual"
#: what a request may say of the speech beside its text, its voice and its draws, by the names every door carries it under
OPTIONS = ("exaggeration", "tts_model", "text_reading")
#: what says how a request's text is worded and spoken (`speech_model`, `reference_turn`): it is counted, planned and
#: spoken with the same
ASKED = ("language", "tts_model", "text_reading", "task", "own_voice")


class SpeechModel(NamedTuple):
    """The components a request's words go through: `component` draws the codes, after the rows `cond_encoder` makes of
    the voice, from the tokens of the module `tokenizer`. `name` is the model's among those of many languages, None for
    the stage's own; `language` the code of the one asked, None where none is said; `dropped_last_tokens` the codes at
    the end whose sound is not given; `reading` the one of its creator's programs the text is read as, None for the
    container's own way."""
    component: str
    cond_encoder: str
    tokenizer: str = "tokenizer"
    name: Optional[str] = None
    language: Optional[str] = None
    dropped_last_tokens: int = 0
    reading: Optional[str] = None


def _stage(topology: Mapping[str, Any], role: str) -> Dict[str, Any]:
    where = "topology.json flow"
    stages = read_fact(topology["flow"], "stages", where=where, kind=list)
    for i, stage in enumerate(stages):
        if read_fact(stage, "role", where=f"{where}.stages[{i}]", kind=str) == role:
            return stage
    raise ContractRefusal(f"ZERO FALLBACK (red line 23): no stage of {where}.stages has the role {role!r}; a speech-token "
                          f"TTS runs one stage of each role, speaker_embedding and speech_lm.")


def tts_llm_stages(topology: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(the voice encoder's stage, the speech LM's stage) of `flow.stages`, each by its declared `role`. The sound
    is the speech leg's (`flow.speech`), no stage of this list."""
    return _stage(topology, "speaker_embedding"), _stage(topology, "speech_lm")


def of_many_languages(topology: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """`flow.multilingual`, None for a container whose speech model reads one language."""
    flow = topology.get("flow") or {}
    return read_fact(flow, "multilingual", where="topology.json flow", kind=dict) if "multilingual" in flow else None


def _models(block: Mapping[str, Any]) -> Dict[str, Tuple[str, str]]:
    """{name: (its speech model, its voice's encoder)}, the default one checked to be of them."""
    models = {name: tuple(read_fact(parts, key, where=f"{WHERE}.models.{name}", kind=str) for key in ("speech_lm", "cond_encoder"))
              for name, parts in read_fact(block, "models", where=WHERE, kind=dict).items()}
    read_fact(block, "default_model", where=WHERE, kind=str, allowed=tuple(models))
    return models


def language_of_the_text(asked: Any, topology: Mapping[str, Any]) -> Optional[str]:
    """The code of the language a request says, None when it says none; one no model of the container reads is refused."""
    if not asked:
        return None
    known, code = read_fact(of_many_languages(topology) or {}, "languages", where=WHERE, kind=list), str(asked).lower()
    if code not in known:
        raise RuntimeError(f"ZERO FALLBACK: --language {asked}: this model speaks {', '.join(known)}.")
    return code


def speech_model(topology: Mapping[str, Any], asked: Mapping[str, Any]) -> SpeechModel:
    """The speech model of a request, `asked` its variables (`global.language`, `global.tts_model`, `global.text_reading`)."""
    own = SpeechModel(_stage(topology, "speech_lm")["component"], COND_ENCODER)
    language, name = asked.get("global.language"), asked.get("global.tts_model")
    block = of_many_languages(topology)
    if block is None or not (language or name):
        return own
    models = _models(block)
    name = str(name or block["default_model"]).lower()
    if name not in models:
        raise RuntimeError(f"ZERO FALLBACK: --tts-model {name}: this model holds {', '.join(models)}.")
    return SpeechModel(*models[name], tokenizer=read_fact(block, "tokenizer", where=WHERE, kind=str), name=name,
                       language=language_of_the_text(language, topology),
                       dropped_last_tokens=read_fact(block, "dropped_last_tokens", where=WHERE, kind=int),
                       reading=asked.get("global.text_reading") or None)


def as_asked(topology: Mapping[str, Any], asked: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    """`topology` as the request of the variables `asked` runs it: the speech model it chose on the stage, in the order
    and in the decode, with the cache its graph has in common with the stage's own, and under `flow.not_run` what it never
    runs. Another flow's topology is given back."""
    flow = topology.get("flow") or {}
    if flow.get("type") != "tts_llm" or not flow.get("stages"):
        return topology
    asked, block = asked or {}, of_many_languages(topology)
    own = speech_model(topology, {})
    held = [own[:2], *(_models(block).values() if block is not None else ())]
    every = {component for pair in held for component in pair}
    if asked.get("global.audio_path"):
        runs = {key: value for key, value in flow.items() if key != "generation"}
        return {**topology, "flow": {**runs, "type": VOICE_CONVERSION, "stages": [], "order": [],
                                     NOT_RUN: sorted(every | {stage["component"] for stage in flow["stages"]})}}
    chosen = speech_model(topology, asked)
    if len(held) == 1:
        return topology

    def named(component):
        return chosen.component if component == own.component else component
    runs = {**flow, "stages": [{**stage, "component": named(stage["component"])} for stage in flow["stages"]],
            "generation": {**flow["generation"], "lm_component": named(flow["generation"]["lm_component"])},
            NOT_RUN: sorted(every - set(chosen[:2]))}
    if isinstance(flow.get("order"), list):
        runs["order"] = [named(component) for component in flow["order"]]
    state = topology.get("state") or {}
    if own.component in state:
        state = {**state, chosen.component: state[own.component]}
    return {**topology, "flow": runs, "state": state}


def topology_as_asked(cache_path: Any, asked: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    """`as_asked` of the topology.json held in `cache_path`; empty where there is none."""
    path = Path(cache_path) / "topology.json" if cache_path is not None else None
    return as_asked(json.loads(path.read_text(encoding="utf-8")), asked) if path is not None and path.exists() else {}


def speech_models(topology: Mapping[str, Any]) -> frozenset:
    """Every speech model a request of this container may run (a session holds them all); none for another flow."""
    if (topology.get("flow") or {}).get("type") != "tts_llm" or not topology["flow"].get("stages"):
        return frozenset()
    block = of_many_languages(topology)
    own = _stage(topology, "speech_lm")["component"]
    return frozenset({own, *(lm for lm, _ in (_models(block).values() if block is not None else ()))})


def as_requested(ctx) -> Tuple[Mapping[str, Any], SpeechModel]:
    """(the topology, the speech model) of the request a flow runs."""
    topology, asked = ctx.pkg.topology, ctx.variable_resolver.resolved
    return as_asked(topology, asked), speech_model(topology, asked)


def says_a_sound_again(topology: Mapping[str, Any]) -> bool:
    """Whether the container can say a sound again in another voice: it holds the tokenizer of a sound's own codes."""
    flow = topology.get("flow") or {}
    return flow.get("type") == "tts_llm" and bool(((flow.get("speech") or {}).get("components") or {}).get("speech_tokenizer"))


def language_rules(topology: Mapping[str, Any], cache_path: Any):
    """The `LanguageRules` of the models of many languages of this container."""
    from neurobrix.core.components.language_steps import LanguageRules
    return LanguageRules(cache_path, read_fact(of_many_languages(topology), "tokenizer", where=WHERE, kind=str))


def text_readings(topology: Mapping[str, Any], cache_path: Any) -> Tuple[str, ...]:
    """The names of the other ways this container reads a text (`--text-reading`); none where it reads one language."""
    return tuple(language_rules(topology, cache_path).readings()) if of_many_languages(topology) is not None else ()


def refused_value(topology: Mapping[str, Any], cache_path: Any, given: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    """(the option, why) of the first value of `given` the speech models of this container cannot follow; None when they
    follow them all. A language read with a program that is not installed is refused here, before a weight loads."""
    def rules():
        spoken = speech_model(topology, {"global.tts_model": given.get("tts_model") or (
            given.get("language") and of_many_languages(topology)["default_model"])})
        return language_rules(topology, cache_path).read_as(given.get("text_reading") or None, spoken.name)
    checks = {"tts_model": lambda: speech_model(topology, {"global.tts_model": given["tts_model"]}), "text_reading": rules,
              "language": lambda: rules().is_read(language_of_the_text(given["language"], topology)),
              "exaggeration": lambda: voice_strength(given["exaggeration"]), "min_p": lambda: _least_probability(given["min_p"])}
    for option, check in checks.items():
        if given.get(option) in (None, ""):
            continue
        try:
            check()
        except ContractRefusal:
            raise
        except RuntimeError as why:
            return option, str(why)
    return None


def _least_probability(asked: Any) -> float:
    try:
        value = float(asked)
    except (TypeError, ValueError):
        value = -1.0
    if isinstance(asked, bool) or not 0.0 <= value <= 1.0:
        raise RuntimeError(f"ZERO FALLBACK: --min-p {asked}: a part of the likeliest token's probability is needed, from 0 to 1.")
    return value


def spoken_samples(vocoder: Mapping[str, Any], codes: int, dropped: int) -> Optional[int]:
    """How many samples of the sound of `codes` are given, all of them (None) where its creator drops none: the sound of
    one code at least."""
    if not dropped:
        return None
    where = "topology.json flow.speech.vocoder"
    a_code = read_fact(vocoder, "up_rate", where=where, kind=int) * read_fact(vocoder, "ref_hop_length", where=where, kind=int)
    return max(1, codes - dropped) * a_code


def voice_strength(asked: Any) -> Optional[float]:
    """`--exaggeration`, how strongly the voice acts its text: a finite number, None where the container's own is kept."""
    if asked is None:
        return None
    try:
        value = float(asked)
    except (TypeError, ValueError):
        value = math.nan
    if isinstance(asked, bool) or not math.isfinite(value):
        raise RuntimeError(f"ZERO FALLBACK: --exaggeration {asked}: a number is needed, 0.5 the voice as it is recorded.")
    return value
