"""The audio flow both branches run: a text spoken segment by segment, each one's phonemes through the flow's components.

topology.flow.audio:
    direction: tts
    stages:                         run in order, once a segment; the last one gives the segment's sound
      - component: decoder
        execution: forward
topology.flow.text_front_end        how a text becomes phonemes (`core/components/text_to_phonemes`)
modules/voices/index.json           the voices: a table with one row of styles per number of phonemes

What a request may say (`core/runtime/request_options` tells which of it is read): the voice, one or a mix, named or in a
file; the speed; the language; its own cut of the text; the network that names the words; phonemes in the place of a text;
and what it is told beside the sound, or in its place (`core/components/spoken_report`).

A branch gives two steps: an array placed on the flow's device (`_place`) and a tensor read back (`_host`)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from neurobrix import decode_progress
from neurobrix.core.components import spoken_report
from neurobrix.core.components.speaking_rate import rate_of
from neurobrix.core.components.text_to_phonemes import (LANGUAGES, FrontEnd, Misaki, Segment, front_end_of, given_phonemes,
                                                        segments, split_pattern_asked, tagger_asked)
from neurobrix.core.components.word_times import WordClock, clock_of
from neurobrix.core.config.container_contract import read_count, read_fact
from neurobrix.core.flow.audio_utils import requested_voice
from neurobrix.core.flow.shared_steps import stage_execution
from neurobrix.core.flow.spoken_request import language_spoken
from neurobrix.core.module.audio.spoken_voice import voice_asked, voices_named
from neurobrix.core.module.audio.voice_index import VoiceIndex, index_of
from neurobrix.core.module.tokenizer.word_pieces import piece_table, word_labels

log = logging.getLogger(__name__)

#: how each stage of the audio flow runs
STAGE_EXECUTIONS = ("forward",)
#: where the text brick's process is kept between the requests of one loaded model
KEPT = "text_front_end"
#: the output of a stage that says how many frames each token of the segment lasts
DURATIONS = "pred_dur"


def phoneme_ids(phonemes: str, vocab: Dict[str, int], pad: int) -> List[int]:
    """The ids a segment is read by: its phonemes the model knows, between two pads."""
    return [pad, *(vocab[p] for p in phonemes if p in vocab), pad]


class _Told(NamedTuple):
    """What a request that times its speech is told by: the clock of the words, None where this language's words are not
    timed, and the samples a second."""
    clock: WordClock
    words: bool
    sample_rate: int


class SpokenText:
    """The flow. A branch gives `_place`, `_host`, `_stored_constants`, its reader of a safetensors file, and
    `_pickled_tensors`, its reader of a file PyTorch saved."""

    def execute(self) -> Dict[str, Any]:
        ctx, resolved = self.ctx, self.ctx.variable_resolver.resolved
        flow = read_fact(ctx.pkg.topology, "flow", where="topology.json", kind=dict)
        audio = read_fact(flow, "audio", where="topology.json flow", kind=dict)
        read_fact(audio, "direction", where="topology.json flow.audio", kind=str, allowed=("tts",))
        stages = self._stages(read_fact(audio, "stages", where="topology.json flow.audio", kind=list))
        facts = front_end_of(ctx.pkg.topology, ctx.nbx_path_str)
        text = resolved.get("global.prompt")
        if text is None:
            raise RuntimeError("ZERO FALLBACK: a voice model reads a text: pass --prompt <text>.")
        voices = index_of(ctx.nbx_path_str)
        if voices is None:
            raise RuntimeError(f"ZERO FALLBACK: this model's flow speaks in a stored voice and {ctx.nbx_path_str} holds "
                               f"no voice index.")
        named = requested_voice(self, voices.names)
        language, spoken = self._segments(str(text), named, voices, facts)
        if resolved.get("global.phonemes_only"):
            resolved[spoken_report.VARIABLE] = spoken_report.report([spoken_report.said(segment) for segment in spoken])
        else:
            self._speak(spoken, named, voices, language, stages)
        return ctx.variable_resolver.resolve_all()

    @staticmethod
    def _stages(declared: List[Dict[str, Any]]) -> List[str]:
        other = {s.get("component"): stage_execution(s) for s in declared if stage_execution(s) not in STAGE_EXECUTIONS}
        if other or not declared:
            raise RuntimeError(f"ZERO FALLBACK: the audio flow runs its stages {' or '.join(STAGE_EXECUTIONS)}; topology.json "
                               f"flow.audio.stages states {other or 'none'}.")
        return [read_fact(s, "component", where="topology.json flow.audio.stages", kind=str) for s in declared]

    # ---- the text ----

    def _segments(self, text: str, named: str, voices: VoiceIndex,
                  facts: FrontEnd) -> Tuple[Optional[str], List[Segment]]:
        """The language the text is read in, None where it is given in phonemes, and every segment of it, made before the
        first is spoken: the network that names the words leaves its place to the voice."""
        asked = self.ctx.variable_resolver.resolved
        if asked.get("global.phonemes"):
            return None, [given_phonemes(text, facts)]
        language = language_spoken(asked.get("global.language"), voices, voices_named(named)[0], facts)
        spoken = self._read(text, language, asked.get("global.split_pattern"),
                            tagger_asked(asked.get("global.tagger"), facts), facts)
        if not spoken:
            raise RuntimeError(f"ZERO FALLBACK: nothing in this text is spoken in {LANGUAGES[language]}: {text[:80]!r}.")
        return language, spoken

    def _read(self, text: str, language: str, pattern: Optional[str], tagger: str, facts: FrontEnd) -> List[Segment]:
        brick = self.ctx.modules.get(KEPT)
        if brick is None or not brick.is_open:
            brick = self.ctx.modules[KEPT] = Misaki(facts)
        whole = tagger != facts.tagger
        name = self._name_whole_words(tagger) if whole else self._name_rows(tagger)
        try:
            parts = None if pattern is None else brick.split(text, split_pattern_asked(pattern))
            return list(segments(text, language, facts, lambda part: brick.read(part, language, name, whole), parts))
        finally:
            self._leave(tagger)
            if not self.ctx.persistent_mode:
                self.ctx.modules.pop(KEPT).close()

    def _name_rows(self, tagger: str):
        def labels(rows: List[List[List[int]]]) -> List[int]:
            self.ctx.variable_resolver.resolved[f"{tagger}.rows"] = self._place(np.asarray(rows, dtype=np.int64))
            return self._host(self._run(tagger)).argmax(axis=-1).tolist()
        return labels

    def _name_whole_words(self, tagger: str):
        """The words read by their pieces, one window of them a pass, as many passes as the text has windows."""
        table = piece_table(Path(self.ctx.nbx_path_str) / "components" / tagger / "words.json")

        def scores(window: np.ndarray) -> np.ndarray:
            self.ctx.variable_resolver.resolved[f"{tagger}.input_ids"] = self._place(window)
            return self._host(self._run(tagger))[0]

        def labels(words: List[List[Any]]) -> List[str]:
            return word_labels([(text, blank) for text, _, blank in words], [after for _, after, _ in words], table, scores)
        return labels

    # ---- the sound ----

    def _speak(self, spoken: List[Segment], named: str, voices: VoiceIndex, language: Optional[str],
               stages: List[str]) -> None:
        """Every segment through the stages, each in the style and at the speed of its own number of phonemes, the signs
        the model does not know included; the sounds joined."""
        defaults, resolved = self.ctx.pkg.defaults, self.ctx.variable_resolver.resolved
        vocab = read_fact(defaults, "phoneme_vocab", where="runtime/defaults.json", kind=dict)
        pad = read_fact(defaults, "phoneme_pad_id", where="runtime/defaults.json", kind=int)
        if language is None and (unknown := sorted({sign for s in spoken for sign in s.phonemes} - set(vocab))):
            log.info(f"--phonemes: {' '.join(map(repr, unknown))}: not known by this model, not spoken")
        asked_speed = resolved.get("global.speed")               # the name the graph is handed each segment's speed under
        rate = rate_of(asked_speed, defaults)
        voice = voice_asked(named, voices, self._stored_constants, self._pickled_tensors)
        told = self._told(language, defaults) if resolved.get("global.word_timestamps") else None
        sounds, segments_told, samples = [], [], 0
        try:
            for segment in spoken:
                length = len(segment.phonemes)
                log.debug(f"   [text] {length} phonemes: {segment.phonemes[:60]}")
                self._bind_segment(phoneme_ids(segment.phonemes, vocab, pad), voice.style(length), rate.at(length))
                for component in stages:
                    if component in self.ctx.plan.awaited_lengths:
                        self.ctx.cover_the_length_made(component)
                    sound = self._run(component)
                    self._leave(component)
                sounds.append(decode_progress.emit_sound(self._host(sound)))
                if told is not None:
                    start, samples = samples, samples + sounds[-1].shape[-1]
                    segments_told.append(spoken_report.timed(segment, start / told.sample_rate, samples / told.sample_rate,
                                                             self._frames(stages) if told.words else None, told.clock,
                                                             told.sample_rate))
        finally:
            resolved["global.speed"] = asked_speed
        resolved["global.output_audio"] = np.concatenate(sounds, axis=-1)
        if told is not None:
            resolved[spoken_report.VARIABLE] = spoken_report.report(segments_told, told.sample_rate)

    @staticmethod
    def _told(language: Optional[str], defaults: Mapping[str, Any]) -> _Told:
        clock = clock_of(defaults)
        timed = language in clock.languages
        if not timed:
            log.info(f"--word-timestamps: this model times the words of a text in "
                     f"{', '.join(LANGUAGES[known] for known in clock.languages)} alone: the phonemes and the times of each "
                     f"segment are given, not those of its words")
        return _Told(clock, timed, read_count(defaults, "sample_rate", "runtime/defaults.json"))

    def _frames(self, stages: List[str]) -> List[int]:
        """The frames of each token of the segment just spoken."""
        found = [f"{component}.{DURATIONS}" for component in stages
                 if self.ctx.variable_resolver.resolved.get(f"{component}.{DURATIONS}") is not None]
        if not found:
            raise RuntimeError(f"ZERO FALLBACK: --word-timestamps: no component of this model gives {DURATIONS!r}, the frames "
                               f"each phoneme lasts, which its words are timed by.")
        return [int(n) for n in self._host(self.ctx.variable_resolver.resolved[found[0]]).reshape(-1)]

    # ---- the components ----

    def _bind_segment(self, ids: List[int], style: np.ndarray, speed: float) -> None:
        half = style.shape[-1] // 2
        bound = {"input_ids": np.asarray([ids], dtype=np.int64), "text_lengths": np.asarray([len(ids)], dtype=np.int64),
                 "text_mask": np.zeros((1, len(ids)), dtype=bool),        # true where a batch is padded: one text is not
                 "decoder_style": style[:, :half], "predictor_style": style[:, half:],
                 "speed": np.asarray([speed], dtype=np.float32)}
        for name, values in bound.items():
            self.ctx.variable_resolver.resolved[f"global.{name}"] = self._place(np.array(values))

    def _run(self, component: str) -> Any:
        """The component run on what is bound for it: its first output."""
        self._ensure_weights_loaded(component)
        self._execute_component(component, "forward", None)
        output = self.ctx.variable_resolver.resolved.get(f"{component}.output_0")
        if output is None:
            raise RuntimeError(f"ZERO FALLBACK: {component!r} gave no output.")
        return output

    def _leave(self, component: str) -> None:
        """The weights of the component leave where the plan holds one component at a time."""
        ctx = self.ctx
        if not ctx.persistent_mode and (ctx.plan.loading_mode != "eager" or component in ctx.plan.transient_components):
            self._unload_component_weights(component)
