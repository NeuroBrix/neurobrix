"""The audio flow both branches run: a text spoken segment by segment, each one's phonemes through the flow's components.

topology.flow.audio:
    direction: tts
    stages:                         run in order, once a segment; the last one gives the segment's sound
      - component: decoder
        execution: forward
topology.flow.text_front_end        how a text becomes phonemes (`core/components/text_to_phonemes`)
modules/voices/index.json           the voices: a table with one row of styles per number of phonemes

A branch gives two steps: an array placed on the flow's device (`_place`) and a tensor read back (`_host`)."""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from neurobrix.core.components.text_to_phonemes import LANGUAGES, FrontEnd, Misaki, front_end_of, language_asked, segments
from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.flow.audio_utils import requested_voice
from neurobrix.core.flow.shared_steps import stage_execution
from neurobrix.core.module.audio.voice_index import VoiceIndex, index_of

log = logging.getLogger(__name__)

#: how each stage of the audio flow runs
STAGE_EXECUTIONS = ("forward",)
#: where the text brick's process is kept between the requests of one loaded model
KEPT = "text_front_end"


def phoneme_ids(phonemes: str, vocab: Dict[str, int], pad: int) -> List[int]:
    """The ids a segment is read by: its phonemes the model knows, between two pads."""
    return [pad, *(vocab[p] for p in phonemes if p in vocab), pad]


class SpokenText:
    """The flow. A branch gives `_place`, `_host` and `_stored_constants`, its reader of a safetensors file."""

    def execute(self) -> Dict[str, Any]:
        ctx, resolved = self.ctx, self.ctx.variable_resolver.resolved
        flow = read_fact(ctx.pkg.topology, "flow", where="topology.json", kind=dict)
        audio = read_fact(flow, "audio", where="topology.json flow", kind=dict)
        read_fact(audio, "direction", where="topology.json flow.audio", kind=str, allowed=("tts",))
        stages = self._stages(read_fact(audio, "stages", where="topology.json flow.audio", kind=list))
        facts = front_end_of(ctx.pkg.topology, ctx.pkg.defaults, ctx.nbx_path_str)
        vocab = read_fact(ctx.pkg.defaults, "phoneme_vocab", where="runtime/defaults.json", kind=dict)
        pad = read_fact(ctx.pkg.defaults, "phoneme_pad_id", where="runtime/defaults.json", kind=int)
        text = resolved.get("global.prompt")
        if text is None:
            raise RuntimeError("ZERO FALLBACK: a voice model reads a text: pass --prompt <text>.")
        voices = index_of(ctx.nbx_path_str)
        if voices is None:
            raise RuntimeError(f"ZERO FALLBACK: this model's flow speaks in a stored voice and {ctx.nbx_path_str} holds "
                               f"no voice index.")
        voice = requested_voice(self, voices.names)
        language = self._language(resolved.get("global.language"), voices, voice, facts)
        table = self._voice(voices, voice)
        spoken = self._phonemes(str(text), language, facts)
        if not spoken:
            raise RuntimeError(f"ZERO FALLBACK: nothing in this text is spoken in {LANGUAGES[language]}: {str(text)[:80]!r}.")
        sounds = []
        for phonemes in spoken:
            log.debug(f"   [text] {len(phonemes)} phonemes: {phonemes[:60]}")
            self._bind_segment(phoneme_ids(phonemes, vocab, pad), self._style(table, len(phonemes), voice))
            for component in stages:
                sound = self._run(component)
            sounds.append(self._host(sound))
        resolved["global.output_audio"] = np.concatenate(sounds, axis=-1)
        return ctx.variable_resolver.resolve_all()

    @staticmethod
    def _stages(declared: List[Dict[str, Any]]) -> List[str]:
        other = {s.get("component"): stage_execution(s) for s in declared if stage_execution(s) not in STAGE_EXECUTIONS}
        if other or not declared:
            raise RuntimeError(f"ZERO FALLBACK: the audio flow runs its stages {' or '.join(STAGE_EXECUTIONS)}; topology.json "
                               f"flow.audio.stages states {other or 'none'}.")
        return [read_fact(s, "component", where="topology.json flow.audio.stages", kind=str) for s in declared]

    # ---- the text ----

    @staticmethod
    def _language(asked: Any, voices: VoiceIndex, voice: str, facts: FrontEnd) -> str:
        """The language the text is read in: the request's, else the model's own. A voice that learnt a language the
        model's text brick does not read is refused; one that learnt another than the text's is only told."""
        language, own = language_asked(asked, facts), voices.entry(voice)
        if own.lang_code not in facts.languages:
            raise RuntimeError(f"ZERO FALLBACK: voice {voice!r} speaks {own.language}, a language this model reads no text "
                               f"in; it reads {', '.join(LANGUAGES[known] for known in facts.languages)}.")
        if own.lang_code != language:
            log.warning(f"the text is read in {LANGUAGES[language]} and voice {voice} speaks {LANGUAGES[own.lang_code]}: "
                        f"--language {LANGUAGES[own.lang_code]} reads it in the voice's language")
        return language

    def _phonemes(self, text: str, language: str, facts: FrontEnd) -> List[str]:
        """Every segment of the text, made before the first is spoken: the tagger leaves its place to the voice."""
        brick = self.ctx.modules.get(KEPT)
        if brick is None or not brick.is_open:
            brick = self.ctx.modules[KEPT] = Misaki(facts)
        try:
            return list(segments(text, language, facts, lambda part: brick.read(part, language, self._tag(facts.tagger))))
        finally:
            if not self.ctx.persistent_mode:
                self.ctx.modules.pop(KEPT).close()

    def _tag(self, tagger: str):
        def labels(rows: List[List[List[int]]]) -> List[int]:
            self.ctx.variable_resolver.resolved[f"{tagger}.rows"] = self._place(np.asarray(rows, dtype=np.int64))
            return self._host(self._run(tagger)).argmax(axis=-1).tolist()
        return labels

    # ---- the voice ----

    def _voice(self, voices: VoiceIndex, voice: str) -> np.ndarray:
        """The voice's table [phonemes, styles]."""
        raw, dtype, shape = voices.stored(voice, self._stored_constants)
        try:
            kind = np.dtype(dtype)
        except TypeError:
            raise RuntimeError(f"ZERO FALLBACK: voice {voice!r} is stored as {dtype}; a voice is read as float32 or "
                               f"float16.") from None
        return np.frombuffer(raw, dtype=kind).reshape(shape[0], -1)

    @staticmethod
    def _style(table: np.ndarray, phonemes: int, voice: str) -> np.ndarray:
        """The row of a segment of `phonemes` phonemes."""
        if phonemes > len(table):
            raise RuntimeError(f"ZERO FALLBACK: voice {voice!r} holds the styles of {len(table)} phonemes at most and this "
                               f"segment has {phonemes}.")
        return table[phonemes - 1:phonemes]

    # ---- the components ----

    def _bind_segment(self, ids: List[int], style: np.ndarray) -> None:
        half = style.shape[-1] // 2
        bound = {"input_ids": np.asarray([ids], dtype=np.int64), "text_lengths": np.asarray([len(ids)], dtype=np.int64),
                 "text_mask": np.zeros((1, len(ids)), dtype=bool),        # true where a batch is padded: one text is not
                 "decoder_style": style[:, :half], "predictor_style": style[:, half:]}
        for name, values in bound.items():
            self.ctx.variable_resolver.resolved[f"global.{name}"] = self._place(np.array(values))

    def _run(self, component: str) -> Any:
        """The component run on what is bound for it: its first output. Its weights leave where the plan holds one
        component at a time."""
        ctx = self.ctx
        self._ensure_weights_loaded(component)
        self._execute_component(component, "forward", None)
        if not ctx.persistent_mode and (ctx.plan.loading_mode != "eager" or component in ctx.plan.transient_components):
            self._unload_component_weights(component)
        output = ctx.variable_resolver.resolved.get(f"{component}.output_0")
        if output is None:
            raise RuntimeError(f"ZERO FALLBACK: {component!r} gave no output.")
        return output
