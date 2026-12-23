"""The voice a speech leg copies from the request's reference sound, as its creator prepares it (contract 2.6
`flow.speech`), in numpy, for both branches.

One sound is read once, at the rate its model reads it, and each network receives the wave its creator gives it:

  the speech LM (a `tts_llm` flow)    the whole sound, by `reference_resamplers.voice_encoder`: the voice encoder's mel
                                      windows, and the prompt codes of its first `t3_reference_max_seconds`;
  the sound engine (every such leg)   the sound cut to `s3gen_reference_max_seconds` (`tts_llm`), through 16-bit samples
                                      when `reference_pcm16` says so: its fingerprint, its codes and its mel;
  a talker of a whole prompt          the whole sound, at the rate of its fingerprint: the fingerprint and the codes. Its
  (`spoken_prompt`)                   sound engine hears the fingerprint alone (`flow_prompt`).

Every value is the container's, refused by name when missing."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_count, read_fact
from neurobrix.core.runtime.speech_model import SPEAKS_CODES
from neurobrix.core.flow.spoken_prompt import answers_a_whole_prompt
from neurobrix.core.module.audio import mel_dsp
from neurobrix.core.module.audio.sound_loading import (
    SoundLoading, read_sound, resampled, resampler_facts, sound_loading, through_pcm16,
)

WHERE = "topology.json flow.speech"
#: the name of the voice copied from the request's sound
COPIED = "reference_audio"

_VOICE_ENCODER = {"sample_rate": int, "n_fft": int, "win_length": int, "hop_length": int, "n_mels": int, "fmin": float,
                  "fmax": float, "partial_frames": int, "partial_hop_frames": int, "min_coverage": float,
                  "trim_top_db": float}
_SPEAKER_ENCODER = {"sample_rate": int, "frame_length": float, "frame_shift": float, "n_fft": int, "n_mels": int, "preemphasis": float,
                    "fmin": float, "fmax": float, "center_per_bin": bool, "snip_edges": bool, "remove_dc_offset": bool}
_SPEECH_TOKENIZER = {"sample_rate": int, "n_fft": int, "hop_length": int, "n_mels": int}
_TOKEN_WINDOWS = {"window_frames": int, "stride_frames": int, "drop_tokens": int}
_REFERENCE_MEL = {"ref_sample_rate": int, "ref_n_fft": int, "ref_hop_length": int, "ref_win_length": int,
                  "mel_bins": int, "ref_fmin": float, "ref_fmax": float}


def _facts(member: Mapping[str, Any], keys: Mapping[str, type], where: str) -> Dict[str, Any]:
    return {key: read_fact(member, key, where=where, kind=kind) for key, kind in keys.items()}


def _dsp(speech: Mapping[str, Any], key: str, kind: str, keys: Mapping[str, type]) -> Tuple[dict, Dict[str, Any]]:
    """(the block `speech[key]`, its facts) once its `type` is known to be the one computed here."""
    block, where = read_fact(speech, key, where=WHERE, kind=dict), f"{WHERE}.{key}"
    read_fact(block, "type", where=where, kind=str, allowed=(kind,))
    return block, _facts(block, keys, where)


class ReferenceVoice:
    """The reference sound at `path`, for the speech leg `topology.flow.speech` of the container at `cache_path`."""

    def __init__(self, path: str, topology: Mapping[str, Any], cache_path):
        flow = read_fact(topology, "flow", where="topology.json", kind=dict)
        self.speech = read_fact(flow, "speech", where="topology.json flow", kind=dict)
        self._speech_lm = flow.get("type") in SPEAKS_CODES    # its own reading; else the voice is the sound the model hears
        self._whole_prompt = answers_a_whole_prompt(self.speech)
        self._path, self._cache_path = path, cache_path
        self._held: Optional[Tuple[np.ndarray, int]] = None

    def _sound(self) -> Tuple[np.ndarray, int]:
        """(the sound, its rate) as the creator opens it, read once."""
        if self._held is None:
            if self._speech_lm:
                loading = sound_loading(self.speech, WHERE)
                rate = read_fact(self._vocoder(), "ref_sample_rate", where=f"{WHERE}.vocoder", kind=int)
            elif self._whole_prompt:
                loading, dsp = sound_loading(self.speech, WHERE), read_fact(self.speech, "speaker_encoder_dsp", where=WHERE, kind=dict)
                rate = read_fact(dsp, "sample_rate", where=f"{WHERE}.speaker_encoder_dsp", kind=int)
            else:
                from neurobrix.core.module.audio.vlm_sound import loading_of
                loading, rate = loading_of(self._cache_path)
            self._held = self._read(loading, rate), rate
        return self._held

    def _read(self, loading: SoundLoading, rate: int) -> np.ndarray:
        slowest = read_count(self.speech, "reference_min_sample_rate", WHERE) if self._whole_prompt else 0
        return read_sound(self._path, loading, rate, slowest)

    def _vocoder(self) -> dict:
        return read_fact(self.speech, "vocoder", where=WHERE, kind=dict)

    def _at(self, wave: np.ndarray, source: int, target: int, role: str) -> np.ndarray:
        """`wave` at `target`, by the resampler the container names for `role` when the rates differ."""
        if source == target:
            return wave
        block = read_fact(self.speech, "reference_resamplers", where=WHERE, kind=dict)
        how = resampler_facts(block, role, f"{WHERE}.reference_resamplers")
        return resampled(wave, source, target, how, f"{self._path} ({WHERE}.reference_resamplers.{role})")

    def _heard_by_the_lm(self, rate: int) -> np.ndarray:
        wave, own = self._sound()
        return self._at(wave, own, rate, "voice_encoder")

    def _engine_sound(self) -> Tuple[np.ndarray, int]:
        wave, rate = self._sound()
        if self._whole_prompt:
            return wave, rate
        if self._speech_lm:
            wave = wave[:read_fact(self.speech, "s3gen_reference_max_seconds", where=WHERE, kind=int) * rate]
        return (through_pcm16(wave) if read_fact(self.speech, "reference_pcm16", where=WHERE, kind=bool) else wave), rate

    def voice_windows(self) -> np.ndarray:
        """The voice encoder's mel windows [windows, partial_frames, n_mels]."""
        _, facts = _dsp(self.speech, "voice_encoder_dsp", "ve_linear_mel", _VOICE_ENCODER)
        return mel_dsp.voice_encoder_windows(self._heard_by_the_lm(facts["sample_rate"]), facts)

    def prompt_mel(self) -> Tuple[np.ndarray, int]:
        """(the mel [1, n_mels, frames] the speech LM's prompt codes are made from, how many of those codes it reads)."""
        block, facts = _dsp(self.speech, "speech_tokenizer_dsp", "whisper_log_mel", _SPEECH_TOKENIZER)
        kept = read_fact(block, "t3_cond_prompt_len", where=f"{WHERE}.speech_tokenizer_dsp", kind=int)
        seconds = read_fact(self.speech, "t3_reference_max_seconds", where=WHERE, kind=int)
        wave = self._heard_by_the_lm(facts["sample_rate"])[:seconds * facts["sample_rate"]]
        return _token_mel(wave, facts)[None], kept

    def fingerprint_features(self) -> np.ndarray:
        """The speaker encoder's filterbank [1, frames, n_mels]."""
        block, facts = _dsp(self.speech, "speaker_encoder_dsp", "kaldi_fbank", _SPEAKER_ENCODER)
        facts["window"] = read_fact(block, "window", where=f"{WHERE}.speaker_encoder_dsp", kind=str, allowed=("povey",))
        wave, rate = self._engine_sound()
        return mel_dsp.speaker_fbank(self._at(wave, rate, facts["sample_rate"], "speaker_encoder"), facts)[None]

    def token_mels(self) -> List[np.ndarray]:
        """The speech tokenizer's mels [1, n_mels, frames], one per run of it: the whole sound's, or, past
        `window_frames` frames in a model that declares them, a window every `stride_frames`, the last at its length. A
        talker of a whole prompt runs it once, on a sound of `max_seconds` at most."""
        block, facts = _dsp(self.speech, "speech_tokenizer_dsp", "whisper_log_mel", _SPEECH_TOKENIZER)
        wave, rate = self._engine_sound()
        if self._whole_prompt and len(wave) > (longest := read_count(block, "max_seconds", f"{WHERE}.speech_tokenizer_dsp")) * rate:
            raise RuntimeError(f"ZERO FALLBACK: {self._path} lasts {len(wave) / rate:.1f} seconds and this model's creator "
                               f"copies a voice from {longest} at most. Give a shorter sound, with its text.")
        mel = _token_mel(self._at(wave, rate, facts["sample_rate"], "speaker_encoder"), facts)[None]
        if self._speech_lm or self._whole_prompt:
            return [mel]
        cut = _facts(block, _TOKEN_WINDOWS, f"{WHERE}.speech_tokenizer_dsp")
        if mel.shape[2] <= cut["window_frames"]:
            return [mel]
        return [mel[:, :, at:at + cut["window_frames"]] for at in range(0, mel.shape[2], cut["stride_frames"])]

    def joined_tokens(self, runs: List[np.ndarray]) -> np.ndarray:
        """The codes [1, n] of the runs of `token_mels`: `drop_tokens` off each inner end, then one after the other."""
        runs = [np.asarray(run, np.int64).reshape(-1) for run in runs]
        if len(runs) == 1:
            return runs[0][None]
        drop = read_fact(self.speech["speech_tokenizer_dsp"], "drop_tokens", where=f"{WHERE}.speech_tokenizer_dsp", kind=int)
        last = len(runs) - 1
        return np.concatenate([run[drop if i else 0:len(run) if i == last else -drop] for i, run in enumerate(runs)])[None]

    def fitted_mel(self, tokens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(the sound engine's mel of the voice [frames, mel_bins], its codes [1, n]) of matching lengths, by the
        creator's `reference_fit`: the codes cut to the mel, or the mel cut or its last frame repeated to the codes. No
        frame at all where the sound engine is given the prompts of the declared voices only (`flow_prompt`)."""
        if self._whole_prompt:
            read_fact(self.speech, "flow_prompt", where=WHERE, kind=str, allowed=("declared_voices_only",))
            return np.zeros((0, read_count(self._vocoder(), "mel_bins", f"{WHERE}.vocoder")), np.float32), tokens
        facts = _facts(self._vocoder(), _REFERENCE_MEL, f"{WHERE}.vocoder")
        per_token = read_fact(self._vocoder(), "up_rate", where=f"{WHERE}.vocoder", kind=int)
        fit = read_fact(self.speech, "reference_fit", where=WHERE, kind=str, allowed=("cut_tokens", "fit_mel"))
        wave, rate = self._engine_sound()
        mel = mel_dsp.sound_engine_mel(self._at(wave, rate, facts["ref_sample_rate"], "reference_mel"), facts).T
        asked = per_token * tokens.shape[1]
        if len(mel) != asked:
            if fit == "cut_tokens":
                tokens = tokens[:, :len(mel) // per_token]
            else:
                mel = np.concatenate([mel[:asked], np.repeat(mel[-1:], max(0, asked - len(mel)), axis=0)])
        return np.ascontiguousarray(mel), tokens


def _token_mel(wave: np.ndarray, facts: Mapping[str, Any]) -> np.ndarray:
    return mel_dsp.whisper_log_mel(wave, *(facts[k] for k in ("sample_rate", "n_fft", "hop_length", "n_mels")))


def source_token_mel(path: str, topology: Mapping[str, Any]) -> np.ndarray:
    """The speech tokenizer's mel [1, n_mels, frames] of the sound at `path` that another voice says again: the whole
    sound, opened at the tokenizer's own rate."""
    speech = read_fact(topology["flow"], "speech", where="topology.json flow", kind=dict)
    _, facts = _dsp(speech, "speech_tokenizer_dsp", "whisper_log_mel", _SPEECH_TOKENIZER)
    return _token_mel(read_sound(path, sound_loading(speech, WHERE), facts["sample_rate"], 0), facts)[None]


def reference_voice(ctx) -> Optional[ReferenceVoice]:
    """The request's reference voice (`--reference-audio`), or None: the container's own voices speak."""
    from neurobrix.core.flow.audio_utils import reference_audio_path
    path = reference_audio_path(ctx.variable_resolver.resolved)
    return None if path is None else ReferenceVoice(path, ctx.pkg.topology, ctx.pkg.cache_path)


def held_component(name: str, role: str, executors) -> str:
    """`name`, the component the topology gives `role`, or a refusal: a sound's voice cannot be copied without it."""
    if name not in executors:
        raise ContractRefusal(f"ZERO FALLBACK: the topology names '{name}' as this model's {role}, and the container "
                              f"holds no such component; the voice of a sound cannot be copied without it.")
    return name


def reference_encoder(speech: Mapping[str, Any], role: str, executors) -> str:
    """The component `flow.speech.components` names for `role` ("speaker_encoder", "speech_tokenizer")."""
    components = read_fact(speech, "components", where=WHERE, kind=dict)
    return held_component(read_fact(components, role, where=f"{WHERE}.components", kind=str), role, executors)


def bound_inputs(component: str, executor, *arrays: np.ndarray) -> List[Tuple[str, np.ndarray, str]]:
    """(input name, array, graph dtype) of each array, given in the order the component's graph declares its inputs."""
    dag = executor._dag
    inputs = [dag["tensors"][tid] for tid in dag["input_tensor_ids"]]
    if len(inputs) != len(arrays):
        raise RuntimeError(f"ZERO FALLBACK: the graph of '{component}' takes {len(inputs)} inputs "
                           f"({[t['input_name'] for t in inputs]}) and the voice's sound gives {len(arrays)}.")
    return [(t["input_name"], np.ascontiguousarray(a), t["dtype"]) for t, a in zip(inputs, arrays)]


def token_mel_inputs(component: str, executor, mel: np.ndarray) -> List[Tuple[str, np.ndarray, str]]:
    """`bound_inputs` of a speech tokenizer: a mel and its frame count."""
    return bound_inputs(component, executor, mel, np.asarray([mel.shape[2]], np.int64))


def mean_voice(embeddings: np.ndarray) -> np.ndarray:
    """[1, D]: the mean of the windows' embeddings [N, D], of length one."""
    mean = np.asarray(embeddings, np.float32).mean(axis=0, keepdims=True)
    return mean / np.linalg.norm(mean)
