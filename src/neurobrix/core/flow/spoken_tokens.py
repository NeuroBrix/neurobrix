"""The sound of a language model that draws audio tokens: its container's codec run window by window, as its creator runs
it, along the draw for a request that listens to its sound as it is made, else after the last token. The windows are the
same ones either way, and so are the samples.

A branch gives three steps: one window through the codec (`_codec_sound`), a sound read back (`_host_sound`) and the sounds
joined (`_joined`)."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence

from neurobrix import decode_progress
from neurobrix.core.flow.audio_utils import AudioTokenCodec, CodeReader, audio_token_codec


class SpokenTokens:
    """The windows of one request spoken so far, and how many of its tokens they were read from."""

    def __init__(self, codec: AudioTokenCodec, sound_of: Callable[[AudioTokenCodec, Dict[str, List[int]]], Any],
                 host: Callable[[Any], Any]) -> None:
        self.codec, self.sounds, self.read = codec, [], 0
        self._codes, self._sound_of, self._host = CodeReader(codec), sound_of, host

    def follow(self, ids: Sequence[int]) -> None:
        """Speak what `ids`, the tokens drawn after those already read, complete."""
        for token in ids:
            self.read += 1
            window = self._codes.push(token)
            if window is not None:
                self.speak(window)

    def speak(self, window: Dict[str, List[int]]) -> None:
        self.sounds.append(decode_progress.emit_sound(self._sound_of(self.codec, window), self._host))

    def along(self, steps: Iterable[Any], drawn_since: Callable[[int], Sequence[int]]) -> Iterator[Any]:
        """`steps`, each one's tokens spoken before the next is drawn."""
        for step in steps:
            self.follow(drawn_since(self.read))
            yield step


class SpeaksItsTokens:
    """What a text decoder adds for a container whose tokens are sound; nothing for any other."""

    _speaker: Optional[SpokenTokens] = None

    def _speaking(self, steps: Iterable[Any], generator: Any) -> Iterable[Any]:
        """The decode's steps, with the sound of their tokens made along them where the request listens to it."""
        self._speaker = self._new_speaker() if decode_progress.sound_is_heard() else None
        return steps if self._speaker is None else self._speaker.along(steps, generator.generated_since)

    def _new_speaker(self) -> Optional[SpokenTokens]:
        pkg = self.ctx.pkg
        codec = audio_token_codec(pkg.defaults, pkg.topology, self.ctx.executors, pkg.manifest.get("model_name") or "")
        if codec is None:
            return None
        self._ensure_weights_loaded(codec.component)
        return SpokenTokens(codec, self._codec_sound, self._host_sound)

    def _window_of_a_shadow(self, codec: AudioTokenCodec) -> Optional[Dict[str, List[int]]]:
        """The one window a census runs, which draws no audio token; None for a request."""
        return None

    def _decode_audio_tokens(self, generated_tokens: Any) -> None:
        """Speak what the draw left unspoken and bind the whole sound as `global.output_audio`. A container that draws no
        audio token leaves here at once."""
        speaker, self._speaker = self._speaker or self._new_speaker(), None
        if speaker is None:
            return
        ids = generated_tokens.tolist() if hasattr(generated_tokens, "tolist") else list(generated_tokens)
        if shadow := self._window_of_a_shadow(speaker.codec):
            speaker.speak(shadow)
        else:
            speaker.follow(ids[speaker.read:])
        if not speaker.sounds:
            raise RuntimeError(f"ZERO FALLBACK: the {len(ids)} generated tokens hold no window of "
                               f"{speaker.codec.window_frames} audio frames the codec can decode: there is no sound to give.")
        self.ctx.variable_resolver.resolved["global.output_audio"] = self._joined(speaker.sounds)
