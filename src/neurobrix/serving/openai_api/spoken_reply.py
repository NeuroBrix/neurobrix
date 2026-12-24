"""A chat reply given aloud beside its text (`modalities`, `audio`, as OpenAI names them): what the request asks, and the
part of the answer that holds the sound."""
from __future__ import annotations

import base64
import wave
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional

from neurobrix.serving.openai_api import errors

#: the forms a reply's sound is given in: the WAV file, or its samples alone (16 bits, little endian)
FORMS = ("wav", "pcm16")


class SpokenReply(NamedTuple):
    path: Path                  # where the run writes its sound, in the request's own folder
    form: str

    def sound(self) -> str:
        """The sound of the run that ended, in base64."""
        if not self.path.is_file():
            raise errors.ApiError(500, "/v1/chat/completions: the reply was not spoken", "server_error", code="engine_error")
        if self.form == "wav":
            said = self.path.read_bytes()
        else:
            with wave.open(str(self.path), "rb") as whole:
                said = whole.readframes(whole.getnframes())
        return base64.b64encode(said).decode("ascii")


def audio_part(op_id: str, created: int, sound: str, text: str) -> Dict[str, Any]:
    """The `audio` of an answer: its sound and the words it says. The server keeps no sound: it expires as it is given."""
    return {"id": f"audio_{op_id}", "data": sound, "expires_at": created, "transcript": text}


def asks_a_sound(body: Dict[str, Any]) -> bool:
    """Whether `modalities` asks the reply aloud too."""
    asked = body.get("modalities")
    if asked is None:
        return False
    if not isinstance(asked, list) or not asked or any(one not in ("text", "audio") for one in asked):
        raise errors.ApiError(400, "`modalities` is [\"text\"] or [\"text\", \"audio\"]", param="modalities")
    return "audio" in asked


def words_of(message: Dict[str, Any], where: str) -> Any:
    """What a message says: its `content`, or the words of an earlier reply given aloud, whose sound is not kept here."""
    said, aloud = message.get("content"), message.get("audio")
    if said is not None or aloud is None or message["role"] != "assistant":
        return said
    words = aloud.get("transcript") if isinstance(aloud, dict) else None
    if not isinstance(words, str):
        raise errors.ApiError(400, f"messages[{where}].audio: the server keeps no sound of an earlier reply; give its words, in "
                                   "`content` or as the `transcript` it came with", param="messages")
    return words


def is_answered_aloud(served, model: str, body: Dict[str, Any], topology: Optional[Mapping[str, Any]]) -> bool:
    """Whether the reply is asked aloud too; a model that does not speak is no server of such a request."""
    if not asks_a_sound(body):
        return False
    if "audio" not in served.supported or not ((topology or {}).get("flow") or {}).get("speech"):
        raise errors.not_served("/v1/chat/completions with audio", model, served.family, "it answers in text alone")
    return True


def read_audio(body: Dict[str, Any]) -> Dict[str, Any]:
    """The request's `audio` object, its keys known and its form one the server writes."""
    asked = body.get("audio")
    if asked is None:
        return {}
    if not isinstance(asked, dict):
        raise errors.ApiError(400, "`audio` is an object: {\"voice\": ..., \"format\": \"wav\"}", param="audio")
    for key in asked:
        if key not in ("voice", "format"):
            raise errors.unsupported(f"audio.{key}", "it reads `voice` and `format`")
    if asked.get("format") not in (None, *FORMS):
        raise errors.unsupported("audio.format", f"{' or '.join(FORMS)}: the server writes no compressed sound")
    return asked


def each_of(value: Any) -> List[Any]:
    return value if isinstance(value, list) else [value]


def _voice_file(url: str, folder: Path) -> str:
    """The path of a voice given as a data URL, written under the name its own first bytes say it is read by."""
    from neurobrix.serving.openai_api.media_params import spool_data_url
    folder.mkdir()
    path = spool_data_url(url, folder, kind="application", param="voice", default_ext=".bin")
    pickled = path.read_bytes()[:2] == b"PK"                  # what PyTorch saves is a zip archive
    return str(path.rename(folder / ("voice.pt" if pickled else "voice.safetensors")))


def voice_asked(voice: Any, spool: Path) -> str:
    """One voice of a request: a name, several between commas, a file as a data URL, or `{"mix": [names and files]}`. A
    path is never read for a client: it would be one of the server's files."""
    from neurobrix.core.module.audio.spoken_voice import is_a_file
    parts = voice.get("mix") if isinstance(voice, dict) and set(voice) == {"mix"} else [voice]
    if not isinstance(parts, list) or not parts or not all(isinstance(part, str) and part for part in parts):
        raise errors.ApiError(400, "`voice` must be a voice's name, a data URL of its file, {\"mix\": [several of them]}, or "
                                   "a list of voices, one a speaker", param="voice")
    given = []
    for part in parts:
        if part.startswith("data:"):
            given.append(_voice_file(part, spool / f"voice{len(list(spool.iterdir()))}"))
        elif any(is_a_file(name.strip()) for name in part.split(",")):
            raise errors.ApiError(400, "`voice`: the file of a voice is given as a data URL (data:...;base64,...): a path of "
                                       "the server is not read", param="voice")
        else:
            given.append(part)
    return ",".join(given)


def asked_aloud(served, model: str, body, params: Dict[str, Any], spool: Path) -> Optional[SpokenReply]:
    """The reply asked aloud (None: in text alone), `params` given what the request says of its voice and the mode that
    speaks."""
    from neurobrix.serving.openai_api.media_params import spool_data_url
    audio = read_audio(body)
    if audio.get("voice") is not None:
        params["speaker"] = voice_asked(audio["voice"], spool)
    for key in ("task", "language"):
        if body.get(key) is not None:
            params[key] = str(body[key])
    if body.get("reference_audio") is not None:
        params["reference_audio"] = str(spool_data_url(body["reference_audio"], spool, kind="audio", param="reference_audio",
                                                       default_ext=".wav", name="voice"))
    if not is_answered_aloud(served, model, body, served.package.topology):
        return None
    params.update(served.mode_arg("audio"))
    return SpokenReply(spool / "reply.wav", audio.get("format") or "wav")
