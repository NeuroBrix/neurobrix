"""A chat reply given aloud beside its text (`modalities`, `audio`, as OpenAI names them): what the request asks, and the
part of the answer that holds the sound."""
from __future__ import annotations

import base64
import wave
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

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


def why_not_spoken(modes: List[str], topology: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why a model of these `modes` gives no reply aloud, None for one that does."""
    if "audio" in modes and ((topology or {}).get("flow") or {}).get("speech"):
        return None
    return "it answers in text alone"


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
