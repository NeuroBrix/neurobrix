"""The conversation a model that sees or hears is asked to answer, for both branches: its turns in order, each a role and
what is said in it - a text, or its parts, every image, video and sound where the user put it.

A turn is the message a chat template reads: `{"role", "content"}`, and of an assistant or a tool `tool_calls`,
`tool_call_id`, `name`, `reasoning_content`. `content` is a text, or a list of `{"type": "text", "text"}` and
`{"type": "image" | "video" | "audio", "path"}`, a video heard with its own sound carrying `heard`, the stretches of it
(`core/module/vision/heard_video`); a text stays a text and parts stay parts, which some templates write
differently. A request states its turns (`global.messages`), or a prompt with its media: one turn of the user, in the
order the container's creator asks for. Host values only: no tensor of a branch.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.tokenizer.chat_template import request_turns

#: the request's variable that holds its turns
MESSAGES = "global.messages"
#: what a model sees, and with what it hears
SEEN = ("image", "video")
MEDIA = (*SEEN, "audio")
ROLES = ("system", "user", "assistant", "tool")
_OF_A_TURN = ("tool_calls", "tool_call_id", "name", "reasoning_content")


class ConversationRefused(ValueError):
    """A conversation the engine or the model's own chat template does not take: the request's fault, said by name."""
    api_code = "invalid_conversation"


def _checked_part(part: Any, where: str) -> Dict[str, str]:
    kind = part.get("type") if isinstance(part, Mapping) else None
    if kind == "text" and isinstance(part.get("text"), str):
        return {"type": "text", "text": part["text"]}
    if kind in MEDIA and part.get("path"):
        heard = {"heard": part["heard"]} if kind == "video" and "heard" in part else {}
        return {"type": kind, "path": str(part["path"]), **heard}
    raise ConversationRefused(f"{where} holds {part!r}: a part is {{type: text, text}} or {{type: image, video or audio, "
                              f"path}}.")


def checked(messages: Any) -> List[Dict[str, Any]]:
    """`messages` as turns, each with its role and its content; anything else is refused by the place it stands at."""
    if not isinstance(messages, (list, tuple)) or not messages:
        raise ConversationRefused("a conversation is a list of messages, one at least.")
    turns = []
    for i, message in enumerate(messages):
        where = f"messages[{i}]"
        if not isinstance(message, Mapping) or message.get("role") not in ROLES:
            raise ConversationRefused(f"{where} needs a role among {', '.join(ROLES)}.")
        content = message.get("content")
        if isinstance(content, (list, tuple)):
            content = [_checked_part(part, f"{where}.content") for part in content]
        elif content is None:
            content = ""
        elif not isinstance(content, str):
            raise ConversationRefused(f"{where}.content is a text or a list of parts.")
        turns.append({"role": message["role"], "content": content,
                      **{name: message[name] for name in _OF_A_TURN if message.get(name) is not None}})
    if turns[-1]["role"] not in ("user", "tool"):
        raise ConversationRefused(f"the last message is of role {turns[-1]['role']}: there is nothing to answer.")
    return turns


def stated(messages: Any) -> List[Dict[str, Any]]:
    """The turns of a request that states them: a list, or a JSON file that holds it (alone, or under "messages"); a
    relative path in the file is read from the file's own folder."""
    if isinstance(messages, (list, tuple)):
        return checked(messages)
    path = Path(messages)
    try:
        held = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConversationRefused(f"--messages {str(messages)!r}: {error}") from error
    turns = checked(held.get("messages") if isinstance(held, Mapping) else held)
    for part in media_of(turns):
        part["path"] = str(path.parent / part["path"])          # an absolute path stays as it is
    return turns


def media_of(messages: Sequence[Mapping[str, Any]], *senses: str) -> List[Dict[str, str]]:
    """The images, videos and sounds of `messages`, or those of `senses` alone, in the order they are met."""
    wanted = senses or MEDIA
    return [part for message in messages if isinstance(message["content"], list)
            for part in message["content"] if part["type"] in wanted]


class SaidIn(str):
    """The path of a sound of a conversation; `turn`, the place of the message it stands in (None: heard by itself). The
    sound of a video (`of_a_video`) may be a `span` of it, in seconds, `last` for the one its end is in."""
    turn: Optional[int]
    of_a_video: bool
    span: Optional[Tuple[float, float]]
    last: bool

    def __new__(cls, path: str, turn: Optional[int], of_a_video: bool, span: Optional[Tuple[float, float]], last: bool) -> "SaidIn":
        said = super().__new__(cls, path)
        said.turn, said.of_a_video, said.span, said.last = turn, of_a_video, span, last
        return said

    def by_itself(self) -> "SaidIn":
        """The same sound, said in no message."""
        return SaidIn(self, None, self.of_a_video, self.span, self.last)


def sounds_said(messages: Sequence[Mapping[str, Any]]) -> List[SaidIn]:
    """The sounds of `messages`, in the order they are met, those of a video at its place."""
    said = []
    for turn, message in enumerate(messages):
        for part in media_of([message], "video", "audio"):
            if part["type"] == "audio":
                said.append(SaidIn(part["path"], turn, False, None, False))
            else:
                spans = part.get("heard", ())
                said += [SaidIn(part["path"], turn, True, span, i == len(spans) - 1) for i, span in enumerate(spans)]
    return said


def sounds_of(asked: Mapping[str, Any]) -> List[str]:
    """The sounds a request (its variables) gives to listen to, in order."""
    if asked.get(MESSAGES):
        return list(sounds_said(asked[MESSAGES]))
    return [str(asked["global.audio_path"])] if asked.get("global.audio_path") else []


def system_text(asked: Mapping[str, Any]) -> Optional[str]:
    """The system text a request opens with, None for one that gives none."""
    if not asked.get(MESSAGES):
        return asked.get("global.system")
    first = asked[MESSAGES][0]
    if first["role"] != "system":
        return None
    content = first["content"]
    if not isinstance(content, str):
        if any(part["type"] != "text" for part in content):
            raise ConversationRefused("a system message is a text; its media go in a user's.")
        content = "".join(part["text"] for part in content)
    return content


def is_a_sound_alone(asked: Mapping[str, Any]) -> bool:
    """Whether a request is one sound and nothing said about it: no text, no system text, no earlier turn, no tool."""
    if asked.get("global.tools"):
        return False
    if not asked.get(MESSAGES):
        return bool(asked.get("global.audio_path")) and not any(
            str(asked.get(name) or "").strip() for name in ("global.prompt", "global.system"))
    first, *others = asked[MESSAGES]
    if others or first["role"] != "user" or isinstance(first["content"], str):
        return False
    said = [part for part in first["content"] if part["type"] != "text" or part["text"].strip()]
    return [part["type"] for part in said] == ["audio"]


def prompt_parts(order: Sequence[str], where: str, prompt: str, media: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    """The parts of a turn made of a `prompt` and `media`, in the creator's `order` of the senses and the text (`where`
    the container states it). A video stands where an image does."""
    spots = ["image" if part["type"] in SEEN else "audio" for part in media]
    if len(set(order)) != len(order) or not set(order) <= {"image", "audio", "text"} or not {*spots, "text"} <= set(order):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'prompt_order' = {list(order)}; it names the text and "
                              f"each sense the model reads once, {sorted(set(spots))} among them for this request.")
    return [part for name in order for part in
            ([{"type": "text", "text": prompt}] if name == "text" else
             [dict(part) for part, spot in zip(media, spots) if spot == name])]


def one_turn(order: Sequence[str], where: str, prompt: str, media: Sequence[Mapping[str, str]],
             system: Optional[str] = None) -> List[Dict[str, Any]]:
    """The conversation of a request that is a `prompt` with its `media`, in the creator's `order`, after its `system`
    text."""
    content = prompt_parts(order, where, prompt, media) if media else prompt
    return request_turns(content, system)


def user_turn(text: str, media: Sequence[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    """One user turn: plain text when `media` is empty, else the media parts followed by the text."""
    return {"role": "user", "content": [*media, {"type": "text", "text": text}] if media else text}


def assistant_turn(result: Mapping[str, Any]) -> Dict[str, Any]:
    """One assistant turn recorded from a reply dict: its `content` (else `text`) and `reasoning_content` if any."""
    answer: Dict[str, Any] = {"role": "assistant", "content": result.get("content", result.get("text", ""))}
    if result.get("reasoning_content"):
        answer["reasoning_content"] = result["reasoning_content"]
    return answer


def play_kept_turn(turns: List[Dict[str, Any]], said: Dict[str, Any], answer_fn) -> Any:
    """Play one turn of a kept conversation (`cli/commands/chat._KeptChat` and `cli/commands/run.play_turns`):
    pass `[*turns, said]` to `answer_fn`; only on success append `said` and `assistant_turn(result)` to `turns`."""
    result = answer_fn([*turns, said])
    turns.extend([said, assistant_turn(result)])
    return result
