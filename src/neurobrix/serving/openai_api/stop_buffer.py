"""Streaming & non-streaming caller stop-string matcher for the OpenAI API.

Holds back at most `max(len(s)) - 1` trailing characters while streaming so a
multi-token stop sequence never leaks into an emitted delta before matching.
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple


class StopBuffer:
    def __init__(self, stop_strings: Iterable[str]) -> None:
        self._stops: Tuple[str, ...] = tuple(s for s in stop_strings if s)
        self._max_hold: int = max((len(s) - 1 for s in self._stops), default=0)
        self._pending: str = ""
        self.stopped: bool = False
        self.matched: Optional[str] = None

    @property
    def active(self) -> bool:
        return bool(self._stops)

    def _earliest_match(self, text: str) -> Tuple[int, Optional[str]]:
        best_pos = -1
        best_stop: Optional[str] = None
        for s in self._stops:
            pos = text.find(s)
            if pos != -1 and (best_pos == -1 or pos < best_pos):
                best_pos = pos
                best_stop = s
        return best_pos, best_stop

    def push(self, chunk: str) -> Tuple[str, bool]:
        if self.stopped or not chunk:
            return "", self.stopped
        if not self._stops:
            return chunk, False
        self._pending += chunk
        pos, matched = self._earliest_match(self._pending)
        if pos != -1:
            emit = self._pending[:pos]
            self._pending = ""
            self.stopped = True
            self.matched = matched
            return emit, True
        if self._max_hold <= 0:
            emit = self._pending
            self._pending = ""
            return emit, False
        if len(self._pending) > self._max_hold:
            cut = len(self._pending) - self._max_hold
            emit = self._pending[:cut]
            self._pending = self._pending[cut:]
            return emit, False
        return "", False

    def flush(self) -> str:
        if self.stopped or not self._pending:
            return ""
        emit = self._pending
        self._pending = ""
        return emit

    def truncate(self, full_text: str) -> Tuple[str, bool]:
        if not self._stops or not full_text:
            return full_text, False
        pos, matched = self._earliest_match(full_text)
        if pos != -1:
            self.stopped = True
            self.matched = matched
            return full_text[:pos], True
        return full_text, False


def make_nonstream_stopper(stops, reader):
    stopper = StopBuffer(stops)
    active_op = {"op": None}
    if not (stopper.active and reader is not None):
        return stopper, None, lambda o: active_op.__setitem__("op", o)

    def _deliver(step, n, token_id, done):
        if stopper.stopped:
            return
        for d in reader.push(token_id):
            if d.channel == "content":
                _, hit = stopper.push(d.text)
                if hit and active_op["op"] is not None:
                    active_op["op"].stop_event.set()
                    return

    return stopper, _deliver, lambda o: active_op.__setitem__("op", o)


def apply_stop_to_content(stopper: StopBuffer, content: str) -> Tuple[str, bool]:
    hit = False
    if stopper.active and content:
        content, hit = stopper.truncate(content)
    return content, (hit or stopper.stopped)
