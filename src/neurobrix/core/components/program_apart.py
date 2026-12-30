"""A program of another author, run in a process of its own and asked in JSON, one object a line: what it is asked
(`ask`) and what it answers. It is opened once and ends with its caller's object. The engine's own process never loads
it; its script (`misaki_process`, `language_process`, `stress_process`) imports nothing of neurobrix. Pure Python."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

#: how long the process is left to end by itself, once nothing more is asked of it
FAREWELL = 5.0
#: maximum trailing stderr bytes included in an error message when the child ends or times out
STDERR_TAIL_BYTES = 2048


def _listen(lines, answers: queue.Queue) -> None:
    for line in lines:
        answers.put(line)
    answers.put(None)


def _ended(process: subprocess.Popen, folder: tempfile.TemporaryDirectory) -> None:
    """The process ends when it is asked nothing more, killed if it does not; what its programs wrote goes with it."""
    try:
        process.stdin.close()
    except OSError:
        pass                                         # it has ended before its last question was read
    try:
        process.wait(FAREWELL)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    folder.cleanup()


class ProgramApart:
    """The process of `command`. Its programs run and write in a folder of its own, never in a shared one
    nor in the one the engine was called from: a path they are given is whole. `name` is what a refusal
    calls it, `remedy` what makes it run again, `patience` how long an answer is waited for."""

    def __init__(self, command: Sequence[str], name: str, remedy: str, patience: float):
        self._name, self._remedy, self._patience, self._answers = name, remedy, patience, queue.Queue()
        self._stderr_tail = ""
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        folder = tempfile.TemporaryDirectory(prefix="neurobrix-program-")
        self._stderr_path = Path(folder.name) / "stderr.log"
        stderr_fh = open(self._stderr_path, "wb")
        try:
            self._process = subprocess.Popen([str(part) for part in command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=stderr_fh, text=True, encoding="utf-8", cwd=folder.name, **flags,
                                             env={**os.environ, **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), folder.name)})
        except BaseException:
            stderr_fh.close()
            folder.cleanup()
            raise
        stderr_fh.close()
        self.close = weakref.finalize(self, _ended, self._process, folder)
        threading.Thread(target=_listen, args=(self._process.stdout, self._answers), daemon=True).start()

    def ask(self, question: Mapping[str, Any]) -> Dict[str, Any]:
        try:
            if self.is_open:
                self._process.stdin.write(json.dumps(question) + "\n")
                self._process.stdin.flush()
        except OSError:
            pass                                     # it has ended: what it said last is read below
        return self.answer()

    def _read_stderr_tail(self) -> str:
        try:
            with open(self._stderr_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - STDERR_TAIL_BYTES))
                self._stderr_tail = fh.read().decode("utf-8", errors="replace").strip()
        except OSError:
            pass
        return self._stderr_tail

    def answer(self) -> Dict[str, Any]:
        """What it says next, for a program that speaks before it is asked."""
        try:
            line = self._answers.get(timeout=self._patience)
        except queue.Empty:
            detail = self._read_stderr_tail()
            self.close()
            suffix = f" stderr: {detail}" if detail else ""
            raise RuntimeError(f"ZERO FALLBACK: {self._name} did not answer in {self._patience:.0f} seconds.{suffix}") from None
        if line is None:
            self._answers.put(None)                  # the next question is told the same
            code = self._process.wait()
            detail = self._read_stderr_tail()
            self.close()
            suffix = f" stderr: {detail}" if detail else ""
            raise RuntimeError(f"ZERO FALLBACK: {self._name} ended (exit code {code}); it needs {self._remedy}.{suffix}")
        answer = json.loads(line)
        if "refused" in answer:
            raise RuntimeError(f"ZERO FALLBACK: {self._name} refused: {answer['refused']}")
        return answer

    @property
    def is_open(self) -> bool:
        return self._process.poll() is None


def script_beside(module_file: str, script: str) -> list:
    """The command that runs `script`, beside the module that asks it, with the engine's own Python."""
    return [sys.executable, str(Path(module_file).absolute().with_name(script))]
