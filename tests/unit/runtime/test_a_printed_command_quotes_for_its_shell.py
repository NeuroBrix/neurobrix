"""A command the engine prints or records is one line a person can paste into the shell of the machine it runs on:
POSIX quoting off Windows, Windows quoting on Windows; every printed command goes through `printable`."""
import shlex
import subprocess
from pathlib import Path


from neurobrix.core.runtime import command_line
from neurobrix.core.runtime.command_line import printable

CMD = ["C:/Program Files/uv/uv.exe", "pip", "install", "torch==2.14.0", "--index-url", "https://x/whl/cpu",
       'a "quoted" arg', ""]


def test_posix_quoting_off_windows(monkeypatch):
    monkeypatch.setattr(command_line.sys, "platform", "linux")
    line = printable(CMD)
    assert line == shlex.join(CMD) and shlex.split(line) == CMD


def test_windows_quoting_on_windows(monkeypatch):
    monkeypatch.setattr(command_line.sys, "platform", "win32")
    line = printable(CMD)
    assert line == subprocess.list2cmdline(CMD)
    assert line.startswith('"C:/Program Files/uv/uv.exe" ') and "'" not in line   # no POSIX single quotes on Windows
    assert line.endswith(' ""')                                                     # an empty argument survives


def test_every_printed_setup_command_goes_through_printable():
    """The lines a person pastes go through `printable`, never `shlex.join`; drift's RECORD of what ran stays
    shlex-quoted (it is replayed with shlex.split, tests/unit/tools/test_a_recorded_command_can_be_replayed.py)."""
    src = Path(command_line.__file__).resolve().parents[2]
    for rel in ("cli/commands/setup.py", "core/runtime/python_provision.py", "pytorch/core/runtime/setup_resolver.py",
                "triton/core/runtime/setup_resolver.py",
                "cli/commands/drift.py"):
        text = (src / rel).read_text()
        assert "printable(" in text, rel
        assert "shlex.join" not in text or rel == "cli/commands/drift.py", rel
