"""The forked daemon never returns into the code of the command that forked it.

Before: on Linux, `neurobrix run` / `neurobrix chat` start a background daemon with
`ServingDaemon.start(foreground=False, exit_parent=False)`. The forked child ran `_start_serving()`
and then RETURNED up its parent's stack. Once stopped and cleaned up, the daemon process went on to run
the command's own code: `run` tried its warm path against a daemon that no longer existed, wrote
"the serving daemon ... did not answer the request" into the daemon's log and ended with code 1, still
holding its device context while it tore its interpreter down.

Now: the forked child ends its process where it served: stdout and stderr are flushed, then
`os._exit(0)` after a clean stop, `os._exit(1)` after an error (logged first). The parent's path and the
foreground path are unchanged.
"""
from __future__ import annotations

import pytest

from neurobrix.serving import server
from neurobrix.serving.server import ServingDaemon

from test_the_daemon_answers_while_it_generates import FakeEngine


class _Exited(BaseException):
    """What the stubbed `os._exit` raises: the process would end here."""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


@pytest.fixture
def forked(monkeypatch):
    """A Linux daemon whose fork is stubbed: `_daemonize_unix` answers `child` (True: this is the child),
    `_start_serving` runs `serving`, and its process exit (`os._exit`) raises `_Exited`."""
    monkeypatch.setattr(server, "IS_WINDOWS", False)
    monkeypatch.setattr(server.sys, "platform", "linux")
    exits: list[int] = []

    def _exit(code):
        exits.append(code)
        raise _Exited(code)

    monkeypatch.setattr(server.os, "_exit", _exit)

    def make(child: bool, serving=lambda: None):
        d = ServingDaemon("fake", "none", engine=FakeEngine(), idle_timeout=60)
        assert d._watchdog_exit_fn is _exit            # the daemon's process exit is os._exit
        d.daemonized = []

        def _daemonize(exit_parent=True):
            d.daemonized.append(exit_parent)
            return child

        monkeypatch.setattr(d, "_daemonize_unix", _daemonize)
        monkeypatch.setattr(d, "_start_serving", serving)
        return d

    return make, exits


def test_the_child_ends_its_process_after_a_clean_stop(forked):
    make, exits = forked
    served = []
    d = make(True, serving=lambda: served.append(True))
    with pytest.raises(_Exited):
        d.start(foreground=False, exit_parent=False)
    assert served == [True]
    assert exits == [0]


def test_the_child_ends_its_process_with_an_error_code_after_an_error(forked):
    make, exits = forked

    def _fails():
        raise RuntimeError("no weights here")

    d = make(True, serving=_fails)
    with pytest.raises(_Exited):
        d.start(foreground=False, exit_parent=False)
    assert exits == [1]


def test_the_parent_returns_to_its_caller(forked):
    make, exits = forked
    served = []
    d = make(False, serving=lambda: served.append(True))
    assert d.start(foreground=False, exit_parent=False) is None
    assert d.daemonized == [False]               # it forked, and it asked its parent side to return
    assert served == [] and exits == []


def test_the_foreground_daemon_returns_to_its_caller(forked):
    make, exits = forked
    served = []
    d = make(True, serving=lambda: served.append(True))
    assert d.start(foreground=True) is None
    assert served == [True] and exits == []


def test_the_child_writes_the_routing_measurements_before_its_process_ends(forked, monkeypatch):
    """`os._exit` skips the interpreter's exit handlers, where an expert store's routing measurements are written:
    the child writes them itself before it ends."""
    from neurobrix.core.runtime import routing_reuse
    make, exits = forked
    ran = []
    monkeypatch.setattr(routing_reuse, "write_pending", lambda *a: ran.append(len(exits)))
    d = make(True)
    with pytest.raises(_Exited):
        d.start(foreground=False, exit_parent=False)
    assert ran == [0] and exits == [0]           # the handlers ran, and before the exit


def test_a_log_that_cannot_be_flushed_is_not_a_clean_end(forked, monkeypatch):
    make, exits = forked

    class _Broken:
        def flush(self):
            raise OSError("disk full")

    d = make(True)
    monkeypatch.setattr(server.sys, "stdout", _Broken())
    with pytest.raises(_Exited):
        d.start(foreground=False, exit_parent=False)
    assert exits == [1]
