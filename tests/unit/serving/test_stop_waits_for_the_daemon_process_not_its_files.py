"""`neurobrix stop` returns once the daemon's PROCESS is gone, not only its files.

Before: `stop` asked the daemon to shut down, then polled `DaemonClient.is_running()`, which is False as
soon as the pid file or the socket file is missing. The daemon removes both in its cleanup, BEFORE its
process exits: `stop` said "Stopped the serving daemon." while the process was still alive, still holding
its device context.

Now: `stop` reads the daemon's pid before the request and waits until the files are gone AND that process
is gone. An exited process its parent has not reaped yet (a zombie) holds nothing: it counts as gone.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from neurobrix.cli.commands import serve as serve_cmd
from neurobrix.serving.client import DaemonClient

_LINUX = sys.platform.startswith("linux")


def _state(pid: int) -> str:
    stat = Path(f"/proc/{pid}/stat").read_text()
    return stat[stat.rindex(")") + 2]


def test_stop_waits_while_the_process_lives_after_its_files_are_gone(monkeypatch):
    """The daemon's files are gone at the first poll; its process lives on for a while, then exits (and,
    never reaped by this test until the end, stays a zombie). `stop` returns only after it exited."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        files = iter([True])                         # stop's own first look sees a running daemon, then no files
        monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: next(files, False)))
        monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: proc.pid))
        monkeypatch.setattr(serve_cmd, "_send_socket_shutdown", lambda: True)
        died_at = []

        def _ends():
            died_at.append(time.monotonic())
            proc.kill()                              # not reaped: on Linux it stays a zombie

        timer = threading.Timer(0.8, _ends)
        t0 = time.monotonic()
        timer.start()
        assert serve_cmd.stop_daemon(quiet=True) is True
        returned_at = time.monotonic()
        timer.join()
        assert died_at and returned_at >= died_at[0], (
            f"stop returned {returned_at - t0:.2f} s in, while the daemon process was still alive")
        assert returned_at - t0 < 5.0                # the shutdown wait, not the escalation
        if _LINUX:
            assert _state(proc.pid) == "Z"           # it returned on a zombie: a zombie counts as gone
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.skipif(not _LINUX, reason="reads the process state from /proc")
def test_a_zombie_counts_as_gone():
    """A zombie that is not this process's child: `sh` forks a short `sleep`, then becomes a long `sleep`
    that never reaps it."""
    # the short child blocks on a read of the test's pipe until the live check is done (fd 3: a background job's own
    # stdin is /dev/null in a non-interactive shell)
    proc = subprocess.Popen(["sh", "-c", "exec 3<&0; (read _ <&3; exit 0) & echo $!; exec sleep 60"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    try:
        child = int(proc.stdout.readline())
        assert DaemonClient.process_alive(child) is True
        proc.stdin.write("go\n")
        proc.stdin.flush()
        deadline = time.monotonic() + 10
        while _state(child) != "Z":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert DaemonClient.process_alive(child) is False
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stdin.close()


def test_a_live_process_is_alive_and_an_ended_one_is_gone():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    assert DaemonClient.process_alive(proc.pid) is True
    proc.kill()
    proc.wait()
    assert DaemonClient.process_alive(proc.pid) is False


def test_a_later_process_reusing_the_daemons_pid_is_not_the_daemon():
    """stop reads the daemon's start time with its pid: a process that later holds the same pid but started at another
    time is another process, so stop never waits on it nor signals it."""
    import os
    import sys
    from neurobrix.serving.client import DaemonClient
    if not os.path.isdir("/proc/self"):
        import pytest
        pytest.skip("start times are read from procfs")
    me = os.getpid()
    started = DaemonClient.process_started(me)
    assert started is not None
    assert DaemonClient.process_alive(me, started) is True
    assert DaemonClient.process_alive(me, started + "0") is False, sys.platform
