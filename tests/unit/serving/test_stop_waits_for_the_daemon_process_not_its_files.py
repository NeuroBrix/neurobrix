"""`neurobrix stop` returns once the daemon's PROCESS is gone, not only its files — and not only its main thread.

Before: `stop` asked the daemon to shut down, then polled `DaemonClient.is_running()`, which is False as
soon as the pid file or the socket file is missing. The daemon removes both in its cleanup, BEFORE its
process exits: `stop` said "Stopped the serving daemon." while the process was still alive, still holding
its device context.

Now: `stop` reads the daemon's pid before the request and waits until the files are gone AND that process
is gone. An exited process its parent has not reaped yet (a zombie) holds nothing: it counts as gone. Its main thread
reading Z in /proc/<pid>/stat is not that: another thread of the process may still run (and hold the model's memory);
the process has exited once no thread of it runs.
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


# A fake daemon: on the shutdown request (a line on its stdin) its main thread ends first, as the main thread of an
# exiting process can end before its other threads do; another thread of its process lives on for a moment (where an
# exiting daemon releases the device context and the host memory of a large model: seconds on a 35 GB model, its pid
# already gone from its files and its main thread already a zombie), then ends the process.
_FAKE_DAEMON = r"""
import ctypes, os, platform, sys, threading, time
NR_EXIT = {"x86_64": 60, "aarch64": 93}[platform.machine()]
sys.stdin.readline()
def _lingers():
    time.sleep(float(sys.argv[1]))
    os._exit(0)
threading.Thread(target=_lingers).start()
ctypes.CDLL(None).syscall(NR_EXIT, 0)
"""


@pytest.mark.skipif(not (_LINUX and __import__("platform").machine() in ("x86_64", "aarch64")),
                    reason="ends the fake daemon's main thread alone through the Linux exit system call")
def test_stop_waits_while_a_thread_of_the_daemon_outlives_its_main_thread(monkeypatch):
    """The daemon's main thread has ended (its pid then reads as a zombie in /proc/<pid>/stat) while another thread of
    its process still runs: the process has not exited. `stop` returns only once the whole process has: its parent
    (this test) can then collect its exit status."""
    proc = subprocess.Popen([sys.executable, "-c", _FAKE_DAEMON, "1.5"], stdin=subprocess.PIPE, text=True)
    try:
        files = iter([True])                         # stop's own first look sees a running daemon, then no files
        monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: next(files, False)))
        monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: proc.pid))

        def _shutdown():
            proc.stdin.write("shutdown\n")
            proc.stdin.flush()
            deadline = time.monotonic() + 5
            while _state(proc.pid) != "Z":           # the main thread has ended; another thread still runs
                assert time.monotonic() < deadline
                time.sleep(0.01)
            return True

        monkeypatch.setattr(serve_cmd, "_send_socket_shutdown", _shutdown)
        t0 = time.monotonic()
        assert serve_cmd.stop_daemon(quiet=True) is True
        returned_at = time.monotonic() - t0
        assert proc.poll() is not None, (
            f"stop returned {returned_at:.2f} s in, while a thread of the daemon process was still running")
        assert returned_at < 5.0                     # the shutdown wait, not the escalation
    finally:
        proc.kill()
        proc.wait()
        proc.stdin.close()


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
