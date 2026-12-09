"""A daemon stops at SIGTERM while it is still loading its model.

Before (release gate 1 of the RC, DeepSeek-Coder-V2-Lite on a 16 GB card, 2026-12-06): the arm's deadline sent SIGTERM
while the daemon was loading. The handler stopped the operations and closed the listener, but there was no listener yet
(it is bound after the load), so it returned and the load went on; `serve()` then set the daemon running again, the
stop was lost, and the card stayed held until the next SIGTERM, about 90 s later.

Now: a SIGTERM (or SIGINT) during the load ends the process at once. The load runs on the inference worker, a thread
nothing can interrupt from outside, so the daemon says a failed ready record naming the signal, removes its socket and
pid files, and ends its process (`os._exit`, code 128 + the signal) without the interpreter's exit handlers, which
would otherwise run beside the abandoned load. A signal that arrives between the load and the listener is honoured too.

No card: the load is a fake that sleeps, in a child process that receives a real SIGTERM.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not hasattr(signal, "SIGTERM") or sys.platform == "win32",
                                reason="SIGTERM to a child process is POSIX")

LOAD_S = 120.0          # the fake load's length: far past any deadline below, so only the stop can end the child early
STOP_WITHIN_S = 15.0    # what the child is given to end after the signal

_CHILD = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from neurobrix.serving.server import ServingDaemon

    started, finished, ready = (Path(p) for p in sys.argv[1:4])

    class SlowLoad:
        family = "llm"
        tokenizer = None
        model_name = "fake"
        hardware_id = "fake-profile"
        _warm_serving = True
        _session = None

        def load(self):
            started.write_text("loading", encoding="utf-8")
            end = time.monotonic() + float(sys.argv[4])
            while time.monotonic() < end:
                time.sleep(0.05)
            finished.write_text("loaded", encoding="utf-8")

        def unload(self):
            pass

    ServingDaemon("fake", "none", engine=SlowLoad(), idle_timeout=600).start(foreground=True, ready_file=ready)
""")


@pytest.fixture
def scratch():
    d = Path(tempfile.mkdtemp(prefix="nbxs"))       # short: an AF_UNIX path holds 108 bytes
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _wait_for(path: Path, proc: subprocess.Popen, within_s: float) -> None:
    end = time.monotonic() + within_s
    while not path.exists():
        if proc.poll() is not None:
            pytest.fail(f"the child ended (rc {proc.returncode}) before {path.name}: {proc.stdout.read()}")
        if time.monotonic() > end:
            proc.kill()
            pytest.fail(f"no {path.name} within {within_s} s")
        time.sleep(0.05)


def test_a_sigterm_during_the_load_ends_the_daemon_promptly_and_says_so(scratch):
    started, finished, ready = scratch / "started", scratch / "finished", scratch / "ready.json"
    home = scratch / "home"
    home.mkdir()
    env = {**os.environ, "NEUROBRIX_HOME": str(home), "NBX_SOCKET_PATH": str(scratch / "d.sock"),
           "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.Popen([sys.executable, "-c", _CHILD, str(started), str(finished), str(ready), str(LOAD_S)],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        _wait_for(started, proc, 60.0)
        pid_file = scratch / "d.pid"                # beside the instance's socket (NBX_SOCKET_PATH)
        assert pid_file.read_text().strip() == str(proc.pid), "the daemon's pid file names another process"

        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        try:
            rc = proc.wait(STOP_WITHIN_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            pytest.fail(f"the daemon was still running {STOP_WITHIN_S} s after SIGTERM during its load: "
                        f"the signal was deferred to the end of the load")
        took = time.monotonic() - t0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    out = proc.stdout.read()

    assert rc == 128 + signal.SIGTERM, f"exit code {rc}, expected {128 + signal.SIGTERM} (128 + SIGTERM): {out}"
    assert took < STOP_WITHIN_S
    assert not finished.exists(), "the load ran to its end before the daemon stopped"
    rec = json.loads(ready.read_text(encoding="utf-8"))
    assert rec["state"] == "failed" and rec["pid"] == proc.pid
    assert "SIGTERM" in rec["error"] and "loading" in rec["error"], rec["error"]
    assert not pid_file.exists(), "the stopped daemon left its pid file"
    assert not (scratch / "d.sock").exists(), "the stopped daemon left a socket"


def test_a_signal_between_the_load_and_the_listener_is_not_lost(monkeypatch):
    """The window after the load and before `serve()`: the signal is recorded, and `serve()` does not set the daemon
    running again over it."""
    from neurobrix.serving.server import ServingDaemon
    from test_the_daemon_answers_while_it_generates import FakeEngine

    d = ServingDaemon("fake", "none", engine=FakeEngine(), idle_timeout=60)
    d._handle_signal(signal.SIGTERM, None)

    class _Listener:
        closed = False

        def settimeout(self, _):
            pass

        def accept(self):
            pytest.fail("the daemon accepted a connection after a SIGTERM")

        def close(self):
            _Listener.closed = True

    d.serve(_Listener())
    assert _Listener.closed and d._running is False
