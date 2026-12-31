"""`neurobrix stop` is answered on the socket and the daemon's process ends by itself, on both branches.

Before: the shutdown released the model component by component, each with a collection of the whole process, before it
answered. That lasted longer than the client waits for the answer (3 s), so the socket request counted as failed, then
the process tore its interpreter down object by object: SIGTERM, 3 more seconds, SIGKILL. `serve` ended with -9.

Now: the shutdown closes what a stop owes (the engine's stores) and answers; the process runs its exit handlers and
ends, and its end gives the card back whole. The daemon here is a real process started by the real `serve` command,
with an engine as slow to release as a real one.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

SRC = os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")

DAEMON = textwrap.dedent("""
    import atexit, functools, sys, time
    from pathlib import Path
    from types import SimpleNamespace
    import neurobrix.cli.commands.serve as serve_cmd
    from neurobrix.serving import server
    home, ready = Path(sys.argv[1]), sys.argv[2]

    class Slow:
        model_name, hardware_id, mode, max_context, is_loaded = "fake", "none", "triton", None, True
        family, _warm_serving = "fake", True
        def load(self): atexit.register((home / "exit_handlers").write_text, "")   # as a library it loads does
        def sync_devices(self): pass
        def get_status(self): return {"loaded": True}
        def one_name(self): return "fake"
        def context_line(self): return ""
        def close(self): (home / "closed").write_text("")
        def unload(self):
            self.close()
            time.sleep(6)            # a collection per component

    class Graph:
        def __del__(self, sleep=time.sleep): sleep(20)      # freed by the interpreter's teardown

    graph = Graph()
    server.ServingDaemon = functools.partial(server.ServingDaemon, engine=Slow())
    server.ServingDaemon.func._resolve_hardware = lambda self: None
    serve_cmd._resolve_serve_mode = lambda args: "triton"
    import neurobrix.cli.utils as utils
    utils.resolve_model_arg = lambda m: m
    serve_cmd.cmd_serve(SimpleNamespace(model="fake", hardware=None, timeout=600, foreground=True, ready_file=ready))
""")


@pytest.mark.skipif(sys.platform == "win32", reason="the stop escalation read here is the POSIX one")
def test_the_socket_request_alone_ends_the_daemon(tmp_path):
    import shutil
    import tempfile
    home = tempfile.mkdtemp(prefix="nbxe")          # short: an AF_UNIX path has 104 characters at most
    ready = tmp_path / "ready"
    env = {**os.environ, "NEUROBRIX_HOME": home, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", "")}
    log = open(tmp_path / "log", "wb+")
    daemon = subprocess.Popen([sys.executable, "-c", DAEMON, str(tmp_path), str(ready)], env=env,
                              stdout=log, stderr=log)
    try:
        deadline = time.monotonic() + 90
        while not ready.exists():
            assert daemon.poll() is None and time.monotonic() < deadline, (tmp_path / "log").read_text()
            time.sleep(0.05)
        assert '"state":"ready"' in ready.read_text(), (tmp_path / "log").read_text()
        # the test reaps its child at once, as the shell that started `serve` does: a zombie is still a process
        import threading
        threading.Thread(target=daemon.wait, daemon=True).start()
        stop = subprocess.run([sys.executable, "-c", "import sys; from neurobrix.cli.commands.serve import stop_daemon;"
                               "sys.exit(not stop_daemon())"], env=env, capture_output=True, text=True, timeout=60)
        said = stop.stdout + stop.stderr
        assert stop.returncode == 0 and "Stopped the serving daemon." in said, said
        assert "still alive" not in said and "killed" not in said, said
        assert daemon.wait(10) == 0, (tmp_path / "log").read_text()
        assert (tmp_path / "closed").exists(), "the engine's stores were not closed"
        assert (tmp_path / "exit_handlers").exists(), "the exit handlers did not run"
    finally:
        if daemon.poll() is None:
            daemon.kill()
        log.close()
        shutil.rmtree(home, ignore_errors=True)


def test_an_engine_closes_its_kv_tier_at_a_stop():
    from neurobrix.serving.engine import InferenceEngine
    closed = []
    engine = object.__new__(InferenceEngine)
    engine._executor = SimpleNamespace(kv_tier=SimpleNamespace(close=lambda: closed.append(True)))
    engine.close()
    assert closed == [True]
    engine._executor.kv_tier = None
    engine.close()
    engine._executor = None
    engine.close()
    assert closed == [True]


def test_an_unload_closes_what_a_stop_closes(monkeypatch):
    from neurobrix.serving.engine import InferenceEngine

    class _Closed(Exception):
        pass

    def close(self):
        raise _Closed

    monkeypatch.setattr(InferenceEngine, "close", close)
    with pytest.raises(_Closed):
        object.__new__(InferenceEngine).unload()


def test_the_end_of_the_process_writes_the_log_before_it_exits(monkeypatch):
    import logging

    from neurobrix.serving.server import ServingDaemon
    did = []
    daemon = object.__new__(ServingDaemon)
    daemon._watchdog_exit_fn = lambda code: did.append(("exit", code))
    monkeypatch.setattr(logging, "shutdown", lambda: did.append("log"))
    monkeypatch.setattr(ServingDaemon, "_close_forked_child", lambda self, code: did.append("flushed") or code)
    daemon.end_process()
    assert did == ["log", "flushed", ("exit", 0)]


def _serve(monkeypatch, foreground, start):
    """`cmd_serve` with a daemon whose `start` is given; what it did, then what its exit handlers did."""
    import atexit

    import neurobrix.cli.commands.serve as serve_cmd
    import neurobrix.serving.client as client_mod
    import neurobrix.serving.server as server_mod
    did, handlers = [], []

    class _Daemon:
        def __init__(self, **kw): pass
        def start(self, **kw): did.append("start"); start()
        def end_process(self): did.append("end")

    def resolved(model):
        did.append(f"{len(handlers)} handler")
        return model

    monkeypatch.setattr(atexit, "register", handlers.append)
    monkeypatch.setattr(client_mod.DaemonClient, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(serve_cmd, "_resolve_serve_mode", lambda _a: "compiled")
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", resolved)
    monkeypatch.setattr(server_mod, "ServingDaemon", _Daemon)
    try:
        serve_cmd.cmd_serve(SimpleNamespace(model="m", hardware=None, timeout=60, foreground=foreground))
    except RuntimeError as exc:
        did.append(str(exc))
    [h() for h in handlers]
    return did


def test_a_foreground_daemon_ends_its_process_as_the_last_exit_handler(monkeypatch):
    """Registered before anything the command loads: exit handlers run last-in first-out."""
    assert _serve(monkeypatch, True, lambda: None) == ["1 handler", "start", "end"]


def test_a_background_start_returns_to_its_caller(monkeypatch):
    assert _serve(monkeypatch, False, lambda: None) == ["0 handler", "start"]


def test_a_daemon_that_could_not_serve_leaves_the_process_its_own_exit_code(monkeypatch):
    def refused():
        raise RuntimeError("refused")
    assert _serve(monkeypatch, True, refused) == ["1 handler", "start", "refused"]
