"""Unit tests for `neurobrix stop` lifecycle in `cli/commands/serve.py`.

Covers:
  1. Acknowledged daemon taking a long time (120 s simulated) to release memory after removing
     its instance files: `stop_daemon` waits without a cap, emits periodic status lines, sends
     zero signals, emits no "killed" warning, and returns True.
  2. `_send_socket_shutdown` configures the socket timeout from `serving_settings()`
     (`2 * cancel_ack_timeout_s + drain_timeout_s`), never a hardcoded 3.0 s, and propagates
     configuration errors (ZERO FALLBACK).
  3. Ctrl-C (`KeyboardInterrupt`) while waiting for an acknowledged daemon to release memory:
     zero signals sent, honest message printed, returns False (and `cmd_stop` exits 1).
  4. Unresponsive daemon that never answers the socket and never removes its files: escalates
     to SIGTERM then SIGKILL, cleans up instance files, waits for the OS to reap the process
     with honest periodic status lines, and never prints "kill it by hand: kill -9" (including
     on Ctrl-C during post-SIGKILL reaping).
  5. Daemon that removes its files after SIGTERM: switches to uncapped memory-release wait
     without sending SIGKILL.
  6. Race where the daemon has already removed its files when `_send_socket_shutdown()` fails:
     zero signals sent, waits for process exit without a cap.
"""
from __future__ import annotations

import logging
import os
import signal
import time
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands import serve as serve_cmd
from neurobrix.serving import operations as ops_mod
from neurobrix.serving.client import DaemonClient


class _FakeClock:
    """Deterministic monotonic clock driven by `sleep(dt)` without real waiting."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []
        self._on_sleep = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.sleeps.append(dt)
        self.now += dt
        if self._on_sleep is not None:
            self._on_sleep(self.now)


def _patch_clock(monkeypatch, clock: _FakeClock) -> None:
    monkeypatch.setattr(time, "monotonic", clock.monotonic)
    monkeypatch.setattr(time, "sleep", clock.sleep)


def test_acknowledged_daemon_slow_memory_release_waits_without_cap_or_signal(
    monkeypatch, capsys, caplog
):
    """A daemon that acknowledges shutdown, removes its files, and takes 120 s to release memory
    is waited on without a cap, receives zero signals, produces no killed warning, and emits
    periodic status lines before returning True."""
    clock = _FakeClock(start=0.0)
    _patch_clock(monkeypatch, clock)

    state = {"files_present": True}
    kills: list[tuple[int, int]] = []
    cleanups: list[tuple] = []

    monkeypatch.setattr(
        ops_mod,
        "serving_settings",
        lambda: {"cancel_ack_timeout_s": 120, "drain_timeout_s": 30},
    )
    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: state["files_present"]))
    monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: 4242))
    monkeypatch.setattr(DaemonClient, "process_started", staticmethod(lambda pid: "start-4242"))
    monkeypatch.setattr(
        DaemonClient,
        "process_alive",
        staticmethod(lambda pid, started=None: clock.now < 120.0),
    )

    def _ack_shutdown():
        state["files_present"] = False
        return True

    monkeypatch.setattr(serve_cmd, "_send_socket_shutdown", _ack_shutdown)
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))
    monkeypatch.setattr(
        serve_cmd, "_cleanup_daemon_files", lambda s, p: cleanups.append((s, p))
    )

    with caplog.at_level(logging.WARNING, logger=serve_cmd.__name__):
        assert serve_cmd.stop_daemon(quiet=False) is True

    out = capsys.readouterr().out
    assert kills == [], f"expected 0 signals for acknowledged daemon, got {kills}"
    assert "killed" not in out.lower()
    assert not any("killed" in rec.message.lower() for rec in caplog.records)
    assert "Waiting for the serving daemon (PID 4242) to release its memory (5 s)..." in out
    assert "Waiting for the serving daemon (PID 4242) to release its memory (115 s)..." in out
    assert "Stopped the serving daemon." in out
    assert clock.now >= 120.0


def test_send_socket_shutdown_uses_serving_settings_timeout(monkeypatch):
    """`_send_socket_shutdown` sets the socket timeout to `2 * cancel_ack_timeout_s + drain_timeout_s`
    from `serving_settings()`, never a hardcoded 3.0 s."""
    recorded_timeouts: list[float] = []
    events: list[str] = []

    class _FakeSock:
        def settimeout(self, t: float) -> None:
            recorded_timeouts.append(t)

    class _FakeClient:
        def __init__(self) -> None:
            self._sock = _FakeSock()

        def connect(self) -> None:
            events.append("connect")

        def shutdown(self) -> None:
            events.append("shutdown")

        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr(
        ops_mod,
        "serving_settings",
        lambda: {"cancel_ack_timeout_s": 75, "drain_timeout_s": 20},
    )
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient", _FakeClient)

    assert serve_cmd._send_socket_shutdown() is True
    assert recorded_timeouts == [170.0]
    assert events == ["connect", "shutdown", "close"]


def test_send_socket_shutdown_uses_real_system_yml_settings(monkeypatch):
    """With the real `config/system.yml`, the timeout equals `2 * cancel_ack_timeout_s + drain_timeout_s`
    and is strictly greater than the old hardcoded 3.0 s."""
    real_settings = ops_mod.serving_settings()
    expected = 2.0 * float(real_settings["cancel_ack_timeout_s"]) + float(real_settings["drain_timeout_s"])
    assert expected > 3.0

    recorded_timeouts: list[float] = []

    class _FakeSock:
        def settimeout(self, t: float) -> None:
            recorded_timeouts.append(t)

    class _FakeClient:
        def __init__(self) -> None:
            self._sock = _FakeSock()

        def connect(self) -> None:
            pass

        def shutdown(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr("neurobrix.serving.client.DaemonClient", _FakeClient)

    assert serve_cmd._send_socket_shutdown() is True
    assert recorded_timeouts == [expected]


def test_send_socket_shutdown_does_not_swallow_missing_serving_settings(monkeypatch):
    """Missing keys in `config/system.yml` must surface their ZERO FALLBACK error, never be swallowed."""
    def _boom():
        raise RuntimeError("ZERO FALLBACK: missing serving.cancel_ack_timeout_s")

    monkeypatch.setattr(ops_mod, "serving_settings", _boom)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        serve_cmd._send_socket_shutdown()


def test_ctrl_c_during_acknowledged_memory_release_prints_honest_message_without_signal(
    monkeypatch, capsys
):
    """Interrupting the post-ack memory-release wait with Ctrl-C sends zero signals, prints an
    honest status message, and returns False (`cmd_stop` exits 1)."""
    clock = _FakeClock(start=0.0)
    _patch_clock(monkeypatch, clock)

    def _interrupt_after_12s(now: float) -> None:
        if now >= 12.0:
            raise KeyboardInterrupt()

    clock._on_sleep = _interrupt_after_12s

    state = {"files_present": True}
    kills: list[tuple[int, int]] = []

    monkeypatch.setattr(
        ops_mod,
        "serving_settings",
        lambda: {"cancel_ack_timeout_s": 120, "drain_timeout_s": 30},
    )
    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: state["files_present"]))
    monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: 5151))
    monkeypatch.setattr(DaemonClient, "process_started", staticmethod(lambda pid: "start-5151"))
    monkeypatch.setattr(DaemonClient, "process_alive", staticmethod(lambda pid, started=None: True))

    def _ack_shutdown():
        state["files_present"] = False
        return True

    monkeypatch.setattr(serve_cmd, "_send_socket_shutdown", _ack_shutdown)
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))

    with pytest.raises(SystemExit) as exc_info:
        serve_cmd.cmd_stop(SimpleNamespace())
    assert exc_info.value.code == 1

    out = capsys.readouterr().out
    assert kills == [], f"expected 0 signals on Ctrl-C, got {kills}"
    assert (
        "The serving daemon (PID 5151) has closed its endpoint and is still releasing its memory in the background."
        in out
    )
    assert "SIGKILL" not in out
    assert "kill -9" not in out


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="POSIX SIGKILL escalation path")
def test_unresponsive_daemon_escalates_sigterm_then_sigkill_and_waits_for_os_reap(
    monkeypatch, capsys, caplog
):
    """A hung daemon that never answers the socket and never removes its files receives SIGTERM,
    then SIGKILL after `drain_timeout_s`, has its files cleaned up, and is waited on until the OS
    reaps its PID without ever printing `kill it by hand: kill -9`."""
    clock = _FakeClock(start=0.0)
    _patch_clock(monkeypatch, clock)

    kills: list[tuple[int, int]] = []
    cleanups: list[tuple] = []
    sigkill_time: list[float] = []

    monkeypatch.setattr(
        ops_mod,
        "serving_settings",
        lambda: {"cancel_ack_timeout_s": 120, "drain_timeout_s": 10},
    )
    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: True))
    monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: 6262))
    monkeypatch.setattr(DaemonClient, "process_started", staticmethod(lambda pid: "start-6262"))
    monkeypatch.setattr(serve_cmd, "_send_socket_shutdown", lambda: False)

    def _fake_kill(pid: int, sig: int) -> None:
        kills.append((pid, sig))
        if sig == signal.SIGKILL:
            sigkill_time.append(clock.now)

    def _alive(pid: int, started=None) -> bool:
        if not sigkill_time:
            return True
        # Simulate the OS taking 20 s after SIGKILL to unmap pinned memory
        return (clock.now - sigkill_time[0]) < 20.0

    monkeypatch.setattr(os, "kill", _fake_kill)
    monkeypatch.setattr(DaemonClient, "process_alive", staticmethod(_alive))
    monkeypatch.setattr(
        serve_cmd, "_cleanup_daemon_files", lambda s, p: cleanups.append((s, p))
    )

    with caplog.at_level(logging.WARNING, logger=serve_cmd.__name__):
        assert serve_cmd.stop_daemon(quiet=False) is True

    out = capsys.readouterr().out
    all_text = out + "\n".join(rec.message for rec in caplog.records)
    assert kills == [(6262, signal.SIGTERM), (6262, signal.SIGKILL)]
    assert len(cleanups) == 1
    assert "Warning: the daemon did not answer; sending SIGKILL" in all_text
    assert (
        "Waiting for the operating system to finish releasing the killed daemon's memory (PID 6262, 5 s)..."
        in out
    )
    assert "Stopped the serving daemon." in out
    assert "kill it by hand: kill -9" not in all_text
    assert "kill -9" not in all_text


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="POSIX SIGKILL escalation path")
def test_ctrl_c_after_sigkill_prints_honest_os_message_never_kill_9(monkeypatch, capsys):
    """Ctrl-C while the OS is still reaping a SIGKILLed daemon reports the truth and never
    tells the user to run `kill -9` again."""
    clock = _FakeClock(start=0.0)
    _patch_clock(monkeypatch, clock)

    sigkill_time: list[float] = []

    def _interrupt_after_sigkill(now: float) -> None:
        if sigkill_time and (now - sigkill_time[0]) >= 6.0:
            raise KeyboardInterrupt()

    clock._on_sleep = _interrupt_after_sigkill

    monkeypatch.setattr(
        ops_mod,
        "serving_settings",
        lambda: {"cancel_ack_timeout_s": 120, "drain_timeout_s": 5},
    )
    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: True))
    monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: 7373))
    monkeypatch.setattr(DaemonClient, "process_started", staticmethod(lambda pid: "start-7373"))
    monkeypatch.setattr(DaemonClient, "process_alive", staticmethod(lambda pid, started=None: True))
    monkeypatch.setattr(serve_cmd, "_send_socket_shutdown", lambda: False)

    def _fake_kill(pid: int, sig: int) -> None:
        if sig == signal.SIGKILL:
            sigkill_time.append(clock.now)

    monkeypatch.setattr(os, "kill", _fake_kill)
    monkeypatch.setattr(serve_cmd, "_cleanup_daemon_files", lambda s, p: None)

    assert serve_cmd.stop_daemon(quiet=False) is False
    out = capsys.readouterr().out
    assert (
        "The daemon (PID 7373) received SIGKILL; the operating system is still releasing its memory."
        in out
    )
    assert "kill it by hand: kill -9" not in out
    assert "kill -9" not in out


def test_daemon_removing_files_after_sigterm_never_receives_sigkill(monkeypatch, capsys):
    """If the daemon ignores the socket but removes its files after SIGTERM, `stop_daemon`
    switches to the uncapped memory-release wait and never sends SIGKILL."""
    clock = _FakeClock(start=0.0)
    _patch_clock(monkeypatch, clock)

    state = {"files_present": True, "term_at": None}
    kills: list[tuple[int, int]] = []

    monkeypatch.setattr(
        ops_mod,
        "serving_settings",
        lambda: {"cancel_ack_timeout_s": 120, "drain_timeout_s": 10},
    )
    monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: 8484))
    monkeypatch.setattr(DaemonClient, "process_started", staticmethod(lambda pid: "start-8484"))
    monkeypatch.setattr(serve_cmd, "_send_socket_shutdown", lambda: False)
    monkeypatch.setattr(serve_cmd, "_cleanup_daemon_files", lambda s, p: None)

    def _is_running() -> bool:
        if state["term_at"] is not None and (clock.now - state["term_at"]) >= 1.0:
            state["files_present"] = False
        return state["files_present"]

    def _fake_kill(pid: int, sig: int) -> None:
        kills.append((pid, sig))
        if sig == signal.SIGTERM:
            state["term_at"] = clock.now

    def _alive(pid: int, started=None) -> bool:
        if state["term_at"] is None:
            return True
        # Takes 45 s after SIGTERM to finish releasing memory
        return (clock.now - state["term_at"]) < 45.0

    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(_is_running))
    monkeypatch.setattr(DaemonClient, "process_alive", staticmethod(_alive))
    monkeypatch.setattr(os, "kill", _fake_kill)

    assert serve_cmd.stop_daemon(quiet=False) is True
    out = capsys.readouterr().out
    assert kills == [(8484, signal.SIGTERM)], f"expected only SIGTERM, got {kills}"
    assert "Waiting for the serving daemon (PID 8484) to release its memory (5 s)..." in out
    assert "Stopped the serving daemon." in out


def test_daemon_already_removed_files_when_socket_shutdown_fails_gets_zero_signals(
    monkeypatch, capsys
):
    """If the daemon closes its socket and removes its files right as `_send_socket_shutdown()`
    fails, `stop_daemon` never sends SIGTERM or SIGKILL and waits for memory release."""
    clock = _FakeClock(start=0.0)
    _patch_clock(monkeypatch, clock)

    state = {"files_present": True}
    kills: list[tuple[int, int]] = []

    monkeypatch.setattr(
        ops_mod,
        "serving_settings",
        lambda: {"cancel_ack_timeout_s": 120, "drain_timeout_s": 30},
    )
    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: state["files_present"]))
    monkeypatch.setattr(DaemonClient, "get_pid", staticmethod(lambda: 9595))
    monkeypatch.setattr(DaemonClient, "process_started", staticmethod(lambda pid: "start-9595"))
    monkeypatch.setattr(
        DaemonClient,
        "process_alive",
        staticmethod(lambda pid, started=None: clock.now < 15.0),
    )

    def _failing_shutdown_after_daemon_closed():
        state["files_present"] = False
        return False

    monkeypatch.setattr(serve_cmd, "_send_socket_shutdown", _failing_shutdown_after_daemon_closed)
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))
    monkeypatch.setattr(serve_cmd, "_cleanup_daemon_files", lambda s, p: None)

    assert serve_cmd.stop_daemon(quiet=False) is True
    out = capsys.readouterr().out
    assert kills == []
    assert "Waiting for the serving daemon (PID 9595) to release its memory (5 s)..." in out
    assert "Stopped the serving daemon." in out
