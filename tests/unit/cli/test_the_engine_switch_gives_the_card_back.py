"""The door's engine switch (`process_restart.start_again`, from `cli/slow_consent.offer_the_cpu_plan`) gives the card
back before the PyTorch engine starts.

The refused Triton engine opened the device: its context holds hundreds of MB on a card that had little free. The
device driver library opens some of its device files WITHOUT close-on-exec, so they outlived the `exec` and the
context's memory stayed held: on a busy 16 GB card the re-executed PyTorch engine then died creating its own context
(`cudaMemGetInfo failed with error 2`, out of memory), while the same command started directly ran. The switch now
makes every descriptor but the standard three close-on-exec before the exec, so the exec closes all of them as the
process's exit would, and the driver releases the context.

What each test would do if the code were wrong: a descriptor opened without close-on-exec (as the driver library's are)
is still open in the started command (red); the standard streams are closed with it (red)."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import textwrap

import pytest

from neurobrix import process_restart
from neurobrix.cli import slow_consent
from neurobrix.core.slow_consent import CpuPlanUnderPyTorch

MODEL = "Sana_1600M_1024px_MultiLing"


def _refusal() -> CpuPlanUnderPyTorch:
    return CpuPlanUnderPyTorch("Re-planned on the memory free now: the plan needs 5,062 MB on cuda:0 while 284 MB are "
                               "free now. The CPU plan runs under the PyTorch engine (`--compiled`).",
                               strategy="cpu_execution", strategy_label="Full CPU execution")

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX exec: Windows starts a child process")


def test_every_descriptor_is_closed_on_exec_but_the_standard_three(monkeypatch, tmp_path):
    """The exec itself recorded: at that moment no descriptor above 2 survives it, the standard streams do."""
    fd = os.open(tmp_path / "device", os.O_RDWR | os.O_CREAT)
    os.set_inheritable(fd, True)          # as the driver library opens its device files: no close-on-exec
    seen = {}
    before = _standard_three()

    def _exec(path, cmd):
        seen["cmd"], seen["fd"] = list(cmd), os.get_inheritable(fd)
        seen["std"] = _standard_three()
        raise SystemExit(0)
    monkeypatch.setattr(process_restart.os, "execv", _exec)
    monkeypatch.setattr(process_restart, "_exec_replaces_the_process", lambda: True)
    monkeypatch.setattr(sys, "argv", ["neurobrix", "run", "--model", MODEL, "--accept-slow"])
    try:
        with pytest.raises(SystemExit):
            slow_consent.offer_the_cpu_plan(_refusal(), forced=False, accept_slow=True, model=MODEL)
    finally:
        os.close(fd)
    assert seen["cmd"][-1] == "--compiled", seen
    assert seen["fd"] is False, "a descriptor without close-on-exec would outlive the exec, the device context with it"
    assert seen["std"] == before, "the standard streams are the started command's own, as they were"


def _standard_three() -> list:
    """Each standard descriptor's state: closed (None), else whether it is inheritable."""
    def state(fd: int):
        try:
            os.fstat(fd)
        except OSError:
            return None
        return os.get_inheritable(fd)
    return [state(n) for n in (0, 1, 2)]


def test_a_real_exec_leaves_no_inherited_descriptor(tmp_path):
    """End to end, card-less: a process opens a file without close-on-exec (the driver library's way), its consented
    default engine is switched by the door, and the started command finds that descriptor closed (the interpreter the
    door starts is a stand-in that only looks)."""
    probe, script, looker = tmp_path / "held", tmp_path / "switch.py", tmp_path / "python"
    # the stand-in asks the descriptor itself: held when it is open on the probe's file, closed only when the system
    # says the number names no open file; any other failure of the look is raised, never read as closed
    look = ("import errno, os, sys\n"
            "fd = int(os.environ['NBX_HELD_FD'])\n"
            "try:\n"
            "    st = os.fstat(fd)\n"
            "except OSError as e:\n"
            "    if e.errno != errno.EBADF:\n"
            "        raise\n"
            "    print('closed')\n"
            "else:\n"
            "    ref = os.stat(os.environ['NBX_HELD_PATH'])\n"
            "    print('held' if (st.st_dev, st.st_ino) == (ref.st_dev, ref.st_ino) else 'closed')\n")
    looker.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -I -c "$NBX_LOOK"\n')
    looker.chmod(0o755)
    script.write_text(textwrap.dedent(f"""
        import os, sys
        fd = os.open({str(probe)!r}, os.O_RDWR | os.O_CREAT)
        os.set_inheritable(fd, True)
        os.environ["NBX_HELD_FD"] = str(fd)
        os.environ["NBX_HELD_PATH"] = {str(probe)!r}
        from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
        from neurobrix.cli.slow_consent import offer_the_cpu_plan
        sys.executable = {str(looker)!r}
        sys.argv = ["neurobrix", "run", "--accept-slow"]
        offer_the_cpu_plan(CpuPlanUnderPyTorch("refused", strategy="cpu_execution", strategy_label="Full CPU execution"),
                           forced=False, accept_slow=True, model="m")
    """))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), NBX_LOOK=look)
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "closed", (out.stdout, out.stderr)


class _Executor:
    """A stand-in for what the refused run holds on the card (its executor, its weights)."""


def test_without_an_exec_the_run_is_dropped_and_each_device_given_back_before_the_child(monkeypatch):
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])     # only the Triton engine gives devices back through the library
    """Where no exec replaces the process, the parent waits on a child: it drops the refused run (the frames of the
    refusal held its executor), gives every device back through the library, then starts the child and exits with its
    status \u2014 and asks nothing of a device after the child started. Red if the child starts while the parent still
    holds the run or a device context, or if a device is asked after."""
    import weakref
    from types import SimpleNamespace
    from nbxtensor import device
    from nbxtensor.memory.device_context import RELEASED, ContextRelease

    events, held = [], {}
    monkeypatch.setattr(process_restart.os, "execv", lambda *a: pytest.fail("no exec on this path"))
    monkeypatch.setattr(process_restart, "_exec_replaces_the_process", lambda: False)
    monkeypatch.setattr(device, "count", lambda: events.append(("count",)) or 2)

    def _release(index):
        events.append(("release", index, held["run"]() is None))
        return ContextRelease(RELEASED, "cuda", index)
    monkeypatch.setattr(device, "release_device_context", _release)     # the library's own attribute, patched
    monkeypatch.setattr(process_restart.subprocess, "run",
                        lambda cmd, env=None: events.append(("child", cmd[-1])) or SimpleNamespace(returncode=3))

    def _refused_run():
        executor = _Executor()
        held["run"] = weakref.ref(executor)
        raise _refusal()

    monkeypatch.setattr(sys, "argv", ["neurobrix", "run", "--model", MODEL, "--accept-slow"])
    with pytest.raises(SystemExit) as out:
        try:
            _refused_run()
        except CpuPlanUnderPyTorch as exc:
            slow_consent.offer_the_cpu_plan(exc, forced=False, accept_slow=True, model=MODEL)
    assert out.value.code == 3, "the parent's status is the child's"
    assert events == [("count",), ("release", 0, True), ("release", 1, True), ("child", "--compiled")], events


def test_a_device_the_library_cannot_give_back_is_said_and_the_child_still_starts(monkeypatch, caplog):
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])     # only the Triton engine gives devices back through the library
    from nbxtensor import device
    from nbxtensor.memory.device_context import REFUSED, ContextRelease
    from neurobrix.cli import device_release

    monkeypatch.setattr(device, "count", lambda: 1)
    monkeypatch.setattr(device, "release_device_context",
                        lambda index: ContextRelease(REFUSED, "cuda", index, reason="no reset on this backend"))
    with caplog.at_level("WARNING"):
        device_release.give_back(None)
    assert "Device 0 is not given back" in caplog.text and "no reset on this backend" in caplog.text


def test_the_release_is_called_as_the_library_states_it():
    """`give_back` calls `nbxtensor.device.release_device_context(index)` with the device index alone, and reads the
    `ContextRelease` it answers (`status`, `reason`): the library's own signature and answer, never a stand-in's."""
    import inspect
    from nbxtensor import device
    from nbxtensor.memory.device_context import ContextRelease
    assert list(inspect.signature(device.release_device_context).parameters) == ["index"]
    assert {"status", "reason"} <= set(ContextRelease.__slots__)


def test_count_failure_logs_and_reraises_instead_of_returning_empty(monkeypatch, caplog):
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    from nbxtensor import device
    from neurobrix.cli import device_release

    def _boom():
        raise RuntimeError("driver unavailable")

    monkeypatch.setattr(device, "count", _boom)
    with caplog.at_level("WARNING"):
        with pytest.raises(RuntimeError, match="driver unavailable"):
            device_release.give_back(None)
    assert "Devices not given back before the command starts again" in caplog.text
