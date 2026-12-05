"""The door's engine switch (`cli/slow_consent.start_again`) gives the card back before the PyTorch engine starts.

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
import subprocess
import sys
import textwrap

import pytest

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

    def _exec(path, cmd):
        seen["cmd"], seen["fd"] = list(cmd), os.get_inheritable(fd)
        seen["std"] = [os.get_inheritable(n) for n in (0, 1, 2) if _open(n)]
        raise SystemExit(0)
    monkeypatch.setattr(slow_consent.os, "execv", _exec)
    monkeypatch.setattr(slow_consent.sys, "platform", "linux")
    try:
        with pytest.raises(SystemExit):
            slow_consent.offer_the_cpu_plan(_refusal(), forced=False, accept_slow=True, model=MODEL,
                                            argv=["run", "--model", MODEL, "--accept-slow"])
    finally:
        os.close(fd)
    assert seen["cmd"][-1] == "--compiled", seen
    assert seen["fd"] is False, "a descriptor without close-on-exec would outlive the exec, the device context with it"
    assert all(seen["std"]), "the standard streams are the started command's own"


def _open(fd: int) -> bool:
    try:
        os.fstat(fd)
        return True
    except OSError:
        return False


def test_a_real_exec_leaves_no_inherited_descriptor(tmp_path):
    """End to end, card-less: a process opens a file without close-on-exec (the driver library's way), its consented
    default engine is switched by the door, and the started command finds that descriptor closed (the interpreter the
    door starts is a stand-in that only looks)."""
    probe, script, looker = tmp_path / "held", tmp_path / "switch.py", tmp_path / "python"
    looker.write_text('#!/bin/sh\nif [ -e "/dev/fd/$NBX_HELD_FD" ]; then echo held; else echo closed; fi\n')
    looker.chmod(0o755)
    script.write_text(textwrap.dedent(f"""
        import os, sys
        fd = os.open({str(probe)!r}, os.O_RDWR | os.O_CREAT)
        os.set_inheritable(fd, True)
        os.environ["NBX_HELD_FD"] = str(fd)
        from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
        from neurobrix.cli.slow_consent import offer_the_cpu_plan
        sys.executable = {str(looker)!r}
        offer_the_cpu_plan(CpuPlanUnderPyTorch("refused", strategy="cpu_execution", strategy_label="Full CPU execution"),
                           forced=False, accept_slow=True, model="m", argv=["run", "--accept-slow"])
    """))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "closed", (out.stdout, out.stderr)
