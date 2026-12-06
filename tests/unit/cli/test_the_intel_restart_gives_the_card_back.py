"""The restart after an Intel GPU's refusal (`triton/prism/intel_refusal.handle`; its PyTorch twin meets no refusal:
torch XPU raises no Level Zero error, and its `handle` returns) gives the card back before the request starts again, as the door's engine switch does: both go through one brick,
`process_restart.start_again`.

Before: `handle` re-executed the command its own way, `os.execve` without the close-on-exec step, so a device file the
driver library opened without close-on-exec outlived the exec, and the refused run's device context with it.

What each test would do if the code were wrong: a descriptor opened without close-on-exec is still inheritable at the
exec (red); where no exec replaces the process, the child starts before the caller's release gave the devices back,
or without the refusal's sentence in its environment (red)."""
from __future__ import annotations

import importlib
import os
import sys
from types import SimpleNamespace

import pytest

TWINS = ("neurobrix.triton.prism.intel_refusal",)


def _refused(monkeypatch, mod):
    """`mod.handle` made to meet an Intel chip's refusal it acts on: one planned device, refused, recorded nowhere."""
    err = SimpleNamespace(result=sorted(mod.CANNOT)[0], call="zeModuleCreate")
    monkeypatch.delenv(mod.ENV, raising=False)
    monkeypatch.setattr(mod, "intel_error", lambda exc: err)
    monkeypatch.setattr(mod, "planned_devices", lambda hardware_id: [{"index": 0}])
    monkeypatch.setattr(mod, "refused_devices", lambda planned, e: [{"index": 0, "pci_id": "8086:56a0"}])
    monkeypatch.setattr(mod, "sentence", lambda devices, e, tail: "the Intel GPU refused")
    monkeypatch.setattr(mod, "record", lambda *a, **k: None)


@pytest.mark.skipif(os.name == "nt", reason="an exec replaces the process only where the system has one")
@pytest.mark.parametrize("name", TWINS)
def test_no_inheritable_descriptor_is_open_at_the_exec(monkeypatch, tmp_path, name):
    mod = importlib.import_module(name)
    _refused(monkeypatch, mod)
    fd = os.open(tmp_path / "device", os.O_RDWR | os.O_CREAT)
    os.set_inheritable(fd, True)          # as the driver library opens its device files: no close-on-exec
    seen = {}

    def _exec(path, cmd, env):
        seen["fd"], seen["env"] = os.get_inheritable(fd), env.get(mod.ENV)
        raise SystemExit(0)
    monkeypatch.setattr(os, "execve", _exec)
    monkeypatch.setattr(os, "execv", lambda *a: pytest.fail("the restart carries its environment"))
    try:
        with pytest.raises(SystemExit):
            mod.handle(RuntimeError("refused"), "default_test", False, ["-m", "neurobrix", "run"])
    finally:
        os.close(fd)
    assert seen["fd"] is False, "a descriptor without close-on-exec outlives the exec, the device context with it"
    assert seen["env"] == "the Intel GPU refused"


@pytest.mark.parametrize("name", TWINS)
def test_without_an_exec_the_caller_s_release_comes_before_the_child(monkeypatch, name):
    mod = importlib.import_module(name)
    restart = importlib.import_module("neurobrix.process_restart")
    _refused(monkeypatch, mod)
    events = []
    monkeypatch.setattr(restart, "_exec_replaces_the_process", lambda: False)
    monkeypatch.setattr(os, "execve", lambda *a: pytest.fail("no exec on this path"))
    monkeypatch.setattr(restart.subprocess, "run",
                        lambda cmd, env=None: events.append(("child", cmd[0], env.get(mod.ENV)))
                        or SimpleNamespace(returncode=4))
    with pytest.raises(SystemExit) as out:
        mod.handle(RuntimeError("refused"), "default_test", False, ["-m", "neurobrix", "run"],
                   release=lambda: events.append(("release",)))
    assert out.value.code == 4
    assert events == [("release",), ("child", sys.executable, "the Intel GPU refused")], events


def test_the_pytorch_twin_starts_nothing_again(monkeypatch):
    """The PyTorch side meets no Intel refusal: its `handle` returns, the caller raises the error as it is."""
    from neurobrix.pytorch.prism import intel_refusal as P
    from neurobrix import process_restart
    monkeypatch.setattr(process_restart, "start_again", lambda *a, **k: pytest.fail("started again"))
    assert P.intel_error(RuntimeError("zeModuleCreate failed")) is None
    assert P.handle(RuntimeError("zeModuleCreate failed"), "default_test", False, ["-m", "neurobrix", "run"]) is None
