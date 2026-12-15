"""A step `neurobrix setup` asks consent for (provisioning a covered CPython, installing the PyTorch build) that is not
consented to, by a typed answer other than yes or by no terminal to answer at all (stdin closed: the setup a program
runs without `--yes`), is a refusal: setup exits non-zero and says on stderr what it did not do and the command that
does it. Exit 0 there read as "set up" to every caller (a script, NeuroBrix Studio, a terminal agent) while nothing was.

What each test would do if the code were wrong: a refusal that returns 0 is red; one that prints only "Cancelled."
(neither the step left undone nor the command that does it) is red; a step run after the refusal is red."""
import types

import pytest

from neurobrix.core.runtime import python_provision as pp
from neurobrix.core.runtime.setup_resolver import DetectedDevice, HardwareProbe

APPLE = DetectedDevice(vendor="apple", name="Apple Silicon", arch="apple_silicon")
UNCOVERED_MAC = HardwareProbe(os_name="macos", machine="arm64", python_version="3.15", devices=(APPLE,))
V100_LINUX = HardwareProbe(os_name="linux", machine="x86_64", python_version="3.11", python_release="3.11.9",
                           devices=(DetectedDevice(vendor="nvidia", name="Tesla V100", arch="sm_70",
                                                   driver_version="580.65.06"),))


@pytest.fixture(autouse=True)
def _metal_wheels_as_published_today(metal_release):
    return metal_release


def _args(**kw):
    base = dict(force_detect=False, branch=None, json=False, plan_only=False, yes=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _answer(monkeypatch, typed):
    """What the person answers at the prompt: `typed`, or None for no terminal (stdin closed: EOFError)."""
    def answer(_question):
        if typed is None:
            raise EOFError
        return typed
    monkeypatch.setattr("builtins.input", answer)


def _setup(monkeypatch, probe):
    from neurobrix.cli.commands import setup as S
    monkeypatch.setattr(S, "detect_hardware_fast", lambda force=False: probe)
    monkeypatch.delenv(pp.PROVISIONED_ENV, raising=False)
    return S


@pytest.mark.parametrize("typed, why", [(None, "no terminal to answer"), ("n", "the answer was not yes")])
def test_a_refused_provisioning_exits_non_zero_and_says_it_provisioned_nothing(monkeypatch, capsys, typed, why):
    S = _setup(monkeypatch, UNCOVERED_MAC)
    _answer(monkeypatch, typed)
    monkeypatch.setattr(pp, "provision", lambda *a, **k: pytest.fail("provisioned without consent"))
    assert S.cmd_setup(_args()) == 1
    err = capsys.readouterr().err
    assert f"Cancelled ({why})" in err and "was not provisioned" in err and "`neurobrix setup --yes`" in err


@pytest.mark.parametrize("typed", [None, "no"])
def test_a_refused_install_exits_non_zero_and_says_what_it_did_not_install(monkeypatch, capsys, typed):
    S = _setup(monkeypatch, V100_LINUX)
    _answer(monkeypatch, typed)
    monkeypatch.setattr(S.subprocess, "run", lambda *a, **k: pytest.fail("installed without consent"))
    assert S.cmd_setup(_args(branch="pytorch")) == 1
    err = capsys.readouterr().err
    assert "torch==" in err and "was not installed" in err and "`neurobrix setup --yes --branch pytorch`" in err


def test_a_typed_yes_runs_the_step(monkeypatch, capsys, tmp_path):
    S = _setup(monkeypatch, UNCOVERED_MAC)
    _answer(monkeypatch, "y")
    monkeypatch.setattr(pp, "provision", lambda target, **kw: pp.Provisioned(
        env_dir=tmp_path, python=tmp_path / "python", engine=tmp_path / "neurobrix"))
    assert S.cmd_setup(_args()) == 0
    assert f"{S.ENGINE_PATH_LINE} {tmp_path / 'neurobrix'}" in capsys.readouterr().out
