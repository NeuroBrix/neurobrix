"""The engine's triton requirement (pyproject.toml) mirrors the validated torch's (its CUDA wheels' `Requires-Dist` line,
recorded verbatim once as torch_version.VALIDATED_TORCH_TRITON). With a looser requirement, `pip install neurobrix`
took PyPI's newest triton and `neurobrix setup --branch pytorch` then replaced it with torch's: the two engines
overwrote each other's triton, and the newer one had no certified kernel settings. Mirrored, any triton the engine's
install chose already satisfies torch where torch asks for one, so pip has nothing to replace; where torch asks for
none (Python 3.15, for which triton 3.8 publishes no wheel), the engine asks for a triton that has a wheel for it.

The decision is checked against the recorded datum and PyPI's recorded wheels, never against whatever torch the test
environment holds. What would this file do if the requirement were wrong? A looser or different specifier where torch
pins one -> the mirror case fails; no line, or only a line without a wheel, for some Python on a platform with triton
wheels -> the every-Python case fails.
"""
import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from neurobrix.pytorch.torch_version import VALIDATED_TORCH_TRITON

ROOT = Path(__file__).resolve().parents[3]

#: the first triton release with a wheel for each CPython minor the engine admits, as read on PyPI
#: (pypi.org/pypi/triton/json): 3.8.0 declares Requires-Python <3.15,>=3.10; 3.9.0 adds a cp312-abi3 wheel, which
#: covers 3.15
FIRST_WITH_A_WHEEL = {"3.10": "3.8.0", "3.11": "3.8.0", "3.12": "3.8.0", "3.13": "3.8.0", "3.14": "3.8.0",
                      "3.15": "3.9.0"}
#: the newest triton 3.8 release with a wheel, which has none for 3.15
NEWEST_38 = "3.8.0"

LINUX = [{"sys_platform": "linux", "platform_system": "Linux", "platform_machine": m} for m in ("x86_64", "aarch64")]


def _engine_triton():
    # read as text: the standard library's TOML reader is Python 3.11+
    return [Requirement(m) for m in re.findall(r'^\s*"(triton[^"]*)",', (ROOT / "pyproject.toml").read_text(), re.M)]


def _held(requirements, env):
    return [r for r in requirements if r.marker is None or r.marker.evaluate(env)]


@pytest.mark.parametrize("python", sorted(FIRST_WITH_A_WHEEL))
@pytest.mark.parametrize("platform", LINUX, ids=lambda e: e["platform_machine"])
def test_where_the_validated_torch_pins_a_triton_the_engine_asks_for_exactly_it(python, platform):
    env = {**platform, "python_version": python}
    torch_pin = _held([Requirement(VALIDATED_TORCH_TRITON)], env)
    engine = _held(_engine_triton(), env)
    assert len(engine) == 1, (python, [str(r) for r in engine])
    if torch_pin:                                       # torch asks for a triton: the same one, nothing to replace
        assert engine[0].specifier == torch_pin[0].specifier, (python, str(engine[0]), str(torch_pin[0]))


@pytest.mark.parametrize("python", sorted(FIRST_WITH_A_WHEEL))
@pytest.mark.parametrize("platform", LINUX, ids=lambda e: e["platform_machine"])
def test_every_python_the_engine_admits_gets_a_triton_that_has_a_wheel_for_it(python, platform):
    (engine,) = _held(_engine_triton(), {**platform, "python_version": python})
    assert FIRST_WITH_A_WHEEL[python] in engine.specifier, (python, str(engine))
    if python == "3.15":                                # no triton 3.8 wheel there: such a line would not install
        assert NEWEST_38 not in engine.specifier, str(engine)


def test_the_recorded_pin_is_the_validated_torchs_line_as_its_wheels_write_it():
    pin = Requirement(VALIDATED_TORCH_TRITON)
    assert pin.name == "triton" and str(pin.specifier) == "~=3.8.0"
    assert not pin.marker.evaluate({"platform_system": "Linux", "python_version": "3.15"})
    assert pin.marker.evaluate({"platform_system": "Linux", "python_version": "3.14"})
