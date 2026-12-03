"""The engine's triton requirement (pyproject.toml) is the specifier the validated torch requires (its wheels'
`Requires-Dist: triton~=3.8.0`, recorded once as torch_version.VALIDATED_TORCH_TRITON). With a looser requirement,
`pip install neurobrix` took PyPI's newest triton and `neurobrix setup --branch pytorch` then replaced it with torch's:
the two engines overwrote each other's triton, and the newer one had no certified kernel settings. With the same
specifier, any triton the engine's install chose already satisfies torch, so pip has nothing to replace."""
import importlib.metadata
import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from neurobrix.pytorch.torch_version import VALIDATED_TORCH, VALIDATED_TORCH_TRITON, release_of

ROOT = Path(__file__).resolve().parents[3]


def _engine_triton() -> Requirement:
    # read as text: the standard library's TOML reader is Python 3.11+
    found = [Requirement(m) for m in re.findall(r'^\s*"(triton[^"]*)",', (ROOT / "pyproject.toml").read_text(), re.M)]
    assert len(found) == 1, found
    return found[0]


def test_the_engine_asks_for_exactly_the_triton_the_validated_torch_requires():
    assert _engine_triton().specifier == SpecifierSet(VALIDATED_TORCH_TRITON), (
        str(_engine_triton().specifier), VALIDATED_TORCH_TRITON)


def test_the_triton_the_engine_installs_is_never_replaced_by_the_validated_torch():
    engine, torch_pin = _engine_triton().specifier, SpecifierSet(VALIDATED_TORCH_TRITON)
    for version in ("3.8.0", "3.8.1", "3.8.9"):
        assert version in engine and version in torch_pin, version
    for version in ("3.5.0", "3.7.1", "3.9.0", "4.0.0"):             # never chosen by the engine's install
        assert version not in engine, version


def test_the_recorded_pin_is_what_an_installed_validated_torch_declares():
    """Read against the installed torch's own metadata when it is the validated release and declares a triton (its
    CUDA wheels do; its CPU wheel declares none)."""
    try:
        have = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("no torch installed in this environment: the recorded pin is checked against pyproject only")
    if release_of(have) != VALIDATED_TORCH:
        pytest.skip(f"torch {have} installed, not the validated {VALIDATED_TORCH}")
    declared = [Requirement(r) for r in importlib.metadata.requires("torch") or () if Requirement(r).name == "triton"]
    if not declared:
        pytest.skip(f"torch {have} declares no triton (a CPU build)")
    assert {str(r.specifier) for r in declared} == {str(SpecifierSet(VALIDATED_TORCH_TRITON))}, declared
