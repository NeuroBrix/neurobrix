"""The engine's package installs on a machine other than the one that built it.

The stable's first reading (2026-11-05, wheels built from 30383f54): neurobrix's METADATA said
`Requires-Dist: nbxtensor @ file://~/nbx/worktrees/release-notes/nbxtensor` — pyproject's
`nbxtensor @ {root:uri}/nbxtensor` bakes the building machine's path into the wheel, so no other machine can install
it, and PyPI refuses a direct-URL dependency. The same wheel carried 45 files of 0 bytes (kernels/cache/) no code read.

What this test does if the packaging were wrong: a dependency named by a path or URL, or the hatch switch that allows
one, is back — red at the first test; an empty file other than a package marker is shipped — red at the second."""
from __future__ import annotations

import importlib.metadata
import re
import pytest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:          # python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[3]


def _library_pin():
    """tools/library_pin.py, the one reading of the engine's nbxtensor pin (loaded by path: tools is no package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("library_pin", ROOT / "tools" / "library_pin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_dependency_is_named_by_version_never_by_path():
    for project in (ROOT / "pyproject.toml",):     # the library's packaging is its own repository's
        meta = tomllib.loads(project.read_text())
        deps = list(meta["project"].get("dependencies", []))
        for extra in (meta["project"].get("optional-dependencies") or {}).values():
            deps += list(extra)
        # the ONE exception between releases: the library pinned by its commit (supervisor 23/11 01:01), read by
        # `library_pin.pin_of`; at a release it is the published version and hatch allows no direct reference
        pin = _library_pin().pin_of(meta["project"].get("dependencies", []))
        direct = [d for d in deps if re.search(r"\s@\s|file:|://", d) and not re.match(r"nbxtensor\b", d.strip())]
        assert not direct, f"{project.relative_to(ROOT)} names a dependency by path or URL: {direct}"
        hatch = ((meta.get("tool") or {}).get("hatch") or {}).get("metadata") or {}
        assert bool(hatch.get("allow-direct-references")) == (pin.commit is not None), (
            f"{project.relative_to(ROOT)}: direct references allowed {hatch.get('allow-direct-references')!r} under "
            f"the pin {pin}: allowed only while the library is pinned by commit")


def test_the_packages_ship_no_empty_file():
    empty = [str(p.relative_to(ROOT)) for base in (ROOT / "src" / "neurobrix",)
             for p in base.rglob("*") if p.is_file() and p.stat().st_size == 0
             and p.name not in ("__init__.py", "py.typed") and "__pycache__" not in p.parts]
    assert not empty, empty


def test_the_engine_depends_on_one_commit_or_one_release_floor_of_the_library():
    # 0.0.3 published, the engine still asked for nbxtensor==0.0.1 — which names CUDA on an AMD or Intel machine (the
    # supervisor 2026-11-06 22:10). The library lives in its own repository and is released first: the engine names ONE
    # release of it, and moves that pin when the library publishes the next one. Between releases that one is a COMMIT
    # of the library's repository (supervisor 23/11 01:01), at a release a FLOOR on its published version, so pip pulls
    # the latest library (owner 03/12): `library_pin.pin_of` refuses anything else, an exact == pin included, by name.
    pin = _library_pin().pin_of(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"])
    assert (pin.commit is None) != (pin.release is None), pin


def test_the_library_the_engine_imports_satisfies_its_pin():
    # A python holding another release of the library graded the engine against code it does not ship with (for example
    # a venv with 0.1.6 under a pin of 0.1.10): the version installed satisfies the pin read from pyproject — at or
    # above the release floor, and the exact commit between releases: 0.1.11 named both the release and the commit main imported
    # `one_device_env` from, which the release lacks (2026-11-23)
    lp = _library_pin()
    pin = lp.pin_of(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"])
    import nbxtensor
    assert lp.installed_matches(pin), (f"this python imports nbxtensor {nbxtensor.__version__} at commit "
                                    f"{lp.installed_commit()}, pyproject.toml pins {pin.commit or '>=' + pin.release}")


def test_the_pytorch_extra_asks_for_the_torch_the_engine_is_validated_with():
    # the engine is frozen on one torch (pytorch/torch_version.py VALIDATED_TORCH); the new test beside this one reads the pin
    extra = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["pytorch"]
    assert extra == ["torch==2.14.0"], extra


@pytest.mark.parametrize("version,ok", [("0.1.16", True), ("0.1.17", True), ("0.2.0", True), ("0.1.16.post1", True),
                                        ("0.1.16rc1", False), ("0.1.15", False), ("not-a-version", False)])
def test_the_release_floor_admits_the_floor_and_later_releases_only(version, ok):
    # CodeRabbit on PR #39: a pre-release of the floor sorts below it (PEP 440) and must not satisfy it
    assert _library_pin().at_least(version, "0.1.16") is ok
