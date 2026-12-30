"""A Triton run starts only on the library its engine pins (`core/library_pin.py`).

From 2026-12-17 a shared library tree moved under running engines and 380 recorded runs computed with a library their
engine did not pin. Each cell builds an engine tree and a library tree in tmp_path (git repositories with their own
commits) and reads them as the run does.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from neurobrix.core import library_pin as L


def _git(tree: Path, *args: str) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
           "HOME": str(tree), "PATH": "/usr/bin:/bin"}
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=True,
                          env=env).stdout.strip()


def _library(tmp_path: Path, version: str = "0.2.0") -> tuple[Path, str]:
    root = tmp_path / "lib"
    pkg = root / "src" / "nbxtensor"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f'"""lib"""\n__version__ = "{version}"\n', encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "lib")
    return pkg, _git(root, "rev-parse", "HEAD")


def _engine(tmp_path: Path, pin_line: str) -> Path:
    root = tmp_path / "engine"
    pkg = root / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[project]\nname = "neurobrix"\ndependencies = [\n    "numpy>=1.24",\n'
        f'    "{pin_line}",\n]\n\n[tool.x]\ny = 1\n', encoding="utf-8")
    return pkg


def test_the_pinned_commit_starts(tmp_path):
    lib, sha = _library(tmp_path)
    eng = _engine(tmp_path, f"nbxtensor @ git+https://example.invalid/nbxtensor.git@{sha}")
    assert L.engine_pin(eng) == ("commit", sha, str(eng.parent.parent / "pyproject.toml"))
    assert L.pin_refusal(eng, lib) is None
    assert L.identity_line(lib) == f"library: nbxtensor 0.2.0 at commit {sha} (git tree)"


def test_another_commit_is_refused_naming_both(tmp_path):
    lib, sha = _library(tmp_path)
    other = "0" * 40
    eng = _engine(tmp_path, f"nbxtensor @ git+https://example.invalid/nbxtensor.git@{other}")
    why = L.pin_refusal(eng, lib)
    assert why is not None and other in why and sha in why


def test_a_changed_tracked_file_is_no_commit(tmp_path):
    lib, sha = _library(tmp_path)
    (lib / "__init__.py").write_text('__version__ = "0.2.0"\nX = 1\n', encoding="utf-8")
    eng = _engine(tmp_path, f"nbxtensor @ git+https://example.invalid/nbxtensor.git@{sha}")
    why = L.pin_refusal(eng, lib)
    assert why is not None and "tracked files changed" in why


def test_an_untracked_build_product_is_not_a_change(tmp_path):
    lib, sha = _library(tmp_path)
    (lib / "_native.abi3.so").write_bytes(b"\0")
    eng = _engine(tmp_path, f"nbxtensor @ git+https://example.invalid/nbxtensor.git@{sha}")
    assert L.pin_refusal(eng, lib) is None


def test_a_release_pin_reads_the_version(tmp_path):
    lib, _ = _library(tmp_path, "0.2.1")
    assert L.pin_refusal(_engine(tmp_path, "nbxtensor==0.2.1"), lib) is None
    why = L.pin_refusal(_engine(tmp_path / "b", "nbxtensor==0.2.0"), lib)
    assert why is not None and "0.2.0" in why and "0.2.1" in why


def test_a_library_without_a_commit_is_refused(tmp_path):
    pkg = tmp_path / "plain" / "nbxtensor"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "0.2.0"\n', encoding="utf-8")
    eng = _engine(tmp_path, "nbxtensor @ git+https://example.invalid/nbxtensor.git@" + "1" * 40)
    why = L.pin_refusal(eng, pkg)
    assert why is not None and "records no commit" in why


def test_an_engine_without_its_pin_is_refused(tmp_path):
    lib, _ = _library(tmp_path)
    eng = _engine(tmp_path, "numpy")
    why = L.pin_refusal(eng, lib)
    assert why is not None and "0 times" in why


def test_the_triton_start_asks_the_pin_first(monkeypatch):
    from neurobrix.cli import engine_choice
    monkeypatch.setattr(L, "pin_refusal", lambda *_a, **_k: "PIN REFUSED")
    assert engine_choice.triton_backend_refusal() == "PIN REFUSED"


def test_a_pip_git_install_is_read_from_its_record(tmp_path, monkeypatch):
    import json
    site = tmp_path / "site"
    pkg = site / "nbxtensor"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "0.2.0"\n', encoding="utf-8")
    info = site / "nbxtensor-0.2.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: nbxtensor\nVersion: 0.2.0\n", encoding="utf-8")
    sha = "a" * 40
    (info / "direct_url.json").write_text(json.dumps({"url": "https://example.invalid/nbxtensor.git",
                                                      "vcs_info": {"vcs": "git", "commit_id": sha}}), encoding="utf-8")
    (info / "RECORD").write_text("nbxtensor/__init__.py,,\nnbxtensor-0.2.0.dist-info/direct_url.json,,\n"
                                 "nbxtensor-0.2.0.dist-info/METADATA,,\nnbxtensor-0.2.0.dist-info/RECORD,,\n",
                                 encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    lib = L.library_identity(pkg.resolve())
    assert (lib["commit"], lib["how"]) == (sha, "pip direct_url.json")
    eng = _engine(tmp_path, f"nbxtensor @ git+https://example.invalid/nbxtensor.git@{'b' * 40}")
    why = L.pin_refusal(eng, pkg.resolve())
    assert why is not None and sha in why and "b" * 40 in why


def _wheel(tmp_path: Path, monkeypatch, version: str = "0.2.1") -> Path:
    """The library as pip installs it from PyPI: a dist-info that owns the files, no direct_url.json, no git tree."""
    site = tmp_path / "site"
    pkg = site / "nbxtensor"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    info = site / f"nbxtensor-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: nbxtensor\nVersion: {version}\n", encoding="utf-8")
    (info / "RECORD").write_text(f"nbxtensor/__init__.py,,\n{info.name}/METADATA,,\n{info.name}/RECORD,,\n",
                                 encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    return pkg.resolve()


FLOOR = "nbxtensor>=0.2.1"
FLOOR_CASES = [("0.2.1", True), ("0.2.2", True), ("0.2.10", True), ("0.10.0", True), ("1.0.0", True),
               ("0.2.0", False), ("0.1.99", False), ("0.2.1rc1", False), ("0.2.1.dev3", False),
               ("0.2.2rc1", False), ("0.3.0.dev1", False), ("not-a-version", False)]


@pytest.mark.parametrize("have, admitted", FLOOR_CASES)
def test_a_floor_pin_admits_its_release_and_the_later_ones(tmp_path, have, admitted):
    lib, _ = _library(tmp_path, have)
    eng = _engine(tmp_path, FLOOR)
    assert L.engine_pin(eng)[:2] == ("floor", "0.2.1")
    why = L.pin_refusal(eng, lib)
    assert (why is None) is admitted, why
    assert admitted or ("floor 0.2.1" in why and have in why)


@pytest.mark.parametrize("have, admitted", FLOOR_CASES)
def test_the_floor_reads_the_same_without_packaging(monkeypatch, have, admitted):
    import sys
    monkeypatch.setitem(sys.modules, "packaging.version", None)
    assert L._version_at_least(have, "0.2.1") is admitted


def test_a_floor_is_three_numbers_and_nothing_else():
    assert L._pin_of("nbxtensor >= 0.2.1 ; python_version >= '3.10'") == ("floor", "0.2.1")
    for other in ("nbxtensor>=0.2", "nbxtensor>=0.2.1,<0.3", "nbxtensor>=0.2.1rc1", "nbxtensor>0.2.1",
                  "nbxtensor-extra>=0.2.1"):
        assert L._pin_of(other) is None, other


def test_an_unreadable_pin_names_the_three_forms(tmp_path):
    lib, _ = _library(tmp_path)
    why = L.pin_refusal(_engine(tmp_path, "nbxtensor~=0.2"), lib)
    assert why is not None and "@<commit>" in why and "==<version>" in why and ">=<version>" in why


def test_a_wheel_from_pypi_starts_under_the_floor(tmp_path, monkeypatch):
    lib = _wheel(tmp_path, monkeypatch)
    assert L.library_identity(lib) == {"version": "0.2.1", "commit": "", "how": "installed distribution",
                                       "path": str(lib)}
    assert L.pin_refusal(_engine(tmp_path, FLOOR), lib) is None
    assert L.pin_refusal(_engine(tmp_path / "b", "nbxtensor==0.2.1"), lib) is None
    assert L.identity_line(lib) == "library: nbxtensor 0.2.1 (installed distribution)"


def test_a_wheel_from_pypi_is_refused_under_a_commit(tmp_path, monkeypatch):
    lib = _wheel(tmp_path, monkeypatch)
    sha = "c" * 40
    why = L.pin_refusal(_engine(tmp_path, f"nbxtensor @ git+https://example.invalid/nbxtensor.git@{sha}"), lib)
    assert why is not None and sha in why and "0.2.1" in why and "installed distribution" in why
    assert "at commit  " not in why and "at commit (" not in why


def test_a_wheel_below_the_floor_is_refused_without_a_commit(tmp_path, monkeypatch):
    lib = _wheel(tmp_path, monkeypatch, "0.2.0")
    why = L.pin_refusal(_engine(tmp_path, FLOOR), lib)
    assert why is not None and "0.2.0 (installed distribution" in why and "at commit" not in why


def test_a_wheel_in_a_venv_inside_the_users_project_is_not_that_project(tmp_path, monkeypatch):
    """`python -m venv .venv` in a git project: git answers from the library's folder with the PROJECT's commit."""
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "main.py")
    _git(tmp_path, "commit", "-q", "-m", "a user's project")
    lib = _wheel(tmp_path, monkeypatch)
    assert L.library_identity(lib)["commit"] == ""
    assert L.pin_refusal(_engine(tmp_path, FLOOR), lib) is None


def test_a_wheel_starts_on_a_machine_without_git(tmp_path, monkeypatch):
    lib = _wheel(tmp_path, monkeypatch)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    assert L.pin_refusal(_engine(tmp_path, FLOOR), lib) is None


def test_an_installed_engine_names_its_floor(tmp_path, monkeypatch):
    """The user's case whole: engine and library both wheels, the floor read in the engine's Requires-Dist."""
    lib = _wheel(tmp_path, monkeypatch)
    pkg = tmp_path / "site" / "neurobrix"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    info = tmp_path / "site" / "neurobrix-9.9.9.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: neurobrix\nVersion: 9.9.9\n"
                                   "Requires-Dist: numpy>=1.24\nRequires-Dist: nbxtensor>=0.2.1\n", encoding="utf-8")
    (info / "RECORD").write_text("neurobrix/__init__.py,,\n", encoding="utf-8")
    assert L.engine_pin(pkg.resolve()) == ("floor", "0.2.1", "neurobrix 9.9.9 Requires-Dist")
    assert L.pin_refusal(pkg.resolve(), lib) is None
