"""A Triton run starts only on the library its engine pins (`core/library_pin.py`).

From 2026-12-17 a shared library tree moved under running engines and 380 recorded runs computed with a library their
engine did not pin. Each cell builds an engine tree and a library tree in tmp_path (git repositories with their own
commits) and reads them as the run does.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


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
