"""The engine environment `neurobrix setup` provisions gets the engine the provisioning process runs from, never the
index's release of the same version number in its place: an engine installed from a git commit reinstalled
`neurobrix==<version>` there, and the provisioned environment ran the release, not the commit setup was run from.

What is installed (`python_provision.engine_requirement`): the source tree the engine runs from (editable when pip
recorded it so), else what pip recorded of the installed engine (`direct_url.json`): the commit of a git install, the
file of a local wheel; else the release. The steps run with a fake runner: no network, no Python download.

What each test would do if the code were wrong: a git install provisioned as `neurobrix==<version>` is red; a source
tree, editable or not, provisioned as the release is red; a release provisioned as anything but its pin is red."""
import types
from pathlib import Path

import pytest

import neurobrix
from neurobrix.core.runtime import python_provision as pp

COMMIT = "f67d12022bbcd1749cfda1860c1448c19698f9d7"
GIT_RECORD = {"url": "https://github.com/NeuroBrix/neurobrix.git",
              "vcs_info": {"vcs": "git", "commit_id": COMMIT, "requested_revision": COMMIT}}


def _pip_install_of(monkeypatch, tmp_path, record, tree=None):
    """The arguments the provisioned environment's pip installs the engine with, on a machine where pip recorded
    `record` for neurobrix and the engine runs from `tree` (None: an installed package)."""
    calls = []
    run = lambda cmd, **kw: calls.append(list(cmd)) or types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(pp, "subprocess", types.SimpleNamespace(run=run))
    monkeypatch.setattr(pp, "shutil", types.SimpleNamespace(which=lambda name: "/usr/bin/uv"))
    monkeypatch.setattr(pp, "env_dir_for", lambda target: tmp_path / "env")
    monkeypatch.setattr(pp, "_engine_version", lambda: "0.8.1")
    monkeypatch.setattr(pp, "_source_tree", lambda: tree, raising=False)
    monkeypatch.setattr("neurobrix.core.paths.direct_url", lambda package: record, raising=False)
    pp.provision("3.11")
    (install,) = [c for c in calls if c[1:4] == ["-m", "pip", "install"]]
    return install[5:]


def test_a_git_install_provisions_its_commit_not_the_release_of_its_number(monkeypatch, tmp_path):
    assert _pip_install_of(monkeypatch, tmp_path, GIT_RECORD) == [
        f"neurobrix @ git+https://github.com/NeuroBrix/neurobrix.git@{COMMIT}"]


def test_an_engine_run_from_its_source_tree_provisions_that_tree(monkeypatch, tmp_path):
    tree = tmp_path / "neurobrix_src"
    assert _pip_install_of(monkeypatch, tmp_path, {}, tree=tree) == [str(tree)]
    editable = {"url": tree.as_uri(), "dir_info": {"editable": True}}
    assert _pip_install_of(monkeypatch, tmp_path, editable, tree=tree) == ["-e", str(tree)]


def test_a_local_wheel_provisions_that_file(monkeypatch, tmp_path):
    wheel = "file:///wheels/neurobrix-0.8.1-py3-none-any.whl"
    record = {"url": wheel, "archive_info": {"hashes": {"sha256": "0" * 64}}}
    assert _pip_install_of(monkeypatch, tmp_path, record) == [f"neurobrix @ {wheel}"]


@pytest.mark.parametrize("record", [{}, None], ids=["from-the-index", "no-metadata"])
def test_a_release_provisions_its_release(monkeypatch, tmp_path, record):
    assert _pip_install_of(monkeypatch, tmp_path, record) == ["neurobrix==0.8.1"]


def _engine_at(monkeypatch, init: Path):
    monkeypatch.setattr(neurobrix, "__file__", str(init))


def test_the_source_tree_is_the_tree_whose_pyproject_names_the_project(monkeypatch, tmp_path):
    tree = tmp_path / "repo"
    (tree / "src" / "neurobrix").mkdir(parents=True)
    _engine_at(monkeypatch, tree / "src" / "neurobrix" / "__init__.py")
    assert pp._source_tree() is None                                    # no pyproject: not a source tree
    (tree / "pyproject.toml").write_text('[project]\nname = "another"\n')
    assert pp._source_tree() is None                                    # another project's tree
    (tree / "pyproject.toml").write_text('[project]\nname = "neurobrix"\nversion = "0.8.1"\n')
    assert pp._source_tree() == tree
    site = tmp_path / "venv" / "lib" / "python3.11" / "site-packages" / "neurobrix"
    site.mkdir(parents=True)
    _engine_at(monkeypatch, site / "__init__.py")
    assert pp._source_tree() is None                                    # an installed package
