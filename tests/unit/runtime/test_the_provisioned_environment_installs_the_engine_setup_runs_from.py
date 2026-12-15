"""The engine environment `neurobrix setup` provisions gets the engine the provisioning process runs from, never the
index's release of the same version number in its place: an engine installed from a git commit reinstalled
`neurobrix==<version>` there, and the provisioned environment ran the release, not the commit setup was run from.

What is installed (`python_provision.engine_requirement`): the source tree the engine runs from (editable when pip
recorded it so), else what pip recorded of the installed engine (`direct_url.json`): the commit of a git install, the
archive with the hash pip recorded (pip refuses changed bytes), the local file; the release only when pip recorded no
source; any other record is refused before a step runs. An environment that is reused has its engine removed first: pip
keeps an installed distribution of the requested version whatever source is named. The steps run with a fake runner:
no network, no Python download.

What each test would do if the code were wrong: a git install provisioned as `neurobrix==<version>` is red; a source
tree, editable or not, provisioned as the release is red; a release provisioned as anything but its pin is red; an
archive provisioned without its recorded hash is red; a remote archive with no hash provisioned as the release is red; a
reused environment that keeps its engine is red."""
import types
from pathlib import Path

import pytest

import neurobrix
from neurobrix.core.runtime import python_provision as pp

COMMIT = "f67d12022bbcd1749cfda1860c1448c19698f9d7"
GIT_RECORD = {"url": "https://github.com/NeuroBrix/neurobrix.git",
              "vcs_info": {"vcs": "git", "commit_id": COMMIT, "requested_revision": COMMIT}}


def _pip_install_of(monkeypatch, tmp_path, record, tree=None, calls=None, python_there=""):
    """The arguments the provisioned environment's pip installs the engine with, on a machine where pip recorded
    `record` for neurobrix and the engine runs from `tree` (None: an installed package); `python_there` is what the
    environment's Python answers (the target: the environment is reused). Every command run lands in `calls`."""
    calls = [] if calls is None else calls

    def run(cmd, **kw):
        calls.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(pp, "subprocess", types.SimpleNamespace(run=run))
    monkeypatch.setattr(pp, "shutil", types.SimpleNamespace(which=lambda name: "/usr/bin/uv"))
    monkeypatch.setattr(pp, "env_dir_for", lambda target: tmp_path / "env")
    monkeypatch.setattr(pp, "_engine_version", lambda: "0.8.1")
    monkeypatch.setattr(pp, "_python_of", lambda python, run: python_there)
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


def test_an_editable_tree_is_known_by_the_path_its_url_decodes_to(monkeypatch, tmp_path):
    tree = (tmp_path / "a checkout" / "neurobrix_src")
    tree.mkdir(parents=True)
    link = tmp_path / "linked"
    link.symlink_to(tree)
    for url in (tree.as_uri(), link.as_uri()):          # "%20" decoded; a link to the tree resolved to the tree
        record = {"url": url, "dir_info": {"editable": True}}
        assert _pip_install_of(monkeypatch, tmp_path, record, tree=tree) == ["-e", str(tree)]


HASH = "0" * 64


@pytest.mark.parametrize("archive", [{"hashes": {"sha256": HASH}}, {"hash": f"sha256={HASH}"},
                                     {"hash": f"sha256={HASH}", "hashes": {"md5": "1" * 32, "sha256": HASH}}],
                         ids=["hashes", "legacy-hash", "sha256-first"])
@pytest.mark.parametrize("wheel", ["file:///wheels/neurobrix-0.8.1-py3-none-any.whl",
                                   "https://example.org/neurobrix-0.8.1-py3-none-any.whl"], ids=["local", "remote"])
def test_an_archive_provisions_that_file_held_to_the_hash_pip_recorded(monkeypatch, tmp_path, archive, wheel):
    record = {"url": wheel, "archive_info": archive}
    assert _pip_install_of(monkeypatch, tmp_path, record) == [f"neurobrix @ {wheel}#sha256={HASH}"]


def test_a_local_wheel_an_older_pip_recorded_without_a_hash_provisions_that_file(monkeypatch, tmp_path):
    wheel = "file:///wheels/neurobrix-0.8.1-py3-none-any.whl"
    assert _pip_install_of(monkeypatch, tmp_path, {"url": wheel, "archive_info": {}}) == [f"neurobrix @ {wheel}"]


@pytest.mark.parametrize("record", [{"url": "https://example.org/neurobrix-0.8.1-py3-none-any.whl", "archive_info": {}},
                                    {"url": "https://example.org/neurobrix.git", "vcs_info": {"vcs": "git"}},
                                    {"url": "https://example.org/somewhere"}],
                         ids=["remote-archive-no-hash", "vcs-no-commit", "no-source-kind"])
def test_a_record_naming_no_exact_source_is_refused_before_any_step(monkeypatch, tmp_path, record):
    calls = []
    with pytest.raises(pp.EngineSourceRefused, match="install neurobrix refused") as refused:
        _pip_install_of(monkeypatch, tmp_path, record, calls=calls)
    assert calls == [] and isinstance(refused.value, pp.ProvisionFailed)     # setup reports it as a failed provision


def test_a_reused_environment_has_its_engine_removed_before_the_install(monkeypatch, tmp_path):
    calls = []
    wheel = "file:///wheels/neurobrix-0.8.1-py3-none-any.whl"
    record = {"url": wheel, "archive_info": {"hashes": {"sha256": HASH}}}
    assert _pip_install_of(monkeypatch, tmp_path, record, calls=calls, python_there="3.11") == [
        f"neurobrix @ {wheel}#sha256={HASH}"]
    pips = [c[3:] for c in calls if c[1:3] == ["-m", "pip"]]
    assert pips[0][0] == "uninstall" and pips[0][-2:] == ["-y", "neurobrix"] and pips[1][0] == "install"
    calls.clear()
    _pip_install_of(monkeypatch, tmp_path, record, calls=calls)              # a new environment holds no engine
    assert not [c for c in calls if c[1:4] == ["-m", "pip", "uninstall"]]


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
