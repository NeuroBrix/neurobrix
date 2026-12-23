"""The program of another author a language is read with (container contract `language_rules.tools`): its source checked by
its files' own digest, its data by theirs, its packages by those of the engine's list in a folder of their own, each in
place whole or not at all; no other program, data or package than the engine's table names, whatever a container says. No network: what is downloaded is a file of this test."""
import hashlib
import io
import ntpath
import re
import shutil
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.components import outside_programs as P
from neurobrix.core.runtime import setup_resolver

FILES = {"run.py": b"print(1)\n", "deep/table.txt": b"a b\n"}
URL, DATA = "https://example.test/source.tar.gz", "https://example.test/data.zip"


def _source(files=FILES, top="program-abc"):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as archive:
        archive.addfile(_folder(top))
        for name, content in files.items():
            member = tarfile.TarInfo(f"{top}/{name}")
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return out.getvalue()


def _folder(name):
    member = tarfile.TarInfo(name)
    member.type = tarfile.DIRTYPE
    return member


def _digest(files):
    lines = "".join(f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files))
    return hashlib.sha256(lines.encode()).hexdigest()


def _zip(name="model/weights.bin"):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("model/", b"")
        archive.writestr(name, b"w")
    return out.getvalue()


ARCHIVE = _zip()                                 # made once: an archive holds the time it was made at
PROGRAM = P.Program("https://example.test/who/program", "a" * 40, {DATA: hashlib.sha256(ARCHIVE).hexdigest()}, {"thing": "1.2"})
ENTRY = {"repository": PROGRAM.repository, "revision": PROGRAM.revision, "url": URL, "files_sha256": _digest(FILES),
         "archive_bytes": 10, "installed_bytes": 10, "data_folder": "resources",
         "data": dict(PROGRAM.data), "packages": dict(PROGRAM.packages)}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The table, the network and pip of a test: what each was asked, what it answers."""
    seen = SimpleNamespace(asked=[], pip=[], held={URL: _source(), DATA: ARCHIVE}, code=0, home=tmp_path / "programs")
    monkeypatch.setattr(P, "store_dir", lambda create=True: tmp_path)
    monkeypatch.setattr(P, "PACKAGES", tmp_path / "lists")
    P.PACKAGES.mkdir()
    (P.PACKAGES / f"{PROGRAM.name}.txt").write_text("thing==1.2 --hash=sha256:00")
    whole = setup_resolver.load_runtime_matrix()
    monkeypatch.setattr(setup_resolver, "load_runtime_matrix", lambda: {**whole, "programs": {PROGRAM.name: dict(ENTRY)}})

    def download(url, path, sha256, progress=None):
        seen.asked.append(url)
        if sha256 is not None and hashlib.sha256(seen.held[url]).hexdigest() != sha256:
            raise RuntimeError("not the file expected")
        Path(path).write_bytes(seen.held[url])

    def pip(command, **_):
        seen.pip.append(command)
        folder = Path(command[command.index("--target") + 1])
        (folder / "thing").mkdir(parents=True)
        return SimpleNamespace(returncode=seen.code, stderr="one\ntwo\nno wheel for this machine\n", stdout="")
    monkeypatch.setattr(P, "download", download)
    monkeypatch.setattr(P.subprocess, "run", pip)
    return seen


def _files(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_the_program_its_data_and_its_packages_are_put_in_place(world):
    assert PROGRAM.missing()
    with pytest.raises(RuntimeError, match="not installed.*neurobrix setup"):
        PROGRAM.installed()
    PROGRAM.install()
    source, packages = PROGRAM.installed()
    assert _files(source) == {**FILES, "resources/model/weights.bin": b"w"} and (packages / "thing").is_dir()
    assert {path.name for path in source.parent.iterdir()} == {"source", packages.name}, "the archive is not kept"
    command = world.pip[0]
    assert command[-3:] == ["--require-hashes", "-r", str(P.PACKAGES / f"{PROGRAM.name}.txt")] and command[command.index("--only-binary") + 1] == ":all:"
    PROGRAM.install()
    assert world.asked == [URL, DATA] and len(world.pip) == 1, "what is in place is not installed again"


def test_another_list_of_the_packages_is_another_folder(world):
    PROGRAM.install()
    source, _ = PROGRAM.folders()
    (P.PACKAGES / f"{PROGRAM.name}.txt").write_text("thing==1.2 --hash=sha256:01")
    assert PROGRAM.missing() and PROGRAM.folders()[0] == source
    PROGRAM.install()
    assert world.asked == [URL, DATA] and len(world.pip) == 2


@pytest.mark.parametrize("change", [
    {"packages": {"thing": "1.3"}}, {"packages": {"thing": "1.2", "evil": "1"}}, {"packages": {}}, {"data": {}},
    {"data": {DATA: "0" * 64}}, {"data": {**PROGRAM.data, "https://example.test/more.zip": "0" * 64}}])
def test_a_container_that_asks_for_anything_else_with_the_program_is_refused(world, change):
    """Installed or not: a package or an archive a container names is never installed, nor taken for the one in place."""
    asked, what = PROGRAM._replace(**change), next(iter(change))
    for _ in range(2):
        for call in (asked.install, asked.installed, asked.missing):
            with pytest.raises(RuntimeError, match=f"the container asks for the {what} .* with the program {PROGRAM.name}"):
                call()
        assert world.asked in ([], [URL, DATA]) and len(world.pip) == len(world.asked) // 2
        PROGRAM.install()


@pytest.mark.parametrize("name, why", [("../../out.py", "writes outside its folder"), ("/out.py", "writes outside its folder"),
                                       ("../run.py", "writes outside its folder"), ("table.txt", "writes over a file already there")])
def test_an_archive_of_data_never_leaves_its_folder_nor_replaces_a_file(world, monkeypatch, name, why):
    archive = _zip(name)
    program = PROGRAM._replace(data={DATA: hashlib.sha256(archive).hexdigest()})
    entry = {**ENTRY, "data": dict(program.data), "data_folder": "deep"}
    monkeypatch.setattr(setup_resolver, "load_runtime_matrix", lambda: {"programs": {PROGRAM.name: entry}})
    world.held[DATA] = archive
    with pytest.raises(RuntimeError, match=why):
        program.install()
    assert program.missing() and not program.folders()[0].exists() and not list(world.home.parent.rglob("out.py"))


@pytest.mark.parametrize("held, why", [
    ({URL: _source({**FILES, "run.py": b"print(2)\n"})}, "are not those of its commit"),
    ({URL: _source({**FILES, "more.py": b""})}, "are not those of its commit"),
    ({URL: _source({**FILES, "../../out.py": b"x"})}, "writes outside its folder"), ({DATA: b"other"}, "not the file expected")])
def test_a_source_that_is_not_the_one_expected_leaves_nothing(world, held, why):
    world.held.update(held)
    with pytest.raises(RuntimeError, match=why):
        PROGRAM.install()
    source, packages = PROGRAM.folders()
    assert PROGRAM.missing() and not source.exists() and {path.name for path in source.parent.iterdir()} == {packages.name}
    assert not list(world.home.parent.rglob("out.py"))


@pytest.mark.parametrize("name", ["C:\\out.py", "..\\out.py", "\\\\host\\share\\out.py"])
def test_a_path_written_the_way_of_windows_never_leaves_the_folder_there(tmp_path, name):
    """Such a name is one plain file elsewhere; on Windows it is a path, read here as Windows joins it."""
    from pathlib import PurePosixPath, PureWindowsPath

    class Folder(PureWindowsPath):
        resolve = lambda self: Folder(ntpath.normpath(str(self)))  # noqa: E731
        exists = lambda self: pytest.fail("the path is refused before the disk is asked")                               # noqa: E731
    with pytest.raises(RuntimeError, match="writes outside its folder"):
        P._write([(PurePosixPath(name), lambda: io.BytesIO(b"x"))], Folder("C:\\store\\program"), "program")


def test_packages_that_do_not_install_say_why_before_anything_is_downloaded(world):
    world.code = 1
    with pytest.raises(RuntimeError, match="not installed for Python .* one two no wheel for this machine"):
        PROGRAM.install()
    assert world.asked == [] and not any(folder.exists() for folder in PROGRAM.folders())


def test_a_disk_too_small_is_said_before_anything_is_written(world, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=19))
    with pytest.raises(RuntimeError, match="needs 0.0 GB"):
        PROGRAM.install()
    assert world.asked == [] == world.pip
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=20))
    PROGRAM.install()


@pytest.mark.parametrize("change", [{"repository": "https://example.test/other/program"}, {"revision": "a" * 39 + "b"}, {"revision": "b" * 40}])
def test_a_program_the_engine_s_table_does_not_name_is_refused(world, change):
    with pytest.raises(RuntimeError, match="the engine installs no program .*; it installs program-aaaaaaaaaaaa"):
        PROGRAM._replace(**change).install()
    assert world.asked == [] == world.pip


def test_a_container_names_its_program_whole():
    block = {"repository": PROGRAM.repository, "revision": PROGRAM.revision, "packages": {"thing": "1.2"},
             "data": [{"url": DATA, "sha256": PROGRAM.data[DATA]}]}
    assert P.program_of(block, "tools") == PROGRAM
    for written in (".git", "/", ".git/"):
        assert P.program_of({**block, "repository": PROGRAM.repository + written}, "tools") == PROGRAM, "one repository"
    for key in block:
        with pytest.raises(RuntimeError, match=f"has no '{key}'"):
            P.program_of({name: value for name, value in block.items() if name != key}, "tools")


def test_the_engine_s_own_table_is_complete():
    for name, entry in setup_resolver.load_runtime_matrix()["programs"].items():
        program = P.Program(entry["repository"], entry["revision"], entry["data"], entry["packages"])
        assert program.name == name and program.entry() == entry
        assert set(entry) >= set(ENTRY) and len(entry["files_sha256"]) == 64 and entry["revision"][:12] in name
        assert all(re.fullmatch("[0-9a-f]{64}", sha256) for sha256 in entry["data"].values())
        listed = (P.PACKAGES / f"{name}.txt").read_text().replace("\\\n", "").splitlines()
        pinned = [re.fullmatch(r"([a-z0-9.-]+)==([0-9.]+)( ; [^#]+?)?((?: +--hash=sha256:[0-9a-f]{64})+) *", line) for line in listed]
        assert pinned and all(pinned), "one version and digests for each package, and nothing else in the list"
        assert entry["packages"].items() <= {(line[1], line[2]) for line in pinned}


def test_setup_says_the_programs_it_would_install_then_installs_them(world, tmp_path, monkeypatch, capsys):
    import json
    from neurobrix.cli.commands import registry, setup
    monkeypatch.setattr(registry, "installed_model_dirs", lambda: [tmp_path / "speaks", tmp_path / "speaks_too"])
    monkeypatch.setattr(registry, "read_with", lambda folder: ([], [PROGRAM]))
    setup.cmd_setup(SimpleNamespace(json=True, branch=None))
    said = json.loads(capsys.readouterr().out)
    assert (said["dictionaries"], said["programs"], world.asked) == ([], [PROGRAM.name], [])
    monkeypatch.setattr(setup, "_set_up_the_runtime", lambda args: 0)
    assert setup.cmd_setup(SimpleNamespace(plan_only=True)) == 0 and world.asked == []
    assert capsys.readouterr().out.count(f"Program to install: {PROGRAM.name}") == 1
    assert setup.cmd_setup(SimpleNamespace()) == 0 and PROGRAM.installed()
    assert setup.cmd_setup(SimpleNamespace(plan_only=True)) == 0 and capsys.readouterr().out == "", "it is there"
