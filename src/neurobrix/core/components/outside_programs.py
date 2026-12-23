"""A program of another author that a container asks for and that is in no Python package (container contract
`language_rules.tools`, amendment 68): its repository at one commit, whole and unmodified, the archives it reads beside its
code, and its packages, in a folder no other program sees.

Installed once in the store, with a container that asks for it (`neurobrix import`) or by `neurobrix setup`; a request
installs nothing. The engine installs the programs of `config/runtime_matrix.yml` `programs` and no other, and nothing a
container alone asks for: the data and the packages it names are those of that table or it is refused. Each file is checked
before the program can run: those of the source and the data against the digests of the table, each package, with all it
asks for, against those of `config/programs/<name>.txt`."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import zipfile
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Callable, Dict, Iterable, Mapping, NamedTuple, Optional, Tuple

from neurobrix.core.components.dictionaries import download
from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.paths import store_dir

Progress = Optional[Callable[[int], None]]

PACKAGES = Path(__file__).resolve().parents[2] / "config" / "programs"      # <name>.txt: every package of a program, by its digests


class Program(NamedTuple):
    """The program of `repository` at `revision`; `data` is {url: sha256} of the archives opened in its folder, `packages`
    {name: version}."""
    repository: str
    revision: str
    data: Mapping[str, str]
    packages: Mapping[str, str]

    @property
    def name(self) -> str:
        return f"{self.repository.rpartition('/')[2]}-{self.revision[:12]}"

    def entry(self) -> Mapping[str, Any]:
        """Its line of the engine's table, refused by its name when the engine installs no such program, or installs it with
        other data or other packages."""
        from neurobrix.core.runtime.setup_resolver import load_runtime_matrix
        known = load_runtime_matrix()["programs"]
        entry = known.get(self.name)
        if entry is None or entry["repository"] != self.repository or entry["revision"] != self.revision:
            raise RuntimeError(f"ZERO FALLBACK: the engine installs no program {self.repository} at {self.revision}; it "
                               f"installs {', '.join(known)}.")
        for what in ("data", "packages"):
            asked, held = dict(getattr(self, what)), entry[what]
            if asked != held:
                raise RuntimeError(f"ZERO FALLBACK: the container asks for the {what} {asked} with the program {self.name}; the "
                                   f"engine installs it with {held} alone.")
        return entry

    def folders(self) -> Tuple[Path, Path]:
        """(its source and data, its packages); packages are of one Python on one kind of machine."""
        self.entry()
        listed = hashlib.sha256((PACKAGES / f"{self.name}.txt").read_bytes()).hexdigest()[:8]
        machine = f"cp{sys.version_info[0]}{sys.version_info[1]}-{sysconfig.get_platform()}"
        home = store_dir(create=False) / "programs" / self.name
        return home / "source", home / f"packages-{machine}-{listed}"

    def installed(self) -> Tuple[Path, Path]:
        """`folders`, or the refusal that names the command that installs them."""
        if self.missing():
            raise RuntimeError(f"ZERO FALLBACK: the program {self.name} ({self.repository}) is not installed; this language "
                               f"is read with it. Install it with: neurobrix setup")
        return self.folders()

    def missing(self) -> bool:
        return not all(folder.is_dir() for folder in self.folders())

    def install(self, progress: Progress = None) -> None:
        """Put in place what is missing of it, each folder in one move: cut at any moment, an install leaves nothing that
        could be taken for the program."""
        from neurobrix.nbx.atomic_install import installing
        entry, (source, packages) = self.entry(), self.folders()
        source.parent.mkdir(parents=True, exist_ok=True)
        needed, free = int(entry["archive_bytes"]) + int(entry["installed_bytes"]), shutil.disk_usage(source.parent).free
        if free < needed:
            raise RuntimeError(f"the program {self.name} needs {needed / 1e9:.1f} GB to be installed in {source.parent}, "
                               f"which has {free / 1e9:.1f} GB free.")
        if not packages.is_dir():                        # first: what may fail on this machine costs the least
            with installing(packages, label=f"install the packages of {self.name}") as staged:
                _install_packages(self.name, staged)
        if not source.is_dir():
            with installing(source, label=f"install {self.name}") as staged:
                archive = source.parent / f"{staged.name}.archive"
                try:
                    download(entry["url"], archive, None, progress)
                    _open_source(archive, staged, entry["files_sha256"], self.name)
                    for url, sha256 in self.data.items():
                        download(url, archive, sha256, progress)
                        _open_data(archive, staged / entry["data_folder"], self.name)
                finally:
                    archive.unlink(missing_ok=True)


def program_of(block: Mapping[str, Any], where: str) -> Program:
    """The program a container's `block` names; git reads an address with or without its `.git` as one repository."""
    data = read_fact(block, "data", where=where, kind=list)
    repository = read_fact(block, "repository", where=where, kind=str).rstrip("/").removesuffix(".git")
    return Program(repository, read_fact(block, "revision", where=where, kind=str),
                   {read_fact(one, "url", where=f"{where}.data", kind=str): read_fact(one, "sha256", where=f"{where}.data", kind=str)
                    for one in data}, read_fact(block, "packages", where=where, kind=dict))


def _write(files: Iterable[Tuple[PurePosixPath, Callable[[], BinaryIO]]], folder: Path, name: str) -> Dict[str, str]:
    """Each file (its path, what opens it) written in `folder`; their digests by path. None is written outside the folder,
    nor over a file that is there."""
    held: Dict[str, str] = {}
    for path, opened in files:
        target = folder / path
        if path.is_absolute() or ".." in path.parts or not target.resolve().is_relative_to(folder.resolve()):
            raise RuntimeError(f"the archive of {name} writes outside its folder ({path}): nothing is installed.")
        if target.exists():
            raise RuntimeError(f"the archive of {name} writes over a file already there ({path}): nothing is installed.")
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with opened() as source, open(target, "wb") as out:
            while block := source.read(1 << 20):
                digest.update(block)
                out.write(block)
        held[path.as_posix()] = digest.hexdigest()
    return held


def _open_data(archive: Path, folder: Path, name: str) -> None:
    """The files of an archive a program reads beside its code, in `folder`."""
    with zipfile.ZipFile(archive) as held:
        _write(((PurePosixPath(one.filename), partial(held.open, one)) for one in held.infolist() if not one.is_dir()), folder, name)


def _open_source(archive: Path, folder: Path, expected: str, name: str) -> None:
    """The files of a repository's archive in `folder`, without the folder the archive puts them in. The archive is packed
    anew by its host: the digest is that of the files, each by its path, and is checked before the folder is named."""
    with tarfile.open(archive) as files:
        held = _write(((PurePosixPath(*PurePosixPath(member.name).parts[1:]), partial(files.extractfile, member))
                       for member in files if member.isfile()), folder, name)
    found = hashlib.sha256("".join(f"{held[path]}  {path}\n" for path in sorted(held)).encode()).hexdigest()
    if found != expected:
        raise RuntimeError(f"the files of {name} are not those of its commit (digest {found}, {expected} expected): nothing "
                           f"is installed.")


def _install_packages(name: str, folder: Path) -> None:
    """The packages of a program and what they ask for, in `folder`, from their published wheels alone, each of a version and
    a digest of its list: nothing of theirs is built, or run, here."""
    from neurobrix.core.runtime.package_installer import PYPI, installer_env, pip_install
    command = [*pip_install(), "--target", str(folder), "--only-binary", ":all:", "--index-url", PYPI,
               "--require-hashes", "-r", str(PACKAGES / f"{name}.txt")]
    done = subprocess.run(command, env=installer_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        said = [line.strip() for line in (done.stderr or done.stdout or "").splitlines() if line.strip()]
        raise RuntimeError(f"the packages of {name} are not installed for Python {sys.version_info[0]}.{sys.version_info[1]} "
                           f"on {sysconfig.get_platform()}: {' '.join(said[-3:]) or f'exit code {done.returncode}'}")
