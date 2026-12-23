"""The dictionaries the engine's text brick reads a language with (container contract 2.6 `flow.text_front_end.versions`):
UniDic, which gives the reading of Japanese words, published by its authors as one archive and in no Python package.

Installed as a program is, whole and once, in the store, where the engine keeps what it downloads: when a container that asks for one is
installed (`neurobrix import`), or by `neurobrix setup --dictionary`. A request never downloads one: absent, it is refused
with the command that installs it. Where each is published, its archive's sha256 and the files kept of it are
`config/runtime_matrix.yml` `dictionaries`."""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import shutil
import urllib.request
import zipfile
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable, Iterable, List, Mapping, Optional

from neurobrix.core.paths import store_dir

log = logging.getLogger(__name__)

#: a letter of `languages` -> the dictionary its words are read with, a key of `versions`
OF_LANGUAGE = {"j": "unidic"}
#: the file MeCab is started with beside its dictionary: no setting of the machine is read in its place
SETTINGS = "mecabrc"
#: the package that opens MeCab on them, a dependency of the engine
READER = "fugashi"


def published() -> Mapping[str, Mapping[str, Any]]:
    """Each dictionary the engine installs, by `<name>-<version>`."""
    from neurobrix.core.runtime.setup_resolver import load_runtime_matrix
    return load_runtime_matrix()["dictionaries"]


def folder_of(dictionary: str) -> Path:
    return store_dir(create=False) / "dictionaries" / dictionary


def has_its_reader() -> bool:
    """Whether the program that reads a dictionary is installed: it comes with the engine where its wheels are published."""
    return find_spec(READER) is not None


def installed(dictionary: str) -> Path:
    """The folder of `dictionary` (`unidic-3.1.0`), or its refusal with the command that installs it."""
    if not has_its_reader():
        raise RuntimeError(f"the words of this language are read with {READER}, which is not installed here (Python "
                           f"{platform.python_version()}, {platform.machine()}). It comes with neurobrix up to Python 3.14, on "
                           f"x86-64 alone where the system is Windows: reinstall neurobrix there.")
    folder = folder_of(dictionary)
    if not (folder / SETTINGS).is_file():
        raise RuntimeError(f"ZERO FALLBACK: the dictionary {dictionary} is not installed; it gives the reading of the words "
                           f"of this language. Install it with: neurobrix setup --dictionary {dictionary}")
    return folder


def asked_by(topology: Mapping[str, Any]) -> List[str]:
    """The dictionaries a container's languages are read with."""
    from neurobrix.core.config.container_contract import read_fact
    block = read_fact(topology, "flow", where="topology.json", kind=dict).get("text_front_end")
    if block is None:
        return []
    where = "topology.json flow.text_front_end"
    versions = read_fact(block, "versions", where=where, kind=dict)
    languages = read_fact(block, "languages", where=where, kind=list)
    return [f"{name}-{read_fact(versions, name, where=f'{where} versions', kind=str)}"
            for letter, name in OF_LANGUAGE.items() if letter in languages]


def of_model(folder: Path) -> List[str]:
    """`asked_by` the model installed in `folder`; one that cannot be read is said and asks for none: it stops neither the
    engine nor the other models. None either where their reader is not."""
    if not has_its_reader():
        return []
    try:
        return asked_by(json.loads((folder / "topology.json").read_text(encoding="utf-8")))
    except (RuntimeError, OSError, ValueError) as unread:
        log.warning(f"{folder.name}: what its languages are read with cannot be told ({unread})")
        return []


def missing(dictionaries: Iterable[str]) -> List[str]:
    return [name for name in dict.fromkeys(dictionaries) if not (folder_of(name) / SETTINGS).is_file()]


def entry_of(dictionary: str) -> Mapping[str, Any]:
    """Where `dictionary` is published, refused by its name when the engine installs none of that name."""
    entry = published().get(dictionary)
    if entry is None:
        raise RuntimeError(f"ZERO FALLBACK: the engine installs no dictionary {dictionary!r}; it installs "
                           f"{', '.join(published())}.")
    return entry


def install(dictionary: str, progress: Optional[Callable[[int], None]] = None) -> Path:
    """Download `dictionary`, check it is the archive its authors published, and put its files in place in one move: cut
    at any moment, it leaves nothing that could be taken for it, and the next call starts again. `progress` is told the
    bytes of each piece."""
    entry, folder = entry_of(dictionary), folder_of(dictionary)
    if (folder / SETTINGS).is_file():
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    needed, free = int(entry["archive_bytes"]) + int(entry["installed_bytes"]), shutil.disk_usage(folder.parent).free
    if free < needed:
        raise RuntimeError(f"the dictionary {dictionary} needs {needed / 1e9:.1f} GB to be installed in {folder.parent}, "
                           f"which has {free / 1e9:.1f} GB free.")
    from neurobrix.nbx.atomic_install import installing
    with installing(folder, label=f"install {dictionary}") as staged:
        for left in folder.parent.glob(f"{dictionary}.installing.*"):
            if left != staged:                           # of an install cut short: this one holds the lock
                shutil.rmtree(left, ignore_errors=True)
        archive = staged / "archive.zip"
        _download(entry["url"], archive, entry["sha256"], progress)
        with zipfile.ZipFile(archive) as held:
            for name in entry["files"]:
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                Path(held.extract(f"{entry['root']}/{name}", staged / "given")).replace(target)
        shutil.rmtree(staged / "given")
        archive.unlink()
        (staged / SETTINGS).touch()
    return folder


def _download(url: str, path: Path, sha256: str, progress) -> None:
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "neurobrix-setup"})
    with urllib.request.urlopen(request, timeout=120) as given, open(path, "wb") as out:
        for piece in iter(lambda: given.read(1 << 20), b""):
            out.write(piece)
            digest.update(piece)
            if progress is not None:
                progress(len(piece))
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"the archive at {url} is not the one published (sha256 {digest.hexdigest()}, {sha256} expected): "
                           f"nothing is installed.")
