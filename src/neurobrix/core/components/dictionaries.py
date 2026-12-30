"""The dictionaries the engine's text bricks read a language with (container contract 2.6 `flow.text_front_end.versions`,
`language_rules.versions`): UniDic, which gives the reading of Japanese words, and the model spacy-pkuseg cuts Chinese
with, each published by its authors as one archive and in no Python package.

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
import ssl
import urllib.request
import zipfile
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable, Iterable, List, Mapping, Optional

from neurobrix.core.paths import store_dir

log = logging.getLogger(__name__)

#: a letter of `languages` -> the dictionary its words are read with, a key of `versions`
OF_LANGUAGE = {"j": "unidic"}
#: the file MeCab is started with beside its dictionary, so that no setting of the machine is read in its place; the last
#: one written, it tells a folder that is whole
SETTINGS = "mecabrc"
#: a dictionary -> the package that opens it, a dependency of the engine
READERS = {"unidic": "fugashi"}


def published() -> Mapping[str, Mapping[str, Any]]:
    """Each dictionary the engine installs, by `<name>-<version>`."""
    from neurobrix.core.runtime.setup_resolver import load_runtime_matrix
    return load_runtime_matrix()["dictionaries"]


def folder_of(dictionary: str) -> Path:
    return store_dir(create=False) / "dictionaries" / dictionary


def reader_missing(dictionary: str) -> Optional[str]:
    """The package `dictionary` is opened with, when it is not installed here."""
    reader = READERS.get(dictionary.rsplit("-", 1)[0])
    return reader if reader is not None and find_spec(reader) is None else None


def installed(dictionary: str) -> Path:
    """The folder of `dictionary` (`unidic-3.1.0`), or its refusal with the command that installs it."""
    if (reader := reader_missing(dictionary)) is not None:
        raise RuntimeError(f"the words of this language are read with {reader}, which is not installed here (Python "
                           f"{platform.python_version()}, {platform.machine()}). It comes with neurobrix: "
                           f"reinstall neurobrix.")
    folder = folder_of(dictionary)
    if not (folder / SETTINGS).is_file():
        raise RuntimeError(f"ZERO FALLBACK: the dictionary {dictionary} is not installed; the words of this language are "
                           f"read with it. Install it with: neurobrix setup --dictionary {dictionary}")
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
        download(entry["url"], archive, entry["sha256"], progress)
        with zipfile.ZipFile(archive) as held:
            for name in entry["files"]:
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                Path(held.extract(f"{entry['root']}/{name}".lstrip("/"), staged / "given")).replace(target)
        shutil.rmtree(staged / "given")
        archive.unlink()
        (staged / SETTINGS).touch()
    return folder


def _ssl_context() -> ssl.SSLContext:
    """Verified TLS context backed by `certifi` so python.org macOS installs without cert.pem succeed."""
    import certifi
    return ssl.create_default_context(cafile=certifi.where())


def download(url: str, path: Path, sha256: Optional[str], progress: Optional[Callable[[int], None]]) -> None:
    """`url` in the file `path`, refused when it is not the archive of `sha256`; None where its files are checked instead."""
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "neurobrix-setup"})
    with urllib.request.urlopen(request, timeout=120, context=_ssl_context()) as given, open(path, "wb") as out:
        for piece in iter(lambda: given.read(1 << 20), b""):
            out.write(piece)
            digest.update(piece)
            if progress is not None:
                progress(len(piece))
    if sha256 is not None and digest.hexdigest() != sha256:
        raise RuntimeError(f"the archive at {url} is not the one published (sha256 {digest.hexdigest()}, {sha256} expected): "
                           f"nothing is installed.")
