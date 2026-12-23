"""
neurobrix import/list/remove/clean/hub - Registry and model management commands.

All commands that manage ~/.neurobrix/store/ and ~/.neurobrix/cache/.
"""

import os
import sys
import json
import logging
import re
import shutil
import stat
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Optional

from neurobrix import __version__
from neurobrix.cli.utils import (
    REGISTRY_URL, IMPORT_EXAMPLES, format_size, get_cache_dir, get_store_dir,
)

# Optional test overrides (monkeypatch.setattr(reg, "STORE_DIR", ...)); resolved
# lazily on demand when None so importing this module performs zero fs writes.
STORE_DIR = None
CACHE_DIR = None


def _store_dir(create=True):
    return STORE_DIR if STORE_DIR is not None else get_store_dir(create=create)


def _cache_dir(create=True):
    return CACHE_DIR if CACHE_DIR is not None else get_cache_dir(create=create)


log = logging.getLogger(__name__)      # status and developer lines; results and tables are printed on stdout

def print_table(headers, rows) -> None:
    """A table on stdout, each column as wide as its longest cell; a column empty in every row is dropped."""
    keep = [i for i in range(len(headers)) if any(str(r[i]) for r in rows)]
    headers = [headers[i] for i in keep]
    rows = [[str(r[i]) for i in keep] for r in rows]
    widths = [max([len(str(h))] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
    for line in (headers, *rows):
        print("  ".join(str(c).ljust(w) for c, w in zip(line, widths)).rstrip())


# Headroom kept free after an import, so a disk is never handed back at 100 %.
IMPORT_DISK_MARGIN = 2 * 1024 ** 3


def _nearest_existing(path):
    """The closest existing ancestor - `disk_usage` needs a path that exists,
    and the store or cache may not have been created yet."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return str(p)


def import_peak_bytes(archive_bytes: int, keep: bool = True) -> int:
    """Bytes the disk must hold at the WORST moment of an import.

    The archive is written to the store, then extracted to the cache, and only
    deleted afterwards. So the peak is store + cache - about twice the archive -
    and removing the archive (the default) does not lower it: that frees space
    AFTER the extraction, not during it. Reporting the archive's size as the requirement
    would understate the moment that actually fails by half.
    """
    return int(archive_bytes) * 2


def disk_refusal(needed_bytes, free_bytes):
    """Why this import must not start, or None if it may.

    A user lost a 30.6 GB import at 98 % on a full disk: nothing had checked.
    The check goes BEFORE, and it declares BOTH numbers - what it needs and what
    there is - because a refusal that names only one of them cannot be acted on.

    An unknown size refuses nothing: the hub does not always publish one, and
    blocking on a number nobody has would stop imports that would have worked.
    Same rule as every other guard here.

    This is a check, NOT a resume. An import that dies at 98 % for another
    reason still loses everything; that is D-IMPORT-RESUMABLE-DOWNLOAD and it is
    a separate piece of work.
    """
    if not needed_bytes:
        return None
    needed, free = int(needed_bytes), int(free_bytes)
    if free >= needed + IMPORT_DISK_MARGIN:
        return None
    return (f"this import needs about {format_size(needed)} at its peak "
            f"(the archive is extracted before it is deleted, so the store and "
            f"the cache hold it at once) plus a {format_size(IMPORT_DISK_MARGIN)} "
            f"margin, and the disk has {format_size(free)} free")


# The mode an extracted container carries, whoever imported it.
CONTAINER_FILE_MODE = 0o644


class IncompleteDownload(RuntimeError):
    """The stream ended before the announced size - kept as a partial, never renamed."""


def partial_path(dest):
    """Where an unfinished download lives: beside its destination, named so that
    nothing reads it as a container (`.nbx` is what `import` extracts)."""
    from pathlib import Path
    dest = Path(dest)
    return dest.with_name(dest.name + ".part")


class HubUnanswered(RuntimeError):
    """The hub did not answer: no connection, no reply in time, a 5xx, or a body that is not JSON.
    `lines` say which hub (as configured), why, and what the person can do; another registry is only
    named as a command the person may run, never switched to."""

    def __init__(self, registry, why):
        self.lines = (f"ERROR: The hub at {registry} did not answer ({why}).",
                      "   Retry in a moment, and check your network connection.",
                      "   Another registry can be named with: --registry <url>")
        super().__init__(self.lines[0])


def _read_bounded_json(registry, resp, max_bytes: int):
    """Read at most `max_bytes` from a streamed HTTP response before JSON decoding."""
    headers = getattr(resp, "headers", None) or {}
    raw_len = headers.get("Content-Length") or headers.get("content-length")
    if raw_len is not None and str(raw_len).isdigit() and int(raw_len) > max_bytes:
        raise ValueError(f"Hub JSON response exceeds maximum size ({int(raw_len)} > {max_bytes} bytes).")
    buf = bytearray()
    iter_fn = getattr(resp, "iter_content", None)
    if callable(iter_fn):
        for chunk in iter_fn(chunk_size=65536):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(f"Hub JSON response exceeds maximum size ({len(buf)} > {max_bytes} bytes).")
        raw = bytes(buf)
    else:
        raw = getattr(resp, "content", b"")
        if len(raw) > max_bytes:
            raise ValueError(f"Hub JSON response exceeds maximum size ({len(raw)} > {max_bytes} bytes).")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise HubUnanswered(registry, "the reply is not JSON") from None


def hub_json(registry, url, max_bytes: Optional[int] = None, **kw):
    """GET `url` on the hub and return its JSON body. A hub that does not answer raises HubUnanswered;
    a 4xx stays the HTTPError the caller reads. When `max_bytes` is set, enforces a streaming byte cap."""
    import requests
    req_kw = dict(kw)
    if max_bytes is not None:
        req_kw["stream"] = True
    try:
        resp = requests.get(url, **req_kw)
    except (requests.ConnectionError, requests.Timeout):
        raise HubUnanswered(registry, "no connection or no reply in time") from None
    try:
        try:
            resp.raise_for_status()
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code >= 500:
                raise HubUnanswered(registry, f"HTTP {e.response.status_code}") from None
            raise
        if max_bytes is not None:
            return _read_bounded_json(registry, resp, int(max_bytes))
        try:
            return resp.json()
        except ValueError:
            raise HubUnanswered(registry, "the reply is not JSON") from None
    finally:
        close_fn = getattr(resp, "close", None)
        if callable(close_fn):
            close_fn()


def _json_object(resp):
    """A response's JSON body when it is an object, else None (no response, not JSON, or another JSON value)."""
    try:
        body = resp.json() if resp is not None else None
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


UPGRADE_COMMAND = "pip install -U neurobrix"


def hub_refusal_lines(e, what):
    """What the person reads when the hub refused (a 4xx): the hub's own message when its body has one, else its status
    and reason; a 426 adds the command that upgrades."""
    resp = e.response
    status = resp.status_code if resp is not None else 0
    body = _json_object(resp) or {}
    code = body.get("code", "")
    message = body.get("message") or body.get("error") or ""
    if not isinstance(message, str):
        message = ""
    if not message and resp is not None:
        message = (getattr(resp, "text", "") or "").strip()[:200] or (getattr(resp, "reason", "") or "")
    lines = [f"ERROR: {what} ({status}): {message or code or 'refused by the hub'}"]
    if code and message:
        lines.append(f"   Server error code: {code}")
    if status == 426:
        lines.append(f"   Your neurobrix ({__version__}) is too old for this hub: run {UPGRADE_COMMAND}")
    return lines


# The block an archive is read in, to hash it or to unpack one of its members.
STREAM_CHUNK = 1 << 24


def _bar(args, event):
    """The progress bar of one phase of `import` (`download`, `verify`, `extract`): tqdm on stderr for a person,
    `event` NDJSON lines under --json."""
    from neurobrix.cli.json_out import wants_json, NdjsonProgress
    if wants_json(args):
        return partial(NdjsonProgress, event=event)
    from tqdm import tqdm
    return tqdm


def install_dictionaries(args, names) -> list:
    """Install each dictionary of `names` that is absent, its size said before its first byte; the refusals of those that
    could not be."""
    from neurobrix.core.components import dictionaries
    return _install_each(args, "dictionary", ((name, partial(dictionaries.entry_of, name), partial(dictionaries.install, name))
                                              for name in dictionaries.missing(names)))


def install_programs(args, programs) -> list:
    """`install_dictionaries` of the programs of other authors a container asks for (`core/components/outside_programs`)."""
    absent = {program.name: program for program in programs if program.missing()}
    return _install_each(args, "program", ((name, program.entry, program.install) for name, program in absent.items()))


def _install_each(args, kind, asked) -> list:
    """Each of `asked`, (its name, what gives its entry of the table, what installs it): the refusals."""
    from http.client import HTTPException
    refused = []
    for name, entry_of, install in asked:
        try:
            entry = entry_of()
            log.info(f"Installing the {kind} {name}: {format_size(entry['archive_bytes'])} to download, "
                     f"{format_size(entry['installed_bytes'])} on the disk...")
            bar = _opened_bar(_bar(args, kind), entry["archive_bytes"], name)
            try:
                install(bar.update)
            finally:
                bar.close()
        except (RuntimeError, OSError, HTTPException) as refusal:
            refused.append(f"the {kind} {name} is not installed: {refusal}")
    return refused


def read_with(cache_path) -> tuple:
    """(the dictionaries, the programs) the languages of the container installed at `cache_path` are read with. One that
    cannot be read is said and asks for none: it stops neither the engine nor the other models. No dictionary either where
    its reader is not."""
    from neurobrix.core.components import dictionaries, language_steps
    folder = Path(cache_path)
    try:
        topology = json.loads((folder / "topology.json").read_text(encoding="utf-8"))
        names, programs = language_steps.read_with(topology, folder)
        return [name for name in (*dictionaries.asked_by(topology), *names) if not dictionaries.reader_missing(name)], programs
    except (RuntimeError, OSError, ValueError) as unread:
        log.warning(f"{folder.name}: what its languages are read with cannot be told ({unread})")
        return [], []


def _install_what_it_reads_with(args, cache_path) -> None:
    """What the languages of the container just installed are read with. One that cannot be fetched leaves the model
    installed: its other languages are spoken, and a request in this one names the command that installs it."""
    names, programs = read_with(cache_path)
    for refusal in install_dictionaries(args, names) + install_programs(args, programs):
        print(f"WARNING: {refusal}\n         Install it with: neurobrix setup", file=sys.stderr)
        _ev(args, "warning", message=refusal)


def _opened_bar(progress, total, desc):
    return progress(total=total, unit="B", unit_scale=True, unit_divisor=1024, desc=desc) if progress else None


def file_sha256(path, progress=None) -> str:
    """The sha256 of the file at `path`; `progress` (a tqdm-like factory) sees its bytes go by."""
    import hashlib
    h = hashlib.sha256()
    bar = _opened_bar(progress, os.path.getsize(path), Path(path).name)
    try:
        with open(path, "rb") as f:
            while chunk := f.read(STREAM_CHUNK):
                h.update(chunk)
                if bar:
                    bar.update(len(chunk))
    finally:
        if bar:
            bar.close()
    return h.hexdigest()


def _said_sha256(args, store_path) -> str:
    """The sha256 of an archive in the store, said before it starts: on a large archive it takes minutes."""
    log.info(f"Verifying {store_path.name} (sha256, {format_size(store_path.stat().st_size)})...")
    return file_sha256(store_path, progress=_bar(args, "verify"))


def refuse_unverified(args, store_path, want, hub_name) -> None:
    """The archive downloaded is the one the hub states, whatever host served it: else refused by name, kept as
    `<name>.unverified`, never extracted."""
    store_path = Path(store_path)
    got = _said_sha256(args, store_path)
    if want and got == want:
        return
    store_path.replace(kept := Path(str(store_path) + ".unverified"))
    _die(args, f"ERROR: the downloaded {store_path.name} is not the container the hub serves as {hub_name}: "
               f"its sha256 is {got}, the hub states {want or 'none'}.", f"   Kept, not installed: {kept}.")


def _download_container(args, url, store_path, file_size, want, hub_name) -> int:
    """`_fetch_container` holding the archive's download marker (`download_marker`) from its first byte to the end of
    its sha256 check, so `clean --store` never removes an archive or a partial an import is writing or reading - a slow
    download can leave its partial's mtime unchanged for minutes, so the file's age says nothing. Released on any exit;
    a second import of the same archive refuses while the first holds it."""
    from neurobrix.nbx.atomic_install import holding, InstallHeldByAnother
    try:
        with holding(download_marker(store_path), label=f"download {store_path.name}",
                     refusal=f"{store_path.name} is being downloaded by {{holder}}; wait for it to finish."):
            return _fetch_container(args, url, store_path, file_size, want, hub_name)
    except InstallHeldByAnother as e:
        _die(args, f"ERROR: {e}")


def _fetch_container(args, url, store_path, file_size, want, hub_name) -> int:
    """The hub's archive at `store_path`, verified; returns its size. An archive already there under its final name
    whose sha256 is the hub's (an earlier run reached 100 % and stopped while verifying or extracting) is reused,
    never fetched again; one with another sha256 (an older version a previous import left in the store) is replaced
    by a fresh download, never refused; else the archive is downloaded, resumed from its partial."""
    import requests
    file_name = store_path.name
    reused = False
    if want and store_path.is_file():
        log.info(f"{file_name} is already in the store: checking it before downloading it again.")
        reused = _said_sha256(args, store_path) == want
        if not reused:
            log.info(f"An older {file_name} in the store is replaced: downloading the hub's.")
            store_path.unlink()
    if not reused:
        try:
            download_resumable(url, store_path, total_hint=file_size, desc=file_name, get=requests.get,
                               on_retry=_retrying_event(args, file_name), progress=_bar(args, "download"))
        except requests.HTTPError as e:
            _die(args, f"ERROR: Download failed: {e}")
        except (requests.ConnectionError, requests.Timeout, IncompleteDownload) as e:
            part = partial_path(store_path)
            have = part.stat().st_size if part.exists() else 0
            _die(args, f"ERROR: Connection lost during download ({e}).",
                 f"   {format_size(have)} are kept in {part}; re-run the same command to resume from there.")
        refuse_unverified(args, store_path, want, hub_name)
    size = store_path.stat().st_size
    _ev(args, "downloaded", file=file_name, store=str(store_path), bytes=size, **({"reused": True} if reused else {}))
    return size


# A transient stall (a read timeout, a dropped connection, a stream torn mid-way, a 5xx) is retried from the
# partial, after each of these pauses in turn; a refusal (a 4xx) is not. The last failure is the one reported.
DOWNLOAD_RETRY_DELAYS_S = (2, 4, 8, 16)
DOWNLOAD_ATTEMPTS = len(DOWNLOAD_RETRY_DELAYS_S) + 1


def _transient(exc) -> bool:
    """A failure the next attempt may not meet: the stream or the connection broke, or the server failed (5xx)."""
    import requests
    if isinstance(exc, requests.HTTPError):
        return exc.response is not None and exc.response.status_code >= 500
    return isinstance(exc, (IncompleteDownload, requests.ConnectionError, requests.Timeout))


def download_resumable(url, dest, total_hint=0, desc="", get=None, progress=None, chunk_size=1 << 20,
                       on_retry=None):
    """Download `url` to `dest`, resuming a partial left by an earlier attempt.

    D-IMPORT-RESUMABLE-DOWNLOAD (2026-09-13). A 127 GB container took 86 minutes to
    move on this rack's own network, and an import that died at 98 % lost all of
    it: the stream was written straight to its final name and unlinked on any
    error. Now:

      * bytes go to `<dest>.part`; the final name appears only when the size the
        server announced has been reached (or, when it announced none, when the
        stream ended cleanly) - so a file named `.nbx` is never a fragment;
      * a `.part` found at entry is resumed with `Range: bytes=<have>-`; a server
        that answers 206 with a matching `Content-Range` gets appended to, one
        that answers 200 (no range support) is read from zero and the partial
        replaced - never appended to, which would splice two streams;
      * a stream that ends short of the announced size raises
        IncompleteDownload and KEEPS the partial, so the next run resumes;
      * a partial larger than the announced size is not trusted: it is dropped
        and the download restarts (a stale partial from another version of the
        file cannot be told from a good one by its length);
      * a transient failure (see `_transient`) is retried by itself, up to
        DOWNLOAD_ATTEMPTS times in all, resuming from the partial after each pause of
        DOWNLOAD_RETRY_DELAYS_S; each retry is one warning line ("Connection
        lost at <size>; retrying (2/5) in 4 s...") and one `on_retry(attempt,
        DOWNLOAD_ATTEMPTS, have, delay, exc)` call. Only the last failure is raised.

    `get` and `progress` are injected so the brick is testable against a local
    server and quiet in tests (the pause is `time.sleep`, which a test replaces);
    the import command passes `requests.get` and `tqdm`. Returns the final size in bytes.
    """
    if get is None:
        import requests
        get = requests.get
    part = partial_path(dest)
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            return _download_attempt(url, dest, total_hint, desc, get, progress, chunk_size)
        except Exception as exc:
            if attempt == DOWNLOAD_ATTEMPTS or not _transient(exc):
                raise
            delay = DOWNLOAD_RETRY_DELAYS_S[min(attempt, len(DOWNLOAD_RETRY_DELAYS_S)) - 1]
            have = part.stat().st_size if part.exists() else 0
            log.warning(f"Connection lost at {format_size(have)} ({exc}); retrying ({attempt + 1}/{DOWNLOAD_ATTEMPTS}) "
                        f"in {delay} s...")
            if on_retry:
                on_retry(attempt + 1, DOWNLOAD_ATTEMPTS, have, delay, exc)
            time.sleep(delay)


def _download_attempt(url, dest, total_hint, desc, get, progress, chunk_size):
    """One GET of `download_resumable`: resume from the partial, raise on any break, rename once complete."""
    dest = Path(dest)
    part = partial_path(dest)
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    resp = get(url, stream=True, timeout=30, headers=headers)
    resp.raise_for_status()
    total, mode = 0, "wb"
    if have and resp.status_code == 206:
        content_range = resp.headers.get("Content-Range", "")
        # bytes <start>-<end>/<total>; the start must be exactly what we have
        try:
            spec = content_range.split(" ", 1)[1]
            start = int(spec.split("-", 1)[0])
            total = int(spec.rsplit("/", 1)[1]) if "/" in spec and not spec.endswith("*") else 0
        except (IndexError, ValueError):
            start, total = -1, 0
        if start != have:
            raise IncompleteDownload(f"server resumed at byte {start}, partial holds {have}")
        mode = "ab"
    else:
        # 200 - the server ignored the range (or there was none): start over.
        have = 0
        total = int(resp.headers.get("content-length", 0) or 0) or int(total_hint or 0)
    if total and have > total:
        have, mode = 0, "wb"
    bar = progress(total=total or None, initial=have, unit="B", unit_scale=True, unit_divisor=1024,
                   desc=desc) if progress else None
    written = have
    try:
        with open(part, mode) as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                written += len(chunk)
                if bar:
                    bar.update(len(chunk))
    except Exception as exc:
        # Whatever broke the stream (a reset, a chunked-encoding tear, a timeout)
        # is one fact to the caller: the bytes so far are on disk and the next
        # run resumes. The original is chained for the log.
        raise IncompleteDownload(f"stream broke at {written} bytes: {exc}") from exc
    finally:
        if bar:
            bar.close()
    if total and written < total:
        raise IncompleteDownload(f"stream ended at {written} of {total} bytes")
    if total and written > total:
        part.unlink()
        raise IncompleteDownload(f"stream delivered {written} bytes for an announced {total}: not a resume")
    os.replace(part, dest)
    return dest.stat().st_size
CONTAINER_DIR_MODE = 0o755


def installed_model_dirs() -> list:
    """The cache entries that count as models, by name."""
    folder = _cache_dir()
    return [d for d in (sorted(folder.iterdir()) if folder.is_dir() else ()) if is_installed_model_dir(d)]


def is_installed_model_dir(d) -> bool:
    """A cache entry that counts as a model: a directory with a manifest that is
    none of the things an install leaves beside the final name - a staging tree,
    a lock, or a tree renamed aside during the swap. Each of those can carry a
    `manifest.json` while being incomplete or on its way out, so the test is
    `is_install_artifact`, never an equality against one suffix."""
    from pathlib import Path
    from neurobrix.nbx.atomic_install import is_install_artifact
    d = Path(d)
    return d.is_dir() and not is_install_artifact(d.name) and (d / "manifest.json").exists()


def installing_path(cache_path) -> "Path":
    """Where an import extracts before the final name exists, beside it.

    The name carries THIS host and THIS pid - `<name>.installing.<host>.<pid>` -
    because the old shared `<name>.installing` let two machines extract into one
    directory and each remove the other's tree as "a previous import that died".
    Model discovery keys on `<dir>/manifest.json`, and a staging tree carries one
    from its first member on, so the suffix is also the mark every reader skips.
    """
    from neurobrix.nbx.atomic_install import staging_path
    return staging_path(cache_path)


def extract_container(store_path, cache_path, progress=None):
    """Extract a `.nbx` and give the result a mode that does not depend on the
    importer's environment.

    `zipfile.extractall` does NOT apply the permission bits stored in the
    archive: every file takes the umask of whatever process ran the import.
    Measured on this machine - two models imported in May carried their whole
    content owner-only (manifest, profile, weights index, topology, twelve
    files) while a third imported in August was world-readable. Same engine,
    same archives, different shell. In an engine that sells determinism, the
    state on disk of an artefact must not depend on who unpacked it.

    The member path check that was already here is kept and runs FIRST: a member
    resolving outside the cache directory is refused before anything is written.
    Each member is then written to the path that check resolved, block by block,
    so `progress` (a tqdm-like factory) sees the unpacked bytes go by.
    """
    import zipfile

    cache_path = Path(cache_path)
    root = os.path.realpath(str(cache_path))
    with zipfile.ZipFile(store_path, "r") as zf:
        targets = []
        for info in zf.infolist():
            resolved = os.path.realpath(os.path.join(str(cache_path), info.filename))
            if not resolved.startswith(root + os.sep) and resolved != root:
                raise ValueError(
                    f"Security: path traversal detected in archive member: {info.filename}")
            targets.append((info, resolved))
        cache_path.mkdir(parents=True, exist_ok=True)
        bar = _opened_bar(progress, sum(info.file_size for info, _ in targets), Path(store_path).name)
        try:
            for info, resolved in targets:
                if info.is_dir():
                    os.makedirs(resolved, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(resolved), exist_ok=True)
                with zf.open(info) as src, open(resolved, "wb") as dst:
                    while chunk := src.read(STREAM_CHUNK):
                        dst.write(chunk)
                        if bar:
                            bar.update(len(chunk))
        finally:
            if bar:
                bar.close()

    # umask applies at creation, so the mode is set afterwards - on the tree as
    # it now stands, directories included.
    for dirpath, dirnames, filenames in os.walk(str(cache_path)):
        os.chmod(dirpath, CONTAINER_DIR_MODE)
        for name in filenames:
            os.chmod(os.path.join(dirpath, name), CONTAINER_FILE_MODE)
    os.chmod(str(cache_path), CONTAINER_DIR_MODE)


def _ev(args, name: str, **fields) -> None:
    """One lifecycle event of `import` under --json (nothing otherwise)."""
    from neurobrix.cli.json_out import wants_json, event
    if wants_json(args):
        event("import", name, fields)


def _retrying_event(args, file_name):
    """The `on_retry` of the import's download: one `retrying` event per retry under --json (the line is the brick's)."""
    def on_retry(attempt, attempts, have, delay, exc):
        _ev(args, "retrying", file=file_name, attempt=attempt, attempts=attempts, bytes=have, delay_s=delay,
            reason=str(exc))
    return on_retry


def _die(args, *lines: str, code: int = 1):
    """Refuse: the human lines (stderr under --json), one `error` event
    carrying the first line, then exit. Every refusal of `import` ends here
    so a client always reads a terminal event."""
    for line in lines:
        log.error(line)
    _ev(args, "error", message=lines[0] if lines else "refused")
    sys.exit(code)


def cmd_import(args):
    """Download model from NeuroBrix registry and extract to local cache.
    Under --json: one NDJSON event per phase on stdout (`info`, `license`,
    `download` with real byte counts, `downloaded`, `extracting`, `installed`,
    `done` - or `error`), every human line on stderr (Studio requests 5, 6)."""
    from neurobrix.cli.json_out import wants_json, human_lines_to_stderr
    with human_lines_to_stderr(wants_json(args)):
        _import_body(args)


def _accept_license(args, org: str, name: str, license_id: str, license_name: str, full_url: str) -> None:
    """Show the model's license and record its acceptance, by flag, by environment or at the prompt; anything else ends
    the import."""
    from neurobrix.cli.json_out import wants_json

    # Non-interactive acceptance: --accept-license flag or NBX_ACCEPT_LICENSE=1
    accepted_via = None
    if getattr(args, "accept_license", False):
        accepted_via = "--accept-license"
    elif os.environ.get("NBX_ACCEPT_LICENSE") == "1":
        accepted_via = "NBX_ACCEPT_LICENSE=1"

    # The notice is the question a person answers; accepted by flag, it is a developer line
    _say = log.debug if accepted_via else print
    _say("LICENSE NOTICE")
    _say(f"   Vendor: {org}")
    _say(f"   License: {license_name}")
    if full_url:
        _say(f"   Full text: {full_url}")
    _say("   This model is distributed under the license above.")
    _say("   NeuroBrix does not modify the original license terms.")
    _say("   You are responsible for complying with the license.")
    _say("   THIS LICENSE REQUIRES EXPLICIT ACCEPTANCE.")

    if accepted_via:
        _record_license_acceptance(org, name, license_id)
        log.debug(f"   License accepted via {accepted_via}.")
        _ev(args, "license", license=license_id, accepted_via=accepted_via)
    else:
        # A client never answers a prompt: under --json the licence is
        # an explicit parameter (--accept-license) or a refusal that
        # names it - the prompt is for a person at a terminal.
        if wants_json(args) or not sys.stdin.isatty():
            _print_noninteractive_license_help(args.model_ref, license_name, full_url)
            _die(args, f"ERROR: license '{license_id}' requires explicit acceptance: "
                 f"re-run with --accept-license (full text: {full_url or 'see the hub'})")

        try:
            reply = input("\n   Accept license terms? [yes/No]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            _print_noninteractive_license_help(args.model_ref, license_name, full_url)
            sys.exit(1)

        if reply != "yes":
            print("   License declined. Download cancelled.")
            sys.exit(1)

        _record_license_acceptance(org, name, license_id)
        print("   License accepted.\n")
        _ev(args, "license", license=license_id, accepted_via="prompt")


def _import_body(args):
    import requests

    registry = args.registry or REGISTRY_URL
    model_ref = args.model_ref

    if "/" not in model_ref:
        _die(args, f"ERROR: Invalid model reference '{model_ref}'",
             f"Expected format: org/name (e.g., {IMPORT_EXAMPLES[0]})")

    org, name = model_ref.split("/", 1)

    log.debug(f"Registry: {registry}")

    # Check if already cached. An entry whose name is recorded answers here, with no network; one installed
    # before 0.6.3 (no record) goes on to the hub record, which gives the name to record (nbx/names.py).
    from neurobrix.nbx.names import entry_of_container, recorded_name, record_name
    cache_path = _cache_dir() / name
    given = Path(args.container).expanduser() if getattr(args, "container", None) else None
    if cache_path.exists() and (cache_path / "manifest.json").exists() and not args.force and given is None \
            and recorded_name(cache_path) is not None:
        log.debug(f"Model already installed: {cache_path}")
        print(f"{recorded_name(cache_path)} is already installed (--force re-downloads).")
        _ev(args, "installed", model=f"{org}/{name}", cache=str(cache_path), already=True)
        _ev(args, "done", model=f"{org}/{name}", cache=str(cache_path))
        sys.exit(0)

    # 1. Get model metadata
    log.debug("[1/4] Fetching model info...")
    try:
        model_info = hub_json(registry, f"{registry}/api/models/{org}/{name}", timeout=10)
    except HubUnanswered as e:
        if cache_path.exists() and (cache_path / "manifest.json").exists() and not args.force:
            # Installed before 0.6.3, and the registry that gives its name cannot be asked: nothing is recorded
            # (the name is the hub's, never guessed from what was typed); the model stays usable as it was.
            print(f"{name} is already installed; its name is not recorded yet: the registry at {registry} is not "
                  f"reachable (import it again once it is).")
            _ev(args, "installed", model=f"{org}/{name}", cache=str(cache_path), already=True)
            _ev(args, "done", model=f"{org}/{name}", cache=str(cache_path))
            sys.exit(0)
        _die(args, *e.lines)
    except requests.HTTPError as e:
        status = e.response.status_code if e.response is not None else 0
        if status == 404:
            _die(args, f"ERROR: Model '{org}/{name}' not found on registry.",
                 f"Browse available models: {registry}")
        _die(args, *hub_refusal_lines(e, "Registry refused the model lookup"))

    model_data = model_info.get("model", model_info)
    # The model's one name, as the hub record gives it (its own case), recorded beside the entry it installs or
    # finds installed (nbx/names.py).
    hub_name = model_data.get("slug") or f"{org}/{name}"
    hub_sha = model_data.get("sha256") or None       # the container's sha256 as the hub record states it
    if given is not None:
        # a local copy of the hub's file: verified before anything is answered; installed below, or its entry named
        if not given.is_file():
            _die(args, f"ERROR: --container {given}: no such file.")
        if not hub_sha or (_got := file_sha256(given)) != hub_sha:
            _die(args, f"ERROR: --container {given} cannot be verified as the container the hub serves as {hub_name}: "
                       + (f"its sha256 is {_got}, the hub states {hub_sha}." if hub_sha else "the hub states no sha256."))
    # "already installed", asked on every name the record gives the container BEFORE any byte is fetched: on the slug
    # alone (`..._diffusers`), a second import of Sana downloaded 9 GB to learn it (2026-11-08). An entry found with no
    # name record is named only once its files match the hub's container, against the file given and
    # verified above (`_name_installed_entry`); with no file it stays as it is, unnamed and usable, nothing downloaded:
    # a rebuilt tree under the model's directory name was recorded with a hub name and sha256 it never came from
    # (2026-12-20).
    if not args.force:
        # the file's stem without its build stamp: the cache entry never carries one (`_strip_build_stamp`)
        _file_stem = _strip_build_stamp(Path(str(model_data.get("fileUrl") or "")).stem)
        # and the entry whose record names the hub's container sha256 (installed under its manifest's own name)
        _by_sha = entry_of_container(_cache_dir(), hub_sha) if hub_sha else None
        for _as in dict.fromkeys(n for n in (name, model_data.get("name"), _file_stem, _by_sha and _by_sha.name) if n):
            _there = _cache_dir() / _as
            if _there.exists() and (_there / "manifest.json").exists():
                log.debug(f"Model already installed under its own name: {_there}")
                _had = recorded_name(_there)
                if _had is None and given is None:
                    print(f"{_as} is installed; its name is not recorded: nothing proves its content is the container "
                          f"the hub serves as {hub_name}. Record it with `neurobrix import {hub_name} --container "
                          f"<file.nbx>` (the hub's file, checked against the installed entry), or install the hub's "
                          f"container over it with --force.")
                elif _had is None:
                    _name_installed_entry(args, _there, given, hub_name, hub_sha)
                else:
                    print(f"{_had} is already installed (--force re-downloads).")
                _ev(args, "installed", model=f"{org}/{name}", installed_as=_as, cache=str(_there), already=True)
                _ev(args, "done", model=f"{org}/{name}", installed_as=_as, cache=str(_there))
                sys.exit(0)
    file_size = int(model_data.get("fileSize", 0))
    category = model_data.get("category", "unknown")
    description = model_data.get("description", "")
    # A model whose record carries NO license is free: downloaded and used with no acceptance asked; one that carries
    # a license has it shown and accepted at import, by everyone (Hocine Benkelaya 2026-11-01 21:26, via the maintainer 21:35).
    license_id = model_data.get("license") or None
    license_name = model_data.get("licenseName", license_id or "none (free)")
    license_url = model_data.get("licenseUrl", "")
    is_gated = model_data.get("gated", False)

    log.info(" · ".join([f"{org}/{name}", str(category), *([format_size(file_size)] if file_size > 0 else []),
                         f"license: {license_name}"]))
    if description:
        log.debug(f"   Description: {description}")
    _ev(args, "info", model=f"{org}/{name}", category=category, bytes=file_size,
        license=license_id, license_name=license_name, gated=bool(is_gated))

    # Before a byte is fetched. A 30.6 GB import died at 98 % on a full disk
    # because nothing looked first; the peak is store + cache, about twice the
    # archive, and removing the archive afterwards does not lower it. Both numbers are declared.
    if file_size > 0:
        import shutil as _shutil
        # a container given here is not copied to the store: the extraction alone needs room
        _need = file_size if given else import_peak_bytes(file_size, keep=not getattr(args, "no_keep", False))
        _free = min(
            _shutil.disk_usage(_p).free
            for _p in {_nearest_existing(_store_dir()), _nearest_existing(_cache_dir())})
        _refusal = disk_refusal(_need, _free)
        if _refusal:
            _die(args, f"ERROR: not enough disk for this import - {_refusal}.",
                 "       Free space, or import to a device that has it.")
        log.debug(f"   Disk: {format_size(_need)} needed at peak, "
                  f"{format_size(_free)} free")

    # License acceptance - hub is the source of truth; every model WITH a license is accepted at import (Hocine Benkelaya
    # 2026-11-01), gated or not: the hub's `gated` flag only says whether the hub itself asks a login first. A model
    # without one is free: no question.
    if license_id and not _is_license_accepted(org, name):
        full_url = ""
        if license_url:
            full_url = license_url if license_url.startswith("http") else f"{registry}{license_url}"
        _accept_license(args, org, name, license_id, license_name, full_url)

    if given is not None:                            # the container verified above stands for the download
        store_path, file_name = given, given.name
        actual_size = given.stat().st_size
        _ev(args, "downloaded", file=file_name, store=str(store_path), bytes=actual_size, local=True)
    else:
        # 2. Get signed download URL
        log.debug("[2/4] Getting download URL...")
        try:
            # Who asks: the engine's command line, by name and version - the hub serves the engine client without a
            # session (the user accepted at this terminal) and sends a browser without one to its login (the owner,
            # 2026-11-02 15:01); the acceptance itself only when there is a licence, accepted above.
            from neurobrix import __version__ as _nbx_version
            headers = {"X-NeuroBrix-Client": f"neurobrix-cli/{_nbx_version}"}
            if license_id:
                headers["X-License-Accepted"] = "true"
            download_info = hub_json(registry, f"{registry}/api/models/{org}/{name}/download",
                                     headers=headers, timeout=10)
        except HubUnanswered as e:
            _die(args, *e.lines)
        except requests.HTTPError as e:
            server_error = _json_object(e.response) or {}
            message = server_error.get("message") or server_error.get("error") or ""
            if server_error.get("code") == "LICENSE_LOGIN_REQUIRED":
                _die(args,
                     f"ERROR: {message}" if message else
                     "ERROR: License acceptance on the hub is required for this model.",
                     "The hub requires a logged-in license acceptance for this model.",
                     f"Log in on {registry}, accept the license for {org}/{name}, then retry the import.")
            _die(args, *hub_refusal_lines(e, "Failed to get download URL"))

        file_name = download_info.get("fileName", f"{name}.nbx")
        if not (download_url := download_info.get("url")):
            _die(args, "ERROR: Registry did not return a download URL.",
                 "The model may not have a .nbx file uploaded yet.")

        # 3. Download .nbx to store/
        log.debug(f"[3/4] Downloading {file_name}...")
        _store_dir().mkdir(parents=True, exist_ok=True)
        store_path = _store_dir() / file_name
        actual_size = _download_container(args, download_url, store_path, file_size,
                                          download_info.get("sha256") or hub_sha, hub_name)

    # 4. Extract to cache/ - into a staging directory beside the final name,
    # renamed in one motion at the end: a model is visible (to `list`, to
    # `run`, to a client) only after its extraction succeeded, never as a
    # half-written directory that already carries a manifest (Studio request 6).
    log.info(f"Extracting {store_path.name}...")
    _cache_dir().mkdir(parents=True, exist_ok=True)
    _ev(args, "extracting", store=str(store_path), cache=str(cache_path))

    import zipfile
    if not zipfile.is_zipfile(store_path):
        _die(args, "ERROR: Downloaded file is not a valid .nbx (ZIP) archive.")
    # The cache slot carries the MANIFEST's model name, never the hub slug: a hub record is
    # a name someone typed, the manifest's is the name the container was built under (the
    # Hugging Face repository's). Twenty-nine hub records carried a hand case or a hand
    # shortening of their repository (2026-09-26); installing under the slug would have
    # produced a directory the runtime's naming door refuses. Read from the archive
    # before anything is written.
    with zipfile.ZipFile(store_path) as _zf:
        _declared = json.loads(_zf.read("manifest.json")).get("model_name")
    if not _declared:
        _die(args, "ERROR: the downloaded .nbx declares no model_name in its manifest.")
    if _declared != cache_path.name:
        log.debug(f"   The container declares model_name {_declared!r}; the hub record is named "
                  f"{cache_path.name!r}. Installing under the container's own name.")
        cache_path = _cache_dir() / _declared
        # The "already installed" answer, asked again on the name that will be written - the
        # pre-check above could only ask on the slug, before the archive existed. `--force`
        # keeps its contract: without it nothing installed is swapped over.
        if cache_path.exists() and (cache_path / "manifest.json").exists() and not args.force:
            log.debug(f"Model already installed under its own name: {cache_path}")
            if recorded_name(cache_path) is None:
                _name_installed_entry(args, cache_path, store_path, hub_name, hub_sha)
            else:
                print(f"{recorded_name(cache_path)} is already installed (--force re-downloads).")
            _ev(args, "installed", model=f"{org}/{name}", installed_as=_declared, cache=str(cache_path), already=True)
            _ev(args, "done", model=f"{org}/{name}", installed_as=_declared, cache=str(cache_path))
            sys.exit(0)
    # The staging tree, the lock and the two-rename swap are one brick, shared
    # with `NBXCache.extract`: the cache is often a mounted export, and the old
    # code here removed the live tree BEFORE renaming staging over it, leaving
    # the model absent for the length of a recursive delete and destroying the
    # copy a run on another machine was loading from.
    from neurobrix.nbx.atomic_install import installing, InstallHeldByAnother
    try:
        with installing(cache_path, label=f"import {org}/{name}") as staging:
            extract_container(store_path, staging, progress=_bar(args, "extract"))
            record_name(staging, hub_name, container_sha256=hub_sha)   # the name lands with the entry, in the same swap
    except InstallHeldByAnother as e:
        _die(args, f"ERROR: {e}")
    log.debug(f"   Extracted: {cache_path}")
    _ev(args, "installed", model=f"{org}/{name}", installed_as=_declared, cache=str(cache_path), already=False)
    archive = _settle_archive(args, store_path, given, actual_size)
    _install_what_it_reads_with(args, cache_path)
    log.debug(f"Installed in the cache entry {_declared}, named {hub_name}. Remove with: neurobrix remove {_declared}")
    print(_installed_line(hub_name, f"{org}/{name}", cache_path))
    _ev(args, "done", model=f"{org}/{name}", installed_as=_declared, cache=str(cache_path), **archive)


def _name_installed_entry(args, entry: Path, archive: Path, hub_name: str, hub_sha: str) -> None:
    """Record the hub name on an entry `import` found installed with no name record, once its content is proven to be
    the hub's container: `archive` is the hub's, already verified by its sha256 (the file given, or the download).
    An entry of other content is refused by name, its record left unwritten: the name and sha256 recorded say where the
    entry came from, and `entry_of_container` answers by them."""
    from neurobrix.nbx.atomic_install import InstallHeldByAnother, holding, lock_path
    from neurobrix.nbx.names import entry_differs_from_container, record_name
    # The comparison and the record are one step under the entry's install lock, the one an install over it takes:
    # an install cannot swap another tree in between, so the name lands on the files it was compared with.
    try:
        with holding(lock_path(entry), label=f"name {hub_name}", refusal=(
                f"{entry.name} is being installed by {{holder}}; its name is not recorded. Run the import again "
                f"once that install has finished.")):
            why = entry_differs_from_container(entry, archive)
            if why is None:
                record_name(entry, hub_name, container_sha256=hub_sha)
    except InstallHeldByAnother as e:
        _die(args, f"ERROR: {e}")
    if why is not None:
        _die(args, f"ERROR: {entry} is installed but is not the container the hub serves as {hub_name} "
                   f"(sha256 {hub_sha}): {why}. Its name is not recorded.",
             f"   Install the hub's container over it with: neurobrix import {hub_name} --force")
    print(f"{hub_name} is already installed; its files match the hub's container and its name is now recorded "
          f"(neurobrix list shows it).")


def _keeps_archive(args) -> bool:
    """Whether the import keeps the archive it downloaded: `--keep` or `--no-keep` on this import, else the
    `keep_archive` setting (`neurobrix config set keep_archive true`), false by default."""
    if getattr(args, "keep", False):
        return True
    if getattr(args, "no_keep", False):
        return False
    from neurobrix.core import settings
    try:
        return settings.get("keep_archive")
    except settings.SettingRefused as e:
        # Read once the model is installed: an unreadable setting must not turn a finished import into a failure.
        # The archive stays (the safe side) and the line says how to set the value again.
        print(f"{e}: the archive is kept.")
        return True


def _settle_archive(args, store_path, given, size: int) -> dict:
    """After a successful install (verified, extracted, renamed into place): one copy per model. The archive this
    import downloaded or reused from the store leaves the store unless it is kept by choice; a container the person
    gave (`--container`) is theirs and never deleted, wherever it lies - told by how the path arrived, not by where it
    is. Called only once the install succeeded: a failed verification or extraction exits before, keeping the archive
    for the next try. Returns the `done` event's archive fields."""
    if given is not None or _keeps_archive(args):
        log.debug(f"   Store: {store_path} (kept)")
        return {"store": str(store_path), "archive_kept": True, "archive_removed": None}
    store_path.unlink()
    print(f"Removed the downloaded archive {store_path.name} ({format_size(size)}): the model is installed; keep "
          f"archives with --keep or `neurobrix config set keep_archive true`.")
    return {"store": None, "archive_kept": False, "archive_removed": str(store_path)}


def _suggest_run_command(name: str, cache_path) -> str:
    """The closing line of `import`, built from the family's declared inputs.

    It used to assume every model is prompt-driven and printed
    `--prompt "..."` for all of them, so the last line a newcomer read before
    their first run was a command that could not work - an upscaler answered
    it with `ZERO FALLBACK: family 'upscaler' requires --input-image`
    (hub walkthrough, 2026-09-03).

    The family YAML already declares `inputs.required`, so the suggestion is
    read from there. No family cascade: adding a family to the taxonomy must
    not require touching this function (R32).
    """
    try:
        import json as _json

        manifest = _json.loads((Path(cache_path) / "manifest.json").read_text(encoding="utf-8"))
        family = manifest.get("family")
        if not family:
            raise ValueError("no family in manifest")

        from neurobrix.core.runtime.output_dispatch import get_family_config

        required = (get_family_config(family).get("inputs") or {}).get("required") or []
    except Exception:
        # Unknown family or unreadable manifest: fall back to the bare command
        # rather than inventing flags the model may not accept.
        return f"neurobrix run --model {name}"

    parts = [f"neurobrix run --model {name}"]
    for entry in required:
        # an entry naming alternatives (["--prompt", "--turns"]) suggests its first
        flag = entry[0] if isinstance(entry, (list, tuple)) else entry
        # Placeholder derived mechanically from the flag, so a new required
        # input needs no table here: --input-image -> IMAGE, --audio -> AUDIO.
        placeholder = flag.lstrip("-").split("-")[-1].upper()
        parts.append(f'{flag} "..."' if placeholder == "PROMPT"
                     else f"{flag} <{placeholder}>")
    return " ".join(parts)


def _strip_build_stamp(stem: str) -> str:
    """`Model.20260828T183831` -> `Model`.

    Store filenames carry a build stamp; extracted cache directories do not.
    Anything comparing the two must normalise first.
    """
    return re.sub(r"\.\d{8}T\d{6}$", "", stem)


def _installed_line(hub_name: str, asked: str, cache_path) -> str:
    """What `import` says last: the model's one name and the command that runs it - and, first, that the hub names the
    model otherwise than it was asked, when it does (the name typed is then not one `run` accepts)."""
    other = "" if hub_name.lower() == asked.lower() else f"The hub names this model {hub_name} (asked: {asked}).\n"
    return f"{other}Installed {hub_name} · run: {_suggest_run_command(hub_name, cache_path)}"


def _hub_names_of_unrecorded(entries) -> dict:
    """For entries installed before 0.6.3 (no name record): their hub names from the registry, matched on the
    names a hub record gives its container (its `name`, its file's stem), as `import` matches them. Asked only
    when such an entry exists; an unreachable registry gives none (the note then says `<org>/<entry>`)."""
    if not entries:
        return {}
    import requests
    try:
        resp = requests.get(f"{REGISTRY_URL}/api/models?limit=100", timeout=5)
        resp.raise_for_status()
        records = resp.json().get("models", [])
    except (requests.RequestException, ValueError) as e:
        log.debug(f"[list] registry not reachable for the hub names ({e})")
        return {}
    found = {}
    for rm in records:
        slug = rm.get("slug")
        if not slug:
            continue
        for n in (rm.get("name"), _strip_build_stamp(Path(str(rm.get("fileUrl") or "")).stem)):
            if n in entries:
                found.setdefault(n, slug)
    return found


def _named_entries(model_dirs) -> list:
    """(entry dir, its one name, the migration note or None) per installed entry (nbx/names.py)."""
    from neurobrix.nbx.names import migration_note, recorded_name
    recs = [(d, recorded_name(d)) for d in model_dirs]
    hub = _hub_names_of_unrecorded({d.name for d, r in recs if r is None})
    return [(d, r if r is not None else d.name, None if r is not None else migration_note(d.name, hub.get(d.name)))
            for d, r in recs]


def list_record(args) -> dict:
    """The installed models and the store, as one record (the same walk `list` prints)."""
    from neurobrix.core.runtime.capabilities import container_specialties, installed_manifest
    store_files = {}
    if _store_dir().exists():
        for nbx_file in _store_dir().glob("*.nbx"):
            store_files[nbx_file.stem] = nbx_file.stat().st_size
    models = []
    if _cache_dir().exists():
        for model_dir, one_name, note in _named_entries(
                installed_model_dirs()):
            manifest = installed_manifest(model_dir, one_name)
            models.append({"name": one_name, "entry": model_dir.name, "name_recorded": note is None, "note": note,
                           "family": manifest.get("family", "?"),
                           "size_bytes": sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()),
                           "license": manifest.get("license", "") or "",
                           "specialties": container_specialties(manifest, one_name),
                           "in_store": any(model_dir.name in stem for stem in store_files)})
    installed = {m["entry"] for m in models}
    store_only = [{"name": stem, "size_bytes": size} for stem, size in sorted(store_files.items())
                  if not any(name in stem for name in installed)]
    return {"models": models, "store_only": store_only,
            "store": {"path": str(_store_dir()), "files": [{"name": k + ".nbx", "size_bytes": v} for k, v in sorted(store_files.items())],
                      "bytes": sum(store_files.values())}}


#: `list --store` on an empty store: the archives stay only by choice (`_settle_archive`)
_EMPTY_STORE = ("The store is empty (import removes an archive once its model is installed; import --keep or "
                "`neurobrix config set keep_archive true` keeps it).")


def cmd_list(args):
    from neurobrix.cli.json_out import wants_json, emit
    if wants_json(args):
        emit("list", list_record(args))
        return
    """List installed models (cache) and downloaded archives (store)."""

    # --store: show store contents only
    if args.store:
        if not _store_dir().exists() or not any(_store_dir().glob("*.nbx")):
            print(_EMPTY_STORE)
            return
        files = sorted(_store_dir().glob("*.nbx"))
        sizes = [f.stat().st_size for f in files]
        print_table(["FILE", "SIZE"], [[f.name, format_size(z)] for f, z in zip(files, sizes)])
        print(f"{len(files)} file(s) · {format_size(sum(sizes))} in {_store_dir()} (neurobrix clean --store frees it)")
        return

    # Default: show cache (installed models) with store indicator

    # Index store .nbx files for cross-reference
    store_files = {}
    if _store_dir().exists():
        for nbx_file in _store_dir().glob("*.nbx"):
            store_files[nbx_file.stem] = nbx_file.stat().st_size

    models = []

    if _cache_dir().exists():
        for model_dir, one_name, note in _named_entries(
                installed_model_dirs()):
            from neurobrix.core.runtime.capabilities import installed_manifest
            manifest = installed_manifest(model_dir, one_name)
            models.append({
                "name": one_name,
                "entry": model_dir.name,
                "note": note,
                "family": manifest.get("family", "?"),
                "size": sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()),
                "store": any(model_dir.name in stem for stem in store_files),
                "license": manifest.get("license", "") or "",
            })

    # Also show store-only entries (downloaded but not extracted).
    #
    # The store filename carries a build stamp - "Swin2SR-Classical-x4
    # .20260828T183831.nbx" - while the extracted cache directory is the bare
    # model name. Comparing the two directly never matched, so a model that
    # HAD just been extracted was listed as installed and as "store only (not
    # extracted)" on the same screen, with an instruction to import it again
    # (hub walkthrough, 2026-09-03). Strip the stamp before comparing.
    cached_names = {m["entry"] for m in models}
    store_only = []
    for stem, size in store_files.items():
        if _strip_build_stamp(stem) not in cached_names:
            store_only.append({"name": stem, "size": size})

    if not models and not store_only:
        print("No models installed. Install one: neurobrix import <org>/<model> (browse them: neurobrix hub)")
        return

    if models:
        print_table(["MODEL", "FAMILY", "SIZE", "LICENSE", "STORE"],
                    [[m["name"], m["family"], format_size(m["size"]), m.get("license", "") or "-",
                      ".nbx" if m["store"] else "-"] for m in models])
        for m in models:
            if m["note"]:
                print(f"  {m['note']}")

    if store_only:
        print("Store only (not extracted):")
        for s in store_only:
            print(f"  {s['name']}.nbx  ({format_size(s['size'])})")
        # `<org>` was printed as a literal, so the suggested command could not
        # be pasted. The org is not recoverable from the store filename, so
        # point at the command that finds it instead of inventing a value.
        _first = _strip_build_stamp(store_only[0]["name"])
        print(f"  Find its org:  neurobrix hub --search {_first}")
        print(f"  Then extract:  neurobrix import <org>/{_first} --force")

    summary = [f"{len(models)} model(s)"]
    if store_files:
        summary.append(f"{format_size(sum(store_files.values()))} of .nbx in the store (neurobrix clean --store frees it)")
    print(" · ".join(summary))


def _find_store_files(model_name):
    """Find .nbx files in store matching a model name."""
    matches = []
    if _store_dir().exists():
        for nbx_file in _store_dir().glob("*.nbx"):
            if model_name in nbx_file.stem:
                matches.append(nbx_file)
    return matches


def cmd_remove(args):
    """Remove a model from cache, store, or both. Under --json one record:
    what was removed (kind, path, bytes) and whether the model was found."""
    from neurobrix.cli.json_out import wants_json, human_lines_to_stderr, emit
    record = {"model": args.model_name, "removed": []}
    with human_lines_to_stderr(wants_json(args)):
        try:
            _remove_body(args, record)
        finally:
            if wants_json(args):
                record["found"] = bool(record["removed"])
                emit("remove", record)


def _purge_model_quant_cache(model_name: str, cache_path: Path, record: dict, *, standalone: bool) -> None:
    from neurobrix.core.state.quant_cache_layout import purge_quant_caches

    if not cache_path.exists():
        if standalone:
            log.error(f"Error: model '{model_name}' is not installed in cache.")
            sys.exit(1)
        return
    try:
        res = purge_quant_caches(str(cache_path))
    except RuntimeError as exc:
        if standalone:
            raise
        print(f"Skipped quant cache purge for {model_name}: {exc}")
        record.setdefault("skipped_quant_caches", []).append(
            {"model": model_name, "path": str(cache_path), "error": str(exc)}
        )
        return
    for entry in res["removed_entries"]:
        record["removed"].append({"kind": "quant_cache", "path": entry["path"], "bytes": entry["bytes"]})
    if standalone:
        if res["removed_dirs"]:
            print(f"Purged quant cache for {model_name} ({format_size(res['bytes_freed'])} freed).")
        else:
            print(f"No quant cache found for {model_name}.")


def _remove_body(args, record):
    import shutil

    from neurobrix.cli.utils import resolve_model_arg
    model_name = resolve_model_arg(args.model_name)   # the one name -> its cache entry
    cache_path = _cache_dir() / model_name
    do_purge = bool(getattr(args, 'purge_quant_cache', False))
    do_all = bool(getattr(args, 'all', False))
    do_store = bool(args.store) or do_all
    do_cache = (not bool(args.store) and not do_purge) or do_all

    removed = False

    if do_purge and not do_all:
        _purge_model_quant_cache(model_name, cache_path, record, standalone=True)
        return
    if do_all:
        _purge_model_quant_cache(model_name, cache_path, record, standalone=False)

    # Remove from cache
    if do_cache and cache_path.exists():
        total_size = sum(f.stat().st_size for f in cache_path.rglob("*") if f.is_file())
        shutil.rmtree(cache_path)
        log.debug(f"Removed cache: {cache_path}")
        print(f"Removed {model_name} ({format_size(total_size)} freed).")
        record["removed"].append({"kind": "cache", "path": str(cache_path), "bytes": total_size})
        removed = True
    elif do_cache and not cache_path.exists():
        if not do_store:
            # Cache-only mode but nothing in cache - check if in store
            store_matches = _find_store_files(model_name)
            if store_matches:
                log.error(f"Error: {model_name} is not installed, but its archive is in the store "
                          f"({', '.join(f'{f.name} ({format_size(f.stat().st_size)})' for f in store_matches)}): "
                          f"neurobrix remove {model_name} --store removes it")
                sys.exit(1)

    # Remove from store
    if do_store:
        store_matches = _find_store_files(model_name)
        for nbx_file in store_matches:
            size = nbx_file.stat().st_size
            nbx_file.unlink()
            log.debug(f"Removed store: {nbx_file}")
            print(f"Removed {nbx_file.name} from the store ({format_size(size)} freed).")
            record["removed"].append({"kind": "store", "path": str(nbx_file), "bytes": size})
            removed = True

        if not store_matches and not removed:
            log.debug(f"No .nbx file found for '{model_name}' in store.")

    if not removed:
        # Show what's available
        available = []
        if _cache_dir().exists():
            from neurobrix.nbx.names import accepted_names
            available += [f"{n} (cache)" for n in accepted_names(_cache_dir())]
        for nbx_file in (_store_dir().glob("*.nbx") if _store_dir().exists() else []):
            available.append(f"{nbx_file.stem} (store)")
        log.error(f"Error: model '{model_name}' not found."
                  + (f" Installed: {', '.join(available)}" if available else ""))
        sys.exit(1)


#: What `clean --store` removes, by kind: the archives, the partial downloads `download_resumable` keeps for a
#: resume (`<archive>.part`, see `partial_path`), and the archives `refuse_unverified` kept aside.
STORE_KINDS = (("archives", "*.nbx"), ("partials", "*.nbx.part"), ("unverified", "*.nbx.unverified"))

#: Why an entry surveyed is left: each reason a person reads, in the record's `kept` and on stderr.
KEPT_LINK = "a symbolic link: never followed; neither the link nor its target is removed"
KEPT_ARTEFACT = "an install artefact (a staging tree, a lock, a tree renamed aside): an install's own, never removed"
KEPT_NOT_MODEL = "not a model (no manifest.json): not clean's to remove"
KEPT_CHANGED = "changed since the survey you confirmed (a new copy, or an import's): left for the next clean"
KEPT_NEW = "appeared since the survey you confirmed: left for the next clean"


@dataclass(frozen=True)
class CleanEntry:
    """One thing `clean` would remove: its path, its bytes, and what says it is still the one surveyed."""
    path: Path
    bytes: int
    identity: tuple


@dataclass
class CleanPlan:
    """A survey of what `clean` removes and leaves, and why it must not run now (`why`, empty when nothing holds)."""
    store_dir: Optional[Path] = None
    cache_dir: Optional[Path] = None
    store: Optional[dict] = None                     # {kind: [CleanEntry]}, None when the store was not asked
    models: Optional[list] = None                    # [CleanEntry], None when the cache was not asked
    leftovers: list = field(default_factory=list)    # models an earlier clean renamed aside and could not finish
    kept: list = field(default_factory=list)         # [(path, why)]
    why: list = field(default_factory=list)

    def empty(self) -> bool:
        return not any((self.store or {}).values()) and not self.models and not self.leftovers


@dataclass
class CleanTally:
    """What `clean` removed (or, in a dry run, would remove) - kept current as it goes, so a run stopped midway by an
    error still states exactly what it did."""
    store_dir: Optional[Path] = None
    cache_dir: Optional[Path] = None
    store: Optional[dict] = None                     # {kind: count}
    store_bytes: int = 0
    cache: Optional[dict] = None                     # {"models": count, "leftovers": count}
    cache_bytes: int = 0
    kept: list = field(default_factory=list)         # [(path, why)]
    failed: list = field(default_factory=list)       # [(path, error)]

    def start(self, plan: CleanPlan, counted: bool) -> None:
        """Start from `plan`: its dirs and what it keeps, with its counts and bytes when `counted` (a dry run), zero
        otherwise (a run counts each removal as it lands)."""
        n = (lambda x: x) if counted else (lambda x: 0)
        self.store_dir, self.cache_dir, self.kept = plan.store_dir, plan.cache_dir, list(plan.kept)
        if plan.store is not None:
            self.store = {k: n(len(v)) for k, v in plan.store.items()}
            self.store_bytes = n(sum(e.bytes for v in plan.store.values() for e in v))
        if plan.models is not None:
            self.cache = {"models": n(len(plan.models)), "leftovers": n(len(plan.leftovers))}
            self.cache_bytes = n(sum(e.bytes for e in plan.models + plan.leftovers))


def download_marker(dest) -> Path:
    """The lock directory an import holds beside an archive (`<archive>.download.lock`, the install lock's owner
    record) from the first byte of its download to the end of its sha256 check: what `clean --store` asks before
    removing that archive or its partial. Released on any exit, so an abandoned partial stays removable; one this host
    left with its process gone is stale (`atomic_install.live_holder`)."""
    dest = Path(dest)
    return dest.with_name(dest.name + ".download.lock")


def _tree_bytes(path) -> int:
    """The bytes of the regular files under `path`, no symbolic link followed (the size `list` and `remove` state)."""
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except FileNotFoundError:
                continue
            total += st.st_size if stat.S_ISREG(st.st_mode) else 0
    return total


def _identity(path) -> tuple:
    """What says an entry is the one surveyed: its device and inode and, for a file, its size and mtime; for a model,
    its manifest's inode and mtime too (an import swaps a new tree in under the same name)."""
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns
    try:
        m = os.lstat(Path(path) / "manifest.json")
    except FileNotFoundError:
        return st.st_dev, st.st_ino
    return st.st_dev, st.st_ino, m.st_ino, m.st_mtime_ns


def _entry(path, size=None) -> CleanEntry:
    return CleanEntry(path, _tree_bytes(path) if size is None else size, _identity(path))


def _store_survey(store: Path):
    """({kind: [CleanEntry]}, [(path, why)]): the files `clean --store` removes, per STORE_KINDS, and the links it
    leaves. Read with one listing that raises on an unreadable store (a glob would see nothing)."""
    import fnmatch
    found, kept = {kind: [] for kind, _ in STORE_KINDS}, []
    for f in (sorted(store.iterdir()) if store.is_dir() else []):
        kind = next((k for k, pattern in STORE_KINDS if fnmatch.fnmatch(f.name, pattern)), None)
        if kind and f.is_symlink():
            kept.append((f, KEPT_LINK))
        elif kind and f.is_file():
            found[kind].append(_entry(f, f.lstat().st_size))
    return found, kept


def _cache_kind(d: Path):
    """(what `clean --cache` does with the entry `d`, why): "model", "leftover" (a model an earlier clean of this host
    renamed aside and could not finish removing), or "kept" with the reason a person reads."""
    from neurobrix.nbx.atomic_install import abandoned_removal, is_install_artifact, ownerless
    if d.is_symlink():
        return "kept", KEPT_LINK
    if ".removing." in d.name and d.is_dir() and abandoned_removal(d.name):
        return "leftover", ""
    if d.name.endswith(".lock") and ownerless(d):
        return "kept", (f"a lock with no owner, left by an install that died before naming itself; nothing holds it "
                        f"and nothing removes it but you: rm -r {d}")
    if is_install_artifact(d.name):
        return "kept", KEPT_ARTEFACT
    return ("model", "") if is_installed_model_dir(d) else ("kept", KEPT_NOT_MODEL)


def _cache_survey(cache: Path):
    """([model CleanEntry], [leftover CleanEntry], [(path, why)]): what `clean --cache` removes - the installed models
    and its own leftovers - and everything it leaves, each with its reason."""
    models, leftovers, kept = [], [], []
    for d in (sorted(cache.iterdir()) if cache.is_dir() else []):
        kind, why = _cache_kind(d)
        if kind == "kept":
            kept.append((d, why))
        else:
            (models if kind == "model" else leftovers).append(_entry(d))
    return models, leftovers, kept


def _archive_of(path: Path) -> Path:
    """The archive a store entry belongs to: `a.nbx` for `a.nbx`, `a.nbx.part` and `a.nbx.unverified`."""
    return path.with_name(path.name.removesuffix(".part").removesuffix(".unverified"))


def _clean_refusals(plan: CleanPlan) -> list:
    """Why `clean` must not run now, one line per holder - empty when nothing holds what it would remove.
    An import holds its model's install lock while it extracts (reading the store's archive into the cache) and the
    archive's download marker while it downloads and checks it; a serve daemon that answers reads its model's cache."""
    from neurobrix.nbx.atomic_install import live_holder
    why = []
    locks = sorted(plan.cache_dir.glob("*.lock")) if plan.cache_dir and plan.cache_dir.is_dir() else []
    for lock in locks:
        if holder := live_holder(lock):
            why.append(f"an import is installing {lock.name[:-len('.lock')]} ({holder}); wait for it to finish.")
    for entry in (e for v in (plan.store or {}).values() for e in v):
        if holder := live_holder(download_marker(_archive_of(entry.path))):
            why.append(f"{entry.path.name} is being downloaded by an import ({holder}); wait for it to finish or "
                       f"stop it.")
    if plan.models is not None:
        from neurobrix.serving.client import DaemonClient
        if DaemonClient.answers():
            why.append(f"neurobrix serve is running (pid {DaemonClient.get_pid()}) and reads its model from the "
                       f"cache; stop it first: neurobrix stop")
    return why


def clean_plan(do_store: bool, do_cache: bool) -> CleanPlan:
    """The one survey `clean` acts on: taken to show what it would do, and taken AGAIN after the person confirms -
    a prompt can wait as long as they like, and an import or a serve started meanwhile must be seen. Nothing is
    created: a store or a cache that does not exist is empty."""
    plan = CleanPlan()
    if do_store:
        plan.store_dir = _store_dir(create=False)
        plan.store, kept = _store_survey(plan.store_dir)
        plan.kept += kept
    if do_cache:
        plan.cache_dir = _cache_dir(create=False)
        plan.models, plan.leftovers, kept = _cache_survey(plan.cache_dir)
        plan.kept += kept
    else:
        plan.cache_dir = _cache_dir(create=False)        # its install locks guard the store's archives too
    plan.why = _clean_refusals(plan)
    return plan


def _confirmed(plan: CleanPlan, again: CleanPlan, tally: CleanTally) -> CleanPlan:
    """What may be removed: the entries of the survey the person confirmed that the second survey finds unchanged.
    A changed entry and a new one are left and named in `tally.kept`; one gone meanwhile is simply not counted."""
    now = {e.path: e for e in _entries(again)}
    was = {e.path for e in _entries(plan)}

    def same(entries):
        for e in entries:
            if e.path in now and now[e.path].identity != e.identity:
                tally.kept.append((e.path, KEPT_CHANGED))
        return [e for e in entries if e.path in now and now[e.path].identity == e.identity]
    tally.kept += [(p, KEPT_NEW) for p in now if p not in was]
    return CleanPlan(plan.store_dir, plan.cache_dir,
                     None if plan.store is None else {k: same(v) for k, v in plan.store.items()},
                     None if plan.models is None else same(plan.models), same(plan.leftovers))


def _entries(plan: CleanPlan) -> list:
    return [e for v in (plan.store or {}).values() for e in v] + (plan.models or []) + plan.leftovers


def _held_now(path: Path, model: bool) -> Optional[str]:
    """The holder that appeared on `path` since the confirmed survey, read again just before it goes (a long delete
    gives an import or a serve time to start): a model's install lock or a serve that answers; a store file's download
    marker. None when nothing holds it."""
    from neurobrix.nbx.atomic_install import live_holder, lock_path
    if not model:
        holder = live_holder(download_marker(_archive_of(path)))
        return f"an import started downloading it ({holder}): left for the next clean" if holder else None
    if holder := live_holder(lock_path(path)):
        return f"an import started installing it ({holder}): left for the next clean"
    from neurobrix.serving.client import DaemonClient
    if DaemonClient.answers():
        return (f"neurobrix serve started during the clean (pid {DaemonClient.get_pid()}): left for the next clean; "
                f"stop it first: neurobrix stop")
    return None


def _unchanged(entry: CleanEntry, tally: CleanTally) -> bool:
    """The last look before acting on `entry`: still there and still the one confirmed (a changed one is named)."""
    try:
        same = _identity(entry.path) == entry.identity
    except FileNotFoundError:
        return False
    if not same:
        tally.kept.append((entry.path, KEPT_CHANGED))
    return same


def _remove_store_files(store: dict, tally: CleanTally) -> None:
    """Unlink each confirmed store file, one by one; a failure is recorded and the next one still goes."""
    for kind, entries in store.items():
        for e in entries:
            if not _unchanged(e, tally):
                continue
            if held := _held_now(e.path, model=False):
                tally.kept.append((e.path, held))
                continue
            try:
                e.path.unlink()
            except FileNotFoundError:
                continue
            except OSError as exc:
                tally.failed.append((e.path, exc.strerror or str(exc)))
                continue
            tally.store[kind] += 1
            tally.store_bytes += e.bytes


def _remove_tree(entry: CleanEntry, counter: str, tally: CleanTally) -> None:
    """Remove a model in two steps: one rename aside (`atomic_install.removing_path`), after which no reader sees it
    under its name, then the delete of the aside copy. A delete that fails leaves the aside, which a later clean of
    this host removes (`abandoned_removal`), never a model without its manifest under its own name. A leftover of an
    earlier clean (`counter` "leftovers") is already aside and deleted where it is."""
    from neurobrix.nbx.atomic_install import removing_path
    if not _unchanged(entry, tally):
        return
    aside = entry.path
    if counter == "models":
        if held := _held_now(entry.path, model=True):
            tally.kept.append((entry.path, held))
            return
        aside = removing_path(entry.path)
        try:
            os.rename(entry.path, aside)
        except OSError as exc:
            tally.failed.append((entry.path, exc.strerror or str(exc)))
            return
    errors = []
    shutil.rmtree(aside, onerror=lambda _f, p, info: errors.append(f"{p}: {info[1].strerror or info[1]}"))
    left = _tree_bytes(aside) if aside.exists() else 0
    tally.cache_bytes += entry.bytes - left
    if errors:
        more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
        tally.failed.append((aside, f"{errors[0]}{more}; {entry.path.name} is gone from the cache, the rest of it is "
                                    f"left at {aside}, which a later `neurobrix clean --cache` removes"))
        return
    tally.cache[counter] += 1


def _clean_record(dry_run: bool, tally: CleanTally, error: Optional[str] = None) -> dict:
    """The `clean` record (docs/reference/json-output.md): `store` / `cache` null when not asked (or not reached
    before an error); `freed_bytes` the bytes removed, 0 in a dry run; `kept` and `failed` each with its path;
    `error` when anything failed - the counts are still what was done."""
    rec = {"dry_run": dry_run,
           "store": None if tally.store is None else {"dir": str(tally.store_dir), **tally.store,
                                                      "bytes": tally.store_bytes},
           "cache": None if tally.cache is None else {"dir": str(tally.cache_dir), **tally.cache,
                                                      "bytes": tally.cache_bytes},
           "freed_bytes": 0 if dry_run else tally.store_bytes + tally.cache_bytes,
           "kept": [{"path": str(p), "why": w} for p, w in tally.kept],
           "failed": [{"path": str(p), "error": e} for p, e in tally.failed]}
    if error:
        rec["error"] = error
    return rec


def _say_plan(plan: CleanPlan) -> int:
    """The human lines: counts and sizes per kind, what is left and why; returns the bytes at stake."""
    total = 0
    if plan.store is not None:
        total += sum(e.bytes for v in plan.store.values() for e in v)
        parts = [f"{len(v)} {k} ({format_size(sum(e.bytes for e in v))})" for k, v in plan.store.items()]
        print(f"  Store: {', '.join(parts)}  ({plan.store_dir})")
    if plan.models is not None:
        size = sum(e.bytes for e in plan.models + plan.leftovers)
        total += size
        extra = f" and {len(plan.leftovers)} leftover(s) of an earlier clean" if plan.leftovers else ""
        print(f"  Cache: {len(plan.models)} model(s){extra} ({format_size(size)})  ({plan.cache_dir})")
    for path, why in plan.kept:
        print(f"  Kept: {path.name} - {why}")
    return total


def _clean_refuse(args, *lines):
    """Refuse before anything is deleted: the lines on stderr, `{"error": ...}` under --json, exit 1."""
    from neurobrix.cli.json_out import wants_json, emit
    for line in lines:
        log.error(line)
    if wants_json(args):
        emit("clean", {"error": " ".join(lines)})
    sys.exit(1)


def _clean_end(args, tally: CleanTally, error: Optional[str] = None) -> None:
    """The end of every `clean` that got past its refusals: the freed line, each failure and the record; exit 1
    when anything failed (the record still states what was done)."""
    from neurobrix.cli.json_out import wants_json, emit
    if tally.failed and not error:
        error = f"clean could not remove {len(tally.failed)} item(s): " + "; ".join(
            f"{p}: {e}" for p, e in tally.failed)
    record = _clean_record(args.dry_run, tally, error)
    if record["freed_bytes"]:
        print(f"{format_size(record['freed_bytes'])} freed.")
    if error:
        log.error(f"ERROR: {error}")
    if wants_json(args):
        emit("clean", record)
    if error:
        sys.exit(1)


def cmd_clean(args):
    """Wipe the store (archives, partial and unverified downloads) and/or the installed models of the cache.
    Under --json one record on stdout (`--dry-run` previews it, deleting nothing); human lines on stderr. An OS error
    (a home missing or unreadable, a file that cannot be removed) is a record too, with what was done before it."""
    from neurobrix.cli.json_out import wants_json, human_lines_to_stderr
    from neurobrix.core.paths import PathNotConfigured
    tally = CleanTally()
    with human_lines_to_stderr(wants_json(args)):
        try:
            _clean_body(args, tally)
        except (OSError, PathNotConfigured) as e:
            _clean_end(args, tally, error=str(e))


def _clean_body(args, tally: CleanTally):
    do_store, do_cache, dry = args.all or args.store, args.all or args.cache, args.dry_run
    if not do_store and not do_cache:
        _clean_refuse(args, "Error: say what to wipe: --store (the .nbx archives and broken downloads), "
                            "--cache (the installed models) or --all")
    from neurobrix.cli.json_out import wants_json
    if wants_json(args) and not (args.yes or dry):
        _clean_refuse(args, "Error: under --json clean does not prompt: give -y to delete, or --dry-run to preview.")
    plan = clean_plan(do_store, do_cache)
    if plan.why:
        _clean_refuse(args, "ERROR: clean refused, nothing was deleted:", *(f"   {w}" for w in plan.why))
    total = _say_plan(plan)
    if plan.empty() or dry:
        print("Nothing to clean." if plan.empty() else
              f"  Total: {format_size(total)} would be freed (dry run: nothing deleted).")
        tally.start(plan, counted=True)
        return _clean_end(args, tally)
    print(f"  Total: {format_size(total)} will be freed")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != 'y':
        print("Cancelled.")
        return
    again = clean_plan(do_store, do_cache)               # what changed while the prompt waited is seen
    if again.why:
        _clean_refuse(args, "ERROR: clean refused after the confirmation, nothing was deleted:",
                      *(f"   {w}" for w in again.why))
    tally.start(again, counted=False)
    go = _confirmed(plan, again, tally)
    for path, why in tally.kept[len(again.kept):]:
        print(f"  Kept: {path.name} - {why}")
    _remove_store_files(go.store or {}, tally)
    for counter, entries in (("models", go.models or []), ("leftovers", go.leftovers)):
        for e in entries:
            _remove_tree(e, counter, tally)
    _clean_end(args, tally)


def cmd_hub(args):
    """Browse models available on the NeuroBrix registry."""
    from neurobrix.cli.json_out import wants_json as _wj, human_lines_to_stderr
    with human_lines_to_stderr(_wj(args)):
        return _cmd_hub(args)


def _cmd_hub(args):
    """Browse models available on the NeuroBrix registry."""
    # `requests`, like every other registry call in this file, and NOT raw
    # urllib. urllib verifies against OpenSSL's default CA file, and on a
    # python.org macOS install that file does not exist until the user runs
    # `Install Certificates.command` - measured here 2026-09-18:
    #
    #   ssl default verify paths: .../Python.framework/.../etc/openssl/cert.pem
    #   that file exists: False
    #   plain urlopen    : CERTIFICATE_VERIFY_FAILED
    #   requests         : HTTP 200
    #
    # So `neurobrix hub` reported "Cannot connect to registry" on a machine
    # whose network was fine and whose registry answered every other command,
    # because this one function reached for a different HTTP client. requests
    # carries certifi and is already a declared dependency.
    import requests
    import urllib.parse

    registry = args.registry or REGISTRY_URL

    # Build query parameters
    params = {"limit": "100"}
    if args.category:
        params["category"] = args.category.upper()
    if args.search:
        params["q"] = args.search

    url = f"{registry}/api/models?{urllib.parse.urlencode(params)}"

    log.debug(f"Registry: {registry}")

    # Fetch model list (no auth required)
    try:
        data = hub_json(registry, url, timeout=10, headers={
            "Accept": "application/json",
            "User-Agent": f"neurobrix-cli/{__version__}",
        })
    except HubUnanswered as e:
        log.error("\n".join(e.lines))
        sys.exit(1)
    except requests.HTTPError as e:
        # HTTPError subclasses URLError, so it used to land in the branch
        # below and every rejected request was reported as a connectivity
        # failure - sending a user who had merely mistyped a category off to
        # check their firewall. The registry answered, and it answered
        # usefully: the body carries the reason and the vocabulary.
        detail = {}
        code = e.response.status_code if e.response is not None else 0
        try:
            detail = e.response.json()
        except Exception:
            pass
        if code < 500 and detail:
            valid = detail.get("validCategories")
            log.error(f"Error: {detail.get('error', e)}" + (f" (valid categories: {', '.join(valid)})" if valid else ""))
            sys.exit(2)
        log.error(f"Error: the registry returned HTTP {code} for {url}: {e}")
        sys.exit(1)
    except Exception as e:
        log.error(f"Error: {e}")
        sys.exit(1)

    remote_models = data.get("models", [])
    total_count = data.get("total", len(remote_models))
    from neurobrix.cli.json_out import wants_json as _wj, emit as _emit
    if _wj(args):
        installed_now = set()
        if _cache_dir().exists():
            installed_now = {d.name for d in _cache_dir().iterdir() if d.is_dir() and (d / "manifest.json").exists()}
        rows = []
        for rm in remote_models:
            slug = rm.get("slug", f"{rm.get('org', '?')}/{rm.get('name', '?')}")
            name = rm.get("name", slug.split("/")[-1])
            rows.append({"slug": slug, "name": name, "category": rm.get("category", "?"),
                         "size_bytes": int(rm.get("fileSize", 0) or 0), "license": rm.get("license") or None,
                         "downloads": rm.get("downloadCount", 0), "visibility": (rm.get("visibility") or "PUBLIC").upper(),
                         "installed": name in installed_now})
        _emit("hub", {"registry": registry, "query": {"category": args.category, "search": args.search},
                      "total": total_count, "models": rows})
        return
    if not remote_models:
        print("No models found." + (" Try without filters: neurobrix hub" if args.category or args.search else ""))
        sys.exit(0)

    # Check which are already installed locally
    installed = set()
    if _cache_dir().exists():
        for d in _cache_dir().iterdir():
            if is_installed_model_dir(d):
                installed.add(d.name)

    rows = []
    for rm in remote_models:
        slug = rm.get("slug", f"{rm.get('org', '?')}/{rm.get('name', '?')}")
        name = rm.get("name", slug.split("/")[-1])
        # The visibility badge must reach the user BEFORE the download:
        # a non-public state (DEPRECATED) outranks the local "installed"
        # marker in this column. The stated reason is returned by the
        # download API and shown at import time.
        visibility = (rm.get("visibility") or "PUBLIC").upper()
        status = visibility if visibility != "PUBLIC" else ("installed" if name in installed else "")
        rows.append([slug, rm.get("category", "?"), format_size(int(rm.get("fileSize", 0))),
                     rm.get("license", "-") or "-", rm.get("downloadCount", 0), status])
    print_table(["MODEL", "CATEGORY", "SIZE", "LICENSE", "DL", "STATUS"], rows)
    shown_installed = sum(1 for r in rows if r[-1] == "installed")
    print(f"{total_count} model(s)" + (f", {shown_installed} installed here" if shown_installed else "")
          + " · neurobrix import <org>/<model>")


# ============================================================================
# LICENSE ACCEPTANCE CACHE
# ============================================================================
# Stored in ~/.neurobrix/config/license_acceptances.json
# Hub is the source of truth for gating. This file only records user consent.

from pathlib import Path
from datetime import datetime, timezone

from neurobrix.core.paths import license_acceptances_file


def _print_noninteractive_license_help(model_ref: str, license_name: str, full_url: str) -> None:
    """Explain how to accept a gated-model license without a terminal prompt."""
    log.error(f"Error: the license {license_name}" + (f" ({full_url})" if full_url else "")
              + " needs an explicit acceptance and no terminal can ask it: re-run with "
              f"neurobrix import {model_ref} --accept-license (or NBX_ACCEPT_LICENSE=1)")


def _is_license_accepted(org: str, name: str) -> bool:
    """Check if user has already accepted the license for org/name.

    Acceptances are keyed by "org/name". Legacy entries keyed by the bare
    model name are honored and migrated to the org/name key on first read.
    """
    accepted = license_acceptances_file()
    if not accepted.exists():
        return False
    try:
        data = json.loads(accepted.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    key = f"{org}/{name}"
    if key in data:
        return True
    if name in data:
        # Legacy bare-name entry: migrate to the org/name key.
        data[key] = data.pop(name)
        accepted.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return True
    return False


def _record_license_acceptance(org: str, name: str, license_id: str) -> None:
    """Record license acceptance locally so user isn't asked again."""
    accepted = license_acceptances_file()
    accepted.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if accepted.exists():
        try:
            data = json.loads(accepted.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            data = {}
    data[f"{org}/{name}"] = {
        "license": license_id,
        "accepted_at": datetime.now(timezone.utc).isoformat(),
    }
    accepted.write_text(json.dumps(data, indent=2), encoding="utf-8")
