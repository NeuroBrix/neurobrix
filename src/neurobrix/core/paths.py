"""Where this machine keeps its containers and its extracted models.

ONE door. Before 2026-09-17 the answer was written in four places and reached by
two different mechanisms:

    cli/utils.py          STORE_DIR / CACHE_DIR, literals under ~/.neurobrix
    nbx/cache.py          DEFAULT_CACHE_DIR, a second literal for the same thing
    cli/commands/coverage.py     os.environ["NEUROBRIX_CACHE"], a third answer
    tools/stimulus_from_depth.py  the same env var again

`cli/utils.py` calls itself "single source of truth for paths" in its own
docstring. It was not one, and nothing said so.

RESOLUTION ORDER, and each step is deliberate:

  1. the environment (`NEUROBRIX_CACHE`, `NEUROBRIX_STORE`, `NEUROBRIX_HOME`) -
     one run, one shell, an operator override;
  2. `~/.neurobrix/config/paths.json` - this MACHINE's durable answer, which is
     what a daemon and a cron job read too, and what a symlink would otherwise
     have to pretend;
  3. `<home>/cache` and `<home>/store` - the default, unchanged.

THE HOME'S LAYOUT (2026-12-21):

  config/            what a person chose and what the machine is, common to both
                     branches: paths.json, the license acceptances, the generated
                     hardware profiles, the setup probe (`config_dir`);
  cache/             the extracted containers, one copy for both branches
                     (`cache_dir`, unchanged), and each branch's quantized
                     weights (cache/quant/<branch>/, unchanged: for a model
                     imported with --drop-original-weights they are its only
                     weights);
  store/             the downloaded containers (`store_dir`, unchanged);
  .cache/<branch>/   everything one branch writes while it works and can write
                     again: its measured records, its replay cache, its render
                     checkpoints (`branch_cache`);
  .cache/<name>      the neutral work files no branch owns (`work_cache`);
  the home itself    the default daemon's socket, pid and log, where every
                     client looks for them (docs/reference/wire-protocol.md).

Nothing is read where an engine before this layout kept it: what can be
measured again is measured again. The files a person wrote or may have edited
(paths.json, the license acceptances, the rig protocols, the generated hardware
profiles) are moved ONCE into config/, by the
configuration's own door before its first read in the process, whoever the
caller is (`move_user_choices_once`). Every store is declared in
`core/state/engine_stores.STORES`.

A CONFIGURED path that does not exist is REFUSED BY NAME. It is not created and
it is not quietly replaced by the default: a machine told to read its models
from a mount that is not mounted must stop, or it silently re-extracts 6 GB onto
a full disk and calls that normal. The DEFAULT path is created, because there
the engine owns the location.

Why a file and not a symlink: a symlink moves the data for every reader of that
path, including things that are not this engine, and it cannot be read back to
say what the configuration IS. `neurobrix info` prints these values.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Optional
from neurobrix import branch_door

#: Where the machine's durable answer lives. Not configurable - it is the thing
#: that says where everything else is.
CONFIG_FILE = Path.home() / ".neurobrix" / "config" / "paths.json"
#: where an engine before the config/ layout kept it: moved once (`move_user_choices_once`), never read
_ROOT_CONFIG_FILE = Path.home() / ".neurobrix" / "paths.json"
#: the licenses a person accepted, a file of the configuration (`license_acceptances_file`)
LICENSE_ACCEPTANCES = "license_acceptances.json"

_ENV = {"home": "NEUROBRIX_HOME", "cache": "NEUROBRIX_CACHE", "store": "NEUROBRIX_STORE"}


class PathNotConfigured(RuntimeError):
    """A configured location does not exist. Named, so a caller can tell it
    from an ordinary missing directory it may create."""


class InvalidPath(PathNotConfigured):
    """A path cannot be used as a directory (broken symlink, non-directory, or
    unwritable parent). Carries its own actionable remedy."""


def _env_hint(key: str) -> str:
    return "NEUROBRIX_HOME" if key == "home" else f"NEUROBRIX_HOME or {_ENV[key]}"


def _readlink_safe(path: Path) -> str:
    try:
        return os.readlink(path)
    except OSError:
        return "<unreadable symlink target>"


def _ensure_default_dir(default: Path, key: str) -> Path:
    hint = _env_hint(key)
    if default.is_symlink() and not default.exists():
        target = _readlink_safe(default)
        raise InvalidPath(
            f"{default} is a broken symlink pointing to {target}, which does not exist. "
            f"Recreate {target}, remove the broken symlink ({default}), or set {hint}."
        )
    if default.exists() and not default.is_dir():
        if default.is_symlink():
            target = _readlink_safe(default)
            raise InvalidPath(
                f"{default} is a symlink pointing to {target}, which is not a directory. "
                f"Remove or replace the symlink ({default}), or set {hint}."
            )
        raise InvalidPath(
            f"{default} exists and is not a directory. "
            f"Remove or rename {default}, or set {hint}."
        )
    if default.is_dir():
        return default
    try:
        default.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise InvalidPath(
            f"Cannot create {default}: permission denied ({exc.strerror or exc}). "
            f"Fix permissions on {default.parent} or set {hint}."
        ) from exc
    except NotADirectoryError as exc:
        raise InvalidPath(
            f"Cannot create {default}: a parent path is not a directory ({exc.strerror or exc}). "
            f"Fix the path or set {hint}."
        ) from exc
    except FileExistsError as exc:
        raise InvalidPath(
            f"Cannot create {default}: path already exists and is not a directory. "
            f"Remove or rename {default}, or set {hint}."
        ) from exc
    except OSError as exc:
        raise InvalidPath(
            f"Cannot create {default}: {exc.strerror or exc}. "
            f"Fix the path or set {hint}."
        ) from exc
    return default


def read_config() -> dict:
    """The machine's configuration file as one object ({} when there is none): the paths, and the settings a person
    chose (`core.settings`). Refused by name when it cannot be read or is not a JSON object. The configuration's door:
    a person's files kept at the home's root by an engine before config/ are moved first (`move_user_choices_once`)."""
    move_user_choices_once()
    try:
        text = CONFIG_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:                                # pragma: no cover
        raise PathNotConfigured(
            f"{CONFIG_FILE} exists and cannot be read ({exc}). The engine will "
            f"not guess where its models are.") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise PathNotConfigured(
            f"{CONFIG_FILE} is not valid JSON ({exc}). Repair it or remove it; "
            f"the engine will not fall back to a default it was told not to "
            f"use.") from exc
    if not isinstance(data, dict):
        raise PathNotConfigured(f"{CONFIG_FILE} must hold an object, got {type(data).__name__}")
    return data



def write_config(data: dict) -> None:
    """Replace the configuration file with `data` in one motion (a temp file beside it, then os.replace): a reader
    never sees half a file, and a writer that dies leaves the previous one whole."""
    import tempfile
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=CONFIG_FILE.parent, prefix=f"{CONFIG_FILE.name}.", suffix=".tmp",
                                     delete=False) as f:
        f.write(json.dumps(data, indent=2) + "\n")
    if CONFIG_FILE.exists():                  # the temp file is created 0600: the file keeps the mode it had
        os.chmod(f.name, CONFIG_FILE.stat().st_mode & 0o7777)
    os.replace(f.name, CONFIG_FILE)

def _resolve(key: str, default: Path, *, create: bool) -> Path:
    # Absolute from here on: a relative setting read against whatever directory the process happens to be in is
    # a different place for every caller that changes it, and a record that states it says nothing.
    env = os.environ.get(_ENV[key])
    if env:
        return _checked(Path(env).expanduser().absolute(), f"${_ENV[key]}")
    cfg = read_config().get(key)
    if cfg:
        return _checked(Path(str(cfg)).expanduser().absolute(), f"{CONFIG_FILE}:{key}")
    if create:
        return _ensure_default_dir(default, key)
    return default


def _checked(path: Path, said_by: str) -> Path:
    if path.is_symlink() and not path.exists():
        target = _readlink_safe(path)
        raise InvalidPath(
            f"{said_by} says {path}, which is a broken symlink pointing to {target} (does not exist). "
            f"Recreate {target}, remove the broken symlink ({path}), or change {said_by}."
        )
    if not path.exists():
        raise PathNotConfigured(
            f"{said_by} says {path}, which does not exist. If that is a mount, "
            f"it is not mounted. Refusing rather than falling back to "
            f"~/.neurobrix - a fallback here re-extracts every model onto the "
            f"local disk and calls it normal.")
    if not path.is_dir():
        if path.is_symlink():
            target = _readlink_safe(path)
            raise InvalidPath(
                f"{said_by} says {path}, which is a symlink pointing to {target} (not a directory). "
                f"Remove or replace the symlink ({path}), or change {said_by}."
            )
        raise PathNotConfigured(f"{said_by} says {path}, which is not a directory")
    return path


def neurobrix_home(*, create: bool = True) -> Path:
    return _resolve("home", Path.home() / ".neurobrix", create=create)


def engine_home() -> Path:
    """The engine's home as configured ($NEUROBRIX_HOME, else ~/.neurobrix/config/paths.json's `home`, else ~/.neurobrix),
    neither created nor checked: what a module's directory constant is computed from at import. A constant written
    `Path.home() / ".neurobrix" / ...` ignored a configured home (Apple silicon's new-user run, 2026-11-07: the replay cache,
    the license acceptances and the hardware profiles went to ~/.neurobrix while NEUROBRIX_HOME pointed elsewhere)."""
    env = os.environ.get(_ENV["home"])
    if env:
        return Path(env).expanduser()
    cfg = read_config().get("home")
    if cfg:
        return Path(str(cfg)).expanduser()
    return Path.home() / ".neurobrix"


def config_dir() -> Path:
    """The home's configuration: what a person chose and what the machine is (the license acceptances, the generated
    hardware profiles, the setup probe), common to both branches. Named, not created: its writer makes it. The
    configuration's door, as `read_config` (a home named by $NEUROBRIX_HOME never reads paths.json)."""
    move_user_choices_once()
    return engine_home() / "config"


def work_cache() -> Path:
    """The home's work cache (`.cache/`): everything the engine writes while it works and can write again, apart from
    the extracted models (`cache_dir`). A branch's own work is kept under `branch_cache`; a neutral work file (the
    update check, the provisioned interpreters) directly here. Named, not created."""
    return engine_home() / ".cache"


def branch_cache(branch: Optional[str] = None, *, under=None) -> Path:
    """`branch`'s part of the work cache (None: the branch this process runs), what that branch writes while it works: the
    other branch never opens it (RED_LINES A.3). `under`: the cache it is part of (default `work_cache()`; a store
    that names its own root - the calibration store's `STORE_ROOT` - passes it). Named, not created."""
    from neurobrix.core.state.engine_stores import branch_key
    return (work_cache() if under is None else Path(under)) / branch_key(branch)


def license_acceptances_file() -> Path:
    """The licenses the person accepted, one record per model (`cli/commands/registry`)."""
    return config_dir() / LICENSE_ACCEPTANCES


#: the move is done once per process (`move_user_choices_once`); re-entrant: the move reads the configuration it moves
_MOVE_LOCK = threading.RLock()
_MOVED = [False]


def move_user_choices_once() -> None:
    """The files a person wrote, kept at the home's root by an engine before the config/ layout, moved into config/:
    the machine's paths.json first (its `home` says where the others are), then the license acceptances, the rig
    protocols an operator declared (`rig_protocol.<backend>.json`, `rig_protocol.json`) and the generated hardware
    profiles (hardware/*.yml, which a person may have edited, and which an explicit `--hardware default-<tag>` names). Called by the configuration's
    doors (`read_config`, `config_dir`) before their first answer in the process, so a Python caller that never runs
    the CLI (`NBXCache`, `cache_dir`, a client) reads the moved file; done once per process, a no-op afterwards.

    AUTHORITY: once config/ holds a file, the copy at the root is never read. A root file written later (by an engine
    before this layout) or found beside one already in config/ is left where it is, untouched, and the config/ one is
    the machine's answer. Nothing is merged and nothing falls back to the root."""
    with _MOVE_LOCK:
        if _MOVED[0]:
            return
        _MOVED[0] = True
        move_once(_ROOT_CONFIG_FILE, CONFIG_FILE)
        move_once(engine_home() / LICENSE_ACCEPTANCES, license_acceptances_file())   # after paths.json: its `home`
        for old in sorted(engine_home().glob("rig_protocol*.json")):
            move_once(old, config_dir() / old.name)
        for old in sorted((engine_home() / "hardware").glob("*.yml")):   # a generated profile a person may have edited
            move_once(old, config_dir() / "hardware" / old.name)


def move_once(old: Path, new: Path) -> bool:
    """Move the file `old` to `new` unless `new` is already there: True when this call moved it. Never overwrites, and
    safe when two processes move the same file at once (the first link wins; the other finds the place taken, or the
    file gone, and does nothing). A symlink is moved as a link to its resolved absolute target: a relative link moved
    as is would point at another file from its new directory. A move the file system refuses is refused by name."""
    if not old.is_file() or new.exists() or new.is_symlink():
        return False
    try:
        new.parent.mkdir(parents=True, exist_ok=True)
        if old.is_symlink():
            os.symlink(old.resolve(), new)
        else:
            os.link(old, new)                     # no-clobber: a destination created meanwhile raises FileExistsError
    except (FileExistsError, FileNotFoundError):  # another process moved it first
        return False
    except OSError as exc:
        raise PathNotConfigured(
            f"{old} must move to {new} (the engine home's config/ layout) and the move failed ({exc}). Move it by hand; "
            f"the engine does not read it at its old place.") from exc
    old.unlink(missing_ok=True)
    return True


def cache_dir(*, create: bool = True) -> Path:
    """Extracted models, read at every run, one copy for both branches. `create=False`: the default location is named,
    not made (a reader that only looks - `clean --dry-run` - leaves no directory behind); a configured one is still
    checked."""
    return _resolve("cache", neurobrix_home(create=create) / "cache", create=create)


def store_dir(*, create: bool = True) -> Path:
    """`.nbx` containers, as downloaded. `create` as for `cache_dir`."""
    return _resolve("store", neurobrix_home(create=create) / "store", create=create)


def describe() -> dict:
    """What each location is and WHO said so - for `neurobrix info` and for a
    person who needs to know whether a run read the mount or the local disk."""
    out = {}
    cfg = read_config()
    for key, fn in (("home", neurobrix_home), ("cache", cache_dir), ("store", store_dir)):
        if os.environ.get(_ENV[key]):
            said = f"${_ENV[key]}"
        elif cfg.get(key):
            said = str(CONFIG_FILE)
        else:
            said = "default"
        try:
            out[key] = {"path": str(fn()), "said_by": said}
        except PathNotConfigured as exc:
            out[key] = {"path": None, "said_by": said, "refused": str(exc)}
    return out


# ---------------------------------------------------------------------------
# Storage the machine clears, and an installation that depends on it.
#
# Written after the THIRD loss of the Metal backend (2026-09-22). Twice a
# PACKAGE resolved into a session scratchpad; the third time the package was
# durable-looking but the venv it lived in, and the git worktree it was built
# from, were both on `/private/tmp` - and every artefact went with them.
#
# An installation has three legs and losing any one loses the install: the
# package, the environment it is installed into, and the tree it was built
# from. pip records that last one in `direct_url.json`, so it can be read back.
#
# The comparison is by RESOLVED PREFIX, never by substring. `<user_home>
# is a durable directory; a guard that refused it would be disabled within a
# week, and then it guards nothing.
# ---------------------------------------------------------------------------

def _temp_roots() -> tuple:
    """Every root this machine empties on its own schedule."""
    import tempfile
    named = ["/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp",
             "/var/folders", "/private/var/folders", tempfile.gettempdir()]
    out = []
    for n in named:
        try:
            r = Path(n).resolve()
        except OSError:
            continue
        if r not in out:
            out.append(r)
    return tuple(out)


def ephemeral_reason(path) -> Optional[str]:
    """Why `path` will not survive a reboot or a cleaner, else None."""
    if path is None:
        return None
    p = Path(str(path)).expanduser()
    try:
        rp = p.resolve()
    except OSError:
        rp = p.absolute()
    for root in _temp_roots():
        if rp == root or root in rp.parents:
            return f"under {root}, which the machine clears without asking"
    return None


def _dist_info_dirs(module_name: str, search_root: Optional[Path]):
    roots = [search_root] if search_root is not None else []
    if search_root is None:
        import sys as _sys
        seen = set()
        for entry in _sys.path:
            if not entry or entry in seen:
                continue
            seen.add(entry)
            roots.append(Path(entry))
    for root in roots:
        try:
            yield from Path(root).glob(f"{module_name.replace('-', '_')}-*.dist-info")
            yield from Path(root).glob(f"{module_name.replace('_', '-')}-*.dist-info")
        except OSError:
            continue


def direct_url(package: str) -> Optional[dict]:
    """What pip recorded of where the installed distribution `package` came from (`direct_url.json`, PEP 610): its
    `url` and `vcs_info` (a git install and its commit), `dir_info` (a local tree, `editable` or not) or `archive_info`
    (a wheel or sdist file). {} for an install from an index (pip records nothing), None when `package` is not
    installed."""
    from importlib.metadata import PackageNotFoundError, distribution
    try:
        raw = distribution(package).read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    return json.loads(raw) if raw else {}


def installation_refusals(module_name: str, search_root=None) -> list:
    """Every ephemeral leg `module_name`'s installation stands on.

    Empty list means all three legs are durable. Each entry is a sentence naming
    WHICH leg and WHERE, because "refused" without the place is unactionable.
    """
    import sys as _sys
    reasons: list = []

    # 1. the package itself
    pkg_dir = None
    if search_root is not None:
        cand = Path(search_root) / module_name
        pkg_dir = cand if cand.exists() else None
    else:
        try:
            import importlib.util
            spec = importlib.util.find_spec(module_name)
            if spec is not None and spec.origin:
                pkg_dir = Path(spec.origin).parent
        except (ImportError, ValueError):
            pkg_dir = None
    if pkg_dir is not None:
        why = ephemeral_reason(pkg_dir)
        if why:
            reasons.append(f"the package {module_name} is installed at {pkg_dir}, {why}")

    # 2. the environment it is installed into
    why = ephemeral_reason(_sys.prefix)
    if why:
        reasons.append(f"the environment at {_sys.prefix} is {why}")

    # 3. the tree it was built from, as pip recorded it
    for dist in _dist_info_dirs(module_name, search_root):
        record = dist / "direct_url.json"
        if not record.exists():
            continue
        try:
            url = json.loads(record.read_text(encoding="utf-8")).get("url") or ""
        except (OSError, ValueError):
            continue
        if not url.startswith("file://"):
            continue
        tree = url[len("file://"):]
        why = ephemeral_reason(tree)
        if why:
            reasons.append(f"{module_name} was built from {tree}, {why}")
    return reasons


class BackendOnClearedStorage(RuntimeError):
    """The selected GPU backend's installation stands on storage this machine clears."""


def refuse_a_backend_on_cleared_storage() -> None:
    """The workshop's rule, applied by the engine before anything is measured: the selected Metal backend is REFUSED
    when any leg of its installation (package, environment, build tree - `installation_refusals`) stands on storage the
    machine clears. Three losses on this Mac (2026-09-17, -09-21, -09-22) each cost a campaign's environment.

    It REFUSES rather than warns: a measurement would be attributed to a backend that may not exist by the time anyone
    reads it. It was a hook nbxtensor's Metal selection called (`nbxtensor.host`, `installation_refusals`); it is
    NeuroBrix's rule, so the engine applies it on the backend the library selected (API.md section 11, 2026-10-29)."""
    selected = branch_door.module("device_ops", mode="triton").selected_metal_backend_module()
    if selected is None:
        return
    name, mod = selected
    reasons = installation_refusals(mod)
    if reasons:
        raise BackendOnClearedStorage(
            f"the Metal backend `{name}` stands on storage this machine clears: " + "; ".join(reasons)
            + ". Reinstall it on durable storage. Refusing rather than measuring against an install a cleaner can "
            "remove mid-campaign.")
