"""Provisioning a covered Python for the engine: what `neurobrix setup` does when the running interpreter is one the
GPU component does not cover (setup_resolver plans `provision_python` with the target version, read from the
component's own coverage). Never a refusal: the engine gets the machine a suitable Python itself.

The steps, each a standard tool, each refused by name when it fails:
  1. uv: the one on PATH, else installed into the running environment with its pip and run as `python -m uv`;
  2. `uv python install <target>`: a managed CPython of the target version;
  3. `uv venv --seed --python-preference only-managed --python <target> <env>`: the engine environment on the
     CPython of step 2 (never another interpreter of that minor found on the machine), with pip (seeded). An
     environment already there whose Python is the target, a released build, is reused (setup run again: after a step that failed, after an engine update);
     any other directory there is recreated, said explicitly (UV_VENV_CLEAR=1: current uv refuses an existing
     directory without it);
  4. that environment's pip installs the engine this process runs from (`engine_requirement`): its source tree when
     it runs from one, the commit of a git install, the file of a local wheel, else its release
     (`neurobrix==<version>`), never the index's release of the same number in place of a commit; the standard pip
     settings of the machine (PIP_INDEX_URL, PIP_FIND_LINKS, PIP_PRE, ...) apply as in a terminal;
  5. that environment's `neurobrix setup -y --branch <branch>`: the GPU component for the covered Python, for the
     branch the provisioning setup was resolving (an explicit `--branch pytorch` stays pytorch). It runs with PROVISIONED_ENV
     set to the target, so that setup never provisions again (a plan still refused on Python there stops by name).
Each step runs through `subprocess.run`, and uv is looked up with `shutil.which`: the tests replace both (this module's
`subprocess` and `shutil`), so the steps are tested without a network or a Python download."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence
from urllib.parse import urlparse
from urllib.request import url2pathname

from neurobrix.core.runtime.command_line import printable


#: set (to the target version) in the provisioned environment's own setup: that setup never provisions again
PROVISIONED_ENV = "NEUROBRIX_PROVISIONED_PYTHON"

#: the environment is built on the CPython uv just installed, never on another interpreter of the same minor found on
#: the machine (a distribution's pre-release build of it, for one)
MANAGED = ("--python-preference", "only-managed")


class ProvisionFailed(RuntimeError):
    """A provisioning step exited non-zero: the step, its command, its exit code and its output, said by name."""

    def __init__(self, step: str, cmd: Sequence[str], code: int, output: str):
        tail = "\n".join(output.strip().splitlines()[-12:])
        super().__init__(f"{step} failed (exit code {code}): {printable(cmd)}" + (f"\n{tail}" if tail else ""))
        self.step, self.cmd, self.code = step, list(cmd), code


class EngineSourceRefused(ProvisionFailed):
    """What pip recorded of the installed engine (`direct_url.json`) names no source this setup installs again byte for
    byte: a remote archive without its hash, a record that is neither a commit, a hashed archive nor a local path.
    Said before any step runs."""

    def __init__(self, record: dict):
        RuntimeError.__init__(self, f"install neurobrix refused: pip recorded this engine as {record!r}, a source setup "
                                    f"cannot install again as the same engine. Install the engine from its source tree, a "
                                    f"git commit or a wheel file, then run setup again.")
        self.step, self.cmd, self.code = "install neurobrix", [], 1


@dataclass(frozen=True)
class Provisioned:
    """Where the engine now lives: its environment, its program, and the full release of its CPython ("3.11.18",
    read from the environment's Python once uv installed it; "" when it could not be read)."""
    env_dir: Path
    python: Path
    engine: Path
    release: str = ""


def env_dir_for(target: str) -> Path:
    """The engine environment built on CPython `target`, in the engine home's cache (provisioned again when gone)."""
    from neurobrix.core.paths import work_cache
    return work_cache() / f"engine-python-{target}"


def _in_env(env_dir: Path, program: str) -> Path:
    scripts = env_dir / ("Scripts" if sys.platform == "win32" else "bin")
    return scripts / (program + (".exe" if sys.platform == "win32" else ""))


#: what an environment's Python answers: its "major.minor", with the pre-release tag appended ("3.11rc1") for a
#: pre-release build, so that such an environment is never reused as the released target
PYTHON_OF = ("import sys; v = sys.version_info; "
             "print('%d.%d' % v[:2] + ('' if v.releaselevel == 'final' else v.releaselevel[0].replace('c', 'rc') + str(v.serial)))")


def _python_of(python: Path, run: Callable) -> Optional[str]:
    """The "major.minor" of an environment's Python ("3.11rc1" for a pre-release build), or None when there is none
    (or it does not start)."""
    if not python.exists():
        return None
    res = run([str(python), "-c", PYTHON_OF], capture_output=True, text=True)
    return (res.stdout or "").strip() if res.returncode == 0 else None


#: what an environment's Python answers for its full release ("3.11.18"): the patch uv installed is known only then
RELEASE_OF = "import platform; print(platform.python_version())"


def _release_of(python: Path, run: Callable) -> str:
    """The full release of an environment's Python, "" when it cannot be read."""
    try:
        res = run([str(python), "-c", RELEASE_OF], capture_output=True, text=True)
    except OSError:
        return ""
    return (res.stdout or "").strip() if res.returncode == 0 else ""


def _engine_version() -> str:
    import importlib.metadata
    return importlib.metadata.version("neurobrix")


def _source_tree() -> Optional[Path]:
    """The source tree this process's engine runs from (`<tree>/src/neurobrix`, the tree's pyproject naming the
    neurobrix project: an editable install, or the source on the path), None for an installed package."""
    import re
    import neurobrix
    tree = Path(neurobrix.__file__).resolve().parents[2]
    pyproject = tree / "pyproject.toml"
    if pyproject.is_file() and re.search(r'(?m)^name\s*=\s*"neurobrix"\s*$', pyproject.read_text(encoding="utf-8")):
        return tree
    return None


def _archive_hash(archive: dict) -> Optional[str]:
    """The hash pip recorded of an installed archive, as a URL fragment pip checks the file against ("sha256=<hex>"):
    `archive_info.hashes` (sha256 first), else the legacy `archive_info.hash`; None when pip recorded none."""
    hashes = archive.get("hashes") or {}
    if hashes:
        name = "sha256" if "sha256" in hashes else sorted(hashes)[0]
        return f"{name}={hashes[name]}"
    legacy = archive.get("hash")
    return str(legacy) if legacy and "=" in str(legacy) else None


def engine_requirement() -> List[str]:
    """The pip arguments that install, in another environment, the engine this process runs from: its source tree
    (editable when pip recorded it so), else what pip recorded of the installed engine (`direct_url.json`): the commit
    of a git install, the archive with the hash pip recorded of it (changed bytes are refused by pip), the local file
    or tree; the release from the index only when pip recorded no source. Raises EngineSourceRefused for any other
    record."""
    from neurobrix.core.paths import direct_url
    record = direct_url("neurobrix") or {}
    url = str(record.get("url") or "")
    tree = _source_tree()
    if tree is not None:
        editable = ((record.get("dir_info") or {}).get("editable")
                    and Path(url2pathname(urlparse(url).path)).resolve() == tree)
        return ["-e", str(tree)] if editable else [str(tree)]
    if not record:
        return [f"neurobrix=={_engine_version()}"]
    vcs = record.get("vcs_info") or {}
    if url and vcs.get("vcs") and vcs.get("commit_id"):
        return [f"neurobrix @ {vcs['vcs']}+{url}@{vcs['commit_id']}"]
    digest = _archive_hash(record.get("archive_info") or {})
    if url and digest:
        return [f"neurobrix @ {url}#{digest}"]
    if url.startswith("file://"):               # a local tree, or a wheel an older pip recorded without its hash
        return [f"neurobrix @ {url}"]
    raise EngineSourceRefused(record)


def provision(target: str, *, branch: str = "auto") -> Provisioned:
    """Steps 1-5 above for CPython `target`, in the engine environment `env_dir_for(target)`; returns where the engine
    now lives, or raises ProvisionFailed. `branch` is the engine branch the setup that provisions was resolving: the
    provisioned environment's setup is asked for it."""
    run = subprocess.run
    env_dir = env_dir_for(target)
    engine_version = _engine_version()
    requirement = engine_requirement()          # refused here, before any step, when no exact source is recorded

    def step(name: str, cmd: List[str], **env: str) -> None:
        print(f"[setup] {name}: {printable(cmd)}")
        res = run(cmd, capture_output=True, text=True, env={**os.environ, **env})
        if res.returncode != 0:
            raise ProvisionFailed(name, cmd, res.returncode, (res.stdout or "") + (res.stderr or ""))

    found = shutil.which("uv")
    if found:
        uv: List[str] = [found]
    else:
        step("install uv", [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "uv"])
        uv = [sys.executable, "-m", "uv"]
    step(f"install CPython {target}", uv + ["python", "install", target])
    python = _in_env(env_dir, "python")
    if _python_of(python, run) == target:
        print(f"[setup] reuse the engine environment on CPython {target}: {env_dir}")
        # an engine already there of the same version number is replaced, not kept: pip keeps an installed
        # distribution of the requested version whatever source is named
        step("remove the engine it holds", [str(python), "-m", "pip", "uninstall", "--disable-pip-version-check", "-y",
                                            "neurobrix"])
    elif env_dir.exists():
        step("recreate the engine environment", uv + ["venv", "--seed", *MANAGED, "--python", target, str(env_dir)],
             UV_VENV_CLEAR="1")
    else:
        step("create the engine environment", uv + ["venv", "--seed", *MANAGED, "--python", target, str(env_dir)])
    step(f"install neurobrix {engine_version}", [str(python), "-m", "pip", "install", "--disable-pip-version-check",
                                                 *requirement])
    engine = _in_env(env_dir, "neurobrix")
    release = _release_of(python, run)
    step("set up the engine on it", [str(engine), "setup", "-y", "--branch", branch], **{PROVISIONED_ENV: target})
    return Provisioned(env_dir=env_dir, python=python, engine=engine, release=release)
