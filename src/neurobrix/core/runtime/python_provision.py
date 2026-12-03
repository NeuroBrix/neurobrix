"""Provisioning a covered Python for the engine: what `neurobrix setup` does when the running interpreter is one the
GPU component does not cover (setup_resolver plans `provision_python` with the target version, read from the
component's own coverage). Never a refusal: the engine gets the machine a suitable Python itself.

The steps, each a standard tool, each refused by name when it fails:
  1. uv: the one on PATH, else installed into the running environment with its pip and run as `python -m uv`;
  2. `uv python install <target>`: a managed CPython of the target version;
  3. `uv venv --seed --python <target> <env>`: the engine environment on it, with pip (seeded);
  4. that environment's pip installs this engine's own version (`neurobrix==<version>`): the standard pip settings of
     the machine (PIP_INDEX_URL, PIP_FIND_LINKS, PIP_PRE, ...) apply as in a terminal;
  5. that environment's `neurobrix setup -y`: the GPU component for the covered Python.
The runner is injected (`run`, `which`) so the steps are tested without a network or a Python download."""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence


class ProvisionFailed(RuntimeError):
    """A provisioning step exited non-zero: the step, its command, its exit code and its output, said by name."""

    def __init__(self, step: str, cmd: Sequence[str], code: int, output: str):
        tail = "\n".join(output.strip().splitlines()[-12:])
        super().__init__(f"{step} failed (exit code {code}): {' '.join(cmd)}" + (f"\n{tail}" if tail else ""))
        self.step, self.cmd, self.code = step, list(cmd), code


@dataclass(frozen=True)
class Provisioned:
    """Where the engine now lives: its environment and its program."""
    env_dir: Path
    python: Path
    engine: Path


def env_dir_for(target: str, home: Optional[Path] = None) -> Path:
    """The engine environment built on CPython `target`, under the engine's home."""
    if home is None:
        from neurobrix.core.paths import engine_home
        home = engine_home()
    return home / f"engine-python-{target}"


def _in_env(env_dir: Path, program: str) -> Path:
    scripts = env_dir / ("Scripts" if sys.platform == "win32" else "bin")
    return scripts / (program + (".exe" if sys.platform == "win32" else ""))


def _engine_version() -> str:
    import importlib.metadata
    return importlib.metadata.version("neurobrix")


def provision(target: str, *, env_dir: Optional[Path] = None, engine_version: Optional[str] = None,
              run: Callable = subprocess.run, which: Optional[Callable[[str], Optional[str]]] = None,
              say: Callable[[str], None] = print) -> Provisioned:
    """Steps 1-5 above for CPython `target`; returns where the engine now lives, or raises ProvisionFailed."""
    import shutil
    which = which or shutil.which
    env_dir = env_dir or env_dir_for(target)
    engine_version = engine_version or _engine_version()

    def step(name: str, cmd: List[str]) -> None:
        say(f"[setup] {name}: {' '.join(cmd)}")
        res = run(cmd, capture_output=True, text=True, env=dict(os.environ))
        if res.returncode != 0:
            raise ProvisionFailed(name, cmd, res.returncode, (res.stdout or "") + (res.stderr or ""))

    found = which("uv")
    if found:
        uv: List[str] = [found]
    else:
        step("install uv", [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "uv"])
        uv = [sys.executable, "-m", "uv"]
    step(f"install CPython {target}", uv + ["python", "install", target])
    step("create the engine environment", uv + ["venv", "--seed", "--python", target, str(env_dir)])
    python = _in_env(env_dir, "python")
    step(f"install neurobrix {engine_version}", [str(python), "-m", "pip", "install", "--disable-pip-version-check",
                                                 f"neurobrix=={engine_version}"])
    engine = _in_env(env_dir, "neurobrix")
    step("set up the engine on it", [str(engine), "setup", "-y"])
    return Provisioned(env_dir=env_dir, python=python, engine=engine)
