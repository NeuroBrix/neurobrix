"""`neurobrix setup` CLI command - data-driven runtime build installer & verifier."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

from neurobrix.core.runtime.setup_resolver import SetupPlan, detect_hardware_fast, is_windows_vcredist_error, load_runtime_matrix
# the plan, by the twin of the branch it installs (a module-level name: tests patch it on this module)
from neurobrix.core.runtime.setup_resolver import resolve_runtime_plan
from neurobrix.core.runtime.win_vc_runtime import (
    WinVCRuntimeError,
    install_applocal_vc_runtime,
)
from neurobrix import branch_door


_ARCH_RE = re.compile(r"^(sm|compute)_(\d+)(\d)(?:\+ptx)?$", re.IGNORECASE)
_STRIP_PIP_ENV = (
    "PIP_EXTRA_INDEX_URL",
    "PIP_INDEX_URL",
    "PIP_FIND_LINKS",
    "UV_EXTRA_INDEX_URL",
    "UV_INDEX_URL",
)


from neurobrix.core.runtime.command_line import printable


#: where `SetupPlan.pypi_spec` is installed from, named so that no machine's configuration answers instead
PYPI = "https://pypi.org/simple"


def _installer_env() -> Dict[str, str]:
    env = dict(os.environ)
    for key in _STRIP_PIP_ENV:
        env.pop(key, None)
    env["PIP_CONFIG_FILE"] = os.devnull
    return env


def _build_installer_cmd(plan: SetupPlan) -> List[str]:
    if plan.action == "install_triton_metal":
        return list(plan.install_command)
    if plan.action == "install_pytorch" and plan.pip_spec and plan.index_url:
        uv = shutil.which("uv")
        if uv:
            return [uv, "pip", "install", "--python", sys.executable, plan.pip_spec, "--index-url", plan.index_url]
        return [sys.executable, "-I", "-m", "pip", "install", plan.pip_spec, "--index-url", plan.index_url]
    return list(plan.install_command)


def _build_pypi_cmd(plan: SetupPlan) -> List[str]:
    """The install of the plan's `pypi_spec` once its torch is there, from PyPI by name; [] when the plan has none."""
    if not plan.pypi_spec:
        return []
    uv = shutil.which("uv")
    pip = [uv, "pip", "install", "--python", sys.executable] if uv else [sys.executable, "-I", "-m", "pip", "install"]
    return pip + [plan.pypi_spec, "--index-url", PYPI]


def _verify_installed(plan: SetupPlan) -> Tuple[bool, str]:
    """Verify the installed runtime matches both the planned version and detected accelerator."""
    if plan.action == "install_triton_metal":
        check_code = branch_door.module("cli_support", mode="triton").metal_verify_code()
    else:
        check_code = branch_door.module("torch_version", mode="compiled").torch_verify_code(
            plan.backend, plan.torch_version or "", plan.expected_arch or ""
        )

    res = subprocess.run([sys.executable, "-I", "-c", check_code], capture_output=True, text=True)
    out = (res.stdout + res.stderr).strip()
    return (res.returncode == 0, out)


def _consented(question: str, not_done: str, args) -> bool:
    """True when the step may run: `--yes`, or `y` / `yes` typed at `question`. Anything else (no terminal to answer
    included) is a refusal: said on stderr with what was not done (`not_done`) and the command that does it, and the
    caller exits non-zero."""
    if getattr(args, "yes", False):
        return True
    try:
        answer = input(f"{question} [y/N] ").strip().lower()
    except EOFError:
        answer = None
    if answer in ("y", "yes"):
        return True
    why = "no terminal to answer" if answer is None else "the answer was not yes"
    branch = getattr(args, "branch", None)
    again = "neurobrix setup --yes" + (f" --branch {branch}" if branch else "")
    print(f"Cancelled ({why}): {not_done}. Run `{again}` to do it.", file=sys.stderr)
    return False


#: the line a caller (NeuroBrix Studio, `nibux engine setup`) reads to take over the engine setup provisioned
ENGINE_PATH_LINE = "NBX-ENGINE-PATH"


def _provision_python(plan: SetupPlan, args) -> int:
    """A Python-scope refusal (the running interpreter is not covered; plan.covered_python lists what is): never a
    stop. Setup provisions the newest covered CPython with uv, builds the engine environment on it, installs this
    engine there and sets it up (core/runtime/python_provision.py); one line says where the engine now lives and
    `NBX-ENGINE-PATH <program>` gives it to a caller."""
    from neurobrix.core.runtime import python_provision
    from neurobrix.core.runtime.setup_resolver import provision_target
    target = provision_target(plan.covered_python)
    provisioned = os.environ.get(python_provision.PROVISIONED_ENV)
    if provisioned:                                  # the provisioned environment's own setup: never provisions again
        print(f"Refused: {plan.refusal_reason}", file=sys.stderr)
        print(f"This engine environment was provisioned on CPython {provisioned} for this machine, and its Python is "
              f"still not covered: setup does not provision a second time.", file=sys.stderr)
        return 1
    print(plan.refusal_reason)
    print(plan.remedy)
    if getattr(args, "plan_only", False):
        return 0
    if not _consented(f"Provision CPython {target} for the engine?",
                      f"CPython {target} was not provisioned and the engine was not set up on it", args):
        return 1
    try:
        done = python_provision.provision(target, branch=plan.target_branch or "auto")
    except python_provision.ProvisionFailed as exc:
        print(f"Setup could not provision CPython {target}: {exc}", file=sys.stderr)
        return 1
    print(f"The engine now runs on CPython {done.release or target} in {done.env_dir}: {done.engine}")
    print(f"{ENGINE_PATH_LINE} {done.engine}")
    return 0


def _verify_with_vc_runtime(plan: SetupPlan, matrix, probe) -> Optional[int]:
    """Verify the installed build; on Windows, Microsoft C++ runtime DLLs it misses are deployed app-locally into
    torch\\lib (official runtime, no admin/UAC, core/runtime/win_vc_runtime.py) and the build verified again. None when
    it is verified, else the exit code."""
    ok, detail = _verify_installed(plan)
    if not ok and is_windows_vcredist_error(detail):
        torch_lib = branch_door.module("torch_version", mode="compiled").find_torch_lib_dir()   # imports no torch
        if torch_lib is None:
            print(
                f"Verification failed: {detail}. Could not locate torch\\lib to deploy Microsoft C++ runtime DLLs.",
                file=sys.stderr,
            )
            return 1
        print(
            "Missing Microsoft C++ runtime DLLs detected; fetching official Microsoft runtime "
            "app-locally into torch\\lib (no admin/UAC)..."
        )
        try:
            copied = install_applocal_vc_runtime(matrix, os_arch=probe.os_arch, torch_lib_dir=torch_lib)
        except (WinVCRuntimeError, OSError) as exc:
            print(f"Failed to deploy app-local Microsoft C++ runtime: {exc} (initial probe: {detail})", file=sys.stderr)
            return 1
        print(f"Installed {len(copied)} verified Microsoft C++ runtime DLL(s) into {torch_lib}.")
        ok, detail = _verify_installed(plan)
    print(f"Verification: {detail}")
    if not ok:
        print("Verification failed: installed build does not match this hardware.", file=sys.stderr)
        return 1
    return None


def _dictionaries_missing() -> List[str]:
    """The dictionaries the installed models are read with and that are not there."""
    from neurobrix.cli.commands.registry import installed_model_dirs
    from neurobrix.core.components import dictionaries
    return dictionaries.missing(name for d in installed_model_dirs() for name in dictionaries.of_model(d))


def _set_up_dictionaries(args) -> int:
    """The dictionaries the installed models are read with, or the one asked for; `--plan-only` says those it would install."""
    from neurobrix.cli.commands.registry import format_size, install_dictionaries
    from neurobrix.core.components import dictionaries
    one = getattr(args, "dictionary", None)
    asked = [one] if one else _dictionaries_missing()
    if getattr(args, "plan_only", False):
        for name in dictionaries.missing(asked):
            entry = dictionaries.entry_of(name)
            print(f"Dictionary to install: {name}, {format_size(entry['archive_bytes'])} to download, "
                  f"{format_size(entry['installed_bytes'])} on the disk")
        return 0
    refused = install_dictionaries(args, asked)
    for refusal in refused:
        print(refusal, file=sys.stderr)
    return 1 if refused else 0


def cmd_setup(args) -> int:
    """The runtime this machine needs, then the dictionaries of the models installed on it."""
    if getattr(args, "dictionary", None):
        return _set_up_dictionaries(args)
    failed = _set_up_the_runtime(args)
    return failed if failed or getattr(args, "json", False) else _set_up_dictionaries(args)


def _set_up_the_runtime(args) -> int:
    probe = detect_hardware_fast(force=bool(getattr(args, "force_detect", False)))
    matrix = load_runtime_matrix()
    requested = getattr(args, "branch", None)
    plan = resolve_runtime_plan(probe, matrix=matrix, requested_branch=requested)

    if getattr(args, "json", False):
        print(json.dumps({**plan.to_dict(), "dictionaries": _dictionaries_missing()}, indent=2))
        return 1 if plan.action == "refused" else 0

    print(f"Default branch on {probe.os_name}: {plan.default_branch}")
    print(plan.summary_line)

    if plan.action == "refused" and plan.refusal_scope == "python" and plan.covered_python:
        return _provision_python(plan, args)

    if plan.action == "refused":
        print(f"Refused: {plan.refusal_reason}", file=sys.stderr)
        if plan.remedy:
            print(f"Remedy: {plan.remedy}", file=sys.stderr)
        return 1

    if plan.action == "triton_ready":
        print("No PyTorch installation is required for the Triton branch.")
        return 0

    if getattr(args, "plan_only", False):
        return 0

    if not _consented("Proceed with installation?",
                      f"{plan.pip_spec or 'the runtime'} was not installed and nothing was verified", args):
        return 1

    for cmd in filter(None, (_build_installer_cmd(plan), _build_pypi_cmd(plan))):
        print(f"Running: {printable(cmd)}")
        proc = subprocess.run(cmd, env=_installer_env())
        if proc.returncode != 0:
            print(f"Installation failed (exit code {proc.returncode}).", file=sys.stderr)
            return proc.returncode

    failed = _verify_with_vc_runtime(plan, matrix, probe)
    if failed is not None:
        return failed
    print("Setup complete and verified.")
    return 0
