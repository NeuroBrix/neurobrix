"""`neurobrix setup` CLI command — data-driven runtime build installer & verifier."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from neurobrix.core.runtime.setup_resolver import SetupPlan, detect_hardware_fast, is_windows_vcredist_error, load_runtime_matrix
from neurobrix.core.runtime.win_vc_runtime import (
    WinVCRuntimeError,
    install_applocal_vc_runtime,
)
from neurobrix import branch_door


def resolve_runtime_plan(*args, **kwargs):
    """`resolve_runtime_plan` of `neurobrix.core.runtime.setup_resolver` on the branch this process runs, read through
    the branch door at each call: a module-level name, as tests patch it on this module. Step-b scaffold: step c
    moves what it resolves into common code and this forwarder goes."""
    resolve_runtime_plan = branch_door.library(f"neurobrix.{branch_door.side()}.core.runtime.setup_resolver",
                                               "resolve_runtime_plan")
    return resolve_runtime_plan(*args, **kwargs)


_ARCH_RE = re.compile(r"^(sm|compute)_(\d+)(\d)(?:\+ptx)?$", re.IGNORECASE)
_STRIP_PIP_ENV = (
    "PIP_EXTRA_INDEX_URL",
    "PIP_INDEX_URL",
    "PIP_FIND_LINKS",
    "UV_EXTRA_INDEX_URL",
    "UV_INDEX_URL",
)


from neurobrix.core.runtime.setup_resolver import cuda_arch_runnable  # single source
from neurobrix.core.runtime.command_line import printable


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


def _verify_installed(plan: SetupPlan) -> Tuple[bool, str]:
    """Verify the installed runtime matches both the planned version and detected accelerator."""
    if plan.action == "install_triton_metal":
        check_code = "import triton; print('triton', triton.__version__)"
    else:
        want_ver = plan.torch_version or ""
        ver_check = (
            f"have_rel = torch.__version__.split('+', 1)[0]; "
            f"ver_ok = (have_rel == {want_ver!r}) if {want_ver!r} else True; "
        )
        if plan.backend == "cuda":
            arch = plan.expected_arch or ""
            check_code = (
                "import torch, sys; "
                "from neurobrix.cli.commands.setup import cuda_arch_runnable; "
                + ver_check
                + "ok = torch.cuda.is_available(); "
                "archs = torch.cuda.get_arch_list() if ok else []; "
                f"has = cuda_arch_runnable({arch!r}, archs) if {arch!r} else ok; "
                "print(f'torch={torch.__version__} ver_ok={ver_ok} cuda={ok} runnable={has} archs={archs}'); "
                "sys.exit(0 if (ver_ok and ok and has) else 1)"
            )
        elif plan.backend == "rocm":
            check_code = (
                "import torch, sys; "
                + ver_check
                + "ok = torch.cuda.is_available(); "
                "print(f'torch={torch.__version__} ver_ok={ver_ok} rocm_hip={getattr(torch.version, \"hip\", None)} avail={ok}'); "
                "sys.exit(0 if (ver_ok and ok) else 1)"
            )
        elif plan.backend == "xpu":
            check_code = (
                "import torch, sys; "
                + ver_check
                + "ok = hasattr(torch, 'xpu') and torch.xpu.is_available(); "
                "print(f'torch={torch.__version__} ver_ok={ver_ok} xpu={ok}'); "
                "sys.exit(0 if (ver_ok and ok) else 1)"
            )
        elif plan.backend == "mps":
            check_code = (
                "import torch, sys; "
                + ver_check
                + "ok = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(); "
                "print(f'torch={torch.__version__} ver_ok={ver_ok} mps={ok}'); "
                "sys.exit(0 if (ver_ok and ok) else 1)"
            )
        else:
            check_code = (
                "import torch, sys; "
                + ver_check
                + "print(f'torch={torch.__version__} ver_ok={ver_ok} cpu=True'); "
                "sys.exit(0 if ver_ok else 1)"
            )

    res = subprocess.run([sys.executable, "-I", "-c", check_code], capture_output=True, text=True)
    out = (res.stdout + res.stderr).strip()
    return (res.returncode == 0, out)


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
    if not getattr(args, "yes", False):
        try:
            answer = input(f"Provision CPython {target} for the engine? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            print("Cancelled.")
            return 0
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
    print(f"Verification: {detail}")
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
            print(f"Failed to deploy app-local Microsoft C++ runtime: {exc}", file=sys.stderr)
            return 1
        print(f"Installed {len(copied)} verified Microsoft C++ runtime DLL(s) into {torch_lib}.")
        ok, detail = _verify_installed(plan)
        print(f"Verification: {detail}")
    if not ok:
        print("Verification failed: installed build does not match this hardware.", file=sys.stderr)
        return 1
    return None


def cmd_setup(args) -> int:
    probe = detect_hardware_fast(force=bool(getattr(args, "force_detect", False)))
    matrix = load_runtime_matrix()
    requested = getattr(args, "branch", None)
    plan = resolve_runtime_plan(probe, matrix=matrix, requested_branch=requested)

    if getattr(args, "json", False):
        print(json.dumps(plan.to_dict(), indent=2))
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

    if not getattr(args, "yes", False):
        try:
            answer = input("Proceed with installation? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            print("Cancelled.")
            return 0

    cmd = _build_installer_cmd(plan)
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
