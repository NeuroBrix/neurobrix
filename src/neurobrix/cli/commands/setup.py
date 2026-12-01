"""`neurobrix setup` — hardware-aware PyTorch / Triton Metal runtime installer.

Called directly by users, NeuroBrix Studio, and NBX Code (`nibux`).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from typing import List, Tuple

from neurobrix.core.runtime.setup_resolver import (
    SetupPlan,
    detect_hardware_fast,
    load_runtime_matrix,
    resolve_runtime_plan,
)


def _build_installer_cmd(plan: SetupPlan) -> List[str]:
    if plan.action == "install_triton_metal":
        return list(plan.install_command)
    if plan.action == "install_pytorch" and plan.pip_spec and plan.index_url:
        uv = shutil.which("uv")
        if uv:
            return [uv, "pip", "install", "--python", sys.executable, plan.pip_spec, "--index-url", plan.index_url]
        return [sys.executable, "-m", "pip", "install", plan.pip_spec, "--index-url", plan.index_url]
    return list(plan.install_command)


def _verify_installed(plan: SetupPlan) -> Tuple[bool, str]:
    """Verify the installed runtime matches the detected accelerator."""
    if plan.action == "install_triton_metal":
        check_code = "import triton; print('triton', triton.__version__)"
    elif plan.backend == "cuda":
        arch = plan.expected_arch or ""
        check_code = (
            "import torch, sys; "
            "ok = torch.cuda.is_available(); "
            "archs = torch.cuda.get_arch_list() if ok else []; "
            f"has = any('{arch}' in a for a in archs) if '{arch}' else ok; "
            "print(f'torch={torch.__version__} cuda={ok} archs={archs}'); "
            "sys.exit(0 if (ok and has) else 1)"
        )
    elif plan.backend == "rocm":
        check_code = (
            "import torch, sys; "
            "ok = torch.cuda.is_available(); "
            "print(f'torch={torch.__version__} rocm_hip={getattr(torch.version, \"hip\", None)} avail={ok}'); "
            "sys.exit(0 if ok else 1)"
        )
    elif plan.backend == "xpu":
        check_code = (
            "import torch, sys; "
            "ok = hasattr(torch, 'xpu') and torch.xpu.is_available(); "
            "print(f'torch={torch.__version__} xpu={ok}'); "
            "sys.exit(0 if ok else 1)"
        )
    elif plan.backend == "mps":
        check_code = (
            "import torch, sys; "
            "ok = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(); "
            "print(f'torch={torch.__version__} mps={ok}'); "
            "sys.exit(0 if ok else 1)"
        )
    else:
        check_code = "import torch; print(f'torch={torch.__version__} cpu=True')"

    res = subprocess.run([sys.executable, "-c", check_code], capture_output=True, text=True)
    out = (res.stdout + res.stderr).strip()
    return (res.returncode == 0, out)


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
    print(f"Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(f"Installation failed (exit code {proc.returncode}).", file=sys.stderr)
        return proc.returncode

    ok, detail = _verify_installed(plan)
    print(f"Verification: {detail}")
    if not ok:
        print("Verification failed: installed build does not match this hardware.", file=sys.stderr)
        return 1
    print("Setup complete and verified.")
    return 0
