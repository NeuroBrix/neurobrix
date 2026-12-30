"""`neurobrix doctor` - diagnose an installation before it wastes the user's time: is the engine installed, can each of
its two engines (Triton on nbxtensor; PyTorch, optional) see the GPU, and if not, exactly which command fixes it. A false
all-clear is the fault it exists to prevent (until 2026-09-03 it checked PATH only, on machines whose torch build could
not see the card); it exits non-zero when nothing can run, so it is usable in a script."""

from __future__ import annotations

from neurobrix.core.runtime.setup_resolver import (
    INTEL_MAC_REFUSAL_REASON,
    cuda_arch_compat_note,
    cuda_arch_runnable,
    is_intel_mac,
    is_windows_vcredist_error,
    load_runtime_matrix,
    windows_vcredist_remedy,
)
from neurobrix.core.runtime.win_vc_runtime import WinVCRuntimeError, missing_vc_runtime_dlls

import logging
import shutil
import subprocess
from neurobrix import branch_door as _branch_door

#: the diagnosis's facts (build, driver, PCI ids) under -v; the verdicts on stdout
log = logging.getLogger(__name__)


def _nvidia_smi_gpus() -> list[tuple[str, str]]:
    """(name, compute capability) per physical GPU, straight from the driver - asked of neither engine: when one sees
    no CUDA, the question is whether a GPU is physically present."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        if "," in line:
            name, _, cap = line.partition(",")
            gpus.append((name.strip(), cap.strip()))
    return gpus


def _driver_version() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip().splitlines()[0].strip()
    except (subprocess.SubprocessError, OSError, IndexError):
        return None


#: Single setup remedy when the PyTorch build is missing, mismatched, or CPU-only.
_PYTORCH_SETUP_HINT = (
    "run `neurobrix setup --branch pytorch` (or `neurobrix setup` on Windows) - "
    "it installs the validated PyTorch build matched to your OS, GPU, and driver"
)


#: what a Mac needs for the Triton engine: PyPI publishes no Triton for macOS; nbxtensor's release carries it
_MAC_TRITON = "Triton for Metal not installed - run: python -m nbxtensor install-metal"


def _triton_engine() -> tuple[bool, str]:
    """(ready, what to say) for the Triton engine (`--triton`): nbxtensor and Triton import, and nbxtensor finds a GPU
    runtime. Torch-free: PyTorch is not this engine's dependency, and its absence is not this engine's fault."""
    cli_support = _branch_door.module("cli_support", mode="triton")
    return cli_support.triton_engine_status(_MAC_TRITON, cli_support.hidden_gpus_note, cli_support.is_apple_silicon)


def _torch_present() -> bool:
    """Whether PyTorch is installed, asked without importing it (the Triton engine's environment has none)."""
    try:
        return _branch_door.module("torch_version", mode="compiled").torch_present()
    except _branch_door.BranchNotInstalled:
        return False


def _cuda_arch_mark(sm: str, arch_list, hip_build) -> tuple[bool, str]:
    supported = cuda_arch_runnable(sm, arch_list) or hip_build is not None
    if not supported:
        return False, "NOT SUPPORTED by this PyTorch build"
    compat = None if hip_build is not None else cuda_arch_compat_note(sm, arch_list)
    return True, f"ok ({compat})" if compat else "ok"


def _intel_mac_refusal() -> list[str] | None:
    if not is_intel_mac():
        return None
    print(f"  {INTEL_MAC_REFUSAL_REASON}")
    return [INTEL_MAC_REFUSAL_REASON]


def _missing_windows_vc_dlls() -> list[str]:
    import platform
    mach = platform.machine().lower()
    os_arch = "windows_arm64" if mach in ("arm64", "aarch64") else "windows_x86_64"
    try:                                   # no PyTorch branch, or a torch/lib that cannot be searched: System32 alone
        lib_dir = _branch_door.module("torch_version", mode="compiled").find_torch_lib_dir()
    except (_branch_door.BranchNotInstalled, OSError):
        lib_dir = None
    try:
        return missing_vc_runtime_dlls(load_runtime_matrix(), os_arch=os_arch, lib_dir=lib_dir)
    except (WinVCRuntimeError, OSError):
        return []


def _handle_torch_load_error(exc: OSError | ImportError, triton_ready: bool, triton_says: str) -> list[str]:
    winerror = getattr(exc, "winerror", None)
    if is_windows_vcredist_error(str(exc), winerror=winerror):
        remedy = windows_vcredist_remedy(_missing_windows_vc_dlls())
        print(f"  PyTorch engine: installed, but failed to load ({exc})")
        print(f"    {remedy}")
        detail = f"PyTorch is installed, but importing torch failed: {exc}. {remedy}"
    else:
        print(f"  PyTorch engine: installed, but failed to load ({exc})")
        detail = f"PyTorch is installed, but importing torch failed: {exc}"
    if triton_ready:
        return []
    return [f"Neither engine can run: the Triton engine is {triton_says}; {detail}"]


def _report_gpu_drivers() -> None:
    cli_support = _branch_door.module("cli_support", mode="triton")
    cli_support.gpu_drivers_report(cli_support.is_apple_silicon(), log.debug)


def _report_missing_torch(triton_ready: bool, triton_says: str) -> list[str]:
    if triton_ready:
        print("  PyTorch engine: not installed (optional; the Triton engine runs without it: --triton). "
              "To add it: run `neurobrix setup --branch pytorch`")
        return []
    print(f"  PyTorch engine: not installed (Triton engine is {triton_says}; PyTorch is required on this "
          "platform). Install it with: run `neurobrix setup --branch pytorch`")
    return [f"Neither engine can run: the Triton engine is {triton_says}; PyTorch is not installed"]


def check_compute_environment() -> list[str]:
    """Return the blocking problems, printing the diagnosis as it goes. Two engines: the Triton engine (`--triton`,
    nbxtensor, no PyTorch) and the PyTorch engine (`neurobrix setup --branch pytorch`). Blocking only when neither can run; what the
    other lacks is said, with how to add it."""
    intel_mac = _intel_mac_refusal()
    if intel_mac is not None:
        return intel_mac
    problems: list[str] = []
    triton_ready, triton_says = _triton_engine()
    print(f"  Triton engine:  {triton_says}")
    _report_gpu_drivers()
    intel_refusal = _branch_door.names("prism", "", "intel_refusal")[0]
    for line in intel_refusal.doctor_lines():        # the Level Zero backend label and its run-time refusals
        print(f"  {line}")

    if not _torch_present():
        return _report_missing_torch(triton_ready, triton_says)
    try:
        torch = _branch_door.module("torch_version", mode="compiled").import_torch()
    except (OSError, ImportError) as exc:
        return _handle_torch_load_error(exc, triton_ready, triton_says)

    cuda_build = getattr(torch.version, "cuda", None)
    hip_build = getattr(torch.version, "hip", None)
    log.debug(f"  PyTorch:        {torch.__version__}")
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    on_mps = mps is not None and mps.is_available()
    built = ("ROCm " + hip_build if hip_build else "CUDA " + cuda_build if cuda_build else
             "Apple MPS (Metal)" if on_mps else "CPU only")
    log.debug(f"  built for:      {built}")

    gpus = _nvidia_smi_gpus()
    driver = _driver_version()
    if driver:
        log.debug(f"  NVIDIA driver:  {driver}")

    if torch.cuda.is_available():
        arch_list = torch.cuda.get_arch_list()
        print(f"  PyTorch engine: {torch.__version__} ({built}), {torch.cuda.device_count()} GPU(s) visible")
        for i in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(i)
            sm = f"sm_{major}{minor}"
            supported, mark = _cuda_arch_mark(sm, arch_list, hip_build)
            print(f"    [{i}] {torch.cuda.get_device_name(i)}  ({sm})  {mark}")
            if not supported:
                problems.append(f"GPU {i} is {sm}, which this PyTorch build does not include (it has: "
                                f"{', '.join(arch_list)}). Fix: {_PYTORCH_SETUP_HINT}")
        for p in problems if triton_ready else ():      # the Triton engine runs: advice, not a blocking problem
            print(f"    {p}")
        return [] if triton_ready else problems

    if on_mps:
        print(f"  PyTorch engine: {torch.__version__} (Apple GPU, mps)")
        return problems

    # No CUDA: no GPU, GPUs the environment hides, or GPUs this torch build cannot use - three different answers
    # `: GPUs hidden by <variable>='<value>' (the driver sees N)` when the environment hides the devices, else ''
    hidden_said = _branch_door.module("cli_support", mode="triton").hidden_gpus_note()
    print(f"  PyTorch engine: {torch.__version__} ({built}), no GPU visible{hidden_said}: it runs on the CPU")
    if not gpus or hidden_said:
        if cuda_build and not gpus:
            # several GB of CUDA wheels nothing uses
            print(f"    Note: PyTorch is installed with CUDA {cuda_build} on a machine with no NVIDIA GPU - several GB of "
                  f"unused wheels. For a CPU-only install: {_PYTORCH_SETUP_HINT}")
        return problems

    caps = ", ".join(f"{n} ({c})" for n, c in gpus)
    fix = (f"the driver sees {caps} and PyTorch reports no CUDA: almost always a torch build mismatch (the default index's "
           f"CUDA build may be newer than the driver; CUDA 13 dropped Volta). Fix: {_PYTORCH_SETUP_HINT}")
    print(f"    {fix}")
    return [] if triton_ready else [f"Neither engine can use the GPU: the Triton engine is {triton_says}; {fix}"]


def cmd_doctor(args) -> int:
    """PATH diagnosis (the original check) followed by the compute check."""
    from neurobrix.cli.json_out import wants_json, human_lines_to_stderr, emit
    if wants_json(args):
        with human_lines_to_stderr(True):
            from neurobrix.cli._path_helper import print_path_diagnostics
            print_path_diagnostics()
            problems = check_compute_environment()
        emit("doctor", {"ok": not problems, "problems": list(problems)})
        return 0 if not problems else 1
    from neurobrix.cli._path_helper import print_path_diagnostics

    print_path_diagnostics()
    problems = check_compute_environment()

    if not problems:
        print("No blocking problem found: an engine can run here.")
        return 0

    print(f"{len(problems)} problem(s) that will block a real run:")
    for n, problem in enumerate(problems, 1):
        print(f"  {n}. {problem}")
    print("Re-run `neurobrix doctor` after applying the fix.")
    return 1
