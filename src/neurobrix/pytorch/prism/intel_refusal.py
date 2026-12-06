"""An Intel GPU refused at run time, as the PyTorch side sees it: never. The twin of
`neurobrix/triton/prism/intel_refusal.py`, which holds the policy (the owner, 2026-11-10 13:09): a Level Zero error
(`nbxtensor.backend.level_zero.IntelDeviceError`) whose result says the chip cannot build or run the NeuroBrix Triton
kernels is said, recorded per chip under the Level Zero driver and nbxtensor versions, and the request started again
without the chip.

That refusal is a verdict on the Triton kernels (a module the Level Zero driver would not build): torch XPU runs its
own kernels and never raises it, and this side loads no nbxtensor (red line R34). So on the PyTorch side no error is an
Intel refusal (`intel_error`), nothing is handled, recorded or started again (`handle`), and a record the Triton side
wrote neither refuses the chip at detection nor is dropped here (it is keyed by a library version this side does not
load: the Triton side drops it, `stale`). `neurobrix doctor` still says the experimental label and every record, read
from the files (`doctor_lines`)."""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_log = logging.getLogger(__name__)

ENV = "NBX_INTEL_REFUSED"
REPORT_URL = "https://github.com/NeuroBrix/neurobrix/issues/new?template=intel_gpu_report.yml"
LABEL = "experimental backend, not yet validated on hardware by the NeuroBrix lab"


def _record_dir() -> Path:
    from neurobrix.pytorch.prism.autodetect import HARDWARE_DIR
    return Path(HARDWARE_DIR) / "intel_runtime_refusals"


def _read() -> Dict[str, Dict[str, str]]:
    """{pci id: its record}; a file that is not a record (torn by a crash) is said and removed."""
    out: Dict[str, Dict[str, str]] = {}
    root = _record_dir()
    for path in sorted(root.glob("*.json")) if root.is_dir() else []:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            out[str(entry["pci_id"])] = {k: str(entry[k]) for k in ("driver", "nbxtensor", "reason")}
        except (ValueError, KeyError, TypeError) as e:
            _log.warning(f"{path} is not an Intel refusal record ({e}): removed")
            path.unlink()
    return out


def intel_error(exc: Optional[BaseException]):
    """None: torch XPU raises no Level Zero refusal (the Triton twin finds nbxtensor's IntelDeviceError in the chain)."""
    return None


def planned_devices(hardware_id: Optional[str]) -> List[Dict[str, Any]]:
    """The Intel devices the GENERATED profile `hardware_id` plans (its file's own entries: index, model, pci_id)."""
    import yaml
    from neurobrix.pytorch.prism.autodetect import HARDWARE_DIR
    path = Path(HARDWARE_DIR) / f"{hardware_id}.yml"
    if not hardware_id or not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [d for d in data.get("devices") or [] if str(d.get("brand")).lower() == "intel" and d.get("pci_id")]


def handle(exc: BaseException, hardware_id: Optional[str], hardware_given: bool, argv: List[str],
           release: Optional[Callable[[], None]] = None) -> None:
    """`neurobrix run`'s answer to an exception: none on this side, which meets no Intel refusal (`intel_error`); the
    caller raises the exception as it is."""
    return None


def announce() -> None:
    """The first line of a process started again after a refusal: why it runs again."""
    said = os.environ.get(ENV)
    if said:
        print(f"Running again — {said}", file=sys.stderr, flush=True)


def doctor_lines() -> List[str]:
    """What `neurobrix doctor` says of Intel GPUs: the experimental label when a generated profile of this machine
    plans one, and every chip the Triton side refused at run time with its record (read from the files)."""
    from neurobrix.pytorch.prism.autodetect import HARDWARE_DIR
    out = []
    planned = [d for p in sorted(Path(HARDWARE_DIR).glob("default*.yml")) for d in planned_devices(p.stem)]
    if planned:
        names = sorted({f"{d.get('model')} ({d.get('pci_id')})" for d in planned})
        out.append(f"Intel GPU:      {', '.join(names)} — {LABEL}; reports welcome: {REPORT_URL}")
    for pci, entry in sorted(_read().items()):
        out.append(f"Intel GPU:      {pci} {entry['reason']} under Level Zero driver {entry['driver']}, nbxtensor "
                   f"{entry['nbxtensor']} — the Triton engine plans without it until either version changes; please report it: "
                   f"{REPORT_URL}")
    return out
