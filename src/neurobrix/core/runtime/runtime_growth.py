"""What an engine's runtime grows to on a card during a model's run, outside every allocator — a measured fact per model.

The runtime holds device memory no allocator counts: its context, read when a plan starts, and what it adds while the run
loads the kernels it needs (their modules and the local memory the driver reserves for them). That second part depends
on the kernels the model's graph runs — 67 MB for HAT-L x4, 911 MB for Wan2.2-I2V-A14B on the rack's V100-SXM2
(2026-10-28, NBX_LIVE_WATERMARK_TRACE) — and a plan cut to the card less the context alone runs out of memory by it.

So the engine measures it on every run it can (Triton on an accelerator: driver used less the allocator's own live bytes,
its pool included, at the run's end less the same reading before the executor exists) and records the largest seen, per
engine and architecture, in the engine store beside the calibration records. Prism reads it for the model it plans
(`PrismSolver._runtime_growth`); a model never measured is planned against the vendor file's measured envelope.

A record carries the method that measured it (`METHOD`), and only a record of this method is read: a figure written by
another measuring code, or by none, is not this measurement. Measured 2026-10-29: the store held 0.0 MB for 35 of its
48 models — written by the no-card census shadow (the coverage check), whose allocator answers no device — and 202 MB
for Wan2.2-I2V-A14B, written by a branch's different reading; this code measures 872 MB there (the envelope: 911). Its
16 GB plan, cut to 202 MB, ran out of memory at an attention. A census shadow records nothing.
stdlib, and the Triton allocator only inside the Triton reading (`untracked_mb`): no torch (R33), and a PyTorch run,
which records its own reading (`COMPILED_MPS_METHOD`), imports no nbxtensor here (R34).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional
import logging
_log = logging.getLogger(__name__)


def _root() -> Path:
    from neurobrix.core.dtype.calibration import STORE_ROOT
    return Path(STORE_ROOT)


def path(model: str) -> Path:
    return _root() / model / "runtime_growth.json"


#: the measuring method a record states, and the only one `load` reads. v3 (2026-11-02): what the driver attributes to
#: THIS process (`nbxtensor.backend.process_memory`), less the allocator's live bytes — the card's free/total counted every
#: other process as ours (Allegro-TI2V read 7 430 MB with a second run on its card, 654 MB alone; the maintainer 09:50).
#: A v2 record (the card's reading) is no longer read: re-measured at the next run.
METHOD = "triton-process-held-less-allocator-live, run end less before the executor, on real devices (v3, 2026-11-02)"
#: the compiled engine on MPS: its allocator's cache (driver less live), sampled through the run (`SampledDevicePeak`)
COMPILED_MPS_METHOD = "mps-driver-less-current-allocated, largest sampled over the run less before the executor (v1, 2026-11-08)"
METHODS = {"triton": METHOD, "compiled": COMPILED_MPS_METHOD}


def load(model: Optional[str], engine: str, architecture: str) -> Optional[float]:
    """The recorded growth in MB of `model` under `engine` on `architecture`, or None (never measured)."""
    if not model:
        return None
    p = path(model)
    if not p.is_file():
        return None
    value = ((json.loads(p.read_text(encoding="utf-8")) or {}).get(engine) or {}).get(str(architecture))
    if not isinstance(value, dict) or value.get("method") != METHODS.get(engine):
        return None              # another method's figure, or one that states none: not this measurement
    return float(value["mb"])


def untracked_mb(devices) -> Optional[Dict[int, float]]:
    """{device index: MB the driver attributes to THIS process that the Triton allocator does not hold} for `devices`;
    None when the backend gives no per-process accounting — the growth is then not measured (said by `record`), never
    read from the card's free/total, which counts every other process."""
    from nbxtensor import device as _nbx_device, memory as _nbx_memory
    from nbxtensor.backend.process_memory import process_device_bytes
    out = {}
    for d in devices:
        _nbx_device.mem_info(d)        # the context exists before it is read (the before-reading held it in v2 as well)
        held = process_device_bytes(int(d))
        if held is None:
            return None
        out[int(d)] = (int(held) - _nbx_memory.memory_allocated(int(d))) / (1024 * 1024)
    return out


def record(model: Optional[str], engine: str, architecture: str, before: Dict[int, float],
           after: Dict[int, float]) -> Optional[float]:
    """Writes max(recorded by this method, the largest growth of any device this run) and returns the run's growth in
    MB. Under the census shadow nothing is measured and nothing is written: its devices are no device."""
    if not model or not before or not after:
        if model and (before is None or after is None):
            _log.debug(f"   [RuntimeGrowth] not measured for {model}: the backend gives no per-process accounting of the "
                       f"device (the card's free/total would count other processes)")
        return None
    if engine == "triton":                 # the census shadow runs the Triton dispatch only (engines.py refuses the
        from neurobrix.kernels import census       # PyTorch modes under it)
        if census.active():
            return None
    grown = max(after[d] - before[d] for d in after if d in before)
    grown = max(0.0, round(grown, 1))
    p = path(model)
    data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    per = data.setdefault(engine, {})
    prior = per.get(str(architecture))
    method = METHODS[engine]
    prior_mb = (float(prior["mb"]) if isinstance(prior, dict) and prior.get("method") == method else None)
    if prior_mb is None or grown > prior_mb:
        per[str(architecture)] = {"mb": grown, "method": method}
        data["source"] = ("the engine's own reading at the end of a run, what the driver attributes to this process less "
                          "its allocator's live bytes, less the same reading before the executor "
                          "(core/runtime/runtime_growth.py)")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(p)
    return grown


def kept_aside_mb(growth_mb: Optional[float], rung_mb: float, whole_component_fraction: float) -> float:
    """What a run keeps aside on a card for the runtime's growth during a run, in MB, fixed by the card's FACTS: the
    measured growth (`growth_mb`: the model's record or the vendor's envelope), or, where it is not measured, the part
    of the facts' rung `rung_mb` the whole-component fraction holds back for it. It does not shrink when other
    applications hold the card: the runtime grows by the same bytes on a busy card as on an idle one."""
    return float(growth_mb) if growth_mb is not None else float(rung_mb) * (1.0 - float(whole_component_fraction))


def rung_on_the_free_now_mb(rung_mb: float, free_now_mb: float, kept_mb: float) -> float:
    """The rung a busy card is re-planned on, every rung that computes on it alike: what is free now less what the run
    keeps aside there (`kept_aside_mb`), never above the rung the plan was given. Below zero when what is kept aside
    exceeds what is free: nothing is usable there, and only a plan that computes on the host fits. Taken from the free
    reading alone, a V100-16GB with 284 MB free planned zero3 under the PyTorch engine against 284 MB and ran out of
    memory streaming its first blocks, where the Triton engine, which kept its reserves aside, found no plan on the
    card (2026-12-06)."""
    return min(float(rung_mb), float(free_now_mb) - float(kept_mb))
