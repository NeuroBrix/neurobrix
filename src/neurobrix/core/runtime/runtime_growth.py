"""What an engine's runtime grows to on a card during a model's run, outside every allocator - a measured fact per model.

The runtime holds device memory no allocator counts: its context, read when a plan starts, and what it adds while the run
loads the kernels it needs (their modules and the local memory the driver reserves for them). That second part depends
on the kernels the model's graph runs - 67 MB for HAT-L x4, 911 MB for Wan2.2-I2V-A14B on the rack's V100-SXM2
(2026-10-28, NBX_LIVE_WATERMARK_TRACE) - and a plan cut to the card less the context alone runs out of memory by it.

So the engine measures it on every run it can (on a discrete accelerator, what the driver attributes to the process less
what the engine's own allocator holds, at the run's end less the same reading before the executor exists) and records the largest seen, per
architecture, in the engine store beside the calibration records, in the part of the branch that measured it
(`calibration.store_dir`: the other branch never reads it). Prism reads it for the model it plans
(`PrismSolver._runtime_growth`); a model never measured is planned against the vendor file's measured envelope.

A record carries the method that measured it (`METHOD`), and only a record of this method is read: a figure written by
another measuring code, or by none, is not this measurement. Measured 2026-10-29: the store held 0.0 MB for 35 of its
48 models - written by the no-card census shadow (the coverage check), whose allocator answers no device - and 202 MB
for Wan2.2-I2V-A14B, written by a branch's different reading; this code measures 872 MB there (the envelope: 911). Its
16 GB plan, cut to 202 MB, ran out of memory at an attention. A census shadow records nothing.
stdlib: each branch reads its own allocator in its own copy (`untracked_mb`, `{pytorch,triton}/core/runtime/runtime_growth`),
so no torch here (R33) and no nbxtensor in a PyTorch run (R34).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional
import logging
_log = logging.getLogger(__name__)


def path(model: str, engine: str) -> Path:
    """`model`'s record in the part of the store of the branch `engine` runs (`calibration.store_dir`)."""
    from neurobrix import branch_door
    from neurobrix.core.dtype.calibration import store_dir
    return store_dir(model, branch_door.side_of(engine)) / "runtime_growth.json"


#: the measuring method a record states, and the only one `load` reads. v3 (2026-11-02): what the driver attributes to
#: THIS process (`nbxtensor.device.process_memory()`), less the allocator's live bytes - the card's free/total counted every
#: other process as ours (Allegro-TI2V read 7 430 MB with a second run on its card, 654 MB alone; the maintainer 09:50).
#: A v2 record (the card's reading) is no longer read: re-measured at the next run.
METHOD = "triton-process-held-less-allocator-live, run end less before the executor, on real devices (v3, 2026-11-02)"
#: the compiled engine on MPS: driver peak less live peak (`max(driver) - max(live)`), never counting freed pool buffers
#: between components as overhead concurrent with the live peak (`SampledDevicePeak.peak_excess`)
COMPILED_MPS_METHOD = "mps-driver-peak-less-live-peak, peak excess over the run less before the executor (v2, 2026-12-17)"
#: the compiled engine on a discrete card: what the driver attributes to this process less what torch has reserved
COMPILED_PROCESS_METHOD = ("torch-process-held-less-reserved, run end less before the executor, on real devices "
                           "(v1, 2026-12-24)")
METHODS = {"triton": METHOD, "compiled": COMPILED_MPS_METHOD}
#: the methods whose record an engine reads: one per kind of device it runs on (an architecture is of one kind)
READ_METHODS = {"triton": (METHOD,), "compiled": (COMPILED_MPS_METHOD, COMPILED_PROCESS_METHOD)}


def load(model: Optional[str], engine: str, architecture: str) -> Optional[float]:
    """The recorded growth in MB of `model` under `engine` on `architecture`, or None (never measured)."""
    if not model:
        return None
    p = path(model, engine)
    if not p.is_file():
        return None
    value = (json.loads(p.read_text(encoding="utf-8")) or {}).get(str(architecture))
    if not isinstance(value, dict) or value.get("method") not in READ_METHODS.get(engine, ()):
        return None              # another method's figure, or one that states none: not this measurement
    return float(value["mb"])


def record(model: Optional[str], engine: str, architecture: str, before: Dict[int, float],
           after: Dict[int, float], method: Optional[str] = None) -> Optional[float]:
    """Writes max(recorded by this method, the largest growth of any device this run) and returns the run's growth in
    MB; `method`: the one that measured it, `METHODS[engine]` unless given. Under the census shadow nothing is measured and nothing is written: its devices are no device. Nor during a
    calibration, whose reference path no run takes: written by its small request, a first figure would replace the
    envelope the large one is planned against."""
    from neurobrix.core.dtype.calibration import calibrating
    if calibrating():
        return None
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
    p = path(model, engine)
    data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    prior = data.get(str(architecture))
    method = method or METHODS[engine]
    prior_mb = (float(prior["mb"]) if isinstance(prior, dict) and prior.get("method") == method else None)
    if prior_mb is None or grown > prior_mb:
        data[str(architecture)] = {"mb": grown, "method": method}
        data["source"] = ("the engine's own reading at the end of a run, what the driver attributes to this process less "
                          "its allocator's live bytes, less the same reading before the executor "
                          "(core/runtime/runtime_growth.py)")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(p)
    return grown
