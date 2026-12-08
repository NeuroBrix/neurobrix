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
stdlib, and the Triton allocator only inside the Triton reading (`untracked_mb`): no external tensor library (R33), and a PyTorch run,
which records its own reading (`COMPILED_MPS_METHOD`), imports no nbxtensor here (R34).
"""
from __future__ import annotations
from typing import Dict, Optional


def untracked_mb(devices) -> Optional[Dict[int, float]]:
    """{device index: MB the driver attributes to THIS process that the Triton allocator does not hold} for `devices`;
    None when the backend gives no per-process accounting — the growth is then not measured (said by `record`), never
    read from the card's free/total, which counts every other process."""
    from nbxtensor import device as _nbx_device, memory as _nbx_memory
    process_device_bytes = _nbx_device.process_memory().process_device_bytes
    out = {}
    for d in devices:
        _nbx_device.mem_info(d)        # the context exists before it is read (the before-reading held it in v2 as well)
        held = process_device_bytes(int(d))
        if held is None:
            return None
        out[int(d)] = (int(held) - _nbx_memory.bytes_in_use(int(d))) / (1024 * 1024)
    return out
