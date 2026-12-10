"""The PyTorch branch's part of `nbx run` (`neurobrix.cli.commands.run`): the facts a run reads through torch — its
device peak, its device out-of-memory test, its RNG seed. The command calls them in the PyTorch modes only; the
Triton branch reads its own through its library."""
from __future__ import annotations

from typing import Any, Callable, Optional

import torch

from neurobrix.core.config.loader import get_vendor_config
from neurobrix.pytorch.core.runtime.graph_executor_torch import process_peak_reserved
from neurobrix.core.runtime.replan import UNTYPED_OOM_KEY


def device_peak(sampled_peak) -> Optional[int]:
    """The run's device peak in bytes: CUDA's reserved peak over every card, else the MPS sampler's reading; None
    unread."""
    return (max(process_peak_reserved(d) for d in range(torch.cuda.device_count()))
            if torch.cuda.is_available() else (sampled_peak.stop() if sampled_peak is not None else None))


def device_oom_test(hw_profile) -> Callable[[Any], bool]:
    """Whether an error is a device out-of-memory: torch's OutOfMemoryError, or the untyped message the vendor file of
    one of the profile's accelerators declares (Apple: MPS raises it untyped)."""
    marks = {m for d in (getattr(hw_profile, "devices", None) or []) if not str(d.get_device_string()).startswith("cpu")
             for m in [(get_vendor_config(getattr(d.brand, "value", d.brand), d.architecture).get("memory") or {})
                       .get(UNTYPED_OOM_KEY)] if m}
    return lambda x: isinstance(x, torch.OutOfMemoryError) or any(m in str(x) for m in marks)


def seed_run(seed: int) -> None:
    """Seed torch's RNG for the run: the CPU's, and every CUDA card's where CUDA is available."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def profiled_call(fn: Callable[[], Any], out_path: str | None) -> Any:
    """Refuse --profile-kernels under a PyTorch mode by name (kernel profiling is Triton-only)."""
    raise RuntimeError(
        "ZERO FALLBACK: --profile-kernels is only supported on the Triton engine "
        "(--triton / --triton-sequential), not on a PyTorch mode (--compiled / --sequential)."
    )
