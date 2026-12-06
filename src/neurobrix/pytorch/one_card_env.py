"""The environment of a child process that sees ONE card, for the PyTorch branch (red line R34: a PyTorch run never
reaches nbxtensor). The PyTorch Prism reads a card's runtime facts in such a child (`prism/facts_probe.
card_facts_in_a_child`), so that no process opens a context on a card the launch's plan may not name.

The runtime that hides cards is the one torch was built for (`torch.version`: ROCm's HIP, NVIDIA's CUDA, Intel's Level
Zero), and each reads its own variables (`VISIBLE_ENV`, outermost first): CUDA's `CUDA_VISIBLE_DEVICES`; ROCm's
`ROCR_VISIBLE_DEVICES`, which filters what `HIP_VISIBLE_DEVICES` or else `CUDA_VISIBLE_DEVICES` then index (only the
first of those two that is set and not empty is read: rocm.docs.amd.com, "GPU isolation techniques"); Level Zero's
`ZE_AFFINITY_MASK`. The innermost variable the runtime reads is narrowed to its own entry for the card (the outer ones
kept: the inner indexes into them); none read, the innermost is set to the card. The child then knows the card as its
device 0. A build of no such runtime, or a card this process does not see, is refused by name: never a child shown
every card. The Triton twin reads the same rule from its library (`nbxtensor.backend.install_help.one_device_env`), held
equal to this one by tests/unit/prism/test_the_one_card_child_env_is_the_library_s_rule.py.
"""
from __future__ import annotations

import os
from typing import Dict, Mapping, Optional, Tuple

#: {runtime: (its visibility variables outermost first, the ones it reads as alternatives in their order of precedence)}
VISIBLE_ENV: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "cuda": (("CUDA_VISIBLE_DEVICES",), ()),
    "hip": (("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
            ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")),
    "xpu": (("ZE_AFFINITY_MASK",), ()),
}


def torch_runtime() -> str:
    """The device runtime torch was built for, from its build (`torch.version`), never from a device: "hip" for a ROCm
    build, "cuda" for a CUDA one, "xpu" for an Intel one; refused by name for a build of none."""
    import torch
    if getattr(torch.version, "hip", None):
        return "hip"
    if getattr(torch.version, "cuda", None):
        return "cuda"
    if getattr(torch.version, "xpu", None):
        return "xpu"
    raise RuntimeError(f"ZERO FALLBACK: torch {torch.__version__} is built for no runtime that hides cards (CUDA, "
                       f"ROCm, Level Zero): a child cannot be shown one card alone")


def one_device_env(device: int, environ: Optional[Mapping[str, str]] = None, runtime: Optional[str] = None) -> dict:
    """The environment of a child that sees ONE card: this process's `device` (an index in what THIS process sees),
    through the variables `runtime` (torch's, `torch_runtime`, when not named) reads to hide cards (module docstring).
    A runtime with no such variable, or a `device` this process does not see, is refused by name."""
    runtime = torch_runtime() if runtime is None else runtime
    if runtime not in VISIBLE_ENV:
        raise RuntimeError(f"ZERO FALLBACK: the {runtime} runtime names no variable that hides devices: a child cannot "
                           f"be shown device {device} alone")
    env = dict(os.environ if environ is None else environ)
    names, either = VISIBLE_ENV[runtime]
    chosen = next((n for n in either if env.get(n)), None)
    read = [n for n in names if (n == chosen if n in either else env.get(n) is not None)]
    if not read:
        env[names[-1]] = str(int(device))
        return env
    inner = read[-1]
    listed = [x.strip() for x in env[inner].split(",") if x.strip()]
    if not 0 <= int(device) < len(listed):
        raise RuntimeError(f"ZERO FALLBACK: device {device} is not among the {len(listed)} this process sees "
                           f"({inner}={env[inner]!r})")
    env[inner] = listed[int(device)]
    return env
