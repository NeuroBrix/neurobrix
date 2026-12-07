"""
NeuroBrix Runtime Executor

coordinator ONLY: This file coordinates execution flow.
Flow logic is delegated to flow handlers in core/runtime/flow/.

ZERO SEMANTIC: Executes flow defined in topology.json mechanically.
ZERO HARDCODE: All bindings come from topology.json connections.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # R33: the ATen branch imports it; shared code only annotates
    import torch
import gc
import logging


logger = logging.getLogger(__name__)
from neurobrix.core.config import get_device_prefix

# Import modular components
from neurobrix.core.flow import get_flow_handler




#: what a run without consent to a slow plan is told when a plan ran out of device memory and Prism has no other on the
#: card it judges to fit: the consent lets it descend below that plan, down to the CPU (`Replan.consented`)
DESCENT_NEEDS_CONSENT = "; consent to a slow plan (--accept-slow) lets the run descend to a slower one, down to the CPU"


# SEP-b scaffold: the names of this file bound to a library live in its branch copies (neurobrix.pytorch.core.runtime.executor, neurobrix.triton.core.runtime.executor),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__)
