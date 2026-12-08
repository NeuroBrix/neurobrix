"""
DualAR Engine — Fish-Speech/OpenAudio DualAR Flow

Handles DualAR architecture: backbone generates semantic tokens from
3D input [B, N+1, T], then embeds tokens for codec decoder → waveform.

ZERO SEMANTIC: No knowledge of "Fish-Speech" or "OpenAudio".
ZERO HARDCODE: All parameters from NBX container.
"""

# The rule and its history live in core.runtime_values.
import logging
log = logging.getLogger(__name__)


# Shared default sampler seed (R27/R28) — MUST equal the triton dual_ar literal
# (triton/flow/dual_ar.py:_DUALAR_SEED) so the two separate code paths draw
# identical randoms when --seed is not passed.
DUALAR_SEED = 1234


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.flow.dual_ar; the Triton branch's own is neurobrix.triton.flow.dual_ar),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
