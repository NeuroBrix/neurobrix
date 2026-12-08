"""
EncoderDecoderEngine — Encoder-Decoder with Cross-Attention Flow

Handles models like Whisper: encoder processes input features,
decoder generates tokens autoregressively with cross-attention
from encoder output.

ZERO SEMANTIC: No knowledge of "Whisper" or "speech".
ZERO HARDCODE: All parameters from NBX container.
"""

import logging
log = logging.getLogger(__name__)


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.flow.encoder_decoder; the Triton branch's own is neurobrix.triton.flow.encoder_decoder),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
