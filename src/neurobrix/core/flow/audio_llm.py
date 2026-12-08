"""
AudioLLMEngine — Audio-Conditioned LLM Flow

Handles models where audio is encoded, projected, and fed as embeddings
to an autoregressive LLM decoder: Voxtral, Granite Speech, Canary-Qwen.

Pattern: encoder(audio) → projector → LLM(inputs_embeds) → text

ZERO SEMANTIC: No knowledge of specific models.
ZERO HARDCODE: All parameters from NBX container.
"""

import logging
log = logging.getLogger(__name__)


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.flow.audio_llm; the Triton branch's own is neurobrix.triton.flow.audio_llm),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
