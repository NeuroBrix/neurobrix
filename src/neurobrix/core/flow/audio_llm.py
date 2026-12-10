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
