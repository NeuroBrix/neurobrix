"""
DualAR Engine - Fish-Speech/OpenAudio DualAR Flow

Handles DualAR architecture: backbone generates semantic tokens from
3D input [B, N+1, T], then embeds tokens for codec decoder → waveform.

ZERO SEMANTIC: No knowledge of "Fish-Speech" or "OpenAudio".
ZERO HARDCODE: All parameters from NBX container.
"""

# The rule and its history live in core.runtime_values.
import logging
log = logging.getLogger(__name__)
