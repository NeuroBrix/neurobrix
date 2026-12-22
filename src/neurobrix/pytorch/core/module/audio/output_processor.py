"""
Universal audio output processing.

Handles both STT (tokens → text) and TTS (waveform tensor → .wav file).
SNAC audio tokens are decoded by the codec built into the container (`codec.decoder`), never here.

ZERO HARDCODE: sample_rate and bit_depth from topology/defaults.
"""
from __future__ import annotations
from typing import TYPE_CHECKING, Any, List
if TYPE_CHECKING:
    import torch



class AudioOutputProcessor:
    """Audio output processing for STT and TTS models."""

    @staticmethod
    def decode_tokens(token_ids: List[int], tokenizer: Any) -> str:
        """Decode token IDs to text string (STT)."""
        if hasattr(tokenizer, "decode"):
            text = tokenizer.decode(token_ids, skip_special_tokens=True)
            # Timestamp tokens (<|d.dd|>) are NOT special by the
            # vendor's own tokenizer data ("special": false), so
            # skip_special_tokens leaves them; the vendor's decode
            # drops them by form. Long-form decoding (2026-09-02)
            # surfaces them in every window. Only the timestamp
            # form is stripped - any other marker stays visible.
            import re
            text = re.sub(r"<\|\d+\.\d+\|>", "", text)
            return text
        return str(token_ids)

    @staticmethod
    def save_waveform(
        waveform: "torch.Tensor",
        output_path: str,
        sample_rate: int,
    ) -> str:
        """Save waveform tensor as .wav file (TTS) at `sample_rate`, the container's output rate."""
        import numpy as np
        import soundfile as sf
        import torch

        # a torch tensor → its float32 values on the host; an array as is.
        if isinstance(waveform, torch.Tensor):
            audio_np = waveform.detach().cpu().float().numpy()
        else:
            audio_np = np.asarray(waveform, dtype=np.float32)

        while audio_np.ndim > 1 and audio_np.shape[0] == 1:
            audio_np = audio_np.squeeze(0)

        max_val = abs(audio_np).max()
        if max_val > 1.0:
            audio_np = audio_np / max_val

        sf.write(output_path, audio_np, sample_rate, subtype="PCM_16")
        return output_path
