"""
Universal audio output processing.

Handles both STT (tokens → text) and TTS (waveform tensor → .wav file). The Triton branch's copy: it reads the
library's tensors; a codec that runs on torch (the vendor SNAC package) is the PyTorch branch's alone - on this branch
a container decodes its audio tokens with the codec built into it (`codec.decoder`).

ZERO HARDCODE: sample_rate and bit_depth from topology/defaults.
"""
from __future__ import annotations
from typing import Any, List

import nbxtensor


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
        waveform: "nbxtensor.Tensor",
        output_path: str,
        sample_rate: int,
    ) -> str:
        """Save waveform tensor as .wav file (TTS) at `sample_rate`, the container's output rate."""
        import numpy as np
        import soundfile as sf
        from neurobrix.core.runtime.tensor_compat import is_nbx_tensor, is_torch_tensor

        # A library tensor through its numpy() boundary method; an array as is.
        if is_torch_tensor(waveform):
            raise TypeError("ZERO FALLBACK: a torch waveform reached the Triton branch's audio output")
        if is_nbx_tensor(waveform):
            from nbxtensor import DType
            audio_np = (waveform.to(DType.float32) if waveform.nbx_dtype != DType.float32 else waveform).numpy()
        else:
            audio_np = np.asarray(waveform, dtype=np.float32)

        while audio_np.ndim > 1 and audio_np.shape[0] == 1:
            audio_np = audio_np.squeeze(0)

        max_val = abs(audio_np).max()
        if max_val > 1.0:
            audio_np = audio_np / max_val

        sf.write(output_path, audio_np, sample_rate, subtype="PCM_16")
        return output_path
