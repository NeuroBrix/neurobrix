"""Flow steps the compiled and the Triton handlers ran alike, body for body — written once (Hocine Benkelaya 2026-10-29 22:39).

One mixin per flow (VLM, audio, RNN-T, static graph), inherited by both of its handlers. Torch-free at import (the
Triton branch inherits them: R33); the tensors they touch are each branch's own.
"""
from __future__ import annotations
import logging
from typing import Dict, List


class AudioSteps:
    """The steps the compiled `AudioEngine` and the Triton `TritonAudioEngine` ran alike (pytorch/core/flow/audio.py, triton/flow/audio.py)."""

    def _preprocess_input(self, input_config: Dict, direction: str, stages: List) -> None:
        """Preprocess input based on modality and preprocessing type."""
        modality = input_config.get("modality", "audio" if direction == "stt" else "text")

        if modality == "audio":
            self._preprocess_audio_input(input_config, stages)
        elif modality == "text":
            self._preprocess_text_input(input_config)

    def _postprocess_output(self, output_config: Dict, direction: str) -> None:
        """Postprocess output based on modality."""
        modality = output_config.get("modality", "text" if direction == "stt" else "audio")

        if modality == "text":
            self._postprocess_text_output(output_config)
        elif modality == "audio":
            self._postprocess_audio_output(output_config)

    def _postprocess_text_output(self, output_config: Dict) -> None:
        """Decode generated token IDs to text (STT)."""
        generated_ids = self.ctx.variable_resolver.resolved.get("global.generated_token_ids")
        if generated_ids is None:
            return

        tokenizer = self.ctx.modules.get("tokenizer")
        if tokenizer is not None:
            from neurobrix.triton.core.module.audio.output_processor import AudioOutputProcessor
            text = AudioOutputProcessor.decode_tokens(generated_ids, tokenizer)
        else:
            text = str(generated_ids)

        variable = output_config.get("variable", "global.transcription")
        self.ctx.variable_resolver.resolved[variable] = text
        self.ctx.variable_resolver.resolved["global.transcription"] = text
        logging.getLogger(__name__).debug(f"   [Output] Transcription: {text[:100]}{'...' if len(text) > 100 else ''}")


def is_nbx_value(val) -> bool:
    """True when `val` is an `nbxtensor.Tensor` (delegates to the Triton branch's single predicate)."""
    from neurobrix.triton.core.runtime.resolution.list_batched_denoiser import is_nbx_tensor
    return is_nbx_tensor(val)


def float32_host(value):
    """`value` as a numpy array: an NBXTensor cast to float32 then read with `numpy()`, a numpy array
    as it is, or anything else via `np.array`."""
    import numpy as np
    from nbxtensor import Tensor
    if isinstance(value, Tensor):
        return value.to("float32").numpy()
    if isinstance(value, np.ndarray):
        return value
    return np.array(value)
