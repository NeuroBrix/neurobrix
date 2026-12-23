"""Zero-torch audio front-end for the triton path.

NBXTensor / ctx glue around the shared vendor-free numpy DSP. The pure-numpy
mel / waveform extractors live in `core/module/audio/mel_dsp.py` (single source
of truth, R34 - no torch, no torchaudio, no librosa, no transformers) and are
re-exported here so the triton flow handlers keep importing them from
audio_frontend. This module keeps only the NBXTensor binding + ctx wiring so the
triton compute path imports NO torch. R33: numpy is CPU glue, never torch.

Validated bit-close to the original vendor extractors (whisper mel maxdiff
~1.7e-5, conformer ~1.3e-5; filterbank ~5e-6 - fp32-level), then proven by STT.
Front ends: whisper_mel (Whisper/Voxtral), nemo_mel (Canary), conformer_mel
(Granite), raw_waveform, as the container's preprocessor_config `type` names them.

Two totally separate front-ends (R30/two-modes): the PyTorch flows call
core/flow/audio_utils.preprocess_audio_input (torch boundary wrap); the triton
flows call preprocess_audio_input_np here (numpy → NBXTensor). Both now share the
same DSP core (mel_dsp.py).
"""
from typing import Dict, List, Optional

import numpy as np

from nbxtensor import Tensor

# Shared vendor-free DSP - single source of truth (compiled + triton).
from neurobrix.core.module.audio.mel_dsp import (
    front_end_for,
    extract_features_np,
    fixed_window_mels,
    frozen_dim_padding,
    time_extent,
)
from neurobrix.triton.core.flow.audio_utils import postprocess_text_output as postprocess_text_output_np   # noqa: F401 - the text flows import it from here
from neurobrix.core.flow.audio_utils import get_component_input_shape, model_config_path
from neurobrix.core.flow.conversation import sounds_of
import logging
from nbxtensor import device as _nbx_device
_log = logging.getLogger(__name__)


def fit_features(feats: np.ndarray, input_shape, preprocessing: str) -> np.ndarray:
    """Features zero-padded on the time axis where the first stage's graph freezes it (mirror of the
    torch path, `frozen_dim_padding`: a symbolic dim keeps the input's length, a longer input than a
    frozen dim or a feature axis that differs from the graph's is refused) - the extent the encoder then
    runs at, which the derived census binds from."""
    pads = frozen_dim_padding(feats.shape, input_shape, preprocessing)
    if pads:
        feats = np.pad(feats, [(0, p) for p in pads])
    return np.ascontiguousarray(feats.astype(np.float32))


def preprocess_audio_input_np(ctx, audio_config: Dict, stages: List[Dict], sound: Optional[str] = None) -> None:
    """Load the `sound` (None: the request's one, `--audio`) + extract features in numpy, bind as NBXTensor (no torch)."""
    input_config = audio_config.get("input", {})
    audio_path = sound or ctx.variable_resolver.resolved.get("global.audio_path")
    if audio_path is None:
        raise RuntimeError("ZERO FALLBACK: Audio model requires global.audio_path "
                           "(use --audio <path>).")
    variable = input_config.get("variable", "global.input_features")

    first_comp = stages[0]["component"] if stages else None
    input_shape = get_component_input_shape(ctx, first_comp)
    front = front_end_for(model_config_path(ctx.nbx_path_str), sounds_of(ctx.variable_resolver.resolved))
    preprocessing = front["type"]

    _log.debug(f"   [Audio·np] Loading: {audio_path}")

    def _fit(feats):
        return fit_features(feats, input_shape, preprocessing)

    import os as _os_sw
    feats = valid = None
    _flow_type = ctx.pkg.topology.get("flow", {}).get("type")
    # Audio-LLM long-form (D-AUDIOLLM-LONGFORM) - R33 mirror of the compiled
    # `preprocess_audio_input`: the recording's fixed 30 s windows (numpy)
    # go on ctx._audio_windows as NBXTensors; window 0 is the classic input.
    ctx._audio_windows = None
    if (preprocessing == "whisper_mel"
            and _flow_type == "audio_llm"
            and _os_sw.environ.get("NBX_DISABLE_STT_CHUNKING") != "1"):
        _wins = fixed_window_mels(str(audio_path), front)
        if _wins is not None:
            _nbx_device.select(getattr(ctx, "primary_device", "cuda:0"))
            ctx._audio_windows = [Tensor.from_numpy(_fit(w[None])) for w in _wins]
            feats = _fit(_wins[0][None])
    if feats is None:
        feats, valid = extract_features_np(front, str(audio_path), input_shape)
        feats = _fit(feats)
    _log.debug("%s", f"   [Audio·np] Features: {tuple(feats.shape)} ({preprocessing})"
                     + (f" (long-form: {len(ctx._audio_windows)} fixed windows)" if getattr(ctx, "_audio_windows", None) else ""))

    # Place the feature tensor on the encoder's device (Tensor.from_numpy uses
    # the CURRENT DeviceAllocator device - without this it lands on cuda:0 while a
    # multi-GPU-placed encoder may be on another device → "cpu tensor" at conv).
    _nbx_device.select(getattr(ctx, "primary_device", "cuda:0"))
    nbx = Tensor.from_numpy(feats)
    ctx.variable_resolver.resolved[variable] = nbx
    short = variable.split(".")[-1] if "." in variable else variable
    ctx.variable_resolver.resolved[short] = nbx

    frames = time_extent(feats.shape, preprocessing) if valid is None else valid
    length = Tensor.from_numpy(np.array([frames], dtype=np.int64))
    for k in ["global.audio_signal_length", "audio_signal_length", "global.length", "length"]:
        ctx.variable_resolver.resolved[k] = length
