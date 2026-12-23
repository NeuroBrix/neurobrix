"""torchaudio's own sound tools, which some creators call: its rate change and Kaldi's filterbank. The Triton branch has
the same two functions of its own (`neurobrix.triton.sound_tools`)."""
import importlib

import numpy as np
import torch


def _torchaudio(part: str):
    try:
        return importlib.import_module(f"torchaudio.{part}")
    except ImportError as exc:
        raise RuntimeError("ZERO FALLBACK: this model's creator prepares its sound with 'torchaudio', and that package "
                           "is not here: run `neurobrix setup --branch pytorch`, which installs it beside torch.") from exc


def sinc_resample(wave: np.ndarray, source: int, target: int, *, lowpass_filter_width: int, rolloff: float,
                  method: str) -> np.ndarray:
    """`wave` [time] in float32, sampled at `source`, at `target` samples per second, on the host."""
    return _torchaudio("functional").resample(torch.from_numpy(np.ascontiguousarray(wave, np.float32)), source, target,
        lowpass_filter_width=lowpass_filter_width, rolloff=rolloff, resampling_method=method).numpy()


def kaldi_fbank(wave: np.ndarray, *, sample_rate: int, mel_bins: int, frame_length_ms: float, frame_shift_ms: float,
                low_freq: float, high_freq: float, preemphasis: float, window: str, snip_edges: bool,
                remove_dc_offset: bool) -> np.ndarray:
    """Kaldi's log mel filterbank of `wave` [time]: [frames, mel_bins] in float32, on the host."""
    return _torchaudio("compliance.kaldi").fbank(torch.from_numpy(np.ascontiguousarray(wave, np.float32))[None], num_mel_bins=mel_bins,
                       sample_frequency=float(sample_rate), frame_length=frame_length_ms, frame_shift=frame_shift_ms,
                       low_freq=low_freq, high_freq=high_freq, preemphasis_coefficient=preemphasis, window_type=window,
                       snip_edges=snip_edges, remove_dc_offset=remove_dc_offset).numpy()
