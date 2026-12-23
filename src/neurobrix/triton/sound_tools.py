"""torchaudio's sound tools, which some creators call, by the tensor library's own functions of the same result: its rate
change and Kaldi's filterbank. The PyTorch branch has the same two functions of its own (`neurobrix.pytorch.sound_tools`)."""
import numpy as np
from nbxtensor import Tensor, audio


def _held(wave: np.ndarray) -> Tensor:
    return Tensor.from_numpy(np.ascontiguousarray(wave, np.float32), device="cpu")


def sinc_resample(wave: np.ndarray, source: int, target: int, *, lowpass_filter_width: int, rolloff: float,
                  method: str) -> np.ndarray:
    """`wave` [time] in float32, sampled at `source`, at `target` samples per second, on the host."""
    return audio.resample(_held(wave), source, target, lowpass_filter_width=lowpass_filter_width, rolloff=rolloff,
                          method=method).numpy()


def kaldi_fbank(wave: np.ndarray, *, sample_rate: int, mel_bins: int, frame_length_ms: float, frame_shift_ms: float,
                low_freq: float, high_freq: float, preemphasis: float, window: str, snip_edges: bool,
                remove_dc_offset: bool) -> np.ndarray:
    """Kaldi's log mel filterbank of `wave` [time]: [frames, mel_bins] in float32, on the host."""
    return audio.kaldi_fbank(_held(wave), sample_rate=sample_rate, mel_bins=mel_bins, frame_length_ms=frame_length_ms,
                             frame_shift_ms=frame_shift_ms, low_freq=low_freq, high_freq=high_freq,
                             preemphasis=preemphasis, window=window, snip_edges=snip_edges,
                             remove_dc_offset=remove_dc_offset).numpy()
