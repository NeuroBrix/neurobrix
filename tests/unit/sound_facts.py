"""The sound facts the containers carry (contract 2.5 `sound_loading`, 2.6 `flow.speech`), for the tests."""
from __future__ import annotations

import numpy as np

SOXR = {"tool": "soxr", "quality": "HQ", "length": "ceil"}
RESAMPY = {"tool": "resampy", "filter": "kaiser_best", "length": "ceil"}


def sinc(length="tool"):
    return {"tool": "torchaudio", "method": "sinc_interp_hann", "lowpass_filter_width": 6, "rolloff": 0.99, "length": length}


def loading(resampler=None, channels="mean", other_formats=None, reader="soundfile", ffmpeg_args=None):
    return {"reader": reader, "ffmpeg_args": ffmpeg_args, "channels": channels, "resampler": resampler,
            "other_formats": other_formats}


_FBANK = {"type": "kaldi_fbank", "sample_rate": 16000, "frame_length": 25.0, "frame_shift": 10.0, "n_fft": 512, "n_mels": 80,
          "preemphasis": 0.97, "fmin": 20.0, "fmax": 0.0, "center_per_bin": True, "window": "povey", "snip_edges": True,
          "remove_dc_offset": True}
_TOKENS = {"type": "whisper_log_mel", "sample_rate": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 128}
_REFERENCE_MEL = {"ref_sample_rate": 24000, "ref_n_fft": 1920, "ref_hop_length": 480, "ref_win_length": 1920, "mel_bins": 80,
                  "ref_fmin": 0, "ref_fmax": 8000, "up_rate": 2}

#: `flow.speech` of a speech-token TTS, its reference voice's part (its speech LM hears the voice too)
TTS_VOICE = {
    "sound_loading": loading(SOXR, other_formats="ffmpeg"),
    "reference_resamplers": {"voice_encoder": SOXR, "speaker_encoder": sinc()},
    "reference_pcm16": False, "reference_fit": "cut_tokens", "t3_reference_max_seconds": 6, "s3gen_reference_max_seconds": 10,
    "vocoder": _REFERENCE_MEL, "speaker_encoder_dsp": _FBANK,
    "speech_tokenizer_dsp": {**_TOKENS, "t3_cond_prompt_len": 150},
    "voice_encoder_dsp": {"type": "ve_linear_mel", "sample_rate": 16000, "n_fft": 400, "win_length": 400, "hop_length": 160,
                          "n_mels": 40, "fmin": 0, "fmax": 8000, "partial_frames": 160, "partial_hop_frames": 77,
                          "min_coverage": 0.8, "trim_top_db": 20},
    "components": {"speaker_encoder": "spk", "speech_tokenizer": "tok"},
}
#: `flow.speech` of a model that sees, hears and speaks, its reference voice's part
OMNI_VOICE = {
    "reference_resamplers": {"reference_mel": sinc()}, "reference_pcm16": True, "reference_fit": "fit_mel",
    "vocoder": _REFERENCE_MEL, "speaker_encoder_dsp": _FBANK,
    "speech_tokenizer_dsp": {**_TOKENS, "window_frames": 3000, "stride_frames": 2600, "drop_tokens": 50},
    "components": {"speaker_encoder": "spk", "speech_tokenizer": "tok"},
}

#: `flow.speech` of a talker conditioned on the whole question, its reference voice's part: the sound engine hears its
#: fingerprint alone
WHOLE_PROMPT_VOICE = {
    "condition_type": "prompt_embeds_plus_hidden", "sound_loading": loading(sinc()), "reference_min_sample_rate": 16000,
    "flow_prompt": "declared_voices_only", "speaker_encoder_dsp": _FBANK, "speech_tokenizer_dsp": {**_TOKENS, "max_seconds": 30},
    "vocoder": {"mel_bins": 80, "inference_cfg_rate": 0.7, "n_timesteps": 2, "t_scheduler": "cosine", "finalize": True,
                "pre_lookahead_len": 3, "up_rate": 1, "sample_rate": 24000},
    "components": {"speaker_encoder": "spk", "speech_tokenizer": "tok"},
}


def voice_sound(rate, seconds):
    """A deterministic voice-like sound: half a second of silence, a rising tone whose loudness beats, silence."""
    t = np.arange(int(seconds * rate)) / rate
    wave = (0.35 + 0.25 * np.sin(2 * np.pi * 3 * t)) * np.sin(2 * np.pi * (150 * t + 90 * t * t)) + 0.05 * np.sin(2 * np.pi * 3100 * t)
    wave[: rate // 2] = 0.0
    wave[-rate // 2:] = 0.0
    return wave.astype(np.float32)
