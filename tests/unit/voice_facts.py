"""A container that speaks a script in the voice of each speaker (a next-token diffusion), for tests that read or plan it."""
from __future__ import annotations

import json
import struct
import wave

import numpy as np

from tests.unit.sound_facts import SOXR

RATE, EACH = 24000, 4                         # samples per second, samples a row of the prompt stands for
START, END, ROW = 900, 901, 902
#: the sounds the container holds: ten samples, then three
HELD = {"en-Ana_woman": [8192, -8192] * 5, "en-Bob_man": [16384, 0, -16384]}
DEFAULTS = {"speech_start_id": START, "speech_end_id": END, "speech_diffusion_id": ROW, "voice": "en-Ana_woman",
            "voices": list(HELD), "text_replacements": [["\u2019", "'"]], "tts_system_prompt": " system words\n",
            "tts_voice_header": " Voice input:\n", "tts_voice_line": " Speaker {speaker}:{voice}\n",
            "tts_text_header": " Text input:\n", "tts_speaker_line": " Speaker {speaker}: {text}\n",
            "tts_speech_header": " Speech output:\n"}
PROCESSOR = {"type": "raw_waveform", "sample_rate": RATE, "speech_tok_compress_ratio": EACH, "db_normalize": True,
             "target_dB_FS": -25, "db_normalize_eps": 1e-06,
             "sound_loading": {"reader": "soundfile", "ffmpeg_args": None, "channels": "mean", "resampler": SOXR,
                               "other_formats": None}}


class Words:
    """A tokenizer of one id a piece: the piece itself, a beginning first when the special tokens are asked for."""

    def encode(self, text, add_special_tokens=False, padding=False):
        self.pieces = [*getattr(self, "pieces", []), text]
        return ([0] if add_special_tokens else []) + [len(self.pieces)]


def speaking(root, *, processor=None, defaults=None, held=None):
    """Writes the members at `root`: the defaults, the front end of a voice, the sounds held."""
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    (root / "modules" / "processor").mkdir(parents=True, exist_ok=True)
    (root / "runtime" / "defaults.json").write_text(json.dumps({**DEFAULTS, **(defaults or {})}))
    (root / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({**PROCESSOR, **(processor or {})}))
    header, data = {}, b""
    for name, samples in (held or HELD).items():
        raw = np.asarray(samples, "<i2").tobytes()
        header[f"voices.{name}.sound"] = {"dtype": "I16", "shape": [len(samples)], "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    said = json.dumps(header).encode()
    (root / "runtime" / "speech_constants.safetensors").write_bytes(struct.pack("<Q", len(said)) + said + data)
    return root


def write_wave(path, samples, rate=RATE):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", None))
        f.writeframes(np.asarray(samples, "<i2").tobytes())
