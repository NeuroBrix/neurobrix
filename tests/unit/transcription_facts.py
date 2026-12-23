"""A transcriber small enough to write by hand: its ids, the defaults its container declares (contract 2.7.3 to
2.7.5), its tokenizer, and a decoder that says what each attempt is told to."""
import numpy as np

from tests.unit.tokenizer_facts import facts

EOS, SOT, EN, FR, TRANSLATE, TRANSCRIBE, PREVIOUS, SILENCE, NO_STAMPS, STAMP = 50, 51, 52, 53, 54, 55, 56, 57, 58, 59
VOCAB = STAMP + 1501
FRAMES, ENCODED = 3000, 1500


def declared(drop=None, transcription=(), **over):
    """runtime/defaults.json of the model; `drop` leaves one of its keys, or of its `transcription` block, out."""
    block = {"retry_temperatures": [0.2, 0.4, 0.6, 0.8, 1.0], "compression_ratio_threshold": 2.4,
             "logprob_threshold": -1.0, "no_speech_threshold": 0.6, "no_speech_token_id": SILENCE,
             "condition_on_previous_text": True, "previous_text_token_id": PREVIOUS, "previous_text_max_tokens": 223,
             "previous_text_max_temperature": 0.5, **dict(transcription)}
    out = {"temperature": 0.0, "max_tokens": 224, "repetition_penalty": 1.0, "decoder_start_token_id": SOT,
           "no_timestamps_token_id": NO_STAMPS, "forced_decoder_ids": [[1, EN], [2, TRANSCRIBE], [3, NO_STAMPS]],
           "suppress_tokens": [3, SOT, TRANSLATE, TRANSCRIBE, PREVIOUS, SILENCE], "begin_suppress_tokens": [40, EOS],
           "max_initial_timestamp_index": 50, "language_tokens": {"en": EN, "fr": FR},
           "task_tokens": {"transcribe": TRANSCRIBE, "translate": TRANSLATE},
           "generation": {"search": {"beam_size": 5, "best_of": 5, "patience": None, "length_penalty": None}},
           "transcription": block, **over}
    block.pop(drop, None)
    out.pop(drop, None)
    return out


class Words:
    """Token n is the letter n of the alphabet, 40 the space; the ids from the end marker on have no text."""
    facts = facts(eos_token_id=EOS, model_max_length=448)

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return [40 if c == " " else ord(c) - 97 for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(" " if i == 40 else chr(97 + i % 26) for i in ids if i < EOS)


def sound(content, seed=0):
    """A recording of `content` mel frames and its window of silence, as `mel_dsp.whisper_sound` gives it."""
    mel = np.random.default_rng(seed).standard_normal((4, content + FRAMES)).astype(np.float32)
    return {"mel": mel, "content": content, "frames": FRAMES, "hop_length": 160, "sample_rate": 16000}


def row(token, sure=30.0, silence=0.0):
    """Logits that say `token`, `sure` above the rest, and that nobody speaks `silence` above the rest."""
    out = np.zeros(VOCAB, dtype=np.float32)
    out[token], out[SILENCE] = sure, max(silence, out[SILENCE])
    return out
