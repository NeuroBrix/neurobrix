"""The speech contract of a talker conditioned on the whole question (contract 2.6 `flow.speech`, `condition_type`
"prompt_embeds_plus_hidden"), for the tests: the text facts as a container carries them, the token ids small."""
from __future__ import annotations

import json

import numpy as np

from tests.unit.sound_facts import WHOLE_PROMPT_VOICE

SENTENCES = {"rule": "count_then_punctuation", "first_min": 12, "next_min": 8, "max_length": 50, "tail_min_length": 5}
#: the creator's eleven groups, in order
POSTPROCESS = [
    [["\u2026", "\u3002"], ["!", "\uff01"], ["\\?", "\uff1f"], [";", "\uff1b"], [":", "\uff1a"], [",", "\uff0c"],
     ["\\(", "\uff08"], ["\\)", "\uff09"]],
    [["\u2026\u2026", "\u3002"]],
    [["\ufe50", "\uff0c"], ["\ufe54", "\uff1b"], ["\uff61", "\u3002"], ["\uff1b", "\u3002"], ["\uff1a", "\uff0c"],
     ["\u3001", "\uff0c"]],
    [["\u3002+", "\u3002"]], [["/", "\u6bcf"]], [["_", " "]], [["\uff5e+", "\uff5e"], ["~+", "~"], ["[~\uff5e]", "\u3002"]],
    [["(?<=[^a-zA-Z])[-']+", "\uff0c"], ["[-']+(?=[^a-zA-Z])", "\uff0c"]],
    [["[^\u3002\uff01\uff1f\uff0c\\u4e00-\\u4E27\\u4E29-\\u4E3E\\u4E42-\\u9fa4a-zA-Z ]", ""]],
    [["\uff0c+", "\uff0c"]], [[" +", " "]]]
LAYOUT = {"before_condition": [11, 12, 13], "condition_pad_id": 7, "after_condition": [14, 15], "speaker_pad_id": 8,
          "after_speaker": [16], "audio_start_id": 5, "text_eos_id": 9, "text_pad_id": 10}
END, OFFSET = 6, 20
SAMPLING = {"top_k": 1, "temperature": None, "top_p": None, "repetition_penalty": None}
SIGNS = "\u7532\u4e59\u4e19\u4e01\u620a"                    # the sign of each sound code 0..4
GROUPS = [*SIGNS, SIGNS[0] * 2, SIGNS[0] * 2 + SIGNS[1]]    # the tokens of the grouping tokenizer
#: the sound codes, the words and the frames of the two voices the container declares
VOICES = {"ami": ([0, 0, 1, 2, 3, 4, 2, 3], "un deux"), "ben": ([4, 3, 2, 1, 4, 3, 2], "one")}

SPEECH = {
    **WHOLE_PROMPT_VOICE, "sentences": SENTENCES, "text_rules": {"brick": "zh_verbalizer", "postprocess": POSTPROCESS},
    "prompt_layout": LAYOUT, "talker_sampling": SAMPLING, "min_new_token": 2, "max_new_token": 9, "codec_eos_token_id": END,
    "code_grouping": {"tokenizer": "speech_codes", "offset": OFFSET}, "tokenizer": "speech_text",
    "speaker_constants": "voices", "default_speaker": None, "speaker_by_language": {"zh": "ami", "en": "ben"},
    "speaker_texts": {name: words for name, (_, words) in VOICES.items()}, "start_noise": "drawn_once",
    "speaker_print_dtype": "bfloat16",
}


def write_module(root):
    """The grouping module of the container at `root`."""
    folder = root / "modules" / "speech_codes"
    folder.mkdir(parents=True, exist_ok=True)
    model = {"type": "BPE", "dropout": None, "unk_token": None, "fuse_unk": False, "end_of_word_suffix": None,
             "continuing_subword_prefix": None, "vocab": {sign: i for i, sign in enumerate(GROUPS)},
             "merges": [f"{SIGNS[0]} {SIGNS[0]}", f"{SIGNS[0] * 2} {SIGNS[1]}"]}
    (folder / "tokenizer.json").write_text(json.dumps({"version": "1.0", "added_tokens": [], "normalizer": None,
        "pre_tokenizer": None, "post_processor": None, "decoder": None, "model": model}))
    (folder / "char_mapping.json").write_text(json.dumps({str(i): sign for i, sign in enumerate(SIGNS)}))


def noise(mel_bins, frames):
    return np.random.default_rng(1).standard_normal((mel_bins, frames), np.float32)


def write_constants(root, mel_bins=80, frames=400):
    """The voices and the noise of the container at `root`."""
    from safetensors.numpy import save_file
    held = {"drawn_once": noise(mel_bins, frames)}
    for i, (name, (codes, _)) in enumerate(VOICES.items()):
        held |= {f"voices.{name}.xvector": np.full((1, 192), i + 1, np.float32),
                 f"voices.{name}.prompt_tokens": np.array([codes], np.int32),
                 f"voices.{name}.prompt_mel": np.full((2 * len(codes), mel_bins), i + 1, np.float32)}
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    save_file(held, str(root / "runtime" / "speech_constants.safetensors"))


class Words:
    """A talker's text tokenizer: a word is the token 100 + its length."""

    def encode(self, text, padding, add_special_tokens):
        assert padding is False and add_special_tokens is False
        return [100 + len(word) for word in text.split()]
