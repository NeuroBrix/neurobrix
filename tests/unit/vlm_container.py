"""What the tests of the models that answer about images, videos and sounds stand on: the preparation block of each
creator (contract 2.5, the values of the model registry), and a tokenizer that knows their marks. Every block resizes
by PIL unless a test asks otherwise: the sizes and layouts are the same under each creator's own function, which
`vision/test_a_picture_is_resized_by_its_creators_own_function.py` holds word by word."""
import json
import re
from copy import deepcopy

from tests.unit.sound_facts import SOXR, loading
from tests.unit.tokenizer_facts import facts

_TO_ONE = {"do_resize": True, "resample": 3, "do_rescale": True, "rescale_factor": 1 / 255}
_CLIP = {**_TO_ONE, "do_normalize": True, "image_mean": [0.48145466, 0.4578275, 0.40821073],
         "image_std": [0.26862954, 0.26130258, 0.27577711]}
_HALF = {**_TO_ONE, "do_normalize": True, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}


def _grid(patch, least, most, *, frames=False, twice=None, values=_HALF, **more):
    return {"type": "native_patch_grid" + "_video" * ("frame_sampling" in more), "patch_size": patch, "temporal_patch_size": 2,
            "merge_size": 2, "min_pixels": least, "max_pixels": most, "pixel_budget_counts_frames": frames,
            "pre_resize": twice, "exif_transpose": True, **values, **more}


def _twice(least, most, **more):
    return {"factor": 28, "min_pixels": least, "max_pixels": most, "resample": 3, **more}


def _patches(most, merged, **more):
    return {"type": "patch_pos_grid", "patch_size": 16, "pooling_kernel_size": 3, "max_soft_tokens": most,
            "max_soft_tokens_choices": [70, 140, 280, 560, 1120],
            "merge_pooled_patches": merged, "exif_transpose": True, **_TO_ONE, "do_normalize": False, **more}


def _slices(most, use_image_id, **more):
    return {"type": "minicpm_adaptive_slice", "patch_size": 14, "scale_resolution": 448, "max_slice_nums": most,
            "use_image_id": use_image_id, "image_seq_length": 64, "exif_transpose": False, **_HALF, **more}


def _gemma(most, merged, audio):
    return _patches(most, merged, audio=audio, video=_patches(
        70, merged, do_normalize=True, image_mean=[0.0] * 3, image_std=[1.0] * 3, frame_sampling="uniform_count",
        num_frames=32, frame_layout="{mm}:{ss} {frame}", frame_separator=" ", frame_time="first", placeholder="video"))


SEMICAUSAL = {"type": "semicausal_log_mel", "sample_rate": 16000, "n_fft": 512, "win_length": 320, "hop_length": 160,
              "n_mels": 128, "dither": 0.0, "preemphasis": 0.0, "mel_floor": 0.001, "fmin": 0.0, "fmax": 8000.0,
              "padding_side": "right", "max_samples": 480000, "pad_to_multiple_of": 128,
              "sound_loading": loading(SOXR, other_formats="ffmpeg")}
_WHISPER = {"type": "whisper_mel", "sample_rate": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 128,
            "windowing": "whole", "sound_loading": loading(SOXR, other_formats="ffmpeg")}

#: creator -> its `preprocessor_config.json`
FRONT_ENDS = {
    "glm": _grid(14, 12544, 9633792, frames=True, values=_CLIP, audio=None, video=_grid(
        14, 12544, 47040000, frames=True, values=_CLIP, frame_sampling="fps_ceil_unique", fps=2,
        max_duration=300, frame_layout="{frame}{whole_seconds}", frame_separator="", frame_time="first",
        placeholder="image")),
    "qwen3_vl": _grid(16, 65536, 16777216, audio=None, video=_grid(
        16, 4096, 25165824, frames=True, frame_sampling="fps_linspace", fps=2, min_frames=4, max_frames=768,
        frame_layout="<{seconds:.1f} seconds>{frame}", frame_separator="", frame_time="mean", placeholder="video")),
    "qwen3_omni": _grid(16, 3136, 12845056, twice=_twice(3136, 12845056), background_color=[255] * 3, audio={**_WHISPER, "several_sounds": "padded_sounds"},
                        video=_grid(16, 131072, 786432, twice=_twice(100352, 602112, total_pixels=90316800),
                                    frame_sampling="fps_floor_linspace", fps=2.0, min_frames=4, max_frames=768,
                                    frame_layout=None, placeholder="video", second_per_grid=2.0)),
    "ming": _grid(14, 78400, 802816, twice=_twice(3136, 802816), values=_CLIP, text_after="\n",
                  audio={**_WHISPER, "text_after": "", "several_sounds": "padded_features"}, video=_grid(
                      14, 100352, 602112, twice=_twice(100352, 602112, total_pixels=7225344), values=_CLIP,
                      frame_sampling="fps_interval_middle", fps=2.0, min_frames=4, max_frames=128, frame_layout=None,
                      frame_sampling_choices={"uniform": "fps_interval_middle", "sequence": "fps_interval_edges", "random": "fps_interval_random"},
                      placeholder="image", text_after="\n")),
    "gemma": _gemma(280, False, SEMICAUSAL),
    "gemma_12b": _gemma(280, True, {"type": "waveform_frames", "sample_rate": 16000, "samples_per_token": 640,
                                "sound_loading": loading(SOXR, other_formats="ffmpeg")}),
    "devstral": {"type": "longest_edge_patch_grid", "patch_size": 14, "merge_size": 2, "size": {"longest_edge": 1540},
                 "longest_edge_rounding": "nearest_even", "background_color": [255] * 3, "exif_transpose": False, **_CLIP,
                 "resample": "opencv_cubic", "video": None, "audio": None},
    "janus": {"type": "fixed_square_vlm", "image_size": 384, "min_size": 14, "background_color": [127] * 3,
              "image_seq_length": 576, "exif_transpose": False, **_HALF, "video": None, "audio": None},
    "minicpm": _slices(9, True, part_separator="\n", video=_slices(
        1, False, frame_sampling="per_second", max_frames=64, frame_layout="{frame}", frame_separator="\n",
        placeholder="image"), audio={**_WHISPER, "n_mels": 80, "windowing": "split", "n_samples": 480000, "several_sounds": "joined_in_a_message"}),
}


#: the token a container names for each thing -> its id; the text of each id
NAMES = {"image": 9, "video": 10, "audio": 8, "image_start": 6, "image_end": 7, "video_start": 13, "video_end": 14,
         "audio_start": 11, "audio_end": 12, "image_break": 15, "image_id_start": 16, "image_id_end": 17,
         "slice_start": 18, "slice_end": 19}
MARKS = {"[I]": 9, "[V]": 10, "[A]": 8, "<i>": 6, "</i>": 7, "<v>": 13, "</v>": 14, "<a>": 11, "</a>": 12, "<br>": 15,
         "<n>": 16, "</n>": 17, "<s>": 18, "</s>": 19}
BARE = {"image": "[I]", "video": "[V]", "audio": "[A]"}
FRAMED = {"image": "<i>[I]</i>", "video": "<i>[V]</i>", "audio": "<a>[A]</a>"}

#: creator -> the ids its container names, how its template writes a part, its `prompt_template`, its order
CREATORS = {
    "glm": (("image", "video", "image_start", "image_end"), {**FRAMED, "video": "<v>[V]</v>"}, None, ["image", "text"]),
    "qwen3_vl": (("image", "video", "image_start", "image_end"), FRAMED, None, ["image", "text"]),
    "qwen3_omni": (("image", "video", "image_start", "image_end", "audio", "audio_start", "audio_end"), FRAMED, None,
                   ["image", "audio", "text"]),
    "gemma": (("image", "video", "audio", "audio_start", "audio_end"), BARE, None, ["image", "text", "audio"]),
    "gemma_12b": (("image", "video", "audio", "audio_start", "audio_end"), BARE, None, ["image", "text", "audio"]),
    "devstral": (("image", "image_break", "image_end"), BARE, None, ["text", "image"]),
    "janus": (("image", "image_start", "image_end"), {}, "U: {modality}\n{text}\nA:", ["image", "text"]),
    "minicpm": (tuple(n for n in NAMES if n not in ("video", "video_start", "video_end", "image_break")), {}, None,
                ["image", "audio", "text"]),
    "ming": (("image", "image_start", "image_end", "video_start", "video_end", "audio", "audio_start", "audio_end"), {},
             "U{modality}{text}{audio}A", ["image", "text", "audio"]),
}


def block_of(creator, **settings) -> dict:
    """The preparation block of `creator` with `settings` in place of its own; `video={...}` changes keys of its video
    block. A setting given as `...` is taken out."""
    block = deepcopy(FRONT_ENDS[creator])
    of_the_video = settings.pop("video", None) or {}
    for held, changes in ((block, settings), (block["video"], of_the_video)):
        for key, value in changes.items():
            if value is ...:
                del held[key]
            else:
                held[key] = value
    return block


def front_end(root, creator="qwen3_vl", **settings) -> None:
    """Write `modules/processor/preprocessor_config.json` under `root` (`block_of`)."""
    member = root / "modules" / "processor" / "preprocessor_config.json"
    member.parent.mkdir(parents=True, exist_ok=True)
    member.write_text(json.dumps(block_of(creator, **settings)))


def graph_of(inputs) -> dict:
    """The inputs of a component's graph and their tensors, {name: (dtype, shape)}, in the order given."""
    return {"input_tensor_ids": [f"input::{name}" for name in inputs],
            "tensors": {f"input::{name}": {"input_name": name, "dtype": f"torch.{dtype}", "shape": list(shape),
                                           "consumer_op_uids": [], "is_input": True}
                        for name, (dtype, shape) in inputs.items()}}


class MarkTokenizer:
    """A tokenizer whose vocabulary is `marks` {text: id} and one id a character (its code + 1000). Its chat template
    writes a system text between brackets, then the user's turn between `<user>` and `<bot>`, each part of the turn as `parts` says."""
    chat_template_text = ""

    def __init__(self, marks, parts=None, **config):
        self.ids = {"<user>": 2, "<bot>": 3, **marks}
        self.texts, self.parts = {i: text for text, i in self.ids.items()}, parts or {}
        self.facts, self.turns = facts(**{"eos_token_id": 1, "pad_token_id": 0, **config}), []
        self._cut = re.compile("|".join(map(re.escape, sorted(self.ids, key=len, reverse=True))) + "|(?s:.)")

    def encode(self, text, *, padding, add_special_tokens):
        assert not padding and not add_special_tokens
        return [self.ids.get(word, ord(word[0]) + 1000) for word in self._cut.findall(text)]

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(self.texts[i] if i in self.texts else chr(i - 1000) for i in ids)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        *system, (role, content) = [(message["role"], message["content"]) for message in messages]
        assert role == "user" and [role for role, _ in system] in ([], ["system"])
        self.turns.append(content)
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        return "".join(f"[{text}]" for _, text in system) + "<user>" + "".join(p["text"] if p["type"] == "text" else self.parts[p["type"]] for p in parts) + "<bot>"
