"""Which options of a request its model reads, for every door of the engine (the command line's run in its own process
and through the daemon, the served requests) and for both branches. Pure Python, no tensor.

What a model reads comes from the options its family declares (config/families/<family>.yml `inputs`), from the mode
the request resolves to (`output_dispatch.resolve_mode`) and from the container's own facts. An option the model does
not read is dropped, and the door says so in one line; a value no model could take, and an input the model cannot run
without, stay errors.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Tuple

from neurobrix.core.config import get_family_config
from neurobrix.core.config.container_contract import read_fact, read_member
from neurobrix.core.flow import spoken_request
from neurobrix.core.module.vision.heard_video import heard_video_facts
from neurobrix.core.module.vision.visual_detail import DETAIL, IMAGE, VIDEO, flag_of, takes
from neurobrix.core.flow.reference_turn import OWN_VOICE, READ_ALOUD, refused_task, voice_tasks
from neurobrix.core.runtime.speech_model import of_many_languages, refused_value as _speech_refused, says_a_sound_again, text_readings
from neurobrix.core.runtime.capabilities import declared_flags, stt_capabilities
from neurobrix.core.runtime_values import set_value


class Model(NamedTuple):
    """The container facts an option's reading is decided on."""
    name: str
    family: str
    cache_path: Path
    topology: Mapping[str, Any]
    defaults: Mapping[str, Any]

    flow = property(lambda self: self.topology.get("flow") or {})
    vlm = property(lambda self: self.flow.get("vlm"))


class Settled(NamedTuple):
    """`mode`, what the request runs as; `unread`, the names (as the request carries them) of what the model does not
    read; `said`, the line that tells it and how a recorded voice is used where that is not the mode's own way, None when
    there is nothing to tell; `runs_as`, the values (by the request's names) the run takes in place of the ones given:
    the first of what a model reads once, and the turns of a conversation in place of what they say."""
    mode: Optional[str]
    unread: Tuple[str, ...]
    said: Optional[str]
    runs_as: Mapping[str, Any]


class RefusedInput(RuntimeError):
    """A value of the request the model cannot follow; `flag` is the command line's name for it."""
    api_code = "refused_input"

    def __init__(self, flag: str, message: str) -> None:
        super().__init__(message)
        self.flag = flag


class MissingInput(RefusedInput):
    """An input the model cannot run without is absent."""


#: The options judged here: the command line's destination and its flag. What any run reads (the seed, the output, the
#: engine, the placement) is not among them.
FLAGS = {"prompt": "--prompt", "turns": "--turns", "system": "--system", "chat_mode": "--chat/--no-chat",
         "thinking": "--thinking/--no-thinking", "temperature": "--temperature", "top_k": "--top-k", "top_p": "--top-p",
         "min_p": "--min-p", "repetition_penalty": "--repetition-penalty", "presence_penalty": "--presence-penalty",
         "documents": "--documents", "citations": "--citations", "hallucinations": "--hallucinations",
         "clear_thinking": "--clear-thinking/--no-clear-thinking", "reasoning_effort": "--reasoning-effort", "template_args": "--template-arg", "rope_factor": "--rope-factor", "max_tokens": "--max-tokens", "audio": "--audio",
         "input_image": "--input-image", "last_image": "--last-image", "input_video": "--input-video", "messages": "--messages", "mask_image": "--mask-image",
         "reference_image": "--reference-image", "video": "--video", "video_at": "--video-at",
         "video_frames": "--video-frames", "reference_audio": "--reference-audio",
         "reference_text": "--reference-text",
         "speaker": "--speaker", "no_voice": "--no-voice", "exaggeration": "--exaggeration", "tts_model": "--tts-model", "text_reading": "--text-reading", "language": "--language", "task": "--task", "steps": "--steps", "cfg": "--cfg",
         "cfg_2": "--cfg-2", "image_cfg": "--image-cfg", "reference_guidance": "--reference-guidance", "translate_prompt": "--translate-prompt", "control_scale": "--control-scale",
         "height": "--height", "width": "--width", "num_frames": "--num-frames", "fps": "--fps",
         "negative_prompt": "--negative-prompt", "strength": "--strength",
         "speed": "--speed", "split_pattern": "--split-pattern", "tagger": "--tagger", "phonemes": "--phonemes",
         "phonemes_only": "--phonemes-only", "as_made": "--stream",
         "word_timestamps": "--word-timestamps", "output_format": "--output-format", "temperature_increment_on_fallback": "--temperature-increment-on-fallback", "max_line_width": "--max-line-width", "max_line_count": "--max-line-count", "max_words_per_line": "--max-words-per-line", "highlight_words": "--highlight-words",
         "num_images": "--num-images", "pag_scale": "--pag-scale", "guidance_type": "--guidance-type", "apg_mode": "--apg-mode", "stg_scale": "--stg-scale", "stg_layers": "--stg-layers", "step_spacing": "--step-spacing", "motion_score": "--motion-score", "lora_path": "--lora-path", "lora_scale": "--lora-scale", "guidance_mode": "--guidance-mode",
         "decoder": "--decoder", "scheduler": "--scheduler", "flow_shift": "--flow-shift", "style": "--style",
         "cfg_normalization": "--cfg-normalization", "cfg_truncation": "--cfg-truncation",
         "guidance_interval": "--guidance-interval", "outscale": "--outscale",
         "alpha_upsampler": "--alpha-upsampler", "ext": "--ext", "tile": "--tile",
         "tile_pad": "--tile-pad", "tile_overlap": "--tile-overlap", "pre_pad": "--pre-pad",
         "patches_size": "--patches-size", "padding": "--padding", "pad_size": "--pad-size",
         "beam_size": "--beam-size", "best_of": "--best-of", "patience": "--patience",
         "length_penalty": "--length-penalty",
         "condition_on_previous_text": "--condition-on-previous-text",
         "compression_ratio_threshold": "--compression-ratio-threshold",
         "logprob_threshold": "--logprob-threshold", "no_speech_threshold": "--no-speech-threshold",
         "clip_timestamps": "--clip-timestamps",
         "hallucination_silence_threshold": "--hallucination-silence-threshold",
         "suppress_tokens": "--suppress-tokens", "carry_initial_prompt": "--carry-initial-prompt",
         "prepend_punctuations": "--prepend-punctuations", "append_punctuations": "--append-punctuations",
         "decoding_strategy": "--decoding-strategy", "score_norm": "--score-norm",
         "softmax_temperature": "--softmax-temperature", "maes_num_steps": "--maes-num-steps",
         "maes_prefix_alpha": "--maes-prefix-alpha", "maes_expansion_gamma": "--maes-expansion-gamma",
         "maes_expansion_beta": "--maes-expansion-beta", "segment_gap_threshold": "--segment-gap-threshold", "ngram_lm_model": "--ngram-lm-model", "ngram_lm_alpha": "--ngram-lm-alpha",
         "image_tokens": "--image-tokens", "video_tokens": "--video-tokens",
         "image_min_pixels": "--image-min-pixels", "image_max_pixels": "--image-max-pixels",
         "video_min_pixels": "--video-min-pixels", "video_max_pixels": "--video-max-pixels",
         "max_slices": "--max-slices", "sampled_frames": "--sampled-frames",
         "min_sampled_frames": "--min-sampled-frames", "max_sampled_frames": "--max-sampled-frames",
         "stack_frames": "--stack-frames", "video_sound": "--video-sound",
         "frame_sampling": "--frame-sampling",
         "duplex": "--duplex", "duplex_window": "--duplex-window"}
#: The names the served requests carry for the same options.
SERVED = {"image_path": "input_image", "last_image_path": "last_image", "video_path": "video", "mask_path": "mask_image", "audio_path": "audio", "enable_thinking": "thinking", "interval_guidance": "guidance_interval", "chat_template_kwargs": "template_args"}
#: What a model that answers in several media reads in one of its modes alone.
MODE_OPTIONS = {"height": ("image",), "width": ("image",), "cfg": ("image",), "image_cfg": ("image",), "reference_guidance": ("image",), "translate_prompt": ("image",), "negative_prompt": ("image",), "lora_path": ("image",), "lora_scale": ("image",),
                "steps": ("image", "audio"), "speaker": ("audio",), "reference_audio": ("audio",), "reference_text": ("audio",),
                "turns": ("text",), "system": ("text", "chat", "audio"),
                **{media: ("text", "audio") for media in ("input_image", "input_video", "audio", "messages", *(name for name in DETAIL if name != "fps"))}}
#: What a request for speech reads where the voice of a recording says the prompt as it is: nothing is answered.
GIVEN_TEXT_OPTIONS = ("prompt", "reference_audio", "reference_text", "steps")
#: What a sound said again in another voice reads: its words are its own, and no speech model draws them.
SOUND_SAID_AGAIN_OPTIONS = ("audio", "reference_audio", "steps")
#: What may be given several times: a voice for each speaker of the text, or the recordings of one with their words; and
#: what a question is asked about.
VOICES, ASKED_ABOUT = ("speaker", "reference_audio", "reference_text"), ("input_image", "input_video", "audio")


def model_of(cache_path: Any, manifest: Mapping[str, Any], topology: Mapping[str, Any],
             defaults: Optional[Mapping[str, Any]]) -> Model:
    """The facts of a container, from its members as a door already holds them."""
    return Model(str(manifest.get("model_name") or cache_path), read_fact(manifest, "family", where="manifest.json", kind=str),
                 Path(cache_path), topology, defaults or {})


def installed_model(cache_path: Any, manifest: Mapping[str, Any]) -> Model:
    """`model_of` for a container whose members are still files."""
    defaults = Path(cache_path) / "runtime" / "defaults.json"
    return model_of(cache_path, manifest, read_member(Path(cache_path) / "topology.json"),
                    read_member(defaults) if defaults.is_file() else None)


def _sees(m: Model) -> bool:
    return read_fact(m.vlm, "vision_component", where="topology.json flow.vlm", kind=str, nullable=True) is not None


def _takes_an_image(m: Model, given: Mapping[str, Any]) -> bool:
    if _folds_a_clip(m) and bool(given.get("video")):
        return False
    if m.family == "upscaler":
        return True
    if m.vlm:
        return _sees(m)
    if m.family == "video":
        from neurobrix.core.runtime.resolution.i2v_spec import takes_an_image
        return takes_an_image(m.cache_path, m.topology, m.name)
    return _has_vae_encoder(m, given)


def _takes_a_last_image(m: Model, given: Mapping[str, Any]) -> bool:
    if _folds_a_clip(m) and bool(given.get("video")):
        return False
    from neurobrix.core.runtime.resolution.i2v_spec import takes_a_last_image
    return takes_a_last_image(m.cache_path, m.topology, m.name)


def _asks_one_picture(m: Model, given: Mapping[str, Any]) -> bool:
    """A video of one latent frame is a picture: a model told its images apart from the noise is then told none
    (hpcaitech/Open-Sora@7ad6a96a `opensora/utils/inference.py:316`)."""
    from neurobrix.core.runtime.resolution.container_size import vae_temporal_ratio
    frames = given.get("num_frames")
    return frames is not None and _is_told_a_video(m) and int(frames) <= vae_temporal_ratio(m.cache_path)


def _of_several_frames(reads: Callable[[Model, Mapping[str, Any]], bool]) -> Callable[[Model, Mapping[str, Any]], bool]:
    return lambda m, given: reads(m, given) and not _asks_one_picture(m, given)


def _starts_from_an_image(m: Model, given: Mapping[str, Any]) -> bool:
    return not _asks_one_picture(m, given) and any(name in given for name in ("input_image", "last_image"))


def _has_an_image(given: Mapping[str, Any]) -> bool:
    if given.get("input_image") or given.get("image_path"):
        return True
    for turn in given.get("messages") or ():
        content = turn.get("content") if isinstance(turn, Mapping) else None
        if isinstance(content, list) and any(isinstance(pt, Mapping) and pt.get("type") == "image" for pt in content):
            return True
    return False


def _has_text(given: Mapping[str, Any]) -> bool:
    if given.get("prompt"):
        return True
    for turn in given.get("messages") or ():
        content = turn.get("content") if isinstance(turn, Mapping) else None
        if isinstance(content, str) and content.strip():
            return True
        if isinstance(content, list) and any(isinstance(pt, Mapping) and pt.get("type") == "text" and str(pt.get("text") or "").strip() for pt in content):
            return True
    return False


def _edits_an_image(m: Model, given: Mapping[str, Any]) -> bool:
    """Image editing via `flow.image_gen.reference` (Amendment 62): `--mode image` with at least one image."""
    ig = m.flow.get("image_gen")
    return isinstance(ig, Mapping) and isinstance(ig.get("reference"), Mapping) and given.get("mode") == "image" and _has_an_image(given)


def _edits_an_image_from_reference_size(m: Model, given: Mapping[str, Any]) -> bool:
    return _edits_an_image(m, given) and m.flow["image_gen"]["reference"].get("size") == "from_reference"


def _is_pulled_by_its_images(m: Model, given: Mapping[str, Any]) -> bool:
    """A scale of its own for the images or the video: a denoiser guided by them, and a request that gives one."""
    if _edits_an_image(m, given):
        return True
    from neurobrix.core.cfg_steps import DIFFUSION_FLOW, guidance_passes_of
    if m.flow.get("type") != DIFFUSION_FLOW:
        return False
    images = _starts_from_an_image(m, given) or ("video" in given and _is_told_a_video(m))
    return images and guidance_passes_of(m.cache_path, m.topology, None, True) == 3


def _starts_from_a_video(m: Model, given: Mapping[str, Any]) -> bool:
    from neurobrix.core.runtime.resolution.i2v_spec import told_apart_from_the_noise
    if _is_told_a_video(m):
        return True
    return _has_vae_encoder(m, given) and not (m.family == "video" and told_apart_from_the_noise(m.cache_path, m.topology, m.name))


def _is_told_a_video(m: Model) -> bool:
    from neurobrix.core.runtime.resolution.i2v_spec import clip_conditioning
    return clip_conditioning(m.cache_path, m.topology, m.name) is not None


def _chooses_its_part(m: Model, given: Mapping[str, Any]) -> bool:
    """Which frames of the video given are read, and where they stand: a choice of a model told a part of it."""
    return "video" in given and _is_told_a_video(m)


def _has_vae_encoder(m: Model, given: Mapping[str, Any]) -> bool:
    from neurobrix.core.flow.latent_conditioning import has_vae_encoder
    return has_vae_encoder(m.topology) is not None


def _folds_a_clip(m: Model) -> bool:
    from neurobrix.core.runtime.resolution.vace_spec import declaration
    return declaration(m.cache_path, m.topology, m.name) is not None


def _takes_a_mask(m: Model, given: Mapping[str, Any]) -> bool:
    from neurobrix.core.flow.latent_conditioning import has_inpaint_mask_input
    if has_inpaint_mask_input(m.topology) or (_folds_a_clip(m) and bool(given.get("video"))):
        return True
    return _has_masked_start(m)


def _reads_video_shape(m: Model, given: Mapping[str, Any]) -> bool:
    if _edits_an_image_from_reference_size(m, given):
        return False
    return not (_folds_a_clip(m) and bool(given.get("video")))


def _has_dual_denoiser_cfg(m: Model, given: Mapping[str, Any]) -> bool:
    from neurobrix.core.cfg_steps import DIFFUSION_FLOW, guidance_mode_of
    from neurobrix.core.runtime.request_runs import denoiser_experts
    if m.flow.get("type") != DIFFUSION_FLOW or guidance_mode_of(m.cache_path, m.topology) != "cfg":
        return False
    loop = list(((m.flow.get("loop") or {}).get("components") or ()))
    return bool(loop) and denoiser_experts(m.topology, m.defaults, loop) is not None


def _answers_about_a_video(m: Model, given: Mapping[str, Any]) -> bool:
    if m.family == "upscaler":
        return True
    return _visual_block(m, VIDEO) is not None


def _visual_block(m: Model, sense: str) -> Optional[Mapping[str, Any]]:
    """What the container states of how a model that answers about an image or a video reads one, None for a model that
    reads none."""
    from neurobrix.core.module.vision.visual_facts import visual_block
    return visual_block(m.cache_path, sense) if m.vlm and _sees(m) else None


def _hears(m: Model, given: Mapping[str, Any]) -> bool:
    if m.family in ("stt", "audio_llm") or says_a_sound_again(m.topology):
        return True
    return bool(m.vlm) and read_fact(m.vlm, "audio_component", where="topology.json flow.vlm", kind=str,
                                     nullable=True) is not None


def _has_named_constant_speakers(m: Model) -> bool:
    prefix = (m.flow.get("speech") or {}).get("speaker_constants")
    if not prefix:
        return False
    const_path = m.cache_path / "runtime" / "speech_constants.safetensors"
    if not const_path.is_file():
        return True
    from neurobrix.nbx.weight_presence import read_safetensors_header
    header, _ = read_safetensors_header(str(const_path))
    declared = sorted({k.split(".")[1] for k in header if k.startswith(f"{prefix}.") and "." in k})
    return bool(declared) and declared != ["default"]


def _speaks_in_named_voices(m: Model, given: Mapping[str, Any]) -> bool:
    from neurobrix.core.flow.audio_utils import has_shipped_voicepack
    if _finds_its_voices_alone(m, given):
        return False
    speech = m.flow.get("speech") or {}
    return bool(m.defaults.get("voices") or "{voice}" in (m.defaults.get("tts_prompt_template") or "")
                or "{voice}" in (m.defaults.get("speaker_tag_template") or "")
                or speech.get("speakers") or speech.get("speaker_by_language")
                or _has_named_constant_speakers(m) or has_shipped_voicepack(m.cache_path))


def _imitates_a_voice(m: Model, given: Mapping[str, Any]) -> bool:
    from neurobrix.core.flow.audio_utils import has_reference_audio_cloning
    return has_reference_audio_cloning(m.topology, m.topology.get("components")) and not _finds_its_voices_alone(m, given)


def _speaks_for_several(m: Model, given: Mapping[str, Any]) -> bool:
    """A text of several speakers, each in a voice of its own, or in the ones the model finds alone."""
    return m.flow.get("type") == "next_token_diffusion"


def _converses(m: Model, given: Mapping[str, Any]) -> bool:
    """A model that answers about what it sees or hears, over the turns of a conversation."""
    return bool(m.vlm) or m.flow.get("type") == "audio_llm"


def _reads_each_of(m: Model, option: str) -> bool:
    """Whether what is given several times for `option` is read each time: a voice a speaker, or, for a voice copied from
    recordings and the words they say, one turn a recording."""
    return _speaks_for_several(m, {}) or (option != "speaker" and m.flow.get("type") == "dual_ar")


def _finds_its_voices_alone(m: Model, given: Mapping[str, Any]) -> bool:
    return "no_voice" in given and _speaks_for_several(m, given)


def _reads_the_words_of_a_voice(m: Model, given: Mapping[str, Any]) -> bool:
    if _says_a_text_in_a_recorded_voice(m):
        return "reference_audio" in given
    return m.flow.get("type") == "dual_ar" and _imitates_a_voice(m, given)


def _says_a_text_in_a_recorded_voice(m: Model) -> bool:
    """A talker conditioned on the whole question speaks an answer in its own voices alone; the voice of a recording says a
    text it is given."""
    from neurobrix.core.flow.spoken_prompt import answers_a_whole_prompt
    return answers_a_whole_prompt(m.flow.get("speech"))


def _is_told_what_it_says(m: Model, given: Mapping[str, Any]) -> bool:
    """A text a transcriber continues: only a decoder that carries its own from window to window reads one."""
    return m.family != "stt" or m.flow.get("type") == "encoder_decoder"


def _reads_by_phonemes(m: Model) -> bool:
    from neurobrix.core.flow.spoken_request import reads_by_phonemes
    return reads_by_phonemes(m.topology)


def _is_said_aloud(m: Model, given: Mapping[str, Any]) -> bool:
    return _reads_by_phonemes(m) and not given.get("phonemes_only")


def _is_heard_as_it_is_made(m: Model, given: Mapping[str, Any]) -> bool:
    from neurobrix.core.flow.spoken_request import makes_its_sound_in_pieces
    return makes_its_sound_in_pieces(m.topology, m.defaults) and not given.get("phonemes_only")


def _is_read_as_a_text(m: Model, given: Mapping[str, Any]) -> bool:
    """What says how a text becomes phonemes, which a request that gives them does not need."""
    return _reads_by_phonemes(m) and not given.get("phonemes")


def _is_told_the_language(m: Model, given: Mapping[str, Any]) -> bool:
    if voice_tasks(m.defaults):
        return bool(voice_tasks(m.defaults).get(given.get("task")))
    if m.family == "audio_llm":
        return (not {"prompt", "system", "messages"} & set(given)       # the words of a turn say it themselves
                and read_fact(m.defaults, "stt_language_text", where="runtime/defaults.json", kind=str, nullable=True) is not None)
    if _reads_by_phonemes(m):
        return not given.get("phonemes")
    if _reads_many_languages(m, given):
        return True
    stt = stt_capabilities(m.family, m.cache_path, m.defaults, None)
    return m.flow.get("type") == "encoder_decoder" and (bool(stt["languages"]) or stt["supports_auto_language"])


def _reads_many_languages(m: Model, given: Mapping[str, Any]) -> bool:
    return of_many_languages(m.topology) is not None


def _reads_a_text_in_several_ways(m: Model, given: Mapping[str, Any]) -> bool:
    return bool(text_readings(m.topology, m.cache_path))


def _speaks_by_codes(m: Model, given: Mapping[str, Any]) -> bool:
    return m.flow.get("type") == "tts_llm"


def _is_told_the_task(m: Model, given: Mapping[str, Any]) -> bool:
    return bool(voice_tasks(m.defaults)) or (
        m.flow.get("type") == "encoder_decoder"
        and "translate" in stt_capabilities(m.family, m.cache_path, m.defaults, None)["tasks"])


def _its_own_first_sound(m: Model, kept: Mapping[str, Any], turns: Optional[list], mode: Optional[str]) -> Optional[str]:
    """The sound a request for speech is spoken in the voice of when it names none: the first its model hears, as the
    creator of a model that hears its voice speaks it. None where one is named, or for any other model or request."""
    from neurobrix.core.flow.base import hears_its_voice
    from neurobrix.core.flow.conversation import media_of
    speech = m.flow.get("speech") or {}
    if (not hears_its_voice(speech, mode) or not _imitates_a_voice(m, kept) or speech.get("default_speaker")
            or kept.get("speaker") or kept.get("reference_audio")):
        return None
    if turns is None:
        return kept.get("audio")
    first = next(iter(media_of(turns, "audio", "video")), None)
    return first["path"] if first and first["type"] == "audio" else None


def _template_uses_documents(m: Model) -> bool:
    from neurobrix.core.module.tokenizer.chat_template import template_declares_documents
    return template_declares_documents(m.cache_path)



def _has_chat_template(m: Model) -> bool:
    from neurobrix.core.module.tokenizer.chat_template import has_chat_template
    return has_chat_template(m.cache_path)

def _template_declares(m: Model, key: str) -> bool:
    from neurobrix.core.module.tokenizer.chat_template import template_declares_kwarg
    return template_declares_kwarg(m.cache_path, key)


def _uses_yarn_long_context(m: Model, given: Mapping[str, Any]) -> bool:
    from neurobrix.core.runtime.long_context import parse_long_context
    lc = parse_long_context(m.defaults)
    return lc is not None and lc["method"] == "yarn"


def _thinks_on_demand(m: Model, given: Mapping[str, Any]) -> bool:
    from neurobrix.core.module.tokenizer.chat_template import declares_thinking
    return given.get("chat_mode") is not False and declares_thinking(m.cache_path, m.defaults)


def _is_given_a_system_text(m: Model, given: Mapping[str, Any]) -> bool:
    """A system text is a turn of its creator's chat template: read where the prompt goes through the template, and the
    template writes it."""
    from neurobrix.core.module.tokenizer.chat_template import writes_a_system_text
    if "system_prompt" in m.defaults:                # the container places it before its own template
        return True
    if "turns" not in given and m.family != "audio_llm" and not _through_its_chat_template(m, given):
        return False
    return writes_a_system_text(m.cache_path)


def _through_its_chat_template(m: Model, given: Mapping[str, Any]) -> bool:
    if m.vlm:
        return not (set_value(given, "global.prompt_template")
                    or read_fact(m.defaults, "prompt_template", where="runtime/defaults.json", kind=str, nullable=True))
    from neurobrix.core.runtime.prompt_length import declared_chat_mode
    return declared_chat_mode(m.defaults, given.get("chat_mode"))


def _samples_with(option: str) -> Callable[[Model, Mapping[str, Any]], bool]:
    from neurobrix.core.module.sampling_contract import FLOW_SAMPLING
    return lambda m, given: option in FLOW_SAMPLING.get(m.flow.get("type"), ())


def _bounds_its_decode(m: Model, given: Mapping[str, Any]) -> bool:
    return m.flow.get("type") in ("autoregressive_generation", "vlm", "audio_llm", "dual_ar", "tts_llm",
                                  "next_token_diffusion", "encoder_decoder")


def _is_encoder_decoder(m: Model, given: Mapping[str, Any]) -> bool:
    return m.flow.get("type") == "encoder_decoder"


def _is_transducer(m: Model, given: Mapping[str, Any]) -> bool:
    return m.flow.get("type") == "rnnt"


def _is_stt_timed(m: Model, given: Mapping[str, Any]) -> bool:
    return m.flow.get("type") in ("encoder_decoder", "rnnt")


def _denoises(m: Model, given: Mapping[str, Any]) -> bool:
    return m.flow.get("type") in ("iterative_process", "next_token_diffusion") or bool(m.flow.get("image_gen"))


def _is_guided(m: Model, given: Mapping[str, Any]) -> bool:
    return _denoises(m, given) or _speaks_by_codes(m, given) or (m.flow.get("generation") or {}).get("type") == "autoregressive_image"


def _counts_steps(m: Model, given: Mapping[str, Any]) -> bool:
    return _denoises(m, given) or "n_timesteps" in ((m.flow.get("speech") or {}).get("vocoder") or {})


def _asks_frames_by_rate(m: Model, given: Mapping[str, Any]) -> bool:
    if m.family == "video" or not m.vlm:
        return m.family == "video" or "input_video" in given
    return _reads_in_detail("fps")(m, given)


def _reads_in_detail(option: str) -> Callable[[Model, Mapping[str, Any]], bool]:
    """Whether the request shows the model an image or a video whose creator takes this setting of how it is read."""
    media = {IMAGE: "input_image", VIDEO: "input_video"}

    def reads(m: Model, given: Mapping[str, Any]) -> bool:
        blocks = [_visual_block(m, sense) for sense in DETAIL[option].senses if {media[sense], "messages"} & set(given)]
        return any(block is not None and takes(block, option, heard_video_facts(m.vlm)) for block in blocks)
    return reads


def _guides_away(m: Model, given: Mapping[str, Any]) -> bool:
    """A negative prompt has a pass of its own only where a denoiser makes more than one at the request's scales, or
    where a model that takes its scale as an input can be guided by two passes instead (the prompt asks for them)."""
    from neurobrix.core.cfg_steps import DIFFUSION_FLOW
    from neurobrix.core.guidance_cascade import asked_guidance, diffusion_passes
    if m.flow.get("type") != DIFFUSION_FLOW:
        return False
    images = _starts_from_an_image(m, given) or "video" in given
    asked = asked_guidance(given)
    asked.pop("global.pag_scale", None)      # the pass whose self-attention is skipped reads the prompt itself
    return diffusion_passes(m.cache_path, m.topology, m.defaults, asked, images) > 1


#: What the container decides beyond its family's list.
def _reads_video_num_frames(m: Model, g: Mapping[str, Any]) -> bool:
    if g.get("video"):
        from neurobrix.core.flow.video_start import video_start
        if video_start(m.cache_path, m.topology, m.name) is not None:
            return False
    return _reads_video_shape(m, g)


def _reads_flow_shift(m: Model, _given: Mapping[str, Any]) -> bool:
    if isinstance(m.defaults.get("schedulers"), Mapping):
        return True
    p = Path(m.cache_path) / "modules" / "scheduler" / "scheduler_config.json"
    if p.is_file():
        import json
        cfg = json.loads(p.read_text(encoding="utf-8"))
        if cfg.get("use_flow_sigmas") or (
            cfg.get("_class_name") == "FlowMatchEulerDiscreteScheduler"
            and (not cfg.get("use_dynamic_shifting") or cfg.get("time_shift_type") == "linear")
        ):
            return True
    return False


CONTAINER: Dict[str, Callable[[Model, Mapping[str, Any]], bool]] = {
    "prompt": _is_told_what_it_says,
    "documents": lambda m, g: g.get("chat_mode") is not False and _template_uses_documents(m),
    "citations": lambda m, g: bool(g.get("documents")) and _template_declares(m, "controls"),
    "hallucinations": lambda m, g: bool(g.get("documents")) and _template_declares(m, "controls"),
    "clear_thinking": lambda m, g: _template_declares(m, "clear_thinking"),
    "reasoning_effort": lambda m, g: _template_declares(m, "reasoning_effort"),
    "template_args": lambda m, g: _has_chat_template(m),
    "input_image": _of_several_frames(_takes_an_image), "last_image": _of_several_frames(_takes_a_last_image), "image_cfg": _is_pulled_by_its_images,
    "reference_guidance": _edits_an_image,
    "translate_prompt": lambda m, g: isinstance(m.defaults.get("prompt_translation"), Mapping) and g.get("mode") == "image",
    "mask_image": _takes_a_mask, "video": _of_several_frames(_starts_from_a_video),
    "video_at": _of_several_frames(_chooses_its_part), "video_frames": _of_several_frames(_chooses_its_part),
    "messages": _converses, "input_video": _answers_about_a_video, "audio": _hears, "speaker": _speaks_in_named_voices, "no_voice": _speaks_for_several,
    "reference_audio": _imitates_a_voice, "reference_text": _reads_the_words_of_a_voice, "language": _is_told_the_language, "task": _is_told_the_task,
    "system": _is_given_a_system_text, "max_tokens": _bounds_its_decode, "steps": _counts_steps, "cfg": _is_guided, "cfg_2": _has_dual_denoiser_cfg, "control_scale": lambda m, g: _folds_a_clip(m), "height": _reads_video_shape, "width": _reads_video_shape, "num_frames": _reads_video_num_frames,
    **{option: _samples_with(option) for option in ("temperature", "top_k", "top_p", "min_p", "repetition_penalty", "presence_penalty")},
    "exaggeration": _speaks_by_codes, "tts_model": _reads_many_languages, "text_reading": _reads_a_text_in_several_ways,
    "thinking": _thinks_on_demand, "rope_factor": _uses_yarn_long_context, **{option: _reads_in_detail(option) for option in DETAIL}, "fps": _asks_frames_by_rate, "negative_prompt": _guides_away,
    "length_penalty": lambda m, g: m.flow.get("type") in ("encoder_decoder", "audio_llm"), "word_timestamps": lambda m, g: _is_stt_timed(m, g) or _is_said_aloud(m, g),
    "speed": _is_said_aloud, "split_pattern": _is_read_as_a_text, "tagger": _is_read_as_a_text,
    "as_made": _is_heard_as_it_is_made,
    "phonemes": lambda m, g: _reads_by_phonemes(m), "phonemes_only": lambda m, g: _reads_by_phonemes(m),
    "output_format": _is_stt_timed, "max_line_width": _is_stt_timed, "max_line_count": _is_stt_timed, "max_words_per_line": _is_stt_timed, "highlight_words": _is_stt_timed, "beam_size": lambda m, g: m.flow.get("type") in ("encoder_decoder", "rnnt", "audio_llm"),
    **{opt: _is_encoder_decoder for opt in (
        "best_of", "patience", "condition_on_previous_text",
        "compression_ratio_threshold", "logprob_threshold", "no_speech_threshold",
        "temperature_increment_on_fallback", "clip_timestamps", "hallucination_silence_threshold", "suppress_tokens",
        "carry_initial_prompt", "prepend_punctuations", "append_punctuations",
    )},
    **{opt: _is_transducer for opt in (
        "decoding_strategy", "score_norm", "softmax_temperature",
        "maes_num_steps", "maes_prefix_alpha", "maes_expansion_gamma",
        "maes_expansion_beta", "segment_gap_threshold", "ngram_lm_model", "ngram_lm_alpha",
    )},
    "reference_image": lambda m, g: (m.family == "image" and _takes_a_mask(m, g)) or _folds_a_clip(m),
    "num_images": lambda m, g: renders_multiple_outputs(m.family),
    "batch_image_index": lambda m, g: renders_multiple_outputs(m.family),
    "pag_scale": lambda m, g: isinstance((m.defaults.get("guidances") or {}).get("skipped_attention"), Mapping),
    "guidance_type": lambda m, g: isinstance(m.defaults.get("guidances"), Mapping),
    "apg_mode": lambda m, g: isinstance((m.defaults.get("guidances") or {}).get("adaptive_projected"), Mapping),
    "stg_scale": lambda m, g: isinstance((m.defaults.get("guidances") or {}).get("skipped_attention"), Mapping),
    "stg_layers": lambda m, g: isinstance((m.defaults.get("guidances") or {}).get("skipped_attention"), Mapping),
    "step_spacing": lambda m, g: isinstance(m.defaults.get("step_spacings"), Mapping),
    "motion_score": lambda m, g: isinstance(m.defaults.get("motion_score"), Mapping),
    "lora_path": lambda m, g: m.flow.get("type") == "iterative_process" or (bool(m.flow.get("image_gen")) and g.get("mode") == "image"),
    "lora_scale": lambda m, g: (m.flow.get("type") == "iterative_process" or (bool(m.flow.get("image_gen")) and g.get("mode") == "image")) and g.get("lora_path") is not None,
    "guidance_mode": lambda m, g: isinstance((m.defaults.get("guidances") or {}).get("classifier_free"), Mapping),
    "decoder": lambda m, g: isinstance(m.defaults.get("decoders"), Mapping),
    "scheduler": lambda m, g: isinstance(m.defaults.get("schedulers"), Mapping),
    "flow_shift": _reads_flow_shift,
    "style": lambda m, g: isinstance(m.defaults.get("styles"), (list, tuple)) and bool(m.defaults.get("styles")),
    "cfg_normalization": lambda m, g: "cfg_normalization" in m.defaults,
    "cfg_truncation": lambda m, g: "cfg_truncation" in m.defaults,
    "guidance_interval": lambda m, g: isinstance(m.defaults.get("guidance_interval"), Mapping),
    "outscale": lambda m, g: m.family == "upscaler",
    "alpha_upsampler": lambda m, g: m.family == "upscaler",
    "ext": lambda m, g: m.family == "upscaler",
    "tile": lambda m, g: m.family == "upscaler",
    "tile_pad": lambda m, g: m.family == "upscaler",
    "tile_overlap": lambda m, g: m.family == "upscaler",
    "pre_pad": lambda m, g: m.family == "upscaler",
    "patches_size": lambda m, g: m.family == "upscaler",
    "padding": lambda m, g: m.family == "upscaler",
    "pad_size": lambda m, g: m.family == "upscaler",
    "duplex": lambda m, g: _has_duplex(m),
    "duplex_window": lambda m, g: _has_duplex(m) and bool(g.get("duplex"))}


def _has_duplex(m: Model) -> bool:
    from neurobrix.core.config.duplex_contract import has_duplex_contract
    return has_duplex_contract(m.topology)


def _check_duplex_request(model: Model, given: Mapping[str, Any]) -> None:
    if given.get("duplex") and not _has_duplex(model):
        raise RefusedInput(
            "--duplex",
            f"{model.name}: --duplex requires topology.json flow.duplex, which this container does not declare.",
        )
    if given.get("duplex_window") is not None and _has_duplex(model) and bool(given.get("duplex")):
        from neurobrix.core.config.duplex_contract import WINDOW_MODES
        if given["duplex_window"] not in WINDOW_MODES:
            raise RefusedInput(
                "--duplex-window",
                f"{model.name}: unknown --duplex-window {given['duplex_window']!r}; expected one of {WINDOW_MODES}.",
            )


def _has_masked_start(m: Model) -> bool:
    from neurobrix.core.config.container_contract import component_config, read_fact
    if m.cache_path is None:
        return False
    for comp in ((m.flow or {}).get("loop") or {}).get("components") or ():
        if not (Path(m.cache_path) / "components" / comp / "profile.json").is_file():
            continue
        cfg, where = component_config(m.cache_path, comp)
        if "masked_start" in cfg:
            read_fact(cfg, "masked_start", where=where, kind=dict)
            return True
    return False


def _starts_from_noised_latents(m: Model, mode: Optional[str]) -> bool:
    from neurobrix.core.flow.latent_conditioning import starts_from_noised_latents
    return starts_from_noised_latents(m.cache_path, m.topology, m.name, mode)


def settle(model: Model, request: Mapping[str, Any], *, mode_required: bool = True) -> Settled:
    """What `request` (name to value, the command line's names or the served ones) runs as on `model`, and what of it
    the model does not read. `mode_required`: a family that answers in several media is refused without a mode."""
    from neurobrix.core.flow import conversation
    from neurobrix.core.runtime.output_dispatch import resolve_mode
    names = {SERVED.get(name, name): name for name in request}
    given = {option: request[name] for option, name in names.items() if request[name] not in (None, "", [], ())}
    _check_duplex_request(model, given)
    inputs = get_family_config(model.family).get("inputs") or {}
    declared = {FLAG_OPTIONS[f] for f in declared_flags([inputs.get("required"), inputs.get("optional")])}
    asked = [option for option in given if option in FLAGS]
    unread = [o for o in asked if o not in declared or (o in CONTAINER and not CONTAINER[o](model, given))]
    kept = {option: value for option, value in given.items() if option not in unread}
    several = bool((get_family_config(model.family).get("modes") or {}).get("multimodal_strict"))
    if kept.get("messages"):
        kept["messages"] = conversation.stated(kept["messages"])
    mode = resolve_mode(model.family, SimpleNamespace(**kept), required=mode_required)
    if several and mode is not None:
        heard = ("speaker", "reference_audio") if (("task" in kept and voice_tasks(model.defaults)) or kept.get("duplex")) else ()
        edited = ("input_image", "messages", "image_min_pixels", "image_max_pixels") if (
            mode == "image" and isinstance((model.flow.get("image_gen") or {}).get("reference"), Mapping)
        ) else ()
        unread += [o for o in kept if mode not in MODE_OPTIONS.get(o, (mode,)) and o not in heard and o not in edited
                   and not (o == "system" and "system_prompt" in model.defaults)]
    given_text = not kept.get("duplex") and mode == "audio" and "reference_audio" in kept and _says_a_text_in_a_recorded_voice(model)
    if given_text:
        unread += [o for o in kept if o in FLAGS and o not in (*GIVEN_TEXT_OPTIONS, *unread)]
    said_again = says_a_sound_again(model.topology) and "audio" in kept
    if said_again:
        unread += [o for o in kept if o in FLAGS and o not in (*SOUND_SAID_AGAIN_OPTIONS, *unread)]
    if "strength" in kept and not _starts_from_noised_latents(model, mode) and not (
        kept.get("reference_image") and _has_masked_start(model)
    ):
        unread.append("strength")
    unread.sort(key=asked.index)
    said = []
    lists = [o for o in (*VOICES, *ASKED_ABOUT) if o in kept and o not in unread and isinstance(kept[o], (list, tuple))]
    turns = None if kept.get("duplex") else asked_turns(model, {o: value for o, value in kept.items() if o not in unread}, mode)
    several = {*(o for o in VOICES if _reads_each_of(model, o)), *(ASKED_ABOUT if _converses(model, given) else ())}
    runs_as = {o: kept[o][0] for o in lists if o not in several or len(kept[o]) == 1}
    for some, where in ((VOICES, "speaks in one voice"), (ASKED_ABOUT, "reads one at a time")):
        if more := [FLAGS[o] for o in runs_as if o in some and len(kept[o]) > 1]:
            said.append(f"{model.name} {where}: the first {' and the first '.join(more)} is read, the others are ignored")
    if turns is not None:
        if "messages" in kept and (beside := [FLAGS[o] for o in OF_A_TURN if o in kept and o not in unread]):
            said.append(f"--messages states the whole conversation: {', '.join(beside)} beside it "
                        f"{'is' if len(beside) == 1 else 'are'} ignored")
        runs_as.update({**dict.fromkeys(o for o in OF_A_TURN if o in kept), "messages": turns})
    if own := _its_own_first_sound(model, kept, turns, mode):
        runs_as.update({"reference_audio": own, OWN_VOICE: True})
        said.append(f"no voice is named: {model.name} speaks in the voice of the first sound it is given")
    if given_text:
        said.append(f"the voice of a recording says the prompt as it is written: {model.name} does not answer it")
    if said_again:
        said.append(f"{model.name} says the sound again, as it is said, in {'the voice given' if 'reference_audio' in kept else 'its own voice'}")
    if unread:
        one = len(unread) == 1
        said.append(f"{', '.join(FLAGS[o] for o in unread)} {'is' if one else 'are'} not read by {model.name}"
                    f"{f' in mode {mode}' if mode else ''}: ignored")
        if "turns" in unread and mode == "audio" and _converses(model, given):
            said.append("use --messages with --mode audio for a spoken conversation")
    return Settled(mode, tuple(names[o] for o in unread), "; ".join(said) or None, {names.get(o, o): v for o, v in runs_as.items()})


#: What a conversation says in its turns.
OF_A_TURN = ("prompt", "system", *ASKED_ABOUT)
#: The option that gives each thing a turn shows or plays.
SENSES = dict(zip(("image", "video", "audio"), ASKED_ABOUT))


def asked_turns(m: Model, kept: Mapping[str, Any], mode: Optional[str]) -> Optional[list]:
    """The conversation a request asks a model that sees or hears to answer: the turns it states (`--messages`: a list of
    them, or the file that holds it), or one turn of the user when it asks about several images, videos or sounds, or shows
    something without a word; None for a prompt about one of them, and for a sound a model that only hears writes down.
    What the model neither sees nor hears is refused."""
    from neurobrix.core.flow import conversation
    if kept.get("messages"):
        turns = with_the_sounds_of_its_videos(m, kept["messages"], kept)
        for sense, reads in (("image", _takes_an_image), ("video", _answers_about_a_video), ("audio", _hears)):
            if conversation.media_of(turns, sense) and not reads(m, {}):
                raise conversation.ConversationRefused(f"{m.name} reads no {sense}, and a message holds one.")
        return turns
    if kept.get("turns"):
        return None
    media = [{"type": sense, "path": str(path)} for sense, o in SENSES.items() if (given := kept.get(o))
             for path in (given if isinstance(given, (list, tuple)) else [given])]
    alone = len(media) == 1 and not kept.get("video_sound") and (kept.get("prompt") or not m.vlm)
    if not _converses(m, kept) or not media or alone:
        return None
    from neurobrix.core.flow.placed_prompt import a_users_turn
    return with_the_sounds_of_its_videos(m, a_users_turn(
        m.topology, m.defaults, {f"global.{name}": kept.get(name) for name in ("prompt", "system")} | {"global.mode": mode}, media), kept)


def with_the_sounds_of_its_videos(m: Model, turns: list, kept: Mapping[str, Any]) -> list:
    """`turns`, each video carrying the stretches of its own sound the model hears (`heard`) when the request asks it."""
    from neurobrix.core.module.vision.heard_video import stretches_heard
    asked, facts = kept.get("video_sound"), heard_video_facts(m.vlm) if kept.get("video_sound") else None

    def of(part: Mapping[str, Any]) -> Dict[str, Any]:
        said = {name: value for name, value in part.items() if name != "heard"}
        if asked and part["type"] == "video":
            said["heard"] = stretches_heard(part["path"], {**facts, "max_frames": kept.get("max_sampled_frames") or facts.get("max_frames")})
        return said
    return [{**turn, "content": [of(part) for part in turn["content"]]} if isinstance(turn["content"], list) else turn for turn in turns]


def refuse_a_missing_input(model: Model, given: Mapping[str, Any], mode: Optional[str]) -> None:
    """A value a voice cannot follow is refused, naming its option, and what the model cannot run without in `mode` when absent, naming the option that gives it: the image a
    video is made from; how far the image or the video a request starts from is noised, where its container says no
    figure; the words of the voice to imitate, or its sound, where the model reads the two together."""
    if _starts_from_noised_latents(model, mode):
        from neurobrix.core.flow.latent_conditioning import strength_of
        from neurobrix.core.flow.picture_start import zero_is_a_strength
        zero = zero_is_a_strength(model.cache_path, model.topology, model.name)
        if given.get("strength") is None and strength_of(None, model.defaults, zero=zero) is None:
            raise MissingInput("--strength", f"{model.name} states no strength of its own: pass --strength, over 0 up to 1, "
                                             f"how far the image or the video given is made anew.")
    heard = given.get("audio", given.get("audio_path")) or any(
        part["type"] == "audio" for turn in given.get("messages") or () if isinstance(turn["content"], list) for part in turn["content"])
    if model.family == "audio_llm" and not heard:
        from neurobrix.core.module.tokenizer.chat_template import has_a_chat_template
        if not (given.get("prompt") or given.get("messages")) or not has_a_chat_template(model.cache_path):
            raise MissingInput("--audio", f"{model.name} was given no sound and " + (
                "no text: pass --audio, a sound, or --prompt, a text." if not (given.get("prompt") or given.get("messages")) else
                "answers about a sound only (its container has no chat template): pass --audio."))
    if model.flow.get("type") == "dual_ar":
        from neurobrix.core.flow.dual_ar import refuse_half_a_reference
        refuse_half_a_reference(given.get("reference_audio"), given.get("reference_text"))
    if given.get("reference_audio") and not given.get("reference_text") and mode == "audio" and _says_a_text_in_a_recorded_voice(model):
        raise MissingInput("--reference-text", f"{model.name} copies a voice from a recording and the words it says: pass "
                                               f"--reference-text, the words the recording says.")
    if given.get("task") == READ_ALOUD in voice_tasks(model.defaults) and not given.get("prompt"):
        raise MissingInput("--prompt", f"{model.name}: --task {READ_ALOUD} says one text as it is written: pass it with --prompt, "
                                       f"and no image, sound or conversation.")
    if given.get("task") and model.flow.get("type") == "encoder_decoder":
        tasks = stt_capabilities(model.family, model.cache_path, model.defaults, None)["tasks"]
        if given["task"] not in tasks:
            raise RefusedInput("--task", f"{model.name} has no task {given['task']!r}: it does {', '.join(tasks)}.")
    if wrong := refused_task(model.defaults, given):
        raise (RefusedInput if given.get(wrong[0]) else MissingInput)(FLAGS[wrong[0]], f"{model.name}: {wrong[1]}")
    if mode == "image" and model.family != "upscaler" and not _has_text(given):
        raise MissingInput("--prompt", f"{model.name}: --mode image needs a text prompt: pass --prompt.")
    if given.get("reference_guidance") is not None and _edits_an_image(model, {**given, "mode": mode}):
        from neurobrix.core.cfg_steps import reference_guidance_spec
        denoiser_ref = ((model.flow.get("image_gen") or {}).get("components") or {}).get("denoiser_with_reference")
        if denoiser_ref:
            spec = reference_guidance_spec(model.cache_path, denoiser_ref)
            if given["reference_guidance"] not in spec["formulas"]:
                raise RefusedInput(
                    "--reference-guidance",
                    f"{model.name}: unknown reference_guidance {given['reference_guidance']!r}; "
                    f"choose from {sorted(spec['formulas'])!r}.",
                )
    if wrong := (_speech_refused if _speaks_by_codes(model, given) else spoken_request.refused_value)(
            model.topology, model.cache_path, given):
        raise RefusedInput(FLAGS[wrong[0]], wrong[1])
    if model.family != "video" or any(given.get(name) for name in ("input_image", "image_path", "video", "video_path")):
        return
    from neurobrix.core.runtime.resolution.i2v_spec import image_required
    if image_required(model.cache_path, model.topology, model.name):
        raise MissingInput("--input-image", f"{model.name} makes a video from an image and none was given: pass "
                                            f"--input-image <file>.")


def _option_of() -> Dict[str, str]:
    out = {flag: option for option, flags in FLAGS.items() for flag in flags.split("/")}
    return {**out, "--voice": "speaker"}


#: The option a flag of the family files gives.
FLAG_OPTIONS = _option_of()


MULTI_OUTPUT_FAMILIES = frozenset({"image", "video"})


def renders_multiple_outputs(family: str) -> bool:
    """Whether `family` honours `-n` / `--num-images` by slicing n outputs from one shared seed."""
    return family in MULTI_OUTPUT_FAMILIES


def shared_multi_seed(explicit_seed, defaults: Optional[dict]) -> int:
    """Shared seed for `-n > 1`: request seed first, else container `defaults['seed']`, else a clock seed."""
    if explicit_seed is not None:
        return int(explicit_seed)
    if isinstance(defaults, dict) and defaults.get("seed") is not None:
        return int(defaults["seed"])
    return int(time.time() * 1e6) & 0x7FFFFFFF

_with_the_sounds_of_its_videos = with_the_sounds_of_its_videos


class OptionSpec(NamedTuple):
    """Declarative metadata for one request option in `FLAGS` (single source of truth for capabilities and docs)."""
    kind: str
    requirement: str
    default_key: Optional[str] = None
    static_choices: Optional[Tuple[str, ...]] = None
    conditional: bool = False
    condition: Optional[str] = None


#: Options accepted by `/v1/...` HTTP endpoints under a different JSON/form field name than their `FLAGS` key.
_HTTP_ALIASES: Dict[str, str] = {
    "thinking": "enable_thinking",
    "template_args": "chat_template_kwargs",
    "guidance_interval": "interval_guidance",
    "cfg": "guidance_scale",
    "cfg_2": "guidance_scale_2",
    "image_cfg": "image_guidance_scale",
    "speaker": "voice",
    "video_at": "input_video_at",
    "video_frames": "input_video_frames",
    "num_images": "n",
    "as_made": "stream",
    "phonemes": "input_type",
    "height": "size",
    "width": "size",
    "duplex_window": "window",
}
#: Options that are CLI-only or passed inside nested HTTP payloads (`messages`, `chat_template_kwargs`).
_CLI_OR_NESTED_ONLY = frozenset({"turns", "system", "chat_mode", "citations", "hallucinations", "clear_thinking", "duplex"})
#: Real `/v1/...` HTTP field name for each option in `FLAGS` (None when CLI-only or nested in messages/chat_template_kwargs).
API_FIELDS: Dict[str, Optional[str]] = {
    opt: (None if opt in _CLI_OR_NESTED_ONLY else _HTTP_ALIASES.get(opt, opt))
    for opt in FLAGS
}


#: Declarative catalog for every option in `FLAGS` (bijection enforced by unit tests).
OPTION_SPECS: Dict[str, OptionSpec] = {
    "prompt": OptionSpec("string", "Container reads a text prompt (all text/media families except transducer-only STT)."),
    "turns": OptionSpec("string", "Container family supports multi-turn text conversations."),
    "system": OptionSpec("string", "Container chat template writes a system turn or runtime/defaults.json declares system_prompt.", default_key="system_prompt"),
    "chat_mode": OptionSpec("boolean", "Container family supports toggling chat-template formatting."),
    "thinking": OptionSpec("boolean", "Container chat template declares enable_thinking.", default_key="enable_thinking"),
    "temperature": OptionSpec("number", "Container flow uses temperature sampling (sampling_contract.FLOW_SAMPLING)."),
    "top_k": OptionSpec("integer", "Container flow uses top-k sampling (sampling_contract.FLOW_SAMPLING)."),
    "top_p": OptionSpec("number", "Container flow uses top-p sampling (sampling_contract.FLOW_SAMPLING)."),
    "min_p": OptionSpec("number", "Container flow uses min-p sampling (sampling_contract.FLOW_SAMPLING)."),
    "repetition_penalty": OptionSpec("number", "Container flow uses repetition penalty (sampling_contract.FLOW_SAMPLING)."),
    "presence_penalty": OptionSpec("number", "Container flow uses presence penalty (sampling_contract.FLOW_SAMPLING)."),
    "documents": OptionSpec("object", "Container chat template declares a documents block."),
    "citations": OptionSpec("boolean", "Container chat template declares grounded citation controls.", conditional=True, condition="Active when --documents is passed."),
    "hallucinations": OptionSpec("boolean", "Container chat template declares hallucination controls.", conditional=True, condition="Active when --documents is passed."),
    "clear_thinking": OptionSpec("boolean", "Container chat template declares clear_thinking."),
    "reasoning_effort": OptionSpec("string", "Container chat template declares reasoning_effort."),
    "template_args": OptionSpec("object", "Container ships a chat template."),
    "rope_factor": OptionSpec("number", "Container declares YaRN long-context RoPE scaling in runtime/defaults.json."),
    "max_tokens": OptionSpec("integer", "Container flow decodes a token sequence (autoregressive, VLM, audio_llm, dual_ar, tts_llm, next_token_diffusion, encoder_decoder)."),
    "audio": OptionSpec("file_audio", "Container has an audio encoder or speech-to-speech input."),
    "input_image": OptionSpec("file_image", "Container has a vision encoder, VAE encoder, upscaler input, or image-to-video conditioning."),
    "last_image": OptionSpec("file_image", "Video container declares last-frame image conditioning."),
    "input_video": OptionSpec("file_video", "Container accepts an input video for visual understanding or upscaling."),
    "messages": OptionSpec("object", "Container supports structured multimodal conversations (VLM or audio_llm)."),
    "mask_image": OptionSpec("file_image", "Container accepts an inpainting, masked-start, or clip-folding mask."),
    "reference_image": OptionSpec("file_image", "Container accepts a reference image for masked editing or clip-folding video generation."),
    "video": OptionSpec("file_video", "Container supports video-to-video conditioning."),
    "video_at": OptionSpec("string", "Video container declares clip-conditioning placement.", static_choices=("start", "end"), conditional=True, condition="Active when --video is passed."),
    "video_frames": OptionSpec("integer", "Video container declares clip-conditioning frame count.", conditional=True, condition="Active when --video is passed."),
    "reference_audio": OptionSpec("file_audio", "Container supports voice cloning from a reference audio recording."),
    "reference_text": OptionSpec("string", "Container pairs a reference audio recording with its transcript.", conditional=True, condition="Active when --reference-audio is passed."),
    "speaker": OptionSpec("string", "Container declares named voices or a shipped voicepack.", default_key="voice"),
    "no_voice": OptionSpec("boolean", "Container uses next-token diffusion speech that can select voices automatically."),
    "exaggeration": OptionSpec("number", "Container uses speech-code TTS (flow.type='tts_llm')."),
    "tts_model": OptionSpec("string", "Container declares multiple language speech models."),
    "text_reading": OptionSpec("string", "Container declares multiple text-reading presets."),
    "language": OptionSpec("string", "Container declares selectable languages (STT language tokens, phoneme front-end, voice tasks, or multilingual TTS)."),
    "task": OptionSpec("string", "Container declares selectable tasks (encoder-decoder STT translate/transcribe or voice tasks)."),
    "steps": OptionSpec("integer", "Container runs iterative denoising steps or a diffusion vocoder.", default_key="num_inference_steps"),
    "cfg": OptionSpec("number", "Container runs classifier-free or embedded guidance.", default_key="guidance_scale"),
    "cfg_2": OptionSpec("number", "Diffusion container declares dual-denoiser CFG experts.", default_key="guidance_scale_2"),
    "image_cfg": OptionSpec("number", "Container supports three-pass image/video guidance or reference image editing.", default_key="image_guidance_scale", conditional=True, condition="Active when an image or video input is passed."),
    "reference_guidance": OptionSpec("string", "Multimodal container declares reference-image editing guidance formulas.", conditional=True, condition="Active when an image is passed in image mode."),
    "translate_prompt": OptionSpec("boolean", "Container declares prompt_translation in runtime/defaults.json."),
    "control_scale": OptionSpec("number", "Video container declares clip-folding control conditioning."),
    "height": OptionSpec("integer", "Container generates images or videos with configurable output height."),
    "width": OptionSpec("integer", "Container generates images or videos with configurable output width."),
    "num_frames": OptionSpec("integer", "Video container generates a configurable number of frames."),
    "fps": OptionSpec("number", "Video generator or visual container reads a frame rate."),
    "negative_prompt": OptionSpec("string", "Diffusion container runs multi-pass classifier-free guidance (guidance_mode='cfg' or guidances.classifier_free)."),
    "strength": OptionSpec("number", "Container supports noised-latent img2img, v2v, or masked-start denoising.", conditional=True, condition="Active when an input image, reference image, or input video is passed."),
    "speed": OptionSpec("number", "Phoneme TTS container supports adjustable speech speed."),
    "split_pattern": OptionSpec("string", "Phoneme TTS container splits text before phonemization."),
    "tagger": OptionSpec("string", "Phoneme TTS container declares part-of-speech taggers."),
    "phonemes": OptionSpec("boolean", "Container uses a phoneme TTS front-end."),
    "phonemes_only": OptionSpec("boolean", "Container uses a phoneme TTS front-end."),
    "as_made": OptionSpec("boolean", "TTS container supports incremental chunked audio streaming."),
    "word_timestamps": OptionSpec("boolean", "Container supports timed STT decoding or phoneme TTS word timing."),
    "output_format": OptionSpec("string", "STT container supports timed transcript output formats.", static_choices=("txt", "srt", "vtt", "tsv", "json", "all")),
    "temperature_increment_on_fallback": OptionSpec("number", "Container uses encoder-decoder STT fallback decoding."),
    "max_line_width": OptionSpec("integer", "STT container supports timed subtitle formatting."),
    "max_line_count": OptionSpec("integer", "STT container supports timed subtitle formatting."),
    "max_words_per_line": OptionSpec("integer", "STT container supports timed subtitle formatting."),
    "highlight_words": OptionSpec("boolean", "STT container supports timed word highlighting."),
    "num_images": OptionSpec("integer", "Container family supports multi-output batch generation (image or video)."),
    "pag_scale": OptionSpec("number", "Container declares skipped_attention guidance in runtime/defaults.json."),
    "guidance_type": OptionSpec("string", "Container declares selectable guidances in runtime/defaults.json."),
    "apg_mode": OptionSpec("string", "Container declares adaptive_projected guidance in runtime/defaults.json."),
    "stg_scale": OptionSpec("number", "Container declares skipped_attention guidance in runtime/defaults.json."),
    "stg_layers": OptionSpec("string", "Container declares skipped_attention guidance in runtime/defaults.json."),
    "step_spacing": OptionSpec("string", "Container declares selectable step_spacings in runtime/defaults.json."),
    "motion_score": OptionSpec("string", "Container declares motion_score presets in runtime/defaults.json."),
    "lora_path": OptionSpec("string_list", "Diffusion or image-generation container supports runtime LoRA adapters."),
    "lora_scale": OptionSpec("number", "Diffusion or image-generation container scales attached LoRA adapters.", conditional=True, condition="Active when --lora-path is passed."),
    "guidance_mode": OptionSpec("string", "Container declares classifier_free guidance modes in runtime/defaults.json."),
    "decoder": OptionSpec("string", "Container declares selectable decoders in runtime/defaults.json."),
    "scheduler": OptionSpec("string", "Container declares selectable schedulers in runtime/defaults.json."),
    "flow_shift": OptionSpec("number", "Container uses a flow-matching scheduler with configurable shift."),
    "style": OptionSpec("string", "Container declares style presets in runtime/defaults.json."),
    "cfg_normalization": OptionSpec("number", "Container declares cfg_normalization in runtime/defaults.json."),
    "cfg_truncation": OptionSpec("number", "Container declares cfg_truncation in runtime/defaults.json."),
    "guidance_interval": OptionSpec("string", "Container declares guidance_interval in runtime/defaults.json."),
    "outscale": OptionSpec("number", "Container belongs to the upscaler family."),
    "alpha_upsampler": OptionSpec("string", "Container belongs to the upscaler family.", static_choices=("realesrgan", "bicubic")),
    "ext": OptionSpec("string", "Container belongs to the upscaler family.", static_choices=("auto", "png", "jpg")),
    "tile": OptionSpec("integer", "Container belongs to the upscaler family."),
    "tile_pad": OptionSpec("integer", "Container belongs to the upscaler family."),
    "tile_overlap": OptionSpec("integer", "Container belongs to the upscaler family."),
    "pre_pad": OptionSpec("integer", "Container belongs to the upscaler family."),
    "patches_size": OptionSpec("integer", "Container belongs to the upscaler family."),
    "padding": OptionSpec("integer", "Container belongs to the upscaler family."),
    "pad_size": OptionSpec("integer", "Container belongs to the upscaler family."),
    "beam_size": OptionSpec("integer", "Container uses beam search (encoder_decoder, rnnt, or audio_llm)."),
    "best_of": OptionSpec("integer", "Container uses encoder-decoder STT decoding."),
    "patience": OptionSpec("number", "Container uses encoder-decoder STT beam search."),
    "length_penalty": OptionSpec("number", "Container uses encoder-decoder or audio_llm beam decoding."),
    "condition_on_previous_text": OptionSpec("boolean", "Container uses encoder-decoder STT decoding."),
    "compression_ratio_threshold": OptionSpec("number", "Container uses encoder-decoder STT decoding."),
    "logprob_threshold": OptionSpec("number", "Container uses encoder-decoder STT decoding."),
    "no_speech_threshold": OptionSpec("number", "Container uses encoder-decoder STT decoding."),
    "clip_timestamps": OptionSpec("string", "Container uses encoder-decoder STT decoding."),
    "hallucination_silence_threshold": OptionSpec("number", "Container uses encoder-decoder STT decoding."),
    "suppress_tokens": OptionSpec("string", "Container uses encoder-decoder STT decoding."),
    "carry_initial_prompt": OptionSpec("boolean", "Container uses encoder-decoder STT decoding."),
    "prepend_punctuations": OptionSpec("string", "Container uses encoder-decoder STT decoding."),
    "append_punctuations": OptionSpec("string", "Container uses encoder-decoder STT decoding."),
    "decoding_strategy": OptionSpec("string", "Container uses RNN-T transducer STT decoding."),
    "score_norm": OptionSpec("boolean", "Container uses RNN-T transducer STT decoding."),
    "softmax_temperature": OptionSpec("number", "Container uses RNN-T transducer STT decoding."),
    "maes_num_steps": OptionSpec("integer", "Container uses RNN-T transducer MAES decoding."),
    "maes_prefix_alpha": OptionSpec("integer", "Container uses RNN-T transducer MAES decoding."),
    "maes_expansion_gamma": OptionSpec("number", "Container uses RNN-T transducer MAES decoding."),
    "maes_expansion_beta": OptionSpec("integer", "Container uses RNN-T transducer MAES decoding."),
    "segment_gap_threshold": OptionSpec("integer", "Container uses RNN-T transducer STT decoding."),
    "ngram_lm_model": OptionSpec("string", "Container uses RNN-T transducer n-gram LM decoding."),
    "ngram_lm_alpha": OptionSpec("number", "Container uses RNN-T transducer n-gram LM decoding."),
    "image_tokens": OptionSpec("integer", "Container visual preprocessor accepts an image token budget.", conditional=True, condition="Active when an image input is passed."),
    "video_tokens": OptionSpec("integer", "Container visual preprocessor accepts a video token budget.", conditional=True, condition="Active when a video input is passed."),
    "image_min_pixels": OptionSpec("integer", "Container visual preprocessor accepts minimum image pixels.", conditional=True, condition="Active when an image input is passed."),
    "image_max_pixels": OptionSpec("integer", "Container visual preprocessor accepts maximum image pixels.", conditional=True, condition="Active when an image input is passed."),
    "video_min_pixels": OptionSpec("integer", "Container visual preprocessor accepts minimum video pixels.", conditional=True, condition="Active when a video input is passed."),
    "video_max_pixels": OptionSpec("integer", "Container visual preprocessor accepts maximum video pixels.", conditional=True, condition="Active when a video input is passed."),
    "max_slices": OptionSpec("integer", "Container visual preprocessor accepts a slice limit.", conditional=True, condition="Active when an image or video input is passed."),
    "sampled_frames": OptionSpec("integer", "Container video preprocessor accepts a sampled frame count.", conditional=True, condition="Active when a video input is passed."),
    "min_sampled_frames": OptionSpec("integer", "Container video preprocessor accepts a minimum sampled frame count.", conditional=True, condition="Active when a video input is passed."),
    "max_sampled_frames": OptionSpec("integer", "Container video preprocessor accepts a maximum sampled frame count.", conditional=True, condition="Active when a video input is passed."),
    "stack_frames": OptionSpec("integer", "Container video preprocessor accepts a frame-stacking factor.", conditional=True, condition="Active when a video input is passed."),
    "video_sound": OptionSpec("boolean", "Container video preprocessor hears the audio track of input videos.", conditional=True, condition="Active when a video input is passed."),
    "frame_sampling": OptionSpec("string", "Container video preprocessor accepts a frame sampling strategy.", conditional=True, condition="Active when a video input is passed."),
    "duplex": OptionSpec("boolean", "Container declares topology.json flow.duplex."),
    "duplex_window": OptionSpec("string", "Container declares topology.json flow.duplex.", static_choices=("off", "basic", "context")),
}


def _modes_accepting(
    model: Model,
    option: str,
    supported_modes: Tuple[str, ...],
    multimodal_strict: bool,
) -> Tuple[str, ...]:
    if not supported_modes:
        return ()
    if option == "strength":
        masked = _has_masked_start(model)
        return tuple(m for m in supported_modes if _starts_from_noised_latents(model, m) or masked)
    if not multimodal_strict:
        return supported_modes
    has_ref_edit = isinstance((model.flow.get("image_gen") or {}).get("reference"), Mapping)
    has_voice_tasks = bool(voice_tasks(model.defaults))
    accepted = []
    for mode in supported_modes:
        heard = mode in ("text", "audio") and option in ("speaker", "reference_audio") and has_voice_tasks
        edited = mode == "image" and has_ref_edit and option in ("input_image", "messages", "image_min_pixels", "image_max_pixels")
        sys_ok = option == "system" and "system_prompt" in model.defaults
        if mode in MODE_OPTIONS.get(option, (mode,)) or heard or edited or sys_ok:
            accepted.append(mode)
    return tuple(accepted)


def _probe_for_option(model: Model, option: str, opt_modes: Tuple[str, ...]) -> Dict[str, Any]:
    probe: Dict[str, Any] = {}
    if opt_modes:
        img_opts = ("lora_path", "lora_scale", "translate_prompt", "reference_guidance", "image_cfg")
        probe["mode"] = "image" if ("image" in opt_modes and option in img_opts) else opt_modes[0]
    if option == "system" and "chat_mode" not in model.defaults:
        probe["chat_mode"] = True
    if option == "negative_prompt":
        probe["negative_prompt"] = "probe"
    elif option in ("citations", "hallucinations"):
        probe["documents"] = ["probe"]
    elif option == "lora_scale":
        probe["lora_path"] = "probe"
    elif option in ("video_at", "video_frames"):
        probe["video"] = "probe"
    elif option == "reference_guidance":
        probe["input_image"] = "probe"
    elif option == "image_cfg":
        if _is_told_a_video(model):
            probe["video"] = "probe"
        elif _edits_an_image(model, {**probe, "input_image": "probe"}) or _takes_an_image(model, {}) or _takes_a_last_image(model, {}):
            probe["input_image"] = "probe"
    elif option == "reference_text" and _says_a_text_in_a_recorded_voice(model):
        probe["reference_audio"] = "probe"
    elif option == "language":
        for task_name, takes_lang in voice_tasks(model.defaults).items():
            if takes_lang:
                probe["task"] = task_name
                break
    elif option in DETAIL and model.vlm:
        senses = DETAIL[option].senses
        if IMAGE in senses:
            probe["input_image"] = "probe"
        if VIDEO in senses:
            probe["input_video"] = "probe"
    return probe


def _coerce_default(val: Any, kind: str) -> Any:
    if val is None or isinstance(val, dict):
        return None
    if kind == "string":
        if isinstance(val, (list, tuple)):
            return ",".join(str(x) for x in val) if val else None
        return str(val) if isinstance(val, (str, int, float)) and not isinstance(val, bool) else None
    if kind == "boolean":
        return val if isinstance(val, bool) else None
    if kind == "integer":
        return val if isinstance(val, int) and not isinstance(val, bool) else None
    if kind == "number":
        return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None
    if kind == "string_list":
        return [str(x) for x in val] if isinstance(val, (list, tuple)) else ([val] if isinstance(val, str) else None)
    return val if isinstance(val, (bool, int, float, str, list)) else None


def _raw_option_default(model: Model, option: str, spec: OptionSpec, controls: Mapping[str, Any]) -> Any:
    defs, flow = model.defaults, model.flow
    if option == "steps":
        return (defs.get("steps") if defs.get("steps") is not None else defs.get("num_inference_steps")
                if defs.get("num_inference_steps") is not None else (flow.get("image_gen") or {}).get("steps")
                if (flow.get("image_gen") or {}).get("steps") is not None else ((flow.get("speech") or {}).get("vocoder") or {}).get("n_timesteps"))
    if option == "speaker":
        return defs.get("voice") or (controls.get("voices") or {}).get("default") or (flow.get("speech") or {}).get("default_speaker")
    if option == "beam_size":
        return defs.get("beam_size") or defs.get("num_beams") or (defs.get("search") or {}).get("beam_size")
    if option == "thinking":
        t_def = (controls.get("thinking") or {}).get("default")
        return t_def if t_def is not None else defs.get("enable_thinking")
    if option == "language":
        return defs.get("language") or defs.get("phoneme_lang")
    if option == "tts_model":
        return (flow.get("multilingual") or {}).get("default_model")
    if option == "decoding_strategy":
        return (defs.get("search") or {}).get("strategy")
    if option == "frame_sampling":
        return (_visual_block(model, VIDEO) or {}).get("frame_sampling")
    nested = {
        "scheduler": (defs.get("schedulers") or {}).get("default") if isinstance(defs.get("schedulers"), Mapping) else None,
        "decoder": (defs.get("decoders") or {}).get("default") if isinstance(defs.get("decoders"), Mapping) else None,
        "guidance_type": (defs.get("guidances") or {}).get("default") if isinstance(defs.get("guidances"), Mapping) else None,
        "guidance_mode": (defs.get("guidances") or {}).get("default") if isinstance(defs.get("guidances"), Mapping) else None,
        "apg_mode": ((defs.get("guidances") or {}).get("adaptive_projected") or {}).get("axes") if isinstance((defs.get("guidances") or {}).get("adaptive_projected"), Mapping) else None,
        "step_spacing": (defs.get("step_spacings") or {}).get("default") if isinstance(defs.get("step_spacings"), Mapping) else None,
        "motion_score": (defs.get("motion_score") or {}).get("default") if isinstance(defs.get("motion_score"), Mapping) else None,
    }
    if option in nested:
        return nested[option]
    return defs.get(spec.default_key or option)


def _speaker_choices(model: Model, controls: Mapping[str, Any]) -> Optional[list]:
    items = (controls.get("voices") or {}).get("items") or []
    if items:
        return [str(v["id"]) if isinstance(v, Mapping) and "id" in v else str(v) for v in items]
    speech = model.flow.get("speech") or {}
    if isinstance(speech.get("speakers"), Mapping) and speech["speakers"]:
        return sorted(str(s) for s in speech["speakers"].keys())
    if isinstance(speech.get("speakers"), (list, tuple)) and speech["speakers"]:
        return [str(s) for s in speech["speakers"]]
    if isinstance(speech.get("speaker_by_language"), Mapping) and speech["speaker_by_language"]:
        return sorted({str(v) for v in speech["speaker_by_language"].values()})
    prefix = speech.get("speaker_constants")
    const_path = model.cache_path / "runtime" / "speech_constants.safetensors"
    if prefix and const_path.is_file():
        from neurobrix.nbx.weight_presence import read_safetensors_header
        header, _ = read_safetensors_header(str(const_path))
        declared = sorted({k.split(".")[1] for k in header if k.startswith(f"{prefix}.") and "." in k})
        if declared and declared != ["default"]:
            return declared
    return None


def _diffusion_choices(model: Model, option: str) -> Optional[list]:
    defs = model.defaults
    guidances = defs.get("guidances") if isinstance(defs.get("guidances"), Mapping) else {}
    if option == "style" and isinstance(defs.get("styles"), (list, tuple)):
        return [str(e["name"]) for e in defs["styles"] if isinstance(e, Mapping) and "name" in e] or None
    if option == "decoder" and isinstance(defs.get("decoders"), Mapping):
        ch = defs["decoders"].get("choices")
        return [str(c) for c in ch] if isinstance(ch, (list, tuple)) and ch else None
    if option == "scheduler" and isinstance(defs.get("schedulers"), Mapping):
        return sorted(str(k) for k, v in defs["schedulers"].items() if k != "default" and isinstance(v, Mapping)) or None
    if option == "guidance_mode" and isinstance(guidances.get("classifier_free"), Mapping):
        return ["classifier_free", "embedded"]
    if option == "guidance_type" and guidances:
        return sorted({"classifier_free", *(k for k in ("adaptive_projected", "skipped_attention") if isinstance(guidances.get(k), Mapping))})
    if option == "apg_mode" and isinstance(guidances.get("adaptive_projected"), Mapping):
        axes = guidances["adaptive_projected"].get("axes_choices")
        return sorted(str(k) for k in axes.keys()) if isinstance(axes, Mapping) else None
    if option == "step_spacing" and isinstance(defs.get("step_spacings"), Mapping):
        return ["linear_quadratic", "scheduler"] if isinstance(defs["step_spacings"].get("linear_quadratic"), Mapping) else None
    if option == "reference_guidance":
        denoiser_ref = ((model.flow.get("image_gen") or {}).get("components") or {}).get("denoiser_with_reference")
        if denoiser_ref:
            from neurobrix.core.cfg_steps import reference_guidance_spec
            return sorted(str(k) for k in reference_guidance_spec(model.cache_path, denoiser_ref)["formulas"])
    return None


def _option_choices(model: Model, option: str, spec: OptionSpec, controls: Mapping[str, Any]) -> Optional[list]:
    if spec.static_choices is not None:
        return list(spec.static_choices)
    if option in ("style", "decoder", "scheduler", "guidance_mode", "guidance_type", "apg_mode", "step_spacing", "reference_guidance"):
        return _diffusion_choices(model, option)
    if option == "speaker":
        return _speaker_choices(model, controls)
    if option == "language":
        langs = (controls.get("stt") or {}).get("languages") or (controls.get("speech") or {}).get("languages") or []
        if langs:
            return list(langs)
        vt_langs = sorted({str(lang) for ls in voice_tasks(model.defaults).values() for lang in ls})
        return vt_langs or None
    if option == "task":
        vt = voice_tasks(model.defaults)
        return sorted(str(k) for k in vt.keys()) if vt else (list((controls.get("stt") or {}).get("tasks") or []) or None)
    if option == "decoding_strategy" and model.flow.get("type") == "rnnt":
        return ["beam", "greedy", "maes"] if isinstance(model.defaults.get("search"), Mapping) else ["greedy"]
    if option == "frame_sampling":
        block = _visual_block(model, VIDEO)
        ch = block.get("frame_sampling_choices") if isinstance(block, Mapping) else None
        return sorted(str(k) for k in ch.keys()) if isinstance(ch, Mapping) else None
    speech_fields = {"tts_model": "speech_models", "text_reading": "text_readings", "tagger": "taggers"}
    if option in speech_fields:
        return list((controls.get("speech") or {}).get(speech_fields[option]) or []) or None
    return None


_TEMPLATE_OPTIONS = frozenset({
    "system", "thinking", "documents", "citations", "hallucinations",
    "clear_thinking", "reasoning_effort", "template_args",
})


def _denoisers_declare_cfg_formula(model: Model) -> bool:
    import json
    loop = list(((model.flow.get("loop") or {}).get("components") or ()))
    if not loop:
        return False
    for comp in loop:
        p = Path(model.cache_path) / "components" / comp / "profile.json"
        if not p.is_file():
            return False
        cfg = (json.loads(p.read_text(encoding="utf-8")).get("config") or {})
        if cfg.get("guidance_mode") == "cfg" and "cfg_formula" not in cfg:
            return False
    return True


def _eval_container_option(
    model: Model,
    option: str,
    opt_modes: Tuple[str, ...],
    spec: OptionSpec,
    controls: Mapping[str, Any],
    chat_template_text: str = "",
) -> Tuple[bool, Optional[str]]:
    if option == "negative_prompt":
        if not _denoisers_declare_cfg_formula(model):
            supported = bool(controls.get("negative_prompt"))
            return supported, (None if supported else spec.requirement)
        supported = bool(CONTAINER["negative_prompt"](model, _probe_for_option(model, option, opt_modes)))
        return supported, (None if supported else spec.requirement)
    if option == "cfg_2" and "boundary_ratio" not in model.defaults:
        return False, spec.requirement
    if option == "language" and model.family == "audio_llm" and "stt_language_text" not in model.defaults:
        return False, spec.requirement
    if option in _TEMPLATE_OPTIONS and not (model.cache_path / "modules" / "tokenizer" / "tokenizer_config.json").is_file():
        if option == "thinking":
            supported = bool((controls.get("thinking") or {}).get("supported"))
        elif option == "system":
            supported = "system_prompt" in model.defaults or ("system" in chat_template_text)
        elif option == "template_args":
            supported = bool(chat_template_text)
        else:
            from neurobrix.core.module.tokenizer.chat_template import declared_kwargs
            kw = declared_kwargs(chat_template_text, strict=True) if chat_template_text else []
            supported = ("controls" if option in ("citations", "hallucinations") else option) in kw
        return supported, (None if supported else spec.requirement)
    supported = bool(CONTAINER[option](model, _probe_for_option(model, option, opt_modes)))
    return supported, (None if supported else spec.requirement)


def describe_request_options(
    model: Model,
    *,
    supported_modes: Tuple[str, ...],
    controls: Mapping[str, Any],
    chat_template_text: str = "",
) -> Dict[str, Dict[str, Any]]:
    """Declarative table of every option in `FLAGS` for `model`: whether it is read, why not when unsupported,
    its CLI flag, served HTTP API field, kind, applicable modes, container default, and closed choices.
    Uses the exact same family contract and `CONTAINER` predicates as `settle()`."""
    fam_cfg = get_family_config(model.family)
    inputs = fam_cfg.get("inputs") or {}
    declared = {FLAG_OPTIONS[f] for f in declared_flags([inputs.get("required"), inputs.get("optional")])}
    mm_strict = bool((fam_cfg.get("modes") or {}).get("multimodal_strict"))
    out: Dict[str, Dict[str, Any]] = {}
    for option, cli_flag in FLAGS.items():
        spec = OPTION_SPECS[option]
        if option not in declared:
            supported, opt_modes, reason = False, (), f"Family '{model.family}' does not declare {cli_flag}."
        else:
            opt_modes = _modes_accepting(model, option, supported_modes, mm_strict)
            if option == "strength":
                supported = bool(opt_modes) or (not supported_modes and (_starts_from_noised_latents(model, None) or _has_masked_start(model)))
                reason = None if supported else spec.requirement
            elif supported_modes and not opt_modes:
                supported, reason = False, f"No supported mode of this container reads {cli_flag}."
            elif option in CONTAINER:
                supported, reason = _eval_container_option(model, option, opt_modes, spec, controls, chat_template_text)
            else:
                supported, reason = True, None
        raw_def = _raw_option_default(model, option, spec, controls) if supported else None
        out[option] = {
            "cli_flag": cli_flag,
            "api_field": API_FIELDS.get(option),
            "kind": spec.kind,
            "supported": supported,
            "conditional": bool(spec.conditional),
            "condition": spec.condition if (supported and spec.conditional) else None,
            "reason": reason,
            "modes": list(opt_modes) if supported else [],
            "default": _coerce_default(raw_def, spec.kind) if supported else None,
            "choices": _option_choices(model, option, spec, controls) if supported else None,
        }
    return out
