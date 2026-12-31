"""Guard 1 (porte_perd_une_option): FLAGS <-> config/families/*.yml parity and EVERY flag through the real doors.

Covers the recurring family (7 lessons: #3840, #3841, #3847, #3857, #3860, #3863):
- Bidirectional parity: every option in `request_options.FLAGS` is declared in `config/families/*.yml` and vice versa.
- Every option in `request_options.FLAGS` passes through the REAL door functions and is read back at the exit:
  1. Door 1 (`run`): `cli.commands.run.settle_request`
  2. Door 2 (`--turns`): `cli.commands.run.settle_request` with `--turns` + every LLM option
  3. Door 3 (warm client + server): `cli.commands.run._attach_optional_warm_kwargs` (incl. `seed`) and `InferenceEngine._settle`
  4. Door 4 (HTTP conversation / served API): `serving.openai_api.routes._what_the_model_reads`
  5. Door 5 (batch): `InferenceEngine._settle` + `InferenceEngine.batchable`
- Any option a door does not carry via `_attach_optional_warm_kwargs` is explicitly named with its reason.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import sys

from neurobrix.cli.commands import run
from neurobrix.core.runtime.request_options import FLAGS, SERVED, Model
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.openai_api import routes
from tests.unit.runtime.test_an_option_the_model_does_not_read_is_ignored import LLM, TOLD, WAN, _container, _diffusion

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import lesson_guards  # noqa: E402

_INV_SERVED = {v: k for k, v in SERVED.items() if k != "interval_guidance"}

_RICH_TEMPLATE = (
    "{% if documents %}{{ documents }}{% endif %}"
    "{% if controls %}{{ controls }}{% endif %}"
    "{% if enable_thinking %}<think>{% endif %}"
    "{% if clear_thinking %}{% endif %}"
    "{% if reasoning_effort %}{% endif %}"
    "{{ messages }}"
)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _build_models(tmp_path: Path) -> dict[str, Model]:
    """Build minimal fake containers covering every capability predicate in `request_options.CONTAINER`."""
    llm = _container(
        tmp_path / "llm",
        "llm",
        LLM,
        template=_RICH_TEMPLATE,
        defaults={
            "max_context": 4096,
            "max_tokens": 128,
            "chat_mode": True,
            "lm_config": {
                "max_position_embeddings": 4096,
                "rope_theta": 10000.0,
                "long_context": {
                    "method": "yarn",
                    "original_max_position_embeddings": 4096,
                    "steps": [{"factor": 2.0, "window": 8192}, {"factor": 4.0, "window": 16384}],
                    "component": "decoder",
                    "inv_freq": "inv_freq",
                    "scale_ops": ["op0", "op1"],
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                },
            },
        },
    )

    img = _diffusion(
        tmp_path / "img",
        "image",
        components=("vae_encoder",),
        denoiser={"masked_start": {"mask": "m", "reference": "r"}},
        defaults={
            "height": 512,
            "width": 512,
            "strength": 0.75,
            "guidance_scale": 7.5,
            "num_inference_steps": 20,
            "cfg_normalization": 1.0,
            "cfg_truncation": 1.0,
            "guidance_interval": {"start": 0.0, "end": 1.0},
            "guidances": {
                "default": "classifier_free",
                "classifier_free": {"default": "standard"},
                "skipped_attention": {"default": 0.0},
            },
            "decoders": {"default": "vae"},
            "schedulers": {"default": "euler"},
            "styles": ["photographic"],
        },
    )
    _write_json(
        img.cache_path / "components" / "denoiser" / "graph.json",
        {"inputs": [{"name": "latent_model_input"}, {"name": "mask"}], "tensors": {}},
    )
    _write_json(
        img.cache_path / "modules" / "scheduler" / "scheduler_config.json",
        {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": False},
    )

    vid = _container(
        tmp_path / "vid",
        "video",
        {"type": "iterative_process", "loop": {"components": ["denoiser", "denoiser_2"]}},
        components=("vae_encoder", "denoiser", "denoiser_2"),
        defaults={
            "height": 480,
            "width": 832,
            "num_frames": 17,
            "fps": 16,
            "strength": 0.75,
            "guidance_scale": 5.0,
            "guidance_scale_2": 5.0,
            "boundary_ratio": 0.875,
            "num_inference_steps": 20,
            "guidances": {
                "default": "adaptive_projected",
                "adaptive_projected": {"default": "off"},
                "skipped_attention": {"default": 0.0},
            },
            "step_spacings": {"default": "linear"},
            "motion_score": {"default": 4},
            "schedulers": {"default": "euler"},
        },
    )
    vid.topology["components"]["denoiser"]["role"] = "denoiser"
    vid.topology["components"]["denoiser_2"]["role"] = "denoiser_low_noise"
    _write_json(
        vid.cache_path / "components" / "denoiser" / "profile.json",
        {"config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}},
    )
    _write_json(
        vid.cache_path / "components" / "denoiser_2" / "profile.json",
        {"config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}},
    )

    vid_told = _diffusion(
        tmp_path / "vid_told",
        "video",
        components=("vae_encoder",),
        denoiser={
            "i2v_latent_conditioning": {**WAN, **TOLD, "image_required": False},
            "image_guidance_schedule": "opensora_oscillation_10_ramp",
        },
        defaults={"height": 480, "width": 832, "num_frames": 17, "fps": 16, "strength": 0.75, "guidance_scale": 5.0, "num_inference_steps": 20},
    )

    vid_clip = _diffusion(
        tmp_path / "vid_clip",
        "video",
        components=("vae_encoder",),
        denoiser={
            "clip_latent_conditioning": {
                "places": ["start"],
                "frames": [8],
                "latent_frames": [2],
                "restore_latents": True,
                "image_guidance_schedule": "opensora_oscillation_10",
                "fit": {"mode": "resize"},
            },
        },
        defaults={"height": 480, "width": 832, "num_frames": 17, "fps": 16, "strength": 0.75, "guidance_scale": 5.0, "num_inference_steps": 20},
    )

    vid_vace = _diffusion(
        tmp_path / "vid_vace",
        "video",
        components=("vae_encoder",),
        denoiser={
            "vace_control_conditioning": {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1},
            "vace_layers": [0, 2],
        },
        defaults={"height": 480, "width": 832, "num_frames": 17, "fps": 16, "guidance_scale": 5.0, "num_inference_steps": 20},
    )

    tts_phoneme = _container(
        tmp_path / "tts_ph",
        "tts",
        {
            "type": "tts_flow",
            "text_front_end": {
                "brick": "misaki",
                "versions": {"misaki": "0.9.4", "espeak_ng": "1.51"},
                "languages": ["a"],
                "split_pattern": "\\n+",
                "max_phonemes": 510,
                "cut_marks": ["."],
                "cut_closers": [")"],
                "chunk_chars": 400,
                "tagger": "pos_tagger",
            },
        },
        defaults={"voices": ["af_heart"], "num_inference_steps": 10, "guidance_scale": 3.0},
    )

    tts_llm = _container(
        tmp_path / "tts_llm",
        "tts",
        {
            "type": "tts_llm",
            "stages": [{"role": "speaker_embedding", "component": "ve"}, {"role": "speech_lm", "component": "lm"}],
            "speech": {"components": {"speaker_encoder": "ve", "speech_tokenizer": "s3_encoder"}},
            "multilingual": {
                "default_model": "multilingual",
                "models": {"multilingual": {"speech_lm": "lm", "cond_encoder": "cond"}},
                "tokenizer": "tokenizer", "dropped_last_tokens": 0, "languages": ["en"], "default_language": "en",
            },
        },
        components=("ve", "s3_encoder", "lm", "cond"),
        defaults={"voices": ["af_heart"], "max_tokens": 256, "min_p": 0.05, "num_inference_steps": 10, "guidance_scale": 3.0},
    )
    _write_json(
        tts_llm.cache_path / "modules" / "tokenizer" / "tokenizer_config.json",
        {
            "language_rules": {
                "languages": ["en"],
                "steps": {},
                "alternatives": {
                    "literal": {"models": ["multilingual"], "capitalize_first": False, "lowercase": False, "steps": {}, "before_unicode_form": []},
                },
            }
        },
    )

    tts_dar = _container(
        tmp_path / "tts_dar",
        "tts",
        {
            "type": "dual_ar",
            "dual_ar": {"reference": {"component": "ref_enc"}},
        },
        components=("ref_enc",),
        defaults={"voices": ["af_heart"], "max_tokens": 256, "num_inference_steps": 10},
    )

    tts_ntd = _container(
        tmp_path / "tts_ntd",
        "tts",
        {"type": "next_token_diffusion", "next_token_diffusion": {"components": {"acoustic_encoder": "ac"}}},
        components=("ac",),
        defaults={"voices": ["af_heart"], "max_tokens": 256, "num_inference_steps": 10},
    )

    stt_ed = _container(
        tmp_path / "stt_ed",
        "stt",
        {"type": "encoder_decoder"},
        defaults={"language_tokens": {"en": 50259, "fr": 50265}, "max_tokens": 256},
    )
    _write_json(
        stt_ed.cache_path / "modules" / "tokenizer" / "tokenizer.json",
        {"added_tokens": [{"id": 50358, "content": "<|translate|>", "special": True}, {"id": 50359, "content": "<|transcribe|>", "special": True}]},
    )

    stt_rnnt = _container(
        tmp_path / "stt_rnnt",
        "stt",
        {"type": "rnnt"},
        defaults={"max_tokens": 256},
    )

    upscaler = _container(
        tmp_path / "upscaler",
        "upscaler",
        {"type": "image_upscale"},
        defaults={"scale": 4, "fps": 24},
    )

    vlm = _container(
        tmp_path / "vlm",
        "vlm",
        {"type": "autoregressive", "vlm": {"vision_component": "vision_encoder", "video": True, "audio": True, "prompt_order": ["image", "audio", "text"],
                                              "video_with_sound": {"method": "by_second", "seconds": 1, "stack_frames": 1, "max_frames": 64, "separator": "",
                                                                   "max_slice_nums": 1, "use_image_id": False,
                                                                   "mosaic": {"line_width": 1, "line_color": [0, 0, 0], "background": [0, 0, 0], "resample": "bicubic"},
                                                                   "without_sound": "video_alone"}}},
        template=_RICH_TEMPLATE,
        processor={
            "type": "native_patch_grid",
            "video": {"type": "native_patch_grid_video", "fps": 2, "frame_sampling": "fps_interval_middle",
                      "frame_sampling_choices": {"uniform": "fps_interval_middle", "sequence": "fps_interval_edges"}},
            "image": {},
        },
        defaults={"max_context": 4096, "max_tokens": 128, "fps": 2, "prompt_template": None},
    )
    vlm_tokens = _container(
        tmp_path / "vlm_tokens",
        "vlm",
        {"type": "autoregressive", "vlm": {"vision_component": "vision_encoder", "video": True}},
        template=_RICH_TEMPLATE,
        processor={"type": "patch_pos_grid", "max_soft_tokens_choices": [70, 140],
                   "video": {"type": "patch_pos_grid", "max_soft_tokens_choices": [70, 140]}},
        defaults={"max_context": 4096, "max_tokens": 128},
    )
    vlm_slice = _container(
        tmp_path / "vlm_slice",
        "vlm",
        {"type": "autoregressive", "vlm": {"vision_component": "vision_encoder"}},
        template=_RICH_TEMPLATE,
        processor={"type": "minicpm_adaptive_slice"},
        defaults={"max_context": 4096, "max_tokens": 128},
    )

    mm_edit = _container(
        tmp_path / "mm_edit",
        "multimodal",
        {
            "type": "vlm",
            "vlm": {"vision_component": "vis", "image_variable": "global.visual", "prompt_variable": "global.prompt"},
            "image_gen": {
                "components": {"condition_lm": "lm", "connector": "conn", "denoiser": "den", "denoiser_with_reference": "den_ref", "vae": "vae", "vae_encoder": "enc"},
                "reference": {"picture": "first", "seen_by_condition_lm": True, "size": "from_reference"},
                "input_pixels": 451584,
            },
        },
        components=("den_ref",),
        defaults={
            "num_inference_steps": 5, "guidance_scale": 5.0, "image_guidance_scale": 2.0,
            "reference_guidance": "image_then_text", "height": 512, "width": 512,
            "prompt_translation": {"when": "holds_chinese", "prefix": "Translate:", "max_new_tokens": 128, "by": "condition_lm"},
        },
    )
    _write_json(
        mm_edit.cache_path / "components" / "den_ref" / "profile.json",
        {"config": {"reference_guidance": {"active_above": 1.0, "passes": ["none", "image", "text", "both"],
                                           "formulas": {"image_then_text": "u + gi (i - u) + gt (f - i)", "image_only": "u + gi (i - u)"},
                                           "default": "image_then_text"}}},
    )
    mm_duplex = _container(
        tmp_path / "mm_duplex",
        "multimodal",
        {
            "type": "vlm",
            "vlm": {"vision_component": "vis", "image_variable": "global.visual", "prompt_variable": "global.prompt"},
            "duplex": {"components": {"audio_encoder": "apm_stream"}},
        },
        defaults={"max_context": 4096, "max_tokens": 128},
    )
    return {
        "mm_edit": mm_edit,
        "mm_duplex": mm_duplex,
        "llm": llm,
        "image": img,
        "video": vid,
        "vid_told": vid_told,
        "vid_clip": vid_clip,
        "vid_vace": vid_vace,
        "tts_phoneme": tts_phoneme,
        "tts_llm": tts_llm,
        "tts_dar": tts_dar,
        "tts_ntd": tts_ntd,
        "stt_ed": stt_ed,
        "stt_rnnt": stt_rnnt,
        "upscaler": upscaler,
        "vlm": vlm,
        "vlm_tokens": vlm_tokens,
        "vlm_slice": vlm_slice,
    }


def _option_cases(tmp_path: Path) -> dict[str, tuple[str, object, dict]]:
    """Map EVERY option in `request_options.FLAGS` to `(model_key, value, extra_context)`."""
    img_f = str(tmp_path / "in.png")
    mask_f = str(tmp_path / "mask.png")
    vid_f = str(tmp_path / "in.mp4")
    (tmp_path / "in.mp4").write_bytes(b"")
    aud_f = str(tmp_path / "in.wav")
    lora_f = str(tmp_path / "adapter.safetensors")
    lm_f = str(tmp_path / "lm.arpa")
    turns_f = tmp_path / "turns.json"
    turns_f.write_text(json.dumps(["first turn", "second turn"]), encoding="utf-8")

    return {
        # LLM / chat / template / long-context
        "prompt": ("llm", "hello", {}),
        "turns": ("llm", str(turns_f), {}),
        "system": ("llm", "be brief", {"prompt": "hi"}),
        "chat_mode": ("llm", True, {"prompt": "hi"}),
        "thinking": ("llm", True, {"prompt": "hi"}),
        "temperature": ("llm", 0.4, {"prompt": "hi"}),
        "top_k": ("llm", 40, {"prompt": "hi"}),
        "top_p": ("llm", 0.9, {"prompt": "hi"}),
        "min_p": ("tts_llm", 0.05, {"prompt": "hi"}),
        "repetition_penalty": ("llm", 1.1, {"prompt": "hi"}),
        "presence_penalty": ("llm", 0.2, {"prompt": "hi"}),
        "documents": ("llm", [{"text": "doc"}], {"prompt": "hi"}),
        "citations": ("llm", True, {"prompt": "hi", "documents": [{"text": "doc"}]}),
        "hallucinations": ("llm", True, {"prompt": "hi", "documents": [{"text": "doc"}]}),
        "clear_thinking": ("llm", True, {"prompt": "hi"}),
        "reasoning_effort": ("llm", "high", {"prompt": "hi"}),
        "template_args": ("llm", ["foo=bar"], {"prompt": "hi"}),
        "rope_factor": ("llm", 2.0, {"prompt": "hi"}),
        "max_tokens": ("llm", 64, {"prompt": "hi"}),
        # VLM / multimodal media
        "messages": ("vlm", [{"role": "user", "content": "hi"}], {}),
        "input_video": ("vlm", vid_f, {"prompt": "describe"}),
        "image_tokens": ("vlm_tokens", 70, {"prompt": "describe", "input_image": img_f}),
        "video_tokens": ("vlm_tokens", 70, {"prompt": "describe", "input_video": vid_f}),
        "image_min_pixels": ("vlm", 3136, {"prompt": "describe", "input_image": img_f}),
        "image_max_pixels": ("vlm", 100000, {"prompt": "describe", "input_image": img_f}),
        "video_min_pixels": ("vlm", 3136, {"prompt": "describe", "input_video": vid_f}),
        "video_max_pixels": ("vlm", 100000, {"prompt": "describe", "input_video": vid_f}),
        "max_slices": ("vlm_slice", 4, {"prompt": "describe", "input_image": img_f}),
        "sampled_frames": ("vlm", 6, {"prompt": "describe", "input_video": vid_f}),
        "min_sampled_frames": ("vlm", 4, {"prompt": "describe", "input_video": vid_f}),
        "max_sampled_frames": ("vlm", 16, {"prompt": "describe", "input_video": vid_f}),
        "stack_frames": ("vlm", 2, {"prompt": "describe", "input_video": vid_f}),
        "video_sound": ("vlm", True, {"prompt": "describe", "input_video": vid_f}),
        "frame_sampling": ("vlm", "uniform", {"prompt": "describe", "input_video": vid_f}),
        "audio": ("stt_ed", aud_f, {}),
        # Image generation
        "input_image": ("image", img_f, {"prompt": "edit"}),
        "mask_image": ("image", mask_f, {"prompt": "inpaint", "input_image": img_f}),
        "reference_image": ("image", img_f, {"prompt": "ref"}),
        "steps": ("image", 12, {"prompt": "cat"}),
        "cfg": ("image", 6.5, {"prompt": "cat"}),
        "height": ("image", 512, {"prompt": "cat"}),
        "width": ("image", 512, {"prompt": "cat"}),
        "negative_prompt": ("image", "blurry", {"prompt": "cat"}),
        "strength": ("image", 0.6, {"prompt": "cat", "input_image": img_f}),
        "num_images": ("image", 2, {"prompt": "cat"}),
        "pag_scale": ("image", 2.5, {"prompt": "cat"}),
        "guidance_mode": ("image", "standard", {"prompt": "cat"}),
        "decoder": ("image", "vae", {"prompt": "cat"}),
        "scheduler": ("image", "euler", {"prompt": "cat"}),
        "flow_shift": ("image", 3.0, {"prompt": "cat"}),
        "style": ("image", "photographic", {"prompt": "cat"}),
        "cfg_normalization": ("image", 1.0, {"prompt": "cat"}),
        "cfg_truncation": ("image", 0.8, {"prompt": "cat"}),
        "guidance_interval": ("image", "0.1,0.9", {"prompt": "cat"}),
        # Video generation
        "last_image": ("vid_told", img_f, {"prompt": "move", "input_image": img_f}),
        "video": ("video", vid_f, {"prompt": "continue"}),
        "video_at": ("vid_clip", 0.5, {"prompt": "continue", "video": vid_f}),
        "video_frames": ("vid_clip", 8, {"prompt": "continue", "video": vid_f}),
        "cfg_2": ("video", 4.5, {"prompt": "move"}),
        "image_cfg": ("vid_told", 1.5, {"prompt": "move", "input_image": img_f}),
        "reference_guidance": ("mm_edit", "image_only", {"mode": "image", "prompt": "edit", "input_image": img_f}),
        "translate_prompt": ("mm_edit", True, {"mode": "image", "prompt": "edit"}),
        "control_scale": ("vid_vace", 0.8, {"prompt": "move"}),
        "num_frames": ("video", 17, {"prompt": "move"}),
        "fps": ("video", 16, {"prompt": "move"}),
        "guidance_type": ("video", "apg", {"prompt": "move"}),
        "apg_mode": ("video", "on", {"prompt": "move"}),
        "stg_scale": ("video", 1.2, {"prompt": "move"}),
        "stg_layers": ("video", "14", {"prompt": "move"}),
        "step_spacing": ("video", "linear", {"prompt": "move"}),
        "motion_score": ("video", "7", {"prompt": "move"}),
        "lora_path": ("video", lora_f, {"prompt": "move"}),
        "lora_scale": ("video", 0.75, {"prompt": "move", "lora_path": lora_f}),
        # TTS / speech
        "reference_audio": ("tts_llm", aud_f, {"prompt": "say hi"}),
        "reference_text": ("tts_dar", "ref words", {"prompt": "say hi", "reference_audio": aud_f}),
        "speaker": ("tts_phoneme", "af_heart", {"prompt": "say hi"}),
        "no_voice": ("tts_ntd", True, {"prompt": "say hi"}),
        "exaggeration": ("tts_llm", 0.7, {"prompt": "say hi"}),
        "tts_model": ("tts_llm", "multilingual", {"prompt": "say hi"}),
        "text_reading": ("tts_llm", "literal", {"prompt": "say hi", "tts_model": "multilingual"}),
        "language": ("stt_ed", "en", {"audio": aud_f}),
        "task": ("stt_ed", "transcribe", {"audio": aud_f}),
        "speed": ("tts_phoneme", 1.1, {"prompt": "say hi"}),
        "split_pattern": ("tts_phoneme", "\\n+", {"prompt": "say hi"}),
        "tagger": ("tts_phoneme", "default", {"prompt": "say hi"}),
        "phonemes": ("tts_phoneme", "h ə l oʊ", {}),
        "phonemes_only": ("tts_phoneme", True, {"prompt": "say hi"}),
        "as_made": ("tts_phoneme", True, {"prompt": "say hi"}),
        # STT encoder-decoder
        "word_timestamps": ("stt_ed", True, {"audio": aud_f}),
        "output_format": ("stt_ed", "json", {"audio": aud_f}),
        "temperature_increment_on_fallback": ("stt_ed", 0.2, {"audio": aud_f}),
        "max_line_width": ("stt_ed", 42, {"audio": aud_f}),
        "max_line_count": ("stt_ed", 2, {"audio": aud_f}),
        "max_words_per_line": ("stt_ed", 8, {"audio": aud_f}),
        "highlight_words": ("stt_ed", True, {"audio": aud_f}),
        "beam_size": ("stt_ed", 5, {"audio": aud_f}),
        "best_of": ("stt_ed", 5, {"audio": aud_f}),
        "patience": ("stt_ed", 1.0, {"audio": aud_f}),
        "length_penalty": ("stt_ed", 1.0, {"audio": aud_f}),
        "condition_on_previous_text": ("stt_ed", True, {"audio": aud_f}),
        "compression_ratio_threshold": ("stt_ed", 2.4, {"audio": aud_f}),
        "logprob_threshold": ("stt_ed", -1.0, {"audio": aud_f}),
        "no_speech_threshold": ("stt_ed", 0.6, {"audio": aud_f}),
        "clip_timestamps": ("stt_ed", "0,10", {"audio": aud_f}),
        "hallucination_silence_threshold": ("stt_ed", 0.5, {"audio": aud_f}),
        "suppress_tokens": ("stt_ed", "-1", {"audio": aud_f}),
        "carry_initial_prompt": ("stt_ed", True, {"audio": aud_f}),
        "prepend_punctuations": ("stt_ed", "\"'", {"audio": aud_f}),
        "append_punctuations": ("stt_ed", ".?!", {"audio": aud_f}),
        # STT transducer (RNN-T)
        "decoding_strategy": ("stt_rnnt", "greedy", {"audio": aud_f}),
        "score_norm": ("stt_rnnt", True, {"audio": aud_f}),
        "softmax_temperature": ("stt_rnnt", 1.0, {"audio": aud_f}),
        "maes_num_steps": ("stt_rnnt", 2, {"audio": aud_f}),
        "maes_prefix_alpha": ("stt_rnnt", 1, {"audio": aud_f}),
        "maes_expansion_gamma": ("stt_rnnt", 2.3, {"audio": aud_f}),
        "maes_expansion_beta": ("stt_rnnt", 2, {"audio": aud_f}),
        "segment_gap_threshold": ("stt_rnnt", 0.5, {"audio": aud_f}),
        "ngram_lm_model": ("stt_rnnt", lm_f, {"audio": aud_f}),
        "ngram_lm_alpha": ("stt_rnnt", 0.4, {"audio": aud_f}),
        # Multimodal duplex
        "duplex": ("mm_duplex", True, {"prompt": "hi", "mode": "audio"}),
        "duplex_window": ("mm_duplex", "basic", {"prompt": "hi", "mode": "audio", "duplex": True}),
        # Upscaler
        "outscale": ("upscaler", 4.0, {"input_image": img_f}),
        "alpha_upsampler": ("upscaler", "realesrgan", {"input_image": img_f}),
        "ext": ("upscaler", "png", {"input_image": img_f}),
        "tile": ("upscaler", 256, {"input_image": img_f}),
        "tile_pad": ("upscaler", 10, {"input_image": img_f}),
        "tile_overlap": ("upscaler", 16, {"input_image": img_f}),
        "pre_pad": ("upscaler", 0, {"input_image": img_f}),
        "patches_size": ("upscaler", 64, {"input_image": img_f}),
        "padding": ("upscaler", 8, {"input_image": img_f}),
        "pad_size": ("upscaler", 8, {"input_image": img_f}),
    }


#: Explicit options of FLAGS NOT attached by `run._attach_optional_warm_kwargs`, with exact reasons.
_WARM_KWARGS_NOT_ATTACHED: dict[str, str] = {
    "steps": "passed directly in cmd_run warm kwargs dict",
    "height": "passed directly in cmd_run warm kwargs dict",
    "width": "passed directly in cmd_run warm kwargs dict",
    "num_frames": "passed directly in cmd_run warm kwargs dict",
    "fps": "passed directly in cmd_run warm kwargs dict",
    "cfg": "passed directly in cmd_run warm kwargs dict",
    "cfg_2": "passed directly in cmd_run warm kwargs dict",
    "image_cfg": "passed directly in cmd_run warm kwargs dict",
    "control_scale": "passed directly in cmd_run warm kwargs dict",
    "temperature": "passed directly in cmd_run warm kwargs dict",
    "repetition_penalty": "passed directly in cmd_run warm kwargs dict",
    "presence_penalty": "passed directly in cmd_run warm kwargs dict",
    "top_k": "passed directly in cmd_run warm kwargs dict",
    "top_p": "passed directly in cmd_run warm kwargs dict",
    "min_p": "passed directly in cmd_run warm kwargs dict",
    "max_tokens": "passed directly in cmd_run warm kwargs dict",
    "chat_mode": "passed directly in cmd_run warm kwargs dict",
    "prompt": "positional prompt argument to client.generate()",
    "turns": "iterated turn-by-turn by CLI run_turns()",
    "audio": "passed as audio_path in cmd_run warm call",
    "messages": "passed by chat/VLM conversation path",
    "input_video": "passed by VLM/upscaler video path",
    "video_at": "attached alongside video_path in cmd_run",
    "video_frames": "attached alongside video_path in cmd_run",
    "max_line_width": "CLI subtitle formatting option",
    "max_line_count": "CLI subtitle formatting option",
    "max_words_per_line": "CLI subtitle formatting option",
    "highlight_words": "CLI subtitle formatting option",
    "outscale": "attached in upscaler warm kwargs block",
    "alpha_upsampler": "attached in upscaler warm kwargs block",
    "ext": "CLI output file extension",
    "tile": "attached in upscaler warm kwargs block",
    "tile_pad": "attached in upscaler warm kwargs block",
    "tile_overlap": "attached in upscaler warm kwargs block",
    "pre_pad": "attached in upscaler warm kwargs block",
    "patches_size": "attached in upscaler warm kwargs block",
    "padding": "attached in upscaler warm kwargs block",
    "pad_size": "attached in upscaler warm kwargs block",
    "clear_thinking": "attached in _warm_chat_template_kwargs (run.py:593) and chat.py:93",
}


def _fake_engine_for(model: Model) -> InferenceEngine:
    eng = object.__new__(InferenceEngine)
    eng._pkg = SimpleNamespace(
        cache_path=model.cache_path,
        manifest={"model_name": model.name, "family": model.family},
        topology=model.topology,
        defaults=model.defaults,
    )
    eng._container = SimpleNamespace(_cache_path=model.cache_path, cache_path=model.cache_path)
    return eng


def _fake_door_for(model: Model) -> SimpleNamespace:
    pkg = SimpleNamespace(
        cache_path=model.cache_path,
        manifest={"model_name": model.name, "family": model.family},
        topology=model.topology,
        defaults=model.defaults,
    )
    return SimpleNamespace(daemon=SimpleNamespace(_engine=SimpleNamespace(package=pkg)))


def test_every_flag_is_known_to_families_and_every_family_flag_is_in_flags():
    assert lesson_guards.check_flags_and_families() == []


def test_mutation_dropping_a_family_flag_or_adding_an_unknown_flag_is_caught(tmp_path):
    fam = tmp_path / "stt.yml"
    fam.write_text("inputs:\n  required: [\"--audio\"]\n  optional:\n    - flag: \"--made-up-flag\"\n", encoding="utf-8")
    opts_file = tmp_path / "request_options.py"
    opts_file.write_text("FLAGS = {\"audio\": \"--audio\", \"missing_in_family\": \"--missing-in-family\"}\n", encoding="utf-8")
    findings = lesson_guards.check_flags_and_families(
        flags={"audio": "--audio", "missing_in_family": "--missing-in-family"},
        flag_options={"--audio": "audio", "--missing-in-family": "missing_in_family"},
        families_dir=tmp_path,
        options_file=opts_file,
    )
    assert any("stt.yml:4:" in f and "--made-up-flag" in f for f in findings), findings
    assert any("request_options.py:1:" in f and "missing_in_family" in f for f in findings), findings


def test_every_flag_passes_through_real_doors(tmp_path):
    """Test EVERY option of `FLAGS` through the real functions of all 5 doors and read the value back."""
    cases = _option_cases(tmp_path)
    assert set(cases) == set(FLAGS), f"Missing from door cases: {set(FLAGS) - set(cases)}"
    models = _build_models(tmp_path)

    for opt, (mkey, val, ctx) in sorted(cases.items()):
        model = models[mkey]

        # Door 1: real `run.settle_request`
        args = SimpleNamespace(**{**ctx, opt: val})
        run.settle_request(args, model, required=False)
        assert getattr(args, opt) == val, (
            f"Door 1 (run.settle_request) altered or dropped option {opt!r}: {getattr(args, opt)!r} != {val!r}"
        )

        # Door 3b: real `InferenceEngine._settle`
        served_key = _INV_SERVED.get(opt, opt)
        eng = _fake_engine_for(model)
        kwargs = {**{_INV_SERVED.get(k, k): v for k, v in ctx.items()}, served_key: val}
        prompt = str(kwargs.pop("prompt", ""))
        eng._settle(prompt, kwargs)
        if opt != "prompt":
            assert served_key in kwargs and kwargs[served_key] == val, (
                f"Door 3 (InferenceEngine._settle) altered or dropped option {opt!r} "
                f"(key {served_key!r}: {kwargs.get(served_key)!r} != {val!r})"
            )

        # Door 4: real `routes._what_the_model_reads`
        door = _fake_door_for(model)
        params = {**{_INV_SERVED.get(k, k): v for k, v in ctx.items()}, served_key: val}
        routes._what_the_model_reads(door, params)
        assert served_key in params and params[served_key] == val, (
            f"Door 4 (routes._what_the_model_reads) altered or dropped option {opt!r} "
            f"(key {served_key!r}: {params.get(served_key)!r} != {val!r})"
        )

    # Door 2: `--turns` through real `run.settle_request` with LLM decoding/chat options
    turns_f = tmp_path / "turns.json"
    args_turns = SimpleNamespace(
        turns=str(turns_f), temperature=0.3, top_p=0.9, top_k=40,
        repetition_penalty=1.1, presence_penalty=0.2, max_tokens=32,
        thinking=True, system="sys", rope_factor=2.0,
    )
    run.settle_request(args_turns, models["llm"], required=False)
    assert args_turns.turns == str(turns_f)
    assert args_turns.temperature == 0.3 and args_turns.top_p == 0.9 and args_turns.max_tokens == 32
    assert args_turns.thinking is True and args_turns.rope_factor == 2.0

    # Door 3a: real `run._attach_optional_warm_kwargs` for every option in FLAGS + `seed`
    for opt, (_mkey, val, _ctx) in sorted(cases.items()):
        if opt in _WARM_KWARGS_NOT_ATTACHED:
            continue
        warm: dict = {}
        if opt in ("citations", "hallucinations"):
            ns = SimpleNamespace(**{"documents": None, "citations": None, "hallucinations": None, opt: val})
            run._attach_optional_warm_kwargs(ns, warm)
            assert warm.get("controls", {}).get(opt) is True, f"Door 3a dropped control option {opt!r}"
        elif opt == "reasoning_effort":
            ns = SimpleNamespace(**{opt: val})
            run._attach_optional_warm_kwargs(ns, warm)
            assert warm.get("chat_template_kwargs", {}).get(opt) == val, f"Door 3a dropped template option {opt!r}"
        elif opt == "documents":
            doc_file = tmp_path / "doc.json"
            doc_file.write_text(json.dumps([{"text": "d"}]), encoding="utf-8")
            ns = SimpleNamespace(documents=str(doc_file))
            run._attach_optional_warm_kwargs(ns, warm)
            assert "documents" in warm, "Door 3a (_attach_optional_warm_kwargs) dropped 'documents'"
        elif opt == "template_args":
            ns = SimpleNamespace(template_args=["foo=bar"])
            run._attach_optional_warm_kwargs(ns, warm)
            assert warm.get("chat_template_kwargs") == {"foo": "bar"}, "Door 3a dropped 'template_args'"
        else:
            ns = SimpleNamespace(**{opt: val})
            run._attach_optional_warm_kwargs(ns, warm)
            expected_key = _INV_SERVED.get(opt, opt)
            path_opts = {
                "input_image", "last_image", "video", "mask_image",
                "reference_audio", "reference_image", "ngram_lm_model", "lora_path",
            }
            if opt in path_opts:
                expected_val = (
                    [str(Path(one).resolve()) for one in val]
                    if isinstance(val, list) else str(Path(val).resolve())
                )
            else:
                expected_val = val
            assert expected_key in warm and warm[expected_key] == expected_val, (
                f"Door 3a (_attach_optional_warm_kwargs) altered or dropped option {opt!r} "
                f"(warm[{expected_key!r}]={warm.get(expected_key)!r} != {expected_val!r})"
            )
    warm_seed: dict = {}
    run._attach_optional_warm_kwargs(SimpleNamespace(seed=42), warm_seed)
    assert warm_seed.get("seed") == 42

    # Door 5: Batch (`InferenceEngine._settle` + `InferenceEngine.batchable`)
    eng_llm = _fake_engine_for(models["llm"])
    eng_llm._is_loaded = True
    eng_llm._warm_serving = True
    eng_llm._family = "llm"
    eng_llm._speculative = "none"
    eng_llm._quantize_weights = "none"
    params_greedy = {"temperature": 0.0, "max_tokens": 128}
    eng_llm._settle("hello", params_greedy)
    assert params_greedy == {"temperature": 0.0, "max_tokens": 128}
    assert eng_llm.batchable("complete", params_greedy) is True
    params_sampled = {"temperature": 0.6, "max_tokens": 128}
    eng_llm._settle("hello", params_sampled)
    assert eng_llm.batchable("complete", params_sampled) is False
    assert eng_llm.batchable("complete", {"temperature": 0.0, "seed": 7}) is False
