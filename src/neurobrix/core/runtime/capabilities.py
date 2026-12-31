"""Universal pure-Python container capability discovery (zero torch, zero nbxtensor).

Derives every supported mode, input modality, runtime control, voice catalogue,
STT language/task capability, and generation default strictly from container
metadata (manifest.json, topology.json, runtime/defaults.json, modules/voices/,
modules/tokenizer/) and config/families/<family>.yml. Zero model names.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from neurobrix.core.module.tokenizer.chat_template import declared_kwargs
from neurobrix.core.module.tokenizer.contract import added_tokens_decoder, read_tokenizer_config
from neurobrix.core.runtime.build_modes import build_refuses_mode
from neurobrix.core.cfg_steps import DIFFUSION_FLOW, guidance_mode_of

_FAMILIES_DIR = Path(__file__).resolve().parents[2] / "config" / "families"

_DEFAULT_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "max_tokens",
    "steps",
    "guidance_scale",
    "width",
    "height",
    "num_frames",
    "fps",
    "voice",
)

_LANG_TOKEN_RE = re.compile(r"^<\|([a-z]{2,3})\|>$")

_FLAG_TO_MODALITY = {
    "--prompt": "text",
    "--turns": "text",
    "--input-image": "image",
    "--last-image": "image",
    "--audio": "audio",
    "--video": "video",
    "--input-video": "video",
}


from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.config.duplex_contract import has_duplex_contract


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): expected JSON object in {path}, got {type(data).__name__}.")
    return data


def _load_required_json(path: Path, where: str) -> Dict[str, Any]:
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): required container file {where} ({path}) is missing.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} ({path}) is not valid JSON: {exc}.") from exc
    if not isinstance(data, dict):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): expected JSON object in {where} ({path}), got {type(data).__name__}.")
    return data


def _load_family_cfg(family: str) -> Dict[str, Any]:
    cfg_path = _FAMILIES_DIR / f"{family}.yml"
    if not family or not cfg_path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): manifest.json 'family' = {family!r} has no family contract at {cfg_path}.")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): expected non-empty YAML mapping in {cfg_path}.")
    return data


def _packed_components(manifest: Dict[str, Any], topology: Dict[str, Any], root: Path) -> List[str]:
    names: List[str] = []
    seen = set()
    for src in (
        (topology.get("components") or {}).keys() if isinstance(topology.get("components"), dict) else (),
        (manifest.get("components") or {}).keys() if isinstance(manifest.get("components"), dict) else (),
    ):
        for k in src:
            if k not in seen:
                seen.add(k)
                names.append(str(k))
    comp_dir = root / "components"
    if comp_dir.is_dir():
        for child in sorted(comp_dir.iterdir()):
            if child.is_dir() and child.name not in seen:
                seen.add(child.name)
                names.append(child.name)
    return names


def _has_vae_encoder(topology: Dict[str, Any], components: Sequence[str]) -> bool:
    """True only when a VAE encoder component is packed or declared under topology.flow.vae_encoder."""
    for name in components:
        low = name.lower()
        if low == "vae_encoder" or low.endswith(".vae_encoder") or low == "vae.encoder":
            return True
    flow = topology.get("flow") or {}
    return bool(flow.get("vae_encoder"))


def _supports_img2img(family: str, topology: Dict[str, Any], has_vae_enc: bool) -> bool:
    if family != "image" or not has_vae_enc:
        return False
    return not build_refuses_mode(topology, "img2img")


def _supports_v2v(family: str, topology: Dict[str, Any], has_vae_enc: bool, root: Path) -> bool:
    """Video-to-video is declared: by the flow, or by a denoiser told a part of a video or given one to edit; an i2v
    vae_encoder is not enough."""
    from neurobrix.core.flow.video_start import video_start
    from neurobrix.core.runtime.resolution.i2v_spec import clip_conditioning
    from neurobrix.core.runtime.resolution.vace_spec import declaration
    if family != "video" or not has_vae_enc:
        return False
    if build_refuses_mode(topology, "v2v"):
        return False
    flow = topology.get("flow") or {}
    if any(reads(root, topology, str(root)) is not None for reads in (clip_conditioning, declaration, video_start)):
        return True
    return bool(flow.get("v2v") or flow.get("video_input") or flow.get("supports_v2v"))


def _has_reference_audio_cloning(topology: Dict[str, Any], components: Sequence[str]) -> bool:
    from neurobrix.core.flow.audio_utils import has_reference_audio_cloning
    return has_reference_audio_cloning(topology, components)


def _read_chat_template_text(root: Path, chat_template_text: Optional[str], tokenizer) -> str:
    if isinstance(chat_template_text, str):
        return chat_template_text
    if tokenizer is not None:
        fn = getattr(tokenizer, "chat_template_text", None)
        if callable(fn):
            txt = fn()
            if isinstance(txt, str):
                return txt
        ct = getattr(tokenizer, "chat_template", None)
        if isinstance(ct, str):
            return ct
    tok_dir = root / "modules" / "tokenizer"
    jinja = tok_dir / "chat_template.jinja"
    if jinja.is_file():
        return jinja.read_text(encoding="utf-8")
    cfg = _load_json(tok_dir / "tokenizer_config.json")
    ct = cfg.get("chat_template")
    return ct if isinstance(ct, str) else ""


def _tokens_from_tokenizer_obj(tokenizer) -> List[str]:
    out: List[str] = []
    if tokenizer is None:
        return out
    for target in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        if target is None:
            continue
        get_vocab = getattr(target, "get_vocab", None)
        if callable(get_vocab):
            vocab = get_vocab() or {}
            out.extend(t for t in vocab if isinstance(t, str) and t.startswith("<|") and t.endswith("|>"))
    return out


def _tokens_from_tokenizer_dir(tok_dir: Path) -> List[str]:
    if not tok_dir.is_dir():
        return []
    # contract 2.3 `added_tokens_decoder`: the file and the key are required; null, the creator declares no entry
    table = added_tokens_decoder(read_tokenizer_config(tok_dir), str(tok_dir / "tokenizer_config.json"))
    out = [] if table is None else [entry["content"] for entry in table.values()]
    out.extend(k for k in _load_json(tok_dir / "added_tokens.json") if isinstance(k, str))
    tj = _load_json(tok_dir / "tokenizer.json")
    out.extend(e["content"] for e in (tj.get("added_tokens") or []) if isinstance(e, dict) and isinstance(e.get("content"), str))
    return out


def _read_tokenizer_special_tokens(root: Path, tokenizer) -> List[str]:
    seen = set()
    tokens: List[str] = []
    for tok in _tokens_from_tokenizer_obj(tokenizer) + _tokens_from_tokenizer_dir(root / "modules" / "tokenizer"):
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tokens


def _modes_descriptor(family: str, family_cfg: Dict[str, Any], topology: Dict[str, Any],
                      has_vae_enc: bool, root: Path) -> Dict[str, Any]:
    modes_cfg = family_cfg.get("modes") or {}
    raw_supported = list(modes_cfg.get("supported") or [])
    img2img_ok = _supports_img2img(family, topology, has_vae_enc)
    v2v_ok = _supports_v2v(family, topology, has_vae_enc, root)
    refused = _video_modes_refused(root, topology) if family == "video" else ()
    mm_strict = bool(modes_cfg.get("multimodal_strict"))
    supported: List[str] = []
    for mode in raw_supported:
        if mode in refused:
            continue
        if build_refuses_mode(topology, mode, multimodal_strict=mm_strict):
            continue
        if mode in ("img2img", "inpainting") and not img2img_ok:
            continue
        if mode == "v2v" and not v2v_ok:
            continue
        supported.append(mode)
    declared_default = modes_cfg.get("default")
    default_mode = declared_default if declared_default in supported else (
        "i2v" if declared_default in refused and "i2v" in supported else None)
    return {"supported": supported, "default": default_mode}


def _video_modes_refused(root: Path, topology: Dict[str, Any]) -> Sequence[str]:
    """Of a video model's modes, the one its denoiser's image conditioning leaves out: from the prompt alone when an
    image is required, from an image when it takes none."""
    from neurobrix.core.runtime.resolution.i2v_spec import image_required, takes_an_image
    if image_required(root, topology, str(root)):
        return ("t2v",)
    return () if takes_an_image(root, topology, str(root)) else ("i2v",)


def declared_flags(raw: Any) -> List[str]:
    """The flags of a family file's `inputs` entries: a flag, a list of alternatives, or a {"flag": ...} block."""
    out: List[str] = []
    if isinstance(raw, str):
        out.append(raw)
    elif isinstance(raw, dict):
        f = raw.get("flag")
        if isinstance(f, str):
            out.append(f)
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            out.extend(declared_flags(item))
    return out


def _required_inputs_for_mode(family_cfg: Dict[str, Any], default_mode: Optional[str]) -> List[str]:
    inp_cfg = family_cfg.get("inputs") or {}
    req_flags = declared_flags(inp_cfg.get("required"))
    if default_mode and isinstance(inp_cfg.get("by_mode"), dict):
        mode_req = (inp_cfg["by_mode"].get(default_mode) or {}).get("required")
        if mode_req is not None:
            req_flags = declared_flags(mode_req)
    req: List[str] = []
    for f in req_flags:
        if f == "--audio" and "--prompt" in req_flags:       # one or the other: a text is what every model of the family reads
            continue
        mod = _FLAG_TO_MODALITY.get(f)
        if mod and mod not in req:
            req.append(mod)
    return req


def _inputs_descriptor(family: str, family_cfg: Dict[str, Any], topology: Dict[str, Any],
                       components: Sequence[str], has_vae_enc: bool,
                       has_ref_audio: bool, default_mode: Optional[str],
                       supported_modes: Sequence[str]) -> Dict[str, Any]:
    inp_cfg = family_cfg.get("inputs") or {}
    all_flags = set(declared_flags(inp_cfg.get("required"))) | set(declared_flags(inp_cfg.get("optional")))
    for m_cfg in (inp_cfg.get("by_mode") or {}).values():
        if isinstance(m_cfg, dict):
            all_flags |= set(declared_flags(m_cfg.get("required"))) | set(declared_flags(m_cfg.get("optional")))
    flow = topology.get("flow") or {}
    comp_low = {c.lower() for c in components}
    has_vision = any(k in comp_low for k in ("vision_encoder", "vpm", "visual", "vision_tower")) or bool(flow.get("vlm"))
    has_audio_enc = any(k in comp_low for k in ("audio_encoder", "apm", "encoder")) and ("--audio" in all_flags)

    text_ok = ("--prompt" in all_flags) or ("--turns" in all_flags)
    image_ok = ("--input-image" in all_flags and (family != "image" or "img2img" in supported_modes)) or has_vision
    video_ok = ("--input-video" in all_flags) or ("v2v" in supported_modes)
    from neurobrix.core.runtime.speech_model import says_a_sound_again
    audio_ok = says_a_sound_again(topology) if family == "tts" else ("--audio" in all_flags) or has_audio_enc

    return {
        "text": bool(text_ok),
        "image": bool(image_ok),
        "video": bool(video_ok),
        "audio": bool(audio_ok),
        "reference_audio": bool(has_ref_audio),
        "required": _required_inputs_for_mode(family_cfg, default_mode) + (
            ["image"] if family == "video" and "t2v" not in supported_modes else []),
    }


def _speech_capabilities(topology: Dict[str, Any], root: Path, defaults: Dict[str, Any]) -> Dict[str, Any]:
    """What a request may say of its speech to a voice that reads phonemes (`core/flow/spoken_request`), or to one that
    draws the codes of its sound (`core/runtime/speech_model`)."""
    from neurobrix.core.components.text_to_phonemes import front_end_of
    from neurobrix.core.components.word_times import clock_of
    from neurobrix.core.flow.spoken_request import OPTIONS, makes_its_sound_in_pieces, reads_by_phonemes
    stream = makes_its_sound_in_pieces(topology, defaults)
    if not reads_by_phonemes(topology):
        from neurobrix.core.runtime import speech_model
        by_codes, many = topology["flow"].get("type") == "tts_llm", speech_model.of_many_languages(topology) or {}
        readings = list(speech_model.text_readings(topology, root))
        return {"options": [o for o in speech_model.OPTIONS if by_codes and (many or o != "tts_model") and (readings or o != "text_reading")],
                "languages": list(many.get("languages") or ()), "speech_models": list(many.get("models") or ()), "text_readings": readings, "taggers": [],
                "word_timestamps": [], "max_phonemes": None, "stream": stream}
    facts = front_end_of(topology, root)
    return {"options": list(OPTIONS), "languages": list(facts.languages), "speech_models": [], "text_readings": [],
            "taggers": ["default", *(["transformer"] if facts.transformer_tagger else [])],
            "word_timestamps": list(clock_of(defaults).languages), "max_phonemes": facts.max_phonemes, "stream": stream}


def _voices_capabilities(
    root: Path, defaults: Dict[str, Any], has_ref_audio: bool, topology: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from neurobrix.core.flow.audio_utils import voice_listing

    listing = voice_listing(root, defaults, topology=topology)
    if listing is not None:
        return {
            "supported": True,
            "default": listing.get("default"),
            "items": list(listing.get("voices") or []),
            "cloning": bool(has_ref_audio),
        }

    return {
        "supported": bool(has_ref_audio),
        "default": None,
        "items": [],
        "cloning": bool(has_ref_audio),
    }


def stt_capabilities(family: str, root: Path, defaults: Dict[str, Any], tokenizer) -> Dict[str, Any]:
    if family not in ("stt", "audio_llm"):
        return {"supported": False, "languages": [], "supports_auto_language": False, "tasks": []}

    specials = _read_tokenizer_special_tokens(root, tokenizer)
    special_set = set(specials)
    langs: List[str] = []
    seen = set()

    lang_table = defaults.get("language_tokens")
    if isinstance(lang_table, dict):
        for k in sorted(lang_table.keys()):
            code = str(k).strip().lower()
            if code and code not in seen:
                seen.add(code)
                langs.append(code)
    for tok in specials:
        m = _LANG_TOKEN_RE.match(tok)
        if m:
            code = m.group(1)
            if code not in seen:
                seen.add(code)
                langs.append(code)

    if family == "audio_llm":
        tasks: List[str] = []
    else:
        task_table = defaults.get("task_tokens") if isinstance(defaults.get("task_tokens"), dict) else {}
        has_translate = ("<|translate|>" in special_set) or ("translate" in task_table)
        tasks = ["transcribe"] + (["translate"] if has_translate else [])
    supports_auto = bool(langs) or any(
        int(pos) == 1 and tid is not None for pos, tid in (defaults.get("forced_decoder_ids") or [])
    )
    return {
        "supported": True,
        "languages": sorted(langs),
        "supports_auto_language": bool(supports_auto),
        "tasks": tasks,
    }


def _sanitized_defaults(defaults: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in _DEFAULT_KEYS:
        if k in defaults and defaults[k] is not None:
            v = defaults[k]
            if k == "voice" and isinstance(v, dict):
                continue
            out[k] = v
    return out


def _controls_descriptor(
    family: str, root: Path, topo: Dict[str, Any], flow: Dict[str, Any], defs: Dict[str, Any],
    modes: Dict[str, Any], has_ref_audio: bool, chat_template_text: Optional[str], tokenizer: Any,
) -> Dict[str, Any]:
    is_diffusion = read_fact(flow, "type", where="topology.json flow", kind=str) == DIFFUSION_FLOW
    # a negative prompt has a branch to feed when the denoisers guide by two passes (contract 2.2
    # config.guidance_mode cfg); embedded and none run one pass
    cfg_supported = is_diffusion and (
        guidance_mode_of(root, topo) == "cfg"
        or isinstance((defs.get("guidances") or {}).get("classifier_free"), dict)
    )
    has_masked_start = any(
        (root / "components" / c / "profile.json").is_file()
        and "masked_start" in (_load_json(root / "components" / c / "profile.json").get("config") or {})
        for c in ((flow.get("loop") or {}).get("components") or ())
    )
    strength_supported = ("img2img" in modes["supported"]) or ("v2v" in modes["supported"]) or has_masked_start
    tpl_text = _read_chat_template_text(root, chat_template_text, tokenizer)
    ct_kwargs = declared_kwargs(tpl_text, strict=True) if tpl_text else []
    thinking_supported = (family in ("llm", "vlm", "multimodal")) and (
        "enable_thinking" in ct_kwargs or "enable_thinking" in (defs.get("chat_template_options") or {})
    )
    thinking_default = defs.get("enable_thinking") if thinking_supported else None
    res_supported = family in ("image", "video") or bool(flow.get("image_gen"))
    vid_supported = family == "video"
    return {
        "negative_prompt": bool(is_diffusion and cfg_supported),
        "strength": {
            "supported": bool(strength_supported),
            "default": float(defs["strength"]) if (strength_supported and defs.get("strength") is not None) else None,
        },
        "thinking": {
            "supported": bool(thinking_supported),
            "default": bool(thinking_default) if isinstance(thinking_default, bool) else None,
        },
        "voices": _voices_capabilities(root, defs, has_ref_audio, topology=topo),
        "speech": _speech_capabilities(topo, root, defs),
        "stt": stt_capabilities(family, root, defs, tokenizer),
        "resolution": {
            "supported": bool(res_supported),
            "default_width": int(defs["width"]) if (res_supported and defs.get("width") is not None) else None,
            "default_height": int(defs["height"]) if (res_supported and defs.get("height") is not None) else None,
        },
        "video": {
            "supported": bool(vid_supported),
            "default_num_frames": int(defs["num_frames"]) if (vid_supported and defs.get("num_frames") is not None) else None,
            "default_fps": int(defs["fps"]) if (vid_supported and defs.get("fps") is not None) else None,
        },
    }


def installed_manifest(model_dir: Path, model: str) -> Dict[str, Any]:
    """An installed model's manifest.json as one object, for the listings (`list --json`, `info --json`). A file that
    cannot be read (I/O, encoding, JSON) or that is not a JSON object is said on stderr with the model's name and read
    as `{}`, so one damaged entry never stops the listing of the others and is never hidden."""
    path = Path(model_dir) / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"WARNING: {model}: {path} cannot be read ({type(exc).__name__}: {exc}); listed without "
                         f"its manifest facts\n")
        return {}
    if not isinstance(manifest, dict):
        sys.stderr.write(f"WARNING: {model}: {path} is not a JSON object ({type(manifest).__name__}); listed "
                         f"without its manifest facts\n")
        return {}
    return manifest


def container_specialties(manifest: Optional[Dict[str, Any]], model: str) -> List[str]:
    """The specialties a container's manifest declares (`specialties`: a list of strings), as the manifest says them.

    The one reader of the field for every surface (`list --json`, `info --json`, `/v1/capabilities`), the same for
    both branches. The engine exposes the declaration; it does not judge it against a vocabulary. An absent key is
    `[]`. A value that is not a list of strings is reported as `[]` with one line on stderr naming `model` (never
    on stdout, which carries a `--json` record), so a malformed declaration is said, not dropped in silence.
    """
    if manifest is not None and not isinstance(manifest, dict):
        sys.stderr.write(f"WARNING: {model}: manifest is not a JSON object ({type(manifest).__name__}); "
                         f"specialties reported as []\n")
        return []
    man = manifest or {}
    if "specialties" not in man:
        return []
    value = man["specialties"]
    if isinstance(value, list) and all(isinstance(s, str) for s in value):
        return list(value)
    sys.stderr.write(f"WARNING: {model}: manifest 'specialties' is not a list of strings "
                     f"({value!r:.120}); reported as []\n")
    return []



_ALL_WEIGHT_QUANT_CHOICES = ["none", "int8", "int4", "int4_hadamard"]
_PYTORCH_MIN_CUDA_INT4_CC = (8, 0)


def _parse_compute_capability(raw: Any) -> Optional[tuple]:
    if raw is None:
        return None
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        try:
            return (int(raw[0]), int(raw[1]))
        except (TypeError, ValueError):
            return None
    text = str(raw).strip()
    if "." in text:
        parts = text.split(".", 1)
        try:
            return (int(parts[0]), int(parts[1]))
        except ValueError:
            return None
    return None


def _lowest_nvidia_cc(hw_profile: Any = None, devices: Optional[Sequence[Any]] = None) -> Optional[tuple]:
    raw_devices = list(getattr(hw_profile, "devices", None) or ()) if hw_profile is not None else list(devices or ())
    ccs = []
    from collections.abc import Mapping
    for dev in raw_devices:
        if isinstance(dev, Mapping):
            brand = str(dev.get("brand") or "").lower()
            cc = _parse_compute_capability(dev.get("compute_capability"))
        else:
            brand_obj = getattr(dev, "brand", "")
            brand = str(getattr(brand_obj, "value", brand_obj) or "").lower()
            cc = _parse_compute_capability(getattr(dev, "compute_capability", None))
        if brand == "nvidia" and cc is not None and cc > (0, 0):
            ccs.append(cc)
    return min(ccs) if ccs else None


def _weight_quant_descriptor(
    execution_mode: Optional[str] = None,
    hw_profile: Any = None,
    devices: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    cc = _lowest_nvidia_cc(hw_profile=hw_profile, devices=devices)
    if cc is not None and cc < _PYTORCH_MIN_CUDA_INT4_CC:
        reason = (
            f"PyTorch CUDA int4 weight GEMM requires compute capability >= 8.0 "
            f"(detected {cc[0]}.{cc[1]}); use --triton or int8."
        )
        pytorch_choices = ["none", "int8"]
        pytorch_unavailable = {"int4": reason, "int4_hadamard": reason}
    else:
        pytorch_choices = list(_ALL_WEIGHT_QUANT_CHOICES)
        pytorch_unavailable = {}

    triton_choices = list(_ALL_WEIGHT_QUANT_CHOICES)
    triton_unavailable: Dict[str, str] = {}
    is_pytorch = str(execution_mode or "").strip().lower() in ("compiled", "sequential", "pytorch")
    active_choices = pytorch_choices if is_pytorch else triton_choices
    active_unavailable = pytorch_unavailable if is_pytorch else triton_unavailable
    return {
        "supported": True,
        "reason": None,
        "flags": ["--quantize-weights", "--drop-original-weights"],
        "choices": active_choices,
        "unavailable": active_unavailable,
        "branches": {
            "pytorch": {"choices": pytorch_choices, "unavailable": pytorch_unavailable},
            "triton": {"choices": triton_choices, "unavailable": triton_unavailable},
        },
    }


def _serve_options_descriptor(
    flow: Dict[str, Any],
    defs: Dict[str, Any],
    *,
    execution_mode: Optional[str] = None,
    hw_profile: Any = None,
    devices: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Declarative applicability of `neurobrix serve` flag families for this container."""
    from neurobrix.core.runtime.lm_facts import DECODING_FLOWS
    from neurobrix.core.runtime.long_context import parse_long_context

    flow_type = read_fact(flow, "type", where="topology.json flow", kind=str)
    has_decode = flow_type in DECODING_FLOWS
    lc = parse_long_context(defs)
    has_yarn = lc is not None and lc.get("method") == "yarn"
    return {
        "decode_session": {
            "supported": bool(has_decode),
            "reason": None if has_decode else f"Flow '{flow_type}' has no autoregressive KV or recurrent decode session.",
            "flags": [
                "--max-context",
                "--kv-quant",
                "--hicache-l2-mb",
                "--hicache-l3-dir",
                "--chunked-prefill-tokens",
                "--no-compact",
                "--speculative",
            ],
        },
        "rope_scaling": {
            "supported": bool(has_yarn),
            "reason": None if has_yarn else "Container declares no YaRN long-context RoPE scaling in runtime/defaults.json.",
            "flags": ["--rope-factor"],
        },
        "weight_quant": _weight_quant_descriptor(
            execution_mode=execution_mode, hw_profile=hw_profile, devices=devices,
        ),
        "ssd_streaming": {
            "supported": True,
            "reason": None,
            "flags": ["--ssd-stream-budget-mb"],
        },
    }


def describe_container_capabilities(
    cache_path: Any,
    *,
    manifest: Optional[Dict[str, Any]] = None,
    topology: Optional[Dict[str, Any]] = None,
    defaults: Optional[Dict[str, Any]] = None,
    chat_template_text: Optional[str] = None,
    tokenizer: Any = None,
    execution_mode: Optional[str] = None,
    hw_profile: Any = None,
    devices: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Return a deterministic JSON-serializable capability descriptor for a container."""
    root = Path(cache_path)
    man = manifest if manifest is not None else _load_required_json(root / "manifest.json", "manifest.json")
    topo = topology if topology is not None else _load_required_json(root / "topology.json", "topology.json")
    defs = defaults if defaults is not None else _load_json(root / "runtime" / "defaults.json")
    if not isinstance(man, dict):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): manifest.json must be a JSON object, got {type(man).__name__}.")
    if not isinstance(topo, dict):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): topology.json must be a JSON object, got {type(topo).__name__}.")

    family = read_fact(man, "family", where="manifest.json", kind=str)
    flow = read_fact(topo, "flow", where="topology.json", kind=dict)
    family_cfg = _load_family_cfg(family)
    components = _packed_components(man, topo, root)
    has_vae_enc = _has_vae_encoder(topo, components)
    has_ref_audio = _has_reference_audio_cloning(topo, components)

    modes = _modes_descriptor(family, family_cfg, topo, has_vae_enc, root)
    inputs = _inputs_descriptor(
        family, family_cfg, topo, components, has_vae_enc, has_ref_audio,
        modes["default"], modes["supported"],
    )

    controls = _controls_descriptor(family, root, topo, flow, defs, modes, has_ref_audio, chat_template_text, tokenizer)
    from neurobrix.core.runtime.request_options import describe_request_options, model_of
    model = model_of(root, man, topo, defs)
    tpl_text = _read_chat_template_text(root, chat_template_text, tokenizer)
    request_options = describe_request_options(
        model,
        supported_modes=tuple(modes["supported"]),
        controls=controls,
        chat_template_text=tpl_text,
    )
    serve_options = _serve_options_descriptor(
        flow, defs, execution_mode=execution_mode, hw_profile=hw_profile, devices=devices,
    )

    return {
        "family": family,
        "modes": modes,
        "inputs": inputs,
        "controls": controls,
        "defaults": _sanitized_defaults(defs),
        "request_options": request_options,
        "serve_options": serve_options,
        "duplex": has_duplex_contract(topo),
    }
