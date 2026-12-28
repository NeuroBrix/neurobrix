"""
neurobrix run - Execute inference using NBX Engine.

DATA-DRIVEN DESIGN:
- CLI does NO business logic
- All args are mapped to global.* variables
- Family is read from manifest.json (set at build/import time)
- The model (via variables.json) decides how to use them

ZERO HARDCODE: Defaults cascade from CLI > runtime/defaults.json > refusal (never a family file)
"""

import os as _os_dbg
import sys
import json
import logging
import time
from pathlib import Path
from typing import Optional

from neurobrix.cli import slow_consent
from neurobrix.cli.utils import find_model, plan_why_unsaid

from neurobrix.core.flow.conversation import MESSAGES
from neurobrix.core.module.tokenizer.chat_template import template_args_of
from neurobrix.core.module.vision.visual_detail import asked_detail
from neurobrix.core.runtime.lm_facts import answers_in_words
from neurobrix.core.runtime_values import (MissingRuntimeValue,
                                          resolve as _resolve_runtime)
from neurobrix import branch_door as _branch_door
from neurobrix.nbx.completeness import whole_manifest


def _rt(name, args, container, **kw):
    """request -> container runtime/defaults.json -> refuse (never a family file, red line 23).

    One door for every runtime dimension and parameter. A literal standing in
    for one of these is a claim the engine never checked: `height`/`width` fell
    through to 1024 and the plan came out identical for a 448x448 request and a
    160x112 one (measured 2026-09-17).
    """
    return _resolve_runtime(name, request=args, container=container, **kw)


# The request flag that carries a container value, where the flag is not spelled as the value
# (`--steps` for `num_inference_steps`, `--cfg` for `guidance_scale`).
_REQUEST_FLAG = {"num_inference_steps": "steps", "guidance_scale": "cfg"}

log = logging.getLogger(__name__)      # INFO: the engine and the time; DEBUG: the plan, the gate's lines; result: stdout


def explicit_engine_mode(args):
    """Return the engine mode explicitly requested via CLI flag, or None when no flag was passed."""
    from neurobrix.cli.engine_choice import ENGINE_MODE_FLAGS, ONE_MODE_ONLY
    asked = [mode for dest, mode in ENGINE_MODE_FLAGS if getattr(args, dest, False)]
    if len(asked) > 1:
        log.error(ONE_MODE_ONLY)
        sys.exit(1)
    return asked[0] if asked else None


_explicit_engine_mode = explicit_engine_mode


def _has_windowless_kv_state(model_arg: Optional[str]) -> bool:
    """True when `model_arg` resolves to a local container whose KV state declares no `window`."""
    if not model_arg:
        return False
    from neurobrix.core.paths import PathNotConfigured
    from neurobrix.core.state.price import StateUndeclared, kv_declaration
    from neurobrix.nbx.loader import FastNBXLoader

    target = Path(model_arg)
    if not target.exists():
        try:
            target = Path(find_model(model_arg))
        except (PathNotConfigured, FileNotFoundError, OSError):
            return False

    try:
        if target.is_dir():
            topo_file = target / "topology.json"
            if not topo_file.is_file():
                return False
            topology = json.loads(topo_file.read_text(encoding="utf-8"))
        elif target.is_file() and target.suffix == ".nbx":
            topology = FastNBXLoader(target).load_topology()
        else:
            return False
        comps = topology.get("components")
        if not isinstance(comps, dict) or not comps:
            return False
        decl = kv_declaration(topology)
    except (StateUndeclared, OSError, ValueError, KeyError):
        return False
    return decl is not None and not decl[1].get("window")


def _should_use_ephemeral(args, *, turns=None) -> bool:
    """True when `run` must execute in-process rather than through the serving daemon."""
    del turns
    return bool(
        getattr(args, "ephemeral", False)
        or getattr(args, "explain_plan", False)
        or getattr(args, "certified_only", False)
        or getattr(args, "profile_kernels", None) is not None
        or getattr(args, "proof_card", None) is not None
        or _os_dbg.environ.get("NBX_CENSUS") == "1"
        or _os_dbg.environ.get("NBX_EPHEMERAL") == "1"
        or _os_dbg.environ.get("NBX_AUTOTUNE_CERTIFIED_ONLY") == "1"
    )


def _windowless_request_max_context(args) -> Optional[int]:
    """For a container whose KV state declares no `window` and a request with no `--max-context`,
    compute the decode bound (`request_decode_bound`) so the serving daemon loads with a bound
    instead of falling back to ephemeral execution."""
    model_arg = getattr(args, "model", None)
    if getattr(args, "max_context", None) is not None or not _has_windowless_kv_state(model_arg):
        return None
    from types import SimpleNamespace
    from neurobrix.core.paths import PathNotConfigured
    from neurobrix.core.runtime.output_dispatch import resolve_mode
    from neurobrix.nbx.cache import ensure_extracted
    try:
        target = Path(model_arg)
        if not target.exists():
            target = Path(find_model(model_arg))
        cache_dir = target if target.is_dir() else Path(ensure_extracted(str(target)))
        topo_file = cache_dir / "topology.json"
        if not topo_file.is_file():
            return None
        topology = json.loads(topo_file.read_text(encoding="utf-8"))
        manifest_file = cache_dir / "manifest.json"
        manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.is_file() else {}
        defaults_file = cache_dir / "runtime" / "defaults.json"
        defaults = json.loads(defaults_file.read_text(encoding="utf-8")) if defaults_file.is_file() else {}
        family = manifest.get("family")
        mode = resolve_mode(family, args) if family else getattr(args, "mode", None)
        prompt_positions = 0
        if getattr(args, "prompt", None):
            try:
                from neurobrix.core.runtime.prompt_length import run_prompt_tokens
                prompt_positions = int(run_prompt_tokens(
                    cache_dir, args.prompt, defaults, getattr(args, "max_tokens", None), check_window=False
                ) or 0)
            except Exception:
                prompt_positions = 0
        bound = request_decode_bound(
            args, defaults, SimpleNamespace(flow=topology.get("flow") or {}), mode, prompt_positions
        )
        return int(bound) if bound and int(bound) > 0 else None
    except (PathNotConfigured, FileNotFoundError, OSError, ValueError, KeyError):
        return None


def _dispatch_served_or_guard_ephemeral(args, turns) -> None:
    """Route through the serving daemon by default, or guard an ephemeral in-process run."""
    from neurobrix.cli.commands.serve import (
        _query_running_daemon, accel_runtime_kwargs_from, ensure_serving, kv_runtime_kwargs_from,
    )
    from neurobrix.serving.client import DaemonClient
    accel_kw = accel_runtime_kwargs_from(args)
    if not _should_use_ephemeral(args, turns=turns):
        served_max_context = getattr(args, "max_context", None)
        if served_max_context is None:
            windowless_bound = _windowless_request_max_context(args)
            if windowless_bound is not None:
                # Reuse an already-running daemon for this model if its max_context already holds this request.
                reuse_ok = False
                if DaemonClient.is_running():
                    st = _query_running_daemon()
                    cur_mc = st.get("max_context")
                    if st.get("model") == args.model and cur_mc is not None and int(cur_mc) >= windowless_bound:
                        reuse_ok = True
                if not reuse_ok:
                    served_max_context = windowless_bound
        try:
            ensure_serving(
                args.model,
                hardware_id=getattr(args, "hardware", None),
                mode=explicit_engine_mode(args),
                max_context=served_max_context,
                accept_slow=bool(getattr(args, "accept_slow", False)),
                ssd_stream_budget_mb=int(getattr(args, "ssd_stream_budget_mb", 0) or 0),
                **kv_runtime_kwargs_from(args),
                **accel_kw,
            )
        except Exception as exc:
            from neurobrix.cli.slow_consent import (EXIT_SLOW_PLAN_CONSENT_REQUIRED, SlowPlanConsentRequired,
                                                    offer_the_cpu_plan)
            # the served engine has no plan that fits the card, another engine has the CPU plan: refused when the
            # engine was forced, else its consent asked and the command started again under it (does not return)
            offer_the_cpu_plan(exc, forced=explicit_engine_mode(args) is not None,
                               accept_slow=bool(getattr(args, "accept_slow", False)), model=args.model)
            if isinstance(exc, SlowPlanConsentRequired):
                sys.stderr.write(f"Warning: {exc}\nRe-run with --accept-slow to proceed.\n")
                sys.exit(EXIT_SLOW_PLAN_CONSENT_REQUIRED)
            log.error(f"Error: {exc}")
            sys.exit(1)
        if (_try_warm_path(args, turns=turns) if turns is not None else _try_warm_path(args)):
            sys.exit(0)
        log.error(f"Error: the serving daemon for {args.model} did not answer the request. "
                  f"Try --ephemeral or inspect: neurobrix status")
        sys.exit(1)

    from neurobrix.serving.client import DaemonClient
    if (DaemonClient.another_is_running()
            and not getattr(args, "explain_plan", False)
            and _os_dbg.environ.get("NBX_CENSUS") != "1"):
        daemon_pid = DaemonClient.get_pid()
        if getattr(args, "certified_only", False) or _os_dbg.environ.get("NBX_AUTOTUNE_CERTIFIED_ONLY") == "1":
            log.error(f"Error: a serving daemon is running (PID {daemon_pid}); a confirmation run (--certified-only) is "
                      f"never answered by a daemon, whose process keeps its own autotune state. Stop it first: "
                      f"neurobrix stop")
            sys.exit(1)
        log.error(f"Error: a serving daemon is running (PID {daemon_pid}); --ephemeral cannot share the GPU with it. "
                  f"Stop it first (neurobrix stop), or omit --ephemeral to auto-swap cleanly.")
        sys.exit(1)


def _bind_draws(args, inputs: dict) -> None:
    """What the request says of the draws and of the guidance, under the engine's names."""
    for name, variable in (("cfg", "guidance_scale"), ("cfg_2", "guidance_scale_2"), ("image_cfg", "image_guidance_scale"), ("control_scale", "control_scale"), ("temperature", "temperature"),
                           ("repetition_penalty", "repetition_penalty"), ("presence_penalty", "presence_penalty"),
                           ("top_k", "top_k"), ("top_p", "top_p"), ("min_p", "min_p"),
                           ("max_tokens", "max_tokens"), ("chat_mode", "chat_mode")):
        value = getattr(args, name, None)
        if value is not None:
            inputs[f"global.{variable}"] = value
    docs, ctrls = _cli_documents_and_controls(args)
    if docs is not None:
        inputs["global.documents"] = docs
    if ctrls is not None:
        inputs["global.controls"] = ctrls
    extra_ctk = template_args_of(args)
    if extra_ctk:
        inputs["global.chat_template_kwargs"] = extra_ctk
        if "global.enable_thinking" not in inputs and isinstance(extra_ctk.get("enable_thinking"), bool):
            inputs["global.enable_thinking"] = extra_ctk["enable_thinking"]


def _bind_audio_speech_inputs(args, inputs: dict) -> None:
    from neurobrix.core.flow.spoken_request import OPTIONS as SPOKEN
    from neurobrix.core.runtime.speech_model import ASKED, OPTIONS as SPEECH
    for name in (*SPOKEN, *SPEECH, *ASKED, "speaker", "no_voice", "reference_audio", "reference_text", "word_timestamps", "output_format", "beam_size", "best_of", "patience", "length_penalty", "condition_on_previous_text", "compression_ratio_threshold", "logprob_threshold", "no_speech_threshold", "temperature_increment_on_fallback", "clip_timestamps", "hallucination_silence_threshold", "suppress_tokens", "carry_initial_prompt", "prepend_punctuations", "append_punctuations", "decoding_strategy", "score_norm", "softmax_temperature", "maes_num_steps", "maes_prefix_alpha", "maes_expansion_gamma", "maes_expansion_beta", "segment_gap_threshold", "ngram_lm_model", "ngram_lm_alpha"):
        value = getattr(args, name, None)
        if value is not None:
            inputs[f"global.{name}"] = _said_of(name, value)


def _said_of(name: str, value):
    """`value` as the model is told it: that the words are timed, not the file the times go to, which is this command's."""
    return bool(value) if name == "word_timestamps" else value


def _finish_file(args, outputs: dict, family: str, executor, pkg, mode, orig_hw, save_output, inputs: dict) -> int:
    """The end of a run whose answer is a file: saved and named, with what is told of a speech beside it; the phonemes
    alone save no sound."""
    from neurobrix.core.runtime.output_dispatch import resolve_output_path
    spoken, saved = outputs.get("global.spoken"), None
    if spoken is None or not getattr(args, "phonemes_only", None):
        saved = _save_cold_images(args, outputs, executor, pkg, family, mode, orig_hw, save_output,
                                  resolve_output_path(args.output, args.model, family, mode), inputs)
    _finish_speech(args, spoken, saved)
    _finish_reply_aloud(mode, outputs.get("global.transcription"))
    return 0


def _finish_reply_aloud(mode: Optional[str], words: Optional[str]) -> None:
    """The words of a reply given aloud, printed after its file."""
    from neurobrix.core.flow.base import requests_speech
    if words and requests_speech(mode):
        print(words)


def _finish_speech(args, spoken: Optional[dict], saved: Optional[str]) -> None:
    """What a request is told of its speech (`core/components/spoken_report`): written beside the sound `saved`, or at the
    file `--word-timestamps` names; printed, or written to `--output`, where it asked for no sound."""
    from neurobrix.core.components.spoken_report import phoneme_lines, write_report
    if spoken is None:
        return
    asked = getattr(args, "word_timestamps", None)
    if saved is not None:
        print(f"SAVED: {write_report(spoken, asked if isinstance(asked, str) else Path(saved).with_suffix('.json'))}")
    elif args.output:
        print(f"SAVED: {write_report(spoken, args.output)}")
    else:
        print(phoneme_lines(spoken))


def _cli_documents_and_controls(args) -> tuple:
    docs_path = getattr(args, "documents", None)
    docs = json.loads(Path(docs_path).read_text(encoding="utf-8")) if docs_path else None
    ctrls = {k: True for k in ("citations", "hallucinations") if getattr(args, k, False)} or None
    return docs, ctrls


from neurobrix.core.runtime.request_options import (
    renders_multiple_outputs as _renders_multiple_outputs,
    shared_multi_seed as _shared_multi_seed,
)


def _prepare_cold_multi_seed(args, family: str, pkg, inputs: dict) -> dict:
    """Fix one shared seed in `inputs` before the first cold `_execute` when `-n > 1`, so slice 0 runs once."""
    if _renders_multiple_outputs(family) and int(getattr(args, "num_images", None) or 1) > 1:
        inputs["global.seed"] = _shared_multi_seed(inputs.get("global.seed"), getattr(pkg, "defaults", None))
    return inputs


def _numbered_output_paths(output_path: str, n: int) -> list:
    """Return `[output_path]` for n <= 1, else `[<stem>_0<ext>, ..., <stem>_{n-1}<ext>]` (C27)."""
    if n <= 1:
        return [output_path]
    p = Path(output_path)
    return [str(p.with_name(f"{p.stem}_{i}{p.suffix}")) for i in range(n)]


def _run_warm_images(client, args, kwargs: dict, output_path: Optional[str], family: str, *, defaults: Optional[dict] = None) -> dict:
    """Execute warm generate once, or n times with one shared seed and batch_image_index=0..n-1 when -n > 1 (C27)."""
    n = int(getattr(args, "num_images", None) or 1)
    if not _renders_multiple_outputs(family) or n <= 1 or not output_path:
        return client.generate(prompt=args.prompt or "", **kwargs)
    eff_seed = _shared_multi_seed(kwargs.get("seed"), defaults)
    last = {}
    for i, out_i in enumerate(_numbered_output_paths(output_path, n)):
        res = client.generate(
            prompt=args.prompt or "",
            **{**kwargs, "seed": eff_seed, "num_images": n, "batch_image_index": i, "output_path": str(Path(out_i).resolve())},
        )
        if res.get("output_path"):
            print(f"SAVED: {res['output_path']}")
        last = res
    return {**last, "output_path": None}


def _save_cold_images(args, outputs, executor, pkg, family, mode, upscale_orig_hw, save_output, output_path: str, inputs: dict) -> Optional[str]:
    """Save 1 output, whose path is returned, or run & save slices 0..n-1 from one shared seed when -n > 1 (C27)."""
    n = int(getattr(args, "num_images", None) or 1)
    if not _renders_multiple_outputs(family) or n <= 1:
        saved = save_output(outputs, output_path, family, executor, pkg, mode=mode, orig_hw=upscale_orig_hw)
        print(f"SAVED: {saved}")
        return saved
    defaults = getattr(pkg, "defaults", None)
    eff_seed = _shared_multi_seed(inputs.get("global.seed"), defaults)
    slice0_ready = (
        inputs.get("global.batch_image_index", 0) == 0
        and (
            inputs.get("global.seed") == eff_seed
            or (inputs.get("global.seed") is None and isinstance(defaults, dict) and defaults.get("seed") == eff_seed)
        )
    )
    paths = _numbered_output_paths(output_path, n)
    for i, out_i in enumerate(paths):
        if i == 0 and slice0_ready:
            cur_out = outputs
        else:
            cur_out = _execute(executor, {**inputs, "global.seed": eff_seed, "global.num_images": n, "global.batch_image_index": i}, args)
        saved = save_output(cur_out, out_i, family, executor, pkg, mode=mode, orig_hw=upscale_orig_hw)
        print(f"SAVED: {saved}")


def _attach_vision_cold_inputs(args, inputs: dict) -> None:
    """Attach Lot C image generation CLI options onto cold executor inputs."""
    for attr, key in (
        ("mask_image", "global.mask_image"), ("reference_image", "global.reference_image"),
        ("num_images", "global.num_images"), ("pag_scale", "global.pag_scale"),
        ("guidance_mode", "global.guidance_mode"), ("decoder", "global.decoder"),
        ("scheduler", "global.scheduler"), ("flow_shift", "global.flow_shift"),
        ("guidance_type", "global.guidance_type"), ("apg_mode", "global.apg_mode"),
        ("stg_scale", "global.stg_scale"), ("stg_layers", "global.stg_layers"),
        ("step_spacing", "global.step_spacing"), ("motion_score", "global.motion_score"), ("lora_path", "global.lora_path"), ("lora_scale", "global.lora_scale"),
        ("style", "global.style"), ("cfg_normalization", "global.cfg_normalization"),
        ("cfg_truncation", "global.cfg_truncation"), ("guidance_interval", "global.guidance_interval"),
        ("reference_guidance", "global.reference_guidance"), ("translate_prompt", "global.translate_prompt"),
    ):
        val = getattr(args, attr, None)
        if val is not None:
            inputs[key] = val


def parse_set_overrides(items) -> dict:
    """Parse `--set key=value` overrides into typed values (JSON list/object, bool, int, float, or str).
    Shared by both cold `cmd_run` and the serving daemon (`Engine._request_inputs`, `Engine.chat`)."""
    out = {}
    for item in items or ():
        if "=" not in str(item):
            log.warning(f"Warning: --set {item} ignored: expected key=value")
            continue
        key, value = str(item).split("=", 1)
        stripped = value.strip()
        if stripped[:1] in ("[", "{"):
            try:
                value = json.loads(stripped)
            except ValueError as exc:
                raise SystemExit(
                    f"--set {key}: value starts with {stripped[:1]!r} so it "
                    f"is read as JSON, and it does not parse ({exc}). "
                    f"Quote it differently rather than have it silently "
                    f"become a string.")
        elif value.lower() in ("true", "false"):
            value = value.lower() == "true"
        elif value.isdigit():
            value = int(value)
        else:
            try:
                value = float(value)
            except ValueError:
                pass
        out[key] = value
    return out


def _resolve_warm_messages(raw):
    """Load `--messages` (JSON file path or already-parsed list) and resolve any local media paths
    to absolute paths before sending to the serving daemon."""
    if isinstance(raw, (str, Path)):
        raw = json.loads(Path(raw).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return raw
    resolved = []
    for turn in raw:
        if not isinstance(turn, dict):
            resolved.append(turn)
            continue
        content = turn.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if (isinstance(part, dict)
                        and part.get("type") in ("image", "video", "audio")
                        and isinstance(part.get("path"), (str, Path))
                        and part["path"]):
                    parts.append({**part, "path": str(Path(part["path"]).expanduser().resolve())})
                else:
                    parts.append(part)
            resolved.append({**turn, "content": parts})
        else:
            resolved.append(turn)
    return resolved


def _attach_optional_warm_kwargs(args, kwargs: dict) -> None:
    from neurobrix.core.flow.spoken_request import OPTIONS as SPOKEN
    from neurobrix.core.runtime.speech_model import ASKED, OPTIONS as SPEECH
    from neurobrix.core.module.audio.spoken_voice import from_anywhere, is_a_file
    from neurobrix.core.module.vision.visual_detail import DETAIL
    for attr, key in (('input_image', 'image_path'), ('last_image', 'last_image_path'),
                      ('input_video', 'input_video'), ('video', 'video_path'), ('mask_image', 'mask_path'),
                      ('reference_audio', 'reference_audio'), ('reference_image', 'reference_image'), ('ngram_lm_model', 'ngram_lm_model')):
        val = getattr(args, attr, None)          # a file is named by its whole path: the daemon runs in another folder
        if val is not None:
            kwargs[key] = [str(Path(one).resolve()) for one in val] if isinstance(val, list) else str(Path(val).resolve())
    _lp = getattr(args, "lora_path", None)
    if _lp is not None:
        def _abs_lora(entry: str) -> str:
            if "=" in entry:
                c, fp = entry.split("=", 1)
                return f"{c.strip()}={Path(fp.strip()).resolve()}"
            return str(Path(entry).resolve())
        kwargs["lora_path"] = [_abs_lora(one) for one in _lp] if isinstance(_lp, list) else _abs_lora(_lp)
    for attr, key in (*((name, name) for name in dict.fromkeys((*SPOKEN, *SPEECH, *ASKED, *(n for n in DETAIL if n != "fps")))), ('speaker', 'speaker'), ('no_voice', 'no_voice'),
                      ('reference_text', 'reference_text'), ('system', 'system'), ('seed', 'seed'), ('negative_prompt', 'negative_prompt'), ('strength', 'strength'), ('thinking', 'enable_thinking'), ('rope_factor', 'rope_factor'),
                      ('word_timestamps', 'word_timestamps'), ('as_made', 'as_made'), ('output_format', 'output_format'),
                      ('beam_size', 'beam_size'), ('best_of', 'best_of'), ('patience', 'patience'),
                      ('length_penalty', 'length_penalty'),
                      ('condition_on_previous_text', 'condition_on_previous_text'),
                      ('compression_ratio_threshold', 'compression_ratio_threshold'),
                      ('logprob_threshold', 'logprob_threshold'), ('no_speech_threshold', 'no_speech_threshold'),
                      ('temperature_increment_on_fallback', 'temperature_increment_on_fallback'), ('clip_timestamps', 'clip_timestamps'),
                      ('hallucination_silence_threshold', 'hallucination_silence_threshold'),
                      ('suppress_tokens', 'suppress_tokens'), ('carry_initial_prompt', 'carry_initial_prompt'),
                      ('prepend_punctuations', 'prepend_punctuations'), ('append_punctuations', 'append_punctuations'),
                      ('decoding_strategy', 'decoding_strategy'), ('score_norm', 'score_norm'),
                      ('softmax_temperature', 'softmax_temperature'), ('maes_num_steps', 'maes_num_steps'),
                      ('maes_prefix_alpha', 'maes_prefix_alpha'), ('maes_expansion_gamma', 'maes_expansion_gamma'),
                      ('maes_expansion_beta', 'maes_expansion_beta'), ('segment_gap_threshold', 'segment_gap_threshold'), ('ngram_lm_alpha', 'ngram_lm_alpha'),
                      ('num_images', 'num_images'), ('pag_scale', 'pag_scale'),
                      ('guidance_mode', 'guidance_mode'), ('decoder', 'decoder'),
                      ('reference_guidance', 'reference_guidance'), ('translate_prompt', 'translate_prompt'),
                      ('scheduler', 'scheduler'), ('flow_shift', 'flow_shift'),
                      ('guidance_type', 'guidance_type'), ('apg_mode', 'apg_mode'),
                      ('stg_scale', 'stg_scale'), ('stg_layers', 'stg_layers'),
                      ('step_spacing', 'step_spacing'), ('motion_score', 'motion_score'), ('lora_scale', 'lora_scale'),
                      ('style', 'style'), ('cfg_normalization', 'cfg_normalization'),
                      ('cfg_truncation', 'cfg_truncation'), ('guidance_interval', 'guidance_interval')):
        val = getattr(args, attr, None)
        if val is not None:
            kwargs[key] = _said_of(key, val)
    if (asked := kwargs.get("speaker")) is not None:
        voices = [from_anywhere(one) if any(map(is_a_file, one.split(","))) else one
                  for one in (asked if isinstance(asked, list) else [asked])]
        kwargs["speaker"] = voices if isinstance(asked, list) else voices[0]
    docs, ctrls = _cli_documents_and_controls(args)
    if docs is not None:
        kwargs["documents"] = docs
    if ctrls is not None:
        kwargs["controls"] = ctrls
    extra_ctk = template_args_of(args)
    if extra_ctk:
        kwargs["chat_template_kwargs"] = extra_ctk
    _msgs = getattr(args, "messages", None)
    if _msgs is not None:
        kwargs["messages"] = _resolve_warm_messages(_msgs)
    _set_items = getattr(args, "set", None)
    if _set_items:
        kwargs["set"] = list(_set_items)
    if getattr(args, "no_resolution_binning", False):
        kwargs["no_resolution_binning"] = True


def _empty_answer(text, tokens) -> Optional[str]:
    """Why an answer of a text family is refused, or None when it holds visible text. An answer whose decoded text is
    absent or only whitespace is a failed run, never a success printed as nothing: the cold run, the warm daemon's
    answer and each `--turns` turn refuse it alike, naming the tokens generated (0: the model ended its answer at
    once; more: every one was a special or a blank token)."""
    if text is not None and text.strip():
        return None
    if text is None:
        return "the run produced no text output"
    return (f"the run produced no visible text: {tokens} token(s) generated, none of them text "
            f"(the answer ended at once or held only special or blank tokens)")


def _finish_stt_format(args, text: str, outputs: dict, stt_fmt: str) -> int:
    from neurobrix.core.module.audio.stt_formats import format_transcription
    payload = {
        "text": text,
        "segments": outputs.get("global.segments") or [],
        "words": outputs.get("global.words") or [],
        "language": outputs.get("global.language_detected"),
        "duration": outputs.get("global.duration"),
    }
    sub_opts = {
        "max_line_width": getattr(args, "max_line_width", None),
        "max_line_count": getattr(args, "max_line_count", None),
        "max_words_per_line": getattr(args, "max_words_per_line", None),
        "highlight_words": bool(getattr(args, "highlight_words", False)),
    }
    if stt_fmt == "all":
        stem = Path(args.output).with_suffix("") if args.output else Path(str(getattr(args, "model", "transcription")).replace("/", "_"))
        try:
            for ext in ("txt", "srt", "vtt", "tsv", "json"):
                out_p = stem.with_suffix(f".{ext}")
                out_p.write_text(format_transcription(payload, ext, **sub_opts), encoding="utf-8")
                print(f"SAVED: {out_p}")
        except ValueError as exc:
            log.error(f"Error: {exc}")
            return 1
        return 0
    try:
        rendered = format_transcription(payload, stt_fmt, **sub_opts)
    except ValueError as exc:
        log.error(f"Error: {exc}")
        return 1
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
        print(f"SAVED: {args.output}")
    else:
        print(rendered, end="")
    return 0


def finish_text(args, outputs, executor, pkg, family, mode, save_output) -> int:
    """A cold run's text answer: printed, or written to --output; its exit code. An answer with no visible text is
    refused (`_empty_answer`): nothing printed, nothing written, exit 1."""
    from neurobrix.core.runtime.output_dispatch import extract_text, extract_token_count, resolve_output_path
    text = extract_text(outputs, executor)
    tokens = extract_token_count(outputs)
    refused = _empty_answer(text, tokens)
    if refused:
        log.error(f"Error: {refused} (outputs: {list(outputs.keys())}); nothing written")
        return 1
    if tokens:
        log.debug(f"[Output] Generated {tokens} tokens")
    stt_fmt = getattr(args, "output_format", None)
    if stt_fmt is None and args.output:
        ext = Path(args.output).suffix.lower().lstrip(".")
        if ext in ("srt", "vtt", "tsv", "json"):
            stt_fmt = ext
    if stt_fmt and (family == "stt" or stt_fmt != "txt"):
        return _finish_stt_format(args, text, outputs, stt_fmt)
    if args.output:
        output_path = resolve_output_path(args.output, args.model, family, mode)
        save_output(outputs, output_path, family, executor, pkg, mode=mode)
        print(f"SAVED: {output_path}")
    else:
        print(text)
    return 0


def _validate_turns_output(args, family: str, mode: Optional[str]) -> Optional[str]:
    """Validate and resolve `--output` for `--turns` before turn 1 runs (allows `.json` or the family's text ext)."""
    out = getattr(args, "output", None)
    if not out:
        return None
    if Path(out).suffix.lower() == ".json":
        return str(out)
    from neurobrix.core.runtime.output_dispatch import resolve_output_path
    return resolve_output_path(out, args.model, family, mode)


def _write_turns_output(out_path: str, records: list) -> None:
    """Write completed `--turns` transcript to `out_path` (JSON list for `.json`, else `[User i]/[Assistant i]` text)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        body = "\n\n".join(f"[User {r['turn']}] {r['user']}\n[Assistant {r['turn']}] {r['assistant']}" for r in records)
        p.write_text(body + "\n", encoding="utf-8")
    print(f"SAVED: {out_path}")


def _print_warm_text_output(args, result: dict, family: str, total_s: float, mode: Optional[str] = None) -> None:
    text = result.get("text") or result.get("transcription") or ""
    tokens = result.get("tokens", 0)
    if tokens:
        log.debug(f"[Output] Generated {tokens} tokens in {total_s}s")
    refused = _empty_answer(text, tokens)
    if refused:
        log.error(f"Error: {refused}; nothing written")
        sys.exit(1)
    stt_fmt = getattr(args, "output_format", None)
    if stt_fmt is None and getattr(args, "output", None):
        ext = Path(args.output).suffix.lower().lstrip(".")
        if ext in ("srt", "vtt", "tsv", "json"):
            stt_fmt = ext
    if stt_fmt and (family == "stt" or stt_fmt != "txt"):
        warm_outputs = {
            "global.segments": result.get("segments") or [],
            "global.words": result.get("words") or [],
            "global.language_detected": result.get("language"),
            "global.duration": result.get("duration"),
        }
        if _finish_stt_format(args, text, warm_outputs, stt_fmt) != 0:
            sys.exit(1)
    elif getattr(args, "output", None):
        from neurobrix.core.runtime.output_dispatch import resolve_output_path
        out_path = resolve_output_path(args.output, args.model, family, mode)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(text, encoding="utf-8")
        print(f"SAVED: {out_path}")
    else:
        print(text)


_DAEMON_CHAT_KEYS = (
    "max_tokens", "temperature", "repetition_penalty", "presence_penalty",
    "top_k", "top_p", "min_p", "seed", "enable_thinking", "rope_factor",
    "chat_template_kwargs", "system", "set",
)


def _run_warm_turns(client, args, turns: list, family: str, mode: Optional[str], kwargs: dict) -> None:
    """Play `--turns` through the serving daemon (`_DaemonsChat` for LLM, `_KeptChat` for VLM/multimodal/audio_llm)."""
    from neurobrix.cli.commands.chat import _DaemonsChat, _KeptChat, _chat_with
    from neurobrix.cli.commands.vlm_turns import cli_media_parts

    out_path = _validate_turns_output(args, family, mode)
    chat_gen_kwargs = {k: v for k, v in kwargs.items() if k in _DAEMON_CHAT_KEYS}
    if getattr(args, "clear_thinking", None) is not None or kwargs.get("documents") is not None or kwargs.get("controls") is not None:
        ctk = dict(chat_gen_kwargs.get("chat_template_kwargs") or {})
        if getattr(args, "clear_thinking", None) is not None:
            ctk["clear_thinking"] = bool(args.clear_thinking)
        if kwargs.get("documents") is not None:
            ctk["documents"] = kwargs["documents"]
        if kwargs.get("controls") is not None:
            ctk["controls"] = kwargs["controls"]
        chat_gen_kwargs["chat_template_kwargs"] = ctk

    chat_session = _chat_with(client, family, dict(chat_gen_kwargs))
    if chat_session is None:
        raise RuntimeError(f"ZERO FALLBACK: --turns is not supported for family {family!r}")

    if isinstance(chat_session, _DaemonsChat):
        chat_session.new()
    elif isinstance(chat_session, _KeptChat):
        kept_kw = {k: v for k, v in kwargs.items()
                   if k not in ("image_path", "input_video", "audio_path", "system", "messages")}
        if mode is not None and "mode" not in kept_kw:
            kept_kw["mode"] = mode
        chat_session._asked = kept_kw
        if getattr(args, "system", None):
            chat_session._turns = [{"role": "system", "content": args.system}]
        for part in cli_media_parts(args):
            chat_session._media.append({
                "type": part["type"],
                "path": str(Path(part["path"]).expanduser().resolve()),
            })

    print(f"\n[Turns] {len(turns)} turns, one served session")
    records = []
    for i, message in enumerate(turns, 1):
        t0 = time.time()
        try:
            result = chat_session.say(message)
        except Exception as e:
            log.error(f"Error: turn {i} failed: {e}")
            client.close()
            sys.exit(1)
        dt = time.time() - t0
        text = result.get("text") or result.get("content") or ""
        refused = _empty_answer(text, result.get("tokens", 0))
        if refused:
            log.error(f"Error: turn {i}: {refused}; nothing written")
            client.close()
            sys.exit(1)
        if result.get("note"):
            print(f"\n[NeuroBrix] {result['note']}")
        print(f"\n[Turn {i}] {dt:.2f}s")
        compaction = result.get("compaction")
        if result.get("summarized") and compaction:
            print(f"[Turn {i}] {compaction['compacted_messages']} earlier messages compacted into the "
                  f"model's own summary")
        print(f"[User {i}] {message}")
        print(f"[Assistant {i}] {text}", flush=True)
        records.append({"turn": i, "user": message, "assistant": text})
    if out_path:
        _write_turns_output(out_path, records)


def _try_warm_path(args, *, turns=None) -> bool:
    """Attempt warm-path execution via running daemon. Returns True if handled."""
    from neurobrix.serving.client import DaemonClient

    if not DaemonClient.is_running():
        return False

    try:
        client = DaemonClient()
        client.connect()
        status = client.status()
    except Exception:
        return False

    # Only use warm path if daemon has the same model loaded
    if status.get("model") != args.model:
        client.close()
        return False

    log.info(f"Using the running daemon (PID {DaemonClient.get_pid()})")

    # The warm path carries every sampling flag the cold path does (the daemon used to receive no --top-k, --top-p or
    # --max-tokens and decode at the container's values without a word)
    kwargs = {k: getattr(args, k, None) for k in ("steps", "height", "width", "num_frames", "fps", "cfg", "cfg_2",
                                                  "image_cfg", "control_scale", "temperature", "repetition_penalty",
                                                  "presence_penalty", "top_k", "top_p", "min_p", "max_tokens", "chat_mode")
              if getattr(args, k, None) is not None}
    # Warm-boundary symmetry (doctrine: serving RPCs hide R30 gaps): the
    # resolved mode and speaker travel to the daemon exactly like the
    # cold path ships them to the flow. Mode resolves once, here - the
    # binary-output path block below reuses it.
    # the family decides the mode and the output, as on the cold path: a daemon that states none is refused by name
    family = status.get("family")
    if not family or family == "unknown":
        client.close()
        raise RuntimeError(f"ZERO FALLBACK: the daemon serving {args.model} states no family; its output format cannot "
                           f"be resolved. Restart it: neurobrix stop && neurobrix serve --model {args.model}")
    from neurobrix.core.runtime.output_dispatch import get_output_format, resolve_mode
    mode = resolve_mode(family, args)
    fmt = get_output_format(family)
    if mode is not None:
        kwargs["mode"] = mode
    _attach_optional_warm_kwargs(args, kwargs)
    # the request's consent to a slow plan reaches the daemon (its re-plan after a device out-of-memory descends with it)
    if getattr(args, "accept_slow", False):
        kwargs["accept_slow"] = True

    # Audio models: pass audio_path to daemon
    if getattr(args, 'audio', None):
        kwargs["audio_path"] = str(Path(args.audio).resolve())
        kwargs["from_cli"] = True

    if turns is not None:
        try:
            _run_warm_turns(client, args, turns, family, mode, kwargs)
            client.close()
        except RuntimeError as e:
            log.error(f"Error: the daemon answered: {e}")
            client.close()
            sys.exit(1)
        return True

    # For binary-output families (image, video, audio-wav): pass output_path
    # so daemon saves the file. Text families (llm/vlm/multimodal-text/stt/
    # audio_llm) return text in the JSON response and don't need a server-side
    # save path.
    if fmt != "txt" and not kwargs.get("phonemes_only"):
        from neurobrix.core.runtime.output_dispatch import resolve_output_path
        output_path = resolve_output_path(args.output, args.model, family, mode)
        kwargs["output_path"] = str(Path(output_path).resolve())

    try:
        result = _run_warm_images(client, args, kwargs, locals().get("output_path"), family, defaults=status.get("defaults"))
        client.close()
    except RuntimeError as e:
        # the daemon serving this very model answered: that is the run's answer, never followed by a cold attempt
        log.error(f"Error: the daemon answered: {e}")
        client.close()
        sys.exit(1)

    # Display result - data-driven by family output_format (resolved above)
    timing = result.get("timing", {})
    total_s = timing.get("total_s", 0)

    if fmt == "txt":
        _print_warm_text_output(args, result, family, total_s, mode=mode)
    elif kwargs.get("phonemes_only"):
        _finish_speech(args, result["spoken"], None)
    else:
        saved_path = result.get("output_path")
        if saved_path:
            print(f"SAVED: {saved_path}")
            _finish_speech(args, result.get("spoken"), saved_path)
            _finish_reply_aloud(mode, result.get("text"))
        else:
            log.info(f"Generation complete in {total_s}s")

    return True


def load_turns(args):
    """The `--turns` file: a JSON list of user messages (strings), or None when the run names none. Anything else is
    refused by name, as is a --prompt beside it (the turns ARE the prompts): the command line alone decides it, before
    the container loads. Read for a family that plays turns alone (`settle_request` drops them for any other)."""
    path = getattr(args, "turns", None)
    if path is None:
        return None
    if getattr(args, "prompt", None):
        raise SystemExit("ERROR: --turns plays its own messages; --prompt beside it would be ignored. Give one.")
    if getattr(args, "messages", None):
        raise SystemExit("ERROR: --turns plays its own messages; --messages beside it would be ignored. Give one.")
    try:
        with open(path, encoding="utf-8") as f:
            turns = json.load(f)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"ERROR: --turns {path!r}: {exc}")
    if not isinstance(turns, list) or not turns or not all(isinstance(t, str) and t for t in turns):
        raise SystemExit(f"ERROR: --turns {path!r} must hold a JSON list of non-empty user messages (strings)")
    return turns


def _session_template_kwargs(args, tokenizer, defaults=None) -> dict:
    """Template kwargs (`enable_thinking`, `clear_thinking`, `documents`, `controls`) from CLI flags, validated."""
    from neurobrix.core.module.tokenizer.chat_template import (
        apply_document_kwargs, declared_kwargs, tokenizer_chat_template_text, validate_thinking_toggle,
    )
    tpl = tokenizer_chat_template_text(tokenizer)
    ctk: dict = {}
    if getattr(args, "thinking", None) is not None:
        ctk.update(validate_thinking_toggle(bool(args.thinking), tpl, defaults=defaults))
    if getattr(args, "clear_thinking", None) is not None:
        if "clear_thinking" in declared_kwargs(tpl):
            ctk["clear_thinking"] = bool(args.clear_thinking)
        else:
            log.info("--clear-thinking / --no-clear-thinking is not read by this model's chat template: ignored")
    docs, controls = _cli_documents_and_controls(args)
    for _note in apply_document_kwargs(ctk, docs, controls, tpl):
        log.info(_note)
    extra_ctk = template_args_of(args)
    if extra_ctk:
        from neurobrix.core.module.tokenizer.chat_template import resolve_template_kwargs
        _resolved, _notes = resolve_template_kwargs(extra_ctk, tpl, defaults=defaults)
        ctk.update(_resolved)
        for _note in _notes:
            log.info(_note)
    return ctk


from neurobrix.cli.commands.vlm_turns import switch_yarn_for_turn as _switch_yarn_for_turn, turn_max_tokens as _turn_max_tokens, turn_replanner as _turn_replanner


def _make_turn_generator(args, executor, defaults: dict, base: dict, drain):
    from neurobrix.core.runtime import run_timings
    from neurobrix.core.runtime.output_dispatch import extract_text, extract_token_count

    def generate(token_ids, kv_session, bound):
        active_window = _switch_yarn_for_turn(executor, defaults, len(token_ids), args, kv_session)
        if getattr(args, "max_tokens", None) is None and active_window is not None:
            bound = min(bound, max(1, active_window - len(token_ids)))
        run_timings.begin_request()
        outputs = executor.execute({**base, "global.input_token_ids": token_ids, "global.chat_mode": False,
                                    "global.max_tokens": bound,
                                    **({"global.active_window": active_window} if active_window is not None else {})},
                                   kv_session=kv_session)
        drain()
        run_timings.end_request()
        text = extract_text(outputs, executor)
        refused = _empty_answer(text, extract_token_count(outputs))
        if refused:
            raise RuntimeError(f"ZERO FALLBACK: {refused} ({list(outputs.keys())})")
        out_toks = outputs.get("global.token_ids") or outputs.get("token_ids")
        return {"text": text, **({"token_ids": list(out_toks)} if out_toks is not None else {})}
    return generate


def play_turns(args, turns, executor, pkg, execution_plan, inputs, drain, *, cache_path=None, replan_turn=None) -> int:
    """`neurobrix run --turns`: the messages played as one session through `serving.session.play_turn` - the turn the
    daemon's `chat` plays - on this run's executor and plan: the cache is the session's between turns, each turn
    prefills only its new tokens, every answer is printed with what its turn matched and prefilled."""
    if getattr(args, "profile_kernels", None) is not None:
        refuse_profile_kernels_for_pytorch(executor.mode, args)
    from neurobrix.cli.commands.vlm_turns import play_vlm_turns, turns_use_messages
    if turns_use_messages(args, pkg, inputs):
        return play_vlm_turns(args, turns, executor, pkg, execution_plan, inputs, drain, cache_path=cache_path,
                              replan_turn=replan_turn, turn_max_tokens_fn=_turn_max_tokens, empty_answer_fn=_empty_answer)
    from neurobrix.serving.session import ConversationSession, compaction_policy, play_turn, session_ceiling
    from neurobrix.core.runtime.output_dispatch import extract_text, extract_token_count
    from neurobrix.core.runtime_values import resolve as _resolve_runtime
    from neurobrix.core.runtime import run_timings
    from neurobrix.core.runtime.prompt_length import declared_context_keeps
    declared_context_keeps(pkg.defaults, "--turns")        # the container decides, not its family
    executor.setup()
    tokenizer = executor.modules.get("tokenizer")
    if tokenizer is None:
        raise SystemExit("ERROR: --turns renders the conversation with the model's tokenizer; the run loaded none")
    ceiling, source = session_ceiling(getattr(execution_plan, "kv_cache_plan", None))
    ctk = _session_template_kwargs(args, tokenizer, defaults=pkg.defaults)
    session = ConversationSession(tokenizer=tokenizer, ceiling=ceiling, ceiling_source=source,
                                  policy=lambda: compaction_policy(pkg.defaults, pkg.manifest.get("family")),
                                  chat_template_kwargs=ctk)
    if getattr(args, "system", None):
        session.messages.append({"role": "system", "content": args.system})
    max_tokens = _turn_max_tokens(args, pkg.defaults, ceiling)
    base = {k: v for k, v in inputs.items() if k not in ("global.prompt", "global.chat_mode")}
    print(f"\n[Turns] {len(turns)} turns, one session; ceiling {ceiling} positions ({source})")

    out_path = _validate_turns_output(args, pkg.manifest.get("family", ""), inputs.get("global.mode") or getattr(args, "mode", None))
    # Each turn switches YaRN and clamps its reply bound to active_window (`_switch_yarn_for_turn`).
    generate = _make_turn_generator(args, executor, pkg.defaults, base, drain)

    records = []
    for i, message in enumerate(turns, 1):
        drain()
        t0 = time.time()
        try:
            result = play_turn(session, message, max_tokens, generate)
        except Exception as e:
            print(f"\n[ERROR] turn {i} failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
        dt = time.time() - t0
        if result.get("note"):
            print(f"\n[NeuroBrix] {result['note']}")
        kv = result["kv"]
        print(f"\n[Turn {i}] {kv['prompt']} tokens: {kv['matched']} held by the session's cache, {kv['prefilled']} "
              f"prefilled ({kv['padded']} padding a planned chunk), {kv['held']} held after; {dt:.2f}s")
        print(run_timings.format_line(run_timings.measured()), flush=True)
        if result.get("compaction"):       # compacted before the ceiling: announced (serving/session.py)
            print(f"[Turn {i}] {result['compaction']['compacted_messages']} earlier messages compacted into the "
                  f"model's own summary to stay within {ceiling} positions")
        print(f"[User {i}] {message}")
        print(f"[Assistant {i}] {result['text']}", flush=True)
        records.append({"turn": i, "user": message, "assistant": result["text"]})
    if out_path:
        _write_turns_output(out_path, records)
    sys.exit(0)


def request_decode_bound(args, cached_defaults=None, flow=None, mode=None, prompt_positions=None):
    """The positions a RUN's cache floor is priced for beyond the package's prompt margin (Prism `InputConfig.max_tokens`):
    the `prompt_positions` the plan counted, the image, the video, the sound and the voice among them, and the most tokens
    drawn after them: --max-tokens, else the container's `max_tokens`; a next-token diffusion's creator may bound them by
    the prompt itself (`most_spoken_steps`), and a model that creates an image draws that image's tokens. None when nothing
    bounds what is drawn (the solver's floor then holds the prompt alone), or when the flow caches no prompt of its own."""
    asked, defaults = getattr(args, 'max_tokens', None), cached_defaults
    runs, read = getattr(flow, 'flow', None) or {}, prompt_positions or 0
    if runs.get('type') not in ('autoregressive_generation', 'vlm', 'audio_llm', 'dual_ar', 'next_token_diffusion'):
        return None
    if runs['type'] == 'next_token_diffusion':
        from neurobrix.core.flow.audio_utils import most_spoken_steps
        return read + most_spoken_steps({"global.max_tokens": asked}, defaults, read)
    if _generates(flow) == 'autoregressive_image' and not answers_in_words({"flow": runs}, mode):
        from neurobrix.core.flow.autoregressive import image_token_count
        return read + image_token_count(defaults)
    if asked:
        return read + int(asked)
    if not defaults:
        return None
    from neurobrix.core.runtime.lm_facts import defaults_of_the_request
    req_asked = {
        "global.mode": mode,
        "global.prompt": getattr(args, "prompt", None),
        "global.system": getattr(args, "system", None),
        "global.audio_path": getattr(args, "audio", None),
        "global.messages": getattr(args, "messages", None),
    }
    req_defaults = defaults_of_the_request(defaults or {}, {"flow": runs}, req_asked)
    most = req_defaults.get('max_tokens')
    return most and read + int(most)


def binning_asked(args) -> Optional[bool]:
    """What the request says of resolution binning: False with `--no-resolution-binning`, else the value of
    `--set global.use_resolution_binning=<value>` when given, else None (the container's recorded vendor default).
    One reading for the plan and for the run's inputs, so both size the same request."""
    if getattr(args, "no_resolution_binning", False):
        return False
    for item in getattr(args, "set", None) or []:
        key, eq, value = str(item).partition("=")
        if eq and key.strip() == "global.use_resolution_binning":
            return value.strip().lower() not in ("", "0", "false")
    return None


def binning_inputs(args) -> dict:
    """The run's input that carries `--no-resolution-binning` to the executor's `bin_request` (its REQUEST_FLAG);
    {} when the request says nothing (the container's recorded default holds) or asks for binning by --set."""
    from neurobrix.core.runtime.resolution.resolution_binning import REQUEST_FLAG
    return {REQUEST_FLAG: False} if getattr(args, "no_resolution_binning", False) else {}


def request_size_inputs(args) -> dict:
    """The run's inputs for the size the request asks: global.height / global.width when it names them, and the
    binning flag (`binning_inputs`)."""
    named = {f"global.{k}": getattr(args, k) for k in ("height", "width") if getattr(args, k, None) is not None}
    return {**named, **binning_inputs(args)}


def binned_size(args, topo_path, height: int, width: int) -> tuple:
    """(height, width) the request is planned at: the executor's own classification (`bin_request`) of the size
    asked, with the request's binning word (`binning_asked`). A request it resizes is said once at launch
    (`binning_line`, the vendor's default; both branches pass here)."""
    from neurobrix.core.runtime.resolution.resolution_binning import bin_request, binning_line
    hw = {"height": height, "width": width}
    line = binning_line(bin_request(json.load(open(topo_path, encoding="utf-8")), hw, binning_asked(args)))
    if line:
        log.info(line)
    return hw["height"], hw["width"]


def scoring_request(args) -> bool:
    """Whether the request is a teacher-forced scoring one (`--set global.score_mode=<true value>`): its flow runs the
    head over every prompt position, so Prism prices the head at the prompt's rows (`FlowBindings.head_rows`)."""
    for item in getattr(args, "set", None) or []:
        key, eq, value = str(item).partition("=")
        if eq and key.strip() == "global.score_mode" and value.strip().lower() not in ("", "0", "false"):
            return True
    return False


def _require_container_values(args, manifest: dict, family, cache_path, cached_defaults: dict):
    """Resolve every key the family lists under `required_container_values`: the run refuses by name, the container
    named, when neither the request nor the container declares it. Returns the frame count (a family with no temporal
    axis lists none, and absent is its answer)."""
    from neurobrix.core.config import get_family_config as _get_family_config
    _required = (_get_family_config(family).get("required_container_values") or []) if family else []
    _container_name = (manifest or {}).get("model_name") or cache_path.name
    for _key in _required:
        _flag = _REQUEST_FLAG.get(_key, _key)
        _rt(_key, args, cached_defaults,
            extra=[(f"request.{_flag}", getattr(args, _flag, None))] if _flag != _key else (),
            why=(f"The {family} family requires its container to declare it (required_container_values), and the "
                 f"container {_container_name!r} ({cache_path}) does not."))
    return _rt("num_frames", args, cached_defaults, default=None)


def _request_image_hw(args, cache_path):
    """The (height, width) an image request plans at; None without an image.

    A conditioning image (I2V, `input_processor.is_conditioning_image`): the container's size policy's, by the
    reader the run fits the image with (`input_processor.conditioning_image_size`) - a size the request names is
    checked there, and the image's own size is never the run's. An upscaler's photo: its own size, the one it is
    enlarged from. A VLM's image: its own size when the request names none. Without this the cascade fell through to a cached or
    family default and Prism planned the SAME memory whatever was asked of it - measured 2026-09-17 on
    hat-s-x4: apple_448.png and apple_160x112.png both planned 278 MB, a 22.4x difference in pixels, while the
    per-cell memory gate fed that number could not refuse a cell that held 8408 MB live. If the file cannot be
    read, REFUSE: planning on a declared default for a request of unknown size is how that plan came out."""
    _img_path = next((given for name in ("input_image", "last_image", "video") if (given := getattr(args, name, None))), None)
    if not _img_path:
        return None
    from neurobrix.core.module.vision.input_processor import (
        conditioning_image_size, input_photo_size, is_conditioning_image, is_upscaler,
    )
    _topo_path = Path(cache_path) / "topology.json"
    if is_conditioning_image(json.loads(_topo_path.read_text(encoding="utf-8")) if _topo_path.exists() else {}, cache_path):
        return conditioning_image_size(cache_path, _img_path, getattr(args, 'height', None),
                                       getattr(args, 'width', None))
    if not is_upscaler(cache_path) and (getattr(args, 'height', None) or getattr(args, 'width', None)):
        return None
    try:
        return input_photo_size(cache_path, _img_path)
    except (OSError, ValueError) as _e:
        raise MissingRuntimeValue(
            f"the request names an input image the engine cannot read "
            f"({_img_path!r}: {type(_e).__name__}: {_e}), so its height and "
            f"width are unknown. Planning on a declared default for a "
            f"request of unknown size is what this refusal exists to "
            f"prevent - pass --height/--width, or give a readable image."
        ) from _e


def container_defaults(cache_path) -> dict:
    """The container's runtime/defaults.json, {} when it carries none."""
    defaults_path = Path(cache_path) / "runtime" / "defaults.json"
    return json.load(open(defaults_path, encoding="utf-8")) if defaults_path.exists() else {}


def note_the_size(cached_defaults: dict, args) -> None:
    """Show, on the user's INFO line, the container's `size_note` when the request names a size other than the
    declared default (`size_policy.size_notice`): the vendor's statement is help, never a gate."""
    from neurobrix.core.runtime.size_policy import size_notice
    line = size_notice(cached_defaults, getattr(args, "height", None), getattr(args, "width", None))
    if line:
        log.info(line)


def _generates(flow) -> Optional[str]:
    """What the plan's `flow` generates token by token, as its container names it (`flow.generation.type`)."""
    return ((getattr(flow, "flow", None) or {}).get("generation") or {}).get("type")


def _request_decode_tokens(args, flow, mode):
    if _generates(flow) == "autoregressive_image" and not answers_in_words({"flow": flow.flow}, mode):
        return None
    return getattr(args, "max_tokens", None)


def _vace_video_dims(args, cache_path, topology, defaults, manifest, height, width, num_frames):
    model = manifest.get("model_name") or "the container"
    if getattr(args, "video", None) and topology:
        from neurobrix.core.flow.video_start import video_start
        from neurobrix.core.module.vision.vace_inputs import vace_video_geometry
        vg = vace_video_geometry(cache_path, topology, defaults, args.video,
                                 getattr(args, "mask_image", None), model)
        if vg is not None:
            height, width, num_frames = vg
        elif video_start(cache_path, topology, model) is not None:
            from neurobrix.core.module.vision.video_frames import frame_count
            num_frames = int(frame_count(str(args.video)))
    return height, width, num_frames


def planned_size(args, cached_defaults, cache_path) -> tuple:
    """(height, width) a request is planned at, None for a model with no spatial extent: one rule for a run, for a
    daemon at its load (a request that names nothing) and for each request a daemon serves (`serving/request_plan`)."""
    # Resolution for the Prism activation estimate MUST match the resolution the
    # executor actually generates at - otherwise Prism over/under-estimates the VAE
    # activation and mis-decides tiling/placement (a 1024x1024 estimate for a video
    # rendered at 512x512 force-tiled a VAE that fits natively - tile seams). The
    # executor's chain is mirrored: the request, then the container.
    # An upscaler reads no size but its photo's: the network's own input for it, None while no request brings one.
    from neurobrix.core.module.vision.input_processor import is_upscaler, upscale_input_size
    if is_upscaler(cache_path):
        _up_hw = _request_image_hw(args, cache_path)
        if _up_hw is None and getattr(args, "input_video", None):
            from neurobrix.core.module.vision.upscale_pipeline import probe_video_hw
            _up_hw = probe_video_hw(str(args.input_video))
        _base_hw = upscale_input_size(cache_path, _up_hw)
        if _base_hw is None:
            return (None, None)
        from neurobrix.core.module.vision.upscale_pipeline import compute_upscale_plan_hw
        return compute_upscale_plan_hw(_base_hw[0], _base_hw[1], cache_path, vars(args) if hasattr(args, "__dict__") else {})
    topo_path = Path(cache_path) / "topology.json"
    if getattr(args, "video", None) and topo_path.exists():
        from neurobrix.core.module.vision.vace_inputs import vace_video_geometry
        _vg = vace_video_geometry(cache_path, json.loads(topo_path.read_text(encoding="utf-8")), cached_defaults,
                                  args.video, getattr(args, "mask_image", None))
        if _vg is not None:
            return _vg[0], _vg[1]
    # The image request's size (`_request_image_hw`): a conditioning image's from the container's size policy,
    # any other image's own.
    _img_hw = _request_image_hw(args, cache_path)

    # OPTIONAL: a speech model, a TTS or an LLM has no spatial extent. Requiring
    # height/width of every model refused whisper, Kokoro and TinyLlama outright
    # - the same over-reach as demanding a VAE scale from a model with no VAE.
    # Where a spatial request exists the image supplies them, so they are never
    # silently absent for the models that need them.
    height = _rt("height", args, cached_defaults,
                 extra=[("the input image's height", _img_hw[0] if _img_hw else None)], default=None)
    width = _rt("width", args, cached_defaults,
                extra=[("the input image's width", _img_hw[1] if _img_hw else None)], default=None)
    # Resolution binning (the vendor's `use_resolution_binning`, recorded under
    # `flow.resolution_binning`): the executor classifies the request to its trained bin before
    # anything is sized (`executor._build_merged_defaults` -> `bin_request`), so the whole pipeline
    # runs at the bin. The plan is sized at the same bin, by the same function - Sana-1024 was
    # planned at 320 x 512 and ran at 768 x 1280 (the census walk, 2026-09-29).
    topo_path = Path(cache_path) / "topology.json"
    if height is not None and width is not None and topo_path.exists():
        height, width = binned_size(args, topo_path, height, width)
    return height, width


def _text_prompt_tokens(args, manifest: dict, family, cache_path, topo_path, topology: dict,
                        defaults: dict, voice: dict) -> Optional[int]:
    """Token count of a text-only autoregressive/speech request, refused by name past the model context window."""
    from neurobrix.core.runtime.output_dispatch import resolve_mode
    prompt = getattr(args, 'prompt', None)
    if (prompt is None or "tokenizer" not in (manifest.get("modules") or {}) or not topo_path.exists()
            or any(getattr(args, a, None) for a in ("input_image", "input_video", "audio", "messages"))
            or topology["flow"].get("type") == "audio_llm"          # counted with its turn: `_rows_seen_or_heard`
            or answers_in_words(topology, resolve_mode(family, args))):
        return None
    from neurobrix.core.runtime.prompt_length import run_prompt_tokens
    _docs, _ctrls = _cli_documents_and_controls(args)
    _extra_ctk = template_args_of(args) or None
    return run_prompt_tokens(
        cache_path, prompt, defaults, getattr(args, "max_tokens", None),
        enable_thinking=getattr(args, "thinking", None), system=getattr(args, "system", None), voice=voice,
        chat_mode=getattr(args, "chat_mode", None), max_context=getattr(args, "max_context", None),
        documents=_docs, controls=_ctrls, rope_factor=getattr(args, "rope_factor", None),
        chat_template_kwargs=_extra_ctk,
    )


def _rows_seen_or_heard(args, flow, defaults: Optional[dict] = None) -> Optional[int]:
    """The prompt rows of a request to a model that sees or hears: its text, and one per vector of the image, the video or
    the sound beside it (`FlowBindings.prompt_rows`); None for any other model. Refuses past the model context window."""
    if flow is None:
        return None
    asked = {f"global.{name}": getattr(args, option, None) for name, option in (
        ("prompt", "prompt"), ("system", "system"), ("language", "language"), ("enable_thinking", "thinking"))}
    rows = flow.prompt_rows({name: given for name, given in asked.items() if given is not None})
    if rows is not None and defaults:
        from neurobrix.core.runtime.lm_facts import defaults_of_the_request
        from neurobrix.core.runtime.prompt_length import refuse_past_window
        req_asked = {
            **flow.voice,
            **{name: given for name, given in asked.items() if given is not None},
            "global.audio_path": getattr(args, "audio", None),
        }
        if flow.messages is not None:
            req_asked["global.messages"] = flow.messages
        elif getattr(args, "messages", None) is not None:
            req_asked["global.messages"] = getattr(args, "messages")
        if "global.mode" not in req_asked and getattr(args, "mode", None) is not None:
            req_asked["global.mode"] = getattr(args, "mode")
        topology = flow.topology
        gen = ((topology.get("flow") or {}).get("generation") or {}).get("type")
        if gen == "autoregressive_image" and not answers_in_words(topology, req_asked.get("global.mode")):
            from neurobrix.core.flow.autoregressive import image_token_count
            refuse_past_window(rows, defaults, getattr(args, "max_tokens", None),
                               max_context=getattr(args, "max_context", None),
                               rope_factor=getattr(args, "rope_factor", None),
                               fixed_decode_tokens=image_token_count(defaults))
        else:
            req_defaults = defaults_of_the_request(defaults, topology, req_asked)
            refuse_past_window(rows, req_defaults, getattr(args, "max_tokens", None),
                               max_context=getattr(args, "max_context", None),
                               rope_factor=getattr(args, "rope_factor", None))
    return rows


def _inputs_carried(args) -> frozenset:
    """The senses a request speaks to: its images, videos, sounds and voice, beside its prompt or in its turns; and what a
    voice that reads phonemes is asked for, which decides the parts it loads."""
    from neurobrix.core.runtime.prompt_rows import media_asked
    given = {name: getattr(args, name, None) for name in ("input_image", "last_image", "input_video", "audio", "reference_audio",
                                                          "phonemes", "phonemes_only", "speaker", "task")}
    seen, heard = media_asked(getattr(args, "messages", None), given["input_image"] or given["last_image"],
                              given["input_video"], given["audio"])
    asked = {"audio": heard, "voice": given["reference_audio"], "phonemes": given["phonemes"], "phonemes_only": given["phonemes_only"],
             "transformer_tagger": getattr(args, "tagger", None) == "transformer",
             "voice_heard": given["task"] and (given["reference_audio"] or given["speaker"])}
    return frozenset([*(sense for sense, _path in seen), *(name for name, there in asked.items() if there)])



def _image_gen_reference_dims(args, cache_path, topology, mode, height, width):
    if mode != "image" or not isinstance(((topology.get("flow") or {}).get("image_gen") or {}).get("reference"), dict):
        return height, width
    ref_path = getattr(args, "input_image", None)
    if not ref_path and getattr(args, "messages", None):
        from neurobrix.core.flow.conversation import media_of
        ref_path = next((pt["path"] for pt in media_of(args.messages, "image")), None)
    if not ref_path:
        return height, width
    from neurobrix.core.module.vision.visual import pre_resized_image
    from neurobrix.core.runtime.resolution.resolution_binning import classify, read_contract
    binning = read_contract(topology)
    if binning is None or not binning.bins:
        return height, width
    pre = pre_resized_image(cache_path, ref_path)
    return classify(pre.height, pre.width, binning)


def request_input_config(args, manifest: dict, family, cache_path):
    """The InputConfig Prism plans a request with: the request's own facts (--height, --width,
    the input image's size, the prompt as a batch of one, guidance doubling the batch), then the
    container's defaults, the container's own output size and VAE scale, the manifest's dtype - in
    that order (`_rt`); never a family file. One implementation: `cmd_run` plans with it, and the
    derived census (tools/derived_census.py) binds a component's symbols from it without running
    anything."""
    InputConfig = _branch_door.names("prism", "", "InputConfig")[0]
    defaults_path = cache_path / "runtime" / "defaults.json"
    cached_defaults = json.loads(defaults_path.read_text(encoding="utf-8")) if defaults_path.exists() else {}

    height, width = planned_size(args, cached_defaults, cache_path)
    _topo_path = cache_path / "topology.json"
    _topology = json.load(open(_topo_path, encoding="utf-8")) if _topo_path.exists() else {}

    # OPTIONAL by nature: a model without a VAE has no scale factor, a model without a temporal axis has no
    # compression. Both are the VAE components' declared `config.*` (contract 2.2, `resolution.container_size`, the
    # brick the executor sizes its latents with): absent is a legitimate answer for these two, and only for these two.
    from neurobrix.core.runtime.resolution.container_size import vae_scale_factor, vae_temporal_ratio
    vae_scale = vae_scale_factor(cache_path)
    # A MODEL value is the request's or the container's, never the family file. Every key a family lists under
    # `required_container_values` (video: the frame count, the steps, the guidance scale, the frame rate) is resolved
    # here: the run refuses by name, the container named, when neither the request nor the container declares it.
    # Any other family has no temporal axis, and absent is its answer for the frame count.
    num_frames = _require_container_values(args, manifest, family, cache_path, cached_defaults)
    height, width, num_frames = _vace_video_dims(args, cache_path, _topology, cached_defaults, manifest, height, width, num_frames)
    temporal_compression = vae_temporal_ratio(cache_path)
    from neurobrix.core.module.vision.vace_inputs import reference_count
    vace_num_refs = reference_count(getattr(args, "reference_image", None), cache_path, _topology, manifest.get("model_name") or "the container") or 0

    _single = 1 if (getattr(args, 'input_image', None)
                    or getattr(args, 'messages', None)
                    or getattr(args, 'audio', None)
                    or getattr(args, 'prompt', None)) else None
    request_batch = _branch_door.names("prism", "request_config", "request_batch")[0]
    batch_size, guidance_passes = request_batch(args, cached_defaults, _single, _topology, cache_path)

    from neurobrix.core.components.text_to_phonemes import longest_segment
    from neurobrix.core.runtime.output_dispatch import resolve_mode
    from neurobrix.core.runtime.speech_model import ASKED
    seq_len = longest_segment(_topology, cache_path)
    _mode = resolve_mode(family, args)
    height, width = _image_gen_reference_dims(args, cache_path, _topology, _mode, height, width)
    _voice = {"global.mode": _mode, **{f"global.{n}": getattr(args, n, None) for n in ("prompt", "reference_audio", "reference_text", "speaker", "no_voice", "speed", *ASKED)}}
    if seq_len is None:
        seq_len = _text_prompt_tokens(args, manifest, family, cache_path, _topo_path, _topology, cached_defaults, _voice)

    # The flow's per-component bindings (CFG batch, a diffusion encoder's length, the denoiser's
    # text axis, a FLUX denoiser's packed inputs) - `pytorch.prism.flow_bindings`, one for the plan
    # and the derived census.
    FlowBindings = _branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
    from neurobrix.cli.commands.vlm_turns import turns_preview_messages
    _fb_messages = getattr(args, "messages", None) or turns_preview_messages(args, _topology, cached_defaults, _mode)
    _flow = (FlowBindings(json.load(open(_topo_path, encoding="utf-8")), cache_path, manifest.get("model_name"),
                          image_path=None if _fb_messages else getattr(args, "input_image", None),
                          video_path=None if _fb_messages else getattr(args, "input_video", None), detail=asked_detail(args),
                          sound_path=None if _fb_messages else getattr(args, "audio", None), messages=_fb_messages,
                          voice=_voice)
             if _topo_path.exists() else None)

    if seq_len is None:
        seq_len = _rows_seen_or_heard(args, _flow, cached_defaults)

    from neurobrix.core.runtime.resolution.i2v_spec import frames_told_of
    told_frames = frames_told_of(args, cache_path, _topology, manifest["model_name"], num_frames)

    # The request's output mode, resolved as `cmd_run` resolves it for the flow (`global.mode`): it
    # decides the legs the flow runs, so the components Prism prices.
    input_config = InputConfig(
        batch_size=batch_size, height=height, width=width, seq_len=seq_len,
        max_tokens=request_decode_bound(args, cached_defaults, _flow, _mode, seq_len),
        rope_factor=getattr(args, 'rope_factor', None),
        # the weights `--quantize-weights` casts are priced at the width the run holds them in (Prism's quant_price)
        max_context=getattr(args, "max_context", None), quantize_weights=getattr(args, "quantize_weights", None), lora_path=getattr(args, "lora_path", None),
        decode_tokens=_request_decode_tokens(args, _flow, _mode),
        steps=(getattr(args, "steps", None) or cached_defaults.get("num_inference_steps")),
        # the captured decode steps a speculating request keeps are priced (pytorch Prism's sequence_graph_reserve)
        flow=_flow, speculative=getattr(args, "speculative", None), scoring=scoring_request(args),
        guidance_passes=guidance_passes, mode=_mode, inputs=_inputs_carried(args),
        vae_scale=vae_scale, num_frames=num_frames, vace_num_refs=vace_num_refs, told_frames=told_frames, temporal_compression=temporal_compression,
        resolved={"global.from_cli": True, **{f"global.{k}": getattr(args, k) for k in ("beam_size", "best_of", "temperature") if getattr(args, k, None) is not None}},
    )

    # The loop must keep its state's shape at THIS request, read from its graph - refused by name before anything
    # loads (pytorch/prism/loop_state.py: Allegro at 360x640 ran a step and died in the scheduler, 45 vs 44).
    if _flow is not None:
        refuse_a_state_the_loop_cannot_keep = _branch_door.names("prism", "loop_state", "refuse_a_state_the_loop_cannot_keep")[0]
        refuse_a_state_the_loop_cannot_keep(_flow.topology, _flow.graph, input_config, manifest.get("model_name"))

    return input_config


def _record_compiled_growth(sampler, cache_path, hw_profile, stop: bool = True):
    """The MPS driver peak excess above the live tensor peak of a compiled run (runtime_growth.COMPILED_MPS_METHOD)."""
    if sampler is not None and getattr(sampler, "peak_excess_start", None) is not None and getattr(hw_profile, "devices", None):
        from neurobrix.core.runtime import runtime_growth as _rg
        from neurobrix.core.runtime.precision_contract import registry_model_name as _rmn
        if stop:
            sampler.stop()
        grown = _rg.record(_rmn(cache_path), "compiled", hw_profile.devices[0].architecture,
                           {0: sampler.peak_excess_start / 2**20}, {0: sampler.peak_excess / 2**20})
        if grown is not None:
            log.debug(f"[RuntimeGrowth] the MPS driver peak excess grew {grown:.0f} MB during this run (recorded for Prism)")
        return grown
    return None


def record_process_growth(growth, cache_path, hw_profile):
    """What the engine's runtime grew to outside its allocator since `growth_baseline`, recorded for Prism
    (runtime_growth); None when nothing was measured."""
    if growth is None:
        return None
    from neurobrix.core.runtime import runtime_growth as _rg
    from neurobrix.core.runtime.precision_contract import registry_model_name as _rmn
    engine, reader, devices, before = growth
    grown = _rg.record(_rmn(cache_path), engine, hw_profile.devices[0].architecture, before,
                       reader.untracked_mb(devices), method=getattr(reader, "METHOD", None))
    if grown is not None:
        log.debug(f"[RuntimeGrowth] the {engine} runtime grew {grown:.0f} MB outside the allocator during this run "
                  f"(recorded for Prism)")
    return grown


def growth_baseline(execution_mode, hw_profile):
    """What the runtime itself holds outside every allocator (core/runtime/runtime_growth.py), read before the executor
    exists, on either engine with discrete accelerators; None on unified memory (`compiled_sampler` reads it there) and
    under a census shadow, which measures nothing."""
    if not getattr(hw_profile, "devices", None) or any(
            getattr(d, "has_unified_memory", False) for d in hw_profile.devices):
        return None
    engine = "compiled" if execution_mode in ("compiled", "sequential") else "triton"
    if engine == "triton":
        from neurobrix.kernels import census as _census_g      # the Triton dispatch's shadow: no such import in PyTorch
        if _census_g.active():
            return None
    reader = _branch_door.module("core.runtime", "runtime_growth", mode=execution_mode)
    # the PROFILE's cards (rule 1): reading every visible card made the run open a context on each of them
    devices = _branch_door.module("cli", "commands.run", mode=execution_mode).device_indices(hw_profile)
    return (engine, reader, devices, reader.untracked_mb(devices)) if devices else None


def run_device_peak(execution_mode, sampled_peak):
    """The run's device peak in bytes, each engine through its own allocator: the PyTorch branch through torch (CUDA's
    reserved peak over every card, else the MPS sampler), the Triton branch through its allocator; None unread."""
    if execution_mode in ("compiled", "sequential"):
        return _branch_door.module("cli", "commands.run", mode=execution_mode).device_peak(sampled_peak)
    return _branch_door.module("cli", "commands.run", mode=execution_mode).device_peak()


def compiled_sampler(execution_mode):
    """The compiled branch's device-peak sampler where its runtime keeps no peak (MPS), started; None elsewhere."""
    if execution_mode not in ("compiled", "sequential"):
        return None
    return _branch_door.module("core", "device_utils", mode=execution_mode).sampled_device_peak()


def _replan_consent(args, hw_profile) -> dict:
    """A run's consent for `arm_replan`: `--accept-slow` lets it descend below a plan that ran out of device memory, and
    a plan Prism gives it mid-flight passes the consent the planned one did (`gate_run_plan`)."""
    return {"consented": lambda: bool(getattr(args, "accept_slow", False)),
            "consent": lambda plan: slow_consent.gate_run_plan(args, plan, hw_profile, tokens=getattr(args, "max_tokens", None),
                                                  steps=getattr(args, "steps", None))}


def arm_replan(executor, execution_mode, container, hw_profile, input_config, cache_path, sampler, growth,
               persistent=None, consented=None, consent=None) -> None:
    """The run's recovery from a device out-of-memory at a component (core/runtime/replan.py) with its engine's facts: its
    OOM (compiled: torch's OutOfMemoryError or the vendor file's untyped message; triton: DeviceOOMError), its growth;
    `persistent`: a serving daemon's warm or cold decision for a plan (`Replan.persistent`), None for a run; `consented`
    and `consent`: the user's consent to a slow plan (`Replan.consented`, the descent below a plan that failed) and the
    gate a re-planned plan passes (`Replan.consent`)."""
    PrismSolver = _branch_door.names("prism", "", "PrismSolver")[0]
    from neurobrix.core.runtime.replan import Replan, in_chain
    if execution_mode in ("compiled", "sequential"):
        is_oom = _branch_door.module("cli", "commands.run", mode=execution_mode).device_oom_test(hw_profile)
        def record():
            process = record_process_growth(growth, cache_path, hw_profile)
            return process if process is not None else _record_compiled_growth(sampler, cache_path, hw_profile, stop=False)
    else:
        is_oom = _branch_door.module("cli", "commands.run", mode=execution_mode).device_oom_test()
        record = lambda: record_process_growth(growth, cache_path, hw_profile)
    # a daemon's plan is priced as it was at its load (`solve_served`: every component it serves warm held at once), on
    # either engine, so its re-plan reads the room the load read; a run's is priced as a run
    served = persistent is not None

    def solve(declined=(), **facts):
        # `facts`: what the engine's re-plan measured (`observed`, a component's demand where it ran out of device
        # memory)
        plan = PrismSolver().solve_smart(container, hw_profile, input_config, mode=execution_mode, declined=declined,
                                         serve_mode=served, **facts)
        if getattr(plan, "execution_door", None):
            raise RuntimeError(plan.execution_door)
        return plan

    def record_observed(comp_name: str, activation_mb: float, split: bool = False, stretch=None):
        if not getattr(hw_profile, "devices", None):
            return None
        from neurobrix.core.memory import observed_demand as _od
        from neurobrix.core.runtime.precision_contract import registry_model_name as _rmn
        engine = _branch_door.engine_of(execution_mode)     # the entry the branch's Prism reads (`engine_of(mode)`)
        return _od.record_persisted(_rmn(cache_path), engine, hw_profile.devices[0].architecture,
                                    comp_name, activation_mb, split=split, stretch=stretch)

    executor.replan = Replan(is_device_oom=lambda e: in_chain(e, is_oom), record_growth=record, solve=solve,
                             persistent=persistent, consented=consented, consent=consent,
                             record_observed=record_observed)


class _PlanGateRefusal(RuntimeError):
    """Refusal at container/mode validation before Prism planning."""


def _check_build_mode_gates(cache_path: Path, model_label: str, family: str, mode: Optional[str]) -> None:
    from neurobrix.core.runtime.build_modes import build_refuses_mode
    from neurobrix.core.runtime.output_dispatch import get_family_config

    topo_path = cache_path / "topology.json"
    if not topo_path.exists():
        return
    with open(topo_path, encoding="utf-8") as f:
        topo = json.load(f)
    mm_strict = bool(get_family_config(family).get("modes", {}).get("multimodal_strict", False))
    refusal = build_refuses_mode(topo, mode, multimodal_strict=mm_strict)
    if refusal:
        raise _PlanGateRefusal(f"'{model_label}': {refusal}. Re-import a container built for that mode to use it.")


def _resolve_plan_hw_profile(args, execution_mode: str, cache_path: Path):
    get_or_create_default_profile = _branch_door.names("prism", "autodetect", "get_or_create_default_profile")[0]
    launch_profile = _branch_door.names("prism", "loader", "launch_profile")[0]
    hardware_id = getattr(args, "hardware", None) or get_or_create_default_profile()
    return launch_profile(hardware_id, execution_mode, container_dir=cache_path)


def model_context(cache_path, components, args) -> Optional[dict]:
    """The context a request that states nothing to read is planned for: the window the model declares
    (`lm_facts.declared_context`, its config's max_position_embeddings), capped by --max-context
    (`price.effective_kv_window`, the serving session's rule). {"tokens", "declared", "max_context"}, or None when the
    request carries a prompt, a conversation or a sound counted as one (`_rows_seen_or_heard`), or the model declares no
    context window."""
    if any(getattr(args, name, None) is not None and getattr(args, name) != "" for name in ("prompt", "turns", "messages")):
        return None
    from neurobrix.core.runtime.lm_facts import declared_context
    from neurobrix.core.state.price import effective_kv_window, validate_max_context
    topo_path = Path(cache_path) / "topology.json"
    topology = json.loads(topo_path.read_text(encoding="utf-8")) if topo_path.exists() else {}
    declared = declared_context(container_defaults(cache_path), topology)
    listens = (topology.get("flow") or {}).get("type") in ("audio_llm", "vlm") and getattr(args, "audio", None)
    if not declared or listens:
        return None
    cap = validate_max_context(getattr(args, "max_context", None))
    from neurobrix.core.runtime.long_context import effective_long_context_window
    eff = effective_long_context_window(
        container_defaults(cache_path), serve_mode=True,
        rope_factor=getattr(args, "rope_factor", None), max_context=cap,
    )
    return {"tokens": eff or effective_kv_window(declared, cap), "declared": declared, "max_context": cap}


def context_line(context: dict) -> str:
    """The plan text's line saying which context a prompt-less plan was made for."""
    cap = context["max_context"]
    source = ("the model's own context window (its config's max_position_embeddings)" if cap is None or
              cap >= context["declared"] else
              f"--max-context {cap}, below the model's own context window of {context['declared']} tokens (its "
              f"config's max_position_embeddings)")
    return (f"context         {context['tokens']} tokens: {source}. No --prompt was given, so this is the plan of a "
            f"session at that context, as neurobrix serve plans it (a prompt is prefilled in chunks); give --prompt "
            f"to plan one run of that prompt")


def _say_the_plan(args, planned: dict) -> int:
    """--explain-plan: the plan, and nothing after it: no weights load, no card is touched beyond what the hardware
    profile read. What is printed is the plan object the runtime would have received, after the context it was made
    for when no prompt was given (`context_line`)."""
    explain_plan, plan_record = _branch_door.names("prism", "solver", "explain_plan", "plan_record")
    log.debug("[plan] --explain-plan: the placement decision, read from the plan the runtime would receive")
    context, execution_plan = planned["context"], planned["execution_plan"]
    if getattr(args, "json", False):
        from neurobrix.cli.json_out import emit
        emit("explain-plan", {"model": getattr(args, "model", None), **plan_record(execution_plan),
                              **({"context": context} if context else {})})
    else:
        if context:
            print(context_line(context))
        print(explain_plan(execution_plan))
    return 0


def _create_executor(RuntimeExecutor, pkg, execution_plan, execution_mode: str, args):
    executor = RuntimeExecutor(pkg, execution_plan, mode=execution_mode)
    _attach_serving_kv_runtime(executor, args, execution_mode)
    return executor


def _apply_cold_yarn(executor, pkg, seq_len: Optional[int], args, inputs: Optional[dict]):
    from neurobrix.core.runtime.long_context import clamp_turn_max_tokens, parse_long_context, resolve_yarn_turn
    defaults = getattr(pkg, "defaults", None)
    if not defaults or parse_long_context(defaults) is None:
        return executor
    if seq_len is None and getattr(args, "rope_factor", None) is None:
        return executor
    plan, active_window = resolve_yarn_turn(
        pkg.defaults, int(seq_len or 0), getattr(args, "max_tokens", None),
        rope_factor=getattr(args, "rope_factor", None), max_context=getattr(args, "max_context", None),
    )
    if plan is not None and hasattr(executor, "set_yarn_plan"):
        executor.set_yarn_plan(plan)
    if inputs is not None and active_window is not None:
        inputs["global.active_window"] = active_window
        from neurobrix.core.config.container_contract import read_fact
        has_default_max_tokens = (
            "max_tokens" in pkg.defaults
            and read_fact(pkg.defaults, "max_tokens", where="runtime/defaults.json", kind=int, nullable=True) is not None
        )
        if seq_len and inputs.get("global.max_tokens") is None and has_default_max_tokens:
            clamped = clamp_turn_max_tokens(pkg.defaults, int(seq_len), getattr(args, "max_tokens", None), active_window)
            if clamped is not None:
                inputs["global.max_tokens"] = clamped
    return executor


def _attach_serving_kv_runtime(executor, args, execution_mode: str) -> None:
    """Validate and attach opt-in KV & acceleration runtime options onto `executor`."""
    from neurobrix.cli.commands.serve import accel_runtime_kwargs_from, kv_runtime_kwargs_from
    kv_kw = kv_runtime_kwargs_from(args)
    accel_kw = accel_runtime_kwargs_from(args)
    if kv_kw:
        if not hasattr(executor, "kv_quant"):
            raise ValueError(
                f"KV runtime flags ({sorted(kv_kw)}) are not supported by mode {execution_mode!r} on this branch yet"
            )
        executor.kv_quant = str(kv_kw.get("kv_quant", "none"))
        executor.chunked_prefill_tokens = int(kv_kw.get("chunked_prefill_tokens", 0) or 0)
    if "speculative" in accel_kw:
        if not hasattr(executor, "speculative"):
            raise ValueError(
                f"--speculative is not supported by mode {execution_mode!r} on this branch yet"
            )
        executor.speculative = str(accel_kw["speculative"])
    if "quantize_weights" in accel_kw:
        if execution_mode == "sequential" or not hasattr(executor, "quantize_weights"):
            raise ValueError(
                f"--quantize-weights is not supported by mode {execution_mode!r} on this branch yet"
            )
        executor.quantize_weights = str(accel_kw["quantize_weights"])
    if accel_kw.get("drop_original_weights"):
        if execution_mode == "sequential" or not hasattr(executor, "drop_original_weights"):
            raise ValueError(
                f"ZERO FALLBACK: --drop-original-weights is not supported by mode {execution_mode!r} on this branch yet"
            )
        executor.drop_original_weights = True


def _solve(container, hw_profile, input_config, execution_mode: str, replan: bool, context,
           *, ssd_stream_budget_mb: int = 0):
    """(plan, input config): a serving session's plan at `context` (the prism's `solve_served`), else the request's."""
    from neurobrix.core.state.price import require_ssd_stream_support
    if context is not None:
        solve_served = _branch_door.names("prism", "served_prefill", "solve_served")[0]
        kw = require_ssd_stream_support(solve_served, execution_mode, ssd_stream_budget_mb)
        return solve_served(container, hw_profile, input_config, mode=execution_mode, replan=replan, **kw)
    PrismSolver = _branch_door.names("prism", "", "PrismSolver")[0]
    kw = require_ssd_stream_support(PrismSolver.__init__, execution_mode, ssd_stream_budget_mb)
    return PrismSolver(**kw).solve_smart(container, hw_profile, input_config, mode=execution_mode,
                                         replan=replan), input_config


def settle_request(args, model, *, required: bool = True, waived: tuple = ()) -> Optional[str]:
    """The mode the request runs as on `model`. `--input` is put on the option it stands for; what the model does not
    read is taken off the request and said in one line (`core/runtime/request_options`); with `required`, an input the
    model cannot run without is refused by the name of its option. A request already settled comes out the same."""
    from neurobrix.core.runtime.output_dispatch import route_generic_input, validate_required_inputs
    from neurobrix.core.runtime.request_options import refuse_a_missing_input, settle
    if getattr(args, "input", None) and route_generic_input(model.family, args) is None:
        log.info(f"--input is not read by {model.name}: ignored")
    settled = settle(model, vars(args))
    if settled.mode is not None:
        args.mode = settled.mode
    for name, value in {**dict.fromkeys(settled.unread), **settled.runs_as}.items():
        setattr(args, name, value)
    if settled.said:
        log.info(settled.said)
    if model.family == "stt" and isinstance(getattr(args, "word_timestamps", None), str):
        log.info(f"--word-timestamps {args.word_timestamps}: {model.name} gives its times in the transcription "
                 f"(--output-format json): the file is ignored")
    if required:
        validate_required_inputs(model.family, args, waived=waived)
        refuse_a_missing_input(model, vars(args), settled.mode)
    return settled.mode


def _settle_before_any_work(args) -> Optional[list]:
    """The request settled on its installed model before a daemon starts or a weight loads, whichever path answers it;
    returns its `--turns`, read before a first run unpacks the container. A dry plan's missing inputs are its own to
    judge (`plan_container`)."""
    from neurobrix.core.runtime.capabilities import declared_flags
    from neurobrix.core.config import get_family_config
    from neurobrix.core.runtime.request_options import installed_model
    from neurobrix.nbx.cache import ensure_extracted, manifest_of
    path = find_model(args.model)
    manifest = manifest_of(path)
    plays_turns = "--turns" in declared_flags((get_family_config(manifest.get("family")).get("inputs") or {}).get("required"))
    turns = load_turns(args) if plays_turns else None
    settle_request(args, installed_model(ensure_extracted(path), manifest), required=not getattr(args, "explain_plan", False))
    return turns if getattr(args, "turns", None) else None


def plan_container(
    container_or_path,
    args,
    execution_mode: str,
    *,
    model_label: Optional[str] = None,
    hw_profile=None,
    validate_inputs: bool = True,
    replan: bool = False,
    check_execution_door: bool = False,
    context_without_prompt: bool = False,
) -> dict:
    """Shared planning brick used by `neurobrix run --explain-plan`, `neurobrix run`, and `neurobrix plan`.
    `context_without_prompt` (--explain-plan): a request with no --prompt nor --turns on a model that declares a context
    window is planned as a serving session at that context (`model_context`, the prism's `solve_served`), never
    refused for its missing prompt; the result's "context" names it (None otherwise)."""
    from neurobrix.core.flow.latent_conditioning import refuse_an_unserved_mode
    from neurobrix.core.flow.picture_start import zero_is_a_strength
    from neurobrix.core.runtime.request_options import installed_model
    from neurobrix.nbx import NBXContainer

    container = container_or_path if isinstance(container_or_path, NBXContainer) else NBXContainer.load(str(container_or_path))
    manifest = whole_manifest(container)        # a partial install is refused by name before any plan
    label = model_label or manifest.get("model_name") or str(container.cache_path)
    family = manifest.get("family")
    if family is None:
        raise _PlanGateRefusal(f"'family' missing in manifest for '{label}'.")

    cache_path = container._cache_path
    assert cache_path is not None
    neural_components = container.get_neural_components()
    context = model_context(cache_path, neural_components, args) if context_without_prompt else None

    try:
        model = installed_model(cache_path, manifest)
        mode = settle_request(args, model, required=validate_inputs, waived=("--prompt",) if context else ())
        refuse_an_unserved_mode(mode, model.topology, getattr(args, "strength", None),
                                 zero=zero_is_a_strength(cache_path, model.topology, model.name))
    except (RuntimeError, ValueError) as e:
        raise _PlanGateRefusal(str(e)) from e

    _check_build_mode_gates(cache_path, str(label), family, mode)
    return _plan_settled(container, manifest, family, mode, args, execution_mode, neural_components, context, hw_profile,
                         replan, check_execution_door)


def _plan_settled(container, manifest: dict, family: str, mode, args, execution_mode: str, neural_components, context,
                  hw_profile, replan: bool, check_execution_door: bool) -> dict:
    """`plan_container` of a request already settled on its model: the hardware, the request's sizes, the plan."""
    cache_path = container.cache_path
    log.debug(f"   Components: {[c.name for c in neural_components]}")

    log.debug("[2/4] Solving hardware allocation...")
    if hw_profile is None:
        hw_profile = _resolve_plan_hw_profile(args, execution_mode, cache_path)
    log.debug(f"   Profile: {hw_profile.id} ({hw_profile.total_vram_gb:.1f} GB)")

    cached_defaults = container_defaults(cache_path)
    note_the_size(cached_defaults, args)
    input_config = request_input_config(args, manifest, family, cache_path)

    from neurobrix.core.runtime import first_measure

    def solve():
        return _solve(container, hw_profile, input_config, execution_mode, replan, context,
                      ssd_stream_budget_mb=int(getattr(args, "ssd_stream_budget_mb", 0) or 0))

    def measure(names):      # only for a request about to run: a plan that is read plays nothing
        return check_execution_door and first_measure.measured_for(
            container, execution_mode, names, input_config, args, hardware=getattr(args, "hardware", None),
            accept_slow=bool(getattr(args, "accept_slow", False)))
    execution_plan, input_config = first_measure.planned(solve, measure)
    if check_execution_door and getattr(execution_plan, "execution_door", None):
        raise RuntimeError(execution_plan.execution_door)
    return {
        "container": container,
        "manifest": manifest,
        "family": family,
        "mode": mode,
        "cache_path": cache_path,
        "hw_profile": hw_profile,
        "cached_defaults": cached_defaults,
        "input_config": input_config,
        "execution_plan": execution_plan,
        "context": context,
    }


def run_command(args):
    """`neurobrix run` as the command line enters it. An Intel GPU's refusal at run time (the Level Zero
    backend) is said by name, recorded, and the request started again once on the CPU (pytorch/prism/intel_refusal.py);
    anything else is the run's own."""
    from neurobrix.cli.engine_choice import asked_mode
    if (mode := asked_mode(args)) is None:
        # several engine flags: no branch is chosen, none is read; cmd_run's choice refuses them (and an error before
        # that choice is refused the same way, by explicit_engine_mode in the handler below)
        autodetect = intel_refusal = None
    else:
        from neurobrix.core.runtime import engines
        engines.require_engine(mode)           # a PyTorch mode without torch: refused by name before any Prism is read
        _branch_door.choose(mode)              # the hardware is read below, by this branch's Prism
        autodetect, intel_refusal = _branch_door.names("prism", "", "autodetect", "intel_refusal")
        intel_refusal.announce()
        autodetect.ACTIVE_HARDWARE_ID = None   # this run's: set once its profile is chosen (cmd_run)
    try:
        return cmd_run(args)
    except Exception as exc:
        # the Triton engine has no plan that fits the card, the PyTorch engine has the CPU plan: refused by name when
        # the engine was forced, else its consent asked and the request started again under it (does not return)
        from neurobrix.cli.slow_consent import offer_the_cpu_plan
        offer_the_cpu_plan(exc, forced=explicit_engine_mode(args) is not None,
                           accept_slow=bool(getattr(args, "accept_slow", False)), model=getattr(args, "model", None))
        # does not return when it starts the request again; a profile given with --hardware is never replaced, and
        # a refusal before any profile was chosen names no device: the error stands
        from neurobrix.cli.device_release import given_back
        intel_refusal.handle(exc, autodetect.ACTIVE_HARDWARE_ID, bool(getattr(args, "hardware", None)),
                             ["-m", "neurobrix"] + sys.argv[1:], release=given_back(exc))
        raise


def _pipeline_failed(exc, args, drain) -> None:
    """The run's failure during its execution, said once (`cli.fail`, exit 1), the device drained first. A re-plan
    after a device out-of-memory that found no plan of the Triton engine on the card while the PyTorch engine has the
    CPU plan (`CpuPlanUnderPyTorch`): on the default engine, the CPU plan is offered first, as for a refusal before the
    run (`offer_the_cpu_plan`: its consent asked, given it the command starts again under that engine; does not
    return); a forced engine keeps the named refusal, said once by `_fail`."""
    if explicit_engine_mode(args) is None:
        from neurobrix.cli.slow_consent import offer_the_cpu_plan
        offer_the_cpu_plan(exc, forced=False, accept_slow=bool(getattr(args, "accept_slow", False)),
                           model=getattr(args, "model", None))
    from neurobrix.cli import fail     # one line; the traceback under -vv / NBX_LOG=debug (the gate's row reads it)
    fail(exc, what="the pipeline failed: ", drain=drain)


def refuse_profile_kernels_for_pytorch(mode: str, args) -> None:
    """Refuse --profile-kernels by name for PyTorch modes before --turns or _execute runs."""
    if getattr(args, "profile_kernels", None) is not None and mode in _branch_door.PYTORCH_MODES:
        raise RuntimeError(
            "ZERO FALLBACK: --profile-kernels is only supported on the Triton engine "
            f"(--triton / --triton-sequential), not on PyTorch mode {mode!r}."
        )


def _execute(executor, inputs, args):
    """`_run_the_request`, its sound written to its file as it is made for `--stream`."""
    if not getattr(args, "as_made", None):
        return _run_the_request(executor, inputs, args)
    from neurobrix.core.module.audio.sound_as_made import written_as_made
    from neurobrix.core.runtime.output_dispatch import resolve_mode, resolve_output_path
    family = executor.pkg.manifest["family"]
    with written_as_made(
        resolve_output_path(args.output, args.model, family, resolve_mode(family, args)),
        executor.pkg.topology,
        executor.pkg.defaults,
        model=executor.pkg.manifest.get("model_name") or "",
    ):
        return _run_the_request(executor, inputs, args)


def _run_the_request(executor, inputs, args):
    """The request's execution; asked with --profile-kernels [JSON] (Triton modes only; refused by name on PyTorch
    modes), inside the library's kernel-time session (nbxtensor.profile.kernel_times), its table printed (and
    written as JSON to the path given)."""
    if getattr(args, "profile_kernels", None) is None:
        return executor.execute(inputs)
    refuse_profile_kernels_for_pytorch(executor.mode, args)
    return _branch_door.module("cli", "commands.run", mode=executor.mode).profiled_call(
        lambda: executor.execute(inputs), args.profile_kernels or None)


def _attach_input_video(args, pkg, inputs: dict, cache_path, *, mode=None) -> None:
    """The video a request asks about (--input-video), or what the turns of its conversation show (--messages), read as
    finely as it asks (`visual_detail`), plus the image-gen reference tensor on `--mode image --input-image`."""
    from neurobrix.core.module.vision.input_processor import conversation_visuals, prepare_image_gen_reference, prepare_video_inputs
    inputs.update(conversation_visuals(pkg.topology, cache_path, getattr(args, "messages", None), asked_detail(args),
                                       mode=mode, model_name=pkg.manifest.get("model_name")))
    if mode == "image" and getattr(args, "input_image", None):
        inputs.update(prepare_image_gen_reference(pkg.topology, pkg.manifest.get("model_name"), cache_path, args.input_image))
    if not getattr(args, "input_video", None):
        return
    inputs.update(prepare_video_inputs(pkg.topology, pkg.manifest.get("model_name"), args.input_video, cache_path,
                                       asked_detail(args)))


def _attach_run_conditioning_inputs(args, inputs: dict) -> None:
    if args.prompt:
        inputs["global.prompt"] = args.prompt
    if getattr(args, "messages", None):
        inputs[MESSAGES] = args.messages
    if getattr(args, 'audio', None):
        inputs["global.audio_path"] = args.audio
        inputs["global.from_cli"] = True
    if getattr(args, "system", None):
        inputs["global.system"] = args.system
    if getattr(args, "negative_prompt", None) is not None:
        inputs["global.negative_prompt"] = args.negative_prompt
    if getattr(args, "strength", None) is not None:
        inputs["global.strength"] = float(args.strength)
    _attach_vision_cold_inputs(args, inputs)
    if getattr(args, "thinking", None) is not None:
        inputs["global.enable_thinking"] = bool(args.thinking)


def cmd_run(args):
    """Generate output using NeuroBrix Runtime."""
    # A confirmation run serves the certified directory only (the owner's method, 2026-09-28):
    # said to the engine before any kernel is defined, and never answered by a daemon, whose
    # process keeps its own autotune state.
    if getattr(args, "certified_only", False):
        _os_dbg.environ["NBX_AUTOTUNE_CERTIFIED_ONLY"] = "1"

    # The user's --model is the model's one name (its recorded hub name): resolved to its cache entry here,
    # once; every later use below is the entry's.
    if args.model is not None:
        from neurobrix.cli.utils import resolve_model_arg
        args.model = resolve_model_arg(args.model)

    # Auto-detect model from running daemon if --model omitted
    if args.model is None:
        from neurobrix.serving.client import DaemonClient
        if DaemonClient.is_running():
            try:
                client = DaemonClient()
                client.connect()
                status = client.status()
                args.model = status.get("model")
                client.close()
            except Exception:
                pass
        if args.model is None:
            log.error("Error: --model is required when no daemon is running.")
            sys.exit(1)

    # A session of turns is played here, through the engine's own session code (never by a daemon's generate)
    try:
        turns = _settle_before_any_work(args)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        log.error(f"Error: {e}")
        sys.exit(1)

    _dispatch_served_or_guard_ephemeral(args, turns)

    # DATA-DRIVEN: Find model by scanning all family directories
    try:
        nbx_path = find_model(args.model)
    except FileNotFoundError as e:
        log.error(f"Error: {e}")
        sys.exit(1)

    # The engine: ONE rule for every command that runs a model (cli/engine_choice.py), resolved BEFORE the container
    # gates: capability gates (e.g. the audio-mode engine gate) need the resolved engine name.
    from neurobrix.cli.engine_choice import choose_engine, declare_for
    execution_mode = choose_engine(args, log)
    if execution_mode is None:
        return 1
    # the runtime this run builds, imported only now: the executor resolves to the chosen branch's (nothing
    # branch-bound is imported before the choice)
    from neurobrix.core.runtime.loader import NBXRuntimeLoader
    RuntimeExecutor = _branch_door.module("core.runtime", "executor").RuntimeExecutor
    if execution_mode in ("triton", "triton_sequential"):
        _branch_door.module("cli", "commands.run", mode=execution_mode).prewarm_compiler()          # Triton's 1.3 s cache key, computed while the model loads

    # 1-2. Load NBX Container, validate mode/gates, and solve hardware allocation (shared with `neurobrix plan`)
    log.debug("[1/4] Loading NBX container...")
    from neurobrix.core.runtime import run_timings
    run_timings.open_container()
    try:
        planned = plan_container(
            nbx_path,
            args,
            execution_mode,
            model_label=args.model,
            validate_inputs=True,
            replan=not getattr(args, "explain_plan", False),
            check_execution_door=not getattr(args, "explain_plan", False),
            context_without_prompt=bool(getattr(args, "explain_plan", False)),
        )
    except _PlanGateRefusal as e:
        log.error(f"Error: {e}")
        sys.exit(1)
    container = planned["container"]
    manifest = planned["manifest"]
    _built = manifest.get("created_at")
    if _built:
        log.debug(f"Container: built {_built}  ({nbx_path})")
    family = planned["family"]
    mode = planned["mode"]
    cache_path = planned["cache_path"]
    hw_profile = planned["hw_profile"]
    cached_defaults = planned["cached_defaults"]
    input_config = planned["input_config"]
    height, width, num_frames = input_config.height, input_config.width, input_config.num_frames
    execution_plan = planned["execution_plan"]

    # Apply CPU optimizations from hardware profile
    if hw_profile.cpu:
        apply_cpu_config = _branch_door.names("prism", "cpu_config", "apply_cpu_config")[0]
        apply_cpu_config(
            cpu=hw_profile.cpu,
            strategy=execution_plan.strategy,
            device_count=hw_profile.device_count,
            mode=execution_mode,
        )

    log.debug(f"   Strategy: {execution_plan.strategy}")
    # The choice, said out loud. Prism scores every viable strategy and takes
    # the fastest - invisible unless printed, and an engine that decides
    # without saying so is indistinguishable from one that decides badly.
    if plan_why_unsaid(execution_plan):
        log.debug(f"   Why:      {plan_why_unsaid(execution_plan)}")
    _cards = sorted({
        d for a in execution_plan.components.values()
        for d in (getattr(a, "devices", None) or [])
    })
    if _cards:
        log.debug(f"   Devices:  {', '.join(_cards)}"
                  f"  ({execution_plan.total_memory_mb:.0f} MB planned)")
    if getattr(execution_plan, "host_footprint", None):
        _host_summary = _branch_door.names("prism", "host_footprint", "summary")[0]
        log.debug(f"   Host:     {_host_summary(execution_plan.host_footprint)}")
    for comp_name, alloc in execution_plan.components.items():
        log.debug(f"   {comp_name} → {alloc.device}")

    if getattr(args, "explain_plan", False):
        return _say_the_plan(args, planned)

    # 3. Slow-plan consent gate + Load RuntimePackage
    slow_consent.gate_run_plan(args, execution_plan, planned["hw_profile"], tokens=getattr(args, "max_tokens", None), steps=args.steps)
    pkg = NBXRuntimeLoader().load(str(nbx_path))

    # 4. Build Universal Inputs Dictionary
    log.debug("[4/4] Preparing inputs...")

    inputs, upscale_orig_hw = {}, None

    if args.steps is not None:
        inputs["global.num_inference_steps"] = args.steps
    inputs.update(request_size_inputs(args))
    if num_frames is not None:
        # The frame count the CLI RESOLVED (request → container defaults → family), not only the
        # raw argument: a video flow reading `global.num_frames` for its image conditioning
        # refused every request that named none (Allegro-TI2V, CogVideoX-5b-I2V in the
        # census, 2026-09-21) while the container declared 88 and 49.
        inputs["global.num_frames"] = int(num_frames)
    if getattr(args, 'fps', None) is not None:
        inputs["global.fps"] = args.fps
    if turns is None and any(getattr(args, name, None) for name in ("input_image", "last_image", "video")):
        # Image input routed through the shared CLI/daemon brick (mirror
        # of AudioInputProcessor; numpy DSP core shared with the triton
        # path, R34) - single source of truth, output_dispatch pattern.
        from neurobrix.core.module.vision.input_processor import image_gen_detail, prepare_image_inputs
        inputs.update(prepare_image_inputs(
            pkg.topology, pkg.manifest.get("model_name"), args.input_image,
            cache_path, height=height, width=width, size_asked=bool(args.height or args.width),
            num_frames=int(num_frames or 0), last_image_path=getattr(args, "last_image", None),
            video_path=getattr(args, "video", None), video_at=getattr(args, "video_at", None),
            video_frames=getattr(args, "video_frames", None), detail=image_gen_detail(pkg.topology, mode, asked_detail(args))))
        if _os_dbg.environ.get("NBX_DEBUG") == "1":
            _img = inputs.get("global.image")
            log.debug(f"   [Inputs] image clip {tuple(getattr(_img, 'shape', ()))} from num_frames={num_frames!r} "
                      f"(request {getattr(args, 'num_frames', None)!r}, container {cached_defaults.get('num_frames')!r})")
        # Upscaler metadata, not a runtime input: the image's size before the window pad, handed to the save
        # (`output_dispatch.save_image`, the crop every entry point shares - `nbx upscale` and the server pass it
        # too). Dropped here until 2026-10-21, `run` saved the pad's mirrored rows: HAT-S at 150x100 returned
        # 640x448 with the apple's reflection under it, not 600x400.
        upscale_orig_hw = inputs.pop("_upscale_orig_hw", None)

    if turns is None: _attach_input_video(args, pkg, inputs, cache_path, mode=mode)
    _attach_run_conditioning_inputs(args, inputs)

    # VACE control conditioning (vendor WanVACEPipeline): the control encoder takes the pair
    # [V * (1 - M), V * M] - inactive and reactive - stacked on the batch axis, and the brick
    # folds the pixel mask M into the mask channels. No --input-image: V is zeros and M ones
    # (the all-generate path); an image: V is its padded clip and its frame is the kept one.
    # Data-driven by the loop denoiser's declared vace_control_conditioning (contract 2.2).
    from neurobrix.core.module.vision.vace_inputs import prepare_vace_inputs as _prepare_vace
    _vace_desc = _prepare_vace(
        pkg.cache_path, pkg.topology, cached_defaults, pkg.manifest.get("model_name") or "the container", inputs,
        height=height, width=width, num_frames=num_frames,
        video_path=getattr(args, "video", None), mask_path=getattr(args, "mask_image", None), reference_images=getattr(args, "reference_image", None))
    if _vace_desc is not None:
        log.debug(f"   VACE control: pair {list(inputs['global.image'].shape)} ({_vace_desc}) "
                  f"-> vae_encoder, pixel mask {list(inputs['global.vace_pixel_mask'].shape)}")

    _bind_draws(args, inputs)
    # Resolved output mode travels to the flow handlers (the speech leg
    # activates on global.mode == "audio" + topology.flow.speech; every
    # other handler ignores the key). Speaker preset rides along for
    # speech-capable builds.
    if mode is not None:
        inputs["global.mode"] = mode
    _bind_audio_speech_inputs(args, inputs)

    log.debug(f"   CLI inputs: {list(inputs.keys())}")

    if args.seed is not None:
        inputs["global.seed"] = args.seed
        if execution_mode in ("compiled", "sequential"):
            # The PyTorch branch's RNG. The Triton flows seed their own
            # streams from global.seed (R33: a --triton run never loads torch).
            _branch_door.module("cli", "commands.run", mode=execution_mode).seed_run(args.seed)
        log.debug(f"   global.seed = {args.seed}")

    # Universal --set injection
    if args.set:
        for key, value in parse_set_overrides(args.set).items():
            inputs[key] = value
            shown = value if not isinstance(value, list) else (
                f"[{len(value)} values: {value[:4]}...]" if len(value) > 8 else value)
            log.debug(f"   {key} = {shown}")

    log.debug(f"   Total inputs: {len(inputs)}")

    # 5. Determine Execution Engine Mode
    # 6. Execute (engine resolved before the container gates, above)
    log.debug(f"[Execute] Running pipeline... (engine: {execution_mode})")

    # Data-driven hardware capability surface for Triton kernel wrappers.
    # Set once per process from the resolved PrismProfile.
    #
    # GATED ON THE MODE, because the surface it configures belongs to the
    # Triton wrappers and the ATen path never touches them. Importing that
    # module pulls the kernel op modules, which carry real @triton.jit
    # decorators and cannot exist without a Triton wheel - and macOS has
    # none. Measured 2026-09-10 by blocking the module: a compiled run died
    # with `No module named 'triton'` AFTER Prism had chosen `single_gpu`
    # and the engine had printed `Engine: COMPILED`, so a fresh Mac could
    # not start the engine in ANY mode.
    # The plan's cards and the run's --proof-card, declared to the library: the only cards the element-wise proof's
    # worker may run on (engine_choice.run_cards; qa 24/11: never every visible card).
    declare_for(execution_mode, hw_profile, plan=execution_plan, proof_card=getattr(args, "proof_card", None))
    # What the runtime itself grows to during the run, outside every allocator (core/runtime/runtime_growth.py): read
    # before the executor exists and at the run's end, on either engine with discrete accelerators; recorded per model.
    _growth = growth_baseline(execution_mode, hw_profile)
    executor = _apply_cold_yarn(_create_executor(RuntimeExecutor, pkg, execution_plan, execution_mode, args), pkg, getattr(input_config, "seq_len", None), args, inputs)

    def _drain_device():
        # The wall clock below brackets the device work: each engine drains
        # its own device - the ATen branch through torch, the Triton branch
        # through the allocator's runtime (R33: no torch in that process).
        if execution_mode in ("compiled", "sequential"):
            from neurobrix.core.device_utils import sync_plan
            sync_plan(execution_plan)                 # the plan's devices, never the runtime's current one
        else:
            _branch_door.module("cli", "commands.run", mode=execution_mode).drain_current()

    _sampled_peak = compiled_sampler(execution_mode)      # MPS keeps no peak counter: its driver is read through the run
    arm_replan(executor, execution_mode, container, hw_profile, input_config, cache_path, _sampled_peak, _growth, **_replan_consent(args, hw_profile))
    if turns is not None:
        return play_turns(args, turns, executor, pkg, execution_plan, inputs, _drain_device, cache_path=cache_path, replan_turn=_turn_replanner(args, container, manifest, family, cache_path, hw_profile, execution_mode, request_input_config, _solve))
    try:
        _drain_device()
        t_exec_start = time.time()
        run_timings.begin_request()
        outputs = _execute(executor, _prepare_cold_multi_seed(args, family, pkg, inputs), args)
        _drain_device()
        run_timings.end_request()
        t_exec_total = time.time() - t_exec_start
    except Exception as e:
        _record_compiled_growth(_sampled_peak, cache_path, hw_profile)
        _pipeline_failed(e, args, _drain_device)

    log.info(f"[Timing] Total execution: {t_exec_total:.2f}s")
    # The run's four timings on one parseable line (core/runtime/run_timings.py), read by the gate (NBX_LOG=debug).
    log.debug(run_timings.format_line(run_timings.measured()))
    # The run's device peak (rule 3: every gate cell writes it to the register), each engine through its own allocator.
    _peak = run_device_peak(execution_mode, _sampled_peak)
    log.debug(run_timings.format_peak(None if _peak is None else _peak / 2**20))
    _record_compiled_growth(_sampled_peak, cache_path, hw_profile)
    record_process_growth(_growth, cache_path, hw_profile)

    # 7. Save output - DATA-DRIVEN by family YAML output_format
    family = pkg.manifest.get("family")
    if family is None:
        raise RuntimeError(
            f"ZERO FALLBACK: 'family' missing in manifest for model '{args.model}'.\n"
            f"Model data incomplete. Re-import: neurobrix remove {args.model} && "
            f"neurobrix import <org>/<model>"
        )

    from neurobrix.core.runtime.output_dispatch import get_output_format
    save_output = _branch_door.module("core.runtime", "output_dispatch").save_output

    from neurobrix.kernels import census as _census_out
    if _census_out.active():
        # A shadow run has no artefact to write: its product is the key record.
        log.debug("[census] shadow run complete - keys recorded, no output written")
        return 0
    fmt = get_output_format(family)

    # Text-output families: print to stdout; only write file if --output given.
    if fmt == "txt":
        sys.exit(finish_text(args, outputs, executor, pkg, family, mode, save_output))

    # Binary-output families (image, video, audio-wav, multimodal-image)
    return _finish_file(args, outputs, family, executor, pkg, mode, upscale_orig_hw, save_output, inputs)
