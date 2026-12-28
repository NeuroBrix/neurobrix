"""Multi-turn `neurobrix run --turns` on the `vlm` flow (`global.messages`), keeping full history via
`core/flow/conversation.play_kept_turn` (the same rule as `cli/commands/chat._KeptChat`). Pure Python, no tensor."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from neurobrix import branch_door as _branch_door
from neurobrix.core.flow.conversation import MESSAGES, play_kept_turn, user_turn
from neurobrix.core.module.vision.visual_detail import asked_detail
from neurobrix.core.runtime.lm_facts import answers_in_words, lm_component, reads_rows_at_every_layer


def cli_media_parts(args) -> list:
    """Media parts (`image`, `video`, `audio`) from CLI flags on `args`, preserving repeated flags."""
    from neurobrix.core.runtime.request_options import SENSES
    return [
        {"type": sense, "path": str(path)}
        for sense, opt in SENSES.items()
        if (given := getattr(args, opt, None))
        for path in (given if isinstance(given, (list, tuple)) else [given])
    ]


def turns_preview_messages(args, topology: dict, defaults: dict, mode: Optional[str]) -> Optional[list]:
    """Turn-1 messages preview for `FlowBindings` when `--turns` is combined with CLI media."""
    if not getattr(args, "turns", None) or not (topology.get("flow") or {}).get("vlm"):
        return None
    media = cli_media_parts(args)
    if not media:
        return None
    first_text = ""
    try:
        loaded = json.loads(Path(str(args.turns)).read_text(encoding="utf-8"))
        if isinstance(loaded, list) and loaded and isinstance(loaded[0], str):
            first_text = loaded[0]
    except (OSError, ValueError):
        pass
    from neurobrix.core.flow.placed_prompt import a_users_turn
    return a_users_turn(topology, defaults, {"global.prompt": first_text, "global.system": getattr(args, "system", None),
                                             "global.mode": mode}, media)


def turns_use_messages(args, pkg, inputs: dict) -> bool:
    """Whether `play_turns` must execute via `global.messages` (the `vlm` flow) instead of an AR `ConversationSession`."""
    if cli_media_parts(args):
        return True
    topology = getattr(pkg, "topology", None) or {}
    mode = inputs.get("global.mode") or getattr(args, "mode", None)
    if answers_in_words(topology, mode):
        return True
    flow = topology.get("flow") or {}
    if flow.get("type") != "vlm":
        return False
    lm_name = lm_component(topology)
    if not lm_name:
        return False
    if reads_rows_at_every_layer(topology, lm_name):
        return True
    prefix = f"{lm_name}."
    lm_ports = {c["to"][len(prefix):] for c in (topology.get("connections") or []) if (c.get("to") or "").startswith(prefix)}
    return "vision_hidden_states" in lm_ports or any(
        p.endswith("_pos_masks") and (f"{p[:-len('_pos_masks')]}_embeds" in lm_ports
                                      or f"{p[:-len('_pos_masks')]}_hidden_states" in lm_ports)
        for p in lm_ports
    )


def _first_turn_message(args, pkg, text: str, mode: Optional[str], cache_dir) -> dict:
    media = cli_media_parts(args)
    if not media:
        return user_turn(text)
    from neurobrix.core.flow.placed_prompt import a_users_turn
    turns = a_users_turn(pkg.topology, pkg.defaults, {"global.prompt": text, "global.mode": mode}, media)
    if getattr(args, "video_sound", False):
        from neurobrix.core.runtime.request_options import model_of, with_the_sounds_of_its_videos
        model = model_of(cache_dir or Path("."), pkg.manifest, pkg.topology, pkg.defaults)
        turns = with_the_sounds_of_its_videos(model, turns, vars(args))
    return turns[-1]


def vlm_turn_prompt_rows(args, pkg, cache_dir, tokenizer, messages: list, mode: Optional[str]) -> int:
    """Count prefilled LM rows for one VLM turn via `FlowBindings`, falling back to `tokenizer` without a cache dir."""
    if cache_dir is not None and (Path(cache_dir) / "topology.json").exists():
        from neurobrix.core.runtime.speech_model import ASKED
        voice = {"global.mode": mode, **{f"global.{n}": getattr(args, n, None)
                                         for n in ("prompt", "reference_audio", "reference_text", "speaker", "no_voice", "speed", *ASKED)}}
        FlowBindings = _branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
        fb = FlowBindings(pkg.topology, cache_dir, pkg.manifest.get("model_name"),
                          detail=asked_detail(args), messages=messages, voice=voice)
        asked = {f"global.{n}": getattr(args, o, None)
                 for n, o in (("system", "system"), ("language", "language"), ("enable_thinking", "thinking"))
                 if getattr(args, o, None) is not None}
        rows = fb.prompt_rows(asked)
        if rows is not None:
            return int(rows)
    return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))


def _execute_vlm_turn(args, executor, pkg, execution_plan, turn_base, cache_dir, tokenizer, mode,
                      ceiling, source, max_tokens, messages, drain, replan_turn, empty_answer_fn) -> dict:
    from neurobrix.core.module.vision.input_processor import conversation_visuals
    from neurobrix.core.runtime import run_timings
    from neurobrix.core.runtime.output_dispatch import text_answer
    from neurobrix.core.runtime.prompt_length import bound_note, decode_bound
    visuals = (conversation_visuals(pkg.topology, cache_dir, messages, asked_detail(args),
                                    mode=mode, model_name=pkg.manifest.get("model_name"))
               if cache_dir is not None else {})
    prompt_rows = vlm_turn_prompt_rows(args, pkg, cache_dir, tokenizer, messages, mode)
    bound = decode_bound(prompt_rows, ceiling, source, max_tokens)
    note = bound_note(prompt_rows, ceiling, source, max_tokens, bound)
    kv_plan = getattr(getattr(executor, "plan", execution_plan), "kv_cache_plan", None)
    cur_mcl = getattr(kv_plan, "max_cache_len", None)
    if replan_turn is not None and cur_mcl is not None and prompt_rows + bound > int(cur_mcl) and prompt_rows + bound <= ceiling:
        executor.replan_between_requests(lambda: replan_turn(messages, prompt_rows, bound), persistent=lambda _p: False)
    turn_inputs = {**turn_base, **visuals, MESSAGES: list(messages), "global.max_tokens": bound}
    run_timings.begin_request()
    outputs = executor.execute(turn_inputs)
    drain()
    run_timings.end_request()
    ans = text_answer(outputs, executor)
    if refused := empty_answer_fn(ans["text"], ans["tokens"]):
        raise RuntimeError(f"ZERO FALLBACK: {refused} ({list(outputs.keys())})")
    content, rc, out_ids = ans["text"], None, ans.get("token_ids")
    if out_ids is not None:
        from neurobrix.serving.openai_api.turn import marks_of_a_request, read_reply
        marks, opens = marks_of_a_request(pkg, tokenizer, turn_inputs)
        if marks is not None:
            parsed = read_reply(tokenizer, out_ids, marks, opens)
            if parsed.reasoning or parsed.content != content:
                content, rc = parsed.content, parsed.reasoning or None
    return {"text": ans["text"], "content": content, "reasoning_content": rc, "prompt_rows": prompt_rows,
            "bound": bound, "note": note, **({"token_ids": out_ids} if out_ids is not None else {})}


def play_vlm_turns(args, turns, executor, pkg, execution_plan, inputs, drain, *,
                   cache_path=None, replan_turn=None, turn_max_tokens_fn, empty_answer_fn) -> int:
    """Play `--turns` through the `vlm` flow (`global.messages`), keeping full history via `play_kept_turn`."""
    from neurobrix.core.runtime import run_timings
    from neurobrix.core.runtime.prompt_length import declared_context_keeps
    from neurobrix.serving.session import session_ceiling
    declared_context_keeps(pkg.defaults, "--turns")
    executor.setup()
    tokenizer = executor.modules.get("tokenizer")
    if tokenizer is None:
        raise SystemExit("ERROR: --turns renders the conversation with the model's tokenizer; the run loaded none")
    ceiling, source = session_ceiling(getattr(execution_plan, "kv_cache_plan", None))
    max_tokens = turn_max_tokens_fn(args, pkg.defaults, ceiling)
    cache_dir = cache_path or getattr(pkg, "cache_path", None)
    mode = inputs.get("global.mode") or getattr(args, "mode", None)
    vlm_cfg = (pkg.topology.get("flow") or {}).get("vlm") or {}
    drop_keys = {"global.prompt", "global.chat_mode", "global.image", "global.audio_path", "global.system", MESSAGES}
    if isinstance(vlm_cfg, dict) and vlm_cfg.get("image_variable"):
        drop_keys.add(vlm_cfg["image_variable"])
    turn_base = {k: v for k, v in inputs.items() if k not in drop_keys}
    history = [{"role": "system", "content": args.system}] if getattr(args, "system", None) else []
    out_path = validate_turns_output(args, pkg.manifest.get("family", ""), mode)
    first_msg = _first_turn_message(args, pkg, turns[0], mode, cache_dir)
    print(f"\n[Turns] {len(turns)} turns, one session; ceiling {ceiling} positions ({source})")

    def _run_one(messages: list) -> dict:
        return _execute_vlm_turn(args, executor, pkg, execution_plan, turn_base, cache_dir, tokenizer, mode,
                                 ceiling, source, max_tokens, messages, drain, replan_turn, empty_answer_fn)

    records = []
    for i, message in enumerate(turns, 1):
        drain()
        t0 = time.time()
        try:
            result = play_kept_turn(history, first_msg if i == 1 else user_turn(message), _run_one)
        except Exception as e:
            print(f"\n[ERROR] turn {i} failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
        dt = time.time() - t0
        if result.get("note"):
            print(f"\n[NeuroBrix] {result['note']}")
        gen_n = len(result.get("token_ids") or ())
        print(f"\n[Turn {i}] {result['prompt_rows']} prompt rows, {gen_n} generated tokens; {dt:.2f}s")
        print(run_timings.format_line(run_timings.measured()), flush=True)
        print(f"[User {i}] {message}")
        print(f"[Assistant {i}] {result['content']}", flush=True)
        records.append({"turn": i, "user": message, "assistant": result["content"]})
    if out_path:
        write_turns_output(out_path, records)
    return 0


def turn_replanner(args, container, manifest, family, cache_path, hw_profile, execution_mode, request_input_config_fn, solve_fn):
    """Build a per-turn replanning callback for VLM `--turns` when growing history exceeds planned `max_cache_len`."""
    def _replan(messages: list, prompt_rows: int, bound: int):
        turn_args = SimpleNamespace(**{**vars(args), "messages": messages, "input_image": None, "input_video": None,
                                       "audio": None, "max_tokens": bound})
        ic = request_input_config_fn(turn_args, manifest, family, cache_path)
        plan, _ = solve_fn(container, hw_profile, ic, execution_mode, True, None,
                           ssd_stream_budget_mb=int(getattr(args, "ssd_stream_budget_mb", 0) or 0))
        return plan
    return _replan


def switch_yarn_for_turn(executor, defaults: dict, prompt_len: int, args, kv_session) -> Optional[int]:
    from neurobrix.core.runtime.long_context import parse_long_context, resolve_yarn_turn
    if parse_long_context(defaults) is None:
        return None
    y_plan, active_window = resolve_yarn_turn(
        defaults, prompt_len, getattr(args, "max_tokens", None),
        rope_factor=getattr(args, "rope_factor", None), max_context=getattr(args, "max_context", None))
    setter = getattr(executor, "set_yarn_plan", None)
    if setter is not None and setter(y_plan):
        kv_session.forget()
        print(f"\n[NeuroBrix] long context switched (YaRN factor={getattr(y_plan, 'factor', None)}); re-prefilling conversation")
    return active_window


def turn_max_tokens(args, defaults: dict, ceiling: int) -> int:
    from neurobrix.core.runtime_values import resolve as _resolve_runtime
    raw = getattr(args, "max_tokens", None)
    if raw is None and "max_tokens" in (defaults or {}) and defaults["max_tokens"] is None:
        return int(ceiling)
    return int(_resolve_runtime("max_tokens", container=defaults, extra=[("the request", raw)],
                                why="It bounds each turn's generation."))


_DAEMON_CHAT_KEYS = (
    "max_tokens", "temperature", "repetition_penalty", "presence_penalty",
    "top_k", "top_p", "min_p", "seed", "enable_thinking", "rope_factor",
    "chat_template_kwargs", "system", "set", "accept_slow",
)


from neurobrix.serving.request_plan import parse_set_overrides  # noqa: F401


def resolve_warm_messages(raw):
    """Load `--messages` (JSON file path or list) and resolve local media paths to absolute paths."""
    if isinstance(raw, (str, Path)):
        raw = json.loads(Path(raw).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return raw
    resolved = []
    for turn in raw:
        if not isinstance(turn, dict) or not isinstance(turn.get("content"), list):
            resolved.append(turn)
            continue
        parts = [
            {**part, "path": str(Path(part["path"]).expanduser().resolve())}
            if (isinstance(part, dict) and part.get("type") in ("image", "video", "audio")
                and isinstance(part.get("path"), (str, Path)) and part["path"])
            else part
            for part in turn["content"]
        ]
        resolved.append({**turn, "content": parts})
    return resolved


def validate_turns_output(args, family: str, mode: Optional[str]) -> Optional[str]:
    """Validate and resolve `--output` for `--turns` before turn 1 runs (allows `.json` or the family's text ext)."""
    out = getattr(args, "output", None)
    if not out:
        return None
    if Path(out).suffix.lower() == ".json":
        return str(out)
    from neurobrix.core.runtime.output_dispatch import resolve_output_path
    return resolve_output_path(out, args.model, family, mode)


def write_turns_output(out_path: str, records: list) -> None:
    """Write completed `--turns` transcript to `out_path` (JSON list for `.json`, else `[User i]/[Assistant i]` text)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        body = "\n\n".join(f"[User {r['turn']}] {r['user']}\n[Assistant {r['turn']}] {r['assistant']}" for r in records)
        p.write_text(body + "\n", encoding="utf-8")
    print(f"SAVED: {out_path}")


def _build_warm_chat_session(client, args, family: str, mode: Optional[str], kwargs: dict):
    from neurobrix.cli.commands.chat import DaemonsChat, KeptChat, chat_with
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

    chat_session = chat_with(client, family, dict(chat_gen_kwargs))
    if chat_session is None:
        raise RuntimeError(f"ZERO FALLBACK: --turns is not supported for family {family!r}")
    if isinstance(chat_session, DaemonsChat):
        chat_session.new()
    elif isinstance(chat_session, KeptChat):
        kept_kw = {k: v for k, v in kwargs.items()
                   if k not in ("image_path", "input_video", "audio_path", "system", "messages")}
        if "chat_template_kwargs" in chat_gen_kwargs:
            kept_kw["chat_template_kwargs"] = dict(chat_gen_kwargs["chat_template_kwargs"])
        if mode is not None and "mode" not in kept_kw:
            kept_kw["mode"] = mode
        chat_session.configure(kept_kw, system=getattr(args, "system", None), media=cli_media_parts(args))
    return chat_session


def run_warm_turns(client, args, turns: list, family: str, mode: Optional[str], kwargs: dict, empty_answer_fn) -> None:
    """Play `--turns` through the serving daemon (`DaemonsChat` for LLM, `KeptChat` for VLM/multimodal/audio_llm)."""
    import logging
    log = logging.getLogger(__name__)
    out_path = validate_turns_output(args, family, mode)
    chat_session = _build_warm_chat_session(client, args, family, mode, kwargs)
    print(f"\n[Turns] {len(turns)} turns, one session")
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
        refused = empty_answer_fn(text, result.get("tokens", 0))
        if refused:
            log.error(f"Error: turn {i}: {refused}; nothing written")
            client.close()
            sys.exit(1)
        if result.get("note"):
            print(f"\n[NeuroBrix] {result['note']}")
        print(f"\n[Turn {i}] {dt:.2f}s")
        compaction = result.get("compaction")
        if result.get("summarized") and compaction:
            print(f"[Turn {i}] {compaction['compacted_messages']} earlier messages compacted into the model's own summary")
        print(f"[User {i}] {message}")
        print(f"[Assistant {i}] {text}", flush=True)
        records.append({"turn": i, "user": message, "assistant": text})
    if out_path:
        write_turns_output(out_path, records)


def _default_flow_decode_bound(cache_dir: Path, decode_bound_fn) -> Optional[int]:
    """Decode bound of the container default flow (topology.json + runtime/defaults.json + prompt_margin_of),
    computed via run.request_decode_bound with no hardcoded flow name or constant."""
    topo_file = cache_dir / "topology.json"
    defaults_file = cache_dir / "runtime" / "defaults.json"
    if not topo_file.is_file() or not defaults_file.is_file():
        return None
    topology = json.loads(topo_file.read_text(encoding="utf-8"))
    defaults = json.loads(defaults_file.read_text(encoding="utf-8"))
    from neurobrix.core.state.price import prompt_margin_of
    margin = prompt_margin_of(SimpleNamespace(topology=topology, cache_path=cache_dir), defaults)
    default_args = SimpleNamespace(max_tokens=None, prompt=None, system=None, audio=None, messages=None, mode=None)
    default_flow = SimpleNamespace(flow=topology.get("flow") or {})
    return decode_bound_fn(default_args, defaults, default_flow, None, margin)


def windowless_request_bound(args, has_windowless_fn, input_config_fn, decode_bound_fn=None):
    """Return (bound, request_draws) for a windowless KV container using run.request_input_config and
    run.request_decode_bound (falling back to the container default flow when the request draws nothing)."""
    model_arg = getattr(args, "model", None)
    if getattr(args, "max_context", None) is not None or not has_windowless_fn(model_arg):
        return None, False
    from neurobrix.cli.utils import find_model
    from neurobrix.nbx.cache import ensure_extracted
    target = Path(model_arg)
    if not target.exists():
        target = Path(find_model(model_arg))
    cache_dir = target if target.is_dir() else Path(ensure_extracted(str(target)))
    manifest_file = cache_dir / "manifest.json"
    if not manifest_file.is_file():
        raise RuntimeError(
            f"ZERO FALLBACK: windowless KV container {model_arg!r} has no manifest.json in {cache_dir}; "
            f"pass --max-context <N> explicitly."
        )
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    ic_args = args
    raw_msgs = getattr(args, "messages", None)
    if isinstance(raw_msgs, (str, Path)):
        ic_args = SimpleNamespace(**{**vars(args), "messages": resolve_warm_messages(raw_msgs)})
    input_config = input_config_fn(ic_args, manifest, manifest.get("family"), cache_dir)
    bound = getattr(input_config, "max_tokens", None)
    if bound is not None and int(bound) > 0:
        return int(bound), True
    if decode_bound_fn is None:
        from neurobrix.cli.commands.run import request_decode_bound as decode_bound_fn
    container_bound = _default_flow_decode_bound(cache_dir, decode_bound_fn)
    if container_bound is not None and int(container_bound) > 0:
        return int(container_bound), False
    raise RuntimeError(
        f"ZERO FALLBACK: container {model_arg!r} declares no KV window and no decode bound could be "
        f"derived (request_input_config.max_tokens={bound!r}); pass --max-context <N>."
    )


def windowless_request_max_context(args, has_windowless_fn, input_config_fn, decode_bound_fn=None) -> Optional[int]:
    """Compute the served max_context for a windowless KV container using run.request_input_config."""
    bound, _ = windowless_request_bound(args, has_windowless_fn, input_config_fn, decode_bound_fn)
    return bound


def same_served_model(served_model: Optional[str], asked_model: Optional[str]) -> bool:
    """True when `served_model` and `asked_model` name the same model (exact match or same resolved cache path)."""
    if not served_model or not asked_model:
        return False
    if served_model == asked_model:
        return True
    from neurobrix.cli.utils import find_model
    from neurobrix.core.paths import PathNotConfigured

    def _resolved(m: str) -> Optional[Path]:
        p = Path(m)
        if p.exists():
            return p.resolve()
        try:
            return Path(find_model(m)).resolve()
        except (PathNotConfigured, FileNotFoundError, OSError):
            return None

    r_served, r_asked = _resolved(served_model), _resolved(asked_model)
    return r_served is not None and r_asked is not None and r_served == r_asked
