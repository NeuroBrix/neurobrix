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
    from neurobrix.cli.commands.run import _validate_turns_output, _write_turns_output
    out_path = _validate_turns_output(args, pkg.manifest.get("family", ""), mode)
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
        _write_turns_output(out_path, records)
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
