"""
neurobrix chat - Interactive multi-turn chat with running daemon.

Connects to ServingDaemon via Unix socket. Supports:
    /new     - Start new conversation
    /context - Show token usage
    /status  - Show engine status
    /quit    - Exit chat

Usage:
    neurobrix chat
    neurobrix chat --temperature 0.7
"""

import logging
import sys

log = logging.getLogger(__name__)


def banner(entry: str) -> str:
    """The chat's first line: the served model's one name (its recorded hub name; neurobrix/nbx/names.py) and the
    commands. `entry` is the cache entry the daemon's status names."""
    from neurobrix.core.paths import cache_dir
    from neurobrix.nbx.names import name_of
    return f"{name_of(cache_dir(), entry)} - /new /context /status /quit"


def _ensure_chat_daemon(args) -> None:
    """Ensure a serving daemon is ready for chat, auto-starting or swapping when --model is passed."""
    from neurobrix.serving.client import DaemonClient

    from neurobrix.cli.commands.serve import accel_runtime_kwargs_from
    accel_runtime_kwargs_from(args)
    requested_model = getattr(args, "model", None)
    if requested_model is not None:
        from neurobrix.cli.utils import resolve_model_arg
        from neurobrix.cli.commands.serve import accel_runtime_kwargs_from, ensure_serving, kv_runtime_kwargs_from
        from neurobrix.cli.commands.run import explicit_engine_mode
        try:
            ensure_serving(
                resolve_model_arg(requested_model),
                hardware_id=getattr(args, "hardware", None),
                mode=explicit_engine_mode(args),
                max_context=getattr(args, "max_context", None), rope_factor=getattr(args, "rope_factor", None),
                accept_slow=bool(getattr(args, "accept_slow", False)),
                ssd_stream_budget_mb=int(getattr(args, "ssd_stream_budget_mb", 0) or 0),
                **kv_runtime_kwargs_from(args),
                **accel_runtime_kwargs_from(args),
            )
        except Exception as exc:
            from neurobrix.cli.slow_consent import (EXIT_SLOW_PLAN_CONSENT_REQUIRED, SlowPlanConsentRequired,
                                                    offer_the_cpu_plan)
            # the served engine has no plan that fits the card, another engine has the CPU plan (does not return)
            offer_the_cpu_plan(exc, forced=explicit_engine_mode(args) is not None,
                               accept_slow=bool(getattr(args, "accept_slow", False)), model=requested_model)
            if isinstance(exc, SlowPlanConsentRequired):
                sys.stderr.write(f"Warning: {exc}\nRe-run with --accept-slow to proceed.\n")
                sys.exit(EXIT_SLOW_PLAN_CONSENT_REQUIRED)
            log.error(f"Error: {exc}")
            sys.exit(1)
    elif not DaemonClient.is_running():
        log.error("Error: no daemon is running; pass --model <name> to auto-start one, "
                  "or start one first: neurobrix serve --model <name>")
        sys.exit(1)


def _say_reply(result) -> None:
    """A chat reply as the terminal shows it: the compaction this turn made first (announced, never silent:
    serving/session.py), then the answer."""
    compaction = result.get("compaction")
    if result.get("summarized") and compaction:
        print(f"[Context] {compaction['compacted_messages']} earlier messages compacted into the model's own summary "
              f"to stay within the context")
    if result.get("note"):
        print(f"[Info] {result['note']}")
    text = result.get("text", "")
    print(f"Assistant: {text}" if text else "[No response generated]")


def _chat_gen_kwargs(args) -> dict:
    gen_kwargs = {k: getattr(args, k) for k in ("max_tokens", "temperature", "repetition_penalty", "rope_factor", "presence_penalty")
                  if getattr(args, k, None) is not None}
    ctk = {}
    if getattr(args, "thinking", None) is not None:
        ctk["enable_thinking"] = bool(args.thinking)
    if getattr(args, "clear_thinking", None) is not None:
        ctk["clear_thinking"] = bool(args.clear_thinking)
    if getattr(args, "documents", None):
        import json
        from pathlib import Path
        ctk["documents"] = json.loads(Path(args.documents).read_text(encoding="utf-8"))
    controls = {k: True for k in ("citations", "hallucinations") if getattr(args, k, False)}
    if controls:
        if "documents" not in ctk:
            log.info("--citations / --hallucinations has no effect without --documents")
        else:
            ctk["controls"] = controls
    from neurobrix.core.module.tokenizer.chat_template import check_template_arg_conflicts, parse_template_args
    extra_ctk = parse_template_args(getattr(args, "template_args", None))
    if extra_ctk:
        check_template_arg_conflicts(
            extra_ctk,
            thinking=getattr(args, "thinking", None),
            clear_thinking=getattr(args, "clear_thinking", None),
            documents=getattr(args, "documents", None),
            citations=bool(getattr(args, "citations", False)),
            hallucinations=bool(getattr(args, "hallucinations", False)),
        )
        ctk.update(extra_ctk)
    if ctk:
        gen_kwargs["chat_template_kwargs"] = ctk
    if getattr(args, "accept_slow", False):
        gen_kwargs["accept_slow"] = True          # the request's consent to a slow plan reaches the daemon
    return gen_kwargs


def cmd_chat(args):
    """Interactive chat REPL connected to serving daemon."""
    from neurobrix.serving.client import DaemonClient

    _ensure_chat_daemon(args)

    # Connect
    client = DaemonClient()
    try:
        client.connect()
    except RuntimeError as e:
        log.error(f"Error: cannot connect to the daemon: {(str(e).strip().splitlines() or [''])[0]}")
        sys.exit(1)

    # Get status for display
    try:
        status = client.status()
    except RuntimeError as e:
        log.error(f"Error: the daemon gave no status: {(str(e).strip().splitlines() or [''])[0]}")
        client.close()
        sys.exit(1)

    model_name = status.get("model", "unknown")
    family = status.get("family", "unknown")

    if family != "llm":
        log.error(f"Error: the daemon serves a '{family}' model, not an 'llm'; use neurobrix run for it")
        client.close()
        sys.exit(1)

    gen_kwargs = _chat_gen_kwargs(args)

    print(banner(model_name))

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                print()          # ends the prompt's line
                break

            if not user_input:
                continue

            # Slash commands
            if user_input.startswith("/"):
                cmd = user_input.lower().split()[0]

                if cmd in ("/quit", "/exit", "/q"):
                    break

                elif cmd == "/new":
                    client.new_chat()
                    print("[New conversation started]")
                    continue

                elif cmd == "/context":
                    try:
                        st = client.status()
                        ctx = st.get("context", {})
                        if ctx:
                            turns = ctx.get("turns", 0)
                            tokens = ctx.get("tokens", 0)
                            max_ctx = ctx.get("max_context", 0)
                            usage = ctx.get("usage_pct", 0)
                            cached = ctx.get("cached_tokens", 0)
                            print(f"[Context] {turns} messages, {tokens} tokens, "
                                  f"{usage}% of {max_ctx} max, {cached} held in the KV cache")
                        else:
                            print("[Context] No active conversation")
                    except RuntimeError as e:
                        log.error(f"Error: {(str(e).strip().splitlines() or [''])[0]}")
                    continue

                elif cmd == "/status":
                    try:
                        st = client.status()
                        print(f"[Status] Model: {st.get('name')}")
                        print(f"[Status] Family: {st.get('family')}")
                        print(f"[Status] Mode: {st.get('mode')}")
                        print(f"[Status] VRAM: {st.get('vram_used_gb', '?')} GB")
                    except RuntimeError as e:
                        log.error(f"Error: {(str(e).strip().splitlines() or [''])[0]}")
                    continue

                else:
                    print(f"[Unknown command: {cmd}]")
                    print("Commands: /new /context /status /quit")
                    continue

            # Send chat message
            try:
                _say_reply(client.chat(user_input, **gen_kwargs))
            except RuntimeError as e:
                log.error(f"Error: {(str(e).strip().splitlines() or [''])[0]}")

    except KeyboardInterrupt:
        print()

    finally:
        client.close()
        log.debug("[Chat] Disconnected")
