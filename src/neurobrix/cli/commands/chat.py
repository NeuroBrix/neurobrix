"""
neurobrix chat - Interactive multi-turn chat with running daemon.

Connects to ServingDaemon via Unix socket. Supports:
    /new     - Start new conversation
    /context - Show token usage
    /status  - Show engine status
    /image, /video, /audio <file> - Add a file to the next message (a model that sees or hears)
    /quit    - Exit chat

Usage:
    neurobrix chat
    neurobrix chat --temperature 0.7
"""

import logging
import sys
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


COMMANDS = "/new /context /status /quit"


def banner(entry: str, commands: str = COMMANDS) -> str:
    """The chat's first line: the served model's one name (its recorded hub name; neurobrix/nbx/names.py) and the
    `commands`. `entry` is the cache entry the daemon's status names."""
    from neurobrix.core.paths import cache_dir
    from neurobrix.nbx.names import name_of
    return f"{name_of(cache_dir(), entry)} - {commands}"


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


class _DaemonsChat:
    """The conversation of a language model: the daemon keeps it, and the cache of what it already read."""
    commands = COMMANDS

    def __init__(self, client, gen_kwargs: dict):
        self._client, self._asked, self.new = client, gen_kwargs, client.new_chat

    def add(self, sense: str, path: str) -> str:
        return f"this model reads no {sense}: the file is ignored"

    def context(self) -> str:
        ctx = self._client.status().get("context") or {}
        if not ctx:
            return "No active conversation"
        return (f"{ctx.get('turns', 0)} messages, {ctx.get('tokens', 0)} tokens, {ctx.get('usage_pct', 0)}% of "
                f"{ctx.get('max_context', 0)} max, {ctx.get('cached_tokens', 0)} held in the KV cache")

    def say(self, text: str) -> dict:
        return self._client.chat(text, **self._asked)


class _KeptChat:
    """The conversation of a model that sees or hears: kept here, images, videos and sounds where they were said, and read
    whole at each turn."""
    commands = f"/image /video /audio {COMMANDS}"

    def __init__(self, client, gen_kwargs: dict, mode: Optional[str] = None):
        self._client, self._turns, self._media = client, [], []
        thinks = dict(gen_kwargs.pop("chat_template_kwargs", None) or {})
        told = {"enable_thinking": thinks.pop("enable_thinking")} if "enable_thinking" in thinks else {}
        self._asked = {**gen_kwargs, **told, **({"chat_template_kwargs": thinks} if thinks else {}), **({"mode": mode} if mode else {})}

    def new(self) -> None:
        self._turns, self._media = [], []

    def add(self, sense: str, path: str) -> str:
        file = Path(path).expanduser().resolve()
        if not path or not file.is_file():
            return f"/{sense} needs a file: {path or 'none given'} is not one"
        self._media.append({"type": sense, "path": str(file)})
        return f"{file.name} goes with your next message"

    def context(self) -> str:
        held = sum(len(turn["content"]) - 1 for turn in self._turns if isinstance(turn["content"], list))
        return f"{len(self._turns)} messages, {held} images, videos or sounds among them" if self._turns else "No active conversation"

    def say(self, text: str) -> dict:
        """The answer to `text`, said of the files added since the last one; a turn the daemon refuses is not kept."""
        said = {"role": "user", "content": [*self._media, {"type": "text", "text": text}] if self._media else text}
        result = self._client.generate("", messages=[*self._turns, said], **self._asked)
        answer = {"role": "assistant", "content": result.get("content", result.get("text", ""))}
        if result.get("reasoning_content"):
            answer["reasoning_content"] = result["reasoning_content"]
        self._turns += [said, answer]
        self._media = []
        return result


def _chat_with(client, family: str, gen_kwargs: dict):
    """The conversation the served `family` holds, None for one that answers no text."""
    from neurobrix.core.config import get_family_config
    modes = get_family_config(family).get("modes") or {}
    supported, strict = modes.get("supported") or [], bool(modes.get("multimodal_strict"))
    if "agent" in supported:
        return _DaemonsChat(client, gen_kwargs)
    if "chat" in supported or (strict and "text" in supported):
        return _KeptChat(client, gen_kwargs, None if "chat" in supported else "text")
    return None


def _obeys(line: str, client, chat) -> bool:
    """Run the command `line`; False when it ends the chat."""
    name, _, rest = line.partition(" ")
    name = name.lower()
    if name in ("/quit", "/exit", "/q"):
        return False
    try:
        if name == "/new":
            chat.new()
            print("[New conversation started]")
        elif name in ("/image", "/video", "/audio"):
            print(f"[{chat.add(name[1:], rest.strip())}]")
        elif name == "/context":
            print(f"[Context] {chat.context()}")
        elif name == "/status":
            st = client.status()
            for said, key in (("Model", "name"), ("Family", "family"), ("Mode", "mode")):
                print(f"[Status] {said}: {st.get(key)}")
            print(f"[Status] VRAM: {st.get('vram_used_gb', '?')} GB")
        else:
            print(f"[Unknown command: {name}]\nCommands: {chat.commands}")
    except RuntimeError as e:
        log.error(f"Error: {_first_line(e)}")
    return True


def _first_line(error: Exception) -> str:
    return (str(error).strip().splitlines() or [""])[0]


def _connected():
    """(the client, the daemon's status), or the exit that says why there is none."""
    from neurobrix.serving.client import DaemonClient
    client = DaemonClient()
    try:
        client.connect()
    except RuntimeError as e:
        log.error(f"Error: cannot connect to the daemon: {_first_line(e)}")
        sys.exit(1)
    try:
        return client, client.status()
    except RuntimeError as e:
        log.error(f"Error: the daemon gave no status: {_first_line(e)}")
        client.close()
        sys.exit(1)


def cmd_chat(args):
    """Interactive chat REPL connected to serving daemon."""
    _ensure_chat_daemon(args)
    client, status = _connected()
    family = status.get("family", "unknown")
    chat = _chat_with(client, family, _chat_gen_kwargs(args))
    if chat is None:
        log.error(f"Error: the daemon serves a '{family}' model, which answers no text; use neurobrix run for it")
        client.close()
        sys.exit(1)
    print(banner(status.get("model", "unknown"), chat.commands))
    try:
        while True:
            try:
                line = input("You: ").strip()
            except EOFError:
                print()          # ends the prompt's line
                break
            if line.startswith("/"):
                if not _obeys(line, client, chat):
                    break
            elif line:
                try:
                    _say_reply(chat.say(line))
                except RuntimeError as e:
                    log.error(f"Error: {_first_line(e)}")
    except KeyboardInterrupt:
        print()
    finally:
        client.close()
        log.debug("[Chat] Disconnected")
