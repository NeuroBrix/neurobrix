"""The environment a chat template is rendered in: the one its vendor's reference renders it in.

Contract. `environment()` gives a jinja2 environment configured as transformers configures its own
(src/transformers/utils/chat_template_utils.py):
- sandboxed and immutable (a template is data carried by a container: attribute access to Python's objects and
  in-place mutation of what it is given are refused with jinja2's SecurityError);
- `trim_blocks` and `lstrip_blocks`; the `loopcontrols` extension (`{% break %}`, `{% continue %}`); the
  `{% generation %}...{% endgeneration %}` tag (it marks an assistant span for training masks: a render gives its body
  unchanged);
- the reference's `tojson` (json.dumps, `ensure_ascii` False by default, never HTML-escaped, and the reference's
  arguments `ensure_ascii`, `indent`, `separators`, `sort_keys`);
- the two globals a template may call, `raise_exception` (the template's own refusal, a TemplateError) and
  `strftime_now`.
It refuses by name when jinja2 is not installed. It renders nothing itself; the tokenizer renders through it.
"""
from __future__ import annotations

import json
from datetime import datetime
from functools import lru_cache, partial

# The reference's filter: json.dumps with ensure_ascii False unless the template asks; keys in their given order
_tojson = partial(json.dumps, ensure_ascii=False)


def environment():
    try:
        from jinja2 import exceptions, ext, nodes, sandbox
    except ImportError as e:
        raise RuntimeError(f"ZERO FALLBACK: jinja2 required for chat template.\nInstall with: pip install jinja2 ({e})") from e

    class Generation(ext.Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

        def _body(self, caller):
            return caller()

    def raise_exception(message):
        raise exceptions.TemplateError(message)

    env = sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, ext.loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals.update(raise_exception=raise_exception, strftime_now=lambda fmt: datetime.now().strftime(fmt))
    return env


# Standard variables supplied by apply_chat_template / tokenizer and Jinja2 built-ins.
_BUILTIN_TEMPLATE_VARS = frozenset({
    "messages", "tools", "documents",
    "add_generation_prompt", "continue_final_message",
    "bos_token", "eos_token", "pad_token", "unk_token",
    "sep_token", "cls_token", "mask_token",
    "strftime_now", "raise_exception",
    "namespace", "loop", "range", "dict", "cycler", "joiner", "lipsum",
    "true", "false", "none",
    "tokenize", "return_dict", "return_tensors",
})
BUILTIN_TEMPLATE_VARS = _BUILTIN_TEMPLATE_VARS


@lru_cache(maxsize=64)
def _declared_kwargs_cached(template_text: str) -> tuple[str, ...]:
    """The extra keys the template references; raises when the template cannot be analysed (jinja2 absent, a parse
    error): an exception is never cached, so a broken template is reported at every ask."""
    from jinja2 import meta
    env = environment()
    undeclared = meta.find_undeclared_variables(env.parse(template_text))
    excluded = _BUILTIN_TEMPLATE_VARS | set(env.globals)
    return tuple(sorted(name for name in undeclared - excluded if isinstance(name, str) and name))


def _analysis_errors() -> tuple:
    """What analysing a template can raise: jinja2 absent (ImportError), the environment refusing (RuntimeError), and
    jinja2's own TemplateError (a parse error) when jinja2 is installed."""
    try:
        from jinja2 import exceptions
    except ImportError:
        return (ImportError, RuntimeError)
    return (ImportError, RuntimeError, exceptions.TemplateError)


class TemplateNotAnalysable(RuntimeError):
    """The chat template could not be parsed or analysed, so which keys it declares is unknown."""


def declared_kwargs(template_text: str | None, *, strict: bool = False) -> list[str]:
    """Return the sorted extra `chat_template_kwargs` keys referenced by a chat template.

    A template that cannot be analysed declares no key it can be proven to take. `strict=False` (model discovery,
    GET /v1/models) answers [] so the model stays listed; `strict=True` (validating a request that names keys) raises
    TemplateNotAnalysable, so the failure is not reported as a client's undeclared key."""
    if not isinstance(template_text, str) or not template_text.strip():
        return []
    try:
        return list(_declared_kwargs_cached(template_text))
    except _analysis_errors() as exc:
        if strict:
            raise TemplateNotAnalysable(f"{type(exc).__name__}: {exc}") from exc
        return []


def validate_thinking_toggle(
    thinking: bool | None,
    template_text: str | None,
    defaults: dict | None = None,
) -> dict[str, bool]:
    """Validate an explicit `--thinking` / `--no-thinking` toggle against the container's chat template.

    Returns `{}` when `thinking is None`, `{"enable_thinking": bool(thinking)}` when the container's chat_template
    (or `defaults.chat_template_options`) declares `enable_thinking`, and raises `RuntimeError` (ZERO FALLBACK)
    otherwise so the flag is never silently ignored.
    """
    if thinking is None:
        return {}
    opts = (defaults or {}).get("chat_template_options") if isinstance(defaults, dict) else None
    declared = set(declared_kwargs(template_text, strict=True))
    if isinstance(opts, dict):
        declared.update(str(k) for k in opts)
    if "enable_thinking" not in declared:
        raise RuntimeError(
            "ZERO FALLBACK: --thinking / --no-thinking is not supported by this container "
            "(its chat_template does not declare 'enable_thinking'). Remove the flag."
        )
    return {"enable_thinking": bool(thinking)}


def tokenizer_chat_template_text(tokenizer) -> str | None:
    """Extract the raw chat_template Jinja2 text from a NeuroBrix tokenizer wrapper."""
    if tokenizer is None:
        return None
    fn = getattr(tokenizer, "chat_template_text", None)
    if callable(fn):
        txt = fn()
        if isinstance(txt, str) and txt:
            return txt
    return None


def vlm_thinking_template_kwargs(ctx, tokenizer) -> dict[str, bool]:
    """Shared pure-Python helper for both PyTorch and Triton VLM flows to validate/resolve enable_thinking."""
    enable_thinking = ctx.variable_resolver.get("global.enable_thinking", default=None)
    if enable_thinking is None:
        return {}
    return validate_thinking_toggle(
        enable_thinking,
        tokenizer_chat_template_text(tokenizer),
        defaults=getattr(ctx.pkg, "defaults", None),
    )


def request_turns(content, system: str | None = None) -> list:
    """The messages of a request that is one turn: the user's `content` (a text, or its parts), after the text the
    request gives as `system`."""
    head = [{"role": "system", "content": str(system)}] if system else []
    return [*head, {"role": "user", "content": content}]


def with_its_json_rewritten(message: dict) -> dict:
    """`message` as a creator that rewrites the JSON of its tools reads it (contract 2.3 `normalizes_tool_json`): the
    arguments of a call and the result of a tool that read as JSON are written again, an empty text is an empty object, any
    other text stays. The texts of a result are one text first, a blank line between them."""
    import json

    def rewritten(text):
        if not isinstance(text, str):
            return json.dumps(text, ensure_ascii=False)
        if not text:
            return "{}"
        try:
            return json.dumps(json.loads(text), ensure_ascii=False)
        except json.JSONDecodeError:
            return text
    out = dict(message)
    if message.get("tool_calls"):
        out["tool_calls"] = [{**call, "function": {**call["function"], "arguments": rewritten(call["function"]["arguments"])}}
                             for call in message["tool_calls"]]
    if message.get("role") == "tool":
        said = message["content"]
        if isinstance(said, list) and all(part["type"] == "text" for part in said):
            said = "\n\n".join(part["text"] for part in said if part["text"])
        if not isinstance(said, list):            # an image or a sound among the parts is the template's to place
            out["content"] = rewritten(said)
    return out


def refuse_an_unplaced_system(system: str | None, why: str) -> None:
    """A system text that would reach no place of the prompt is refused, never left out without a word."""
    if system:
        raise RuntimeError(f"ZERO FALLBACK: this request gives a system text (--system) and {why}: the model would "
                           f"never read it. Remove the option.")


def refuse_unplaced_tools(tools: list | None, why: str) -> None:
    """Tools that would reach no place of the prompt are refused, never dropped in silence."""
    if tools:
        raise RuntimeError(
            f"ZERO FALLBACK: this request declares tools and {why}: the model would never read them."
        )


def _template_of(cache_path) -> tuple:
    """(the container's tokenizer_config.json, its chat template or None, where it stands)."""
    from pathlib import Path as _Path
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.module.tokenizer.contract import read_tokenizer_config
    tok_dir = _Path(cache_path) / "modules" / "tokenizer"
    where = f"{tok_dir / 'tokenizer_config.json'}"
    config = read_tokenizer_config(tok_dir)
    return config, read_fact(config, "chat_template", kind=str, nullable=True, where=where), where


def has_a_chat_template(cache_path) -> bool:
    """Whether the container's creator gives a way to write a conversation."""
    return _template_of(cache_path)[1] is not None


def writes_a_system_text(cache_path) -> bool:
    """Whether the creator's chat template writes the text of a system turn in the prompt: played on one. A template that
    refuses the turn, or that leaves its text out (Phi-4-reasoning writes a text of its own), does not."""
    config, template, where = _template_of(cache_path)
    if template is None:
        return False
    from jinja2 import exceptions
    from neurobrix.core.module.tokenizer.contract import tokenizer_facts
    facts, text = tokenizer_facts(config, where), "nbx-system-0f3b"
    specials = {k: v for k, v in (("bos_token", facts.bos_token), ("eos_token", facts.eos_token)) if v is not None}
    try:
        return text in environment().from_string(template).render(messages=request_turns("u", text),
                                                                  add_generation_prompt=True, **specials)
    except exceptions.TemplateError:
        return False


def declares_thinking(cache_path, defaults: dict | None = None) -> bool:
    """Whether the model's conversation reads `enable_thinking`: its chat template declares it
    (`modules/tokenizer/tokenizer_config.json` `chat_template`, contract 2.3, null for a model that is no chat model)
    or its `runtime/defaults.json` `chat_template_options` gives it. A tokenizer file that is absent is refused."""
    if "enable_thinking" in ((defaults or {}).get("chat_template_options") or {}):
        return True
    return "enable_thinking" in declared_kwargs(_template_of(cache_path)[1], strict=True)


def template_declares_documents(cache_path) -> bool:
    """Whether the container's embedded chat template reads a `documents` variable."""
    return template_uses_documents(_template_of(cache_path)[1])


def template_declares_kwarg(cache_path, name: str) -> bool:
    """Whether the container's embedded chat template declares `name` as a template parameter."""
    return name in declared_kwargs(_template_of(cache_path)[1], strict=True)


@lru_cache(maxsize=64)
def template_uses_documents(template_text: str | None) -> bool:
    """True when `template_text` reads the `documents` variable (Jinja AST check)."""
    if not template_text or not isinstance(template_text, str):
        return False
    try:
        from jinja2 import meta
        env = environment()
        return "documents" in meta.find_undeclared_variables(env.parse(template_text))
    except _analysis_errors():
        return False


@lru_cache(maxsize=64)
def template_uses_tools(template_text: str | None) -> bool:
    """True when `template_text` reads the `tools` variable (Jinja AST check)."""
    if not template_text or not isinstance(template_text, str):
        return False
    try:
        from jinja2 import meta
        env = environment()
        return "tools" in meta.find_undeclared_variables(env.parse(template_text))
    except _analysis_errors():
        return False


#: Canonical (start_marker, end_marker) per tool-call dialect; read by serving/tool_calls/parsers and place_tools_for_template.
DECLARED_TOOL_MARKERS: dict[str, tuple[str, str | None]] = {
    "json": ("<tool_call>", "</tool_call>"),
    "xml": ("<tool_call>", "</tool_call>"),
    "glm": ("<tool_call>", "</tool_call>"),
    "json_list": ("<|tool_call|>", None),
    "braces": ("<|tool_call>", "<tool_call|>"),
    "mistral_args": ("[TOOL_CALLS]", None),
    "mistral_list": ("[TOOL_CALLS]", None),
}


def container_chat_template_kwargs(tokenizer) -> dict:
    """Default `chat_template_kwargs` declared in the container's tokenizer_config.json (empty dict when absent/null)."""
    tok_facts = getattr(tokenizer, "_facts", None) or getattr(tokenizer, "facts", None)
    if tok_facts is None or "chat_template_kwargs" not in tok_facts.config:
        return {}
    from neurobrix.core.config.container_contract import read_fact
    val = read_fact(tok_facts.config, "chat_template_kwargs", where=tok_facts.where, kind=dict, nullable=True)
    return dict(val) if val else {}


def place_tools_for_template(
    turns: list[dict],
    tpl_kwargs: dict,
    tools: list | None,
    tpl_text: str | None,
    family: str | None = None,
) -> list[dict]:
    """Route declared `tools` into `tpl_kwargs['tools']` when `tpl_text` reads `tools`, else into the system turn
    via the family's `tools.declared_format` (mirroring `Engine._rendered`), else refuse (ZERO FALLBACK)."""
    if not tools:
        return turns
    if tpl_text is None or template_uses_tools(tpl_text):
        tpl_kwargs["tools"] = tools
        return turns
    declared = None
    if family:
        from neurobrix.core.config import get_family_config
        declared = (get_family_config(family).get("tools") or {}).get("declared_format")
    if declared and declared.get("dialect") in DECLARED_TOOL_MARKERS and isinstance(declared.get("system"), str):
        import json as _json
        import re as _re
        open_m, close_m = DECLARED_TOOL_MARKERS[declared["dialect"]]
        reply = declared.get("reply") or {}
        vals = {
            "open": open_m,
            "close": close_m or "",
            "tools": "\n".join(_json.dumps(t, ensure_ascii=False) for t in tools),
            "reply": reply.get("name", ""),
            "reply_argument": reply.get("argument", ""),
        }
        text = _re.sub(r"\{(\w+)\}", lambda m: vals.get(m.group(1), m.group(0)), declared["system"])
        if turns and turns[0].get("role") == "system":
            head, content = turns[0], turns[0].get("content")
            merged = f"{content}\n\n{text}" if isinstance(content, str) else [*(content or []), {"type": "text", "text": text}]
            return [{**head, "content": merged}, *turns[1:]]
        return [{"role": "system", "content": text}, *turns]
    refuse_unplaced_tools(tools, "its chat template does not read tools and its family declares no tool format")
    return turns


@lru_cache(maxsize=64)
def template_document_keys(template_text: str | None) -> tuple[str, ...]:
    """Keys each entry of `documents` is subscripted or accessed with inside `for <var> in documents`
    (e.g. `document['text']` -> `('text',)`). Used to refuse incomplete documents by name."""
    if not template_text or not isinstance(template_text, str):
        return ()
    try:
        from jinja2 import nodes
        env = environment()
        tree = env.parse(template_text)
    except _analysis_errors():
        return ()
    keys: set[str] = set()
    for loop in tree.find_all(nodes.For):
        if not (isinstance(loop.iter, nodes.Name) and loop.iter.name == "documents"):
            continue
        if not isinstance(loop.target, nodes.Name):
            continue
        var = loop.target.name
        for node in loop.find_all(nodes.Getitem):
            if (isinstance(node.node, nodes.Name) and node.node.name == var
                    and isinstance(node.arg, nodes.Const) and isinstance(node.arg.value, str)):
                keys.add(node.arg.value)
        for node in loop.find_all(nodes.Getattr):
            if (isinstance(node.node, nodes.Name) and node.node.name == var
                    and isinstance(node.attr, str) and node.attr not in ("get", "keys", "values", "items")):
                keys.add(node.attr)
    return tuple(sorted(keys))


def validate_documents(documents, template_text: str | None) -> tuple[list | None, str | None]:
    """Validate `documents` against `template_text`. Returns `(docs, note)`:
    - raises ValueError if `documents` is not a list of dicts or misses a key read by the template;
    - returns `(None, note)` when the template does not read `documents` (ignored with client-visible note)."""
    if documents is None:
        return None, None
    if not isinstance(documents, list) or not all(isinstance(d, dict) for d in documents):
        raise ValueError("`documents` must be a list of JSON objects")
    if not template_uses_documents(template_text):
        return None, "documents is not read by this model's chat template: ignored"
    required_keys = template_document_keys(template_text)
    for i, doc in enumerate(documents):
        for key in required_keys:
            if key not in doc or doc[key] is None:
                raise ValueError(f"documents[{i}] is missing required key '{key}' read by this model's chat template")
    return documents, None


def controls_without_documents_note(controls, documents) -> str | None:
    """Informational note when `controls` asks for citations/hallucinations without `documents`."""
    if documents or not isinstance(controls, dict):
        return None
    asked = [k for k in ("citations", "hallucinations") if controls.get(k)]
    if not asked:
        return None
    return f"controls ({', '.join(asked)}) have no effect without documents"


def apply_document_kwargs(tpl_kwargs: dict, documents, controls, template: str | None) -> list:
    """Validate `documents` and `controls` against `template` and attach them to `tpl_kwargs`; return info notes."""
    notes = []
    if documents is not None:
        docs, doc_note = validate_documents(documents, template)
        if docs is not None:
            tpl_kwargs["documents"] = docs
        if doc_note:
            notes.append(doc_note)
    if controls is not None:
        if ctrl_note := controls_without_documents_note(controls, tpl_kwargs.get("documents")):
            notes.append(ctrl_note)
        elif "controls" not in (declared_kwargs(template) if template else frozenset()):
            notes.append("controls is not read by this model's chat template: ignored")
        else:
            tpl_kwargs["controls"] = controls
    return notes


def validate_session_template_kwargs(ctk: dict, template: str | None) -> tuple:
    """Validate `chat_template_kwargs` passed to `InferenceEngine.chat()` (documents, controls, declared kwargs)."""
    out: dict = {}
    notes = apply_document_kwargs(out, ctk.get("documents"), ctk.get("controls"), template)
    allowed = declared_kwargs(template) if template else frozenset()
    for key, val in ctk.items():
        if key in ("documents", "controls") or val is None:
            continue
        if key not in allowed:
            notes.append(f"chat template does not declare '{key}'; ignored")
            continue
        out[key] = val
    return out, notes


def parse_template_args(pairs) -> dict:
    """Parse repeatable `--template-arg KEY=VALUE` CLI pairs: JSON first, raw string fallback."""
    if not pairs:
        return {}
    out: dict = {}
    for item in pairs:
        if not isinstance(item, str) or "=" not in item:
            raise ValueError(f"--template-arg expects KEY=VALUE, got {item!r}")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--template-arg key must be non-empty, got {item!r}")
        if key in out:
            raise ValueError(f"--template-arg specifies '{key}' more than once")
        try:
            val = json.loads(raw_val)
        except ValueError:
            val = raw_val
        out[key] = val
    return out


#: The options of the command that set one variable of the chat template: (the argument, the variable, how it is written).
_OPTIONS_OF_A_VARIABLE = (
    ("thinking", "enable_thinking", "--thinking / --no-thinking"),
    ("clear_thinking", "clear_thinking", "--clear-thinking / --no-clear-thinking"),
    ("reasoning_effort", "reasoning_effort", "--reasoning-effort"),
    ("documents", "documents", "--documents"),
    ("citations", "controls", "--citations / --hallucinations"),
    ("hallucinations", "controls", "--citations / --hallucinations"),
)


def template_args_of(args) -> dict:
    """The variables a command sets itself: its `--template-arg`, and `--reasoning-effort`. A variable that another option
    of the same command sets is refused by both names."""
    given = parse_template_args(getattr(args, "template_args", None))
    for name, variable, written in _OPTIONS_OF_A_VARIABLE:
        value = getattr(args, name, None)
        if variable in given and value is not None and not (variable == "controls" and not value):
            raise ValueError(f"Conflict: {written} and --template-arg {variable}=... both set '{variable}'.")
    effort = getattr(args, "reasoning_effort", None)
    return given if effort is None else {**given, "reasoning_effort": effort}


def resolve_template_kwargs(
    asked: dict | None,
    template_text: str | None,
    *,
    defaults: dict | None = None,
) -> tuple[dict, list[str]]:
    """Filter `asked` against variables declared by `template_text` (and `defaults.chat_template_options`).

    Reserved built-ins (except `documents` when referenced by the template) raise ValueError.
    Variables not read by this model's chat template are ignored with an info note.
    """
    if not asked:
        return {}, []
    declared = set(declared_kwargs(template_text, strict=True))
    opts = (defaults or {}).get("chat_template_options") if isinstance(defaults, dict) else None
    if isinstance(opts, dict):
        declared.update(str(k) for k in opts)
    if template_uses_documents(template_text):
        declared.add("documents")
    reserved = _BUILTIN_TEMPLATE_VARS - {"documents"}
    cleaned: dict = {}
    notes: list[str] = []
    for k, v in asked.items():
        if not isinstance(k, str) or not k:
            raise ValueError("chat_template_kwargs keys must be non-empty strings")
        if k in reserved:
            raise ValueError(f"chat_template_kwargs cannot override reserved template parameter '{k}'")
        if k not in declared:
            notes.append(f"chat_template_kwargs '{k}' is not read by this model's chat template: ignored")
            continue
        cleaned[k] = v
    return cleaned, notes


def has_chat_template(cache_path) -> bool:
    """Return True when the container declares a non-empty `chat_template`."""
    try:
        return bool(_template_of(cache_path)[1])
    except Exception:
        return False
