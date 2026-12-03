"""Tests for exposing declared `chat_template_kwargs` keys per model in `/v1/models`."""
from __future__ import annotations

from neurobrix.core.module.tokenizer.chat_template import declared_kwargs
from neurobrix.serving.openai_api import routes


_QWEN3_LIKE_TEMPLATE = """\
{{- bos_token }}
{%- if tools %}
{{- "<tools>" }}{{- tools | tojson }}{{- "</tools>" }}
{%- endif %}
{%- for message in messages %}
{{- message.role }}: {{ message.content }}
{%- if loop.last and message.role == "assistant" %}
{%- generation %}{{ message.content }}{% endgeneration %}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- "<assistant>" }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- "<think>\\n\\n</think>\\n\\n" }}
{%- endif %}
{%- endif %}
"""

_MULTI_KWARGS_TEMPLATE = """\
{%- if reasoning_effort is defined %}[effort={{ reasoning_effort }}]{% endif -%}
{%- if enable_thinking is defined and enable_thinking %}<think>{% endif -%}
{%- for m in messages %}{{ m.content }}{% endfor -%}
{%- if add_generation_prompt %}<assistant>{% endif -%}
"""

_PLAIN_TEMPLATE = """\
{{- bos_token }}
{%- set ns = namespace(has_sys=false) %}
{%- for m in messages %}
{{- m.role }}: {{ m.content }}{{ eos_token }}
{%- endfor %}
{%- if add_generation_prompt %}<assistant>{% endif %}
"""

_MALFORMED_TEMPLATE = "{% if enable_thinking %} unclosed block {{ messages"


def _fake_door(template_text):
    class _Engine:
        family = "llm"
        _warm_serving = True

        def chat_template_text(self):
            return template_text

    class _Daemon:
        def __init__(self):
            self._engine = _Engine()

        def served_name(self):
            return "demo/model"

    class _Door:
        started = 1700000000

        def __init__(self):
            self.daemon = _Daemon()

    return _Door()


def test_declared_kwargs_extracts_enable_thinking_and_excludes_builtins():
    assert declared_kwargs(_QWEN3_LIKE_TEMPLATE) == ["enable_thinking"]


def test_declared_kwargs_returns_sorted_multiple_custom_keys():
    assert declared_kwargs(_MULTI_KWARGS_TEMPLATE) == ["enable_thinking", "reasoning_effort"]


def test_declared_kwargs_returns_empty_for_plain_or_missing_template():
    assert declared_kwargs(_PLAIN_TEMPLATE) == []
    assert declared_kwargs("") == []
    assert declared_kwargs(None) == []


def test_declared_kwargs_returns_empty_on_malformed_template():
    assert declared_kwargs(_MALFORMED_TEMPLATE) == []


def test_models_endpoint_exposes_enable_thinking():
    resp = routes.models(_fake_door(_QWEN3_LIKE_TEMPLATE))
    assert resp["object"] == "list"
    assert len(resp["data"]) == 1
    entry = resp["data"][0]
    assert entry["id"] == "demo/model"
    assert entry["chat_template_kwargs"] == ["enable_thinking"]
    assert routes.model_record(_fake_door(_QWEN3_LIKE_TEMPLATE))["chat_template_kwargs"] == ["enable_thinking"]


def test_models_endpoint_exposes_sorted_multiple_kwargs():
    entry = routes.models(_fake_door(_MULTI_KWARGS_TEMPLATE))["data"][0]
    assert entry["chat_template_kwargs"] == ["enable_thinking", "reasoning_effort"]


def test_models_endpoint_returns_empty_list_when_no_template_or_no_extra_kwargs():
    assert routes.models(_fake_door(""))["data"][0]["chat_template_kwargs"] == []
    assert routes.models(_fake_door(None))["data"][0]["chat_template_kwargs"] == []
    assert routes.models(_fake_door(_PLAIN_TEMPLATE))["data"][0]["chat_template_kwargs"] == []


def test_models_endpoint_never_crashes_on_malformed_template():
    entry = routes.models(_fake_door(_MALFORMED_TEMPLATE))["data"][0]
    assert entry["id"] == "demo/model"
    assert entry["chat_template_kwargs"] == []
def test_declared_kwargs_distinguishes_tojson_filter_from_variable():
    assert declared_kwargs("{% if tojson is defined %}{{ tojson }}{% endif %}") == ["tojson"]
    assert declared_kwargs("{{ tools | tojson }}") == []


def test_declared_kwargs_uses_lru_cache_and_returns_fresh_list():
    from neurobrix.core.module.tokenizer.chat_template import _declared_kwargs_cached

    _declared_kwargs_cached.cache_clear()
    first = declared_kwargs(_QWEN3_LIKE_TEMPLATE)
    first.append("mutated_by_caller")
    second = declared_kwargs(_QWEN3_LIKE_TEMPLATE)
    assert second == ["enable_thinking"]
    assert _declared_kwargs_cached.cache_info().hits >= 1


def test_models_endpoint_returns_none_when_engine_not_loaded_and_empty_when_loaded_without_template():
    def _door(*, is_loaded: bool, has_executor: bool, template_text: str):
        class _Engine:
            family = "llm"
            _warm_serving = False
            _executor = object() if has_executor else None

            def __init__(self):
                self.is_loaded = is_loaded

            def chat_template_text(self):
                return template_text

        class _Daemon:
            def __init__(self):
                self._engine = _Engine()

            def served_name(self):
                return "demo/model"

        class _Door:
            started = 1700000000

            def __init__(self):
                self.daemon = _Daemon()

        return _Door()

    assert routes.model_record(_door(is_loaded=False, has_executor=False, template_text=""))["chat_template_kwargs"] is None
    assert routes.model_record(_door(is_loaded=True, has_executor=False, template_text=""))["chat_template_kwargs"] is None
    assert routes.model_record(_door(is_loaded=True, has_executor=True, template_text=""))["chat_template_kwargs"] == []
