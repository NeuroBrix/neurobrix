"""`/v1/models` says, for each model, which `tool_choice` values the door holds: read from the engine (the family's
agent mode, the dialect the model's chat template declares or, for a template that declares none, the one its family
declares, the grammar engine on this machine), never typed per model. A client picks a forced call (`required`) where
the server declares it: a model that writes its call outside its template's format under `auto`
(Qwen2.5-Coder-7B-Instruct writes a fenced JSON block) still calls."""
from __future__ import annotations

import sys

import pytest

from neurobrix.core.state import constraint
from neurobrix.serving.openai_api import routes

# the tool section of Qwen2.5's own chat template: it declares the <tool_call> dialect (parsers.select_parser)
_QWEN25_TOOLS = """\
{%- if tools %}{{- '<|im_start|>system\\n# Tools\\n<tools>' }}{%- for tool in tools %}{{- tool | tojson }}{%- endfor %}
{{- '</tools>\\nFor each function call, return a json object within <tool_call></tool_call> XML tags' }}{%- endif %}
{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}
"""
_NO_TOOLS = "{%- for m in messages %}{{ m.content }}{% endfor %}"


def _door(template: str, family: str = "llm", loaded: bool = True):
    class _Engine:
        _warm_serving = True
        _executor = object()

        def __init__(self):
            self.family, self.is_loaded = family, loaded

        def chat_template_text(self):
            return template

    class _Daemon:
        _engine = _Engine()

        def served_name(self):
            return "demo/model"

    class _Door:
        started = 1700000000
        daemon = _Daemon()

    return _Door()


@pytest.fixture
def grammar(monkeypatch):
    def installed(present: bool):
        monkeypatch.setattr(constraint, "grammar_engine_installed", lambda: present)
    return installed


def test_a_model_whose_template_declares_a_dialect_is_held_to_a_forced_call(grammar):
    grammar(True)
    assert routes.model_record(_door(_QWEN25_TOOLS))["tool_choice"] == ["auto", "none", "required"]


def test_without_the_grammar_engine_a_forced_call_is_not_declared(grammar):
    grammar(False)       # the door would answer 501 constrained_decoding_not_installed: not offered
    assert routes.model_record(_door(_QWEN25_TOOLS))["tool_choice"] == ["auto", "none"]


def test_a_template_without_a_tool_format_declares_every_choice_with_the_grammar_engine(grammar):
    grammar(True)        # its family's declared format: auto is a call or the reserved reply, both under the grammar
    assert routes.model_record(_door(_NO_TOOLS))["tool_choice"] == ["auto", "none", "required"]
    grammar(False)       # no grammar engine: neither auto nor a call can be shaped, so only none is held
    assert routes.model_record(_door(_NO_TOOLS))["tool_choice"] == ["none"]


def test_a_family_without_the_agent_mode_declares_no_tool_choice(grammar):
    grammar(True)
    assert routes.model_record(_door(_QWEN25_TOOLS, family="image"))["tool_choice"] == []


def test_before_the_model_is_loaded_nothing_is_declared(grammar):
    grammar(True)
    assert routes.model_record(_door(_QWEN25_TOOLS, loaded=False))["tool_choice"] is None


def test_the_installed_check_reads_this_machine():
    try:
        import nbxgrammar  # noqa: F401
        importable = True
    except ImportError:
        importable = False
    assert constraint.grammar_engine_installed() is importable


def test_a_grammar_engine_found_but_failing_to_import_is_missing(tmp_path, monkeypatch):
    """Found on the path is not enough (CodeRabbit on PR 506): the compile path imports it, so a package that raises
    ImportError is missing for the door too, and the withheld reason says it cannot be imported. Injection: the probe
    back to find_spec - red."""
    pkg = tmp_path / "nbxgrammar"; pkg.mkdir()
    (pkg / "__init__.py").write_text("raise ImportError('a native part of the grammar engine is missing')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "nbxgrammar", raising=False)
    assert constraint.grammar_engine_installed() is False
    rec = routes.model_record(_door(_QWEN25_TOOLS))
    assert rec["tool_choice"] == ["auto", "none"]
    assert "cannot be imported" in rec["tool_choice_withheld"]["required"]


def test_a_choice_withheld_for_want_of_the_grammar_engine_is_named(grammar):
    """Not a silent downgrade: the record names what is missing (QA 3658). Injection: an empty withheld map - red."""
    grammar(False)
    rec = routes.model_record(_door(_QWEN25_TOOLS))
    assert rec["tool_choice"] == ["auto", "none"] and list(rec["tool_choice_withheld"]) == ["required"]
    assert "nbxgrammar" in rec["tool_choice_withheld"]["required"]
    assert set(routes.model_record(_door(_NO_TOOLS))["tool_choice_withheld"]) == {"auto", "required"}
    grammar(True)
    assert routes.model_record(_door(_QWEN25_TOOLS))["tool_choice_withheld"] == {}
    assert routes.model_record(_door(_QWEN25_TOOLS, family="image"))["tool_choice_withheld"] == {}
    assert routes.model_record(_door(_QWEN25_TOOLS, loaded=False))["tool_choice_withheld"] is None
