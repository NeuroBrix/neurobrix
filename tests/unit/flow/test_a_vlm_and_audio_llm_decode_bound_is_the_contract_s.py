"""A VLM and an audio LM decode as far as the contract says (contract 2.7.3, amendment 15), on both branches.

The bound is the request's `global.max_tokens`, else the container's `max_tokens`; a null (the creator fixes no
number: Voxtral, granite-speech, Janus, Ming, Qwen3.8, canary) is the window the prompt leaves. The VLM patch flow read
`max_new_tokens` (an alias the contract deletes) and then 128, a number of the engine; the audio LM read a bare
`max_tokens` alias. Device-free, zero Torch: the flows are read as source, the bound is computed by the one rule.
"""
import ast
from pathlib import Path

import pytest

from neurobrix.core.runtime_values import MissingRuntimeValue, max_tokens_of, window_bound

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
FLOWS = {
    "pytorch vlm": SRC / "pytorch/core/flow/vlm.py",
    "triton vlm": SRC / "triton/flow/vlm.py",
    "pytorch audio_llm": SRC / "pytorch/core/flow/audio_llm.py",
    "triton audio_llm": SRC / "triton/flow/audio_llm.py",
}
SITES = {"pytorch vlm": 4, "triton vlm": 4, "pytorch audio_llm": 1, "triton audio_llm": 1}


def _bound_assignments(tree):
    """Every `max_tokens = ...` assignment of a flow."""
    return [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "max_tokens" for t in n.targets)]


def _calls(node):
    return {c.func.id for c in ast.walk(node) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}


@pytest.mark.parametrize("name", sorted(FLOWS))
def test_every_decode_bound_is_the_contract_s(name):
    tree = ast.parse(FLOWS[name].read_text(encoding="utf-8"))
    sites = _bound_assignments(tree)
    assert len(sites) == SITES[name], f"{name}: {len(sites)} bound sites"
    for site in sites:
        called = _calls(site.value)
        assert {"decode_bound", "max_tokens_of", "window_bound"} <= called, (name, site.lineno, called)


@pytest.mark.parametrize("name", sorted(FLOWS))
def test_no_flow_reads_an_alias_or_an_engine_number(name):
    tree = ast.parse(FLOWS[name].read_text(encoding="utf-8"))
    keys = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert "max_new_tokens" not in keys
    for site in _bound_assignments(tree):
        indices = {id(s.slice) for s in ast.walk(site.value) if isinstance(s, ast.Subscript)}   # shape[1] is an axis
        literals = [n.value for n in ast.walk(site.value) if isinstance(n, ast.Constant)
                    and isinstance(n.value, int) and id(n) not in indices]
        assert literals == [], (name, site.lineno, literals)


DEFAULTS = {"max_tokens": None, "lm_config": {"max_position_embeddings": 4096}}


def test_a_null_bound_is_the_window_the_prompt_leaves():
    assert max_tokens_of({}, DEFAULTS, open_bound=lambda: window_bound(DEFAULTS, 1000)) == 3096


def test_the_request_bound_comes_first():
    assert max_tokens_of({"global.max_tokens": 7}, DEFAULTS,
                         open_bound=lambda: window_bound(DEFAULTS, 1000)) == 7


def test_a_declared_bound_is_read():
    assert max_tokens_of({}, {"max_tokens": 1024}, open_bound=lambda: window_bound(DEFAULTS, 1000)) == 1024


def test_a_prompt_that_fills_the_window_is_refused_by_name():
    with pytest.raises(MissingRuntimeValue, match="max_position_embeddings"):
        max_tokens_of({}, DEFAULTS, open_bound=lambda: window_bound(DEFAULTS, 4096))
