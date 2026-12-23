"""A VLM and an audio LM decode as far as the contract says (contract 2.7.3, amendment 15), on both branches.

The bound is the request's `global.max_tokens`, else the container's `max_tokens`; a null (the creator fixes no
number: Voxtral, granite-speech, Janus, Ming, Qwen3.8, canary) is the window the prompt leaves. The VLM patch flow read
`max_new_tokens` (an alias the contract deletes) and then 128, a number of the engine; the audio LM read a bare
`max_tokens` alias. Device-free, zero Torch: the flows are read as source, the bound is computed by the one rule.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
        axes = [s.slice.value for s in ast.walk(site.value) if isinstance(s, ast.Subscript)
                and isinstance(s.value, ast.Attribute) and s.value.attr == "shape"]
        assert set(axes) <= {1}, (name, site.lineno, axes)          # [1, rows, width]: the prompt's rows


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


def _plan(held):
    return SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=held))


def test_a_null_bound_stops_where_the_plan_s_cache_ends(caplog):
    with caplog.at_level("INFO"):
        assert window_bound(DEFAULTS, 1000, plan=_plan(1500)) == 500
    assert "the answer stops after 500 tokens at most" in caplog.text
    assert window_bound(DEFAULTS, 1000, plan=_plan(4000)) == 3000
    assert window_bound(DEFAULTS, 1000, plan=_plan(4500)) == window_bound(DEFAULTS, 1000, plan=_plan(9000)) == 3096
    assert window_bound(DEFAULTS, 1000, plan=_plan(1001)) == 1
    assert window_bound(DEFAULTS, 1000, plan=SimpleNamespace(kv_cache_plan=None)) == 3096
    assert window_bound(DEFAULTS, 1000, times=2, plan=_plan(3500)) == 2000
    with pytest.raises(RuntimeError, match="fills the 1000 positions the plan's cache holds"):
        window_bound(DEFAULTS, 1000, plan=_plan(1000))


class _Reached(Exception):
    pass


def _bound_a_text_decode_runs_with(branch, defaults, kind="autoregressive_text", **asked):
    """The `global.max_tokens` the flow holds when it opens its session, its prompt being 30 tokens."""
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler as Handler
        rows = torch.zeros((1, 30), dtype=torch.long)
    else:
        from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler as Handler
        rows = np.zeros((1, 30), dtype=np.int64)
    flow = Handler.__new__(Handler)
    resolved = {f"global.{name}": value for name, value in asked.items()}
    flow.ctx = SimpleNamespace(kv_session=None, primary_device="cuda:0", plan=_plan(2000), variable_resolver=SimpleNamespace(resolved=resolved),
                               pkg=SimpleNamespace(defaults=defaults, topology={"flow": {"generation": {"type": kind}}}))
    flow._tokenize = lambda *_a: rows
    flow._read_ids_to_list = lambda ids: ids[0].tolist()

    def opened():
        raise _Reached
    flow._create_session = opened
    with pytest.raises(_Reached):
        list(flow.execute_steps())
    return resolved.get("global.max_tokens")


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_text_decode_nobody_bounds_runs_to_the_end_of_its_cache(branch):
    run = lambda *a, **k: _bound_a_text_decode_runs_with(branch, *a, **k)
    assert run(DEFAULTS) == 1970
    assert run(DEFAULTS, max_tokens=7) == 7                      # the request's
    assert run({**DEFAULTS, "max_tokens": 64}) is None           # the creator's, read where it always was
    assert run({"lm_config": DEFAULTS["lm_config"]}) is None     # a container without the key: refused where it is read
    assert run(DEFAULTS, score_mode=1) is None                   # a text scored is never answered
    assert run(DEFAULTS, kind="autoregressive_image") is None    # an image is as long as its grid


def test_a_run_nobody_bounds_is_planned_and_a_prompt_past_the_window_refused(monkeypatch, tmp_path):
    from neurobrix.core.runtime import prompt_length as P
    (tmp_path / "topology.json").write_text('{"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_text"}}}')
    monkeypatch.setattr(P, "prompt_tokens", lambda root, text, *_a, **_k: len(text))
    assert P.run_prompt_tokens(tmp_path, "x" * 1000, DEFAULTS, None) == 1000
    with pytest.raises(P.ContextLengthExceeded):
        P.run_prompt_tokens(tmp_path, "x" * 1000, DEFAULTS, 4000)
    with pytest.raises(P.ContextLengthExceeded, match="leaves none to generate"):
        P.run_prompt_tokens(tmp_path, "x" * 4096, DEFAULTS, None)


def test_an_answer_the_plan_s_cache_ends_is_told_its_length(caplog):
    """Nobody named a length: the user reads where the answer stops, and the option that moves it; a window that ends it
    first, or a length the request names, says nothing."""
    caplog.set_level("INFO")
    assert max_tokens_of({}, DEFAULTS, open_bound=lambda: window_bound(DEFAULTS, 1000, plan=_plan(1500))) == 500
    assert [r.getMessage() for r in caplog.records if "500 tokens at most" in r.getMessage() and "--max-tokens" in r.getMessage()]
    caplog.clear()
    window_bound(DEFAULTS, 1000, plan=_plan(4096))
    window_bound(DEFAULTS, 1000)
    max_tokens_of({"global.max_tokens": 7}, DEFAULTS, open_bound=lambda: window_bound(DEFAULTS, 1000, plan=_plan(1500)))
    assert not caplog.records
