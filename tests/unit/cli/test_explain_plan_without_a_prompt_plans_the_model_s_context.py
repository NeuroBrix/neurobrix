"""`neurobrix run --explain-plan` on a language model without `--prompt` plans the model at its own context window.

Before: the run's input gate asked every request for the family's required inputs, a plan as much as a run, and the
command ended on "ZERO FALLBACK: family 'llm' requires --prompt or --turns" (DeepSeek-Coder-V2-Lite, a V100 smoke run).
A plan needs no prompt's words: without one it is the plan of a session at the context the model declares - its
config's `max_position_embeddings`, capped by `--max-context` - the plan `neurobrix serve` makes (the decode cache sized
up to that window, a prompt prefilled in chunks). The plan text says which context it was made for. With a prompt the
plan is still the run's own, priced at that prompt.

The container here is a directory with no weights: its defaults (an 8192-position window), its topology (an
autoregressive flow whose decoder is `model`). The solver is a stand-in recording how it was asked: what is under test
is the CLI's choice of plan and what it says, not Prism.
"""
from __future__ import annotations

import io
import json
import logging
from contextlib import redirect_stdout
from types import SimpleNamespace

import pytest

import neurobrix.cli.commands.run as R
import neurobrix.cli.engine_choice as engine_choice
import neurobrix.cli.utils as cli_utils
import neurobrix.nbx as nbx
import neurobrix.processors as processors
from neurobrix.cli import create_parser
from tests.unit.decoder_facts import decoding

WINDOW = 8192
MANIFEST = {"family": "llm", "model_name": "stand-in", "dtype": "float16", "modules": {}}


class _Container:
    has_preloaded_plan_metadata = False

    def __init__(self, root):
        self._cache_path = self.cache_path = root

    def get_manifest(self):
        return MANIFEST

    def get_neural_components(self):
        return [SimpleNamespace(name="model"), SimpleNamespace(name="lm_head")]


def _plan():
    return SimpleNamespace(strategy="single_gpu", selection_reason="", components={}, total_memory_mb=0.0,
                           host_footprint=None, execution_door=None)


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    tmp_path = tmp_path / MANIFEST["model_name"]
    tmp_path.mkdir()
    (tmp_path / "runtime").mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps(MANIFEST))
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({
        "type": "autoregressive_text", "max_tokens": 512, "lm_config": {"max_position_embeddings": WINDOW}}))
    (tmp_path / "topology.json").write_text(json.dumps(
        decoding("autoregressive_generation", "model", head="lm_head", generation={"type": "autoregressive_text"})))
    asked = {}

    class _Solver:
        def solve_smart(self, container, profile, input_config, serve_mode=False, mode="compiled", replan=True):
            asked["run"] = {"serve_mode": serve_mode, "replan": replan}
            return _plan()

    def _solve_served(container, profile, input_config, mode="compiled", replan=True):
        asked["session"] = {"replan": replan}
        return _plan(), input_config

    doors = {("prism", "", ("PrismSolver",)): (_Solver,),
             ("prism", "served_prefill", ("solve_served",)): (_solve_served,),
             ("prism", "solver", ("explain_plan", "plan_record")): (lambda plan: "strategy        single_gpu",
                                                                     lambda plan: {"strategy": plan.strategy})}
    monkeypatch.setattr(R._branch_door, "names", lambda branch, mod, *names: doors[(branch, mod, names)])
    monkeypatch.setattr(cli_utils, "resolve_model_arg", lambda m: m)
    monkeypatch.setattr(R, "find_model", lambda m: tmp_path)
    monkeypatch.setattr(engine_choice, "choose_engine", lambda args, log: "compiled")
    monkeypatch.setattr(nbx.NBXContainer, "load", staticmethod(lambda path: _Container(tmp_path)))
    monkeypatch.setattr(processors, "open_declared", lambda *a, **k: None)
    monkeypatch.setattr(R, "_resolve_plan_hw_profile", lambda args, mode, cache_path: SimpleNamespace(
        id="stand-in", total_vram_gb=32.0, cpu=None))
    monkeypatch.setattr(R, "request_input_config", lambda args, manifest, family, cache_path: SimpleNamespace(
        max_context=getattr(args, "max_context", None), height=None, width=None, num_frames=None))
    return asked


def _run(argv, caplog):
    args = create_parser().parse_args(["run", "--model", "stand-in", "--explain-plan", "--compiled", *argv])
    out = io.StringIO()
    with caplog.at_level(logging.INFO), redirect_stdout(out):
        rc = R.cmd_run(args)
    return rc, out.getvalue(), caplog.text


def test_without_a_prompt_the_plan_is_made_for_the_model_s_own_context(stand_in, caplog):
    pytest.importorskip("torch")
    rc, out, logs = _run([], caplog)
    assert rc == 0
    assert "ZERO FALLBACK" not in out + logs
    assert "session" in stand_in and "run" not in stand_in       # the session's plan, at the model's window
    assert stand_in["session"]["replan"] is False                  # a dry plan, as with a prompt
    context = next(line for line in out.splitlines() if line.startswith("context"))
    assert f"{WINDOW} tokens" in context and "max_position_embeddings" in context, context
    assert "--prompt" in context, context                         # how to plan one run instead


def test_max_context_caps_the_context_planned(stand_in, caplog):
    pytest.importorskip("torch")
    rc, out, _ = _run(["--max-context", "2048"], caplog)
    assert rc == 0
    context = next(line for line in out.splitlines() if line.startswith("context"))
    assert "2048 tokens" in context and "--max-context" in context, context


def test_the_json_record_names_the_context(stand_in, caplog):
    pytest.importorskip("torch")
    rc, out, _ = _run(["--json"], caplog)
    assert rc == 0
    rec = json.loads(out)
    assert rec["context"]["tokens"] == WINDOW and rec["context"]["declared"] == WINDOW, rec


def test_with_a_prompt_the_plan_is_the_run_s_own(stand_in, caplog):
    pytest.importorskip("torch")
    rc, out, _ = _run(["--prompt", "Hello"], caplog)
    assert rc == 0
    assert stand_in.get("run") == {"serve_mode": False, "replan": False} and "session" not in stand_in
    assert not any(line.startswith("context") for line in out.splitlines()), out
