"""A decode cache is its container's state (contract, amendment 14): Prism reads whether a flow's decoder keeps a KV
cache from topology.json `state` (core/state/price.py), never from a family file's `has_kv_cache`, which planned a
cache for every family its file named, flows that allocate none included. Both Prism twins. No card."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import yaml

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
TWINS = ["neurobrix.pytorch.prism.solver", "neurobrix.triton.prism.solver"]
KV = {"kind": "kv", "layers": 2, "kv_heads": 2, "k_dim": 8, "v_dim": 8, "dtype": "float16", "window": 64}


class _Container:
    def __init__(self, root, topology):
        self.cache_path = root
        (root / "topology.json").write_text(json.dumps(topology))

    def get_manifest(self):
        return {"family": "llm"}      # a family that once said "KV cache": the state decides, never this


def _solver(mod, monkeypatch, lm_config=None):
    if "pytorch" in mod:
        pytest.importorskip("torch")
    m = importlib.import_module(mod)
    s = m.PrismSolver.__new__(m.PrismSolver)
    monkeypatch.setattr(m.PrismSolver, "_read_lm_config", lambda self, c: lm_config)
    return s


LLM = {"components": {"model": {}}, "flow": {"type": "autoregressive_generation",
                                            "generation": {"type": "autoregressive_text", "lm_component": "model"}},
       "state": {"model": [KV]}}
DIFFUSION = {"components": {"transformer": {}}, "flow": {"type": "iterative_process",
                                                       "loop": {"components": ["transformer"]}}}


@pytest.mark.parametrize("mod", TWINS)
def test_a_declared_kv_state_makes_a_decode_cache(mod, monkeypatch, tmp_path):
    assert _solver(mod, monkeypatch)._decode_category(_Container(tmp_path, LLM)) == ("llm", True)


@pytest.mark.parametrize("mod", TWINS)
def test_no_declared_state_no_cache_whatever_the_family(mod, monkeypatch, tmp_path):
    assert _solver(mod, monkeypatch)._decode_category(_Container(tmp_path, DIFFUSION)) == ("diffusion", False)


@pytest.mark.parametrize("mod", TWINS)
def test_an_image_vq_generation_is_its_own_category(mod, monkeypatch, tmp_path):
    topo = {**LLM, "flow": {"type": "autoregressive_generation",
                            "generation": {"type": "autoregressive_image", "lm_component": "model"}}}
    got = _solver(mod, monkeypatch, lm_config={"num_layers": 2})._decode_category(_Container(tmp_path, topo))
    assert got == ("image_vq", True)


@pytest.mark.parametrize("mod", TWINS)
def test_an_unreadable_topology_is_refused_by_name(mod, monkeypatch, tmp_path):
    solver = _solver(mod, monkeypatch)
    (tmp_path / "topology.json").write_text("{not json")
    c = _Container.__new__(_Container)
    c.cache_path = tmp_path
    with pytest.raises(importlib.import_module(mod).PlanNotComputable, match="topology could not be read"):
        solver._decode_category(c)


def test_no_family_file_declares_a_kv_cache():
    for y in sorted((SRC / "config" / "families").glob("*.yml")):
        execution = (yaml.safe_load(y.read_text()) or {}).get("execution") or {}
        assert "has_kv_cache" not in execution, y.name
        assert set(execution) <= {"flow_type"}, y.name


@pytest.mark.parametrize("rel", ["pytorch/prism/solver.py", "triton/prism/solver.py"])
def test_no_solver_reads_a_family_s_kv_cache(rel):
    assert '"has_kv_cache"' not in (SRC / rel).read_text(encoding="utf-8")
