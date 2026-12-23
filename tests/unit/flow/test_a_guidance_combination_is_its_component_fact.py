"""A guidance combination is the component's own fact (contract 2.2 `config.cfg_formula`, amendments 3, 5 and 6), read
from `components/<component>/profile.json` in its closed set and refused by name when absent or unknown: the shared
`apply_guidance` has no implicit formula any more.

Why it matters: chatterbox's T3 combines `cond + cfg * (cond - uncond)` (t3.py, cfg_weight 0.5) where the engine
applied `uncond + s * (cond - uncond)`; the registry could only carry 1.5 to land on the same logits. With the
formula declared, the creator's 0.5 is written as it stands, and the two give the same numbers (checked below).
Callers: the chatterbox T3 and the VibeVoice prediction head and the Janus image head, both engines. No card."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neurobrix.core.cfg_steps import CFG_FORMULAS, CFGSteps, cfg_formula_of
from neurobrix.core.config.container_contract import ContractRefusal

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


def _profile(tmp_path, component, config):
    d = tmp_path / "components" / component
    d.mkdir(parents=True)
    (d / "profile.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("formula", CFG_FORMULAS)
def test_the_declared_formula_is_read(tmp_path, formula):
    assert cfg_formula_of(_profile(tmp_path, "t3_cfg", {"cfg_formula": formula}), "t3_cfg") == formula


@pytest.mark.parametrize("config", [{}, {"cfg_formula": "standard"}, {"cfg_formula": None}, {"cfg_formula": 1}])
def test_an_absent_or_unknown_formula_is_refused_by_name(tmp_path, config):
    with pytest.raises(ContractRefusal, match="cfg_formula"):
        cfg_formula_of(_profile(tmp_path, "t3_cfg", config), "t3_cfg")


def test_a_component_without_its_profile_is_refused(tmp_path):
    with pytest.raises(ContractRefusal, match="model.prediction_head"):
        cfg_formula_of(tmp_path, "model.prediction_head")


def test_each_formula_is_its_creators_arithmetic():
    cond, uncond = np.array([3.0, -1.0]), np.array([1.0, 2.0])
    assert np.allclose(CFGSteps.apply_guidance(cond, uncond, 1.3, "uncond_plus_scale_diff"),
                       uncond + 1.3 * (cond - uncond))                    # VibeVoice half_eps, Janus logits
    assert np.allclose(CFGSteps.apply_guidance(cond, uncond, 0.5, "pos_plus_scale_diff"),
                       cond + 0.5 * (cond - uncond))                      # chatterbox t3.py
    # chatterbox's 0.5 under its own formula is the engine's former 1.5 under the other one
    assert np.allclose(CFGSteps.apply_guidance(cond, uncond, 0.5, "pos_plus_scale_diff"),
                       CFGSteps.apply_guidance(cond, uncond, 1.5, "uncond_plus_scale_diff"))


def test_an_unknown_formula_is_refused_at_the_combination():
    with pytest.raises(ContractRefusal, match="standard"):
        CFGSteps.apply_guidance(np.ones(2), np.zeros(2), 2.0, "standard")


def test_the_combination_takes_no_implicit_formula():
    with pytest.raises(TypeError):
        CFGSteps.apply_guidance(np.ones(2), np.zeros(2), 2.0)


@pytest.mark.parametrize("rel", ["pytorch/core/flow/tts_llm.py", "triton/flow/tts_llm.py",
                                 "pytorch/core/flow/next_token_diffusion.py", "triton/flow/next_token_diffusion.py",
                                 "pytorch/core/flow/autoregressive.py", "triton/flow/autoregressive.py"])
def test_every_guided_flow_reads_its_formula(rel):
    """Each caller asks `cfg_formula_of` (a denoiser through its step convention, which reads it) and passes the
    formula to the combination; none spells the arithmetic."""
    text = (SRC / rel).read_text(encoding="utf-8")
    assert "cfg_formula_of(" in text or "denoiser_step_convention(" in text, rel
    assert "+ guidance_scale * (" not in text and "+ g_scale * (" not in text, rel


def test_the_t3_reads_its_formula_when_it_guides(tmp_path, monkeypatch):
    """The compiled T3 (amendment 14): its guidance_mode cfg and its formula's neutral scale decide; a guided run
    without the T3's formula is refused by name; chatterbox's creator cfg_weight 0.5 guides (two passes as soon as the
    weight is above 0, tts.py:216,237), its neutral 0.0 runs one pass, and a guidance_mode none never guides (the
    Triton twin's read is pinned by the spelling test above; its decode needs a card)."""
    pytest.importorskip("torch")
    from types import SimpleNamespace
    import neurobrix.core.module.sampling_contract as rules
    import neurobrix.pytorch.core.flow.tts_llm as flow
    monkeypatch.setattr(rules, "enforce_sampling_support", lambda *a, **k: None)
    monkeypatch.setattr(flow, "_effective_sampling", lambda c, d: ({}, set()))
    defaults = {"max_tokens": 8, "speech_start_token_id": 6561, "speech_stop_token_id": 6562,
                "temperature": 0.8, "top_p": 0.95, "min_p": 0.05, "repetition_penalty": 1.2, "guidance_scale": 0.5}
    topology = {"flow": {"type": "tts_llm", "stages": [{"component": "ve", "execution": "forward"},
                                                        {"component": "t3_cfg", "execution": "autoregressive"}]}}
    resolved = {}
    engine = flow.TTSLLMEngine.__new__(flow.TTSLLMEngine)
    engine.ctx = SimpleNamespace(variable_resolver=SimpleNamespace(resolved=resolved),
                                 pkg=SimpleNamespace(topology=topology, defaults=defaults,
                                                     cache_path=str(_profile(tmp_path, "t3_cfg", {"guidance_mode": "cfg"}))))
    engine._execute_component = None
    with pytest.raises(ContractRefusal, match="cfg_formula"):
        engine._resolve_t3_sampling_and_cfg("t3_cfg", engine.ctx.pkg.topology, defaults)
    profile = tmp_path / "components" / "t3_cfg" / "profile.json"
    profile.write_text(json.dumps({"config": {"guidance_mode": "cfg", "cfg_formula": "pos_plus_scale_diff"}}),
                       encoding="utf-8")
    assert engine._resolve_t3_sampling_and_cfg("t3_cfg", engine.ctx.pkg.topology, defaults)[7:10] == (True, 0.5, "pos_plus_scale_diff")
    resolved["global.guidance_scale"] = 0.0        # the formula's neutral scale: one pass
    assert engine._resolve_t3_sampling_and_cfg("t3_cfg", engine.ctx.pkg.topology, defaults)[7:10] == (False, 0.0, None)
    resolved["global.guidance_scale"] = 1.0        # above the neutral 0.0: guided (1.0 is no threshold here)
    assert engine._resolve_t3_sampling_and_cfg("t3_cfg", engine.ctx.pkg.topology, defaults)[7] is True
    profile.write_text(json.dumps({"config": {"guidance_mode": "none", "cfg_formula": "pos_plus_scale_diff"}}),
                       encoding="utf-8")
    assert engine._resolve_t3_sampling_and_cfg("t3_cfg", engine.ctx.pkg.topology, defaults)[7] is False


def test_a_denoiser_s_step_convention_reads_its_formula_through_the_one_reader():
    """The step convention a denoiser flow reads takes its `cfg_formula` from `cfg_formula_of`, never a second reader."""
    text = (SRC / "core/runtime/resolution/denoiser_step.py").read_text(encoding="utf-8")
    assert "cfg_formula_of(cache_path, component)" in text
