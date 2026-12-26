"""A guidance decision is its component's (contract 2.2, amendment 14), and a written waveform's rate is its
container's (contract 2.7 `sample_rate`). No card, no torch for the shared rules.

- The neutral scale, where one pass suffices, comes from the component's `config.cfg_formula`: 1.0 for
  `uncond_plus_scale_diff`, 0.0 for `pos_plus_scale_diff` - never a fixed number of the engine. Chatterbox's creator
  guides at cfg_weight 0.5 (two passes as soon as the weight is above 0, chatterbox tts.py:216,237): the engine's old
  rule (guided above 1.0) ran it unguided.
- A diffusion loop's denoisers that declare different `config.guidance_mode` are refused by name: one run guides its
  whole loop one way (QA lot 2 survivor: no test turned red when the disagreement passed).
- `save_audio` writes at the container's rate (Amendment 85: `topology.json :: flow.speech.vocoder.sample_rate`
  when that block exists, else `runtime/defaults.json :: sample_rate`), on each branch, and refuses a container
  that declares none at its expected place (never falling back from one to the other or to `flow.audio`).
"""
from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import pytest

from neurobrix.core.cfg_steps import (NEUTRAL_SCALE, component_guides, guidance_mode_of, guided_decode_component,
                                      neutral_scale_of)
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.guidance_cascade import guidance_cascade
from tests.unit.decoder_facts import NEXT_TOKEN_PARTS, decoding


def _profile(root, component, **config):
    d = root / "components" / component
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    return root


TTS = {"flow": {"type": "tts_llm", "stages": [{"component": "ve", "execution": "forward"},
                                              {"component": "t3_cfg", "execution": "autoregressive"}]}}
IMAGE_AR = {"flow": {"type": "autoregressive_generation",
                     "generation": {"type": "autoregressive_image", "head_component": "gen_head"}}}
DIFFUSION = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer", "transformer_2"]}}}


# ── the neutral scale is the formula's ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("formula, neutral", [("uncond_plus_scale_diff", 1.0), ("pos_plus_scale_diff", 0.0)])
def test_the_neutral_scale_gives_back_the_conditioned_branch(formula, neutral, tmp_path):
    """At its neutral scale each formula returns the conditioned branch alone: the second pass changes nothing."""
    from neurobrix.core.cfg_steps import CFGSteps
    assert NEUTRAL_SCALE[formula] == neutral
    assert neutral_scale_of(_profile(tmp_path, "c", cfg_formula=formula), "c") == neutral
    cond, uncond = 0.75, -2.5
    assert CFGSteps.apply_guidance(cond, uncond, neutral, formula) == cond
    assert CFGSteps.apply_guidance(cond, uncond, neutral + 0.5, formula) != cond


def test_the_two_formulas_have_two_neutral_scales():
    assert set(NEUTRAL_SCALE) == {"uncond_plus_scale_diff", "pos_plus_scale_diff"}
    assert len(set(NEUTRAL_SCALE.values())) == 2


# ── a guided decode: its component decides ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("scale, guided", [(0.5, True), (0.0, False), (1.0, True), (3.0, True), (-0.5, True)])
def test_chatterbox_guides_above_its_neutral_zero(scale, guided, tmp_path):
    root = _profile(tmp_path, "t3_cfg", guidance_mode="cfg", cfg_formula="pos_plus_scale_diff")
    assert guidance_cascade(TTS, {"guidance_scale": scale}, None, root) == (scale, guided)


@pytest.mark.parametrize("scale, guided", [(5.0, True), (1.0, False), (0.5, True)])
def test_janus_guides_off_its_neutral_one(scale, guided, tmp_path):
    root = _profile(tmp_path, "gen_head", guidance_mode="cfg", cfg_formula="uncond_plus_scale_diff")
    assert guidance_cascade(IMAGE_AR, {"guidance_scale": scale}, None, root) == (scale, guided)


def test_the_request_s_scale_comes_before_the_container_s(tmp_path):
    root = _profile(tmp_path, "gen_head", guidance_mode="cfg", cfg_formula="uncond_plus_scale_diff")
    assert guidance_cascade(IMAGE_AR, {"guidance_scale": 5.0}, {"global.guidance_scale": 1.0}, root) == (1.0, False)


@pytest.mark.parametrize("mode", ["embedded", "none"])
def test_a_head_that_does_not_declare_cfg_never_guides(mode, tmp_path):
    root = _profile(tmp_path, "gen_head", guidance_mode=mode, cfg_formula="uncond_plus_scale_diff")
    assert component_guides(root, "gen_head", 7.0) is False


def test_a_guided_head_without_its_facts_is_refused_by_name(tmp_path):
    with pytest.raises(ContractRefusal, match="gen_head.*does not exist|does not exist.*gen_head"):
        component_guides(tmp_path, "gen_head", 5.0)
    _profile(tmp_path, "gen_head", cfg_formula="uncond_plus_scale_diff")
    with pytest.raises(ContractRefusal, match="guidance_mode"):
        component_guides(tmp_path, "gen_head", 5.0)
    _profile(tmp_path, "gen_head", guidance_mode="cfg")
    with pytest.raises(ContractRefusal, match="cfg_formula"):
        component_guides(tmp_path, "gen_head", 5.0)
    _profile(tmp_path, "gen_head", guidance_mode="cfg", cfg_formula="uncond_plus_scale_diff")
    with pytest.raises(ContractRefusal, match="guidance_scale"):
        component_guides(tmp_path, "gen_head", None)


def test_the_guided_component_is_named_by_the_flow():
    assert guided_decode_component(TTS) == "t3_cfg"
    assert guided_decode_component(IMAGE_AR) == "gen_head"
    assert guided_decode_component({"flow": {"type": "autoregressive_generation",
                                             "generation": {"type": "autoregressive_text"}}}) is None
    with pytest.raises(ContractRefusal, match="head_component"):
        guided_decode_component({"flow": {"type": "autoregressive_generation",
                                          "generation": {"type": "autoregressive_image"}}})
    with pytest.raises(ContractRefusal, match="autoregressive component"):
        guided_decode_component({"flow": {"type": "tts_llm", "stages": [{"component": "ve",
                                                                           "execution": "forward"}]}})


def test_a_flow_that_guides_no_decode_never_guides(tmp_path):
    """An LLM declares a scale nowhere it is read: no component, no guidance - the old rule guided any flow above 1.0."""
    llm = {"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_text"}}}
    assert guidance_cascade(llm, {"guidance_scale": 4.0}, None, tmp_path) == (4.0, False)


def test_the_cascade_reads_no_extracted_values(tmp_path):
    root = _profile(tmp_path, "gen_head", guidance_mode="cfg", cfg_formula="uncond_plus_scale_diff")
    topo = {**IMAGE_AR, "extracted_values": {"_global": {"guidance_scale": 9.0}}}
    assert guidance_cascade(topo, {"guidance_scale": 1.0}, None, root) == (1.0, False)
    with pytest.raises(ContractRefusal, match="guidance_scale"):
        guidance_cascade(topo, {}, None, root)


# ── a diffusion loop: one decision for the whole loop ─────────────────────────────────────────────────────────────

def test_denoisers_that_disagree_on_their_guidance_mode_are_refused_by_name(tmp_path):
    _profile(tmp_path, "transformer", guidance_mode="cfg")
    _profile(tmp_path, "transformer_2", guidance_mode="embedded")
    with pytest.raises(ContractRefusal, match="different config.guidance_mode") as e:
        guidance_mode_of(tmp_path, DIFFUSION)
    assert "transformer" in str(e.value) and "transformer_2" in str(e.value)
    with pytest.raises(ContractRefusal, match="different config.guidance_mode"):
        guidance_cascade(DIFFUSION, {"guidance_scale": 5.0}, None, tmp_path)


def test_denoisers_that_agree_take_one_decision(tmp_path):
    for name in ("transformer", "transformer_2"):
        _profile(tmp_path, name, guidance_mode="cfg", cfg_formula="uncond_plus_scale_diff")
    assert guidance_mode_of(tmp_path, DIFFUSION) == "cfg"
    assert guidance_cascade(DIFFUSION, {"guidance_scale": 5.0, "boundary_ratio": None}, None, tmp_path) == (5.0, True)


def test_a_loop_with_no_denoiser_is_refused_by_name(tmp_path):
    with pytest.raises(ContractRefusal, match="names no denoiser"):
        guidance_mode_of(tmp_path, {"flow": {"type": "iterative_process"}})


# ── a written waveform's rate is its container's, on each branch ─────────────────────────────────────────────────

BRANCHES = ["neurobrix.pytorch.core.runtime.output_dispatch", "neurobrix.triton.core.runtime.output_dispatch"]
PROCESSORS = {"neurobrix.pytorch.core.runtime.output_dispatch": "neurobrix.pytorch.core.module.audio.output_processor",
              "neurobrix.triton.core.runtime.output_dispatch": "neurobrix.triton.core.module.audio.output_processor"}


def _pkg(defaults, *, speech_vocoder=None):
    # flow.audio carries an input rate: the written output rate is never theirs
    flow = {"audio": {"sample_rate": 16000}}
    if speech_vocoder is not None:
        flow["speech"] = {"vocoder": speech_vocoder}
    return SimpleNamespace(topology={"flow": flow}, defaults=defaults, manifest={"model_name": "m"})


@pytest.mark.parametrize("branch", BRANCHES)
def test_save_audio_writes_at_the_container_s_rate(branch, monkeypatch, tmp_path):
    if "pytorch" in branch:
        pytest.importorskip("torch")
    dispatch = importlib.import_module(branch)
    proc = importlib.import_module(PROCESSORS[branch])
    seen = []
    monkeypatch.setattr(proc.AudioOutputProcessor, "save_waveform",
                        staticmethod(lambda wave, path, rate: seen.append(rate)))
    out = str(tmp_path / "a.wav")
    assert dispatch.save_audio({"global.output_audio": [0.0]}, out, _pkg({"sample_rate": 22050})) == out
    assert dispatch.save_audio({"global.output_audio": [0.0]}, out, _pkg({}, speech_vocoder={"sample_rate": 44100})) == out
    assert seen == [22050, 44100]


@pytest.mark.parametrize("branch", BRANCHES)
def test_save_audio_refuses_a_container_without_its_rate(branch, monkeypatch, tmp_path):
    if "pytorch" in branch:
        pytest.importorskip("torch")
    dispatch = importlib.import_module(branch)
    proc = importlib.import_module(PROCESSORS[branch])
    monkeypatch.setattr(proc.AudioOutputProcessor, "save_waveform", staticmethod(lambda *a: None))
    with pytest.raises(ContractRefusal, match="runtime/defaults.json.*sample_rate"):
        dispatch.save_audio({"global.output_audio": [0.0]}, str(tmp_path / "a.wav"), _pkg({}))
    with pytest.raises(ContractRefusal, match="topology.json flow.speech.vocoder.*sample_rate"):
        dispatch.save_audio({"global.output_audio": [0.0]}, str(tmp_path / "a.wav"),
                            _pkg({"sample_rate": 22050}, speech_vocoder={}))


# ── a next-token diffusion: its prediction head's formula sets the neutral scale ─────────────────────────────────

NEXT_TOKEN = decoding("next_token_diffusion", "lm")


@pytest.mark.parametrize("formula, scale, sequences", [
    ("uncond_plus_scale_diff", 1.0, 1), ("uncond_plus_scale_diff", 1.3, 2),
    ("pos_plus_scale_diff", 1.0, 2), ("pos_plus_scale_diff", 0.0, 1),
])
def test_a_next_token_diffusion_keeps_its_negative_context_off_its_neutral_scale(formula, scale, sequences, tmp_path):
    from neurobrix.core.runtime.lm_facts import decode_sequences
    root = _profile(tmp_path, NEXT_TOKEN_PARTS["diffusion_head"], cfg_formula=formula)
    assert decode_sequences(NEXT_TOKEN, {"guidance_scale": scale}, None, root) == sequences


def test_a_next_token_diffusion_runs_the_six_parts_its_container_names():
    from neurobrix.core.runtime.lm_facts import next_token_parts
    named = {part: f"c{i}" for i, part in enumerate(("diffusion_head", "acoustic_tokenizer", "semantic_tokenizer",
                                                     "acoustic_connector", "semantic_connector", "acoustic_encoder"))}

    def parts(**given):
        return next_token_parts(decoding("next_token_diffusion", "lm", components=named.values(), next_token_diffusion={
            "components": {k: v for k, v in {**named, **given}.items() if v is not None}}))
    assert parts()._asdict() == named
    for part in named:
        with pytest.raises(ContractRefusal, match=f"components has no '{part}'"):
            parts(**{part: None})
    with pytest.raises(ContractRefusal, match="components 'acoustic_connector' = 'gone' is no component"):
        parts(acoustic_connector="gone")
    with pytest.raises(ContractRefusal, match=r"components names \['vocoder'\]"):
        parts(vocoder="c0")


# ── an image-AR generation's components are the container's names ───────────────────────────────────────────────

def test_an_image_ar_component_name_is_the_container_s():
    """The engine named Janus' components itself (gen_head, gen_embed, gen_aligner, gen_vision_model) when
    topology.json flow.generation was silent: a name is the container's, refused by name when absent."""
    import re
    from pathlib import Path
    from neurobrix.core.flow.autoregressive import image_ar_component
    assert image_ar_component({"head_component": "gen_head"}, "head_component") == "gen_head"
    with pytest.raises(ContractRefusal, match="embed_component"):
        image_ar_component({"head_component": "gen_head"}, "embed_component")
    src = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
    for f in ("pytorch/core/flow/autoregressive.py", "triton/flow/autoregressive.py"):
        text = (src / f).read_text(encoding="utf-8")
        assert not re.search(r'\.get\("(embed|aligner|decoder)_component",\s*"', text), f
        assert '"gen_head"' not in text and '"gen_vision_model"' not in text, f
