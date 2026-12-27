"""`prism.flow_bindings.FlowBindings` of both branches - the per-component bindings no symbol NAME carries, which
the plan prices with and the derived census keys with (one map for both):

* the loop denoiser runs the CFG batch (2 under guidance), nothing else does; one that takes a `guidance`
  input runs it when the request states its passes (`guidance_passes`), and keeps its build's batch otherwise;
* a diffusion encoder runs at its tokenized length (its declared input shape), not its build;
* the denoiser's text axis is bound by SOURCE (the text input and its mask) at the FINALIZED length -
  never by symbol name (Flex names its image-token symbol `seq_len` too).

Measured before: Wan2.1-T2V's denoiser priced at batch 1 while the CFG engine runs 2; Open-Sora's T5
priced at 31 tokens while it runs 512. Injections: the CFG block removed from `overrides` -> the batch
case RED; the name-based text rebinding restored -> the image-token case RED."""
import importlib
import json
from types import SimpleNamespace

import pytest

from tests.unit.tokenizer_facts import diffusion_config


@pytest.fixture(params=["pytorch", "triton"])
def prism(request):
    """The bindings and the profiler of one branch."""
    if request.param == "pytorch":
        pytest.importorskip("torch")
    profiler = importlib.import_module(f"neurobrix.{request.param}.prism.profiler")
    return SimpleNamespace(FlowBindings=importlib.import_module(f"neurobrix.{request.param}.prism.flow_bindings").FlowBindings,
                           PrismSolver=importlib.import_module(f"neurobrix.{request.param}.prism").PrismSolver,
                           ActivationProfiler=profiler.ActivationProfiler, InputConfig=profiler.InputConfig)


def _graph(name, syms):
    return {"component_name": name, "tensors": {}, "ops": {}, "execution_order": [],
            "symbolic_context": {"symbols": syms}}


def _container(tmp_path, guidance_input=False):
    topo = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"],
                 "loop": {"components": ["transformer"], "state_input": "hidden_states"},
                 "post_loop": ["vae"]},
        "components": {"text_encoder": {"shapes": {"input_ids": [1, 512]}},
                       "transformer": {"interface": {"inputs": ["hidden_states", "encoder_hidden_states"]
                                                     + (["guidance"] if guidance_input else [])}}},
        "connections": [{"from": "text_encoder.last_hidden_state",
                         "to": "transformer.encoder_hidden_states"}],
    }
    te = _graph("text_encoder", {"s0": {"name": "batch", "trace_value": 1, "source": "input::input_ids::dim_0"},
                                 "s1": {"name": "seq_len", "trace_value": 31, "source": "input::input_ids::dim_1"}})
    tr = _graph("transformer", {
        "s0": {"name": "batch", "trace_value": 1, "source": "input::hidden_states::dim_0"},
        "s1": {"name": "seq_len", "trace_value": 60, "source": "input::hidden_states::dim_1"},
        "s2": {"name": "seq_len", "trace_value": 31, "source": "input::encoder_hidden_states::dim_1"}})
    length = {"type": "symbol", "id": "s1", "trace": 31}
    te.update(output_tensor_ids=["out"], tensors={"out": {
        "output_name": "last_hidden_state", "shape": [1, 31, 8], "symbolic_shape": {"dims": [1, length, 8]}}})
    for name, g in (("text_encoder", te), ("transformer", tr)):
        (tmp_path / "components" / name).mkdir(parents=True)
        (tmp_path / "components" / name / "graph.json").write_text(json.dumps(g))
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {"latent_packing": None}}))
    _tokenizer(tmp_path)
    return topo, te, tr


def _tokenizer(root, max_sequence_length=512):
    """The text encoder's tokenizer_config.json (contract 2.3): the length it tokenizes a prompt to."""
    (root / "modules" / "tokenizer").mkdir(parents=True)
    (root / "modules" / "tokenizer" / "tokenizer_config.json").write_text(
        json.dumps(diffusion_config(max_sequence_length=max_sequence_length)))


def test_the_loop_denoiser_runs_the_cfg_batch_and_the_encoder_its_tokenized_length(prism, tmp_path):
    topo, te, tr = _container(tmp_path)
    ic = prism.InputConfig(batch_size=2, seq_len=None, flow=prism.FlowBindings(topo, tmp_path))
    m_te = prism.ActivationProfiler(te).build_symbol_map(ic)
    m_tr = prism.ActivationProfiler(tr).build_symbol_map(ic)
    assert m_te["s1"] == 512 and m_te["s0"] == 1          # the encoder: its length, no CFG batch
    assert m_tr["s0"] == 2                                 # the loop denoiser: the CFG batch
    assert m_tr["s2"] == 512                               # its text axis, by source
    assert m_tr["s1"] == 60                                # its image tokens NOT rebound by name


def test_a_guidance_embedding_denoiser_runs_no_cfg_batch(prism, tmp_path):
    topo, te, tr = _container(tmp_path, guidance_input=True)
    ic = prism.InputConfig(batch_size=2, seq_len=None, flow=prism.FlowBindings(topo, tmp_path))
    assert prism.ActivationProfiler(tr).build_symbol_map(ic)["s0"] == 1


def _batch(prism, topo, tr, tmp_path, split=(), **request):
    bindings = prism.FlowBindings(topo, tmp_path)
    ic = prism.InputConfig(flow=bindings.split_guidance(list(split)) if split else bindings, seq_len=None, **request)
    return prism.ActivationProfiler(tr).build_symbol_map(ic)["s0"]


@pytest.mark.parametrize("guidance_input", [True, False])
def test_a_denoiser_guided_by_two_passes_runs_the_pair_whatever_its_inputs(prism, tmp_path, guidance_input):
    """A guidance-embedding denoiser its container guides by two passes (`guidance_mode` cfg) was priced at batch 1
    while the engine ran [negative, prompt]."""
    topo, _te, tr = _container(tmp_path, guidance_input=guidance_input)
    assert _batch(prism, topo, tr, tmp_path, batch_size=2, guidance_passes=2) == 2
    assert _batch(prism, topo, tr, tmp_path, split=["transformer"], batch_size=2, guidance_passes=2) == 1
    assert _batch(prism, topo, tr, tmp_path, split=["transformer"], batch_size=6, guidance_passes=3) == 2


@pytest.mark.parametrize("guidance_input", [True, False])
def test_the_guidance_split_is_offered_when_the_request_states_its_passes(prism, tmp_path, monkeypatch, guidance_input):
    topo, _te, _tr = _container(tmp_path, guidance_input=guidance_input)
    solver = prism.PrismSolver()
    monkeypatch.setattr(solver, "_flow_topology", lambda container: topo)
    neural = [SimpleNamespace(name=n) for n in ("text_encoder", "transformer")]
    flow = prism.FlowBindings(topo, tmp_path)
    offered = lambda **request: solver._guidance_loop(prism.InputConfig(flow=flow, **request), None, neural)  # noqa: E731
    assert offered(batch_size=2, guidance_passes=2) == ["transformer"]
    assert offered(batch_size=2) == []


def test_without_a_flow_the_map_is_the_name_driven_one(prism, tmp_path):
    topo, te, tr = _container(tmp_path)
    ic = prism.InputConfig(batch_size=2, seq_len=None)
    assert prism.ActivationProfiler(te).build_symbol_map(ic)["s1"] == 31
    assert prism.ActivationProfiler(tr).build_symbol_map(ic)["s0"] == 1


def test_the_vace_control_encoder_runs_the_pair(prism, tmp_path):
    """Under the loop denoiser's declared `config.vace_control_conditioning` (contract 2.2, amendment 18) the CLI
    feeds the component the image input reaches the (inactive, reactive) pair - batch 2,
    `image_dsp.VACE_CONTROL_CLIPS` - and the plan was sized at 1 (the rebuilt VACE's encoder at 162 = 2 x 81 frames
    in its walk). No declaration, no pair. Injection: the rule removed from `overrides` -> RED."""
    topo = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder", "vae_encoder"],
                     "loop": {"components": ["transformer"]}, "post_loop": ["vae"]},
            "components": {n: {} for n in ("text_encoder", "vae_encoder", "transformer", "vae")},
            "connections": [{"from": "global.image", "to": "vae_encoder.args"}]}
    profile = tmp_path / "components" / "transformer" / "profile.json"
    profile.parent.mkdir(parents=True)
    spec = {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 2}
    profile.write_text(json.dumps({"config": {"latent_packing": None, "vace_control_conditioning": spec,
                                             "vace_layers": [0, 2]}}))
    _tokenizer(tmp_path)
    fb = prism.FlowBindings(topo, tmp_path, "m")
    enc = _graph("vae_encoder", {"s0": {"name": "batch", "source": "input::args::dim_0"},
                                 "s1": {"name": "time", "source": "input::args::dim_2"}})
    ic = prism.InputConfig(batch_size=1)
    assert fb.overrides(enc, ic) == {"s0": 2}
    assert fb.vace_control_batch("vae") is None
    profile.write_text(json.dumps({"config": {}}))
    assert fb.overrides(enc, ic) == {}


def _video_graph(name, shape_in, shape_out, sid="s1", axis_input="args"):
    return dict(_graph(name, {sid: {"name": "time", "trace_value": 3, "source": f"input::{axis_input}::dim_2"}}),
                tensors={"in": {"shape": shape_in}, "out": {"shape": shape_out}},
                input_tensor_ids=["in"], output_tensor_ids=["out"])


@pytest.mark.parametrize("references, denoised", [(0, 9), (1, 10), (2, 11)])
def test_each_vace_component_is_planned_at_its_own_length(prism, tmp_path, references, denoised):
    """A VACE request of 33 frames: its encoder reads the clip, its denoiser the clip's latent frames and one per
    reference image, its VAE the clip's latent frames, the references cut off. The references were added to the clip's
    frames as four images each: the encoder and the VAE were planned, and their chunks cut, at 37 and 10 (2026-12-27)."""
    topo = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder", "vae_encoder"],
                     "loop": {"components": ["transformer", "refiner"]}, "post_loop": ["vae"]},
            "components": {n: {} for n in ("text_encoder", "vae_encoder", "transformer", "refiner", "vae")},
            "connections": [{"from": "global.image", "to": "vae_encoder.args"}]}
    profile = tmp_path / "components" / "transformer" / "profile.json"
    profile.parent.mkdir(parents=True)
    spec = {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 2}
    profile.write_text(json.dumps({"config": {"latent_packing": None, "vace_control_conditioning": spec,
                                             "vace_layers": [0, 2]}}))
    plain = tmp_path / "components" / "refiner" / "profile.json"      # a loop component that takes no control: no reference
    plain.parent.mkdir(parents=True)
    plain.write_text(json.dumps({"config": {"latent_packing": None}}))
    _tokenizer(tmp_path)
    ic = prism.InputConfig(batch_size=1, height=480, width=832, num_frames=33, temporal_compression=4,
                           vace_num_refs=references, flow=prism.FlowBindings(topo, tmp_path, "m"))
    graphs = {"vae_encoder": _video_graph("vae_encoder", [1, 3, 9, 64, 64], [1, 16, 3, 8, 8]),
              "transformer": _video_graph("transformer", [1, 16, 3, 8, 8], [1, 16, 3, 8, 8], "s4", "hidden_states"),
              "refiner": _video_graph("refiner", [1, 16, 3, 8, 8], [1, 16, 3, 8, 8], "s4", "hidden_states"),
              "vae": _video_graph("vae", [1, 16, 3, 8, 8], [1, 3, 9, 64, 64])}
    frames = {n: next(v for k, v in prism.ActivationProfiler(g).build_symbol_map(ic).items() if k in ("s1", "s4"))
              for n, g in graphs.items()}
    assert frames == {"vae_encoder": 33, "transformer": denoised, "refiner": 9, "vae": 9}
