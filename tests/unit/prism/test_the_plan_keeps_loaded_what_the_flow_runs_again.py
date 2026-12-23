"""How often a request runs each component, and which ones a single-card plan keeps loaded, are the container's: its
loop, its decoder and head, its two denoisers by `boundary_ratio` and their roles, and the phases of its flow. No name
of a component tells it. No card, no model."""
import json
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.request_runs import MissingFact, denoiser_experts, uses_per_request
from tests.unit.decoder_facts import decoding

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
LOOP = {"components": {"encoder": {}, "wave": {"role": "denoiser"}, "wave_b": {"role": "denoiser_low_noise"}, "out": {}},
        "flow": {"type": "iterative_process", "pre_loop": ["encoder"], "loop": {"components": ["wave_b", "wave"]},
                 "post_loop": ["out"]}}
ONE = {**LOOP, "flow": {**LOOP["flow"], "loop": {"components": ["wave"]}}}
IMAGE = decoding("autoregressive_generation", "lm", components=("vision", "text_head", "image_head", "codes", "bridge", "pixels"),
                 generation={"type": "autoregressive_image", "head_component": "image_head", "embed_component": "codes",
                             "aligner_component": "bridge", "decoder_component": "pixels"},
                 vlm={"head_component": "text_head"},
                 order=["vision", "lm", "text_head", "image_head", "codes", "bridge", "pixels"])


def test_a_loop_runs_at_every_step_and_the_rest_once():
    assert uses_per_request(ONE, {"boundary_ratio": None}, 20, None) == {
        "encoder": ("once", 1), "out": ("once", 1), "wave": ("loop", 20)}
    with pytest.raises(MissingFact, match="step count"):
        uses_per_request(ONE, {"boundary_ratio": None}, None, None)


def test_two_denoisers_share_the_steps_by_their_roles():
    uses = uses_per_request(LOOP, {"boundary_ratio": 0.9}, 7, None)
    assert uses["wave"] == ("loop", 4) and uses["wave_b"] == ("loop", 3)
    assert denoiser_experts(LOOP, {"boundary_ratio": 0.9}, ["wave_b", "wave"]) == ("wave", "wave_b", 0.9)
    # two components of a loop that a creator runs both at each step
    assert uses_per_request(LOOP, {"boundary_ratio": None}, 7, None)["wave_b"] == ("loop", 7)


def test_a_ratio_that_is_not_written_and_a_loop_without_its_two_roles_are_refused_by_name():
    with pytest.raises(ContractRefusal, match="boundary_ratio"):
        uses_per_request(ONE, {}, 20, None)
    with pytest.raises(ContractRefusal, match="denoiser_low_noise"):
        uses_per_request(ONE, {"boundary_ratio": 0.9}, 20, None)
    twice = {"components": {"a": {"role": "denoiser"}, "b": {"role": "denoiser"}, "c": {"role": "denoiser_low_noise"}}}
    with pytest.raises(ContractRefusal, match="one component of role 'denoiser'"):
        denoiser_experts(twice, {"boundary_ratio": 0.9}, ["a", "b", "c"])


def test_a_decoder_and_its_head_run_at_every_token():
    speech = decoding("encoder_decoder", "words", head="scores", order=["ear", "words", "scores"], components=("ear",))
    assert uses_per_request(speech, None, None, 5) == {
        "ear": ("once", 1), "words": ("token", 5), "scores": ("token", 5)}
    with pytest.raises(MissingFact, match="token count"):
        uses_per_request(speech, None, None, None)


def test_an_image_written_code_by_code_runs_its_head_its_table_and_its_bridge_at_every_code():
    uses = uses_per_request(IMAGE, None, None, 8)
    assert {name for name, use in uses.items() if use == ("token", 8)} == {
        "lm", "text_head", "image_head", "codes", "bridge"}
    assert uses["vision"] == uses["pixels"] == ("once", 1)


def _classes(branch, topology, tmp_path, **state):
    if branch == "pytorch":
        pytest.importorskip("torch")
    from importlib import import_module
    (tmp_path / "topology.json").write_text(json.dumps(topology), encoding="utf-8")
    solver = import_module(f"neurobrix.{branch}.prism.solver").PrismSolver()
    solver._mode = "compiled" if branch == "pytorch" else "triton"
    for key, value in state.items():
        setattr(solver, key, value)
    container = SimpleNamespace(cache_path=tmp_path,
                                get_manifest=lambda: {"components": dict.fromkeys(topology["components"], {})})
    return solver._classify_lifecycle(container)


@BRANCHES
def test_what_runs_alone_and_is_released_is_transient(branch, tmp_path):
    assert _classes(branch, LOOP, tmp_path) == ({"wave", "wave_b"}, {"encoder", "out"})
    assert _classes(branch, ONE, tmp_path)[1] == {"encoder", "out"}, "the loop alone in its phase is kept"


@BRANCHES
def test_components_that_run_together_are_kept_together(branch, tmp_path):
    two = {**LOOP, "flow": {**LOOP["flow"], "post_loop": ["out", "encoder_2"]}, "components": {**LOOP["components"], "encoder_2": {}}}
    assert _classes(branch, two, tmp_path)[1] == {"encoder"}


@BRANCHES
def test_a_flow_that_declares_no_phases_and_a_component_none_names_are_kept(branch, tmp_path):
    speech = decoding("encoder_decoder", "words", head="scores", components=("ear",))
    assert _classes(branch, speech, tmp_path) == ({"words", "scores", "ear"}, set())
    unnamed = {**ONE, "components": {**ONE["components"], "spare": {}}}
    kept, transient = _classes(branch, unnamed, tmp_path)
    assert "spare" in kept and transient == {"encoder", "out"}


@BRANCHES
def test_a_served_plan_releases_nothing_until_it_falls_back_cold(branch, tmp_path):
    assert _classes(branch, LOOP, tmp_path, _serve_mode=True)[1] == set()
    assert _classes(branch, LOOP, tmp_path, _serve_mode=True, _serve_cold_fallback=True)[1] == {"encoder", "out"}


@BRANCHES
def test_the_pieces_held_between_two_tokens_are_the_decoder_s(branch, tmp_path):
    from importlib import import_module
    solver = import_module(f"neurobrix.{branch}.prism.solver").PrismSolver()
    solver._flow_topology = lambda _c: IMAGE
    assert solver._reentered_components(None) == {"lm", "text_head", "image_head", "codes", "bridge"}
    solver._flow_topology = lambda _c: LOOP
    assert solver._reentered_components(None) == set()


def test_the_two_experts_of_a_loop_are_looked_for_in_the_loop_alone():
    """A decoder the flow runs after its loop holds no denoiser role: it is not one of the two experts."""
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    roles = {"wave": "denoiser", "wave_b": "denoiser_low_noise", "spare": "denoiser"}
    flow = IterativeSteps.__new__(IterativeSteps)
    flow.ctx = SimpleNamespace(pkg=SimpleNamespace(
        topology={"flow": {"loop": {"components": ["wave", "wave_b"]}},
                  "components": {name: {"role": role} for name, role in roles.items()}},
        defaults={"boundary_ratio": 0.9}))
    assert flow._setup_dual_denoiser(list(roles), SimpleNamespace(num_train_timesteps=1000)) == {
        "high": "wave", "low": "wave_b", "boundary": 900.0}
