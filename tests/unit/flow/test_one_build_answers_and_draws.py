"""One container that answers about images and draws them (Janus-Pro): the request's mode picks the leg, on both branches.

The text leg is the vlm flow, the image leg the autoregressive image flow; each loads its own components, decodes its own
number of sequences and is planned for its own tokens. No card, no model."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from neurobrix.cli.commands.run import _request_decode_tokens, request_decode_bound
from neurobrix.core.flow.base import unloaded_by_request
from neurobrix.core.module.vision.input_processor import is_conditioning_image
from neurobrix.core.runtime.build_modes import build_refuses_mode
from neurobrix.core.runtime.capabilities import _modes_descriptor
from neurobrix.core.runtime.lm_facts import decode_sequences
from tests.unit.decoder_facts import decoding
from tests.unit.vlm_container import front_end, graph_of

DRAWS = {"gen_vision_model", "gen_head", "gen_embed", "gen_aligner"}
SEES = {"vision_model", "aligner"}
TOPOLOGY = {
    "components": {name: {} for name in (*DRAWS, *SEES, "language_model")},
    "flow": {
        "type": "autoregressive_generation",
        "order": sorted((*DRAWS, *SEES, "language_model")),
        "generation": {
            "type": "autoregressive_image", "decoder_component": "gen_vision_model", "lm_component": "language_model",
            "head_component": "gen_head", "embed_component": "gen_embed", "aligner_component": "gen_aligner"},
        "vlm": {"lm_component": "language_model", "head_component": None, "vision_component": "vision_model", "vision_projection_component": "aligner",
                "image_variable": "global.image", "prompt_variable": "global.prompt", "prompt_order": ["image", "text"]},
    },
}
IMAGE_KIND = {"type": "autoregressive_image"}
BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])


def _of(branch, module):
    if branch == "pytorch":
        pytest.importorskip("torch")
    return importlib.import_module(f"neurobrix.{branch}.{module}")


def test_the_build_is_offered_for_text_and_for_images(tmp_path):
    family = {"modes": {"supported": ["text", "chat", "image"], "default": "image"}}
    both = _modes_descriptor("multimodal", family, TOPOLOGY, has_vae_enc=False, root=tmp_path)
    assert both["supported"] == ["text", "chat", "image"] and both["default"] == "image"
    draws = {"flow": {"type": "autoregressive_generation", "generation": IMAGE_KIND}}
    alone = _modes_descriptor("multimodal", family, draws, has_vae_enc=False, root=tmp_path)["supported"]
    assert "text" not in alone and "image" in alone
    assert build_refuses_mode(draws, "text") is not None


def test_a_request_loads_the_components_of_its_leg():
    assert unloaded_by_request(TOPOLOGY, mode="image", served=False) == SEES
    assert unloaded_by_request(TOPOLOGY, mode="text", served=False, inputs=frozenset({"image"})) == DRAWS
    assert unloaded_by_request(TOPOLOGY, mode="text", served=False, inputs=frozenset()) == DRAWS | SEES
    assert unloaded_by_request(TOPOLOGY, mode="text", served=True) == set()


def test_only_the_image_leg_decodes_two_guided_sequences(tmp_path):
    """The image head guides by its guidance_mode and formula (uncond_plus_scale_diff, neutral at 1.0)."""
    profile = tmp_path / "components" / "gen_head" / "profile.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps({"config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}}))
    count = lambda **asked: decode_sequences(TOPOLOGY, {"guidance_scale": 5.0},
                                             {f"global.{k}": v for k, v in asked.items()}, tmp_path)
    assert (count(mode="text"), count(mode="chat"), count(mode="image")) == (1, 1, 2)
    assert count(mode="image", guidance_scale=1.0) == 1


@BRANCHES
@pytest.mark.parametrize("resolved,flow", [
    ({"global.mode": "text", "global.prompt": "hello"}, "vlm"),
    ({"global.mode": "chat", "global.image": np.zeros((1, 3, 4, 4))}, "vlm"),
    ({"global.mode": "image", "global.prompt": "a red fox"}, "autoregressive_generation")])
def test_the_mode_picks_the_flow(branch, resolved, flow):
    executor = object.__new__(_of(branch, "core.runtime.executor").RuntimeExecutor)
    executor.pkg = SimpleNamespace(topology=TOPOLOGY)
    executor.variable_resolver = SimpleNamespace(resolved=resolved)
    assert executor._detect_flow_type() == flow


@BRANCHES
@pytest.mark.parametrize("asked,flow", [({"global.pixels": 1}, "vlm"), ({"global.image_embeds": 1}, "autoregressive_generation"),
                                        ({"global.audio_path": "a.wav"}, "vlm"), ({}, "autoregressive_generation"),
                                        ({"global.messages": [{"role": "user", "content": "x"}]}, "vlm")])
def test_an_image_is_told_by_the_variable_the_container_names(branch, asked, flow):
    """A model that answers about images reads a text alone on its language model's flow."""
    executor = object.__new__(_of(branch, "core.runtime.executor").RuntimeExecutor)
    executor.pkg = SimpleNamespace(topology=decoding("vlm", "lm", vlm={"image_variable": "global.pixels"}), cache_path=None)
    executor.variable_resolver = SimpleNamespace(resolved=asked)
    assert executor._detect_flow_type() == flow


@BRANCHES
def test_a_run_is_bounded_by_the_tokens_of_its_leg(branch, tmp_path):
    front_end(tmp_path, "janus")
    picture = tmp_path / "sample.png"
    Image.new("RGB", (64, 48), (200, 100, 50)).save(picture)
    seen = {"output_tensor_ids": ["made"], "symbolic_context": {"symbols": {}}}
    for name, given in (("vision_model", {"images": ("float32", [1, 3, 384, 384])}), ("aligner", {"x": ("float32", [1, 9, 8])})):
        held = {**graph_of(given), **seen}
        held["tensors"]["made"] = {"shape": [1, 576, 8], "symbolic_shape": {"dims": [1, 576, 8]}}
        (tmp_path / "components" / name).mkdir(parents=True)
        (tmp_path / "components" / name / "graph.json").write_text(json.dumps(held))
    flow = _of(branch, "prism.flow_bindings").FlowBindings(TOPOLOGY, tmp_path, image_path=picture)
    assert flow.vision_inputs("vision_model") == {"images": (1, 3, 384, 384)}
    assert flow.vision_inputs("aligner") == {"x": (1, 576, 8)}, "the vectors the tower makes, not the build's nine"
    assert flow.vision_inputs("language_model") is None

    asked = SimpleNamespace(max_tokens=256, mode=None, prompt="hello", system="", input_image=str(picture))
    assert request_decode_bound(asked, {}, flow, "text", 630) == 630 + 256
    assert request_decode_bound(asked, {"image_size": 384, "patch_size": 16}, flow, "image", 18) == 18 + 576, "its image's tokens"
    assert _request_decode_tokens(asked, flow, "text") == 256
    assert _request_decode_tokens(asked, flow, "image") is None


def test_its_image_is_answered_about_and_conditions_nothing(tmp_path):
    assert is_conditioning_image(TOPOLOGY, tmp_path) is False
    assert is_conditioning_image({"flow": {"type": "iterative_process"}}, tmp_path) is True
