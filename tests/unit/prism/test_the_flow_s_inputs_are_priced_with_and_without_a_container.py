"""What the plan knows of a request with no container to read, no image, or a request that asks a score: the lengths the
flow's own rules give (`prism/flow_bindings.py`, both branches' twins), never a file of a container that is not there."""
import importlib
from types import SimpleNamespace

import pytest

from neurobrix.core.state.price import DEFAULT_PROMPT_MARGIN, prompt_margin_of
from tests.unit.decoder_facts import decoding
from tests.unit.vlm_container import front_end, graph_of

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
VLM = decoding("vlm", "lm", head="lm_head", components=("vision",), vlm={"vision_component": "vision"})


def _bindings(branch, topology, root=None, **request):
    return importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings(topology, root, "a model", **request)


@BRANCHES
def test_a_decoder_with_no_container_to_read_has_no_prompt_of_its_own(branch):
    assert _bindings(branch, VLM).prompt_prefill_length("lm", SimpleNamespace(seq_len=40)) is None


@BRANCHES
def test_the_prompt_is_the_request_s_or_the_margin(branch, tmp_path):
    held = _bindings(branch, VLM, tmp_path)
    assert held.prompt_prefill_length("lm", SimpleNamespace(seq_len=40)) == 40
    assert held.prompt_prefill_length("lm") == held.prompt_prefill_length("lm", SimpleNamespace(seq_len=None)) == DEFAULT_PROMPT_MARGIN
    assert held.prompt_prefill_length("vision", SimpleNamespace(seq_len=40)) is None


@BRANCHES
def test_the_head_runs_the_last_row_unless_the_request_asks_a_score(branch):
    held = _bindings(branch, VLM)
    assert held.head_rows("lm_head") == held.head_rows("lm_head", SimpleNamespace(scoring=False)) == 1
    assert held.head_rows("lm_head", SimpleNamespace(scoring=True)) is None and held.head_rows("vision") is None


@BRANCHES
@pytest.mark.parametrize("request_of", ["vision", "lm", "image_path", "video_path", "no container"])
def test_the_largest_picture_is_a_vision_tower_s_that_has_no_picture_yet(branch, request_of, tmp_path):
    """Devstral's preparation: a picture of at most 1000 pixels a side, cut to whole units of 2 patches of 14."""
    front_end(tmp_path, "devstral", size={"longest_edge": 1000})
    held = _bindings(branch, VLM, None if request_of == "no container" else tmp_path,
                     **({request_of: "seen"} if request_of.endswith("path") else {}))
    held._graphs["vision"] = graph_of({"pixel_values": ("float32", [1, 3, 8, 8])})
    seen = held.pixel_view("lm" if request_of == "lm" else "vision")
    assert seen == ({"pixel_values": (1, 3, 1008, 1008)} if request_of == "vision" else None)


@BRANCHES
def test_a_flow_with_no_container_has_no_view_and_no_picture(branch):
    fed = {**decoding("encoder_decoder", "lm"), "connections": [{"from": "global.pixel_values", "to": "encoder.pixels"}]}
    assert _bindings(branch, fed).pixel_view("encoder") is None
    assert _bindings(branch, VLM, image_path="a.png").request_visual() is None


def test_the_margin_of_no_container_is_the_defaults_own():
    assert prompt_margin_of(None, {"prompt_margin": 9}) == 9
    assert prompt_margin_of(SimpleNamespace(topology={"flow": {}}), {}) == DEFAULT_PROMPT_MARGIN
