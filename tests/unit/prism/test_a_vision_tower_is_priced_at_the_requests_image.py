"""A vision-language model's vision tower is priced at the request's image, not at its build's.

The image reaches the tower as its creator prepares it (`visual.read_visual`): the pixels, and the arrays whose VALUES
bind the tower's symbols - a grid, or the sizes in patches. With no rule for them every symbol took its build extent:
a tower built on a 5 x 46 x 74 grid (17 020 patches) was priced at 9.65 GiB of activations for a 448 x 448 image of
1 024 patches, and its plan was refused on a 16 GB card (2026-10-14).

What this test does if the code is wrong: the binding cells fail when the rows, the grid or the sizes are not the request
image's; the no-image cell when a request without an image binds anything; the other-component cell when the rule
reaches a component that is not the vision tower. Both branches."""
import importlib
import json

import numpy as np
import pytest
from PIL import Image

from neurobrix.core.module.vision.visual import Visual, VisualGroup, VisualPass
from tests.unit.vlm_container import front_end

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
#: creator -> its tower's inputs {name: (dtype, build shape)}, {symbol: (source, build value, the 448 x 448 image's)}
TOWERS = {
    "ming": ({"hidden_states": ("float16", [17020, 1176]), "grid_thw": ("int64", [1, 3])},
             {"s0": ("hidden_states::dim_0", 17020, 1024), "s1": ("grid_thw::val_0", 5, 1),
              "s2": ("grid_thw::val_1", 46, 32), "s3": ("grid_thw::val_2", 74, 32)}),
    "minicpm": ({"all_pixel_values": ("float16", [1, 14, 588]), "patch_attention_mask": ("bool", [1, 1, 1000]),
                 "tgt_sizes": ("int32", [1, 2])},
                {"s0": ("patch_attention_mask::dim_2", 1000, 1024), "s1": ("tgt_sizes::val_0", 40, 32),
                 "s2": ("tgt_sizes::val_1", 25, 32)}),
}


def _bindings(branch, root, creator, image=True):
    """(the bindings of a request over the container of `creator`, its tower's graph)"""
    if branch == "pytorch":
        pytest.importorskip("torch")
    inputs, symbols = TOWERS[creator]
    names = {source: symbol for symbol, (source, _, _) in symbols.items()}
    dag = {"component_name": "vision", "tensors": {f"input::{name}": {
        "input_name": name, "is_input": True, "dtype": dtype, "shape": shape,
        "symbolic_shape": {"dims": [{"type": "symbol", "id": names[f"{name}::dim_{i}"], "trace": n} if f"{name}::dim_{i}" in names
                                    else n for i, n in enumerate(shape)]}}
        for name, (dtype, shape) in inputs.items()},
        "symbolic_context": {"expressions": {}, "symbols": {
            s: {"name": source.replace("::", "_"), "trace_value": built, "source": f"input::{source}"}
            for s, (source, built, _) in symbols.items()}}}
    path = root / "components" / "vision" / "graph.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dag))
    front_end(root, creator)
    picture = root / "picture.png"
    Image.fromarray(np.full((448, 448, 3), 90, np.uint8)).save(picture)
    topology = {"components": {"vision": {}, "lm": {}}, "connections": [],
                "flow": {"type": "vlm", "vlm": {"vision_component": "vision", "lm_component": "lm", "head_component": None,
                                                "image_variable": "global.image"},
                         "generation": {"lm_component": "lm", "head_component": None}}}
    flow = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings
    return flow(topology, root, creator, image_path=str(picture) if image else None), dag


@BRANCHES
@pytest.mark.parametrize("creator", sorted(TOWERS))
def test_the_tower_binds_the_request_image_s_patches_and_grid(branch, creator, tmp_path):
    bindings, dag = _bindings(branch, tmp_path, creator)
    assert bindings.overrides(dag, None) == {s: asked for s, (_, _, asked) in TOWERS[creator][1].items()}


@BRANCHES
def test_a_tower_is_handed_the_shape_of_the_pixels_and_the_values_beside_them(branch, tmp_path):
    bindings, _ = _bindings(branch, tmp_path, "minicpm")
    fed = bindings.vision_inputs("vision")
    assert sorted(fed) == ["all_pixel_values", "patch_attention_mask", "tgt_sizes"]
    assert fed["all_pixel_values"] == (1, 1024, 588) and fed["tgt_sizes"].tolist() == [[32, 32]]


@BRANCHES
def test_the_largest_run_of_the_tower_prices_it(branch, tmp_path, monkeypatch):
    bindings, _ = _bindings(branch, tmp_path, "minicpm")
    whole, = bindings.request_visuals()
    small = whole.passes[0]._replace(pixels=np.zeros((1, 4, 588), np.float32), places=np.array([[2, 2]]),
                                     mask=np.ones((1, 1, 4), bool))
    monkeypatch.setattr(type(bindings), "request_visuals", lambda self: (whole._replace(passes=(small, *whole.passes, small)),))
    assert bindings.vision_inputs("vision")["tgt_sizes"].tolist() == [[32, 32]]


def _made(rows, born=False):
    """A tower's graph that turns `n` patches into `rows` vectors of width 6; `born`: a length its own mask gives."""
    n = {"type": "symbol", "id": "s0", "trace": 36}
    symbols = {"s0": {"name": "patches", "source": "input::pixels::dim_1", "trace_value": 36},
               **({"k": {"name": "kept", "source": "op::7::out_0::dim_0", "trace_value": 9}} if born else {})}
    return {"component_name": "vision", "output_tensor_ids": ["made"], "symbolic_context": {"symbols": symbols}, "tensors": {
        "input::pixels": {"input_name": "pixels", "is_input": True, "dtype": "float32", "shape": [1, 36, 3], "symbolic_shape": {"dims": [1, n, 3]}},
        "made": {"shape": [9, 6], "symbolic_shape": {"dims": [rows(n), 6]}}}}


@BRANCHES
@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("tower,rows", [
    (_made(lambda n: {"type": "floordiv", "left": n, "right": 4, "trace": 9}), 10),
    (_made(lambda n: {"type": "symbol", "id": "k", "trace": 9}, born=True), 8)], ids=["told by its graph", "kept by its mask"])
def test_a_projection_is_sized_at_the_vectors_of_the_largest_pass(branch, rank, tower, rows, tmp_path):
    """Two passes, of 20 and of 40 patches, fill 16 places of the prompt: a quarter of the larger, or a half of the places
    where the tower learns its count as it runs."""
    bindings, _ = _bindings(branch, tmp_path, "ming")
    bindings.flow["vlm"]["vision_projection_component"] = "bridge"
    bindings._graphs.update(vision=tower, bridge={"tensors": {"input::x": {
        "input_name": "x", "is_input": True, "dtype": "float32", "shape": [1, 9, 6][-rank:]}}})
    bindings._visuals = (Visual("image", tuple(VisualPass(np.zeros((1, n, 3), np.float32)) for n in (20, 40)), (VisualGroup((7, 9)),), {}),)
    assert bindings.vision_inputs("bridge") == {"x": (1, rows, 6)[-rank:]}


@BRANCHES
def test_a_request_without_an_image_and_another_component_bind_nothing(branch, tmp_path):
    bindings, _ = _bindings(branch, tmp_path, "ming")
    assert bindings.vision_inputs("lm") is None
    bindings, _ = _bindings(branch, tmp_path / "text", "ming", image=False)
    assert bindings.vision_inputs("vision") is None
