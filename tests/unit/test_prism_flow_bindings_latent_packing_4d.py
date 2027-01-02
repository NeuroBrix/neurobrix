"""The plan of a denoiser of a packed 4D latent binds EVERY input to the request, its position ids among them.

The run packs the latent and synthesizes `img_ids` (one id per packed token) and `txt_ids` (one per text token) at the
request's lengths (`guidance_conditioning_spec`). `FlowBindings.packed_denoiser_inputs` gave the latent and the text
their request lengths and left both ids at the build's: FLUX.1-dev served at 1024x1024 multiplied a sequence of
4 096 + 512 = 4 608 tokens by rotary tables of 4 488 + 511 = 4 999, and the plan was refused (`PlanNotComputable`,
2027-01-01). The Triton plan, which broadcasts no shape there, priced the two lengths in one graph and said nothing.

The graph below has the same knot as the real one: ids joined text first, multiplied with states joined text first, both transposed
(the compiled plan asks PyTorch how the product of two values that do not lie row-major lies: that is where it refused).
Injections, each RED on both branches: the ids left out of the packed inputs; `txt_ids` at the image's length;
`img_ids` at the text's."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.resolution import guidance_conditioning_spec as spec
from tests.unit.tokenizer_facts import diffusion_config

BUILD_IMAGE, BUILD_TEXT = 4488, 511             # the lengths the graph was built at
TEXT = 512                                      # the length the run tokenizes a prompt to
PACKING = {"packed": True, "patch_size": 2, "packed_rank": 3, "pos_id_layout": "txt_ids_3ch_zero"}
SIZES = [(512, 512), (1024, 1024), (832, 1248), (528, 544)]


@pytest.fixture(params=["pytorch", "triton"])
def prism(request):
    if request.param == "pytorch":
        pytest.importorskip("torch")
    profiler = importlib.import_module(f"neurobrix.{request.param}.prism.profiler")
    return SimpleNamespace(FlowBindings=importlib.import_module(f"neurobrix.{request.param}.prism.flow_bindings").FlowBindings,
                           ActivationProfiler=profiler.ActivationProfiler, InputConfig=profiler.InputConfig)


def _graph(name, inputs, ops=(), made=(), outputs=()):
    """A graph of `inputs` {name: [(extent, symbol name or None)]}: one symbol per open axis, as a container records them."""
    symbols, tensors = {}, {}
    for inp, axes in inputs.items():
        dims = []
        for axis, (extent, symbol) in enumerate(axes):
            if symbol is None:
                dims.append(extent)
                continue
            sid = f"s{len(symbols)}"
            symbols[sid] = {"name": symbol, "trace_value": extent, "source": f"input::{inp}::dim_{axis}"}
            dims.append({"type": "symbol", "id": sid, "trace": extent})
        tensors[f"input::{inp}"] = {"input_name": inp, "shape": [e for e, _ in axes], "dtype": "float16",
                                    "symbolic_shape": {"dims": dims}}
    tensors.update(made)
    return {"component_name": name, "tensors": tensors, "symbolic_context": {"symbols": symbols},
            "ops": {op["op_uid"]: op for op in ops}, "execution_order": [op["op_uid"] for op in ops],
            "output_tensor_ids": list(outputs)}


def _axes(rank, tokens, width, name="seq_len"):
    return ([(1, "batch")] if rank == 3 else []) + [(tokens, name), (width, None)]


def _op(uid, kind, inputs, output, args):
    return {"op_uid": uid, "op_type": kind, "input_tensor_ids": inputs, "output_tensor_ids": [output],
            "attributes": {"args": args, "kwargs": {}}}


def _ref(tid):
    return {"type": "tensor", "tensor_id": tid}


def _denoiser(ids_rank, width):
    graph = _graph("transformer", {
        "hidden_states": _axes(3, BUILD_IMAGE, 64), "timestep": [(1, "batch")], "guidance": [(1, "batch")],
        "pooled_projections": [(1, "batch"), (768, None)], "encoder_hidden_states": _axes(3, BUILD_TEXT, 64),
        "txt_ids": _axes(ids_rank, BUILD_TEXT, width), "img_ids": _axes(ids_rank, BUILD_IMAGE, width)})
    symbol = {info["source"]: {"type": "symbol", "id": sid, "trace": info["trace_value"]}
              for sid, info in graph["symbolic_context"]["symbols"].items()}
    axis = ids_rank - 2

    def joined(text, image, where):
        return {"type": "add", "left": symbol[f"input::{text}::dim_{where}"],
                "right": symbol[f"input::{image}::dim_{where}"], "trace": BUILD_TEXT + BUILD_IMAGE}

    states, ids = joined("encoder_hidden_states", "hidden_states", 1), joined("txt_ids", "img_ids", axis)
    total = BUILD_TEXT + BUILD_IMAGE
    lead = [1] if ids_rank == 3 else []

    def made(dims, shape):
        return {"shape": shape, "dtype": "float16", "symbolic_shape": {"dims": dims}}

    graph["tensors"].update({
        "states": made([1, states, 64], [1, total, 64]), "ids": made([*lead, ids, width], [*lead, total, width]),
        "angle": made([*lead, ids, 1], [*lead, total, 1]), "turned": made([1, 64, states], [1, 64, total]),
        "lanes": made([1, 64, states], [1, 64, total]), "angles": made([*lead, 1, ids], [*lead, 1, total])})
    ops = [_op("cat_states", "aten::cat", ["input::encoder_hidden_states", "input::hidden_states"], "states",
               [[_ref("input::encoder_hidden_states"), _ref("input::hidden_states")], 1]),
           _op("cat_ids", "aten::cat", ["input::txt_ids", "input::img_ids"], "ids",
               [[_ref("input::txt_ids"), _ref("input::img_ids")], axis]),
           _op("angle", "aten::sum", ["ids"], "angle", [_ref("ids"), [-1], True]),
           _op("lanes", "aten::transpose", ["states"], "lanes", [_ref("states"), 1, 2]),
           _op("angles", "aten::transpose", ["angle"], "angles", [_ref("angle"), -2, -1]),
           _op("turn", "aten::mul", ["lanes", "angles"], "turned", [_ref("lanes"), _ref("angles")])]
    return {**graph, "ops": {o["op_uid"]: o for o in ops}, "execution_order": [o["op_uid"] for o in ops],
            "output_tensor_ids": ["turned"]}


def _container(root, ids_rank=3, layout="txt_ids_3ch_zero", text_fed=True):
    width = 4 if layout == "txt_ids_4ch_sequence" else 3
    denoiser = _denoiser(ids_rank, width)
    encoder = _graph("text_encoder", {"input_ids": [(1, "batch"), (BUILD_TEXT, "seq_len")]}, outputs=["out"], made={
        "out": {"output_name": "last_hidden_state", "shape": [1, BUILD_TEXT, 64], "dtype": "float16",
                "symbolic_shape": {"dims": [1, {"type": "symbol", "id": "s1", "trace": BUILD_TEXT}, 64]}}})
    vae = _graph("vae", {"z": [(1, "batch"), (16, None), (5, "height"), (7, "width")]})
    for name, graph in (("transformer", denoiser), ("text_encoder", encoder), ("vae", vae)):
        (root / "components" / name).mkdir(parents=True)
        (root / "components" / name / "graph.json").write_text(json.dumps(graph))
    (root / "components" / "transformer" / "profile.json").write_text(
        json.dumps({"config": {"latent_packing": {**PACKING, "pos_id_layout": layout}}}))
    (root / "modules" / "tokenizer").mkdir(parents=True)
    (root / "modules" / "tokenizer" / "tokenizer_config.json").write_text(
        json.dumps(diffusion_config(max_sequence_length=TEXT)))
    inputs = {t["input_name"]: t["shape"] for t in denoiser["tensors"].values() if t.get("input_name")}
    topology = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "post_loop": ["vae"],
                 "loop": {"components": ["transformer"], "state_input": "hidden_states"}},
        "components": {"text_encoder": {}, "vae": {},
                       "transformer": {"interface": {"inputs": list(inputs)}, "shapes": inputs}},
        "connections": [{"from": "text_encoder.last_hidden_state", "to": "transformer.encoder_hidden_states"}]
        if text_fed else []}
    return topology, denoiser


def _request(prism, root, topology, height, width):
    return prism.InputConfig(batch_size=1, height=height, width=width, vae_scale=8,
                             flow=prism.FlowBindings(topology, root, "m"))


def _run_ids(topology, height, width):
    """The shapes of the ids the RUN builds for this request, by the functions it calls."""
    shapes = topology["components"]["transformer"]["shapes"]
    packing = {**PACKING, "pos_id_layout": "txt_ids_4ch_sequence" if shapes["txt_ids"][-1] == 4 else "txt_ids_3ch_zero"}
    img = spec.build_img_ids_array(shapes["img_ids"], packing, height // 8, width // 8)
    states = np.broadcast_to(np.float32(0), (1, TEXT, 64))
    txt = spec.text_position_ids(topology, packing, SimpleNamespace(get=lambda _name, default=None: states))
    return {"img_ids": list(img.shape), "txt_ids": list(txt.shape)}


@pytest.mark.parametrize("ids_rank,layout", [(3, "txt_ids_3ch_zero"), (2, "txt_ids_3ch_zero"), (3, "txt_ids_4ch_sequence")])
@pytest.mark.parametrize("height,width", SIZES)
def test_every_input_of_the_denoiser_has_the_shape_the_run_gives_it(prism, tmp_path, height, width, ids_rank, layout):
    topology, graph = _container(tmp_path, ids_rank, layout)
    request = _request(prism, tmp_path, topology, height, width)
    tokens = (height // 16) * (width // 16)
    flow = request.flow
    got = flow.packed_denoiser_inputs("transformer", graph, request, flow.text_axes(request))
    assert got == {"hidden_states": [1, tokens, 64], "encoder_hidden_states": [1, TEXT, 64], "timestep": [1],
                   "guidance": [1], "pooled_projections": [1, 768], **_run_ids(topology, height, width)}
    assert got["img_ids"][-2] == tokens and got["txt_ids"][-2] == TEXT


@pytest.mark.parametrize("ids_rank", [2, 3])
@pytest.mark.parametrize("height,width", SIZES)
def test_the_denoiser_is_priced_at_one_sequence_length(prism, tmp_path, height, width, ids_rank):
    """4 608 tokens against 4 999 at 1024x1024 before: refused by the compiled plan, mispriced by the Triton one."""
    topology, graph = _container(tmp_path, ids_rank)
    request = _request(prism, tmp_path, topology, height, width)
    profiler = prism.ActivationProfiler(graph)
    assert profiler.estimate_peak_memory(request, dtype_bytes=2, placement_floor=True).peak_bytes > 0
    bound = profiler.build_symbol_map(request, placement_floor=True)
    lengths = {info["source"].split("::")[1]: bound[sid] for sid, info in graph["symbolic_context"]["symbols"].items()
               if info["name"] == "seq_len"}
    tokens = (height // 16) * (width // 16)
    assert lengths == {"hidden_states": tokens, "img_ids": tokens, "encoder_hidden_states": TEXT, "txt_ids": TEXT}
    assert all(bound[sid] == 1 for sid, info in graph["symbolic_context"]["symbols"].items() if info["name"] == "batch")


def test_a_denoiser_that_takes_no_ids_is_given_none():
    assert spec.packed_position_ids_shapes({"hidden_states": [1, 9, 64]}, 9, None, PACKING) == {}


def test_text_ids_with_no_text_states_are_refused_by_name(prism, tmp_path):
    topology, graph = _container(tmp_path, text_fed=False)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*txt_ids"):
        prism.ActivationProfiler(graph).build_symbol_map(_request(prism, tmp_path, topology, 1024, 1024))
