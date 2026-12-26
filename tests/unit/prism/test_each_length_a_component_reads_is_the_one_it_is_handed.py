"""Each length a plan sizes a component at is the one the run hands it, in both branches: the memory a decoder reads
(Whisper's 1500 frames, not the 128 rows of a prompt), the caption a denoiser reads whatever its encoder's graph names it,
and the single image a video model's encoder is given when its creator adds the empty frames to the latents."""
import importlib
import json

import pytest

from neurobrix.core.config.container_contract import ContractRefusal

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])


def _sym(symbol, built):
    return {"type": "symbol", "id": symbol, "trace": built}


def _built(dim):
    return dim if isinstance(dim, int) else dim["trace"]


def _graph(inputs, outputs, symbols):
    """`inputs` and `outputs` {name: dims}; `symbols` {id: (name, source, built value)}."""
    tensors = {f"input::{n}": {"input_name": n, "is_input": True, "shape": list(map(_built, dims)), "symbolic_shape": {"dims": dims}}
               for n, dims in inputs.items()}
    tensors.update({f"t{i}": {"output_name": n, "shape": list(map(_built, dims)), "symbolic_shape": {"dims": dims}}
                    for i, (n, dims) in enumerate(outputs.items())})
    return {"tensors": tensors, "ops": {}, "execution_order": [], "input_tensor_ids": [f"input::{n}" for n in inputs],
            "output_tensor_ids": [f"t{i}" for i in range(len(outputs))],
            "symbolic_context": {"symbols": {s: {"name": name, "source": source, "trace_value": built}
                                             for s, (name, source, built) in symbols.items()}}}


def _bindings(branch, root, topology, graphs):
    if branch == "pytorch":
        pytest.importorskip("torch")
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    (root / "runtime" / "defaults.json").write_text(json.dumps({"prompt_margin": 128}))
    made = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings(
        {"components": dict.fromkeys(graphs, {}), **topology}, root, "m")
    made._graphs.update({name: {"component_name": name, **graph} for name, graph in graphs.items()})
    return made


def _asked(branch, **request):
    return importlib.import_module(f"neurobrix.{branch}.prism").InputConfig(**request)


@BRANCHES
@pytest.mark.parametrize("fixed", [True, False], ids=["the encoder fixes it", "the graph names no length"])
def test_a_decoder_s_memory_is_its_encoder_s_not_its_prompt_s(branch, fixed, tmp_path):
    graphs = {
        "encoder": _graph({"input_features": [_sym("s0", 1), 80, 3000]}, {None: [1, 1500 if fixed else _sym("s9", 7), 8]},
                          {"s0": ("batch", "input::input_features::dim_0", 1)}),
        "decoder": _graph({"input_ids": [1, _sym("s1", 4)], "encoder_hidden_states": [_sym("s3", 5), _sym("s2", 1500), 8]}, {},
                          {"s1": ("seq_len", "input::input_ids::dim_1", 4), "s3": ("rows", "input::encoder_hidden_states::dim_0", 5),
                           "s2": ("seq_len", "input::encoder_hidden_states::dim_1", 1500)})}
    held = _bindings(branch, tmp_path, {
        "connections": [{"from": "encoder.output_0", "to": "decoder.encoder_hidden_states"}],
        "flow": {"type": "encoder_decoder", "generation": {"lm_component": "decoder", "head_component": None}}}, graphs)
    bound = held.overrides(held.graph("decoder"), _asked(branch))
    assert bound["s1"] == 128, "the prompt's rows"
    assert bound.get("s2") == (1500 if fixed else None), "no prompt's length on the memory's axis"
    assert "s3" not in bound, "how many sequences read it is no length of the encoder's"


@BRANCHES
@pytest.mark.parametrize("name,rank,read", [("last_hidden_state", 3, 300), ("caption", 3, 300), ("hidden_states_pooled", 2, None)])
def test_a_caption_is_told_by_its_rank_whatever_its_graph_names_it(branch, name, rank, read, tmp_path, monkeypatch):
    dims = [_sym("s0", 1), _sym("s1", 77), 8] if rank == 3 else [_sym("s0", 1), 8]
    graphs = {"text_encoder": _graph({"input_ids": [_sym("s0", 1), _sym("s1", 77)]}, {name: dims},
                                     {"s0": ("batch", "input::input_ids::dim_0", 1), "s1": ("seq_len", "input::input_ids::dim_1", 77)}),
              "transformer": _graph(
                  {"cap": [_sym("c0", 5), 1, _sym("c2", 77), _sym("c4", 8)], "x": [_sym("c0", 5), _sym("c3", 6)],
                   "mask": [_sym("c5", 5), _sym("c6", 77)]}, {},
                  {"c0": ("rows", "input::cap::dim_0", 5), "c2": ("seq_len", "input::cap::dim_2", 77), "c3": ("seq_len", "input::x::dim_1", 6),
                   "c4": ("width", "input::cap::dim_3", 8), "c5": ("rows", "input::mask::dim_0", 5), "c6": ("words", "input::mask::dim_1", 77)}),
              "refiner": _graph({"cap": [1, _sym("r1", 77), 8]}, {}, {"r1": ("seq_len", "input::cap::dim_1", 77)})}
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {"latent_packing": None}}))
    held = _bindings(branch, tmp_path, {
        "connections": [{"from": f"text_encoder.{name}", "to": "transformer.cap"}, {"from": "global.latents", "to": "transformer.x"},
                        {"from": f"text_encoder.{name}", "to": "refiner.cap"}],
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": ["transformer"]}}}, graphs)
    monkeypatch.setattr(type(held), "encoder_lengths", lambda self: {"text_encoder": 300})
    monkeypatch.setattr(type(held), "prompt_facts", lambda self, encoder: None)
    assert held.text_axes(None) == ({("transformer", "cap"): 300} if read else {})
    bound = held.overrides(held.graph("transformer"), _asked(branch))
    assert (bound.get("c2"), bound.get("c6")) == (read, read), "the caption's length, on its own axis and on its mask's"
    assert not {"c0", "c3", "c4", "c5"} & set(bound), "and on no other axis"


@BRANCHES
def test_a_caption_s_second_axis_is_its_length_whatever_its_symbol_is_named(branch, tmp_path, monkeypatch):
    graphs = {"text_encoder": _graph({"input_ids": [1, _sym("s1", 77)]}, {"caption": [1, _sym("s1", 77), 8]},
                                     {"s1": ("seq_len", "input::input_ids::dim_1", 77)}),
              "transformer": _graph({"cap": [1, _sym("c1", 77), 8]}, {}, {"c1": ("words", "input::cap::dim_1", 77)})}
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {"latent_packing": None}}))
    held = _bindings(branch, tmp_path, {
        "connections": [{"from": "text_encoder.caption", "to": "transformer.cap"}],
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": ["transformer"]}}}, graphs)
    monkeypatch.setattr(type(held), "encoder_lengths", lambda self: {"text_encoder": 300})
    monkeypatch.setattr(type(held), "prompt_facts", lambda self, encoder: None)
    assert held.overrides(held.graph("transformer"), _asked(branch)) == {"c1": 300}


def _video(pad, source="global.image"):
    """A video model: `encoder` reads the image beside a `control` a frame, and makes one row in four of its frames plus one
    (`keeper` as many rows as frames, plus one); `mixer` and `joiner` read what they make; `decoder` reads the latents and
    `smoother` what it makes of them; `viewer` looks at the image, which has no frames there."""
    t, name = _sym("s0", 49), {"s0": ("time", "input::pixels::dim_2", 49), "s1": ("height", "input::pixels::dim_3", 64),
                               "s2": ("time", "input::control::dim_1", 49)}
    fourth = {"type": "add", "left": {"type": "floordiv", "left": {"type": "add", "left": t, "right": -1, "trace": 48}, "right": 4, "trace": 12},
              "right": 1, "trace": 13}
    given = {"control": [1, _sym("s2", 49)], "pixels": [1, 3, t, _sym("s1", 64)]}
    z = lambda sid, built=13: _graph({"z": [1, 16, _sym(sid, built), 8]}, {None: [1, 16, _sym(sid, built), 8]},   # noqa: E731
                                     {sid: ("time", "input::z::dim_2", built)})
    graphs = {"encoder": _graph(given, {None: [1, 16, fourth, 8]}, name), "mixer": z("m0"),
              "keeper": _graph(given, {None: [1, 16, {"type": "add", "left": t, "right": 1, "trace": 50}, 8]}, name), "joiner": z("j0", 50),
              "decoder": z("d0"), "smoother": z("e0"),
              "viewer": _graph({"pixels": [1, 3, _sym("v0", 64)]}, {}, {"v0": ("height", "input::pixels::dim_2", 64)})}
    flow = {"type": "iterative_process", **({} if pad is None else {"pad_image_to_num_frames": pad})}
    ports = [(source, "encoder.pixels"), ("global.clip", "encoder.control"), ("encoder.output_0", "mixer.z"), (source, "keeper.pixels"),
             ("keeper.output_0", "joiner.z"), ("global.latents", "decoder.z"), ("decoder.output_0", "smoother.z"), (source, "viewer.pixels")]
    return {"flow": flow, "connections": [{"from": a, "to": b} for a, b in ports]}, graphs


@BRANCHES
@pytest.mark.parametrize("source", ["global.image", "global.last_image"])
def test_an_image_alone_is_one_frame_for_its_encoder_and_what_reads_it_next(branch, source, tmp_path):
    topology, graphs = _video(False, source)
    held, asked = _bindings(branch, tmp_path, topology, graphs), _asked(branch, num_frames=129, inputs=frozenset({"image"}))
    bound = {name: held.overrides(held.graph(name), asked) for name in graphs}
    assert (bound["encoder"].get("s0"), bound["mixer"].get("m0"), bound["joiner"].get("j0")) == (1, 1, 2)
    assert not {"s1", "s2"} & set(bound["encoder"]), "the frames alone, of the image alone"
    assert "d0" not in bound["decoder"] and "e0" not in bound["smoother"], "a component the image does not reach"


@BRANCHES
@pytest.mark.parametrize("source", ["global.image", "global.last_image"])
def test_a_part_of_a_video_is_its_frames_for_its_encoder_and_what_reads_it_next(branch, source, tmp_path):
    topology, graphs = _video(False, source)
    held, asked = _bindings(branch, tmp_path, topology, graphs), _asked(branch, num_frames=129, told_frames=33)
    bound = {name: held.overrides(held.graph(name), asked) for name in graphs}
    assert (bound["encoder"].get("s0"), bound["mixer"].get("m0"), bound["joiner"].get("j0")) == (33, 9, 34)
    assert "d0" not in bound["decoder"] and "e0" not in bound["smoother"], "a component the clip does not reach"


@BRANCHES
def test_a_clip_filled_behind_its_image_keeps_the_frames_of_the_request(branch, tmp_path):
    topology, graphs = _video(True)
    held, asked = _bindings(branch, tmp_path, topology, graphs), _asked(branch, num_frames=129, inputs=frozenset({"image"}))
    assert "s0" not in held.overrides(held.graph("encoder"), asked)
    assert "m0" not in held.overrides(held.graph("mixer"), asked)


@BRANCHES
def test_a_container_that_does_not_say_what_its_encoder_receives_is_refused_by_the_key(branch, tmp_path):
    topology, graphs = _video(None)
    held = _bindings(branch, tmp_path, topology, graphs)
    with pytest.raises(ContractRefusal, match="pad_image_to_num_frames"):
        held.overrides(held.graph("encoder"), _asked(branch, num_frames=129, inputs=frozenset({"image"})))
    for request in ({"num_frames": 129}, {"num_frames": 129, "inputs": frozenset({"audio"})}, {"inputs": frozenset({"image"})}):
        assert held.single_images("encoder", held.graph("encoder"), _asked(branch, **request)) == {}, "no image, or no video"
    image = _asked(branch, num_frames=129, inputs=frozenset({"image"}))
    assert held.single_images("viewer", held.graph("viewer"), image) == {}, "a view of the image has no frame to state"
