"""Two sounds of one conversation, in both branches: the component that hears runs once a sound, each sound keeps the vectors
its own mask marks, and the plan sizes that component at the longest of them."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow.placed_prompt import SIGHT
from neurobrix.core.runtime import heard_sounds
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.flow.test_a_conversation_keeps_each_thing_where_it_was_said import _hears


@SIDES
def test_each_sound_keeps_the_vectors_its_own_mask_marks(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    if side.name == "pytorch":
        import neurobrix.pytorch.core.flow.vlm_placed as brick
        dtype, device = side.torch.float32, "cpu"
    else:
        import neurobrix.triton.flow.vlm_placed as brick
        from nbxtensor import DType
        dtype, device = DType.float32, None
    monkeypatch.setattr(brick, "sound_inputs", lambda ctx, vlm, sound: {
        "input_features": np.full((1, 3, 2), float(sound), np.float32), "input_features_mask": np.ones((1, 3), bool)})
    resolved, masks = {}, {1: [[True, False, True]], 2: [[False, True, False]]}

    def run(component, bound):
        made = bound["input_features"]
        resolved["ear.output_1"] = side.tensor(np.array(masks[int(_host(made)[0, 0, 0])]))
        return made
    flow = SimpleNamespace(run_component=run, unload_component_weights=lambda component: None, ctx=SimpleNamespace(
        persistent_mode=True, primary_device=device, compute_dtype=lambda name: dtype, pkg=SimpleNamespace(cache_path=tmp_path),
        variable_resolver=SimpleNamespace(resolved=resolved)))
    vlm = {"vision_component": None, "audio_component": "ear", "audio_projection_component": None, "audio_valid_output": 1}
    out, counts = brick.placed_vectors(flow, vlm, (), ["1", "2"])
    assert counts == [2, 1] and _host(out["audio"])[0, :, 0].tolist() == [1.0, 1.0, 2.0]


def _host(tensor):
    return np.asarray(tensor.numpy())


def test_the_part_that_hears_is_sized_at_the_longest_sound(tmp_path, monkeypatch):
    from neurobrix.core.module.audio import mel_dsp
    from neurobrix.core.runtime import input_extents, prompt_rows
    frames = {"short": 10, "long": 90}
    monkeypatch.setattr(mel_dsp, "audio_front_end", lambda root: {})
    monkeypatch.setattr(input_extents, "first_input_dims", lambda graph: None)
    monkeypatch.setattr(mel_dsp, "features_extent", lambda front, sound, declared: (1, 80, frames[sound]))
    topology = {"flow": {"type": "stt", "audio": {"input": {"modality": "audio", "variable": "global.audio"}, "stages": [{"component": "ear"}]}},
                "connections": [{"from": "global.audio", "to": "ear.features"}]}
    sized = lambda topology, heard: heard_sounds.sound_shapes(topology, tmp_path, "ear", lambda comp: {}, heard, {})   # noqa: E731
    assert sized(topology, ["short", "long"]) == sized(topology, ["long", "short"]) == {"features": (1, 80, 90)}
    monkeypatch.setattr(prompt_rows, "listened_stages", lambda t, c, g, sound: ({"ear": {"x": (1, frames[sound])}}, None))
    assert sized({"flow": {"type": "audio_llm"}}, ["short", "long"]) == sized({"flow": {"type": "audio_llm"}}, ["long", "short"]) == {"x": (1, 90)}


def test_the_command_line_plans_the_conversation_it_was_given(tmp_path, monkeypatch):
    """The plan's bindings are made over the turns the request states."""
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands import run
    model = _hears(tmp_path)
    told, names = {}, run._branch_door.names

    class Stop(Exception):
        pass

    def bindings(*args, **given):
        told.update(given)
        raise Stop
    monkeypatch.setattr(run._branch_door, "names", lambda package, module, *wanted: (
        (bindings,) if wanted == ("FlowBindings",) else names(package, module, *wanted)))
    args = create_parser().parse_args(["run", "--model", "m", "--hardware", "h"])
    args.messages = [{"role": "user", "content": "x"}]
    (tmp_path / "topology.json").write_text(json.dumps(model.topology))
    with pytest.raises(Stop):
        run.request_input_config(args, {"model_name": "m"}, "audio_llm", tmp_path)
    assert told["messages"] == args.messages


def test_the_rows_planned_count_every_sound(tmp_path, monkeypatch):
    from neurobrix.core.flow import audio_llm
    from neurobrix.core.runtime import prompt_rows
    monkeypatch.setattr(prompt_rows, "listened_stages", lambda t, c, g, sound: ({}, len(sound)))
    monkeypatch.setattr(prompt_rows, "_context", lambda *a: None)
    monkeypatch.setattr(audio_llm, "heard_prompt", lambda ctx, vectors: SimpleNamespace(ids=[0] * sum(vectors)))
    assert prompt_rows._listened_rows({}, tmp_path, None, {}, ["ab", "cde"]) == 5


@SIDES
def test_the_rows_planned_are_those_of_the_turns(side, tmp_path, monkeypatch):
    import importlib
    if side == "pytorch":
        pytest.importorskip("torch")
    bindings, told = importlib.import_module(f"neurobrix.{side}.prism.flow_bindings"), []
    monkeypatch.setattr(bindings, "prompt_rows", lambda *given: told.append(given) or 9)
    turns = [{"role": "user", "content": [{"type": "audio", "path": "a"}, {"type": "audio", "path": "b"}]}]
    assert bindings.FlowBindings({"flow": {"type": "audio_llm"}}, tmp_path, "m", messages=turns).prompt_rows({}) == 9
    assert told[0][-2:] == (["a", "b"], turns)


@SIDES
@pytest.mark.parametrize("given", [("text",), ("text", SIGHT), ("text", "audio"), ("text", SIGHT, "audio")])
def test_a_question_said_again_to_the_voice_holds_the_vectors_of_what_it_showed_and_sounded(given, side, monkeypatch):
    side = Side(side, monkeypatch)
    if side.name == "pytorch":
        from neurobrix.pytorch.core.flow.vlm import VLMEngine as engine
        dtype = side.torch.float32
    else:
        from nbxtensor import DType
        from neurobrix.triton.flow.vlm import TritonVLMEngine as engine
        dtype = DType.float32
        monkeypatch.setattr("neurobrix.triton.flow.vlm.needs_move", lambda tensor, device: False)
    rows = {SIGHT: np.full((2, 3), 7.0, np.float32), "audio": np.full((1, 3), 9.0, np.float32)}
    said = np.full((1, 1, 3), 5.0, np.float32)
    turn = SimpleNamespace(ids=[5], pieces=lambda: [(sense, 0, 1 if sense == "text" else len(rows[sense])) for sense in given])
    seen, heard = (side.tensor(rows[sense]) if sense in given else None for sense in (SIGHT, "audio"))
    posed = engine._posed(engine.__new__(engine), turn, lambda ids, **asked: side.tensor(said), seen, heard,
                          "cpu" if side.name == "pytorch" else SimpleNamespace(device=SimpleNamespace(index=0)), dtype)
    assert _host(posed)[0, :, 0].tolist() == [n for sense in given for n in
                                                                    {"text": [5.0], SIGHT: [7.0, 7.0], "audio": [9.0]}[sense]]


def test_the_answer_of_a_run_that_made_no_text_is_an_empty_text():
    from neurobrix.core.runtime.output_dispatch import text_answer
    assert text_answer({}, None) == {"text": "", "tokens": 0}
    assert text_answer({"global.transcription": "said"}, None) == {"text": "said", "tokens": 0}
