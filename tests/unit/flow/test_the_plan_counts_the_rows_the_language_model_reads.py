"""The prompt pass of a model that sees or hears is planned at the rows its language model reads: the text as the flow
writes it, and one row per vector of the image, the video or the sound (core/runtime/prompt_rows).

Before: such a request stated no length to the plan, and its language model was priced at the margin of 128 rows, where
one image alone gives gemma-4 256 of them.

Each cell runs the flow of one branch to its language model (`_vlm_walk`), counts the rows it was handed, and asks the
bindings of the same branch for their count over the same container. The listening flow is held against windows and
vectors written out here."""
from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime import heard_sounds, prompt_length, prompt_rows
from tests.unit.flow import test_a_model_hears_the_voice_it_speaks_in as voiced
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.flow._vlm_walk import APROJ, AUDIO, HEARD_COUNTS, KEPT, LM, Walk
from tests.unit.flow.test_every_tower_is_fed_at_its_own_dtype import REQUESTS, _called
from tests.unit.vlm_container import MarkTokenizer

ONE_VISUAL = [r for r in REQUESTS if len(r[1]) < 2]           # the command line gives one image or one video


def _bindings(side, walk, monkeypatch, voice=None):
    """The plan's bindings of that branch over the container the walk ran on."""
    ctx = walk.flow.ctx
    monkeypatch.setattr(prompt_length, "container_tokenizer", lambda root: walk.tokenizer)
    monkeypatch.setattr(heard_sounds, "container_defaults", lambda root: ctx.pkg.defaults)
    held = importlib.import_module(f"neurobrix.{side}.prism.flow_bindings").FlowBindings(
        ctx.pkg.topology, ctx.pkg.cache_path, "m", sound_path=walk.resolved.get("global.audio_path"), voice=voice)
    held._visuals = tuple(walk.visuals)
    if walk.creator.startswith("gemma"):                      # the last graph after the clip tells its vectors
        parts, count = [AUDIO, *([APROJ] if APROJ in walk.graphs else [])], HEARD_COUNTS[walk.creator]
        for name, rows in zip(parts, (count + 4 * (len(parts) - 1), count)):
            made = [1, rows, 4]
            held.graph(name).update(output_tensor_ids=["made"], symbolic_context={"symbols": {}})
            held.graph(name)["tensors"]["made"] = {"shape": made, "symbolic_shape": {"dims": made}}
    return held


@SIDES
@pytest.mark.parametrize("request_", ONE_VISUAL, ids=_called)
def test_the_rows_planned_are_the_rows_read(request_, side, tmp_path, monkeypatch):
    creator, visuals, sound, _ = request_
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, visuals, sound).go()
    read = walk.host("inputs_embeds").shape[1]
    # the tower of gemma marks the vectors to keep as it runs: the most it can keep is planned
    masked = KEPT.count(False) if creator == "gemma" and sound else 0
    planned = _bindings(side, walk, monkeypatch)
    assert planned.prompt_rows({"global.prompt": "say"}) == read + masked
    assert planned.prompt_rows({"global.prompt": "say it again"}) == read + masked + len(" it again")
    assert planned.prompt_rows({}) is None, "a request that asks nothing has no prompt to count"


@SIDES
@pytest.mark.parametrize("sound", [False, True], ids=["alone", "and a sound"])
def test_the_turn_that_holds_the_voice_and_the_token_that_opens_the_speech_are_counted(side, sound, tmp_path, monkeypatch):
    said = {**voiced.SPEAKS, "global.reference_audio": voiced._recording(tmp_path)}
    walk = voiced._walk(side, tmp_path, monkeypatch, said, sound=sound)
    planned = _bindings(side, walk, monkeypatch, voice=said)
    assert planned.prompt_rows({"global.prompt": "say"}) == walk.host("inputs_embeds").shape[1]


@SIDES
@pytest.mark.parametrize("sound", [True, False], ids=["after a sound", "alone"])
def test_a_request_answered_in_text_opens_its_speech_span_after_a_sound_only(side, sound, tmp_path, monkeypatch):
    walk = voiced._walk(side, tmp_path, monkeypatch, {"global.mode": "text"}, sound=sound, counts=(2,))
    planned = _bindings(side, walk, monkeypatch, voice={"global.mode": "text"})
    assert walk.read().endswith("<o>") is sound
    assert planned.prompt_rows({"global.prompt": "say"}) == walk.host("inputs_embeds").shape[1]


SYMBOL = {"type": "symbol", "id": "s0", "trace": 8}
HALF = {"type": "floordiv", "left": SYMBOL, "right": 2, "trace": 4}


def _graph(name, shape, axis, out, before=None, after=None):
    """A component that reads `before`, `name`, whose axis `axis` is a symbol, then `after`, and makes one output `out`."""
    inputs = {**(before or {}), name: shape, **(after or {})}
    return {"tensors": {**{f"input::{n}": {"input_name": n, "is_input": True, "shape": s} for n, s in inputs.items()},
                        "made": {"shape": [d if isinstance(d, int) else d["trace"] for d in out], "symbolic_shape": {"dims": out}}},
            "input_tensor_ids": [f"input::{n}" for n in inputs], "output_tensor_ids": ["made"],
            "symbolic_context": {"symbols": {"s0": {"name": "seq_len", "source": f"input::{name}::dim_{axis}", "trace_value": 8}}}}


GRAPHS = {"ear": _graph("features", [1, 8, 80], 1, [1, HALF, 3], after={"length": [1]}),
          "bridge": _graph("x", [1, 8, 6], 1, [1, SYMBOL, 16], before={"mask": [1, 9]})}
LISTENING = {"components": {"ear": {}, "bridge": {}, LM: {}},
             "connections": [{"from": "global.sound", "to": "ear.features"}, {"from": "global.sound_length", "to": "ear.length"},
                             {"from": "global.sound_mask", "to": "bridge.mask"},
                             {"from": "ear.output_0", "to": "bridge.x"}, {"from": "bridge.output_0", "to": f"{LM}.inputs_embeds"}],
             "flow": {"type": "audio_llm", "generation": {"lm_component": LM, "head_component": None},
                      "audio": {"input": {"modality": "audio", "variable": "global.sound"},
                                "stages": [{"component": "ear", "execution": "forward"},
                                           {"component": "bridge", "execution": "forward"},
                                           {"component": LM, "execution": "autoregressive"}]}}}


@pytest.fixture(params=["pytorch", "triton"])
def listening(request, tmp_path, monkeypatch):
    """The bindings of a flow that listens: 40 frames of 80, 20 vectors of 3, paired into 10 of 6 for the bridge (or, with
    `own` of its graphs, what they make). `windows`: the front end, and the windows it cuts the sound into."""
    from neurobrix.core.module.audio import mel_dsp
    defaults = {"stt_prefix_ids": [5, 6, 7], "stt_suffix_ids": [8, 9], "stt_language_text": "<{language}>", "conversation": {},
                "lm_config": {"audio_token_id": 77, "audio_start_token_id": None, "audio_end_token_id": None}}
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(defaults))
    windows = SimpleNamespace(made=None, front="whisper_mel")
    monkeypatch.setattr("neurobrix.core.flow.audio_utils.model_config_path", lambda root: root)
    monkeypatch.setattr(mel_dsp, "audio_front_end", lambda place: {"type": windows.front})
    monkeypatch.setattr(mel_dsp, "features_extent", lambda front, clip, dims: (1, dims[-1] // 2, dims[-1]))
    monkeypatch.setattr(mel_dsp, "fixed_window_mels", lambda clip, front: windows.made)
    monkeypatch.setattr(prompt_length, "container_tokenizer", lambda root: MarkTokenizer({}))
    made = importlib.import_module(f"neurobrix.{request.param}.prism.flow_bindings").FlowBindings

    def bindings(sound="a.wav", topology=LISTENING, **own):
        held = made(topology, tmp_path, "m", sound_path=sound)
        held._graphs.update({**GRAPHS, **own})
        return held
    return bindings, windows


def test_a_listening_model_is_planned_at_its_turn_and_every_vector_of_the_sound(listening):
    bindings, windows = listening
    assert bindings().prompt_rows({}) == 3 + 10 + 2
    assert bindings().prompt_rows({"global.language": "fr"}) == 3 + 10 + len("<fr>") + 2
    windows.made = np.zeros((3, 80, 40))
    assert bindings().prompt_rows({}) == 3 + 3 * 10 + 2, "the vectors of every window follow one another in the prompt"
    windows.front = "a front end that reads the sound whole"
    assert bindings().prompt_rows({}) == 3 + 10 + 2
    assert bindings(None).prompt_rows({}) is None, "a request that asks nothing has no prompt to count"


def test_a_question_to_a_listening_model_is_planned_at_its_turn_with_a_sound_or_without(listening, tmp_path, monkeypatch):
    bindings, windows = listening
    (tmp_path / "modules" / "processor").mkdir(parents=True)
    (tmp_path / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({"part_separator": ""}))
    monkeypatch.setattr(prompt_length, "container_tokenizer", lambda root: MarkTokenizer({"<sound>": 77}, {"audio": "<sound>"}))
    topology = {**LISTENING, "flow": {**LISTENING["flow"], "prompt_order": ["audio", "text"]}}
    turn = len(["<user>", *"say", "<bot>"])
    assert bindings(None, topology).prompt_rows({"global.prompt": "say"}) == turn
    assert bindings(None, topology).prompt_rows({"global.prompt": "say", "global.system": "so"}) == len("[so]") + turn
    assert bindings(topology=topology).prompt_rows({"global.prompt": "say"}) == turn + 10
    windows.made = np.zeros((3, 80, 40))
    assert bindings(topology=topology).prompt_rows({"global.prompt": "say"}) == turn + 30


def test_a_sound_read_by_one_component_alone_is_counted_at_the_vectors_that_one_makes(listening):
    bindings, _ = listening
    flow = LISTENING["flow"]
    ear, _bridge, lm = flow["audio"]["stages"]
    alone = {**LISTENING, "flow": {**flow, "audio": {**flow["audio"], "stages": [ear, lm]}}}
    assert bindings(topology=alone).prompt_rows({}) == 3 + 20 + 2


def test_each_stage_after_the_first_is_sized_at_what_the_one_before_makes(listening):
    bindings, _ = listening
    held = bindings()
    assert held.sound_inputs("ear") == {"features": (1, 40, 80)}
    assert held.sound_inputs("bridge") == {"x": [1, 10, 6]}
    assert held.sound_inputs(LM) == {}, "the language model reads its prompt, counted whole"
    assert bindings(None).sound_inputs("bridge") == {}, "a request that gives no sound"
    whole = bindings(ear=_graph("features", [1, 8, 80], 1, [1, HALF, 6], after={"length": [1]}))
    assert whole.sound_inputs("bridge") == {"x": [1, 20, 6]}, "vectors of the width the bridge reads are not paired"


@SIDES
def test_the_run_pairs_the_vectors_the_plan_counted(side, monkeypatch):
    """21 vectors of 3 become the 10 of 6 the bridge reads, the odd one left out; vectors of its width go as they are."""
    if side == "pytorch":
        make = pytest.importorskip("torch").from_numpy
        from neurobrix.pytorch.core.flow.audio_llm import AudioLLMEngine as engine
    else:
        import neurobrix.triton.flow.audio_llm as module
        engine, make = module.TritonAudioLLMEngine, np.asarray
        monkeypatch.setattr(module, "Tensor", np.ndarray)                # the library slices a tensor on a card
    flow, made = object.__new__(engine), np.arange(63, dtype=np.float32).reshape(1, 21, 3)
    for vectors, handed in ((made, made[:, :20].reshape(1, 10, 6)), (made.reshape(3, 21)[:, :18].reshape(3, 3, 6),) * 2):
        resolved = {"ear.output_0": make(vectors.copy())}
        flow.ctx = SimpleNamespace(pkg=SimpleNamespace(topology=LISTENING), variable_resolver=SimpleNamespace(resolved=resolved),
                                   executors={"bridge": SimpleNamespace(_dag=GRAPHS["bridge"])})
        flow._reshape_output_for_connections("ear")
        assert np.array_equal(np.asarray(resolved["ear.output_0"]), handed)


def test_a_model_that_neither_sees_nor_hears_counts_nothing_here(tmp_path):
    assert prompt_rows.prompt_rows({"flow": {"type": "autoregressive"}}, tmp_path, None, {"global.prompt": "say"}, (), ()) is None


def test_the_text_of_a_question_is_written_by_the_block_that_describes_the_prompt_and_a_sound_alone_has_none(listening, tmp_path):
    (tmp_path / "modules" / "processor").mkdir(parents=True)
    (tmp_path / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({"part_separator": ""}))
    defaults = tmp_path / "runtime" / "defaults.json"
    defaults.write_text(json.dumps({**json.loads(defaults.read_text()), "prompt_template": None}))
    tokenizer = MarkTokenizer({"<sound>": 77}, {"audio": "<sound>"})
    ears = {**LISTENING, "flow": {**LISTENING["flow"], "prompt_order": ["audio", "text"]}}
    eyes = {**LISTENING, "flow": {"type": "vlm", "vlm": {"prompt_order": ["audio", "text"]}}}
    text = lambda topology, **asked: prompt_rows.prompt_text(  # noqa: E731
        topology, tmp_path, tokenizer, {f"global.{name}": said for name, said in asked.items()})
    assert text(ears, audio_path="a.wav") == ""
    for topology in (ears, eyes):
        assert text(topology, prompt="say") == "<user>say<bot>"
        assert text(topology, prompt="say", audio_path="a.wav") == "<user><|nbx audio 0|>say<bot>"
    assert text(eyes, audio_path="a.wav") == "<user><|nbx audio 0|><bot>", "a model that sees too is asked to answer the sound"
