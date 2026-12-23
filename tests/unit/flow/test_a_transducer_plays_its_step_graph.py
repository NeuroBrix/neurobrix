"""A transducer's search over its two graphs, in both branches, beside the creator's own loop quoted below (NVIDIA/NeMo
@e938df32 rnnt_greedy_decoding.py L2529-L2606): one token and one frame at a time, a state and its row kept through a
blank, the sound searched whole. The names, the state ranks and the search's numbers are the container's.

What it does if the code is wrong: a state replaced on a blank, a stale row after a token, the wrong output fed to a
state, a duration read in the tokens' scores, one frame too many after a full frame: other tokens. A plan that sizes the
encoder at its build's length, or the decoder at more than one step, is caught by the last cells."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import transducer as T
from tests.unit.host_tensor import HostTensor

BLANK, DURATIONS, WIDTH, HIDDEN = 6, [0, 1, 2], 5, 4
STAGES = [
    {"component": "ears", "execution": "forward", "length_output": 1},
    {"component": "memory", "execution": "rnnt_greedy", "token_input": "last", "states": {"cell": 2, "short": 1},
     "joint_component": "scorer", "joint_inputs": {"encoder": "frame", "decoder": "row"}},
    {"component": "scorer", "execution": "rnnt_joint"}]
FLOW = {"type": "rnnt", "audio": {"input": {"modality": "audio", "variable": "global.input_features"}, "stages": STAGES}}
DEFAULTS = {"blank_id": BLANK, "tdt_durations": DURATIONS, "num_tdt_durations": 3, "max_symbols_per_step": 3}


class Net:
    """A decoder of two states and a joint network, in numpy."""

    def __init__(self, seed):
        draw = np.random.default_rng(seed).normal
        self.table = draw(size=(BLANK + 1, HIDDEN)).astype(np.float32)
        self.frames = draw(size=(1, WIDTH, 9)).astype(np.float32)
        self.mix = draw(size=(WIDTH, HIDDEN)).astype(np.float32)
        self.out = 2 * draw(size=(BLANK + 1 + len(DURATIONS), HIDDEN)).astype(np.float32)

    def step(self, token, cell, short):
        cell = np.tanh(0.5 * cell + self.table[token])
        short = np.tanh(short - cell)
        return cell * short, cell, short

    def joint(self, frame, row):
        return self.out @ np.tanh(frame @ self.mix + row)


def creators_tokens(net, frames):
    """NeMo's loop on one sound: `last_token`, `dec_state` of the hypothesis, the step run anew at every pass."""
    tokens, last, state, time_idx = [], BLANK, (np.zeros(HIDDEN, np.float32),) * 2, 0
    while time_idx < frames:
        need_loop, symbols_added = True, 0
        while need_loop and symbols_added < 3:
            row, *hidden_prime = net.step(last, *state)
            logits = net.joint(net.frames[0, :, time_idx], row)
            skip = DURATIONS[int(np.argmax(logits[-3:]))]
            k = int(np.argmax(logits[:-3]))
            if k != BLANK:
                tokens.append(k)
                state, last = hidden_prime, k
            symbols_added += 1
            time_idx += skip
            need_loop = skip == 0
        if symbols_added == 3:
            time_idx += 1
    return tokens


def _input(name, *dims):
    return {"input_name": name, "shape": [7 if d is None else d for d in dims],
            "symbolic_shape": {"dims": [{"type": "symbol", "id": f"s{i}", "trace": 7} if d is None else d
                                        for i, d in enumerate(dims)]}}


def _dag(inputs, outputs, component="memory"):
    symbols = {dim["id"]: {"name": "batch", "source": f"input::{one['input_name']}::dim_{i}", "trace_value": 7}
               for one in inputs for i, dim in enumerate(one["symbolic_shape"]["dims"]) if isinstance(dim, dict)}
    return {"component_name": component, "ops": {}, "execution_order": [],
            "tensors": {**{f"input::{one['input_name']}": one for one in inputs}, **{name: {} for name in outputs}},
            "input_tensor_ids": [f"input::{one['input_name']}" for one in inputs], "output_tensor_ids": list(outputs),
            "symbolic_context": {"symbols": symbols, "expressions": {}}}


MEMORY = _dag([_input("last", None, None), _input("short", 2, None, 2), _input("cell", 2, None, 2)], ["r", "s", "c"])
SCORER = _dag([_input("frame", None, WIDTH, None), _input("row", None, HIDDEN, None)], ["scores"], "scorer")


def _engine(branch, net, monkeypatch, told=9, persistent=False):
    if branch == "pytorch":
        import torch
        from neurobrix.pytorch.core.flow import rnnt as module
        cls, made, numbers = module.RNNTEngine, torch.from_numpy, lambda t: t.numpy()
        dtype, device = torch.float32, "cpu"
    else:
        from neurobrix.triton.flow import logits_head, rnnt as module
        cls, made, numbers = module.TritonRNNTEngine, HostTensor, lambda t: t.array
        dtype, device = "float32", "cuda:0"
        monkeypatch.setattr(module, "Tensor", HostTensor)
        monkeypatch.setattr(logits_head, "transfer_tensor", lambda t, place: t)
    ran = {"memory": 0, "scorer": 0, "loaded": [], "gone": [], "released": []}
    monkeypatch.setattr(module, "release_flow_memory", ran["released"].append)

    def memory(fed):
        ran["memory"] += 1
        assert sorted(fed) == ["cell", "last", "short"] and fed["last"].shape == (1, 1)
        assert numbers(fed["last"]).dtype == np.int64 and tuple(fed["cell"].shape) == (2, 1, 2)
        cell, short = (numbers(fed[name]).reshape(-1) for name in ("cell", "short"))
        row, cell, short = net.step(int(numbers(fed["last"])[0, 0]), cell, short)
        return {"c": made(cell.reshape(2, 1, 2)), "r": made(row.reshape(1, HIDDEN, 1)), "s": made(short.reshape(2, 1, 2))}

    def scorer(fed):
        ran["scorer"] += 1
        assert tuple(fed["frame"].shape) == (1, WIDTH, 1) and tuple(fed["row"].shape) == (1, HIDDEN, 1)
        return {"scores": made(net.joint(numbers(fed["frame"])[0, :, 0], numbers(fed["row"])[0, :, 0])[None, None, None])}

    resolved = {}
    engine = cls.__new__(cls)
    engine.ctx = SimpleNamespace(
        variable_resolver=SimpleNamespace(resolved=resolved, resolve_all=lambda: resolved), persistent_mode=persistent,
        primary_device=device, compute_dtype=lambda name: dtype, pkg=SimpleNamespace(topology={"flow": FLOW}, defaults=DEFAULTS),
        executors={"memory": SimpleNamespace(run=memory, dag=MEMORY, device=device),
                   "scorer": SimpleNamespace(run=scorer, dag=SCORER, device=device)})
    engine._read_sound = lambda audio, stages: ran.update(sound=(audio is FLOW["audio"], stages))
    engine._write_text = lambda: resolved.update({"global.transcription": list(resolved["global.generated_token_ids"])})
    engine._ensure_weights_loaded = ran["loaded"].append
    engine._unload_component_weights = ran["gone"].append
    engine._execute_component = lambda name, phase, step: resolved.update(
        {f"{name}.output_0": made(net.frames.copy()), f"{name}.output_1": np.array([told])})
    return engine, ran


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_tokens_are_the_creators(branch, monkeypatch):
    lengths = set()
    for seed in range(40):
        net = Net(seed)
        engine, ran = _engine(branch, net, monkeypatch, told=7)
        told = engine.execute()
        expected = creators_tokens(net, 7)
        assert told["global.generated_token_ids"] == told["global.transcription"] == expected, seed
        assert ran["memory"] <= len(expected) + 1 <= ran["scorer"] + 1        # a blank runs no decoder step again
        lengths.add(len(expected))
    assert ran["sound"] == (True, [STAGES[0]]) and min(lengths) < 3 and max(lengths) > 7
    assert ran["loaded"] == ran["gone"] == ["ears", "memory", "scorer"]
    assert ran["released"] == [engine.ctx.primary_device]


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_served_transducer_keeps_its_weights(branch, monkeypatch):
    engine, ran = _engine(branch, Net(0), monkeypatch, persistent=True)
    engine.execute()
    assert ran["loaded"] and not ran["gone"]


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("rank", [0, 3, -1])
def test_a_state_fed_by_the_row_or_by_no_output_is_refused(rank, branch, monkeypatch):
    engine, _ = _engine(branch, Net(0), monkeypatch)
    stages = [STAGES[0], {**STAGES[1], "states": {"cell": rank, "short": 1}}, STAGES[2]]
    engine.ctx.pkg.topology = {"flow": {**FLOW, "audio": {**FLOW["audio"], "stages": stages}}}
    with pytest.raises(RuntimeError, match=rf"'memory' gives 3 outputs, the container feeds its states from \{{'cell': {rank}\}}"):
        engine.execute()


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_silent_encoder_is_refused(branch, monkeypatch):
    engine, _ = _engine(branch, Net(0), monkeypatch)
    engine._execute_component = lambda name, phase, step: None
    with pytest.raises(RuntimeError, match="'ears' gave no vectors"):
        engine.execute()


@pytest.mark.parametrize("branch, read, write", [
    ("pytorch", "preprocess_audio_input", "postprocess_text_output"),
    ("triton", "preprocess_audio_input_np", "postprocess_text_output_np")])
def test_each_branch_reads_the_sound_and_writes_the_text_through_its_own_bricks(branch, read, write, monkeypatch):
    engine, _ = _engine(branch, Net(0), monkeypatch)
    del engine._read_sound, engine._write_text
    import sys
    module, called = sys.modules[type(engine).__module__], []
    monkeypatch.setattr(module, read, lambda *given: called.append(given))
    monkeypatch.setattr(module, write, lambda *given: called.append(given))
    engine.execute()
    assert called == [(engine.ctx, FLOW["audio"], [STAGES[0]]), (engine.ctx,)]


@pytest.mark.parametrize("module", ["neurobrix.pytorch.core.flow.audio_utils", "neurobrix.triton.core.flow.audio_utils"])
def test_tokens_with_no_tokenizer_to_write_them_are_refused(module):
    import importlib
    write = importlib.import_module(module).postprocess_text_output
    resolved = {}
    ctx = SimpleNamespace(variable_resolver=SimpleNamespace(resolved=resolved), modules={})
    write(ctx)                                                             # no tokens: no text to write
    resolved["global.generated_token_ids"] = [1, 2]
    with pytest.raises(RuntimeError, match="no tokenizer"):
        write(ctx)


def _without(key, inside=None):
    stages = json.loads(json.dumps(STAGES))
    (stages[1] if inside is None else stages[1][inside]).pop(key)
    return {"type": "rnnt", "audio": {"stages": stages}}


@pytest.mark.parametrize("flow, named", [
    (_without("token_input"), "token_input"), (_without("states"), "states"), (_without("joint_component"), "joint_component"),
    (_without("joint_inputs"), "joint_inputs"), (_without("encoder", "joint_inputs"), "encoder"),
    (_without("decoder", "joint_inputs"), "decoder"), (_without("component"), "component"),
    ({"type": "rnnt", "audio": {"stages": STAGES[1:]}}, "'forward' stage"),
    ({"type": "rnnt", "audio": {"stages": STAGES + STAGES[1:2]}}, "holds 2")])
def test_a_missing_name_is_refused(flow, named):
    with pytest.raises(ContractRefusal, match=named):
        T.transducer_of(flow)


@pytest.mark.parametrize("change, named", [
    ({"blank_id": None}, "blank_id"), ({"max_symbols_per_step": 0}, "max_symbols_per_step"),
    ({"num_tdt_durations": 2}, "tdt_durations"), ({"tdt_durations": [], "num_tdt_durations": 0}, "tdt_durations"),
    ({"tdt_durations": [0, 1, -1]}, "tdt_durations"), ({"tdt_durations": [0, 1, True]}, "tdt_durations")])
def test_a_search_with_no_number_or_two_that_disagree_is_refused(change, named):
    with pytest.raises(ContractRefusal, match=named):
        T.search_of({**DEFAULTS, **change})


def test_a_graph_that_does_not_fit_what_the_container_feeds_it_is_refused(monkeypatch):
    net = Net(0)
    net.out = net.out[:-1]
    engine, _ = _engine("pytorch", net, monkeypatch)
    with pytest.raises(RuntimeError, match="gives 9 scores; the container declares 7 tokens"):
        engine.execute()
    engine, _ = _engine("pytorch", Net(0), monkeypatch)
    engine.ctx.executors["memory"].dag = {**MEMORY, "output_tensor_ids": ["r", "s"]}
    with pytest.raises(RuntimeError, match="gives 2 outputs"):
        engine.execute()
    with pytest.raises(RuntimeError, match="takes no input 'other'"):
        T.one_sound(MEMORY, "other")


def test_the_decoder_and_the_joint_network_run_again_and_again():
    from neurobrix.core.runtime.request_runs import MissingFact, repeated_components, uses_per_request
    assert repeated_components(FLOW) == ("token", ("memory", "scorer"))
    with pytest.raises(MissingFact):
        uses_per_request({"flow": FLOW}, {}, None, None)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_plan_sizes_one_step_and_the_sound_s_own_length(branch, tmp_path, monkeypatch):
    import importlib
    from neurobrix.core.module.audio import mel_dsp
    module = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    ears = _dag([_input("mel", None, 80, None), _input("length", None)], ["v"], "ears")
    (tmp_path / "components" / "ears").mkdir(parents=True)
    (tmp_path / "components" / "ears" / "graph.json").write_text(json.dumps(ears))
    monkeypatch.setattr(mel_dsp, "audio_front_end", lambda path: {"type": "nemo_mel", "at": path})
    monkeypatch.setattr(mel_dsp, "extract_features_np", lambda front, path, dims: (np.zeros((1, 80, 4321), np.float32), 4320))
    topology = {"flow": FLOW, "components": {name: {} for name in ("ears", "memory", "scorer")},
                "connections": [{"from": "global.input_features", "to": "ears.mel"}, {"from": "global.length", "to": "ears.length"}]}
    config = SimpleNamespace(batch_size=1, seq_len=None)
    bindings = module.FlowBindings(topology, tmp_path, "m", sound_path="talk.wav")
    assert bindings.overrides(ears, config)["s2"] == 4321
    for dag in (MEMORY, SCORER):
        assert set(bindings.overrides(dag, config).values()) == {1}
    assert "s2" not in module.FlowBindings(topology, tmp_path, "m").overrides(ears, config)
