"""A flow that makes a component's input one chunk at a time (a speech decoder, one latent a step) opens the component's
temporal stream (`RuntimeExecutor.open_stream`, `temporal_stream_runner.Stream`): the first chunk runs the first graph,
every later one the next graph with the states the chunk before it left, a restart opens a new sequence, and the
weights the two chunk graphs borrow are given back when the stream closes.

The component here is a causal sum, y[t] = x[t] + 10 x[t-1], doubled on the time axis: a state dropped, kept across a
restart or handed to the wrong graph changes the output. Both branches' executors, no card."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.core.module import temporal_stream_runner as TS
from neurobrix.core.runtime.loader import RuntimePackage

T = {"type": "symbol", "id": "s1"}


def _graph(state_in):
    tensors = {"input::z": {"input_name": "z"},
               "out": {"output_name": "wave", "symbolic_shape": {"dims": [1, 1, {"type": "mul", "left": T, "right": 2}]}}}
    if state_in:
        tensors["input::carry"] = {"input_name": "carry"}
    return {"tensors": tensors, "input_tensor_ids": [t for t in tensors if t.startswith("input::")],
            "output_tensor_ids": ["out"]}


def _container(root, stream=True):
    d = root / "components" / "tok"
    d.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"model_name": root.name}))
    (d / "graph.json").write_text("{}")
    if stream:
        (d / "stream_first.json").write_text(json.dumps(_graph(False)))
        (d / "stream_next.json").write_text(json.dumps(_graph(True)))
        (d / "stream.json").write_text(json.dumps({
            "format": "temporal_stream", "version": 1, "symbol": "s1", "input": "input::z", "output": "out",
            "output_axis": 2, "graphs": {"first": "stream_first.json", "next": "stream_next.json"},
            "clip_graph_sha256": hashlib.sha256(b"{}").hexdigest(), "states": [{"name": "carry"}],
            "conditions": [{"graph": "next", "kind": "multiple", "s": 2, "op": "conv::1", "extent": T}]}))
    return root


class _Array(np.ndarray):
    def contiguous(self):
        return self.copy()

    def copy_(self, other):
        self[...] = other


def _array(values):
    return np.array(values, dtype=np.float32).reshape(1, 1, -1).view(_Array)


class _Piece:
    """The chunk graph's executor: the causal sum, and what was asked of it."""

    def __init__(self, kind, log):
        self.kind, self.log = kind, log

    def register_op_uid_interceptors(self, _interceptors):
        pass

    def load_weights(self, *_a):
        self.log.append(("load", self.kind))

    def unload_weights(self):
        self.log.append(("unload", self.kind))

    def release_run_tensors(self):
        self.log.append(("release", self.kind))

    def run(self, inputs):
        assert sorted(inputs) == (["z"] if self.kind == "first" else ["carry", "z"])
        self.log.append(("run", self.kind))
        x = inputs["z"]
        before = np.concatenate([inputs.get("carry", _array([0.0])), x], axis=2)
        out = {"wave": np.repeat(x + 10 * before[:, :, :-1], 2, axis=2).view(_Array), "carry": x[:, :, -1:]}
        inputs.clear()
        self.arena = out                                  # the run's memory: overwritten once released
        return dict(out)


@pytest.fixture(params=["compiled", "triton"])
def opened(request, monkeypatch, tmp_path):
    """(the executor of one branch over a container, what its two pieces were asked)."""
    side, log = request.param, []
    ex = branch_door.module("core.runtime", "executor", mode=side)
    branch_door.choose(side)
    monkeypatch.setattr(TS, "empty_like_shape", lambda ref, shape: np.empty(shape, dtype=ref.dtype).view(_Array))
    LayerStreaming = branch_door.module("strategies", "layer_streaming").LayerStreamingStrategy
    monkeypatch.setattr(LayerStreaming, "_piece_executor", staticmethod(
        lambda _whole, dag, *_a, **_k: _Piece("next" if "input::carry" in dag["tensors"] else "first", log)))

    def executor(stream=True):
        run = object.__new__(ex.RuntimeExecutor)
        run.mode, run._nbx_path_str = side, str(_container(tmp_path / "model", stream))
        run.executors = {"tok": SimpleNamespace(device="cpu")}
        return run
    return executor, log


def test_the_chunks_of_a_stream_are_its_clip_and_a_restart_opens_a_new_one(opened):
    executor, log = opened
    with executor().open_stream("tok", (1, 2)) as stream:
        assert stream.input_name == "z"
        assert (stream.width("first", 1), stream.width("next", 2)) == (2, 4)
        got = [stream.step({"z": _array(c)}).reshape(-1).tolist() for c in ([1.0], [2.0, 3.0], [4.0, 5.0])]
        assert got == [[1, 1], [12, 12, 23, 23], [34, 34, 45, 45]]
        stream.restart()
        assert stream.step({"z": _array([6.0])}).reshape(-1).tolist() == [6, 6]
    kinds = ["first", "next", "next", "first"]
    assert log == [("load", "first"), ("load", "next")] + [
        e for k in kinds for e in (("run", k), ("release", k))] + [("unload", "first"), ("unload", "next")]


def test_a_chunk_s_output_outlives_the_run_that_made_it(opened):
    executor, _log = opened
    run = executor()
    with run.open_stream("tok", (1, 2)) as stream:
        first = stream.step({"z": _array([1.0])})
        run._stream_runtime["tok"][1]["first"].arena["wave"][...] = -1.0
        run._stream_runtime["tok"][1]["first"].arena["carry"][...] = -1.0
        assert first.reshape(-1).tolist() == [1, 1]
        assert stream.step({"z": _array([2.0, 3.0])}).reshape(-1).tolist() == [12, 12, 23, 23]


def test_a_container_without_the_stream_is_refused_by_name(opened):
    executor, log = opened
    with pytest.raises(RuntimeError, match=r"'tok' runs as a temporal stream.*components/tok/stream\.json"):
        with executor(stream=False).open_stream("tok", (1, 2)):
            pass
    assert log == []


def test_a_chunk_the_declaration_does_not_hold_exact_is_refused_and_nothing_runs(opened):
    executor, log = opened
    with pytest.raises(RuntimeError, match=r"'tok' cannot stream chunks of \[1, 3\] frames.*conv::1"):
        with executor().open_stream("tok", (1, 3)):
            pass
    assert [e for e in log if e[0] == "run"] == [] and log[-2:] == [("unload", "first"), ("unload", "next")]


def test_a_flow_that_fails_gives_the_weights_back(opened):
    executor, log = opened
    with pytest.raises(ZeroDivisionError):
        with executor().open_stream("tok", (1, 2)):
            raise ZeroDivisionError
    assert log[-2:] == [("unload", "first"), ("unload", "next")]


def test_a_whole_input_is_written_chunk_by_chunk_into_one_output(opened):
    executor, _log = opened
    out = executor()._run_temporal_stream("tok", SimpleNamespace(device="cpu"),
                                          {"z": _array([1.0, 2.0, 3.0, 4.0, 5.0])}, {"schedule": [1, 2, 2]})
    assert out.reshape(-1)[::2].tolist() == [1, 12, 23, 34, 45]


@pytest.mark.parametrize("fault, named", [
    ({"wave": None}, "a first chunk returned no output 'wave'"),
    ({"carry": None}, "a first chunk returned no state 'carry'"),
    ({"wave": _array([0.0])}, "a first chunk of 1 frames gave 1 output frames on axis 2, its graph's dims give 2"),
])
def test_a_chunk_that_is_not_what_its_graph_declares_is_refused(fault, named):
    decl = {"dags": {"first": _graph(False)}, "input": "input::z", "output": "out", "output_axis": 2, "symbol": "s1",
            "states": [{"name": "carry"}]}
    result = {"wave": _array([1.0, 1.0]), "carry": _array([1.0]), **fault}
    stream = TS.Stream(decl, lambda _i: {k: v for k, v in result.items() if v is not None}, None, "z")
    with pytest.raises((KeyError, ValueError), match=named):
        stream.step({"z": _array([1.0])}, keep=lambda y: y)


@pytest.mark.parametrize("names, refused", [(["features"], False), (["features", "mask"], True), ([], True)])
def test_a_component_fed_one_tensor_reads_exactly_one(names, refused):
    from neurobrix.core.flow.shared_steps import sole_input_name
    tensors = {f"input::{n}": {"input_name": n} for n in names}
    executor = SimpleNamespace(_dag={"tensors": tensors, "input_tensor_ids": [*tensors, "param::w"]})
    if refused:
        with pytest.raises(RuntimeError, match="'conn' is fed one tensor"):
            sole_input_name(executor, "conn")
    else:
        assert sole_input_name(executor, "conn") == "features"


def test_the_flow_context_carries_the_executor_s_door(opened):
    from unittest.mock import MagicMock
    executor, _log = opened
    run = executor()
    run.pkg = RuntimePackage(None, None, manifest={}, topology={"flow": {}}, variables={}, defaults={})
    run.variable_resolver = SimpleNamespace(resolved={})
    for name in ("plan", "modules", "strategy", "_connections_index", "_loop_id",
                 "_persistent_mode", "_binned_request", "kv_tier"):
        setattr(run, name, None)
    run.kv_quant, run.chunked_prefill_tokens, run.speculative = "none", 0, "none"
    run._get_primary_device = MagicMock(return_value="cpu")
    with run._flow_context(None, None, None).open_stream("tok", (1, 2)) as stream:
        assert stream.step({"z": _array([1.0])}).reshape(-1).tolist() == [1, 1]
