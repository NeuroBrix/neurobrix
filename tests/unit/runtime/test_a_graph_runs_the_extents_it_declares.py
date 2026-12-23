"""A graph's input axis is a symbol (any extent) or a number (that extent alone): an input of another extent on a
numbered axis is refused by name, in both branches, and an utterance is decoded whole.

A vocal decoder built at 128 frames was fed longer and shorter utterances: cut into blocks of 128, the last padded with
zeros. A flow that hands such a graph another length is told which input, which axis and which number."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.input_extents import InputExtentRefused, refuse_other_extents


def _dag(*dims, name="x", shape=None):
    spec = {"input_name": name, "shape": shape or [d if isinstance(d, int) else 23 for d in dims],
            "symbolic_shape": {"dims": [d if isinstance(d, int) else {"type": "symbol", "id": d} for d in dims]}}
    return {"component_name": "decoder", "tensors": {f"input::{name}": spec}, "input_tensor_ids": [f"input::{name}"]}


@pytest.mark.parametrize("key", ["x", "input::x"])
def test_a_numbered_axis_takes_its_number_alone(key):
    dag = _dag("s0", 512, 128)
    refuse_other_extents(dag, {key: np.zeros((2, 512, 128))})
    for frames in (60, 300):
        with pytest.raises(InputExtentRefused) as refusal:
            refuse_other_extents(dag, {key: np.zeros((1, 512, frames))})
        for said in ("'x'", "'decoder'", f"extent {frames} ", "axis 2", "number 128"):
            assert said in str(refusal.value), said


def test_a_symbol_takes_any_extent_whatever_the_build_s_was():
    dag = _dag("s0", 1024, "s1")
    assert dag["tensors"]["input::x"]["shape"] == [23, 1024, 23]
    refuse_other_extents(dag, {"x": np.zeros((1, 1024, 700))})


def test_an_input_with_no_symbolic_form_is_numbered_by_its_shape():
    dag = {"component_name": "codes", "tensors": {"input::c": {"input_name": "c", "shape": [576]}},
           "input_tensor_ids": ["input::c"]}
    refuse_other_extents(dag, {"c": np.zeros(576)})
    with pytest.raises(InputExtentRefused, match="'c' of component 'codes' has extent 12 on axis 0"):
        refuse_other_extents(dag, {"c": np.zeros(12)})


def test_a_nested_input_is_read_where_the_run_hands_it():
    dag = _dag("s0", 2, name="cond.resolution")
    refuse_other_extents(dag, {"cond": {"resolution": np.zeros((1, 2))}})
    with pytest.raises(InputExtentRefused, match="'cond.resolution'"):
        refuse_other_extents(dag, {"cond": {"resolution": np.zeros((1, 3))}})


def test_an_input_of_another_number_of_axes_is_refused():
    """Where the missing axis goes is not this boundary's to guess: [batch, 1, rows, width] handed as [batch, rows, width]."""
    dag = _dag("s0", 1, "s1", 4096)
    refuse_other_extents(dag, {"x": np.zeros((2, 1, 7, 4096))})
    with pytest.raises(InputExtentRefused, match=r"'x' of component 'decoder' has the shape \[2, 7, 4096\].*4 axes"):
        refuse_other_extents(dag, {"x": np.zeros((2, 7, 4096))})


def test_what_the_run_does_not_hand_and_a_cut_graph_s_boundary_are_not_judged():
    dag = _dag("s0", 2)
    refuse_other_extents(dag, {})
    refuse_other_extents(dag, {"x": [1, 2, 3]})
    dag["tensors"]["aten.add::0::out_0"] = {"shape": [4]}
    dag["input_tensor_ids"].append("aten.add::0::out_0")
    refuse_other_extents(dag, {"aten.add::0::out_0": np.zeros(5)})


# ───────────────────────────── each branch's run ─────────────────────────────

def test_the_pytorch_run_refuses_before_it_computes():
    torch = pytest.importorskip("torch")
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    executor = GraphExecutor.__new__(GraphExecutor)
    executor.__dict__.update(_dag=_dag(1, 128), _component_name="decoder", device="cpu", _weights={}, _shape_resolver=None,
                             _symbolic_shapes_enabled=False, _dtype_engine=None, _placement_torch_dtype=lambda: torch.float32)
    executor._torch_side = lambda *path: _torch_side(torch, *path)
    context = executor._prepare_execution({"x": torch.zeros(1, 128)})
    assert tuple(context.inputs["x"].shape) == (1, 128)
    with pytest.raises(InputExtentRefused, match="extent 300 on axis 1"):
        executor._prepare_execution({"x": torch.zeros(1, 300)})


def _torch_side(torch, *path):
    if path:
        return SimpleNamespace(TensorResolver=lambda ctx: SimpleNamespace(get_input_dtype=lambda name: None))
    return SimpleNamespace(is_torch_value=lambda v: isinstance(v, torch.Tensor), on_card=lambda ex, v: v)


@pytest.mark.parametrize("held", ["bound", "parked"])
@pytest.mark.parametrize("mode", ["triton", "triton_sequential"])
def test_the_triton_run_refuses_before_it_computes(mode, held, monkeypatch):
    from neurobrix.triton.core.runtime import graph_executor_triton as G

    class _Held:
        def __init__(self, *shape):
            self.shape = shape
    monkeypatch.setattr(G, "Tensor" if held == "bound" else "ParkedTensor", _Held)
    monkeypatch.setattr(G, "_nbx_device", SimpleNamespace(select=lambda i: None, select_for_launch=lambda i: None))

    class _Ran(Exception):
        pass

    def ran(*a, **k):
        raise _Ran
    executor = SimpleNamespace(mode=mode, _dag=_dag(1, 128), _triton_device_index=lambda: 0,
                               _graph_input_tids=lambda tensors: list(tensors), _drop_handed_inputs=lambda: None,
                               _run_triton_sequential=ran, _run_triton_compiled=ran)
    with pytest.raises(_Ran):
        G._run_triton(executor, {"x": _Held(1, 128)})
    with pytest.raises(InputExtentRefused, match="extent 60 on axis 1"):
        G._run_triton(executor, {"x": _Held(1, 60)})


# ───────────────────────────── the utterance ─────────────────────────────

FRAMES = 60          # longer than the 23 frames the codec's graph was built at


def _flow(engine, features):
    """A dual-AR flow whose codec stages are counted: ([codes shapes], [(component, the input the decoder resolves)])."""
    codes, decoded = [], []
    resolved = {}

    def quantize(inputs):
        codes.append(tuple(inputs["indices"].shape))
        return {"output": features}
    flow = engine.__new__(engine)
    flow.ctx = SimpleNamespace(executors={"codec.quantizer": SimpleNamespace(run=quantize), "codec.decoder": object()},
                               variable_resolver=SimpleNamespace(resolved=resolved), persistent_mode=True)
    flow._ensure_weights_loaded = lambda name: None
    flow._execute_component = lambda name, method, inputs: decoded.append((name, resolved["codec.decoder.x"]))
    return flow, codes, decoded


STAGES = [{"component": "model"}, {"component": "codec.decoder"}]


def test_the_pytorch_utterance_is_decoded_in_one_run():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow.dual_ar import DualAREngine
    features = torch.zeros(1, 1024, FRAMES)
    flow, codes, decoded = _flow(DualAREngine, features)
    flow._dequantize_and_decode(STAGES, 10, [[0] * 10] * FRAMES, "cpu")
    assert codes == [(1, 10, FRAMES)]
    assert [name for name, _ in decoded] == ["codec.decoder"] and decoded[0][1] is features


def test_the_triton_utterance_is_decoded_in_one_run(monkeypatch):
    from neurobrix.triton.flow import dual_ar
    monkeypatch.setattr(dual_ar, "Tensor", SimpleNamespace(from_numpy=lambda a: a))
    features = np.zeros((1, 1024, FRAMES), dtype=np.float32)
    flow, codes, decoded = _flow(dual_ar.TritonDualAREngine, features)
    flow._decode_codes(np.zeros((1, 10, FRAMES), dtype=np.int64), "model", STAGES, 2048)
    assert codes == [(1, 10, FRAMES)]
    assert [name for name, _ in decoded] == ["codec.decoder"] and decoded[0][1] is features
