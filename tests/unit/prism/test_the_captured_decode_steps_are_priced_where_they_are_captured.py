"""The PyTorch Prism prices the device memory the compiled engine's captured decode steps hold
(`ComponentMemory.command_graph_bytes`, pytorch/prism/command_graph_reserve.py), beside the decoder's weights, and only
where a decode step is captured.

Why: the compiled engine replays the stateful decoder's decode step as a command graph
(pytorch/core/runtime/graph/command_graph.py); each kept step key holds a memory pool of its own and the warm-up
stream holds its own blocks, for as long as the decoder is loaded. Unpriced, a plan priced to a card's edge ran out of
room with the graphs on: a V100 measured +326 MB of device peak for TinyLlama-1.1B and +166 MB for
granite-3.1-1b-a400m (128 tokens, temperature 0, batch 1), graphs on against off.

What the reserve is: the decoder's activation walk bound at one decode token, once per kept step key (`STEPS_KEPT`)
and once for the warm-up stream. Where it counts: in `total_bytes`, in the whole-component figure (`_whole_component_mb`)
and in the lifecycle rung's resident sum, on a device the engine's own gate captures on (`command_graph_refusal`).

What this file does if the code is wrong:
1. `total_bytes` leaves the reserve out, or a saved plan drops it - red;
2. the whole-component figure or the lifecycle rung accepts a decoder whose reserve does not fit - red;
3. a CPU or Apple silicon placement, the sequential engine, the diagnostic switch or a component that is not the
   stateful decoder is charged a reserve - red;
4. the reserve stops scaling with the kept step keys or with the one-token walk - red.

No card. Run: python -m pytest tests/unit/prism/test_the_captured_decode_steps_are_priced_where_they_are_captured.py
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.pytorch.core.runtime.graph import command_graph as cg
from neurobrix.pytorch.prism import command_graph_reserve as cgr
from neurobrix.pytorch.prism.profiler import ActivationProfiler, InputConfig
from neurobrix.pytorch.prism.solver import ComponentMemory, DeviceState, ExecutionPlan, PrismSolver
from tests.unit.prism._pinned_machine import APPLE_M4_PRO, V100_16GB, profile

pytestmark = [pytest.mark.usefixtures("branch_side"), pytest.mark.branch_side("pytorch")]   # tests/conftest.py

_MB = 1024 * 1024
HIDDEN, FFN = 64, 256         # a toy decoder layer: its projection's output is the walk's dearest tensor


@pytest.fixture(autouse=True)
def _switch_unset(monkeypatch):
    monkeypatch.delenv(cg.DISABLE_SWITCH, raising=False)


def _profile_on(*device_strings):
    return SimpleNamespace(devices=[SimpleNamespace(get_device_string=lambda d=d: d) for d in device_strings])


def _dims(last):
    """[1, seq_len, last], seq_len the symbol s1 traced at 23."""
    return {"dims": [1, {"type": "symbol", "id": "s1", "trace": 23}, last], "concrete": [1, 23, last]}


def _op(kind, inputs, outputs):
    return {"op_type": kind, "input_tensor_ids": inputs, "output_tensor_ids": outputs, "attributes": {"args": []}}


def _decoder_graph(ffn=FFN):
    """input [batch, seq_len, HIDDEN] -> x @ W^T ([ffn, HIDDEN]) -> silu: one decode layer's projection."""
    t = {"input::x": {"shape": [1, 23, HIDDEN], "dtype": "float32", "is_input": True, "symbolic_shape": _dims(HIDDEN)},
         "param::w": {"shape": [ffn, HIDDEN], "dtype": "float32", "is_parameter": True},
         "wt": {"shape": [HIDDEN, ffn], "dtype": "float32", "producer_op_uid": "aten.t::0"},
         "y": {"shape": [1, 23, ffn], "dtype": "float32", "producer_op_uid": "aten.matmul::0", "symbolic_shape": _dims(ffn)},
         "o": {"shape": [1, 23, ffn], "dtype": "float32", "producer_op_uid": "aten.silu::0", "symbolic_shape": _dims(ffn)}}
    ops = {"aten.t::0": _op("aten::t", ["param::w"], ["wt"]),
           "aten.matmul::0": _op("aten::matmul", ["input::x", "wt"], ["y"]),
           "aten.silu::0": _op("aten::silu", ["y"], ["o"])}
    return {"tensors": t, "ops": ops, "execution_order": list(ops), "input_tensor_ids": ["input::x"],
            "output_tensor_ids": ["o"],
            "symbolic_context": {"symbols": {"s0": {"name": "batch", "trace_value": 1},
                                             "s1": {"name": "seq_len", "trace_value": 23}}}}


def _reserve(is_decode=True, prof=None, mode="compiled", ffn=FFN):
    request = InputConfig(batch_size=1, seq_len=23)
    return cgr.decode_reserve_bytes(ActivationProfiler(_decoder_graph(ffn)), request, is_decode,
                                    prof or _profile_on("cuda:0"), mode, dtype_bytes=4)


def _one_token_walk(ffn=FFN):
    return ActivationProfiler(_decoder_graph(ffn)).estimate_peak_memory(
        input_config=InputConfig(batch_size=1, seq_len=1), dtype_bytes=4).peak_bytes


# --- 1. the record: total_bytes and a saved plan ---

def test_the_reserve_is_in_total_bytes_and_a_saved_plan_keeps_it(tmp_path):
    m = ComponentMemory("model", weight_bytes=2000 * _MB, activation_bytes=80 * _MB, overhead_bytes=0,
                        command_graph_bytes=330 * _MB)
    assert m.total_bytes == (2000 + 80 + 330) * _MB
    plan = ExecutionPlan(components={}, target_dtype="float16", total_memory_mb=m.total_mb, strategy="single_gpu",
                         component_memory={"model": m})
    path = tmp_path / "plan.json"
    plan.save(path)
    back = ExecutionPlan.load(path).component_memory["model"]
    assert back.command_graph_bytes == 330 * _MB and back.total_bytes == m.total_bytes


# --- 2. the two rungs read it where the step is captured ---

def _solver(mode="compiled"):
    s = PrismSolver()
    s._mode = mode
    s._get_component_dtype = lambda _c, _n: "float16"
    s._arena_over_allocation = lambda *_a, **_k: None
    s._lifecycle_transient = []
    return s


_DECODER = ComponentMemory("model", weight_bytes=2000 * _MB, activation_bytes=80 * _MB, overhead_bytes=0,
                           command_graph_bytes=330 * _MB)


@pytest.mark.parametrize("device, mode, switch, held", [
    ("cuda:0", "compiled", None, 330.0),
    ("cpu", "compiled", None, 0.0),             # a decoder placed on the host is never captured
    ("mps:0", "compiled", None, 0.0),           # torch exposes no command-graph backend for Apple silicon
    ("cuda:0", "sequential", None, 0.0),        # the op-by-op engine runs no compiled sequence
    ("cuda:0", "compiled", "1", 0.0),           # the diagnostic switch keeps every step eager
])
def test_the_whole_component_figure_holds_the_reserve_only_where_the_step_is_captured(
        monkeypatch, device, mode, switch, held):
    if switch:
        monkeypatch.setenv(cg.DISABLE_SWITCH, switch)
    s = _solver(mode)
    s._live_activation_mb = lambda mem, dev=None: mem.activation_mb
    dev = DeviceState(device, capacity_mb=16000.0, budget_mb=16000.0)
    assert s._whole_component_mb(None, "model", _DECODER, dev) == pytest.approx(2000 + 80 + held)


@pytest.mark.parametrize("persistent", [True, False])
def test_the_lifecycle_rung_holds_the_reserve_with_the_weights(monkeypatch, persistent):
    names = ({"model"}, set()) if persistent else (set(), {"model"})
    comps = [("model", _DECODER)]
    def card():             # 2 080 MB of weights and activation fit, 2 410 with the reserve do not
        return [DeviceState("cuda:0", capacity_mb=2200.0, budget_mb=2200.0)]
    s = _solver()
    s._classify_lifecycle = lambda _c: names
    assert s._try_single_gpu_lifecycle(comps, {"model": _DECODER}, card(), {}, None, None) is None
    monkeypatch.setenv(cg.DISABLE_SWITCH, "1")
    assert s._try_single_gpu_lifecycle(comps, {"model": _DECODER}, card(), {}, None, None) is not None


# --- 3. the figure: the walk at one decode token, per kept key and the warm-up stream, and nowhere else ---

def test_the_reserve_is_the_one_token_walk_per_kept_step_and_the_warm_up_stream():
    walk = _one_token_walk()
    assert walk > 0
    assert _reserve() == (cg.STEPS_KEPT + 1) * walk
    # bound at one token, not at the request's 23 (this walk is linear in the tokens)
    request_walk = ActivationProfiler(_decoder_graph()).estimate_peak_memory(
        input_config=InputConfig(batch_size=1, seq_len=23), dtype_bytes=4).peak_bytes
    assert request_walk == 23 * walk


def test_the_reserve_scales_with_the_kept_steps_and_with_the_walk(monkeypatch):
    base = _reserve()
    monkeypatch.setattr(cg, "STEPS_KEPT", cg.STEPS_KEPT * 2)
    assert _reserve() == (cg.STEPS_KEPT + 1) * _one_token_walk() > base
    monkeypatch.undo()
    assert _reserve(ffn=FFN * 4) == (cg.STEPS_KEPT + 1) * _one_token_walk(FFN * 4) > base


@pytest.mark.parametrize("case", ["not the decoder", "host only", "apple silicon", "sequential", "switch"])
def test_no_reserve_where_no_step_is_captured(monkeypatch, case):
    kw = {"not the decoder": {"is_decode": False},
          "host only": {"prof": _profile_on("cpu")},
          "apple silicon": {"prof": profile(APPLE_M4_PRO)},
          "sequential": {"mode": "sequential"},
          "switch": {}}[case]
    if case == "switch":
        monkeypatch.setenv(cg.DISABLE_SWITCH, "1")
    assert _reserve(**kw) == 0


def test_a_pinned_v100_profile_captures_and_its_gate_is_the_engines():
    assert _reserve(prof=profile(V100_16GB)) == (cg.STEPS_KEPT + 1) * _one_token_walk()
    assert cg.command_graph_refusal("cuda") == "" and cg.command_graph_refusal("cpu") != ""


# --- 4. the wiring on a real decoder: `_compute_memory` records it for the decoder alone ---

def test_compute_memory_records_the_reserve_for_the_decoder_alone(monkeypatch):
    from tests.conftest import installed_container
    cache = installed_container("TinyLlama-1.1B-Chat-v1.0")
    from neurobrix.nbx import NBXContainer
    from neurobrix.pytorch.prism.loader import load_profile
    container = NBXContainer.load(str(cache))
    comps = container.get_neural_components()
    request = InputConfig(batch_size=1, seq_len=23, dtype="float16", max_tokens=128)

    def priced(mode="compiled"):
        s = PrismSolver()
        s._mode, s._model_category, s._needs_kv_cache = mode, "llm", True
        return s._compute_memory(container, comps, request, "float16", profile=load_profile("v100-16g"))

    on = priced()
    assert on["lm_head"].command_graph_bytes == 0
    assert on["model"].command_graph_bytes > 0 and on["model"].command_graph_bytes % (cg.STEPS_KEPT + 1) == 0
    print(f"TinyLlama-1.1B decoder on v100-16g: captured-step reserve {on['model'].command_graph_bytes / _MB:.1f} MB")
    assert priced("sequential")["model"].command_graph_bytes == 0
    monkeypatch.setenv(cg.DISABLE_SWITCH, "1")
    off = priced()
    assert off["model"].command_graph_bytes == 0
    assert on["model"].total_bytes - off["model"].total_bytes == on["model"].command_graph_bytes
