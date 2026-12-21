"""A decode step whose linears read `--quantize-weights` weights (int8, int4, int4_hadamard, the library's
`QuantizedWeight`) replays as the Triton branch's frozen plan with the normal path's bytes (triton/replay.py over
triton/sequence.TritonSequence).

ONE CARD. The frozen plan records the device kernel launches of one run into a slab and replays them as direct
launches (or a captured graph of them): there is no host form of it, so this cell runs on a card and skips, said, on a
card-less run (`needs_device`). The weights are quantized by the library's public `quantize_weight_2d` (the call
`runtime_quant.load_or_quantize_triton_linear_weights` makes) and moved to the card; the sequence resolves its
linears as the executor makes it (`use_quantized_weights`, then `wrap_compiled_op`), so each `aten::mm` runs the
library's `quantized_matmul` on the card.

The toy step, in its built graph form (each weight read through `aten::t`, eliminated at compile into a pre-transposed
bind): a = x @ w1.T + x, y = a @ w2.T + a. A new token every step; the first run of the bucket measures, the second
records, the third replays then runs the normal path beside it (the divergence guard), every later one replays.

No mode is refused by name here: the library runs all three modes on a card (its kernels, `quantized_matmul_gpu`),
and the Triton branch has no per-device quantization refusal to name (the PyTorch branch's int4 refusal lives in
pytorch/core/dtype/weight_quant.int4_kernel_for and is proven in its own cell).

What this test would do if the code were wrong:
  * a replay that skipped the copy of the new token into the frozen input buffer: every replayed token repeats the
    recorded one - red at the first replayed step;
  * an output handed out of the slab: a token held across the next step changes - red at the held check;
  * a weight quantized again during the decode: red at the spy; the slot no longer holding the packed buffer bound at
    the first step: red at the slot check;
  * a plan never frozen for a quantized step (declined, or rejected at its verify): red at the plan check.
"""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor
from nbxtensor import DType, QuantizedWeight, Tensor

pytestmark = pytest.mark.usefixtures("needs_device")

D = 64                     # one int4 group of 64 input columns
STEPS = 8
MODES = ("int8", "int4", "int4_hadamard")


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _dag():
    def spec(shape, name=None):
        d = {"shape": list(shape), "dtype": "float16"}
        if name:
            d.update(is_parameter=True, weight_name=name)
        return d
    ops = {
        "aten::t::0": {"op_type": "aten::t", "attributes": {"args": [_t("param::w1")]},
                       "output_tensor_ids": ["t::w1t"]},
        "aten::mm::1": {"op_type": "aten::mm", "attributes": {"args": [_t("input::x"), _t("t::w1t")]},
                        "output_tensor_ids": ["t::h"]},
        "aten::add::2": {"op_type": "aten::add", "attributes": {"args": [_t("t::h"), _t("input::x")]},
                         "output_tensor_ids": ["t::a"]},
        "aten::t::3": {"op_type": "aten::t", "attributes": {"args": [_t("param::w2")]},
                       "output_tensor_ids": ["t::w2t"]},
        "aten::mm::4": {"op_type": "aten::mm", "attributes": {"args": [_t("t::a"), _t("t::w2t")]},
                        "output_tensor_ids": ["t::o"]},
        "aten::add::5": {"op_type": "aten::add", "attributes": {"args": [_t("t::o"), _t("t::a")]},
                         "output_tensor_ids": ["t::y"]},
    }
    for op in ops.values():
        op["attributes"].setdefault("kwargs", {})
        op["input_tensor_ids"] = [a["tensor_id"] for a in op["attributes"]["args"]]
    tensors = {"input::x": spec((1, D)), "param::w1": spec((D, D), "w1"), "param::w2": spec((D, D), "w2"),
               "t::w1t": spec((D, D)), "t::w2t": spec((D, D))}
    tensors.update({tid: spec((1, D)) for tid in ("t::h", "t::a", "t::o", "t::y")})
    tensors["t::y"]["is_output"] = True
    return {"component_name": "quantized_replay_probe", "input_tensor_ids": ["input::x"], "output_tensor_ids": ["t::y"],
            "tensors": tensors, "ops": ops, "execution_order": list(ops)}


def _declare_profile():
    from neurobrix.triton.dtype import declare_hardware_profile
    from neurobrix.triton.prism import load_profile
    from neurobrix.triton.prism.autodetect import get_or_create_default_profile
    declare_hardware_profile(load_profile(get_or_create_default_profile()))


def _sequence(weights):
    from neurobrix.triton.sequence import TritonSequence
    seq = TritonSequence(_dag(), device_idx=0, compute_dtype=DType.float16, stores_fp64=False)
    seq.use_quantized_weights = True              # as graph_executor_triton sets it under --quantize-weights
    seq.compile()
    seq.bind_weights(weights)
    return seq


def _step(seq, weights, x):
    seq.bind_weights(weights)                      # the decode loop binds the same map every token
    seq.bind_inputs({"input::x": Tensor.from_numpy(x).to("cuda:0")})
    seq.run()
    return seq.gather_outputs(["t::y"])["t::y"]


@pytest.mark.parametrize("mode", MODES)
def test_a_quantized_decode_step_replays_under_its_frozen_plan_with_the_eager_bytes(mode, monkeypatch, tmp_path):
    import neurobrix.triton.core.runtime.runtime_quant as trq
    from neurobrix.triton import replay
    _declare_profile()
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path))        # no slab size from another process
    rng = np.random.default_rng(0)
    weights = {name: nbxtensor.quantize_weight_2d(
        Tensor.from_numpy((rng.standard_normal((D, D)) / 8).astype(np.float16)), mode).to("cuda:0")
        for name in ("w1", "w2")}
    assert all(isinstance(w, QuantizedWeight) for w in weights.values())
    graph_seq, eager_seq = _sequence(weights), _sequence(weights)
    armed = []

    def spy(real):
        def call(*a, **k):
            if armed:
                raise AssertionError("a weight was quantized again during a decode step")
            return real(*a, **k)
        return call
    monkeypatch.setattr(nbxtensor, "quantize_weight_2d", spy(nbxtensor.quantize_weight_2d))
    monkeypatch.setattr(trq, "quantize_weight_2d", spy(trq.quantize_weight_2d))
    armed.append(True)
    slot = graph_seq._tid_to_slot
    packed, held = None, []
    for i in range(STEPS):
        x = (rng.standard_normal((1, D)) / 4).astype(np.float16)
        monkeypatch.setattr(replay, "ENABLED", False)
        ref = _step(eager_seq, weights, x).numpy().copy()
        monkeypatch.setattr(replay, "ENABLED", True)
        y = _step(graph_seq, weights, x)
        np.testing.assert_array_equal(y.numpy(), ref, err_msg=f"{mode} step {i}")
        held.append((y, ref))
        now = {tid: graph_seq._arena[slot[tid]] for tid in ("param::w1", "param::w2")}
        assert all(isinstance(w, QuantizedWeight) for w in now.values())
        ptrs = {tid: w.data.data_ptr() for tid, w in now.items()}
        packed = packed or ptrs
        assert ptrs == packed, f"{mode} step {i}: a weight slot holds another packed buffer"
    sig = replay.signature(graph_seq)
    assert isinstance(graph_seq._replay_plans.get(sig), replay.FrozenPlan), graph_seq._replay_plans.get(sig)
    assert graph_seq._replay_count[sig] == STEPS - 3          # measure, record, verify; every later step replayed
    assert "_replay_plans" not in eager_seq.__dict__ or not eager_seq._replay_plans
    # a token's output is the caller's own: no replay after it overwrote it
    for i, (y, ref) in enumerate(held):
        np.testing.assert_array_equal(y.numpy(), ref, err_msg=f"{mode} held step {i}")
