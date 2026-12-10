"""An LSTM is ONE graph op: the calibration that grants the fp16 contract never observed its internal products, so the
recurrence runs under the conservative store whatever the flag (2026-10-26: Kokoro-82M's speech became gibberish when
its predictor's LSTM steps stored fp16). What this test would do if the code were wrong: under the flag the products
store fp16 and the outputs differ from the flag-off run — RED; and a flag left changed after the call — RED."""
import os
import numpy as np
import pytest
import nbxtensor
from nbxtensor import Tensor
from nbxtensor import DType
from nbxtensor.dtype import policy as P

pytestmark = pytest.mark.skipif(not os.environ.get("CUDA_VISIBLE_DEVICES"), reason="needs a card")


def _t(a):
    return Tensor.from_numpy(np.ascontiguousarray(a.astype(np.float32))).to("cuda").to(DType.float16)


def test_the_flag_does_not_reach_the_recurrence():
    rng = np.random.default_rng(0)
    B, T, I, H = 1, 64, 32, 32
    x, wi, wh = _t(rng.standard_normal((B, T, I))), _t(rng.standard_normal((I, 4 * H)) * 0.2), _t(rng.standard_normal((H, 4 * H)) * 0.2)
    h, c = _t(np.zeros((B, H))), _t(np.zeros((B, H)))
    outs = []
    for flag in (False, True):
        P.set_compute(activations_fp16_safe=flag)
        o, _h, _c = nbxtensor.nn.functional.lstm(
            x,
            (h.unsqueeze(0), c.unsqueeze(0)),
            [wi.t().contiguous(), wh.t().contiguous()],
            has_biases=False,
            num_layers=1,
            batch_first=True,
        )
        assert P.compute().activations_fp16_safe is flag
        outs.append(o.to(DType.float32).numpy() if hasattr(o, "numpy") else o)
    P.set_compute(activations_fp16_safe=False)
    assert np.array_equal(np.asarray(outs[0]), np.asarray(outs[1]))
