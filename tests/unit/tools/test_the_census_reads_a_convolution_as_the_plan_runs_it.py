"""A 3-D convolution the plan runs in chunks of output frames reads the certified entries of its chunks: the census
derives those, not the ones of the whole convolution (`tools/derived_census.py`)."""
import collections
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nbxtensor")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

import derived_census as D  # noqa: E402
from nbxtensor import DType  # noqa: E402
from nbxtensor.ops import launch_keys as LK  # noqa: E402

X, W, THREE = [1, 256, 131, 258, 258], [256, 256, 3, 3, 3], [1, 1, 1]


def test_the_plan_s_chunks_reach_the_launches(monkeypatch):
    _view, factors = D.plan_tiling({"op_level_tiling_ops": {"vae": {"conv3d_chunks": ["conv"]}}}, "vae")
    assert factors == {"conv": D.IN_CHUNKS}
    asked = []
    monkeypatch.setattr(LK, "conv_launches", lambda *a, chunked, **k: asked.append(chunked) or [])
    op = {"op_type": "aten::convolution", "attributes": {"stride": THREE, "padding": [0, 1, 1], "dilation": THREE, "groups": 1}}
    for factor in (factors["conv"], None):
        D._op_launches("aten::convolution", "conv", op, ["x", "w"], {"x": X, "w": W}.get, lambda t: DType.float16, LK,
                       SimpleNamespace(fp32_op_uids=(), safe=False), "float16", False, 0, 128, 0, 1 << 30,
                       collections.Counter(), tile_factor=factor)
    assert asked == [True, False]


def test_a_two_dimensional_convolution_is_keyed_under_either_of_its_names(tl_dot_gemms):
    """A graph writes it `aten::conv2d` or `aten::convolution`; the run launches the same kernel."""
    shapes = {"x": [1, 1, 80, 998], "w": [32, 1, 3, 3]}

    def launches(kind):
        op = {"op_type": kind, "attributes": {"stride": [2, 1], "padding": [1, 1]}}
        return D._op_launches(kind, "conv", op, ["x", "w"], shapes.get, lambda t: DType.float16, LK,
                              SimpleNamespace(fp32_op_uids=(), safe=False), "float16", False, 0, 128, 0, 1 << 30,
                              collections.Counter())
    assert launches("aten::conv2d") and launches("aten::conv2d") == launches("aten::convolution")
