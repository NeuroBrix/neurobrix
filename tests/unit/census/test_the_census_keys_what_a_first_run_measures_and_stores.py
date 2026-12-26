"""The first run of a float16 component has measured no range: it stores its convolutions in fp32 (`launch_keys.conv_out_dtype`)
and measures every floating output (`triton/range_census.observe`: amax of the whole tensor, in the dtype it is stored in, fp64
included). Later runs do neither. A key of either missing from the census stopped the first launch on a V100: VibeVoice's
encoder at (32, 1, 655360, ...) and the fp64 time embedding of two diffusion models."""
import collections
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

import derived_census as D  # noqa: E402
from nbxtensor import DType  # noqa: E402
from nbxtensor.ops import launch_keys as LK  # noqa: E402
from neurobrix.triton import census as _census  # noqa: E402
from tests.unit._compute_kept import set_for_test  # noqa: E402

OPS = {"conv": {"op_type": "aten::convolution", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["y"],
                "attributes": {"args": [], "kwargs": {}, "stride": [1], "padding": [3], "dilation": [1], "groups": 32, "transposed": False}},
       "wave": {"op_type": "aten::mul", "input_tensor_ids": ["y"], "output_tensor_ids": ["half", "wide", "pair", "count", "none"], "attributes": {}}}
SHAPES = {"x": (1, 32, 700), "w": (32, 1, 7), "y": (1, 32, 700), "half": (2, 3), "wide": (4, 100), "pair": (5, 50), "count": (9,), "none": (0, 4)}
DTYPES = {"x": "float16", "w": "float16", "y": "float32", "half": "float16", "wide": "float64", "pair": "complex128", "count": "int64", "none": "float32"}


@pytest.fixture(autouse=True)
def on_a_v100(monkeypatch):
    from neurobrix.triton.prism.loader import load_profile
    _census._bind_target("c4140-4xv100-16GB-nvlink", None)
    set_for_test(monkeypatch, hardware_profile=load_profile("c4140-4xv100-16GB-nvlink"))


def _launches(monkeypatch, cdtype="float16", safe=False, graph="bfloat16", islands=(), tiled=None):
    from neurobrix.triton.prism import runtime_widths as RW
    g = {"ops": OPS, "execution_order": ["conv", "wave"], "torch_dtype": graph, "tensors": {}, "symbolic_context": {}}
    contract = RW.PrecisionContract(safe, frozenset(islands), frozenset(), "the synthetic graph")
    monkeypatch.setattr(D, "sequence_graph", lambda *a: g)
    monkeypatch.setattr(D, "_contract", lambda *a: contract)
    monkeypatch.setattr(D, "_shape_fn", lambda *a: SHAPES.__getitem__)
    monkeypatch.setattr(D, "_widths_at", lambda place, *a: ({} if place[-1] == "islands" else dict(DTYPES), {}))
    monkeypatch.setattr(D, "built_island_uids", lambda *a: frozenset())
    return D._derive_at("m", "c", cdtype, "triton", {}, False, 0, 1, 1, collections.Counter(), tiled_tf=tiled)


def _stored(found, kernel=LK.DEPTHWISE):
    return {key[-1] for _uid, k, key in found if k == kernel}


def test_a_first_run_stores_a_convolution_in_fp32_and_a_later_one_in_half(monkeypatch):
    assert _stored(_launches(monkeypatch)) == {"fp32"}
    assert _stored(_launches(monkeypatch, safe=True)) == {"fp16"}
    assert _stored(_launches(monkeypatch, safe=True, islands=["conv"])) == {"fp32"}, "an op whose range is too wide stays wide"
    assert _stored(_launches(monkeypatch, graph="torch.float16")) == {"fp16"}, "a graph built in fp16 holds no wider value"


def test_a_first_run_measures_every_floating_output_in_the_dtype_it_is_stored_in(monkeypatch):
    amax = LK.ROW_REDUCE["amax"]
    measured = collections.Counter((uid, key[1:]) for uid, kernel, key in _launches(monkeypatch) if kernel == amax)
    want = [("conv", 32 * 700, DType.float32), ("wave", 6, DType.float16), ("wave", 400, DType.float64), ("wave", 500, DType.float64)]
    want = collections.Counter((uid, LK.row_reduce_launches("amax", 1, n, x)[0][1][1:]) for uid, n, x in want)
    assert measured == want, "a complex value by its real view, a count and an empty value not at all"
    assert not [k for _u, k, _key in _launches(monkeypatch, safe=True) if k == amax], "a run whose ranges are known measures none"
    assert not [k for _u, k, _key in _launches(monkeypatch, cdtype="float32") if k == amax]


def test_the_measure_reads_a_value_as_it_is_stored_whatever_the_last_op_casts(monkeypatch):
    """The last op runs in fp32: the casts of its operands are its own, no other value is measured wider for them."""
    amax = LK.ROW_REDUCE["amax"]
    alone, cast = ([row for row in _launches(monkeypatch, islands=there) if row[1] == amax] for there in ((), ("wave",)))
    assert alone and cast == alone


def _view(op_type, reads, makes, **attributes):
    return {"op_type": f"aten::{op_type}", "input_tensor_ids": [reads] if isinstance(reads, str) else reads, "output_tensor_ids": [makes],
            "attributes": attributes}


REPEATED = {"spread": _view("expand", "mask", "wide_mask"), "like": _view("expand_as", ["mask", "wide_mask"], "like_mask"),
            "heads": _view("view", "wide_mask", "flat"), "turn": _view("permute", "wide_mask", "turned", dims=[0, 2, 1, 3]),
            "same": _view("_to_copy", "wide_mask", "kept"), "cast": _view("to", "wide_mask", "narrowed"), "store": _view("reshape", "wide_mask", "stored"),
            "full": _view("contiguous", "mask", "scaled")}
REPEATED_SHAPES = {"mask": (2, 1, 1, 6), "wide_mask": (2, 4, 5, 6), "like_mask": (2, 4, 5, 6), "flat": (2, 20, 6), "turned": (2, 5, 4, 6),
                   "kept": (2, 4, 5, 6), "narrowed": (2, 4, 5, 6), "stored": (2, 20, 6), "scaled": (2, 1, 1, 6)}


def _launched(monkeypatch):
    """{op of REPEATED: the elements `range_census.observe` measures of what the library makes of the same call}."""
    import nbxtensor as nt
    import numpy as np
    from neurobrix.triton import range_census
    mask = nt.from_numpy(np.arange(12, dtype=np.float32).reshape(2, 1, 1, 6), device="cpu")
    wide = mask.expand(2, 4, 5, 6)
    made = {"spread": wide, "like": mask.expand_as(wide), "heads": wide.view(2, 20, 6), "turn": wide.permute(0, 2, 1, 3),
            "same": wide.to(DType.float32), "cast": wide.to(DType.float16), "store": wide.reshape(2, 20, 6), "full": mask.contiguous()}
    sizes, absolute = {}, np.abs
    for uid, value in made.items():
        monkeypatch.setattr(np, "abs", lambda arr, uid=uid: sizes.setdefault(uid, arr.size) and absolute(arr))
        range_census.observe(SimpleNamespace(observe_host=lambda *a: None), uid, value)
    monkeypatch.setattr(np, "abs", absolute)
    return sizes


@pytest.mark.parametrize("only", [None, frozenset(REPEATED) - {"spread"}], ids=["whole", "a piece that starts after the expand"])
def test_an_axis_a_value_repeats_is_measured_once_as_the_first_run_measures_it(monkeypatch, only):
    """An expanded mask holds one row of itself: the census keyed the measure of the whole S x S view, up to 2^37 elements."""
    dtypes = {t: DType.float16 if t == "narrowed" else DType.float32 for t in REPEATED_SHAPES}
    derived = {uid: key for uid, _k, key in D._range_measure_rows(
        {"execution_order": list(REPEATED)}, REPEATED, REPEATED_SHAPES.__getitem__, dtypes.__getitem__, only, LK)}
    launched = _launched(monkeypatch)
    assert set(launched.values()) == {12, 240}, "both a repeated value and a stored one are met"
    assert derived == {uid: LK.row_reduce_launches("amax", 1, n, dtypes[REPEATED[uid]["output_tensor_ids"][0]])[0][1]
                       for uid, n in launched.items() if only is None or uid in only}


@pytest.mark.parametrize("cut", [2, ("chain", 2, 1, ("conv", "next"))], ids=["in bands", "in a chain of bands"])
def test_a_convolution_cut_in_bands_stores_as_a_whole_one(monkeypatch, cut):
    monkeypatch.setitem(SHAPES, "x", (1, 8, 64, 64))
    monkeypatch.setitem(SHAPES, "w", (8, 1, 3, 3))
    monkeypatch.setitem(OPS, "conv", {**OPS["conv"], "attributes": {**OPS["conv"]["attributes"], "stride": [1, 1], "padding": [1, 1], "dilation": [1, 1], "groups": 8}})
    assert _stored(_launches(monkeypatch, tiled={"conv": cut})) == {"fp32"}
    assert _stored(_launches(monkeypatch, safe=True, tiled={"conv": cut})) == {"fp16"}
    if isinstance(cut, tuple):
        assert _stored(_launches(monkeypatch, safe=True, islands=["next"], tiled={"conv": cut})) == {"fp32"}, "one width a chain"
