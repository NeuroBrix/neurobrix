"""The planner sizes a tensor by the extents its graph declares, at the values the request gives the graph's symbols.

A symbol is bound by the name its graph's table gives it, never by its rank: a video graph's `s1` is a time axis. An
extent the graph does not give at this request is refused by name; the extent of the build is never read in its place
(Kokoro-82M's decoder once declared 15 361 in the slot of a batch of 1 and was sized at 19.2 GB)."""
from __future__ import annotations

import importlib

import pytest

from neurobrix.core.runtime_values import MissingRuntimeValue
from neurobrix.core.runtime.symexpr import ExpressionError, tensor_extents

BRANCHES = ("pytorch", "triton")
S1 = {"type": "symbol", "id": "s1", "trace": 23}


def _tensor(shape, dims=None):
    return {"shape": shape, **({"symbolic_shape": {"dims": dims}} if dims is not None else {})}


def test_each_extent_is_its_expression_at_the_request():
    grown = {"type": "mul", "left": S1, "right": 2, "trace": 46}
    assert tensor_extents("t", _tensor([1, 46, 23], [1, grown, S1]), {"s1": 448}) == [1, 896, 448]
    assert tensor_extents("t", _tensor([1, 7]), {}) == [1, 7]
    assert tensor_extents("t", _tensor([]), {}) == []


@pytest.mark.parametrize("shape, dims, symbols, said", [
    ([1, 256], [15361, 256], {}, "dimension 0 of tensor 't' .* is declared 15361, which is not the 1"),
    ([1, 9], [1, S1], {"s1": 448}, "dimension 1 .* which is not the 9 it was built with"),
    ([1, 23], [1, {"type": "symbol", "id": "s1"}], {"s1": 448}, "which is not the 23"),
    ([1, 23], [1, S1], {"s0": 2}, "dimension 1 .* follows the symbol s1, which this request gives no value"),
    ([1, 23], [1, S1], {"s1": None}, "follows the symbol s1"),
    ([1, 23], [1], {}, "is one of 1 declared for the 2"),
    ([1, "hidden_dim"], None, {}, "follows the symbol hidden_dim"),
    ([1, 2.5], None, {}, "never a float"),
    ([3], [{"type": "sub", "left": S1, "right": 20, "trace": 3}], {"s1": 4}, "is -16 at this request"),
    ([4], [{"type": "power", "left": S1, "right": 2, "trace": 4}], {"s1": 4}, "outside the symbolic vocabulary"),
])
def test_an_extent_the_graph_does_not_give_is_refused_by_name(shape, dims, symbols, said):
    with pytest.raises(ExpressionError, match=said):
        tensor_extents("t", _tensor(shape, dims), symbols)


def _module(branch):
    return importlib.import_module(f"neurobrix.{branch}.prism.profiler")


def _graph(symbols, shape_in, dims_in, shape_out=None, dims_out=None):
    x = {"tensor_id": "input::x", "dtype": "float32", "is_input": True, "input_name": "x", **_tensor(shape_in, dims_in)}
    y = {"tensor_id": "y", "dtype": "float32", **_tensor(shape_out or shape_in, dims_out or dims_in)}
    return {"execution_order": ["op::0"], "input_tensor_ids": ["input::x"], "output_tensor_ids": ["y"],
            "ops": {"op::0": {"op_type": "aten::relu", "input_tensor_ids": ["input::x"], "output_tensor_ids": ["y"]}},
            "tensors": {"input::x": x, "y": y},
            "symbolic_context": {"symbols": {k: {"name": n, "trace_value": v, "source": f"input::x::dim_{i}"}
                                             for k, (n, v, i) in symbols.items()}}}


def _video(**kw):
    sym = lambda sid, was: {"type": "symbol", "id": sid, "trace": was}      # noqa: E731
    return _graph({"s0": ("batch", 1, 0), "s1": ("time", 9, 2), "s2": ("height", 14, 3), "s3": ("width", 22, 4)},
                  [1, 3, 9, 14, 22], [sym("s0", 1), 3, sym("s1", 9), sym("s2", 14), sym("s3", 22)], **kw)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_symbol_takes_the_value_its_name_says(branch):
    """17 frames of 512x768 behind a VAE of 4 and 8: 5 latent frames, 64 rows, 96 columns - `s1` is no height."""
    P = _module(branch)
    request = P.InputConfig(batch_size=2, height=512, width=768, num_frames=17, temporal_compression=4, vae_scale=8)
    profiler = P.ActivationProfiler(_video())
    assert profiler.build_symbol_map(request) == {"s0": 1, "s1": 5, "s2": 64, "s3": 96}
    assert profiler.build_symbol_map(request, placement_floor=True) == {"s0": 1, "s1": 5, "s2": 64, "s3": 96}
    assert profiler.estimate_peak_memory(request, dtype_bytes=4).output_elements == 3 * 5 * 64 * 96


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_graph_of_fixed_extents_binds_nothing(branch):
    P = _module(branch)
    request = P.InputConfig(batch_size=2, height=512, width=512, vae_scale=8, seq_len=7)
    assert P.ActivationProfiler(_graph({}, [1, 4], None)).build_symbol_map(request) == {}


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_sequence_the_request_does_not_state_is_the_built_one(branch):
    P = _module(branch)
    graph = _graph({"s1": ("seq_len", 23, 1)}, [1, 23], [1, S1])
    assert P.ActivationProfiler(graph).build_symbol_map(P.InputConfig()) == {"s1": 23}
    assert P.ActivationProfiler(graph).build_symbol_map(P.InputConfig(seq_len=7)) == {"s1": 7}
    assert P.ActivationProfiler(graph).build_symbol_map(P.InputConfig(seq_len=7), placement_floor=True) == {"s1": 23}


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_symbol_without_its_build_extent_is_refused_by_name(branch):
    P = _module(branch)
    graph = _graph({"s1": ("seq_len", None, 1)}, [1, 23], [1, S1])
    for request in (None, P.InputConfig(seq_len=7)):
        with pytest.raises(ValueError, match=r"symbol s1 \('seq_len'\) states no build extent"):
            P.ActivationProfiler(graph).estimate_peak_memory(request, dtype_bytes=4)


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("missing, flag", [("height", "--height"), ("width", "--width")])
def test_an_encoder_of_pixels_whose_size_nobody_states_is_refused(branch, missing, flag):
    """A graph whose output is smaller than its input reads the request's own pixels."""
    P = _module(branch)
    graph = _video(shape_out=[1, 3, 9, 7, 11], dims_out=[1, 3, 9, 7, 11])
    size = {"height": 512, "width": 768, "num_frames": 17, "temporal_compression": 4, "vae_scale": 8}
    assert P.ActivationProfiler(graph).build_symbol_map(P.InputConfig(**size)) == {"s0": 1, "s1": 17, "s2": 512, "s3": 768}
    with pytest.raises(MissingRuntimeValue, match=flag):
        P.ActivationProfiler(graph).build_symbol_map(P.InputConfig(**{**size, missing: None}))
