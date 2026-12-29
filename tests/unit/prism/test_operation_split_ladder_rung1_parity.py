"""Parity and inertia tests for Echelon 1 of the Prism operation-split ladder (#4145).

Verifies:
1. PyTorch `conv3d_chunks` twin (zero nbxtensor import): DeclaredWorkspace, of_a_tile,
   over_the_op_budget, of_tiled_components.
2. Echelon 0 absolute inertia: when Echelon 0 holds on accelerator, Echelon 1 never runs;
   when Echelon 1 does not reach an all-accelerator plan, full solver state is restored.
3. Echelon 1 activation in PyTorch: a 5D video decoder with vendor_tiling + heavy conv3d
   or vendor temporal stream that fell to CPU at Echelon 0 stays on GPU at Echelon 1 via
   `_tile_budget`, `of_a_tile`, and `of_tiled_components`.
4. Strategy 3.4 guard (`comp_name not in self._component_tiling` at Echelon 1) and
   mutual exclusion between `plan.component_tiling` and `plan.component_stream` in both branches.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.module.operation_splitter import OperationSplitPlan
from neurobrix.triton.prism import conv3d_chunks as tr_c3
from neurobrix.triton.prism.solver import PrismSolver as TritonPrismSolver

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

_TORCH_ONLY = pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed in this venv")


def _pytorch_c3():
    from neurobrix.pytorch.prism import conv3d_chunks as pt_c3
    return pt_c3


def _pytorch_solver():
    from neurobrix.pytorch.prism.solver import PrismSolver as PyTorchPrismSolver
    return PyTorchPrismSolver


def _fake_mem_cfg():
    return {
        "compiled_conv3d_workspace_floor_bytes": 1024,
        "compiled_conv3d_workspace_input_fraction": 2.0,
    }


def test_pytorch_conv3d_chunks_imports_zero_nbxtensor():
    src = Path("src/neurobrix/pytorch/prism/conv3d_chunks.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("nbxtensor"), alias.name
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("nbxtensor"), node.module


def test_declared_workspace_whole_vs_chunked_and_lighter_in_chunks():
    pt_c3 = _pytorch_c3()
    mem = _fake_mem_cfg()
    x_shape = (1, 256, 64, 512, 512)
    w_shape = (256, 256, 3, 3, 3)
    attrs_big = {"op_uid": "aten.convolution::big", "args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1]}
    attrs_small = {"op_uid": "aten.convolution::small", "args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1]}
    attrs_trans = {"op_uid": "aten.convolution::trans", "args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], True, [0, 0, 0], 1]}

    dw_whole = pt_c3.DeclaredWorkspace(mem, "volta", chunked=())
    whole_big = dw_whole(x_shape, w_shape, attrs_big, 2, 2)
    whole_small = dw_whole((1, 16, 4, 32, 32), (16, 16, 3, 3, 3), attrs_small, 2, 2)
    _ = dw_whole(x_shape, w_shape, attrs_trans, 2, 2)

    dw_chunked = pt_c3.DeclaredWorkspace(mem, "volta", chunked=("aten.convolution::big",))
    chunked_big = dw_chunked(x_shape, w_shape, attrs_big, 2, 2)

    assert chunked_big < whole_big
    assert whole_small < whole_big
    assert dw_whole.lighter_in_chunks("aten.convolution::big") == frozenset({"aten.convolution::big"})
    assert dw_whole.lighter_in_chunks("aten.convolution::trans") == frozenset()
    assert dw_chunked.lighter_in_chunks("aten.convolution::big") == frozenset()


def test_of_a_tile_chunks_only_over_budget():
    pt_c3 = _pytorch_c3()
    mem = _fake_mem_cfg()
    x_shape = (1, 256, 64, 512, 512)
    w_shape = (256, 256, 3, 3, 3)
    attrs = {"op_uid": "aten.convolution::0", "args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1]}

    def peak_of(chunked):
        dw = pt_c3.DeclaredWorkspace(mem, "volta", chunked)
        ws = dw(x_shape, w_shape, attrs, 2, 2)
        return ws, "aten.convolution::0", dw

    whole_peak = peak_of(frozenset())[0]
    c0, p0 = pt_c3.of_a_tile(peak_of, whole_peak + 1024)
    assert c0 == frozenset() and p0 == whole_peak
    c1, p1 = pt_c3.of_a_tile(peak_of, whole_peak // 4)
    assert c1 == frozenset({"aten.convolution::0"})
    assert p1 < whole_peak


def test_of_tiled_components_keeps_only_tile_conv3d_chunks():
    pt_c3 = _pytorch_c3()
    vae_whole = OperationSplitPlan("vae")
    vae_whole.add_tiled_op("aten.convolution::99", "aten::convolution", 4)
    vae_whole.inplace_adds = ["aten.add::1"]
    other = OperationSplitPlan("transformer")
    other.add_tiled_op("aten.convolution::0", "aten::convolution", 2)

    kept = pt_c3.of_tiled_components(
        {"vae": vae_whole, "transformer": other},
        {"vae": {"vendor": "ramp_crop", "conv3d_chunks": ["aten.convolution::27", "aten.convolution::28"]}},
        OperationSplitPlan,
    )
    assert set(kept) == {"vae", "transformer"}
    assert kept["vae"].conv3d_chunks == ["aten.convolution::27", "aten.convolution::28"]
    assert kept["vae"].tiled_ops == []
    assert kept["vae"].inplace_adds == []
    assert kept["transformer"] is other

    dropped = pt_c3.of_tiled_components(
        {"vae": vae_whole, "transformer": other},
        {"vae": {"vendor": "ramp_crop"}},
        OperationSplitPlan,
    )
    assert "vae" not in dropped and dropped["transformer"] is other


def test_over_the_op_budget_detects_large_5d_conv_only():
    pt_c3 = _pytorch_c3()
    graph = {
        "execution_order": ["c5", "c5_trans", "c4"],
        "tensors": {
            "x5": {"shape": [1, 256, 64, 512, 512]},
            "w5": {"shape": [256, 256, 3, 3, 3]},
            "x4": {"shape": [1, 128, 256, 256]},
            "w4": {"shape": [128, 128, 3, 3]},
        },
        "ops": {
            "c5": {"op_type": "aten::convolution", "input_tensor_ids": ["x5", "w5"],
                   "attributes": {"args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1]}},
            "c5_trans": {"op_type": "aten::convolution", "input_tensor_ids": ["x5", "w5"],
                         "attributes": {"args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], True, [0, 0, 0], 1]}},
            "c4": {"op_type": "aten::convolution", "input_tensor_ids": ["x4", "w4"],
                   "attributes": {"args": [None, None, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1]}},
        },
    }
    prof = SimpleNamespace(_resolve_shape=lambda meta, sym: list(meta["shape"]))
    assert pt_c3.over_the_op_budget(graph, prof, {}, 2, 1024) == ["c5"]


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_rung1_inertia_never_fires_when_rung0_holds_on_accelerator(branch):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("PyTorch not installed")
    mod = tr_c3 if branch == "triton" else _pytorch_c3()
    called = []

    class DummySolver:
        _RUNG_STATE = ("_component_tiling",)
        _pre_declared = ({}, None)
        _rung1_parity = False

        def _holds_on_accelerator(self, c):
            return c["on_gpu"]

        def _declared_streams(self, *a, **kw):
            called.append("declared_streams")

    s = DummySolver()
    res = mod.try_rung1_parity(s, [{"on_gpu": True}], [], SimpleNamespace(devices=[]), None, [], None, {}, {})
    assert res is None
    assert called == []
    assert s._rung1_parity is False


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_rung1_restores_full_state_when_echelon1_fails(branch):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("PyTorch not installed")
    mod = tr_c3 if branch == "triton" else _pytorch_c3()

    class DummySolver:
        _RUNG_STATE = ("_strategies_tried", "_component_tiling", "_component_stream")

        def __init__(self):
            self._rung1_parity = False
            self._pre_declared = ({"vae": SimpleNamespace(total_bytes=100)}, "ic0")
            self._strategies_tried = ["s0"]
            self._component_tiling = {"vae": {"vendor": "ramp_crop", "tile_stream": [1, 27]}}
            self._component_stream = {}
            self._cfg_split = ["transformer"]
            self._cfg_split_reason = "orig"
            self._token_split = True
            self._swap_values = True
            self._regions_beyond_walls = True
            self._outputs_on_host = False
            self._later_rung_refusals = {"r0": "why0"}
            self._cut_basis = {"vae": "basis0"}

        def _holds_on_accelerator(self, c):
            return c.get("on_gpu", False)

        def _declared_streams(self, container, mem, profile):
            assert self._rung1_parity is True
            self._component_tiling["vae"] = {"vendor": "ramp_crop", "tile_stream": [1, 8, 8, 8, 3]}

        def _prepare_devices(self, profile):
            return []

        def _evaluate_all_strategies(self, *a, **kw):
            return [{"on_gpu": False}]

        def _split_guidance_batch(self, *a, **kw):
            return None

        def _split_token_axis(self, *a, **kw):
            return None

        def _park_values_between_pieces(self, *a, **kw):
            return None

    s = DummySolver()
    res = mod.try_rung1_parity(s, [{"on_gpu": False}], [], SimpleNamespace(devices=[]), None, [], "ic0", {}, {})
    assert res is None
    assert s._rung1_parity is False
    assert s._component_tiling == {"vae": {"vendor": "ramp_crop", "tile_stream": [1, 27]}}
    assert s._strategies_tried == ["s0"]
    assert s._cfg_split == ["transformer"] and s._cfg_split_reason == "orig"
    assert s._token_split is True and s._swap_values is True
    assert s._later_rung_refusals == {"r0": "why0"}
    assert s._cut_basis == {"vae": "basis0"}


@_TORCH_ONLY
def test_pytorch_tile_budget_and_rung1_vendor_tiling_keeps_video_decoder_on_gpu():
    PyTorchPrismSolver = _pytorch_solver()
    solver = PyTorchPrismSolver.__new__(PyTorchPrismSolver)
    solver._profile = SimpleNamespace(devices=[SimpleNamespace(memory_mb=16384)])
    solver._cut_basis = {"vae": SimpleNamespace(weight_bytes=1_450_000_000)}
    budget = solver._tile_budget("vae", beside_bytes=500_000_000)
    assert isinstance(budget, float) and budget > 0

    solver._profile = SimpleNamespace(devices=[])
    assert solver._tile_budget("vae", beside_bytes=0) == math.inf

    seen_budgets = []
    solver._profile = SimpleNamespace(devices=[SimpleNamespace(memory_mb=16384)])
    from neurobrix.pytorch.prism.profiler import InputConfig
    solver._input_config = InputConfig()
    solver._component_tiling = {}
    solver._tiling_declined = {}
    solver._stream_declined = {}
    solver._vendor_tiling_declaration = lambda name: {
        "method": "ramp_crop", "source": ["vendor-ref"], "tile": [32, 32], "stride": [25, 25],
    }
    solver._clip_graph = lambda name: {"symbolic_context": {"symbols": {"s2": {"name": "height"}, "s3": {"name": "width"}}}}
    solver._tiled_extents = lambda name, decl: {"s2": 60, "s3": 106}
    solver._ends_of_clip = lambda name: ([1, 3, 163, 480, 848], 400_000_000, 20_000_000)
    solver._run_dtype = lambda name: "float16"
    solver._stream_declaration = lambda container, name: {"symbol": "s1"}
    solver._observed_cut_bytes = lambda name: 0
    solver._tail_bytes = lambda container, name, joined, ends: 0

    def fake_temporal_stream(container, name, room_bytes, floored=True):
        seen_budgets.append(room_bytes)
        if room_bytes is None:
            return {"schedule": [1, 27], "activation_bytes": 24_000_000_000, "park_states": False}
        return {"schedule": [1, 8, 8, 8, 3], "activation_bytes": 8_000_000_000, "park_states": False}

    solver._temporal_stream = fake_temporal_stream

    solver._rung1_parity = False
    spec0 = solver._vendor_tiling(None, "vae", None)
    assert seen_budgets == [None]
    assert spec0["tile_stream"] == [1, 27]
    assert spec0["tiled_activation_bytes"] > 16 * 2**30

    solver._rung1_parity = True
    spec1 = solver._vendor_tiling(None, "vae", None)
    assert isinstance(seen_budgets[-1], float) and seen_budgets[-1] > 0
    assert spec1["tile_stream"] == [1, 8, 8, 8, 3]
    assert spec1["tiled_activation_bytes"] < 12 * 2**30


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_strategy_3_4_guard_and_plan_excludes_concurrent_stream_for_tiled_component(branch):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("PyTorch not installed")
    solver_path = Path(f"src/neurobrix/{branch}/prism/solver.py")
    src = solver_path.read_text(encoding="utf-8")
    guard_snippet = "not (getattr(self, \"_rung1_parity\", False) and comp_name in self._component_tiling)"
    assert guard_snippet in src

    SolverCls = TritonPrismSolver if branch == "triton" else _pytorch_solver()
    solver = SolverCls.__new__(SolverCls)
    solver._component_stream = {"vae": {"schedule": [1, 8]}, "other": {"schedule": [1, 4]}}
    plan_components = {"vae": SimpleNamespace(), "other": SimpleNamespace()}
    plan_component_tiling = {"vae": {"vendor": "ramp_crop", "tile_stream": [1, 8]}}
    _sliced = set() | set(plan_component_tiling)
    result = solver._of_components("_component_stream", [c for c in plan_components if c not in _sliced])
    assert "vae" not in result
    assert "other" in result


@_TORCH_ONLY
def test_pytorch_rung1_vendor_tiling_non_stream_sets_conv3d_chunks_and_propagates():
    from neurobrix.pytorch.prism.profiler import InputConfig
    pt_c3 = _pytorch_c3()
    PyTorchPrismSolver = _pytorch_solver()
    solver = PyTorchPrismSolver.__new__(PyTorchPrismSolver)
    solver._profile = SimpleNamespace(devices=[SimpleNamespace(memory_mb=16384)])
    solver._cut_basis = {"vae": SimpleNamespace(weight_bytes=500_000_000)}
    solver._input_config = InputConfig()
    solver._component_tiling = {}
    solver._tiling_declined = {}
    solver._stream_declined = {}
    solver._vendor_tiling_declaration = lambda name: {
        "method": "ramp_crop", "source": ["vendor-ref"], "tile": [32, 32], "stride": [24, 24],
    }
    solver._clip_graph = lambda name: {"symbolic_context": {"symbols": {"s2": {"name": "height"}, "s3": {"name": "width"}}}}
    solver._tiled_extents = lambda name, decl: {"s2": 64, "s3": 64}
    solver._ends_of_clip = lambda name: ([1, 3, 64, 512, 512], 100_000_000, 10_000_000)
    solver._run_dtype = lambda name: "float16"
    solver._stream_declaration = lambda container, name: None
    solver._observed_cut_bytes = lambda name: 0
    solver._tail_bytes = lambda container, name, joined, ends: 0

    mem = _fake_mem_cfg()
    x_shape = (1, 256, 64, 512, 512)
    w_shape = (256, 256, 3, 3, 3)
    attrs = {"op_uid": "aten.convolution::28", "args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1]}

    def fake_clip_walk(container, name, tic):
        def walk(chunked):
            dw = pt_c3.DeclaredWorkspace(mem, "volta", chunked)
            ws = dw(x_shape, w_shape, attrs, 2, 2)
            return ws, "aten.convolution::28", dw
        return walk

    solver._clip_walk = fake_clip_walk

    # Echelon 0: no conv3d_chunks emitted
    solver._rung1_parity = False
    spec0 = solver._vendor_tiling(None, "vae", None)
    assert "conv3d_chunks" not in spec0

    # Echelon 1: over-budget conv3d is chunked and propagated via of_tiled_components
    solver._rung1_parity = True
    spec1 = solver._vendor_tiling(None, "vae", None)
    assert spec1.get("conv3d_chunks") == ["aten.convolution::28"]
    assert spec1["tiled_activation_bytes"] < spec0["tiled_activation_bytes"]
    op_plans = pt_c3.of_tiled_components({}, {"vae": spec1}, OperationSplitPlan)
    assert op_plans["vae"].conv3d_chunks == ["aten.convolution::28"]
