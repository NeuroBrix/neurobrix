"""Parity, inertia, real-profile pricing, and end-to-end solve() tests for Echelon 1 (#4145).

Verifies:
1. PyTorch `conv3d_chunks` twin (zero nbxtensor import): DeclaredWorkspace, of_a_tile,
   over_the_op_budget, of_tiled_components; `conv3d_chunked` numerical parity with `F.conv3d`;
   exact live-memory agreement on real `apple_m4_max.yml` and real `volta.yml` vendor files.
2. Echelon 0 absolute inertia and full state restoration (including popping absent `_RUNG_STATE`
   keys) on both branches, plus skip on CPU-only / `NBX_FORCE_STRATEGY`.
3. End-to-end `PrismSolver.solve_smart()` in BOTH PyTorch and Triton:
   - Echelon 1 activation through `solve_smart()` (fails if `try_rung1_parity` call is removed).
   - Mutual exclusion between `plan.component_tiling` and `plan.component_stream` through
     `solve_smart()` (fails if `plan.component_tiling` is removed from `_sliced`).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from neurobrix.core.module.operation_splitter import OperationSplitPlan
from neurobrix.triton.prism import conv3d_chunks as tr_c3
from neurobrix.triton.prism.solver import PrismSolver as TritonPrismSolver

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

_TORCH_ONLY = pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed in this venv")
_REPO = Path(__file__).resolve().parents[3]
_VENDORS = _REPO / "src" / "neurobrix" / "config" / "vendors"


def _pytorch_c3():
    from neurobrix.pytorch.prism import conv3d_chunks as pt_c3
    return pt_c3


def _pytorch_solver():
    from neurobrix.pytorch.prism.solver import PrismSolver as PyTorchPrismSolver
    return PyTorchPrismSolver


def _vendor_memory(rel: str) -> dict:
    return dict(yaml.safe_load((_VENDORS / rel).read_text(encoding="utf-8"))["memory"])


def _synth_conv3d_graph(channels: int = 128) -> dict:
    def _sym(sid, val=1):
        return {"type": "symbol", "id": sid, "trace": val}
    dims = [_sym("s0"), channels, _sym("s1"), _sym("s2", 14), _sym("s3", 22)]
    held = [1, channels, 1, 14, 22]
    weight = [channels, channels, 3, 3, 3]
    return {
        "format": "tensor_dag", "version": "0.1",
        "input_tensor_ids": ["input::z"], "output_tensor_ids": ["conv::out_0"],
        "tensors": {
            "input::z": {"input_name": "z", "dtype": "float16", "shape": held, "symbolic_shape": {"dims": dims}},
            "param::w": {"dtype": "float16", "shape": weight, "is_parameter": True, "symbolic_shape": {"dims": weight}},
            "conv::out_0": {"dtype": "float16", "shape": held, "symbolic_shape": {"dims": dims}},
        },
        "ops": {
            "conv": {
                "op_type": "aten::convolution",
                "input_tensor_ids": ["input::z", "param::w"],
                "output_tensor_ids": ["conv::out_0"],
                "input_shapes": [held, weight],
                "attributes": {"stride": [1, 1, 1], "padding": [1, 1, 1], "dilation": [1, 1, 1], "transposed": False, "groups": 1},
            }
        },
        "execution_order": ["conv"],
        "symbolic_context": {
            "symbols": {
                sid: {"name": name, "trace_value": 1, "source": f"input::z::dim_{dim}", "constraints": {"min": 1}}
                for sid, name, dim in (("s0", "batch", 0), ("s1", "time", 2), ("s2", "height", 3), ("s3", "width", 4))
            },
            "expressions": {},
        },
    }


def _write_synth_tiled_container(root: Path, channels: int = 128) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cdir = root / "components" / "vae"
    cdir.mkdir(parents=True, exist_ok=True)
    (root / "runtime").mkdir(exist_ok=True)
    import hashlib
    graph_bytes = json.dumps(_synth_conv3d_graph(channels)).encode("utf-8")
    vendor_tiling = {
        "format": "vendor_tiling",
        "version": 1,
        "clip_graph_sha256": hashlib.sha256(graph_bytes).hexdigest(),
        "method": "ramp_crop",
        "in_axes": [3, 4], "out_axes": [3, 4],
        "tile": [32, 32],
        "stride": [24, 24],
        "blend": [8, 8],
        "scale": [1, 1],
        "tiles_when": "always",
        "tail_component": None,
        "source": ["synthetic-vendor-ref"],
    }
    files = {
        "manifest.json": {
            "nbx_container_version": "0.2", "model_name": root.name, "family": "video", "dtype": "float16",
            "components": {"vae": {"type": "neural", "backbone": "vae", "blocks": 0, "globals": 1}},
        },
        "topology.json": {"flow": {"type": "iterative_process", "pre_loop": [], "loop": {"components": []}, "post_loop": ["vae"]}},
        "runtime/variables.json": {},
        "runtime/defaults.json": {},
        "components/vae/graph.json": json.loads(graph_bytes),
        "components/vae/vendor_tiling.json": vendor_tiling,
        "components/vae/profile.json": {"config": {"creator_dtype": "float16"}},
        "components/vae/runtime.json": {},
        "components/vae/neurotax_map.json": {},
        "components/vae/weights_index.json": {"tensors": {}},
    }
    for rel, content in files.items():
        (root / rel).write_text(json.dumps(content), encoding="utf-8")
    return root


def test_pytorch_conv3d_chunks_imports_zero_nbxtensor():
    src = (_REPO / "src/neurobrix/pytorch/prism/conv3d_chunks.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("nbxtensor"), alias.name
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("nbxtensor"), node.module


@_TORCH_ONLY
def test_conv3d_chunked_numerical_parity_and_real_vendor_pricing():
    import torch.nn.functional as F
    from neurobrix.pytorch.core.module.operation_splitter import conv3d_chunked
    from neurobrix.pytorch import operation_split_sizes as op_sizes
    pt_c3 = _pytorch_c3()

    torch.manual_seed(0)
    for pt in (0, 1, 2):
        for st in (1, 2):
            for dt in (1, 2):
                x = torch.randn(1, 4, 9, 6, 6)
                w = torch.randn(3, 4, 3, 3, 3)
                b = torch.randn(3)
                ref = F.conv3d(x, w, b, stride=(st, 1, 1), padding=(pt, 1, 1), dilation=(dt, 1, 1))
                got = conv3d_chunked(x, w, b, stride=(st, 1, 1), padding=(pt, 1, 1), dilation=(dt, 1, 1))
                assert torch.allclose(ref, got, atol=1e-5, rtol=1e-5)

    # Real Apple M4 Max vendor file vs real Volta vendor file
    m4_mem = _vendor_memory("apple/apple_m4_max.yml")
    v100_mem = _vendor_memory("nvidia/volta.yml")
    uid = "aten.convolution::0"
    attrs = {"op_uid": uid, "args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1]}

    # Long video shape T=49: chunked holds padded_chunk + chunk_out + ws(chunk_in), strictly < whole on M4 Max
    x49, w49 = (1, 128, 49, 480, 848), (128, 128, 3, 3, 3)
    dw_m4_w = pt_c3.DeclaredWorkspace(m4_mem, "apple_m4_max", ())
    dw_m4_c = pt_c3.DeclaredWorkspace(m4_mem, "apple_m4_max", (uid,))
    whole_m4 = dw_m4_w(x49, w49, attrs, 2, 2)
    chunk_m4 = dw_m4_c(x49, w49, attrs, 2, 2)
    _need, frame = op_sizes.conv3d_need(x49, w49, [1, 1, 1], [1, 1, 1], [1, 1, 1], 2, 2)
    tc = min(op_sizes.chunk_frames(frame), 49)
    t_in_chunk = (tc - 1) + 2 + 1
    expected_chunk_in = 1 * 128 * t_in_chunk * 480 * 848 * 2
    expected_chunk_out = 1 * 128 * tc * 480 * 848 * 2
    # Exact match against real live tensors of conv3d_chunked (padded chunk + chunk output + vendor ws on chunk)
    assert chunk_m4 == expected_chunk_in + expected_chunk_out + expected_chunk_in
    assert chunk_m4 < whole_m4
    assert dw_m4_w.lighter_in_chunks(uid) == frozenset({uid})

    # Short clip T=9: chunked holds MORE than whole -> honestly refused on M4 Max
    x9, w9 = (1, 512, 9, 512, 512), (512, 512, 3, 3, 3)
    dw_m4_9 = pt_c3.DeclaredWorkspace(m4_mem, "apple_m4_max", ())
    _ = dw_m4_9(x9, w9, attrs, 2, 2)
    assert dw_m4_9.lighter_in_chunks(uid) == frozenset()

    # Real Volta vendor file (frac=0.0): whole workspace is 0 -> never chunks
    dw_v = pt_c3.DeclaredWorkspace(v100_mem, "volta", ())
    assert dw_v(x49, w49, attrs, 2, 2) == 0
    assert dw_v.lighter_in_chunks(uid) == frozenset()


def test_of_a_tile_and_of_tiled_components_and_over_the_op_budget():
    pt_c3 = _pytorch_c3()
    m4_mem = _vendor_memory("apple/apple_m4_max.yml")
    x49, w49 = (1, 128, 49, 480, 848), (128, 128, 3, 3, 3)
    attrs = {"op_uid": "aten.convolution::0", "args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1]}

    def peak_of(chunked):
        dw = pt_c3.DeclaredWorkspace(m4_mem, "apple_m4_max", chunked)
        return dw(x49, w49, attrs, 2, 2), "aten.convolution::0", dw

    whole_peak = peak_of(frozenset())[0]
    assert pt_c3.of_a_tile(peak_of, whole_peak + 1024) == (frozenset(), whole_peak)
    c1, p1 = pt_c3.of_a_tile(peak_of, whole_peak - 1)
    assert c1 == frozenset({"aten.convolution::0"}) and p1 < whole_peak

    vae_whole = OperationSplitPlan("vae")
    vae_whole.add_tiled_op("aten.convolution::99", "aten::convolution", 4)
    vae_whole.inplace_adds = ["aten.add::1"]
    other = OperationSplitPlan("transformer")
    kept = pt_c3.of_tiled_components(
        {"vae": vae_whole, "transformer": other},
        {"vae": {"vendor": "ramp_crop", "conv3d_chunks": ["aten.convolution::27"]}},
        OperationSplitPlan,
    )
    assert kept["vae"].conv3d_chunks == ["aten.convolution::27"] and kept["vae"].tiled_ops == [] and kept["vae"].inplace_adds == []
    assert "vae" not in pt_c3.of_tiled_components({"vae": vae_whole}, {"vae": {"vendor": "ramp_crop"}}, OperationSplitPlan)

    graph = {
        "execution_order": ["c5", "c5_trans", "c4_no_attrs"],
        "tensors": {
            "x5": {"shape": [1, 256, 64, 512, 512]}, "w5": {"shape": [256, 256, 3, 3, 3]},
            "x4": {"shape": [1, 128, 256, 256]}, "w4": {"shape": [128, 128, 3, 3]},
        },
        "ops": {
            "c5": {"op_type": "aten::convolution", "input_tensor_ids": ["x5", "w5"],
                   "attributes": {"args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1]}},
            "c5_trans": {"op_type": "aten::convolution", "input_tensor_ids": ["x5", "w5"],
                         "attributes": {"args": [None, None, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], True, [0, 0, 0], 1]}},
            "c4_no_attrs": {"op_type": "aten::convolution", "input_tensor_ids": ["x4", "w4"], "attributes": {}},
        },
    }
    prof = SimpleNamespace(_resolve_shape=lambda meta, sym: list(meta["shape"]))
    assert pt_c3.over_the_op_budget(graph, prof, {}, 2, 1024) == ["c5"]


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_rung1_inertia_cpu_skip_and_full_restore_including_absent_keys(branch, monkeypatch):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("PyTorch not installed")
    mod = tr_c3 if branch == "triton" else _pytorch_c3()
    gpu_prof = SimpleNamespace(devices=[SimpleNamespace(device_string="cuda:0", has_unified_memory=False)])
    cpu_prof = SimpleNamespace(devices=[SimpleNamespace(device_string="cpu", has_unified_memory=False)])

    class DummySolver:
        _RUNG_STATE = ("_strategies_tried", "_component_tiling", "_component_stream", "_absent_during_rung0")

        def __init__(self):
            self._rung1_parity = False
            self._pre_declared = ({"vae": SimpleNamespace(total_bytes=100)}, "ic0")
            self._strategies_tried = ["s0"]
            self._component_tiling = {"vae": {"vendor": "ramp_crop", "tile_stream": [1, 27]}}
            self._component_stream = {}
            self._cfg_split, self._cfg_split_reason = ["transformer"], "orig"
            self._token_split, self._swap_values = True, True
            self._regions_beyond_walls, self._outputs_on_host = True, False
            self._later_rung_refusals = {"r0": "why0"}
            self._cut_basis = {"vae": "basis0"}
            self.calls = 0

        def _holds_on_accelerator(self, c):
            return c.get("on_gpu", False)

        def _declared_streams(self, container, mem, profile):
            self.calls += 1
            self._absent_during_rung0 = "leaked"
            self._component_tiling["vae"] = {"vendor": "ramp_crop", "tile_stream": [1, 8, 8, 8, 3]}

        def _prepare_devices(self, profile): return []
        def _evaluate_all_strategies(self, *a, **kw): return [{"on_gpu": False}]
        def _split_guidance_batch(self, *a, **kw): return None
        def _split_token_axis(self, *a, **kw): return None
        def _park_values_between_pieces(self, *a, **kw): return None

    # 1. Rung 0 holds on accelerator -> never runs
    s = DummySolver()
    assert mod.try_rung1_parity(s, [{"on_gpu": True}], [], gpu_prof, None, [], "ic0", {}, {}) is None
    assert s.calls == 0

    # 2. CPU-only profile -> never runs
    assert mod.try_rung1_parity(s, [{"on_gpu": False}], [], cpu_prof, None, [], "ic0", {}, {}) is None
    assert s.calls == 0

    # 3. NBX_FORCE_STRATEGY -> never runs
    monkeypatch.setenv("NBX_FORCE_STRATEGY", "single_gpu")
    assert mod.try_rung1_parity(s, [{"on_gpu": False}], [], gpu_prof, None, [], "ic0", {}, {}) is None
    assert s.calls == 0
    monkeypatch.delenv("NBX_FORCE_STRATEGY")

    # 4. Echelon 1 fails -> restores all keys AND pops absent keys
    assert mod.try_rung1_parity(s, [{"on_gpu": False}], [], gpu_prof, None, [], "ic0", {}, {}) is None
    assert s.calls == 1
    assert s._rung1_parity is False
    assert not hasattr(s, "_absent_during_rung0")
    assert s._component_tiling == {"vae": {"vendor": "ramp_crop", "tile_stream": [1, 27]}}
    assert s._cut_basis == {"vae": "basis0"}


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_solve_smart_end_to_end_triggers_rung1_and_excludes_concurrent_stream(branch, tmp_path, monkeypatch):
    """Real PrismSolver.solve_smart() integration & anti-mutant test for both branches.

    Kills both QA mutants:
    1. Replacing the `try_rung1_parity(...)` call in `solver.py` with `None` -> RED.
    2. Removing `| set(plan.component_tiling or {})` from `_sliced` in `solver.py` -> RED.
    """
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import importlib, tempfile
    from neurobrix import branch_door
    from neurobrix.nbx import NBXContainer
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    S = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    L = importlib.import_module(f"neurobrix.{branch}.prism.loader")
    LC = importlib.import_module(f"neurobrix.{branch}.prism.load_ceiling")
    HF = importlib.import_module(f"neurobrix.{branch}.prism.host_footprint")
    HM = importlib.import_module("nbxtensor.backend.host_memory" if branch == "triton" else "neurobrix.core.host_memory")
    DR = importlib.import_module(f"neurobrix.{branch}.prism.memory_budget").DeviceReading
    st = HM.MemoryState(total_mb=257530, available_mb=200000, source="pinned host")
    for mod in (S, LC, HM):
        monkeypatch.setattr(mod, "memory_state", lambda: st)
    monkeypatch.setattr(HF, "process_footprint_now", lambda: 0)
    monkeypatch.setattr(S, "read_device_sharing", lambda _i: DR(kind="device", capacity_mb=32501, free_mb=32195, own_context_mb=306, measured=True, source="pinned V100"))
    v100_spec = {
        "id": "synth-v100-32gb", "vendor": "dell",
        "cpu": {"model": "Xeon", "cores": 16, "threads": 32, "ram_mb": 257530, "architecture": "x86_64", "features": []},
        "devices": [{"index": 0, "brand": "nvidia", "model": "Tesla V100-SXM2-32GB", "memory_mb": 32768,
                     "runtime_total_mb": 32501, "runtime_context_mb": {"compiled": 306, "triton": 306}, "compute_capability": "7.0",
                     "supports_dtypes": ["float32", "float16"], "architecture": "volta", "pcie_version": "3.0"}],
        "interconnect": {"groups": []},
    }
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "synth-v100-32gb.yml").write_text(yaml.safe_dump(v100_spec), encoding="utf-8")
        monkeypatch.setattr(L, "HARDWARE_DIR", Path(d))
        prof = L.load_profile("synth-v100-32gb")
    if branch == "triton":
        from neurobrix.triton.prism.profiler import InputConfig
        SolverCls = TritonPrismSolver
        mode = "triton"
    else:
        from neurobrix.pytorch.prism.profiler import InputConfig
        SolverCls = _pytorch_solver()
        mode = "compiled"

    root = _write_synth_tiled_container(tmp_path / f"Synth-Rung1-{branch}", channels=64)
    container = NBXContainer.load(str(root))
    req = InputConfig(batch_size=1, height=64, width=64, num_frames=16, vae_scale=1, temporal_compression=1)

    # Part A: Echelon 0 fails to hold on accelerator, Echelon 1 succeeds via real solve_smart()
    orig_eval = SolverCls._evaluate_all_strategies
    seen_rung1_flags = []

    def gated_eval(self, *args, **kwargs):
        seen_rung1_flags.append(bool(getattr(self, "_rung1_parity", False)))
        if not getattr(self, "_rung1_parity", False):
            return []
        # Inject a residual _component_stream entry for the tiled component to verify plan assembly excludes it
        self._component_stream["vae"] = {"schedule": [1, 15], "activation_bytes": 1024}
        return orig_eval(self, *args, **kwargs)

    monkeypatch.setattr(SolverCls, "_evaluate_all_strategies", gated_eval)
    monkeypatch.setattr(SolverCls, "_split_guidance_batch", lambda self, *a, **kw: None)
    monkeypatch.setattr(SolverCls, "_split_token_axis", lambda self, *a, **kw: None)
    monkeypatch.setattr(SolverCls, "_park_values_between_pieces", lambda self, *a, **kw: None)

    solver = SolverCls()
    plan = solver.solve_smart(container, prof, req, mode=mode)
    # Must have tried Echelon 0 (False) then Echelon 1 (True)
    assert False in seen_rung1_flags and True in seen_rung1_flags
    assert "vae" in plan.component_tiling
    assert not str(plan.components["vae"].device).startswith("cpu")
    # Residual _component_stream entry MUST be excluded when component is in plan.component_tiling
    assert "vae" not in plan.component_stream
