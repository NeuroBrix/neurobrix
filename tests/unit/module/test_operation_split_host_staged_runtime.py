"""Numerical accuracy, real-TensorDAG, contract, and anti-mutant tests for HostStagedSplitter /
HostStagedPiece and ChunkedPiece(host_outputs=True) in both PyTorch and Triton branches (+ nbx_notorch).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NBXTENSOR = importlib.util.find_spec("nbxtensor") is not None

if HAS_TORCH:
    import torch
    import torch.nn.functional as TF
    from neurobrix.pytorch.core.module import operation_split_host as pt_host
    from neurobrix.pytorch.strategies.value_parking import to_host as pt_to_host

if HAS_NBXTENSOR:
    from nbxtensor import Tensor as NbxTensor, device as nbx_device
    import nbxtensor.nn.functional as NNF
    from neurobrix.triton.core.module import operation_split_host as tr_host
    from neurobrix.triton.strategies.value_parking import to_host as tr_to_host

from neurobrix.core.module import operation_splitter as core_splitter
from tests.unit.prism._cut_graphs import token_axis_graph


def _np(t: Any) -> np.ndarray:
    if HAS_TORCH and isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return t.to_host(pinned=False).numpy() if t.device.kind != "cpu" else t.numpy()


def _make_pt(arr: np.ndarray, device: str = "cpu") -> Any:
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device)


def _make_nbx(arr: np.ndarray, device: str = "cpu") -> Any:
    t = NbxTensor.from_numpy(np.ascontiguousarray(arr), device="cpu")
    return t.to_device(device) if not str(device).startswith("cpu") else t


def _branches() -> List[str]:
    out = []
    if HAS_TORCH:
        out.append("pytorch")
    if HAS_NBXTENSOR:
        out.append("triton")
    return out


def _mod(branch: str) -> Any:
    return pt_host if branch == "pytorch" else tr_host


def _to_tensor(branch: str, arr: np.ndarray, device: str = "cpu") -> Any:
    return _make_pt(arr, device) if branch == "pytorch" else _make_nbx(arr, device)


def _is_host(branch: str, t: Any) -> bool:
    return t.device.type == "cpu" if branch == "pytorch" else t.device.kind == "cpu"


def _avail_compute_devices(branch: str) -> List[str]:
    if branch == "pytorch":
        devs = ["cpu"]
        if HAS_TORCH and torch.cuda.is_available():
            devs.append("cuda:0")
        elif HAS_TORCH and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            devs.append("mps")
        return devs
    if HAS_NBXTENSOR and nbx_device.available():
        try:
            probe = NbxTensor.from_numpy(np.zeros((2,), dtype=np.float32), device="cpu").to_device(0)
            return [str(probe.device)]
        except Exception:
            pass
    return []


def _require_compute_devices(branch: str) -> List[str]:
    devs = _avail_compute_devices(branch)
    if not devs:
        pytest.skip(f"no GPU visible for {branch} kernel compute in this process")
    return devs


# ---------------------------------------------------------------------------
# 1. Core contract, refusals, and real TensorDAG (param::, wrapped attributes)
# ---------------------------------------------------------------------------

def test_operation_split_plan_all_and_host_staged_chains():
    assert core_splitter.__all__ == ["OperationSplitPlan"]
    plan = core_splitter.OperationSplitPlan("comp0")
    assert plan.is_empty()
    plan.host_staged_chains.append({"first_op": "op0", "last_op": "op2", "op_uids": ["op0", "op1", "op2"]})
    assert not plan.is_empty()
    assert plan.drop_ops({"op1"}) == 1
    assert plan.is_empty()


@pytest.mark.parametrize("branch", _branches())
def test_refused_ops_and_can_split_contract(branch: str):
    mod = _mod(branch)
    for bad in ("aten::sort", "aten::argsort", "aten::topk", "aten::fft_rfft", "aten::fft_irfft", "aten::cumsum", "aten::cumprod", "aten::unknown_custom_op"):
        assert not mod.can_split_host_staged(bad, {}, {})
    if branch == "triton":
        assert not mod.can_split_host_staged("aten::upsample_trilinear3d", {}, {})
        assert not mod.can_split_host_staged("aten::interpolate", {"attrs": {"mode": "trilinear"}}, {})
    for good in ("aten::linear", "aten::silu", "aten::rms_norm", "aten::scaled_dot_product_attention", "aten::conv2d", "aten::native_group_norm", "aten::softmax", "aten::view"):
        assert mod.can_split_host_staged(good, {}, {})

    # Pure-view-only chain must be refused
    view_dag = {"execution_order": ["v0"], "ops": {"v0": {"op_type": "aten::view", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"], "attrs": {"shape": [4, 4]}}}}
    v_res = mod.plan_host_staged_stretch(view_dag, 0, 0, {"x": (16,), "y": (4, 4)}, {"x": 4, "y": 4}, lambda _u: 0, 1024)
    assert isinstance(v_res, mod.HostStagedRefusal)

    for bad_op in ("aten::sort", "aten::topk", "aten::fft_rfft", "aten::cumsum"):
        bad_dag = {"execution_order": ["u0"], "ops": {"u0": {"op_type": bad_op, "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]}}}
        ref = mod.plan_host_staged_stretch(bad_dag, 0, 0, {"x": (8, 8), "y": (8, 8)}, {"x": 4, "y": 4}, lambda _u: 0, 64)
        assert isinstance(ref, mod.HostStagedRefusal) and ref.op_uid == "u0" and ref.required_bytes > 0
        spec_bad = mod.HostStagedSpec(
            first_op="u0", last_op="u0", op_uids=["u0"], op_class=1,
            split_axis=0, num_slices=2, slice_len=4, total_extent=8,
            sliced_input_tids=["x"], host_output_tids=["y"],
        )
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            mod.HostStagedSplitter(spec_bad, bad_dag, device="cpu")


@pytest.mark.parametrize("branch", _branches())
def test_real_tensor_dag_token_axis_graph_param_exclusion_and_execution(branch: str):
    """Real NeuroBrix TensorDAG (`token_axis_graph`: param::wp, wrapped attributes):
    verifies param:: is excluded from sliced_input_tids, and executes via LayerStreamingStrategy._run_pieces."""
    mod = _mod(branch)
    dag = token_axis_graph()
    shapes = {tid: tuple(meta["shape"]) for tid, meta in dag["tensors"].items()}
    widths = {tid: 4 for tid in dag["tensors"]}

    spec = mod.plan_host_staged_stretch(dag, 0, 0, shapes, widths, lambda _u: 32, 512)
    assert isinstance(spec, mod.HostStagedSpec)
    assert "param::wp" not in spec.sliced_input_tids
    assert spec.sliced_input_tids == ["input::hidden_states"]

    devs = _avail_compute_devices(branch)
    if not devs:
        return
    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy

    rng = np.random.default_rng(11)
    x_np = rng.standard_normal((2, 6, 8)).astype(np.float32)
    wp_np = rng.standard_normal((8,)).astype(np.float32)
    sub = {
        **dag,
        "segment_index": 0,
        "execution_order": ["aten.mul::0"],
        "ops": {"aten.mul::0": dag["ops"]["aten.mul::0"]},
        "segment_input_names": ["hidden_states"],
        "output_tensor_ids": ["aten.mul::0::out_0"],
    }
    holder = _DummyHolder(sub, {"wp": _to_tensor(branch, wp_np, "cpu")}, device=devs[0])
    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"transformer": (devs[0], {})},
        layer_host_staged={"transformer": [spec.to_dict()]},
        layer_swapped=frozenset({"transformer"}),
        layer_swapped_pinned={"transformer": False},
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    strat._nbx_path = lambda _c: "<fake>"
    wrapped = strat._host_stage_stretches("transformer", holder, dag, [["aten.mul::0", "aten.mul::0"]], [holder])
    base = SimpleNamespace(_dag=sub, _persistent_tensor_ids=set(), device=devs[0])
    out = strat._run_pieces("transformer", base, wrapped, {"hidden_states": _to_tensor(branch, x_np, "cpu")})
    np.testing.assert_allclose(_np(out["aten.mul::0::out_0"]), x_np * wp_np, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Class 1: AutoChunk chain, SDPA is_causal=True, bmm, cross-rank broadcast, col_split
# ---------------------------------------------------------------------------

def _build_autochunk_dag() -> Tuple[Dict[str, Any], Dict[str, Tuple[int, ...]], Dict[str, int]]:
    dag = {
        "execution_order": ["op_view", "op_lin1", "op_add", "op_silu", "op_rms", "op_lin2"],
        "tensors": {
            "param::w1": {"is_parameter": True, "weight_name": "w1"},
            "param::b1": {"is_parameter": True, "weight_name": "b1"},
            "param::w_rms": {"is_parameter": True, "weight_name": "w_rms"},
            "param::w2": {"is_parameter": True, "weight_name": "w2"},
            "param::b2": {"is_parameter": True, "weight_name": "b2"},
        },
        "ops": {
            "op_view": {"op_type": "aten::view", "input_tensor_ids": ["x"], "output_tensor_ids": ["t0"], "attrs": {"shape": [16, 8]}},
            "op_lin1": {"op_type": "aten::linear", "input_tensor_ids": ["t0", "param::w1", "param::b1"], "output_tensor_ids": ["t1"]},
            "op_add": {"op_type": "aten::add", "input_tensor_ids": ["t1", "res"], "output_tensor_ids": ["t2"]},
            "op_silu": {"op_type": "aten::silu", "input_tensor_ids": ["t2"], "output_tensor_ids": ["t3"]},
            "op_rms": {"op_type": "aten::rms_norm", "input_tensor_ids": ["t3", "param::w_rms"], "output_tensor_ids": ["t4"], "attrs": {"eps": 1e-6}},
            "op_lin2": {"op_type": "aten::linear", "input_tensor_ids": ["t4", "param::w2", "param::b2"], "output_tensor_ids": ["y"]},
        },
    }
    shapes = {"x": (16, 2, 4), "t0": (16, 8), "t1": (16, 12), "res": (12,), "t2": (16, 12), "t3": (16, 12), "t4": (16, 12), "y": (16, 6)}
    widths = {k: 4 for k in shapes}
    return dag, shapes, widths


def _ref_autochunk(x: np.ndarray, res: np.ndarray, w1: np.ndarray, b1: np.ndarray, w_rms: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    t0 = x.reshape(16, 8)
    t1 = t0 @ w1.T + b1
    t2 = t1 + res
    t3 = t2 / (1.0 + np.exp(-t2))
    rms = np.sqrt(np.mean(t3 * t3, axis=-1, keepdims=True) + 1e-6)
    t4 = (t3 / rms) * w_rms
    return t4 @ w2.T + b2


@pytest.mark.parametrize("branch", _branches())
@pytest.mark.parametrize("pinned", [True, False])
def test_class1_autochunk_plan_pricing_and_host_staging_cpu(branch: str, pinned: bool):
    """Runs on CPU in BOTH branches (and under nbx_notorch), including pinned=True without GPU."""
    mod = _mod(branch)
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((16, 2, 4)).astype(np.float32)
    res_np = rng.standard_normal((12,)).astype(np.float32)  # cross-rank right-aligned broadcast
    w1_np = rng.standard_normal((12, 8)).astype(np.float32) * 0.2
    b1_np = rng.standard_normal((12,)).astype(np.float32) * 0.1
    wrms_np = rng.standard_normal((12,)).astype(np.float32) * 0.5 + 1.0
    w2_np = rng.standard_normal((6, 12)).astype(np.float32) * 0.2
    b2_np = rng.standard_normal((6,)).astype(np.float32) * 0.1
    ref = _ref_autochunk(x_np, res_np, w1_np, b1_np, wrms_np, w2_np, b2_np)

    dag, shapes, widths = _build_autochunk_dag()
    w_bytes = {"op_lin1": w1_np.nbytes + b1_np.nbytes, "op_rms": wrms_np.nbytes, "op_lin2": w2_np.nbytes + b2_np.nbytes}
    budget = sum(w_bytes.values()) + 600
    spec = mod.plan_host_staged_stretch(dag, 0, 5, shapes, widths, lambda u: w_bytes.get(u, 0), budget, pinned=pinned)
    assert isinstance(spec, mod.HostStagedSpec)
    assert spec.op_uids == dag["execution_order"]
    assert spec.num_slices >= 2
    assert spec.pinned is pinned
    assert all(not t.startswith("param::") for t in spec.sliced_input_tids)

    price = mod.price_host_staged_split(spec)
    assert price["peak_device_bytes"] <= budget
    assert mod.HostStagedSpec.from_dict(spec.to_dict()).to_dict() == spec.to_dict()

    def _slice_fn(env: Dict[str, Any], _s: int, _c: int) -> Dict[str, Any]:
        xk, rk = _np(env["x"]), _np(env["res"])
        t2 = xk.reshape(xk.shape[0], 8) @ w1_np.T + b1_np + rk
        t3 = t2 / (1.0 + np.exp(-t2))
        t4 = (t3 / np.sqrt(np.mean(t3 * t3, axis=-1, keepdims=True) + 1e-6)) * wrms_np
        return {"y": _to_tensor(branch, (t4 @ w2_np.T + b2_np).astype(np.float32), "cpu")}

    splitter = mod.HostStagedSplitter(spec, dag, device="cpu", run_slice_fn=_slice_fn)
    out = splitter.run({"x": _to_tensor(branch, x_np, "cpu"), "res": _to_tensor(branch, res_np, "cpu")})["y"]
    assert _is_host(branch, out)
    if not pinned:
        assert splitter.transit is not None and splitter.transit.allocations == 1
    np.testing.assert_allclose(_np(out), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("branch", _branches())
@pytest.mark.parametrize("pinned", [True, False])
def test_class1_autochunk_chain_accuracy_kernels(branch: str, pinned: bool):
    devs = _require_compute_devices(branch)
    mod = _mod(branch)
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((16, 2, 4)).astype(np.float32)
    res_np = rng.standard_normal((12,)).astype(np.float32)
    w1_np = rng.standard_normal((12, 8)).astype(np.float32) * 0.2
    b1_np = rng.standard_normal((12,)).astype(np.float32) * 0.1
    wrms_np = rng.standard_normal((12,)).astype(np.float32) * 0.5 + 1.0
    w2_np = rng.standard_normal((6, 12)).astype(np.float32) * 0.2
    b2_np = rng.standard_normal((6,)).astype(np.float32) * 0.1
    ref = _ref_autochunk(x_np, res_np, w1_np, b1_np, wrms_np, w2_np, b2_np)

    dag, shapes, widths = _build_autochunk_dag()
    w_bytes = {"op_lin1": w1_np.nbytes + b1_np.nbytes, "op_rms": wrms_np.nbytes, "op_lin2": w2_np.nbytes + b2_np.nbytes}
    spec = mod.plan_host_staged_stretch(dag, 0, 5, shapes, widths, lambda u: w_bytes.get(u, 0), sum(w_bytes.values()) + 600, pinned=pinned)
    assert isinstance(spec, mod.HostStagedSpec)

    for dev in devs:
        inputs = {"x": _to_tensor(branch, x_np, "cpu"), "res": _to_tensor(branch, res_np, "cpu")}
        weights = {k: _to_tensor(branch, v, "cpu") for k, v in (("w1", w1_np), ("b1", b1_np), ("w_rms", wrms_np), ("w2", w2_np), ("b2", b2_np))}
        out1 = mod.HostStagedSplitter(spec, dag, device=dev, weights=weights).run(inputs)["y"]
        spec_alt = mod.HostStagedSpec.from_dict({**spec.to_dict(), "slice_len": max(1, spec.slice_len // 2)})
        out2 = mod.HostStagedSplitter(spec_alt, dag, device=dev, weights=weights).run(inputs)["y"]
        assert _is_host(branch, out1)
        np.testing.assert_allclose(_np(out1), ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(_np(out1), _np(out2), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("branch", _branches())
def test_class1_sdpa_causal_and_pricing_plus_bmm_and_col_split(branch: str):
    mod = _mod(branch)
    # 1. Verify SDPA pricing keeps K and V fixed (not sliced) and refuses if K+V > budget
    sdpa_dag = {
        "execution_order": ["sdpa0"],
        "ops": {"sdpa0": {"op_type": "aten::scaled_dot_product_attention", "input_tensor_ids": ["q", "k", "v"], "output_tensor_ids": ["o"], "attrs": {"is_causal": True}}},
    }
    sh_sdpa = {"q": (1, 2, 8, 4), "k": (1, 2, 8, 4), "v": (1, 2, 8, 4), "o": (1, 2, 8, 4)}
    w_sdpa = {k: 4 for k in sh_sdpa}
    kv_bytes = 2 * (1 * 2 * 8 * 4 * 4)
    ref_small = mod.plan_host_staged_stretch(sdpa_dag, 0, 0, sh_sdpa, w_sdpa, lambda _u: 0, kv_bytes - 1)
    assert isinstance(ref_small, mod.HostStagedRefusal)
    spec_causal = mod.plan_host_staged_stretch(sdpa_dag, 0, 0, sh_sdpa, w_sdpa, lambda _u: 0, kv_bytes + 512)
    assert isinstance(spec_causal, mod.HostStagedSpec)
    assert spec_causal.sliced_input_tids == ["q"]
    assert spec_causal.peak_device_bytes >= kv_bytes

    devs = _require_compute_devices(branch)
    rng = np.random.default_rng(7)
    q_np = rng.standard_normal((1, 2, 8, 4)).astype(np.float32)
    k_np = rng.standard_normal((1, 2, 8, 4)).astype(np.float32)
    v_np = rng.standard_normal((1, 2, 8, 4)).astype(np.float32)
    # Causal reference
    scores = np.matmul(q_np, np.swapaxes(k_np, -2, -1)) / np.sqrt(4.0)
    causal = np.tril(np.ones((8, 8), dtype=bool))
    scores = np.where(causal, scores, -1e9)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    ref_causal = np.matmul(np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True), v_np)

    spec_c2 = mod.HostStagedSpec.from_dict({**spec_causal.to_dict(), "slice_len": 4, "num_slices": 2})
    for dev in devs:
        out_c = mod.HostStagedSplitter(spec_c2, sdpa_dag, device=dev).run({
            "q": _to_tensor(branch, q_np, "cpu"), "k": _to_tensor(branch, k_np, "cpu"), "v": _to_tensor(branch, v_np, "cpu"),
        })["o"]
        assert _is_host(branch, out_c)
        np.testing.assert_allclose(_np(out_c), ref_causal, rtol=1e-4, atol=1e-4)

    # 2. bmm(A(1, 8, 4), B(1, 4, 6)) with sh[0] == 1 -> split_axis=1, B must NOT be sliced on K
    a_np = rng.standard_normal((1, 8, 4)).astype(np.float32)
    b_np = rng.standard_normal((1, 4, 6)).astype(np.float32)
    bmm_dag = {"execution_order": ["b0"], "ops": {"b0": {"op_type": "aten::bmm", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["y"]}}}
    bmm_spec = mod.plan_host_staged_stretch(bmm_dag, 0, 0, {"a": (1, 8, 4), "b": (1, 4, 6), "y": (1, 8, 6)}, {"a": 4, "b": 4, "y": 4}, lambda _u: 0, 256)
    assert isinstance(bmm_spec, mod.HostStagedSpec)
    assert bmm_spec.sliced_input_tids == ["a"]
    out_bmm = mod.HostStagedSplitter(bmm_spec, bmm_dag, device=devs[0]).run({
        "a": _to_tensor(branch, a_np, "cpu"), "b": _to_tensor(branch, b_np, "cpu"),
    })["y"]
    np.testing.assert_allclose(_np(out_bmm), np.matmul(a_np, b_np), rtol=1e-4, atol=1e-4)

    # 3. col_slices > 1 on mm (non-transposed W) and linear (transposed W)
    x_np = rng.standard_normal((12, 8)).astype(np.float32)
    w_mm = rng.standard_normal((8, 16)).astype(np.float32)
    mm_dag = {"execution_order": ["m0"], "tensors": {"param::w": {"is_parameter": True, "weight_name": "w"}},
              "ops": {"m0": {"op_type": "aten::mm", "input_tensor_ids": ["x", "param::w"], "output_tensor_ids": ["y"]}}}
    mm_spec = mod.HostStagedSpec(first_op="m0", last_op="m0", op_uids=["m0"], op_class=1, split_axis=0, num_slices=3, slice_len=4, total_extent=12, col_slices=4, sliced_input_tids=["x"], host_output_tids=["y"])
    out_mm = mod.HostStagedSplitter(mm_spec, mm_dag, device=devs[0], weights={"w": _to_tensor(branch, w_mm, "cpu")}).run({"x": _to_tensor(branch, x_np, "cpu")})["y"]
    np.testing.assert_allclose(_np(out_mm), x_np @ w_mm, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Class 2: conv1d/2d/3d, upsample_bilinear2d + conv2d (padding=0), standalone upsample, pad+conv
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", _branches())
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_class2_conv_nd_exact_halo(branch: str, ndim: int):
    devs = _require_compute_devices(branch)
    mod = _mod(branch)
    rng = np.random.default_rng(100 + ndim)
    if ndim == 1:
        x_np, w_np = rng.standard_normal((2, 4, 15)).astype(np.float32), rng.standard_normal((6, 4, 3)).astype(np.float32) * 0.2
        stride, pad, dil, op_type = (2,), (1,), (2,), "aten::conv1d"
    elif ndim == 2:
        x_np, w_np = rng.standard_normal((2, 4, 14, 10)).astype(np.float32), rng.standard_normal((6, 4, 3, 3)).astype(np.float32) * 0.2
        stride, pad, dil, op_type = (2, 1), (1, 1), (2, 1), "aten::conv2d"
    else:
        x_np, w_np = rng.standard_normal((1, 3, 10, 6, 6)).astype(np.float32), rng.standard_normal((4, 3, 3, 3, 3)).astype(np.float32) * 0.2
        stride, pad, dil, op_type = (1, 1, 1), (1, 1, 1), (2, 1, 1), "aten::conv3d"
    b_np = rng.standard_normal((w_np.shape[0],)).astype(np.float32) * 0.1
    dev0 = devs[0]
    if branch == "pytorch":
        ref = _np((TF.conv1d, TF.conv2d, TF.conv3d)[ndim - 1](_make_pt(x_np, dev0), _make_pt(w_np, dev0), _make_pt(b_np, dev0), stride=stride, padding=pad, dilation=dil))
    else:
        ref = _np((NNF.conv1d, NNF.conv2d, NNF.conv3d)[ndim - 1](_make_nbx(x_np, dev0), _make_nbx(w_np, dev0), _make_nbx(b_np, dev0), stride=stride, padding=pad, dilation=dil))

    dag = {
        "execution_order": ["c0"],
        "tensors": {"param::w": {"is_parameter": True, "weight_name": "w"}, "param::b": {"is_parameter": True, "weight_name": "b"}},
        "ops": {"c0": {"op_type": op_type, "input_tensor_ids": ["x", "param::w", "param::b"], "output_tensor_ids": ["y"],
                       "attrs": {"stride": list(stride), "padding": list(pad), "dilation": list(dil)}}},
    }
    out_ext = ref.shape[2]
    spec_a = mod.HostStagedSpec(first_op="c0", last_op="c0", op_uids=["c0"], op_class=2, split_axis=2, num_slices=3, slice_len=max(1, out_ext // 3), total_extent=out_ext, halo=(w_np.shape[2] - 1) * dil[0], sliced_input_tids=["x"], host_output_tids=["y"])
    spec_b = mod.HostStagedSpec.from_dict({**spec_a.to_dict(), "slice_len": max(1, out_ext // 5)})
    ws = {"w": _to_tensor(branch, w_np, "cpu"), "b": _to_tensor(branch, b_np, "cpu")}
    inp = {"x": _to_tensor(branch, x_np, "cpu")}
    out_a = mod.HostStagedSplitter(spec_a, dag, device=dev0, weights=ws).run(inp)["y"]
    out_b = mod.HostStagedSplitter(spec_b, dag, device=dev0, weights=ws).run(inp)["y"]
    np.testing.assert_allclose(_np(out_a), ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(_np(out_a), _np(out_b), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("branch", _branches())
def test_class2_upsample_bilinear_conv2d_and_standalone_and_pad_conv(branch: str):
    devs = _require_compute_devices(branch)
    mod = _mod(branch)
    dev0 = devs[0]
    rng = np.random.default_rng(202)
    x_np = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    w_np = rng.standard_normal((6, 4, 3, 3)).astype(np.float32) * 0.2
    b_np = rng.standard_normal((6,)).astype(np.float32) * 0.1

    # 1. upsample_bilinear2d(scale=2) -> conv2d(3x3, padding=0) (exact +-1 halo!)
    if branch == "pytorch":
        up_ref = TF.interpolate(_make_pt(x_np, dev0), scale_factor=(2.0, 2.0), mode="bilinear", align_corners=False)
        ref_bc = _np(TF.conv2d(up_ref, _make_pt(w_np, dev0), _make_pt(b_np, dev0), stride=(1, 1), padding=(0, 0)))
        ref_up = _np(up_ref)
        pad_ref = TF.pad(_make_pt(x_np, dev0), (1, 1, 1, 1), mode="replicate")
        ref_pc = _np(TF.conv2d(pad_ref, _make_pt(w_np, dev0), _make_pt(b_np, dev0), stride=(1, 1), padding=(0, 0)))
    else:
        up_ref = NNF.interpolate(_make_nbx(x_np, dev0), scale_factor=(2.0, 2.0), mode="bilinear", align_corners=False)
        ref_bc = _np(NNF.conv2d(up_ref, _make_nbx(w_np, dev0), _make_nbx(b_np, dev0), stride=(1, 1), padding=(0, 0)))
        ref_up = _np(up_ref)
        pad_ref = NNF.pad(_make_nbx(x_np, dev0), (1, 1, 1, 1), mode="replicate")
        ref_pc = _np(NNF.conv2d(pad_ref, _make_nbx(w_np, dev0), _make_nbx(b_np, dev0), stride=(1, 1), padding=(0, 0)))

    dag_bc = {
        "execution_order": ["up0", "conv0"],
        "tensors": {"param::w": {"is_parameter": True, "weight_name": "w"}, "param::b": {"is_parameter": True, "weight_name": "b"}},
        "ops": {
            "up0": {"op_type": "aten::upsample_bilinear2d", "input_tensor_ids": ["x"], "output_tensor_ids": ["u"], "attrs": {"scale_factor": [2, 2], "align_corners": False}},
            "conv0": {"op_type": "aten::conv2d", "input_tensor_ids": ["u", "param::w", "param::b"], "output_tensor_ids": ["y"], "attrs": {"stride": [1, 1], "padding": [0, 0], "dilation": [1, 1]}},
        },
    }
    spec_bc = mod.HostStagedSpec(first_op="up0", last_op="conv0", op_uids=["up0", "conv0"], op_class=2, split_axis=2, num_slices=4, slice_len=4, total_extent=14, halo=3, sliced_input_tids=["x"], host_output_tids=["y"])
    out_bc = mod.HostStagedSplitter(spec_bc, dag_bc, device=dev0, weights={"w": _to_tensor(branch, w_np, "cpu"), "b": _to_tensor(branch, b_np, "cpu")}).run({"x": _to_tensor(branch, x_np, "cpu")})["y"]
    np.testing.assert_allclose(_np(out_bc), ref_bc, rtol=1e-4, atol=1e-4)

    # 2. Standalone upsample_bilinear2d
    dag_up = {"execution_order": ["up0"], "ops": {"up0": dag_bc["ops"]["up0"]}}
    spec_up = mod.HostStagedSpec(first_op="up0", last_op="up0", op_uids=["up0"], op_class=2, split_axis=2, num_slices=4, slice_len=4, total_extent=16, halo=1, sliced_input_tids=["x"], host_output_tids=["u"])
    out_up = mod.HostStagedSplitter(spec_up, dag_up, device=dev0).run({"x": _to_tensor(branch, x_np, "cpu")})["u"]
    np.testing.assert_allclose(_np(out_up), ref_up, rtol=1e-4, atol=1e-4)

    # 3. replication_pad2d -> conv2d
    dag_pc = {
        "execution_order": ["pad0", "conv0"],
        "tensors": {"param::w": {"is_parameter": True, "weight_name": "w"}, "param::b": {"is_parameter": True, "weight_name": "b"}},
        "ops": {
            "pad0": {"op_type": "aten::replication_pad2d", "input_tensor_ids": ["x"], "output_tensor_ids": ["p"], "attrs": {"pad": [1, 1, 1, 1]}},
            "conv0": {"op_type": "aten::conv2d", "input_tensor_ids": ["p", "param::w", "param::b"], "output_tensor_ids": ["y"], "attrs": {"stride": [1, 1], "padding": [0, 0], "dilation": [1, 1]}},
        },
    }
    spec_pc = mod.HostStagedSpec(first_op="pad0", last_op="conv0", op_uids=["pad0", "conv0"], op_class=2, split_axis=2, num_slices=4, slice_len=2, total_extent=8, halo=2, sliced_input_tids=["x"], host_output_tids=["y"])
    out_pc = mod.HostStagedSplitter(spec_pc, dag_pc, device=dev0, weights={"w": _to_tensor(branch, w_np, "cpu"), "b": _to_tensor(branch, b_np, "cpu")}).run({"x": _to_tensor(branch, x_np, "cpu")})["y"]
    np.testing.assert_allclose(_np(out_pc), ref_pc, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Class 3: 2-pass group_norm (3 outputs), 2-pass softmax, reductions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", _branches())
@pytest.mark.parametrize("pinned", [True, False])
def test_class3_group_norm_softmax_and_reductions(branch: str, pinned: bool):
    devs = _require_compute_devices(branch)
    mod = _mod(branch)
    dev0 = devs[0]
    rng = np.random.default_rng(303)

    x_gn = rng.standard_normal((2, 8, 12, 6)).astype(np.float32)
    w_gn = rng.standard_normal((8,)).astype(np.float32) * 0.5 + 1.0
    b_gn = rng.standard_normal((8,)).astype(np.float32) * 0.1
    if branch == "pytorch":
        ref_gn = _np(TF.group_norm(_make_pt(x_gn, dev0), 4, _make_pt(w_gn, dev0), _make_pt(b_gn, dev0), eps=1e-5))
    else:
        ref_gn = _np(NNF.group_norm(_make_nbx(x_gn, dev0), 4, _make_nbx(w_gn, dev0), _make_nbx(b_gn, dev0), eps=1e-5))

    gn_dag = {
        "execution_order": ["gn0"],
        "tensors": {"param::w": {"is_parameter": True, "weight_name": "w"}, "param::b": {"is_parameter": True, "weight_name": "b"}},
        "ops": {"gn0": {"op_type": "aten::native_group_norm", "input_tensor_ids": ["x", "param::w", "param::b"], "output_tensor_ids": ["y", "m", "r"], "attrs": {"num_groups": 4, "eps": 1e-5}}},
    }
    gn_spec = mod.HostStagedSpec(first_op="gn0", last_op="gn0", op_uids=["gn0"], op_class=3, split_axis=2, num_slices=4, slice_len=3, total_extent=12, two_pass=True, pinned=pinned, sliced_input_tids=["x"], host_output_tids=["y", "m", "r"])
    out_gn = mod.HostStagedSplitter(gn_spec, gn_dag, device=dev0, weights={"w": _to_tensor(branch, w_gn, "cpu"), "b": _to_tensor(branch, b_gn, "cpu")}).run({"x": _to_tensor(branch, x_gn, "cpu")})
    assert set(out_gn) == {"y", "m", "r"} and _is_host(branch, out_gn["y"])
    np.testing.assert_allclose(_np(out_gn["y"]), ref_gn, rtol=1e-4, atol=1e-4)

    x_sm = rng.standard_normal((3, 18)).astype(np.float32) * 3.0
    ex = np.exp(x_sm - np.max(x_sm, axis=1, keepdims=True))
    ref_sm = ex / np.sum(ex, axis=1, keepdims=True)
    sm_dag = {"execution_order": ["sm0"], "ops": {"sm0": {"op_type": "aten::softmax", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"], "attrs": {"dim": 1}}}}
    sm_spec = mod.HostStagedSpec(first_op="sm0", last_op="sm0", op_uids=["sm0"], op_class=3, split_axis=1, num_slices=4, slice_len=5, total_extent=18, two_pass=True, pinned=pinned, sliced_input_tids=["x"], host_output_tids=["y"])
    out_sm = mod.HostStagedSplitter(sm_spec, sm_dag, device=dev0).run({"x": _to_tensor(branch, x_sm, "cpu")})["y"]
    np.testing.assert_allclose(_np(out_sm), ref_sm, rtol=1e-5, atol=1e-5)

    for op_name, ref_fn in (("sum", np.sum), ("mean", np.mean), ("amax", np.max), ("amin", np.min)):
        r_dag = {"execution_order": ["r0"], "ops": {"r0": {"op_type": f"aten::{op_name}", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"], "attrs": {"dim": 1, "keepdim": False}}}}
        r_spec = mod.HostStagedSpec(first_op="r0", last_op="r0", op_uids=["r0"], op_class=3, split_axis=1, num_slices=4, slice_len=5, total_extent=18, pinned=pinned, sliced_input_tids=["x"], host_output_tids=["y"])
        out_r = mod.HostStagedSplitter(r_spec, r_dag, device=dev0).run({"x": _to_tensor(branch, x_sm, "cpu")})["y"]
        np.testing.assert_allclose(_np(out_r), ref_fn(x_sm, axis=1, keepdims=False), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. ChunkedPiece real _host_made (kills m07), HostStagedPiece lifecycle, executor & disk_stream_specs
# ---------------------------------------------------------------------------

class _DummyHolder:
    def __init__(self, dag: Dict[str, Any], weights: Dict[str, Any], device: str = "cpu"):
        self._dag = dag
        self._weights = dict(weights)
        self.device = device
        self.decoded_constants = None
        self.protected: List[str] = []
        self.loaded = False

    def protect_tensor_id(self, tid: str) -> None:
        self.protected.append(tid)

    def register_op_interceptors(self, _interceptors: Dict[str, Any]) -> None:
        pass

    def register_triton_interceptors(self, _interceptors: Dict[str, Any]) -> None:
        pass

    def drop_op_interceptors(self, _op_types: Any, *, owner: Any = None) -> int:
        return 0

    def drop_triton_interceptors(self, _op_types: Any, *, owner: Any = None) -> int:
        return 0

    def register_op_uid_interceptors(self, _interceptors: Dict[str, Any], groups: Any = (), planned: Any = ()) -> None:
        pass

    def drop_op_uid_interceptors(self, _op_uids: Any) -> int:
        return 0

    def load_weights(self, _nbx_path: str, _component: str, *args: Any, **kwargs: Any) -> None:
        self.loaded = True

    def unload_weights(self, *, keep_compiled: bool = False) -> None:
        self.loaded = False

    def reload_from_source_graph(self) -> None:
        pass


@pytest.mark.parametrize("branch", _branches())
def test_host_staged_piece_interceptors_lifecycle_and_executor_wiring(branch: str):
    """Verifies HostStagedPiece interceptor refusal, unload_weights clearing _last_run,
    RuntimeExecutor._init_strategy wiring, and disk_stream_specs.attach_disk_stream_to_plan."""
    mod = _mod(branch)
    if branch == "pytorch":
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy, _place_values
    else:
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor
        from neurobrix.triton.disk_stream_specs import attach_disk_stream_to_plan
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy, _place_values

    dag = {
        "execution_order": ["lin0"],
        "tensors": {"y": {"output_name": "out_y"}, "param::w": {"is_parameter": True, "weight_name": "w"}},
        "ops": {"lin0": {"op_type": "aten::linear", "input_tensor_ids": ["input::x", "param::w"], "output_tensor_ids": ["y"]}},
    }
    spec = mod.HostStagedSpec(first_op="lin0", last_op="lin0", op_uids=["lin0"], op_class=1, split_axis=0, num_slices=2, slice_len=4, total_extent=8, sliced_input_tids=["input::x"], host_output_tids=["y"])
    holder = _DummyHolder(dag, {}, device="cpu")
    piece = mod.HostStagedPiece(dag, holder, spec)

    # Interceptor refusals
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        piece.register_op_interceptors({"aten::linear": lambda *a, **k: None})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        piece.register_op_uid_interceptors({"lin0": lambda *a, **k: None}, planned=["lin0"])
    if branch == "triton":
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            piece.register_triton_interceptors({"aten::linear": lambda *a, **k: None})

    # unload_weights clears _last_run
    piece._last_run = {"y": "sentinel"}
    piece.unload_weights(keep_compiled=True)
    assert piece.tensors_of_last_run(["y"]) == {}

    # RuntimeExecutor._init_strategy forwards layer_stream_host_staged & layer_stream_swapped_pinned
    ex = object.__new__(RuntimeExecutor)
    ex.executors = {}
    ex.variable_resolver = None
    ex.pkg = SimpleNamespace(topology={})
    ex._strategy_name = "layer_streaming"
    ex.keep_host_tier = False
    ex.kv_quant = None
    ex.chunked_prefill_tokens = 0
    ex.mode = "compiled" if branch == "pytorch" else "triton"
    ex.plan = SimpleNamespace(
        loading_mode="lazy",
        layer_stream_host_staged={"c0": [spec.to_dict()]},
        layer_stream_swapped_pinned={"c0": False},
    )
    from neurobrix import branch_door as _bd
    prev_b = _bd.chosen()
    _bd.choose("compiled" if branch == "pytorch" else "triton")
    try:
        ex._init_strategy()
    finally:
        if prev_b is not None:
            _bd.choose(prev_b)
    assert ex.strategy.context.layer_host_staged == {"c0": [spec.to_dict()]}
    assert ex.strategy.context.layer_swapped_pinned == {"c0": False}

    # Triton attach_disk_stream_to_plan copies host_staged & swapped_pinned
    if branch == "triton":
        plan_obj = SimpleNamespace(selection_reason="test")
        part = SimpleNamespace(segments=[], chunks=[], swapped=True, resident=[], sizes={}, budget_bytes=0, card_mb=0,
                               host_staged=[spec.to_dict()], swapped_pinned=False)
        attach_disk_stream_to_plan(plan_obj, {"c0": part}, {}, {}, {})
        assert plan_obj.layer_stream_host_staged == {"c0": [spec.to_dict()]}
        assert plan_obj.layer_stream_swapped_pinned == {"c0": False}


@pytest.mark.parametrize("branch", _branches())
@pytest.mark.parametrize("pinned", [True, False])
def test_chunked_piece_real_host_made_respects_graph_outputs_and_protected(branch: str, pinned: bool):
    """Uses ChunkedPiece's REAL `_host_made()` (killing mutant m07): stitched non-final output
    goes to host when host_outputs=True, while protected/graph_outputs stay on pass device."""
    if branch == "pytorch":
        from neurobrix.pytorch.strategies.chunked_piece import ChunkedPiece
    else:
        from neurobrix.triton.strategies.chunked_piece import ChunkedPiece

    rng = np.random.default_rng(606)
    x_np = rng.standard_normal((8, 6)).astype(np.float32)

    class _PassExec:
        def __init__(self, dev: str):
            self.device = dev
            self._dag = {"tensors": {"y_seam": {}, "y_final": {"output_name": "y_final"}}}

        def run(self, feed: Dict[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
            arr = (_np(feed["x"]) * 2.0 + 1.0).astype(np.float32)
            return {"y_seam": _to_tensor(branch, arr, self.device), "y_final": _to_tensor(branch, arr, self.device)}

    lay = SimpleNamespace(axis=0)
    cp = SimpleNamespace(chunked=True, targets=["y_seam", "y_final"], ops=["op0"])
    plan = SimpleNamespace(margin=0, cyclic=False, layouts={"input::x": lay, "y_seam": lay, "y_final": lay}, contractions=set(), passes=[cp], outputs=["y_seam", "y_final"])
    piece = object.__new__(ChunkedPiece)
    piece._chunk = {"host_outputs": True, "pinned": pinned}
    piece._plan = plan
    piece._protected = set()
    piece._axis = SimpleNamespace(
        ops={"op0": {"input_tensor_ids": ["input::x"], "output_tensor_ids": ["y_seam", "y_final"]}},
        graph_outputs={"y_final"},
        tensors={"input::x": {}, "y_seam": {}, "y_final": {}},
    )
    # Real _host_made() must include y_seam and exclude y_final (graph_output)
    assert piece._host_made() == {"y_seam"}
    piece._protected.add("y_seam")
    assert piece._host_made() == set()
    piece._protected.remove("y_seam")

    test_devs = ["cpu"] + [d for d in _avail_compute_devices(branch) if d != "cpu"]
    for dev in test_devs:
        done: Dict[str, Any] = {}
        x_t = _to_tensor(branch, x_np, "cpu")
        reads = [(0, 4, 0, 4), (4, 4, 4, 4)]
        piece._run_pass(cp, _PassExec(dev), ["x"], lambda _n: x_t, reads, done, 8, {"input::x": 1, "y_seam": 1, "y_final": 1}, {"input::x"}, (), {})
        assert _is_host(branch, done["y_seam"])
        if dev != "cpu":
            assert not _is_host(branch, done["y_final"])
        np.testing.assert_allclose(_np(done["y_seam"]), x_np * 2.0 + 1.0, rtol=1e-5, atol=1e-5)


def test_zero_em_dash_in_modified_files():
    repo = Path(__file__).resolve().parents[3]
    targets = [
        "src/neurobrix/core/module/operation_splitter.py",
        "src/neurobrix/pytorch/core/module/operation_split_host.py",
        "src/neurobrix/triton/core/module/operation_split_host.py",
        "src/neurobrix/pytorch/strategies/base.py",
        "src/neurobrix/triton/strategies/base.py",
        "src/neurobrix/pytorch/strategies/value_parking.py",
        "src/neurobrix/triton/strategies/value_parking.py",
        "src/neurobrix/pytorch/strategies/chunked_piece.py",
        "src/neurobrix/triton/strategies/chunked_piece.py",
        "src/neurobrix/pytorch/strategies/layer_streaming.py",
        "src/neurobrix/triton/strategies/layer_streaming.py",
        "src/neurobrix/triton/disk_stream_specs.py",
        "src/neurobrix/pytorch/core/runtime/executor.py",
        "src/neurobrix/triton/core/runtime/executor.py",
        "tests/unit/module/test_operation_split_host_staged_runtime.py",
    ]
    for rel in targets:
        text = (repo / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found forbidden U+2014 in {rel}"
