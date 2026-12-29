"""Numerical accuracy, contract, and anti-mutant tests for HostStagedSplitter / HostStagedPiece
and ChunkedPiece(host_outputs=True) in both PyTorch and Triton branches (plus nbx_notorch).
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
    from nbxtensor import Tensor as NbxTensor
    import nbxtensor.nn.functional as NNF
    from neurobrix.triton.core.module import operation_split_host as tr_host
    from neurobrix.triton.strategies.value_parking import to_host as tr_to_host

from neurobrix.core.module import operation_splitter as core_splitter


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
    if branch == "pytorch":
        return t.device.type == "cpu"
    return t.device.kind == "cpu"


def _avail_compute_devices(branch: str) -> List[str]:
    if branch == "pytorch":
        devs = ["cpu"]
        if HAS_TORCH and torch.cuda.is_available():
            devs.append("cuda:0")
        return devs
    if HAS_NBXTENSOR:
        try:
            probe = NbxTensor.from_numpy(np.zeros((2,), dtype=np.float32), device="cpu").to_device("cuda:0")
            if probe.device.kind == "cuda":
                return ["cuda:0"]
        except Exception:
            pass
    return []


def _require_compute_devices(branch: str) -> List[str]:
    devs = _avail_compute_devices(branch)
    if not devs:
        pytest.skip(f"no GPU visible for {branch} kernel compute in this process")
    return devs


# ---------------------------------------------------------------------------
# Contract & core/module/operation_splitter.py tests
# ---------------------------------------------------------------------------

def test_operation_split_plan_all_and_host_staged_chains():
    assert core_splitter.__all__ == ["OperationSplitPlan"]
    plan = core_splitter.OperationSplitPlan("comp0")
    assert plan.is_empty()
    plan.host_staged_chains.append({"first_op": "op0", "last_op": "op2", "op_uids": ["op0", "op1", "op2"]})
    assert not plan.is_empty()
    assert len(plan.host_staged_chains) == 1
    dropped = plan.drop_ops({"op1"})
    assert dropped == 1
    assert plan.is_empty()


@pytest.mark.parametrize("branch", _branches())
def test_refused_ops_and_can_split_contract(branch: str):
    mod = _mod(branch)
    for bad in ("aten::sort", "aten::argsort", "aten::topk", "aten::fft_rfft", "aten::fft_irfft", "aten::cumsum", "aten::cumprod", "aten::unknown_custom_op"):
        assert not mod.can_split_host_staged(bad, {}, {})
    for good in ("aten::linear", "aten::silu", "aten::rms_norm", "aten::scaled_dot_product_attention", "aten::conv2d", "aten::native_group_norm", "aten::softmax", "aten::view"):
        assert mod.can_split_host_staged(good, {}, {})

    dag = {
        "execution_order": ["op_bad"],
        "ops": {
            "op_bad": {"op_type": "aten::fft_rfft", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]},
        },
    }
    res = mod.plan_host_staged_stretch(dag, 0, 0, {"x": (16, 64), "y": (16, 33)}, {"x": 4, "y": 4}, lambda _u: 0, 1024)
    assert isinstance(res, mod.HostStagedRefusal)
    assert res.op_uid == "op_bad"
    assert "fft_rfft" in res.op_type
    assert res.required_bytes > 0
    assert res.budget_bytes == 1024

    for bad_op in ("aten::sort", "aten::topk", "aten::fft_rfft", "aten::cumsum"):
        bad_dag = {
            "execution_order": ["u0"],
            "ops": {"u0": {"op_type": bad_op, "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]}},
        }
        ref = mod.plan_host_staged_stretch(bad_dag, 0, 0, {"x": (8, 8), "y": (8, 8)}, {"x": 4, "y": 4}, lambda _u: 0, 64)
        assert isinstance(ref, mod.HostStagedRefusal)
        spec_bad = mod.HostStagedSpec(
            first_op="u0", last_op="u0", op_uids=["u0"], op_class=1,
            split_axis=0, num_slices=2, slice_len=4, total_extent=8,
            sliced_input_tids=["x"], host_output_tids=["y"],
        )
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            mod.HostStagedSplitter(spec_bad, bad_dag, device="cpu")


# ---------------------------------------------------------------------------
# Class 1: AutoChunk chain (view -> linear -> add -> silu -> rms_norm -> linear)
# ---------------------------------------------------------------------------

def _build_autochunk_dag() -> Tuple[Dict[str, Any], Dict[str, Tuple[int, ...]], Dict[str, int]]:
    dag = {
        "execution_order": ["op_view", "op_lin1", "op_add", "op_silu", "op_rms", "op_lin2"],
        "weight_tensor_ids": ["w1", "b1", "w_rms", "w2", "b2"],
        "ops": {
            "op_view": {"op_type": "aten::view", "input_tensor_ids": ["x"], "output_tensor_ids": ["t0"], "attrs": {"shape": [16, 8]}},
            "op_lin1": {"op_type": "aten::linear", "input_tensor_ids": ["t0", "w1", "b1"], "output_tensor_ids": ["t1"]},
            "op_add": {"op_type": "aten::add", "input_tensor_ids": ["t1", "res"], "output_tensor_ids": ["t2"]},
            "op_silu": {"op_type": "aten::silu", "input_tensor_ids": ["t2"], "output_tensor_ids": ["t3"]},
            "op_rms": {"op_type": "aten::rms_norm", "input_tensor_ids": ["t3", "w_rms"], "output_tensor_ids": ["t4"], "attrs": {"eps": 1e-6}},
            "op_lin2": {"op_type": "aten::linear", "input_tensor_ids": ["t4", "w2", "b2"], "output_tensor_ids": ["y"]},
        },
    }
    shapes = {"x": (16, 2, 4), "t0": (16, 8), "t1": (16, 12), "res": (1, 12), "t2": (16, 12), "t3": (16, 12), "t4": (16, 12), "y": (16, 6)}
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
    """Runs on CPU in both branches (and under nbx_notorch): verifies AutoChunk planning,
    pricing, JSON round-trip, pinned/pageable host slab assembly, and single transit buffer."""
    mod = _mod(branch)
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((16, 2, 4)).astype(np.float32)
    res_np = rng.standard_normal((1, 12)).astype(np.float32)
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

    price = mod.price_host_staged_split(spec)
    for k in ("peak_device_bytes", "in_host_bytes", "out_host_bytes", "h2d_bytes", "d2h_bytes",
              "widen", "noncontig_bytes", "num_slices", "slice_len", "halo", "two_pass",
              "sliced_input_tids", "host_output_tids"):
        assert k in price
    assert price["peak_device_bytes"] <= budget
    assert mod.HostStagedSpec.from_dict(spec.to_dict()).to_dict() == spec.to_dict()

    # Host-slab slice execution via run_slice_fn works without GPU in both branches & nbx_notorch
    def _slice_fn(env: Dict[str, Any], _s: int, _c: int) -> Dict[str, Any]:
        xk = _np(env["x"])
        rk = _np(env["res"])
        t0 = xk.reshape(xk.shape[0], 8)
        t1 = t0 @ w1_np.T + b1_np
        t2 = t1 + rk
        t3 = t2 / (1.0 + np.exp(-t2))
        rms = np.sqrt(np.mean(t3 * t3, axis=-1, keepdims=True) + 1e-6)
        t4 = (t3 / rms) * wrms_np
        yk = (t4 @ w2_np.T + b2_np).astype(np.float32)
        return {"y": _to_tensor(branch, yk, "cpu")}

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
    res_np = rng.standard_normal((1, 12)).astype(np.float32)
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
        weights = {
            "w1": _to_tensor(branch, w1_np, "cpu"), "b1": _to_tensor(branch, b1_np, "cpu"),
            "w_rms": _to_tensor(branch, wrms_np, "cpu"), "w2": _to_tensor(branch, w2_np, "cpu"),
            "b2": _to_tensor(branch, b2_np, "cpu"),
        }
        sp1 = mod.HostStagedSplitter(spec, dag, device=dev, weights=weights)
        out1 = sp1.run(inputs)["y"]
        assert _is_host(branch, out1)
        if not pinned and dev != "cpu":
            assert sp1.transit is not None and sp1.transit.allocations >= 1
        spec_alt = mod.HostStagedSpec.from_dict({**spec.to_dict(), "slice_len": max(1, spec.slice_len // 2)})
        out2 = mod.HostStagedSplitter(spec_alt, dag, device=dev, weights=weights).run(inputs)["y"]
        np.testing.assert_allclose(_np(out1), ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(_np(out1), _np(out2), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("branch", _branches())
def test_class1_sdpa_query_blocks_and_col_split_linear(branch: str):
    devs = _require_compute_devices(branch)
    mod = _mod(branch)
    rng = np.random.default_rng(7)
    q_np = rng.standard_normal((2, 4, 16, 8)).astype(np.float32)
    k_np = rng.standard_normal((2, 4, 12, 8)).astype(np.float32)
    v_np = rng.standard_normal((2, 4, 12, 8)).astype(np.float32)
    mask_np = rng.standard_normal((2, 4, 16, 12)).astype(np.float32) * 0.1
    scores = np.matmul(q_np, np.swapaxes(k_np, -2, -1)) / np.sqrt(8.0) + mask_np
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    ref_sdpa = np.matmul(probs, v_np)

    dag = {
        "execution_order": ["sdpa0"],
        "ops": {"sdpa0": {"op_type": "aten::scaled_dot_product_attention", "input_tensor_ids": ["q", "k", "v", "m"], "output_tensor_ids": ["o"]}},
    }
    spec = mod.HostStagedSpec(
        first_op="sdpa0", last_op="sdpa0", op_uids=["sdpa0"], op_class=1,
        split_axis=2, num_slices=4, slice_len=4, total_extent=16,
        sliced_input_tids=["q", "m"], host_output_tids=["o"],
    )
    for dev in devs:
        out = mod.HostStagedSplitter(spec, dag, device=dev).run({
            "q": _to_tensor(branch, q_np, "cpu"), "k": _to_tensor(branch, k_np, "cpu"),
            "v": _to_tensor(branch, v_np, "cpu"), "m": _to_tensor(branch, mask_np, "cpu"),
        })["o"]
        assert _is_host(branch, out)
        np.testing.assert_allclose(_np(out), ref_sdpa, rtol=1e-4, atol=1e-4)

    x_np = rng.standard_normal((12, 8)).astype(np.float32)
    w_np = rng.standard_normal((16, 8)).astype(np.float32)
    b_np = rng.standard_normal((16,)).astype(np.float32)
    ref_lin = x_np @ w_np.T + b_np
    lin_dag = {
        "execution_order": ["lin0"],
        "weight_tensor_ids": ["w", "b"],
        "ops": {"lin0": {"op_type": "aten::linear", "input_tensor_ids": ["x", "w", "b"], "output_tensor_ids": ["y"]}},
    }
    lin_spec = mod.HostStagedSpec(
        first_op="lin0", last_op="lin0", op_uids=["lin0"], op_class=1,
        split_axis=0, num_slices=3, slice_len=4, total_extent=12, col_slices=4,
        sliced_input_tids=["x"], host_output_tids=["y"],
    )
    out_lin = mod.HostStagedSplitter(lin_spec, lin_dag, device=devs[0], weights={
        "w": _to_tensor(branch, w_np, "cpu"), "b": _to_tensor(branch, b_np, "cpu"),
    }).run({"x": _to_tensor(branch, x_np, "cpu")})["y"]
    np.testing.assert_allclose(_np(out_lin), ref_lin, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Class 2: conv1d / conv2d / conv3d + upsample_nearest2d -> conv2d (exact halo)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", _branches())
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_class2_conv_nd_exact_halo(branch: str, ndim: int):
    devs = _require_compute_devices(branch)
    mod = _mod(branch)
    rng = np.random.default_rng(100 + ndim)
    if ndim == 1:
        x_np = rng.standard_normal((2, 4, 15)).astype(np.float32)
        w_np = rng.standard_normal((6, 4, 3)).astype(np.float32) * 0.2
        stride, pad, dil = (2,), (1,), (2,)
        op_type = "aten::conv1d"
        split_axis = 2
    elif ndim == 2:
        x_np = rng.standard_normal((2, 4, 14, 10)).astype(np.float32)
        w_np = rng.standard_normal((6, 4, 3, 3)).astype(np.float32) * 0.2
        stride, pad, dil = (2, 1), (1, 1), (2, 1)
        op_type = "aten::conv2d"
        split_axis = 2
    else:
        x_np = rng.standard_normal((1, 3, 10, 6, 6)).astype(np.float32)
        w_np = rng.standard_normal((4, 3, 3, 3, 3)).astype(np.float32) * 0.2
        stride, pad, dil = (1, 1, 1), (1, 1, 1), (2, 1, 1)
        op_type = "aten::conv3d"
        split_axis = 2
    b_np = rng.standard_normal((w_np.shape[0],)).astype(np.float32) * 0.1

    dev0 = devs[0]
    if branch == "pytorch":
        fn = (TF.conv1d, TF.conv2d, TF.conv3d)[ndim - 1]
        ref = _np(fn(_make_pt(x_np, dev0), _make_pt(w_np, dev0), _make_pt(b_np, dev0), stride=stride, padding=pad, dilation=dil))
    else:
        fn = (NNF.conv1d, NNF.conv2d, NNF.conv3d)[ndim - 1]
        ref = _np(fn(_make_nbx(x_np, dev0), _make_nbx(w_np, dev0), _make_nbx(b_np, dev0), stride=stride, padding=pad, dilation=dil))

    dag = {
        "execution_order": ["c0"],
        "weight_tensor_ids": ["w", "b"],
        "ops": {
            "c0": {
                "op_type": op_type,
                "input_tensor_ids": ["x", "w", "b"],
                "output_tensor_ids": ["y"],
                "attrs": {"stride": list(stride), "padding": list(pad), "dilation": list(dil), "kernel_size": list(w_np.shape[2:])},
            }
        },
    }
    out_ext = ref.shape[split_axis]
    spec_a = mod.HostStagedSpec(
        first_op="c0", last_op="c0", op_uids=["c0"], op_class=2,
        split_axis=split_axis, num_slices=3, slice_len=max(1, out_ext // 3), total_extent=out_ext,
        halo=(w_np.shape[split_axis] - 1) * dil[0],
        sliced_input_tids=["x"], host_output_tids=["y"],
    )
    spec_b = mod.HostStagedSpec.from_dict({**spec_a.to_dict(), "slice_len": max(1, out_ext // 5)})
    for dev in devs:
        ws = {"w": _to_tensor(branch, w_np, "cpu"), "b": _to_tensor(branch, b_np, "cpu")}
        inp = {"x": _to_tensor(branch, x_np, "cpu")}
        out_a = mod.HostStagedSplitter(spec_a, dag, device=dev, weights=ws).run(inp)["y"]
        out_b = mod.HostStagedSplitter(spec_b, dag, device=dev, weights=ws).run(inp)["y"]
        assert _is_host(branch, out_a)
        np.testing.assert_allclose(_np(out_a), ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(_np(out_a), _np(out_b), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("branch", _branches())
def test_class2_upsample_conv2d_exact_halo(branch: str):
    devs = _require_compute_devices(branch)
    mod = _mod(branch)
    rng = np.random.default_rng(202)
    x_np = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    w_np = rng.standard_normal((6, 4, 3, 3)).astype(np.float32) * 0.2
    b_np = rng.standard_normal((6,)).astype(np.float32) * 0.1
    dev0 = devs[0]
    if branch == "pytorch":
        up = TF.interpolate(_make_pt(x_np, dev0), scale_factor=(2.0, 2.0), mode="nearest")
        ref = _np(TF.conv2d(up, _make_pt(w_np, dev0), _make_pt(b_np, dev0), stride=(1, 1), padding=(1, 1)))
    else:
        up = NNF.interpolate(_make_nbx(x_np, dev0), scale_factor=(2.0, 2.0), mode="nearest")
        ref = _np(NNF.conv2d(up, _make_nbx(w_np, dev0), _make_nbx(b_np, dev0), stride=(1, 1), padding=(1, 1)))

    dag = {
        "execution_order": ["up0", "conv0"],
        "weight_tensor_ids": ["w", "b"],
        "ops": {
            "up0": {"op_type": "aten::upsample_nearest2d", "input_tensor_ids": ["x"], "output_tensor_ids": ["u"], "attrs": {"scale_factor": [2, 2], "mode": "nearest"}},
            "conv0": {"op_type": "aten::conv2d", "input_tensor_ids": ["u", "w", "b"], "output_tensor_ids": ["y"], "attrs": {"stride": [1, 1], "padding": [1, 1], "dilation": [1, 1], "kernel_size": [3, 3]}},
        },
    }
    spec = mod.HostStagedSpec(
        first_op="up0", last_op="conv0", op_uids=["up0", "conv0"], op_class=2,
        split_axis=2, num_slices=4, slice_len=4, total_extent=16, halo=2,
        sliced_input_tids=["x"], host_output_tids=["y"],
    )
    out = mod.HostStagedSplitter(spec, dag, device=dev0, weights={
        "w": _to_tensor(branch, w_np, "cpu"), "b": _to_tensor(branch, b_np, "cpu"),
    }).run({"x": _to_tensor(branch, x_np, "cpu")})["y"]
    np.testing.assert_allclose(_np(out), ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Class 3: 2-pass group_norm, 2-pass softmax, reductions (sum/mean/amax/amin)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", _branches())
@pytest.mark.parametrize("pinned", [True, False])
def test_class3_group_norm_softmax_and_reductions(branch: str, pinned: bool):
    devs = _require_compute_devices(branch)
    mod = _mod(branch)
    rng = np.random.default_rng(303)
    dev0 = devs[0]

    x_gn = rng.standard_normal((2, 8, 12, 6)).astype(np.float32)
    w_gn = rng.standard_normal((8,)).astype(np.float32) * 0.5 + 1.0
    b_gn = rng.standard_normal((8,)).astype(np.float32) * 0.1
    if branch == "pytorch":
        ref_gn = _np(TF.group_norm(_make_pt(x_gn, dev0), 4, _make_pt(w_gn, dev0), _make_pt(b_gn, dev0), eps=1e-5))
    else:
        ref_gn = _np(NNF.group_norm(_make_nbx(x_gn, dev0), 4, _make_nbx(w_gn, dev0), _make_nbx(b_gn, dev0), eps=1e-5))

    gn_dag = {
        "execution_order": ["gn0"],
        "weight_tensor_ids": ["w", "b"],
        "ops": {"gn0": {"op_type": "aten::native_group_norm", "input_tensor_ids": ["x", "w", "b"], "output_tensor_ids": ["y"], "attrs": {"num_groups": 4, "eps": 1e-5}}},
    }
    gn_spec = mod.HostStagedSpec(
        first_op="gn0", last_op="gn0", op_uids=["gn0"], op_class=3,
        split_axis=2, num_slices=4, slice_len=3, total_extent=12, two_pass=True, pinned=pinned,
        sliced_input_tids=["x"], host_output_tids=["y"],
    )
    for dev in devs:
        out_gn = mod.HostStagedSplitter(gn_spec, gn_dag, device=dev, weights={
            "w": _to_tensor(branch, w_gn, "cpu"), "b": _to_tensor(branch, b_gn, "cpu"),
        }).run({"x": _to_tensor(branch, x_gn, "cpu")})["y"]
        assert _is_host(branch, out_gn)
        np.testing.assert_allclose(_np(out_gn), ref_gn, rtol=1e-4, atol=1e-4)

    x_sm = rng.standard_normal((3, 18)).astype(np.float32) * 3.0
    ex = np.exp(x_sm - np.max(x_sm, axis=1, keepdims=True))
    ref_sm = ex / np.sum(ex, axis=1, keepdims=True)
    sm_dag = {
        "execution_order": ["sm0"],
        "ops": {"sm0": {"op_type": "aten::softmax", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"], "attrs": {"dim": 1}}},
    }
    sm_spec = mod.HostStagedSpec(
        first_op="sm0", last_op="sm0", op_uids=["sm0"], op_class=3,
        split_axis=1, num_slices=4, slice_len=5, total_extent=18, two_pass=True, pinned=pinned,
        sliced_input_tids=["x"], host_output_tids=["y"],
    )
    out_sm = mod.HostStagedSplitter(sm_spec, sm_dag, device=dev0).run({"x": _to_tensor(branch, x_sm, "cpu")})["y"]
    np.testing.assert_allclose(_np(out_sm), ref_sm, rtol=1e-5, atol=1e-5)

    for op_name, ref_fn in (("sum", np.sum), ("mean", np.mean), ("amax", np.max), ("amin", np.min)):
        ref_r = ref_fn(x_sm, axis=1, keepdims=False)
        r_dag = {
            "execution_order": ["r0"],
            "ops": {"r0": {"op_type": f"aten::{op_name}", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"], "attrs": {"dim": 1, "keepdim": False}}},
        }
        r_spec = mod.HostStagedSpec(
            first_op="r0", last_op="r0", op_uids=["r0"], op_class=3,
            split_axis=1, num_slices=4, slice_len=5, total_extent=18, pinned=pinned,
            sliced_input_tids=["x"], host_output_tids=["y"],
        )
        out_r = mod.HostStagedSplitter(r_spec, r_dag, device=dev0).run({"x": _to_tensor(branch, x_sm, "cpu")})["y"]
        np.testing.assert_allclose(_np(out_r), ref_r, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# ChunkedPiece(host_outputs=True), HostStagedPiece & LayerStreamingStrategy
# ---------------------------------------------------------------------------

class _DummyHolder:
    """Minimal segment holder implementing the surface HostStagedPiece expects."""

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

    def register_op_uid_interceptors(self, _interceptors: Dict[str, Any], groups: Any = (), planned: Any = ()) -> None:
        pass

    def drop_op_uid_interceptors(self, _op_uids: Any) -> int:
        return 0

    def load_weights(self, _nbx_path: str, _component: str, *args: Any, **kwargs: Any) -> None:
        self.loaded = True

    def unload_weights(self, *, keep_compiled: bool = False) -> None:
        self.loaded = False


@pytest.mark.parametrize("branch", _branches())
def test_host_staged_piece_surface_and_layer_streaming_wiring(branch: str):
    """Runs on CPU in both branches (and under nbx_notorch): verifies HostStagedPiece surface,
    LayerStreamingStrategy._host_stage_stretches, _place_values, and value_parking pinned arg."""
    mod = _mod(branch)
    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy, _place_values
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy, _place_values

    rng = np.random.default_rng(505)
    x_np = rng.standard_normal((12, 8)).astype(np.float32)
    w_np = rng.standard_normal((6, 8)).astype(np.float32) * 0.2
    b_np = rng.standard_normal((6,)).astype(np.float32) * 0.1

    dag = {
        "execution_order": ["lin0"],
        "weight_tensor_ids": ["w", "b"],
        "tensors": {"y": {"output_name": "out_y"}},
        "ops": {"lin0": {"op_type": "aten::linear", "input_tensor_ids": ["input::x", "w", "b"], "output_tensor_ids": ["y"]}},
    }
    spec = mod.HostStagedSpec(
        first_op="lin0", last_op="lin0", op_uids=["lin0"], op_class=1,
        split_axis=0, num_slices=3, slice_len=4, total_extent=12,
        sliced_input_tids=["input::x"], host_output_tids=["y"],
    )
    holder = _DummyHolder(dag, {"w": _to_tensor(branch, w_np, "cpu"), "b": _to_tensor(branch, b_np, "cpu")}, device="cpu")
    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={"comp0": ("cpu", {})},
        layer_host_staged={"comp0": [spec.to_dict()]},
        layer_swapped_pinned={"comp0": False},
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    wrapped = strat._host_stage_stretches("comp0", holder, dag, [["lin0", "lin0"]], [holder])
    assert len(wrapped) == 1
    piece = wrapped[0]
    assert isinstance(piece, mod.HostStagedPiece)
    assert piece.sliced_input_names() == {"x"}
    piece.protect_tensor_id("y")
    assert "y" in holder.protected
    piece.load_weights("/tmp/fake.nbx", "comp0")
    assert holder.loaded

    # _place_values leaves sliced_input_names() on host and respects pinned flag
    t_cpu = _to_tensor(branch, x_np, "cpu")
    vals = {"x": t_cpu}
    _place_values(vals, piece, ["x"], set(), pinned=False)
    assert _is_host(branch, vals["x"])

    # Run piece when a compute device is available
    devs = _avail_compute_devices(branch)
    if devs:
        holder.device = devs[0]
        out = piece.run({"x": t_cpu})
        assert "out_y" in out and _is_host(branch, out["out_y"])
        np.testing.assert_allclose(_np(out["out_y"]), x_np @ w_np.T + b_np, rtol=1e-4, atol=1e-4)
        assert "y" in piece.tensors_of_last_run(["y"])

    piece.unload_weights(keep_compiled=True)
    assert not holder.loaded

    to_host_fn = pt_to_host if branch == "pytorch" else tr_to_host
    assert to_host_fn(t_cpu, pinned=True) is t_cpu
    assert to_host_fn(t_cpu, pinned=False) is t_cpu


@pytest.mark.parametrize("branch", _branches())
@pytest.mark.parametrize("pinned", [True, False])
def test_chunked_piece_host_outputs_flag(branch: str, pinned: bool):
    """Runs on CPU in both branches (and under nbx_notorch), plus GPU when available."""
    if branch == "pytorch":
        from neurobrix.pytorch.strategies.chunked_piece import ChunkedPiece
    else:
        from neurobrix.triton.strategies.chunked_piece import ChunkedPiece

    rng = np.random.default_rng(606)
    x_np = rng.standard_normal((8, 6)).astype(np.float32)

    class _PassExec:
        def __init__(self, dev: str):
            self.device = dev
            self._dag = {"tensors": {"y": {"output_name": "y"}}}

        def run(self, feed: Dict[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
            x = feed["x"]
            arr = _np(x) * 2.0 + 1.0
            return {"y": _to_tensor(branch, arr.astype(np.float32), self.device)}

    cp = SimpleNamespace(chunked=True, targets=["y"])
    lay = SimpleNamespace(axis=0)
    plan = SimpleNamespace(margin=0, cyclic=False, layouts={"input::x": lay, "y": lay}, contractions=set())
    piece = object.__new__(ChunkedPiece)
    piece._chunk = {"host_outputs": True, "pinned": pinned}
    piece._plan = plan
    piece._protected = set()
    piece._axis = SimpleNamespace(ops={}, graph_outputs=set(), tensors={"input::x": {}, "y": {}})
    piece._host_made = lambda: set()

    test_devs = ["cpu"] + [d for d in _avail_compute_devices(branch) if d != "cpu"]
    for dev in test_devs:
        done: Dict[str, Any] = {}
        x_t = _to_tensor(branch, x_np, "cpu")
        reads = [(0, 4, 0, 4), (4, 4, 4, 4)]
        piece._run_pass(cp, _PassExec(dev), ["x"], lambda _n: x_t, reads, done, 8, {"input::x": 1, "y": 1}, {"input::x"}, (), {})
        assert "y" in done
        assert _is_host(branch, done["y"])
        np.testing.assert_allclose(_np(done["y"]), x_np * 2.0 + 1.0, rtol=1e-5, atol=1e-5)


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
