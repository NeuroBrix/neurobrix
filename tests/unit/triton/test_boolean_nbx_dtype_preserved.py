"""Triton decoupe and guidage bricks must preserve DType.bool_ via .nbx_dtype (never .dtype).

On nbxtensor.Tensor, `.dtype` exposes the Triton storage type (`triton.language.uint8` for booleans),
whereas `.nbx_dtype` holds the logical `DType.bool_`. Allocating, parking, tiling or casting via
`.dtype` silently downgrades boolean masks and outputs to `DType.uint8`.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import nbxtensor as nt
from nbxtensor import DType, Tensor


def _cpu_tensor(arr: np.ndarray, dtype: Any = None) -> Tensor:
    return Tensor.from_numpy(np.ascontiguousarray(arr), dtype=dtype, device="cpu")


_DTYPE_TO_NP = {
    DType.bool_: np.bool_,
    DType.uint8: np.uint8,
    DType.int8: np.int8,
    DType.int16: np.int16,
    DType.int32: np.int32,
    DType.int64: np.int64,
    DType.float16: np.float16,
    DType.float32: np.float32,
    DType.float64: np.float64,
}


def _np_dtype_for(dt: Any) -> Any:
    if dt in _DTYPE_TO_NP:
        return _DTYPE_TO_NP[dt]
    return np.dtype(str(dt).split(".")[-1])


def _cpu_to(self: Tensor, target_dtype: Any) -> Tensor:
    """CPU stand-in for Tensor.to() that mirrors nbxtensor dtype normalization."""
    np_dt = _np_dtype_for(target_dtype)
    return Tensor.from_numpy(np.ascontiguousarray(self.numpy().astype(np_dt)), dtype=target_dtype, device="cpu")


def _cpu_cat(tensors: List[Tensor], dim: int = 0) -> Tensor:
    dtypes = {t.nbx_dtype for t in tensors}
    assert len(dtypes) == 1, f"mixed nbx_dtype in cat: {dtypes}"
    dt = tensors[0].nbx_dtype
    arr = np.concatenate([t.numpy() for t in tensors], axis=dim)
    return Tensor.from_numpy(np.ascontiguousarray(arr), dtype=dt, device="cpu")


def _cpu_copy_(self: Tensor, src: Tensor) -> Tensor:
    self[tuple(slice(None) for _ in self.shape)] = src
    return self


def _install_cpu_nbx_allocs(monkeypatch, recorded_dtypes: List[Any] | None = None):
    def _fake_empty(shape, dtype=None, device=None):
        if recorded_dtypes is not None:
            recorded_dtypes.append(("empty", dtype))
        return Tensor.from_numpy(np.zeros(tuple(shape), dtype=_np_dtype_for(dtype)), dtype=dtype, device="cpu")

    def _fake_zeros(shape, dtype=None, device=None):
        if recorded_dtypes is not None:
            recorded_dtypes.append(("zeros", dtype))
        return Tensor.from_numpy(np.zeros(tuple(shape), dtype=_np_dtype_for(dtype)), dtype=dtype, device="cpu")

    monkeypatch.setattr(nt, "empty", _fake_empty)
    monkeypatch.setattr(nt, "zeros", _fake_zeros)
    monkeypatch.setattr(Tensor, "copy_", _cpu_copy_)


def test_triton_empty_like_shape_preserves_bool_nbx_dtype(monkeypatch):
    from neurobrix.triton.core.module.temporal_stream_runner import empty_like_shape

    recorded: List[Any] = []
    _install_cpu_nbx_allocs(monkeypatch, recorded)

    ref = _cpu_tensor(np.array([[True, False], [False, True]], dtype=np.bool_))
    assert ref.nbx_dtype == DType.bool_

    out = empty_like_shape(ref, [2, 3])
    assert out.shape == (2, 3)
    assert out.nbx_dtype == DType.bool_
    assert recorded == [("empty", DType.bool_)]


def test_parked_tensor_preserves_bool_nbx_dtype_and_upload():
    from neurobrix.core.module.temporal_stream_runner import ParkedTensor

    raw = np.array([[[True, False, True]]], dtype=np.bool_)
    t = _cpu_tensor(raw)
    parked = ParkedTensor(t)
    assert parked.dtype == DType.bool_
    assert parked.shape == (1, 1, 3)

    restored = parked.upload()
    assert restored.nbx_dtype == DType.bool_
    np.testing.assert_array_equal(restored.numpy(), raw)


@pytest.mark.parametrize("park_states", [False, True])
def test_temporal_stream_runner_two_passes_preserve_bool_output_and_state(monkeypatch, park_states):
    from neurobrix.core.module.temporal_stream_runner import ParkedTensor, run_stream

    _install_cpu_nbx_allocs(monkeypatch)
    monkeypatch.setattr(Tensor, "contiguous", lambda self: self)

    decl: Dict[str, Any] = {
        "input": "input::x",
        "output": "output::y",
        "output_axis": 2,
        "symbol": "T",
        "states": [{"name": "state::carry"}],
        "dags": {
            "first": {
                "tensors": {
                    "input::x": {"input_name": "x"},
                    "output::y": {
                        "output_name": "y",
                        "symbolic_shape": {"dims": [1, 1, "T"]},
                    },
                }
            },
            "next": {
                "tensors": {
                    "input::x": {"input_name": "x"},
                    "output::y": {
                        "output_name": "y",
                        "symbolic_shape": {"dims": [1, 1, "T"]},
                    },
                }
            },
        },
    }

    x_np = np.array([[[True, False, False, True]]], dtype=np.bool_)
    x = _cpu_tensor(x_np)
    seen_next_state: Dict[str, Any] = {}

    def run_first(inputs: Dict[str, Any]) -> Dict[str, Any]:
        chunk = inputs["x"]
        assert chunk.nbx_dtype == DType.bool_
        # State is the last frame of the first chunk: [False]
        st = _cpu_tensor(chunk.numpy()[:, :, -1:])
        return {
            "y": _cpu_tensor(chunk.numpy()),
            "state::carry": ParkedTensor(st) if park_states else st,
        }

    def run_next(inputs: Dict[str, Any]) -> Dict[str, Any]:
        chunk = inputs["x"]
        st = inputs["state::carry"]
        if park_states:
            assert isinstance(st, ParkedTensor)
            seen_next_state["parked_dtype"] = st.dtype
            st_tensor = st.upload()
        else:
            st_tensor = st
        seen_next_state["tensor_dtype"] = st_tensor.nbx_dtype
        seen_next_state["tensor_vals"] = st_tensor.numpy().copy()
        # Combine chunk with carried state (logical OR) to verify exact boolean values propagate
        combined = np.logical_or(chunk.numpy(), st_tensor.numpy())
        next_st = _cpu_tensor(combined[:, :, -1:])
        return {
            "y": _cpu_tensor(combined),
            "state::carry": ParkedTensor(next_st) if park_states else next_st,
        }

    out = run_stream(decl, [2, 2], x, "x", run_first, run_next)
    assert out.nbx_dtype == DType.bool_
    expected = np.array([[[True, False, False, True]]], dtype=np.bool_)
    np.testing.assert_array_equal(out.numpy(), expected)
    assert seen_next_state["tensor_dtype"] == DType.bool_
    np.testing.assert_array_equal(seen_next_state["tensor_vals"], np.array([[[False]]], dtype=np.bool_))
    if park_states:
        assert seen_next_state["parked_dtype"] == DType.bool_


def test_vendor_tiling_zeros_and_cat_preserve_bool_nbx_dtype(monkeypatch):
    from neurobrix.triton.core.module import vendor_tiling as vt

    recorded: List[Any] = []
    _install_cpu_nbx_allocs(monkeypatch, recorded)

    t0 = _cpu_tensor(np.array([[True, False], [False, True]], dtype=np.bool_))
    t1 = _cpu_tensor(np.array([[False, True], [True, False]], dtype=np.bool_))

    z = vt._zeros(t0, [2, 4])
    assert z.nbx_dtype == DType.bool_
    assert z.shape == (2, 4)
    np.testing.assert_array_equal(z.numpy(), np.zeros((2, 4), dtype=np.bool_))
    assert recorded[0] == ("zeros", DType.bool_)

    cat_h = vt._cat([t0, t1], axis=1)
    assert cat_h.nbx_dtype == DType.bool_
    expected_h = np.concatenate([t0.numpy(), t1.numpy()], axis=1)
    np.testing.assert_array_equal(cat_h.numpy(), expected_h)

    cat_v = vt._cat([t0, t1], axis=0)
    assert cat_v.nbx_dtype == DType.bool_
    expected_v = np.concatenate([t0.numpy(), t1.numpy()], axis=0)
    np.testing.assert_array_equal(cat_v.numpy(), expected_v)


def test_vendor_tiling_match_dtype_uses_nbx_dtype_in_ramp_crop_and_mask_sum(monkeypatch):
    from neurobrix.triton.core.module import vendor_tiling as vt

    _install_cpu_nbx_allocs(monkeypatch)
    real_from_numpy = Tensor.from_numpy
    monkeypatch.setattr(
        Tensor,
        "from_numpy",
        staticmethod(lambda arr, dtype=None, device=None: real_from_numpy(arr, dtype=dtype, device="cpu")),
    )
    monkeypatch.setattr(Tensor, "contiguous", lambda self: self)
    monkeypatch.setattr(Tensor, "clone", lambda self: _cpu_tensor(self.numpy().copy(), dtype=self.nbx_dtype))
    monkeypatch.setattr(Tensor, "__mul__", lambda self, other: _cpu_tensor(self.numpy().astype(np.float32) * other.numpy().astype(np.float32)))
    monkeypatch.setattr(Tensor, "__add__", lambda self, other: _cpu_tensor((self.numpy() + other.numpy()).astype(self.numpy().dtype), dtype=self.nbx_dtype))

    to_calls: List[Any] = []

    def _tracked_to(self: Tensor, target_dtype: Any) -> Tensor:
        to_calls.append(target_dtype)
        return _cpu_to(self, target_dtype)

    monkeypatch.setattr(Tensor, "to", _tracked_to)

    # Direct _match_dtype checks on bool vs uint8
    b = _cpu_tensor(np.array([True, False], dtype=np.bool_))
    u = _cpu_tensor(np.array([1, 0], dtype=np.uint8))
    assert vt._match_dtype(b, DType.bool_) is b
    assert to_calls == []
    cast_u = vt._match_dtype(u, DType.bool_)
    assert cast_u.nbx_dtype == DType.bool_
    assert to_calls == [DType.bool_]

    # ramp_crop (2x2 tiles -> exercises both vertical and horizontal blends)
    to_calls.clear()
    z_f16 = _cpu_tensor(np.ones((1, 1, 6, 6), dtype=np.float16))
    decl_rc = {
        "tile": [4, 4],
        "stride": [2, 2],
        "blend": [2, 2],
        "crop": [2, 2],
        "in_axes": [2, 3],
        "out_axes": [2, 3],
    }
    out_rc = vt.ramp_crop(z_f16, decl_rc, lambda t: t)
    assert out_rc.nbx_dtype == DType.float16
    assert len(to_calls) >= 8 and all(dt == DType.float16 for dt in to_calls)

    # mask_sum (2x2x2 tiles -> exercises both rising head and falling tail ramps)
    to_calls.clear()
    x_f16 = _cpu_tensor(np.ones((1, 1, 6, 6, 6), dtype=np.float16))
    decl_ms = {
        "tile_in": [4, 4, 4],
        "stride_in": [2, 2, 2],
        "tile_out": [4, 4, 4],
        "stride_out": [2, 2, 2],
        "in_axes": [2, 3, 4],
        "out_axes": [2, 3, 4],
        "out_scale": [[1, 1], [1, 1], [1, 1]],
    }
    out_ms = vt.mask_sum(x_f16, decl_ms, lambda t: t)
    assert out_ms.nbx_dtype == DType.float16
    assert len(to_calls) >= 8 and all(dt == DType.float16 for dt in to_calls)


class _VarResolver:
    def __init__(self, values: Dict[str, Any]):
        self.resolved = dict(values)
        self.loop_state: Dict[str, Any] = {"step": _cpu_tensor(np.array([1.0], dtype=np.float32))}

    def get(self, key: str, default: Any = None) -> Any:
        return self.resolved.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.resolved[key] = value


def _build_cfg_engine(monkeypatch, pos_hidden, neg_hidden, pos_mask, neg_mask, *, solver_text_mask=None):
    from neurobrix.triton.cfg import engine as cfg_mod

    real_from_numpy = Tensor.from_numpy
    monkeypatch.setattr(
        Tensor,
        "from_numpy",
        staticmethod(lambda arr, dtype=None, device=None: real_from_numpy(arr, dtype=dtype, device="cpu")),
    )
    to_targets: List[Any] = []

    def _tracked_cfg_to(self: Tensor, target_dtype: Any) -> Tensor:
        to_targets.append(target_dtype)
        return _cpu_to(self, target_dtype)

    monkeypatch.setattr(Tensor, "to", _tracked_cfg_to)
    monkeypatch.setattr(Tensor, "expand", lambda self, n: _cpu_tensor(np.broadcast_to(self.numpy(), (n,)).copy(), dtype=self.nbx_dtype))
    monkeypatch.setattr(cfg_mod.nt, "cat", _cpu_cat)
    monkeypatch.setattr(cfg_mod._torch_interop, "torch_to_nbx", lambda x: x)

    topology = {
        "flow": {"loop": {"state_variable": "global.latents"}},
        "connections": [
            {"from": "text_encoder.last_hidden_state", "to": "transformer.encoder_hidden_states"},
            {"from": "global.encoder_attention_mask", "to": "transformer.encoder_attention_mask"},
        ],
    }
    resolver = _VarResolver({
        "text_encoder.last_hidden_state": pos_hidden,
        "text_encoder.negative_hidden_state": neg_hidden,
        "global.attention_mask": pos_mask,
        "text_encoder.negative_attention_mask": neg_mask,
    })
    modules = {}
    if solver_text_mask is not None:
        modules["scheduler"] = SimpleNamespace(solver=SimpleNamespace(text_mask=solver_text_mask))
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology),
        variable_resolver=resolver,
        loop_id="step",
        modules=modules,
        compute_dtype=lambda comp_name: DType.float32,
    )

    eng = cfg_mod.TritonCFGEngine.__new__(cfg_mod.TritonCFGEngine)
    eng._ctx = ctx
    eng._get_encoder_hidden_states_key = lambda: "text_encoder.last_hidden_state"
    eng._stage_pag_skip = lambda *a, **k: None

    captured: Dict[str, Any] = {"to_targets": to_targets}

    def _fake_guidance_pass(comp_name, batched, batched_timestep, vace_vars, extra_vars):
        captured["batched"] = dict(batched)
        n = batched["global.latents"].shape[0]
        return _cpu_tensor(np.zeros((n, 2), dtype=np.float32))

    eng._guidance_pass = _fake_guidance_pass
    eng.combined_passes = lambda comp_name, parts, *a, **k: (None, None, parts[-1])
    return eng, captured


@pytest.mark.parametrize(
    "case_name,neg_mask_np,pag_scale,stg_spec,solver_text_mask,expected_rows",
    [
        (
            "cfg_uint8_neg_mask_cast_to_bool",
            np.array([[1, 1, 0]], dtype=np.uint8),
            None,
            None,
            None,
            [[True, True, False], [True, False, True]],
        ),
        (
            "pag_int64_neg_mask_cast_to_bool",
            np.array([[1, 0, 0]], dtype=np.int64),
            1.5,
            None,
            None,
            [[True, False, False], [True, False, True], [True, False, True]],
        ),
        (
            "stg_uint8_neg_mask_cast_to_bool",
            np.array([[0, 1, 1]], dtype=np.uint8),
            None,
            {"g_is_one": False, "layers": [0]},
            None,
            [[False, True, True], [True, False, True], [True, False, True]],
        ),
        (
            "ones_fn_pag_preserves_bool",
            np.array([[1, 0, 0]], dtype=np.uint8),
            1.5,
            None,
            False,
            [[True, True, True], [True, True, True], [True, True, True]],
        ),
    ],
)
def test_triton_cfg_engine_preserves_bool_nbx_dtype_for_masks_and_hidden(
    monkeypatch, case_name, neg_mask_np, pag_scale, stg_spec, solver_text_mask, expected_rows
):
    pos_hidden = _cpu_tensor(np.ones((1, 3, 2), dtype=np.float16))
    neg_hidden = _cpu_tensor(np.zeros((1, 3, 2), dtype=np.float32))
    pos_mask = _cpu_tensor(np.array([[True, False, True]], dtype=np.bool_))
    neg_mask = _cpu_tensor(neg_mask_np)
    state = _cpu_tensor(np.ones((1, 2), dtype=np.float32))
    timestep = _cpu_tensor(np.array([1.0], dtype=np.float32))

    eng, captured = _build_cfg_engine(
        monkeypatch, pos_hidden, neg_hidden, pos_mask, neg_mask, solver_text_mask=solver_text_mask
    )
    eng._execute_batched_cfg(
        "transformer",
        state,
        timestep,
        guidance_scale=5.0,
        pag_scale=pag_scale,
        stg_spec=stg_spec,
    )

    batched_hidden = captured["batched"]["text_encoder.last_hidden_state"]
    assert batched_hidden.nbx_dtype == DType.float16
    assert captured["to_targets"] and all(isinstance(dt, DType) for dt in captured["to_targets"])

    batched_mask = captured["batched"]["global.encoder_attention_mask"]
    assert batched_mask.nbx_dtype == DType.bool_, f"{case_name}: got {batched_mask.nbx_dtype}"
    np.testing.assert_array_equal(batched_mask.numpy(), np.array(expected_rows, dtype=np.bool_))


@pytest.mark.parametrize(
    "np_dt, expected",
    [
        (np.bool_, DType.bool_),
        (np.float16, DType.float16),
        (np.float32, DType.float32),
    ],
)
def test_triton_chain_sentinel_preserves_logical_nbx_dtype(monkeypatch, np_dt, expected):
    """ChainSentinel returned by a Triton residual-chain intermediate must carry t.nbx_dtype
    (DType.bool_ for booleans, never Triton storage dtype uint8)."""
    from neurobrix.triton.core.module.operation_splitter import OperationSplitter, OperationSplitPlan

    plan = OperationSplitPlan("vae")
    plan.inplace_adds = []
    plan.inplace_unary = []
    plan.add_residual_chain({
        "fork_uid": "aten.add::0",
        "merge_uid": "aten.add::2",
        "chain_uids": ["aten.conv::0"],
        "tile_factor": 2,
        "spatial_axis": 2,
        "halo": 1,
        "shape": [1, 2, 4, 4],
    })
    eng = OperationSplitter(plan)
    ex = SimpleNamespace(mode="triton", _dag={"ops": {}, "tensors": {}, "execution_order": []}, _weights={}, _op_uid_interceptors={})
    ex.register_op_uid_interceptors = lambda m, **_kw: ex._op_uid_interceptors.update(m)
    eng.register_into_graph_executor(ex)

    t = _cpu_tensor(np.zeros((1, 2, 4, 4), dtype=np_dt), dtype=expected)
    assert t.nbx_dtype == expected
    cid = "vae::aten.add::0->aten.add::2"
    eng._chain_registry[cid] = t

    sentinel = ex._op_uid_interceptors["aten.conv::0"](t)
    assert sentinel is not None
    assert sentinel.chain_id == cid
    assert sentinel.shape == (1, 2, 4, 4)
    assert sentinel.dtype == expected
