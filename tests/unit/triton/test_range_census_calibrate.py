"""Card-less, torch-free unit tests for Triton range census and replay calibration guard."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from nbxtensor import DType, Tensor

from neurobrix.core.dtype import calibration as cal


def _as_f32_array(x: Tensor) -> np.ndarray:
    arr = x.numpy()
    if x.nbx_dtype == DType.bfloat16:
        return (arr.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def test_range_census_observe_records_nbxtensor_float_and_skips_int(monkeypatch):
    from neurobrix.triton import range_census

    class _FakeArray:
        def __init__(self, arr: np.ndarray, nbx_dt: DType = DType.float32) -> None:
            self._arr = arr
            self.nbx_dtype = nbx_dt

        def numpy(self) -> np.ndarray:
            return self._arr

        def item(self) -> float:
            return float(self._arr.item())

    def _to_np(v):
        if isinstance(v, Tensor):
            return _as_f32_array(v)
        return v.numpy()

    monkeypatch.setattr(range_census.nt, "abs", lambda x: _FakeArray(np.abs(_to_np(x))))
    monkeypatch.setattr(range_census.nt, "amax", lambda x: _FakeArray(np.array(np.max(_to_np(x)))))
    monkeypatch.setattr(
        range_census.nt,
        "nan_to_num",
        lambda x, nan=0.0, posinf=0.0, neginf=0.0: _FakeArray(
            np.nan_to_num(_to_np(x), nan=nan, posinf=posinf, neginf=neginf)
        ),
    )

    census = cal.RangeCensus()
    t_f32 = Tensor.from_numpy(np.array([[1.0, -7.5], [3.0, 0.5]], dtype=np.float32), device="cpu")
    t_f16 = Tensor.from_numpy(np.array([-2.25, 4.0], dtype=np.float16), device="cpu")
    # 0xC080 = -4.0, 0x40A0 = +5.0 in bfloat16
    t_bf16 = Tensor.from_numpy(np.array([0xC080, 0x40A0], dtype=np.uint16), dtype=DType.bfloat16, device="cpu")
    t_nonfinite = Tensor.from_numpy(np.array([2.0, np.inf, -1.0], dtype=np.float32), device="cpu")
    t_int = Tensor.from_numpy(np.arange(4, dtype=np.int64), device="cpu")

    range_census.observe(census, "aten.add::0", [t_f32])
    range_census.observe(census, "aten.mul::1", [t_f16])
    range_census.observe(census, "aten.mm::2", [t_bf16])
    range_census.observe(census, "aten.mul::1", [t_nonfinite])
    range_census.observe(census, "aten.arange::3", [t_int])

    got = census.finalize()
    assert len(got) == 3
    assert got["aten.add::0"] == 7.5
    assert got["aten.mul::1"] == 4.0
    assert got["aten.mm::2"] == 5.0
    assert census.non_finite_ops() == ["aten.mul::1"]
    assert "aten.arange::3" not in got


def test_replay_maybe_run_declines_during_active_calibration(monkeypatch):
    from neurobrix.triton import replay

    monkeypatch.setattr(replay, "ENABLED", True)
    monkeypatch.setattr(
        replay,
        "_seed_autotune_once",
        lambda: (_ for _ in ()).throw(AssertionError("maybe_run reached _seed_autotune_once during calibration")),
    )
    monkeypatch.setattr(
        replay,
        "signature",
        lambda seq: (_ for _ in ()).throw(AssertionError("maybe_run reached signature during calibration")),
    )

    seq = SimpleNamespace(dag={"component_name": "transformer"})
    cal.begin_calibration()
    try:
        assert cal.active_census("transformer") is not None
        assert replay.maybe_run(seq, False, None) is False
    finally:
        cal.end_calibration()
