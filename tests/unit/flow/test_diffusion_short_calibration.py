"""Unit tests for #4002: short fp16 diffusion calibration at first activation,
normal reload from source graph, and conservative safety net on non-finite step.

Torch-free tests run in both `nbx_t214` and `nbx_notorch`; PyTorch-specific
tests skip cleanly when torch is absent.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from neurobrix.core.dtype import calibration as cal
from neurobrix.core.flow.base import FlowContext
from neurobrix.core.flow.iterative_steps import IterativeSteps
from neurobrix.core.runtime import precision_contract as pc
from neurobrix.core.runtime.graph_executor import GraphExecutor

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

try:
    import nbxtensor
    from nbxtensor import DType, Tensor as NBXTensor
    HAS_NBXTENSOR = True
except ImportError:
    nbxtensor = None
    DType = None
    NBXTensor = None
    HAS_NBXTENSOR = False


def _mini_dag(comp_name: str = "transformer") -> Dict[str, Any]:
    return {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": comp_name,
        "torch_dtype": "float16",
        "symbolic_context": {},
        "input_tensor_ids": ["t_in"],
        "output_tensor_ids": ["t_out"],
        "tensors": {
            "t_in": {"shape": [1, 4], "dtype": "float16", "is_input": True, "input_name": "hidden_states"},
            "t_w": {"shape": [4, 4], "dtype": "float16", "is_weight": True, "weight_name": "proj.weight"},
            "t_out": {"shape": [1, 4], "dtype": "float16"},
        },
        "ops": {
            "op_mm": {
                "op_type": "aten::mm",
                "input_tensor_ids": ["t_in", "t_w"],
                "output_tensor_ids": ["t_out"],
                "attributes": {},
            }
        },
        "execution_order": ["op_mm"],
    }


def _make_container(tmp_path: Path, comp_names=("transformer",)) -> Path:
    cdir = tmp_path / "demo_container"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "manifest.json").write_text(json.dumps({"model_name": "demo_model"}), encoding="utf-8")
    for c in comp_names:
        gdir = cdir / "components" / c
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / "graph.json").write_text(json.dumps(_mini_dag(c)), encoding="utf-8")
    return cdir


@pytest.fixture(autouse=True)
def _isolated_calibration_store(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "cal_store")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False)
    cal._DECODING.clear()
    yield
    cal._ACTIVE = None
    cal._EVERY = False
    cal._DECODING.clear()


class _FakeSolver:
    def __init__(self, timesteps: List[float]):
        self.timesteps = list(timesteps)
        self._begin = 0
        self._index = 0
        self.sigmas = np.linspace(1.0, 0.0, len(timesteps) + 1, dtype=np.float32)
        self.facts = {"_class_name": "FlowMatchEulerDiscreteScheduler"}

    def set_probe_offset(self, offset: int):
        self._index = self._begin + int(offset)


class _FakeDriver:
    def __init__(self, timesteps: List[float]):
        self.solver = _FakeSolver(timesteps)
        self.timesteps = list(timesteps)
        self.num_train_timesteps = 1000
        self._history: List[Any] = ["hist_0"]
        self._last_sample = "last_s"
        self._last_noise = "last_n"
        self.step_calls = 0

    def scale_model_input(self, sample):
        return sample * 1.0

    def snapshot_state(self):
        return {
            "history": list(self._history),
            "last_sample": self._last_sample,
            "last_noise": self._last_noise,
            "solver_index": self.solver._index,
        }

    def restore_state_snapshot(self, snap):
        self._history = list(snap["history"])
        self._last_sample = snap["last_sample"]
        self._last_noise = snap["last_noise"]
        self.solver._index = snap["solver_index"]

    def set_probe_step(self, step_idx: int):
        self.solver._index = self.solver._begin + int(step_idx)

    def step(self, model_output, sample):
        self.step_calls += 1
        self._history = [model_output, *self._history][:2]
        self._last_sample = sample
        self.solver._index += 1
        return sample + model_output


class _FakeResolver:
    def __init__(self, initial: Dict[str, Any]):
        self.resolved = dict(initial)
        self.loop_state: Dict[str, Any] = {}

    def get(self, key: str, default=None):
        return self.resolved.get(key, default)

    def set(self, key: str, value: Any):
        self.resolved[key] = value


class _FakeExecutor:
    def __init__(self, cache_path: Path, comp_name: str, dag: Dict[str, Any], dtype: str = "float16"):
        self._cache_path = str(cache_path)
        self._component_name = comp_name
        self._dag = dict(dag)
        self.dtype = dtype
        self._dtype_engine = None
        self.reload_count = 0
        self._contract_is_short = None

    @property
    def dag(self):
        return self._dag

    def compute_dtype_name(self) -> str:
        return self.dtype

    def source_graph(self):
        return _mini_dag(self._component_name)

    def reload_from_source_graph(self):
        self.reload_count += 1
        self._contract_is_short = None

    def uses_short_calibration(self) -> bool:
        return pc.is_short_record(self._cache_path, self._component_name, self._dag, self.dtype)


class _DummyHandler(IterativeSteps):
    def __init__(self, ctx, loop_components: List[str], on_run_cb):
        self.ctx = ctx
        self._loop_components = set(loop_components)
        self._on_run_cb = on_run_cb
        self._apg_state = SimpleNamespace(running_average=np.array([1.0, 2.0], dtype=np.float32))
        self._step_apg_ctx = None
        self._step_stg_spec = None

    def _is_loop_component(self, comp_name: str) -> bool:
        return comp_name in self._loop_components

    def _step_timestep_and_convention(self, comp_name, timestep):
        return (timestep, "float32"), None, None

    def _build_step_timestep(self, comp_name, scaled_state, state_key, driver, t, t_dtype, timestep):
        return scaled_state, float(t)

    def _step_cfg_scale(self, dual, timestep, guidance_scale):
        return guidance_scale

    def _step_uses_cfg(self, do_cfg, dual, comp_name, scale):
        return do_cfg

    def _step_guidance(self, flow_conv, scale, step_idx, timestep, num_steps):
        return scale

    def _image_pull(self, comp_name, step_idx, num_steps):
        return None

    def _run_loop_step_component(self, comp_name, state_key, scaled_state, scaled_timestep,
                                 do_cfg, guidance_scale, list_spec, flow_conv, i2v_apply_fn, image_pull=None):
        return self._on_run_cb(comp_name, scaled_timestep, scaled_state)


def test_calibration_record_short_flag_roundtrip(tmp_path):
    dag = _mini_dag("transformer")
    rec = cal.CalibrationRecord.build(
        "demo_model", "transformer", dag, {"op_mm": 12.5},
        stimulus={"steps": 20}, passes=2, reference="conservative", short=True,
    )
    assert rec.short is True
    p = tmp_path / "transformer.json"
    rec.save(p)
    loaded = cal.CalibrationRecord.load(p)
    assert loaded.short is True
    assert loaded.max_abs == {"op_mm": 12.5}

    # Older records without "short" default cleanly to False
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw.pop("short")
    p.write_text(json.dumps(raw), encoding="utf-8")
    assert cal.CalibrationRecord.load(p).short is False


def test_census_exists_forces_conservative_in_resolve_and_plan_time_contract(tmp_path):
    cdir = _make_container(tmp_path)
    dag = _mini_dag("transformer")
    rec = cal.CalibrationRecord.build(
        "demo_model", "transformer", dag, {"op_mm": 1.0},
        stimulus={}, passes=2, reference="conservative", short=True,
    )
    rec.save(cal.store_path("demo_model", "transformer", "triton"))
    rec.save(cal.store_path("demo_model", "transformer", "pytorch"))

    # Without active census: calibrated (safe=True)
    safe, pins, narrow = pc.resolve(str(cdir), "transformer", dag, compute_dtype="float16")
    assert safe is True
    assert pc.is_short_record(str(cdir), "transformer", dag, "float16") is True

    # With active census: conservative (safe=False) in resolve AND plan_time_contract
    assert cal.enroll(str(cdir), "transformer", dag) is True
    safe_c, pins_c, narrow_c = pc.resolve(str(cdir), "transformer", dag, compute_dtype="float16")
    assert safe_c is False
    assert narrow_c == frozenset()
    assert pc.is_short_record(str(cdir), "transformer", dag, "float16") is False

    from neurobrix.triton.prism.runtime_widths import plan_time_contract as tr_ptc
    tc = tr_ptc(str(cdir), "transformer", dag, "float16")
    assert tc.safe is False
    assert tc.unmeasured is True

    if HAS_TORCH:
        from neurobrix.pytorch.prism.runtime_widths import plan_time_contract as pt_ptc
        pc_pt = pt_ptc(str(cdir), "transformer", dag, "float16")
        assert pc_pt.safe is False
        assert pc_pt.unmeasured is True


def test_short_calibration_skips_when_two_or_fewer_steps(tmp_path):
    cdir = _make_container(tmp_path)
    dag = _mini_dag("transformer")
    ex = _FakeExecutor(cdir, "transformer", dag, dtype="float16")
    vr = _FakeResolver({"global.latents": np.ones((1, 4), dtype=np.float32)})
    driver = _FakeDriver([900.0, 100.0])
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=str(cdir), topology={"flow": {"loop": {"components": ["transformer"]}}}),
        executors={"transformer": ex},
        variable_resolver=vr,
        loop_id="loop",
        mode="triton",
        reload_component_contract=None,
    )
    calls = []
    h = _DummyHandler(ctx, ["transformer"], lambda c, t, s: calls.append((c, t)))
    checked = set()
    h._maybe_short_calibrate_loop_component(
        "transformer", 0, 2, driver, None, "global.latents", vr.get("global.latents"),
        False, 1.0, None, checked,
    )
    assert calls == []
    assert ex.reload_count == 0
    assert not cal.store_path("demo_model", "transformer", "triton").exists()


def test_short_calibration_dual_experts_preserves_state_driver_apg_and_reloads(tmp_path):
    cdir = _make_container(tmp_path, ("transformer_high", "transformer_low"))
    dag_h = _mini_dag("transformer_high")
    dag_l = _mini_dag("transformer_low")
    ex_h = _FakeExecutor(cdir, "transformer_high", dag_h, dtype="float16")
    ex_l = _FakeExecutor(cdir, "transformer_low", dag_l, dtype="float16")
    init_lat = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    vr = _FakeResolver({"global.latents": init_lat.copy(), "global.prompt": "hi"})
    timesteps = [950.0, 800.0, 650.0, 450.0, 300.0, 100.0]
    driver = _FakeDriver(timesteps)
    dual = {"high": "transformer_high", "low": "transformer_low", "boundary": 500.0}

    # Regression: pkg.cache_path is a Path while executor._cache_path is a str
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=Path(cdir), topology={"flow": {"loop": {"components": ["transformer_high", "transformer_low"]}}}),
        executors={"transformer_high": ex_h, "transformer_low": ex_l},
        variable_resolver=vr,
        loop_id="loop",
        mode="triton",
        reload_component_contract=None,
    )

    probed = []

    def _on_run(comp_name, ts, scaled_state):
        # Simulate Triton lazy enroll during first run + census observation + temporary resolver/apg mutation
        dag = dag_h if comp_name == "transformer_high" else dag_l
        cal.enroll(str(cdir), comp_name, dag)
        c = cal.active_census(comp_name, str(cdir))
        c.observe_host("op_mm", float(ts), False)
        c.pass_done()
        vr.set(f"{comp_name}.output_0", np.full((1, 4), ts, dtype=np.float32))
        h._apg_state.running_average[:] = 999.0
        probed.append((comp_name, ts, driver.solver._index))

    h = _DummyHandler(ctx, ["transformer_high", "transformer_low"], _on_run)
    checked = set()

    # Step 0: only transformer_high is active (indices 0,1,2 -> probes 0 and 2)
    h._maybe_short_calibrate_loop_component(
        "transformer_high", 0, len(timesteps), driver, dual, "global.latents", init_lat,
        False, 1.0, None, checked,
    )
    assert probed == [("transformer_high", 950.0, 0), ("transformer_high", 650.0, 2)]
    assert ex_h.reload_count == 1
    assert ex_l.reload_count == 0
    assert driver.step_calls == 0
    assert driver.solver._index == 0
    assert driver._history == ["hist_0"]
    assert np.array_equal(vr.get("global.latents"), init_lat)
    assert "transformer_high.output_0" not in vr.resolved
    assert np.array_equal(h._apg_state.running_average, np.array([1.0, 2.0], dtype=np.float32))
    rec_h = cal.CalibrationRecord.load(cal.store_path("demo_model", "transformer_high", "triton"))
    assert rec_h is not None and rec_h.short is True and rec_h.max_abs["op_mm"] == 950.0
    assert not cal.census_exists("transformer_high", str(cdir))

    # Step 3: boundary crossed -> transformer_low activates (indices 3,4,5 -> probes 3 and 5)
    driver.solver._index = 3
    h._maybe_short_calibrate_loop_component(
        "transformer_low", 3, len(timesteps), driver, dual, "global.latents", init_lat,
        False, 1.0, None, checked,
    )
    assert probed[2:] == [("transformer_low", 450.0, 3), ("transformer_low", 100.0, 5)]
    assert ex_l.reload_count == 1
    assert driver.solver._index == 3
    rec_l = cal.CalibrationRecord.load(cal.store_path("demo_model", "transformer_low", "triton"))
    assert rec_l is not None and rec_l.short is True and rec_l.max_abs["op_mm"] == 450.0


def test_safety_net_retries_once_merges_and_reloads_or_raises_unchanged(tmp_path, caplog):
    cdir = _make_container(tmp_path)
    dag = _mini_dag("transformer")
    # Seed a short=True calibration record
    seed_rec = cal.CalibrationRecord.build(
        "demo_model", "transformer", dag, {"op_mm": 10.0},
        stimulus={"steps": 10}, passes=2, reference="conservative:triton", short=True,
    )
    seed_rec.save(cal.store_path("demo_model", "transformer", "triton"))

    ex = _FakeExecutor(cdir, "transformer", dag, dtype="float16")
    prev_state = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    vr = _FakeResolver({"global.latents": prev_state.copy()})
    driver = _FakeDriver([900.0, 500.0, 100.0])
    driver.solver._index = 1
    driver_snap = IterativeSteps._snapshot_driver_state(driver)
    # Simulate a corrupted driver after a bad step
    driver.solver._index = 2
    driver._history = ["corrupted"]

    ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=str(cdir), topology={"flow": {"loop": {"components": ["transformer"]}}}),
        executors={"transformer": ex},
        variable_resolver=vr,
        loop_id="loop",
        mode="triton",
        reload_component_contract=None,
    )
    h = _DummyHandler(ctx, ["transformer"], lambda c, t, s: None)
    apg_snap = h._snapshot_apg_state()
    h._apg_state.running_average[:] = -5.0

    # Case 1: retry succeeds (finite) -> merges max_abs, emits INFO, reloads calibrated
    def _retry_ok(state_in):
        assert np.array_equal(state_in, prev_state)
        assert driver.solver._index == 1
        assert driver._history == ["hist_0"]
        assert cal.census_exists("transformer", str(cdir))
        c = cal.active_census("transformer", str(cdir))
        c.observe_host("op_mm", 50000.0, False)
        c.pass_done()
        return np.ones((1, 4), dtype=np.float32), state_in + 1.0

    def _is_finite_np(x):
        return bool(np.isfinite(x).all())

    def _gate_np(state, step_idx, ts, comp_name):
        if not np.isfinite(state).all():
            raise RuntimeError(f"ZERO FALLBACK: non-finite diffusion loop state after scheduler step {step_idx + 1} (component {comp_name!r}, timestep {float(ts):g})")

    with caplog.at_level(logging.INFO):
        mo, st = h._retry_non_finite_short_step(
            "transformer", 1, 500.0, "global.latents", driver,
            prev_state, driver_snap, apg_snap,
            np.array([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float32), None,
            _is_finite_np, _retry_ok, _gate_np,
        )
    assert np.isfinite(mo).all() and np.isfinite(st).all()
    assert ex.reload_count == 2  # once for conservative retry, once for updated calibrated contract
    assert not cal.census_exists("transformer", str(cdir))
    updated = cal.CalibrationRecord.load(cal.store_path("demo_model", "transformer", "triton"))
    assert updated is not None
    assert updated.max_abs["op_mm"] == 50000.0
    assert updated.passes == 3
    assert any("recovered on conservative retry" in r.message and "may differ" in r.message for r in caplog.records)

    # Case 2: retry STILL non-finite -> discards census and raises exact gate RuntimeError
    def _retry_still_nan(state_in):
        return np.full((1, 4), np.nan, dtype=np.float32), np.full((1, 4), np.nan, dtype=np.float32)

    with pytest.raises(RuntimeError, match="ZERO FALLBACK: non-finite diffusion loop state after scheduler step 2"):
        h._retry_non_finite_short_step(
            "transformer", 1, 500.0, "global.latents", driver,
            prev_state, driver_snap, apg_snap,
            np.full((1, 4), np.nan, dtype=np.float32), None,
            _is_finite_np, _retry_still_nan, _gate_np,
        )
    assert not cal.census_exists("transformer", str(cdir))


def test_reload_from_source_graph_keeps_weights_and_restores_triton_fp32_pre_bind(tmp_path):
    cdir = _make_container(tmp_path)
    dag = _mini_dag("transformer")

    if HAS_TORCH:
        ex_pt = GraphExecutor(device="cpu", dtype="float16", mode="compiled", family="diffusion", vendor="nvidia", arch="volta")
        ex_pt._cache_path = str(cdir)
        ex_pt.load_graph_from_dict(dag)
        w_orig = torch.zeros((4, 4), dtype=torch.float32)
        ex_pt._weights["proj.weight"] = w_orig
        ex_pt._weights_loaded = True
        stale = {str(ex_pt._dtype_engine.compute_dtype): (True, frozenset({"stale.op"}), frozenset())}
        ex_pt._contract_at_first_compile = stale
        ex_pt.reload_from_source_graph()
        assert ex_pt._weights["proj.weight"] is w_orig
        assert ex_pt._weights_loaded is True
        # the reload resolves on the source graph and keeps that contract, never the one before it
        assert ex_pt._contract_at_first_compile is not stale
        assert all("stale.op" not in pins for _safe, pins, _narrow in ex_pt._contract_at_first_compile.values())
        assert "stale.op" not in ex_pt._dtype_engine.precision_contract()[1]

    if HAS_NBXTENSOR:
        ex_tr = GraphExecutor(device="cpu", dtype="float16", mode="triton", family="diffusion", vendor="nvidia", arch="volta")
        ex_tr._cache_path = str(cdir)
        ex_tr.load_graph_from_dict(dag)
        w_f16 = NBXTensor.from_numpy(np.ones((4, 4), dtype=np.float16), device="cpu")
        w_f32 = NBXTensor.from_numpy(np.ones((4, 4), dtype=np.float32), device="cpu")
        ex_tr._weights["proj.weight"] = w_f32
        ex_tr._fp32_pre_bind = {"proj.weight": w_f16}
        ex_tr._fp32_constants_bound = True
        ex_tr._fp32_bound_names = frozenset({"proj.weight"})
        ex_tr._weights_loaded = True
        ex_tr._contract_at_first_compile = {"float16": (False, frozenset(), frozenset())}
        ex_tr.reload_from_source_graph()
        assert ex_tr._weights["proj.weight"] is w_f16
        assert ex_tr._fp32_constants_bound is False
        assert "_fp32_bound_names" not in ex_tr.__dict__
        assert "_fp32_pre_bind" not in ex_tr.__dict__
        assert "_contract_at_first_compile" not in ex_tr.__dict__


def _two_layer_dag(comp_name: str = "transformer") -> Dict[str, Any]:
    tensors: Dict[str, Any] = {
        "t_in": {"shape": [1, 4], "dtype": "float16", "is_input": True, "input_name": "hidden_states"},
    }
    ops: Dict[str, Any] = {}
    prev = "t_in"
    for i in range(2):
        tensors[f"w{i}"] = {"shape": [4, 4], "dtype": "float16", "is_weight": True, "weight_name": f"b{i}.weight"}
        tensors[f"m{i}"] = {"shape": [1, 4], "dtype": "float16"}
        tensors[f"s{i}"] = {"shape": [1, 4], "dtype": "float16"}
        ops[f"aten.mm::{i}"] = {
            "op_type": "aten::mm",
            "op_uid": f"aten.mm::{i}",
            "input_tensor_ids": [prev, f"w{i}"],
            "output_tensor_ids": [f"m{i}"],
            "attributes": {"args": [{"type": "tensor", "tensor_id": prev}, {"type": "tensor", "tensor_id": f"w{i}"}], "kwargs": {}},
        }
        ops[f"aten.softmax::{i}"] = {
            "op_type": "aten::softmax",
            "op_uid": f"aten.softmax::{i}",
            "input_tensor_ids": [f"m{i}"],
            "output_tensor_ids": [f"s{i}"],
            "attributes": {"args": [{"type": "tensor", "tensor_id": f"m{i}"}, {"type": "scalar", "value": -1}], "kwargs": {}},
        }
        prev = f"s{i}"
    return {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": comp_name,
        "torch_dtype": "float16",
        "symbolic_context": {},
        "input_tensor_ids": ["t_in"],
        "output_tensor_ids": [prev],
        "tensors": tensors,
        "ops": ops,
        "execution_order": list(ops),
    }


def _setup_streamed_fixture(tmp_path: Path, monkeypatch, mode: str):
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "store")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False)
    comp = "transformer"
    cdir = tmp_path / "m"
    (cdir / "components" / comp).mkdir(parents=True)
    (cdir / "manifest.json").write_text('{"model_name":"demo_model"}', encoding="utf-8")
    g = _two_layer_dag(comp)
    (cdir / "components" / comp / "graph.json").write_text(json.dumps(g), encoding="utf-8")
    pkg = SimpleNamespace(cache_path=str(cdir))

    def make_ex():
        ex = GraphExecutor(
            device="cuda:0", dtype="float16", mode=mode,
            family="diffusion", vendor="nvidia", arch="volta",
        )
        ex._cache_path = str(cdir)
        ex.load_graph_from_dict(json.loads((cdir / "components" / comp / "graph.json").read_text(encoding="utf-8")))
        return ex

    return comp, cdir, g, pkg, make_ex


@pytest.mark.skipif(not HAS_TORCH, reason="requires torch")
@pytest.mark.parametrize("armed", [True, False])
def test_streamed_pieces_follow_contract_pytorch(tmp_path: Path, monkeypatch, armed: bool):
    """PyTorch LayerStreamingStrategy pieces follow contract reloads (calibrated and conservative net)."""
    from neurobrix import branch_door
    from neurobrix.core.optim.passes.normalize import graph_fingerprint
    from neurobrix.core.runtime.replan import Replan, reload_component_contract
    from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_container
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    branch_door.choose("compiled")
    comp, cdir, g, pkg, make_ex = _setup_streamed_fixture(tmp_path, monkeypatch, "compiled")
    assert cal.enroll(str(cdir), comp, g)
    planned = graph_fingerprint(normalize_for_container(g, "compiled", "diffusion", pkg, comp, "float16"))
    base = make_ex()
    order = list(g["ops"])
    ctx = SimpleNamespace(
        component_executors={comp: base},
        layer_segments={comp: [(order[0], order[1]), (order[2], order[3])]},
        layer_graphs={comp: planned},
        layer_moe={}, layer_chunks={}, layer_resident={}, layer_swapped=frozenset(),
        layer_host_held={}, topology={}, cache_path=str(cdir), nbx_path=str(cdir),
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    monkeypatch.setattr(strat, "_nbx_path", lambda _n: str(cdir))
    monkeypatch.setattr(strat, "_ensure_flow_reads", lambda *a: None)
    assert strat.install_for_executor(comp, base)
    pieces = strat._installed_pieces[comp]
    assert all(p._dtype_engine.precision_contract()[0] is False for p in pieces)

    # Simulate a resident piece holding a compiled sequence and loaded weights
    dropped = []
    pieces[0]._weights_loaded = True
    pieces[0]._compiled_seq = SimpleNamespace(drop_slots=lambda weights=False: dropped.append(weights))

    # End short measurement and reload
    cal._ACTIVE = None
    rec = cal.CalibrationRecord.build(
        "demo_model", comp, base._dag, {u: 1.0 for u in g["ops"]},
        stimulus={}, passes=2, reference="conservative", short=True,
    )
    for b in ("pytorch", "triton"):
        rec.save(cal.store_path("demo_model", comp, b))

    plan = SimpleNamespace(layer_stream_graph={comp: planned}, operation_split={}, components={})
    tiling_calls: List[str] = []
    rt = SimpleNamespace(
        executors={comp: base}, plan=plan, mode="compiled", family="diffusion", pkg=pkg,
        refresh_component_tiling=lambda c: tiling_calls.append(c),
        replan=Replan(None, None, lambda *a: plan) if armed else None,
    )
    reload_component_contract(rt, comp, normalize_for_container)
    warm = make_ex()._dtype_engine.precision_contract()
    assert warm[0] is True
    assert base._dtype_engine.precision_contract() == warm
    assert all(p._dtype_engine.precision_contract() == warm for p in pieces)
    assert pieces[0]._weights_loaded is True
    assert pieces[0]._compiled_seq is None and dropped == [True]
    assert tiling_calls == [comp]

    # Safety net: enroll census and reload back to conservative
    assert cal.enroll(str(cdir), comp, base.source_graph())
    reload_component_contract(rt, comp, normalize_for_container)
    assert base._dtype_engine.precision_contract()[0] is False
    assert all(p._dtype_engine.precision_contract()[0] is False for p in pieces)
    assert tiling_calls == [comp, comp]


@pytest.mark.parametrize("armed", [True, False])
def test_streamed_pieces_follow_contract_triton(tmp_path: Path, monkeypatch, armed: bool):
    """Triton LayerStreamingStrategy pieces follow contract reloads and drop cached _triton_seq / restore fp32 constants."""
    from neurobrix import branch_door
    from neurobrix.core.optim.passes.normalize import graph_fingerprint
    from neurobrix.core.runtime.replan import Replan, reload_component_contract
    from neurobrix.triton.core.optim.passes.normalize import normalize_for_container
    from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy

    branch_door.choose("triton")
    comp, cdir, g, pkg, make_ex = _setup_streamed_fixture(tmp_path, monkeypatch, "triton")
    assert cal.enroll(str(cdir), comp, g)
    planned = graph_fingerprint(normalize_for_container(g, "triton", "diffusion", pkg, comp, "float16"))
    base = make_ex()
    order = list(g["ops"])
    ctx = SimpleNamespace(
        component_executors={comp: base},
        layer_segments={comp: [(order[0], order[1]), (order[2], order[3])]},
        layer_graphs={comp: planned},
        layer_moe={}, layer_chunks={}, layer_resident={}, layer_swapped=frozenset(),
        layer_host_held={}, topology={}, cache_path=str(cdir), nbx_path=str(cdir),
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    monkeypatch.setattr(strat, "_nbx_path", lambda _n: str(cdir))
    monkeypatch.setattr(strat, "_ensure_flow_reads", lambda *a: None)
    assert strat.install_for_executor(comp, base)
    pieces = strat._installed_pieces[comp]
    assert all(p.precision_contract("float16", at_compile=True)[0] is False for p in pieces)

    # Simulate a resident piece on GPU with a compiled _triton_seq and a promoted fp32 constant
    orig_w = object()
    promoted_w = object()
    pieces[0]._weights_loaded = True
    pieces[0]._weights["b0.weight"] = promoted_w
    pieces[0]._fp32_pre_bind = {"b0.weight": orig_w}
    pieces[0]._fp32_constants_bound = True
    pieces[0]._fp32_bound_names = {"b0.weight"}
    pieces[0]._triton_seq = SimpleNamespace(slot_store=None)
    dropped_seq: List[str] = []
    monkeypatch.setattr(pieces[0], "_drop_triton_sequence", lambda: (dropped_seq.append("dropped"), setattr(pieces[0], "_triton_seq", None)))

    # End short measurement and reload
    cal._ACTIVE = None
    rec = cal.CalibrationRecord.build(
        "demo_model", comp, base._dag, {u: 1.0 for u in g["ops"]},
        stimulus={}, passes=2, reference="conservative", short=True,
    )
    rec.save(cal.store_path("demo_model", comp, "triton"))

    plan = SimpleNamespace(layer_stream_graph={comp: planned}, operation_split={}, components={})
    tiling_calls: List[str] = []
    rt = SimpleNamespace(
        executors={comp: base}, plan=plan, mode="triton", family="diffusion", pkg=pkg,
        refresh_component_tiling=lambda c: tiling_calls.append(c),
        replan=Replan(None, None, lambda *a: plan) if armed else None,
    )
    reload_component_contract(rt, comp, normalize_for_container)
    warm = make_ex().precision_contract("float16", at_compile=True)
    assert warm[0] is True
    assert base.precision_contract("float16", at_compile=True) == warm
    assert all(p.precision_contract("float16", at_compile=True) == warm for p in pieces)
    assert pieces[0]._weights_loaded is True
    assert pieces[0]._triton_seq is None and dropped_seq == ["dropped"]
    assert pieces[0]._weights["b0.weight"] is orig_w
    assert pieces[0]._fp32_constants_bound is False
    assert tiling_calls == [comp]

    # Safety net: enroll census and reload back to conservative
    pieces[0]._triton_seq = SimpleNamespace(slot_store=None)
    assert cal.enroll(str(cdir), comp, base.source_graph())
    reload_component_contract(rt, comp, normalize_for_container)
    assert base.precision_contract("float16", at_compile=True)[0] is False
    assert all(p.precision_contract("float16", at_compile=True)[0] is False for p in pieces)
    assert pieces[0]._triton_seq is None and len(dropped_seq) == 2


@pytest.mark.parametrize("trigger", ["layer_stream_graph", "operation_split"])
def test_reload_component_contract_replan_unloads_pieces_before_solve(tmp_path: Path, monkeypatch, trigger: str):
    """When planned graph or operation_split requires a replan, old streamed pieces are unloaded
    BEFORE replan.solve() runs, cache is retired, and the new plan is taken for the component."""
    from neurobrix import branch_door
    from neurobrix.core.runtime.replan import Replan, reload_component_contract
    from neurobrix.triton.core.runtime import executor as runtime
    from neurobrix.triton.core.optim.passes.normalize import normalize_for_container
    from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy

    from neurobrix.core.optim.passes.normalize import graph_fingerprint
    branch_door.choose("triton")
    comp, cdir, g, pkg, make_ex = _setup_streamed_fixture(tmp_path, monkeypatch, "triton")
    planned = graph_fingerprint(normalize_for_container(g, "triton", "diffusion", pkg, comp, "float16"))
    base = make_ex()
    order = list(g["ops"])
    ctx = SimpleNamespace(
        component_executors={comp: base},
        layer_segments={comp: [(order[0], order[1]), (order[2], order[3])]},
        layer_graphs={comp: planned},
        layer_moe={}, layer_chunks={}, layer_resident={}, layer_swapped=frozenset(),
        layer_host_held={}, topology={}, cache_path=str(cdir), nbx_path=str(cdir),
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    monkeypatch.setattr(strat, "_nbx_path", lambda _n: str(cdir))
    monkeypatch.setattr(strat, "_ensure_flow_reads", lambda *a: None)
    assert strat.install_for_executor(comp, base)
    pieces = strat._installed_pieces[comp]

    # Mark resident piece loaded while base stays weightless (_weights_loaded == False)
    pieces[0]._weights_loaded = True
    assert base._weights_loaded is False

    events: List[Any] = []
    new_plan = SimpleNamespace(
        strategy="single_gpu", loading_mode="standard", kv_cache_plan=None,
        layer_stream_graph={}, operation_split={}, components={},
    )

    def fake_solve():
        events.append(("solve", pieces[0]._weights_loaded))
        return new_plan

    old_plan = SimpleNamespace(
        strategy="layer_streaming", loading_mode="standard", kv_cache_plan=None,
        layer_stream_graph={comp: "stale_fingerprint"} if trigger == "layer_stream_graph" else {},
        operation_split={comp: {"op": 1}} if trigger == "operation_split" else {},
        components={},
    )
    reloaded_in_place = []
    monkeypatch.setattr(base, "reload_from_source_graph", lambda: reloaded_in_place.append(True))

    rt = runtime.RuntimeExecutor.__new__(runtime.RuntimeExecutor)
    vars(rt).update(
        executors={comp: base}, plan=old_plan, mode="triton", family="diffusion", pkg=pkg, strategy=strat,
        _persistent_mode=False, _flow_ctx=None, replan=Replan(None, None, fake_solve),
        _get_primary_device=lambda: "cuda:0", _unload_component_weights=lambda _c: None,
        _take_plan=lambda p, changed, _persistent: events.append(("taken", p is new_plan, changed)),
        refresh_component_tiling=lambda c: events.append(("refresh_tiling", c)),
    )
    monkeypatch.setattr(runtime, "_release_device_memory", lambda *_a, **_k: None)
    monkeypatch.setattr(runtime, "live_on_cards", lambda _devices: {})
    reload_component_contract(
        rt, comp, normalize_for_container,
        retire_cache_fn=lambda c: events.append(("retire", c)),
    )
    assert events == [
        ("retire", comp),
        ("solve", False),
        ("taken", True, [comp]),
    ], f"Expected pieces unloaded before solve and new plan taken, got {events}"
    assert reloaded_in_place == []


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_pieces_keep_their_own_graph(tmp_path: Path, monkeypatch, branch: str):
    """Repeated reload_from_source_graph() on a streamed base keeps every piece's own slice graph
    and preserves base.run (QA #4002 follow-up)."""
    if branch == "pytorch":
        pytest.importorskip("torch")
    import importlib
    from neurobrix import branch_door
    from neurobrix.core.optim.passes.normalize import graph_fingerprint

    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    mode = "compiled" if branch == "pytorch" else "triton"
    norm_mod = importlib.import_module(f"neurobrix.{branch}.core.optim.passes.normalize")
    ls_mod = importlib.import_module(f"neurobrix.{branch}.strategies.layer_streaming")

    comp, cdir, g, pkg, make_ex = _setup_streamed_fixture(tmp_path, monkeypatch, mode)
    base = make_ex()
    order = list(g["ops"])
    planned = graph_fingerprint(norm_mod.normalize_for_container(g, mode, "diffusion", pkg, comp, "float16"))
    ctx = SimpleNamespace(
        component_executors={comp: base},
        layer_segments={comp: [(order[0], order[1]), (order[2], order[3])]},
        layer_graphs={comp: planned},
        layer_moe={},
        layer_chunks={},
        layer_resident={},
        layer_swapped=frozenset(),
        layer_host_held={},
        topology={},
        cache_path=str(cdir),
        nbx_path=str(cdir),
    )
    strat = ls_mod.LayerStreamingStrategy(ctx, "layer_streaming")
    monkeypatch.setattr(strat, "_nbx_path", lambda _n: str(cdir))
    monkeypatch.setattr(strat, "_ensure_flow_reads", lambda *a: None)
    assert strat.install_for_executor(comp, base) is True
    pieces = strat._installed_pieces[comp]
    before = [
        (list(piece._dag["ops"]), piece._dag["input_tensor_ids"], piece._dag["output_tensor_ids"], piece._component_name)
        for piece in pieces
    ]
    run_fn = base.run
    for _ in range(3):
        base.reload_from_source_graph()
    after = [
        (list(piece._dag["ops"]), piece._dag["input_tensor_ids"], piece._dag["output_tensor_ids"], piece._component_name)
        for piece in pieces
    ]
    assert before == after
    assert [len(b[0]) for b in before] == [2, 2]
    assert base.run is run_fn


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_chunked_drops_passes(branch: str):
    """ChunkedPiece.reload_from_source_graph() unloads its passes, drops _passes/_plan, and reloads _holder
    (QA #4002 follow-up)."""
    if branch == "pytorch":
        pytest.importorskip("torch")
    import importlib

    chunked_cls = importlib.import_module(f"neurobrix.{branch}.strategies.chunked_piece").ChunkedPiece
    piece = chunked_cls.__new__(chunked_cls)
    calls = []
    piece._passes = [SimpleNamespace(unload_weights=lambda: calls.append("pass"))]
    piece._plan = object()
    piece._holder = SimpleNamespace(reload_from_source_graph=lambda: calls.append("holder"))
    piece.reload_from_source_graph()
    assert calls == ["pass", "holder"]
    assert piece._passes is None
    assert piece._plan is None
