"""Persisted OOM activation floor across process boundaries, zero3 on-card weight subtraction,
and Triton replay size-cache retirement on device OOM (card #3636).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from types import SimpleNamespace
import pytest

from neurobrix.core.memory import observed_demand as od
from neurobrix.core.runtime.replan import Replan


@dataclass
class _FakeMem:
    weight_bytes: int
    activation_bytes: int
    overhead_bytes: int = 0
    activation_estimate_bytes: int | None = None

    @property
    def weight_mb(self) -> float:
        return self.weight_bytes / od.MB

    @property
    def activation_mb(self) -> float:
        return self.activation_bytes / od.MB


def test_persisted_observed_demand_roundtrip_and_monotonic(tmp_path, monkeypatch):
    monkeypatch.setattr("neurobrix.core.dtype.calibration.STORE_ROOT", str(tmp_path))
    assert od.load_persisted("gemma-4-31B-it", "triton", "volta") == {}

    wrote = od.record_persisted("gemma-4-31B-it", "triton", "volta", "model.language_model", 4264.3)
    assert wrote == pytest.approx(4264.3)
    assert od.load_persisted("gemma-4-31B-it", "triton", "volta") == {"model.language_model": 4264.3}
    # Separate engine / arch stay isolated
    assert od.load_persisted("gemma-4-31B-it", "compiled", "volta") == {}
    assert od.load_persisted("gemma-4-31B-it", "triton", "ampere") == {}

    # Lower observation does not regress the recorded floor
    kept = od.record_persisted("gemma-4-31B-it", "triton", "volta", "model.language_model", 3000.0)
    assert kept == pytest.approx(4264.3)
    assert od.load_persisted("gemma-4-31B-it", "triton", "volta") == {"model.language_model": 4264.3}

    # Higher observation raises the floor
    raised = od.record_persisted("gemma-4-31B-it", "triton", "volta", "model.language_model", 4900.5)
    assert raised == pytest.approx(4900.5)
    assert od.load_persisted("gemma-4-31B-it", "triton", "volta") == {"model.language_model": 4900.5}


def test_a_v2_record_on_disk_is_ignored_and_replaced_by_the_v3_measure(tmp_path, monkeypatch):
    """A v2 floor counted in the experts other components held on the card: it prices nothing, and the next measure
    replaces it even when it is smaller."""
    monkeypatch.setattr("neurobrix.core.dtype.calibration.STORE_ROOT", str(tmp_path))
    model, engine, arch, comp = "gemma-4-31B-it", "triton", "volta", "model.language_model"
    od.record_persisted(model, engine, arch, comp, 24289.8)
    path = od.path(model, engine)
    with open(path, encoding="utf-8") as f:
        stored = json.load(f)
    assert stored[arch][comp]["method"] == "oom-component-activation-floor-v3"
    stored[arch][comp]["method"] = "oom-component-activation-floor-v2"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stored, f)

    assert od.load_persisted(model, engine, arch) == {}
    assert od.record_persisted(model, engine, arch, comp, 900.0) == pytest.approx(900.0)
    assert od.load_persisted(model, engine, arch) == {comp: 900.0}
    with open(path, encoding="utf-8") as f:
        assert json.load(f)[arch][comp]["method"] == "oom-component-activation-floor-v3"


def test_zero3_activation_floor_works_when_demand_below_full_weight_bytes():
    # Gemma 4 31B: 62,337 MB total weights, 1,780 MB estimated activations.
    # Under zero3, OOM demand_mb (29,193 MB) < weight_mb (62,337 MB), so raw float subtraction
    # would yield 0; the direct activation_mb floor raises activation_bytes to 4,264 MB.
    mem = {"model.language_model": _FakeMem(weight_bytes=62337 * od.MB, activation_bytes=1780 * od.MB)}
    merged = od.merge_observed({"model.language_model": 4264.0}, None)
    priced = od.priced_at_observed(merged, mem)
    assert priced["model.language_model"].activation_mb == pytest.approx(4264.0)
    assert priced["model.language_model"].activation_estimate_bytes == 1780 * od.MB
    # Whole-component legacy float entry still works unchanged
    whole = od.priced_at_observed({"model.language_model": 62337.0 + 5000.0}, mem)
    assert whole["model.language_model"].activation_mb == pytest.approx(5000.0)


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_replan_after_oom_persists_zero3_activation_floor_and_retires_replay_cache_before_held_raise(
    branch, tmp_path, monkeypatch
):
    if branch == "triton":
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor
        monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "replay_cache"))
        cache_file = tmp_path / "replay_cache" / "model.language_model.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text('{"abc": 123456}', encoding="utf-8")
    else:
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
        cache_file = None

    recorded = []
    rt = object.__new__(RuntimeExecutor)
    rt.plan = SimpleNamespace(
        strategy="lazy_sequential",
        components={"model.language_model": SimpleNamespace(strategy="zero3", resident_weight_mb=23160.0, expert_cache_mb=0.0)},
        component_memory={"model.language_model": _FakeMem(weight_bytes=62337 * od.MB, activation_bytes=1780 * od.MB, overhead_bytes=100 * od.MB)},
        operation_split={},
    )
    rt.strategy = SimpleNamespace(
        _ratchet={
            "model.language_model": {
                "resident_bytes": 23101 * od.MB,
                "window_bytes": 1828 * od.MB,
            }
        }
    )
    rt.executors = {
        "model.language_model": SimpleNamespace(
            graph_executor=SimpleNamespace(_op_uid_interceptors={"op1": object()})
        )
    }
    rt._completed = set()
    rt._replanned = set()
    rt._oom_strategies = set()
    rt._oom_observed = {}
    rt.replan = Replan(
        is_device_oom=lambda e: True,
        record_growth=lambda: 372.0,
        solve=lambda **k: None,
        record_observed=lambda comp, act_mb, split=False: recorded.append((comp, act_mb)) or act_mb,
    )

    with pytest.raises(RuntimeError, match="the next run plans with the record"):
        rt._replan_after_oom("model.language_model", "GPU malloc failed", demand_mb=29193.0)

    # 29193 - (23101 + 1828) - 100 = 4164 MB persisted BEFORE the held-state raise
    assert len(recorded) == 1
    assert recorded[0][0] == "model.language_model"
    assert recorded[0][1] == pytest.approx(4164.0)
    assert rt._oom_observed["model.language_model"] == {"activation_mb": pytest.approx(4164.0)}
    if cache_file is not None:
        assert not cache_file.exists()


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_prism_solve_smart_loads_persisted_observed_demand(branch, tmp_path, monkeypatch):
    monkeypatch.setattr("neurobrix.core.dtype.calibration.STORE_ROOT", str(tmp_path))
    engine = "triton" if branch == "triton" else "compiled"
    od.record_persisted("gemma-4-31B-it", engine, "volta", "model.language_model", 4164.0)

    if branch == "triton":
        from neurobrix.triton.prism.solver import PrismSolver
    else:
        from neurobrix.pytorch.prism.solver import PrismSolver

    seen = []
    solver = PrismSolver()
    monkeypatch.setattr(
        PrismSolver,
        "solve",
        lambda self, *a, **k: seen.append(dict(self._oom_observed)) or SimpleNamespace(execution_door=None),
    )
    container = SimpleNamespace(cache_path=tmp_path / "gemma-4-31B-it")
    profile = SimpleNamespace(devices=[SimpleNamespace(architecture="volta")])
    solver.solve_smart(container, profile, mode=engine, replan=False)

    assert len(seen) == 1
    assert seen[0] == {"model.language_model": {"activation_mb": 4164.0}}
    assert solver._oom_observed == {}
