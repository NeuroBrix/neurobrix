"""QA #4015 follow-ups:
1. GraphExecutor tracks the identity of the RangeCensus it enrolled so:
   - a second precision_contract() resolution during the same measurement does NOT lose ownership,
     and set_moe_config() still discards the unfused census enrolled by this load;
   - a later RangeCensus enrolled by the flow (after the first measurement ended) is a different
     object and is preserved across reload_from_source_graph() + set_moe_config().
2. PyTorch RuntimeExecutor's _drop_wrapper_interceptors and _release_executor_recurrent_states
   raise RuntimeError (ZERO FALLBACK) instead of silently skipping when an executor holds op_uid
   interceptors for an owner but lacks drop_op_uid_interceptors.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict

import pytest

from neurobrix.core.dtype import calibration as _cal
from neurobrix.core.runtime.graph_executor import GraphExecutor


def _minimal_dag(component_name: str = "language_model") -> Dict[str, Any]:
    return {
        "component_name": component_name,
        "tensors": {
            "input::x": {"shape": [1, 4], "dtype": "float16"},
            "t::y": {"shape": [1, 4], "dtype": "float16", "is_output": True},
        },
        "ops": {
            "aten.neg::0": {
                "op_uid": "aten.neg::0",
                "op_type": "aten::neg",
                "input_tensor_ids": ["input::x"],
                "output_tensor_ids": ["t::y"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "input::x"}], "kwargs": {}},
            },
        },
        "execution_order": ["aten.neg::0"],
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["t::y"],
    }


def _make_stub_executor(component_name: str = "language_model", cache_path: str = "/fake/model.nbx") -> GraphExecutor:
    ex = GraphExecutor.__new__(GraphExecutor)
    dag = _minimal_dag(component_name)
    ex._dag = dag
    ex._source_dag = dag
    ex._component_name = component_name
    ex._cache_path = cache_path
    ex._contract_from = None
    ex._plan_fp32_pins = frozenset()
    ex._enrolled_measurement = None
    ex._dtype_engine = None
    ex._plan_aliased_ops = lambda: None
    ex._drop_compiled_sequences_and_caches = lambda **kw: None
    return ex


def test_enrolled_measurement_survives_second_resolution_and_is_discarded_on_moe_fusion(monkeypatch):
    """Amendment A scenario 1: load enrolls census c1 -> second precision_contract() resolution ->
    _refresh_contract_after_moe_fusion() MUST still discard c1."""
    comp = "lm_4015_s1"
    cache_path = "/fake/s1.nbx"
    ex = _make_stub_executor(comp, cache_path)

    def fake_resolve(cp, cname, dag, *, compute_dtype, measure=False):
        if measure:
            _cal.enroll(cp, cname, dag)
        return False, frozenset(), frozenset()

    monkeypatch.setattr("neurobrix.core.runtime.precision_contract.resolve", fake_resolve)
    monkeypatch.setattr("neurobrix.core.runtime.precision_contract.is_short_record", lambda *a, **kw: False)

    try:
        # 1. First resolution enrolls c1.
        ex.precision_contract("float16", measure=True)
        c1 = _cal.current_census(comp, cache_path)
        assert c1 is not None
        assert ex._enrolled_measurement is c1

        # 2. Second resolution (e.g. streamed piece / pin_fp32_ops / Triton compile) sees c1 already active.
        ex.precision_contract("float16", measure=True)
        assert _cal.current_census(comp, cache_path) is c1
        assert ex._enrolled_measurement is c1

        # 3. Late MoE fusion refresh discards c1.
        ex._refresh_contract_after_moe_fusion()
        assert _cal.current_census(comp, cache_path) is None
        assert ex._enrolled_measurement is None
    finally:
        _cal.discard_component_measurement(cache_path, comp)


def test_flow_enrolled_measurement_is_preserved_after_reload_and_moe_fusion(monkeypatch):
    """Amendment A scenario 2 (QA #4015 point 1): load enrolls c1 -> measurement ends ->
    flow enrolls c2 -> reload_from_source_graph -> set_moe_config MUST preserve c2."""
    comp = "lm_4015_s2"
    cache_path = "/fake/s2.nbx"
    ex = _make_stub_executor(comp, cache_path)

    def fake_resolve(cp, cname, dag, *, compute_dtype, measure=False):
        if measure:
            _cal.enroll(cp, cname, dag)
        return False, frozenset(), frozenset()

    monkeypatch.setattr("neurobrix.core.runtime.precision_contract.resolve", fake_resolve)
    monkeypatch.setattr("neurobrix.core.runtime.precision_contract.is_short_record", lambda *a, **kw: False)

    try:
        # 1. Load enrolls c1.
        ex.precision_contract("float16", measure=True)
        c1 = _cal.current_census(comp, cache_path)
        assert c1 is not None
        assert ex._enrolled_measurement is c1

        # 2. Measurement ends.
        _cal.discard_component_measurement(cache_path, comp)
        assert _cal.current_census(comp, cache_path) is None

        # 3. Flow enrolls its own census c2.
        assert _cal.enroll(cache_path, comp, ex._dag)
        c2 = _cal.current_census(comp, cache_path)
        assert c2 is not None and c2 is not c1

        # 4. reload_from_source_graph resolves precision_contract again while c2 is active.
        ex.precision_contract("float16", measure=True)
        assert _cal.current_census(comp, cache_path) is c2

        # 5. set_moe_config -> _refresh_contract_after_moe_fusion MUST NOT discard c2!
        ex._refresh_contract_after_moe_fusion()
        assert _cal.current_census(comp, cache_path) is c2
        assert ex._enrolled_measurement is None
    finally:
        _cal.discard_component_measurement(cache_path, comp)


def test_pytorch_drop_uid_owner_raises_when_drop_op_uid_interceptors_missing():
    """QA #4015 point 2: PyTorch executor raises RuntimeError instead of silently skipping
    when drop_op_uid_interceptors is missing on an executor holding uids for an owner."""
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.executor import (
        _drop_wrapper_interceptors,
        _release_executor_recurrent_states,
    )

    class _Owner:
        def hook(self):
            return None

        def reset(self):
            pass

        def get_interceptors(self):
            return {"aten.conv::0": self.hook}

    owner = _Owner()

    # 1. Missing drop_op_uid_interceptors on wrapper drop -> RuntimeError.
    ex_no_drop = SimpleNamespace(_op_uid_interceptors={"aten.sdpa::0": owner.hook})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*drop_op_uid_interceptors"):
        _drop_wrapper_interceptors(ex_no_drop, ex_no_drop.__dict__, owner)

    # 2. Missing drop_op_uid_interceptors when uid is only on _compiled_seq -> RuntimeError.
    ex_cseq_no_drop = SimpleNamespace(
        _op_uid_interceptors={},
        _compiled_seq=SimpleNamespace(_op_uid_interceptors={"aten.sdpa::1": owner.hook}),
    )
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*drop_op_uid_interceptors"):
        _drop_wrapper_interceptors(ex_cseq_no_drop, ex_cseq_no_drop.__dict__, owner)

    # 3. Missing drop_op_uid_interceptors on recurrent state release -> RuntimeError.
    ex_rec_no_drop = SimpleNamespace(_recurrent_state=owner, _op_uid_interceptors={})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*drop_op_uid_interceptors"):
        _release_executor_recurrent_states(ex_rec_no_drop, ex_rec_no_drop.__dict__, set())

    # 4. When drop_op_uid_interceptors IS present, both paths call it with the exact uids.
    dropped_wrap = []
    ex_wrap_ok = SimpleNamespace(
        _op_uid_interceptors={"aten.sdpa::0": owner.hook},
        _compiled_seq=SimpleNamespace(_op_uid_interceptors={"aten.sdpa::1": owner.hook}),
        drop_op_uid_interceptors=lambda uids: dropped_wrap.extend(uids),
    )
    _drop_wrapper_interceptors(ex_wrap_ok, ex_wrap_ok.__dict__, owner)
    assert dropped_wrap == ["aten.sdpa::0", "aten.sdpa::1"]

    dropped_rec = []
    ex_rec_ok = SimpleNamespace(
        _recurrent_state=owner,
        _op_uid_interceptors={"aten.conv::1": owner.hook},
        drop_op_uid_interceptors=lambda uids: dropped_rec.extend(uids),
    )
    assert _release_executor_recurrent_states(ex_rec_ok, ex_rec_ok.__dict__, set()) is True
    assert dropped_rec == ["aten.conv::0", "aten.conv::1"]


def test_global_calibration_census_not_claimed_or_discarded_by_moe_refresh(monkeypatch):
    """QA #4019 point 1: under an active global calibration (_cal.calibrating() == True),
    precision_contract() must NOT claim ownership of the RangeCensus opened by resolve()
    in self._enrolled_measurement, so a subsequent _refresh_contract_after_moe_fusion()
    never discards the global calibration campaign's census."""
    from neurobrix.core.dtype import calibration as _cal

    comp = "test_comp_global_cal_4024"
    cache_path = "/fake/global_cal_4024.nbx"
    ex = _make_stub_executor(comp, cache_path)

    def fake_resolve(cp, cname, dag, *, compute_dtype, measure=False):
        # Mirror precision_contract.resolve during global calibration: open the
        # component's RangeCensus in the active global calibration session.
        _cal.active_census(cname, cp)
        return False, frozenset(), frozenset()

    monkeypatch.setattr("neurobrix.core.runtime.precision_contract.resolve", fake_resolve)
    monkeypatch.setattr("neurobrix.core.runtime.precision_contract.is_short_record", lambda *a, **kw: False)

    _cal.begin_calibration()
    try:
        assert _cal.calibrating() is True
        assert _cal.current_census(comp, cache_path) is None

        ex.precision_contract("float16", measure=True)

        global_census = _cal.current_census(comp, cache_path)
        assert global_census is not None
        assert ex._enrolled_measurement is None

        ex._refresh_contract_after_moe_fusion()
        assert _cal.current_census(comp, cache_path) is global_census
        assert ex._enrolled_measurement is None
    finally:
        _cal.end_calibration()
