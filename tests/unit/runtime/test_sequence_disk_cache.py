"""Unit tests for Chantier F3 sequence liveness disk cache and Triton hook."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.sequence_cache import (
    SequenceCacheError,
    compute_dag_hash,
    compute_sequence_cache_key,
    load_cached_sequence,
    save_cached_sequence,
    sequence_cache_dir,
)
from neurobrix.triton.sequence_cache_hook import compile_with_disk_cache


def test_sequence_cache_is_opt_in(tmp_path):
    assert sequence_cache_dir({}) is None
    assert sequence_cache_dir({"NEUROBRIX_HOME": str(tmp_path)}) is None
    assert sequence_cache_dir({"NBX_SEQUENCE_CACHE": "1", "NEUROBRIX_HOME": str(tmp_path)}) == tmp_path / "sequence_cache"


def test_cache_key_invalidates_across_engine_library_and_hardware():
    dag = {
        "execution_order": ["op1"],
        "output_tensor_ids": ["y"],
        "ops": {"op1": {"op_type": "aten::silu", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]}},
        "tensors": {"x": {"shape": [2, 2], "dtype": "float16"}, "y": {"shape": [2, 2], "dtype": "float16", "is_output": True}},
    }
    base = compute_sequence_cache_key(
        engine_kind="triton",
        component_name="transformer",
        dag_hash=compute_dag_hash(dag),
        precision_contract={"compute": "bf16"},
        fusion_policy_version="v2",
        hardware_profile="nvidia:sm_70:v100",
        compute_dtype="bfloat16",
        engine_version="0.7.11",
        library_version="0.1.17",
    )
    assert base != compute_sequence_cache_key(
        engine_kind="triton", component_name="transformer", dag_hash=compute_dag_hash(dag),
        precision_contract={"compute": "bf16"}, fusion_policy_version="v2",
        hardware_profile="nvidia:sm_70:v100", compute_dtype="bfloat16",
        engine_version="0.8.0", library_version="0.1.17",
    )
    assert base != compute_sequence_cache_key(
        engine_kind="triton", component_name="transformer", dag_hash=compute_dag_hash(dag),
        precision_contract={"compute": "bf16"}, fusion_policy_version="v2",
        hardware_profile="nvidia:sm_70:v100", compute_dtype="bfloat16",
        engine_version="0.7.11", library_version="0.2.0",
    )
    assert base != compute_sequence_cache_key(
        engine_kind="triton", component_name="transformer", dag_hash=compute_dag_hash(dag),
        precision_contract={"compute": "bf16"}, fusion_policy_version="v2",
        hardware_profile="nvidia:sm_89:l4", compute_dtype="bfloat16",
        engine_version="0.7.11", library_version="0.1.17",
    )


def test_cache_roundtrip_and_strict_error_on_corruption(tmp_path):
    key = "a" * 64
    payload = {"dead_at_op": {"0": [1, 2]}, "slot_last_use": {"1": 0, "2": 0}}
    dest = save_cached_sequence(key, payload, cache_dir=tmp_path)
    assert dest is not None and dest.is_file()
    assert load_cached_sequence(key, cache_dir=tmp_path) == payload

    dest.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(SequenceCacheError):
        load_cached_sequence(key, cache_dir=tmp_path)

    with pytest.raises(SequenceCacheError):
        save_cached_sequence("b" * 64, {"bad": object()}, cache_dir=tmp_path)


def test_cache_bounded_eviction(tmp_path):
    for i in range(3):
        save_cached_sequence(f"{i:064d}", {"idx": i}, cache_dir=tmp_path, max_entries=2)
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 2


def test_hook_roundtrip_and_refuses_malformed_entry_without_mutation(tmp_path, monkeypatch):
    monkeypatch.setenv("NBX_SEQUENCE_CACHE", "1")
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))

    seq = SimpleNamespace(
        dag={"component_name": "comp", "precision_contract": {}, "_fusion_plan": {"policy_version": "v1"}},
        vendor="nvidia",
        arch="sm_70",
        hardware_profile="v100",
        compute_dtype="float16",
        _tid_to_slot={"x": 0, "h": 1, "y": 2},
        _num_weights=0,
        _num_inputs=1,
        _consumed_input_tids=set(),
        _output_ids=["y"],
        _slot_last_use={},
    )
    ops_by_uid = {
        "op0": {"input_tensor_ids": ["x"], "output_tensor_ids": ["h"]},
        "op1": {"input_tensor_ids": ["h"], "output_tensor_ids": ["y"]},
    }
    exec_order = ["op0", "op1"]
    calls = []

    def fake_liveness():
        calls.append(1)
        seq._slot_last_use = {0: 0, 1: 1, 2: 1}
        return {1: [1]}

    first, first_last = compile_with_disk_cache(seq, ops_by_uid, exec_order, fake_liveness)
    assert first == {1: [1]}
    assert first_last == {0: 0, 1: 1, 2: 1}
    assert len(calls) == 1

    seq._slot_last_use = {}
    second, second_last = compile_with_disk_cache(seq, ops_by_uid, exec_order, fake_liveness)
    assert second == {1: [1]}
    assert second_last == {0: 0, 1: 1, 2: 1}
    assert len(calls) == 1  # served from disk cache

    # Malformed cache entry must raise SequenceCacheError without mutating ops_by_uid or exec_order
    cache_file = next((tmp_path / "sequence_cache").glob("*.json"))
    cache_file.write_text('{"schema": 2, "key": "' + cache_file.stem + '", "payload": {"dead_at_op": "bad"}}', encoding="utf-8")
    with pytest.raises(SequenceCacheError):
        compile_with_disk_cache(seq, ops_by_uid, exec_order, fake_liveness)
    assert list(ops_by_uid.keys()) == ["op0", "op1"]
    assert exec_order == ["op0", "op1"]
