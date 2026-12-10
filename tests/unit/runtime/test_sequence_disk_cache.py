"""Card-less tests for `neurobrix.core.runtime.sequence_cache` (Chantier F3)."""
from __future__ import annotations

from neurobrix.core.runtime.sequence_cache import (
    compute_dag_hash,
    compute_sequence_cache_key,
    load_cached_sequence,
    save_cached_sequence,
)


def test_sequence_cache_roundtrip_and_strict_invalidation(tmp_path):
    dag = {
        "tensors": {"x": {"shape": [1, 4], "dtype": "float16"}, "y": {"shape": [1, 4], "dtype": "float16", "is_output": True}},
        "ops": {"op0": {"op_type": "aten::silu", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"], "attributes": {}}},
        "execution_order": ["op0"],
        "output_tensor_ids": ["y"],
    }
    h1 = compute_dag_hash(dag)
    k1 = compute_sequence_cache_key(
        engine_kind="triton", component_name="comp", dag_hash=h1,
        precision_contract={"compute": "fp16"}, fusion_policy_version="v2",
        hardware_profile="volta", compute_dtype="float16", engine_version="0.2.0",
    )
    k2 = compute_sequence_cache_key(
        engine_kind="triton", component_name="comp", dag_hash=h1,
        precision_contract={"compute": "bf16"}, fusion_policy_version="v2",
        hardware_profile="volta", compute_dtype="float16", engine_version="0.2.0",
    )
    assert k1 != k2
    save_cached_sequence(k1, {"num_slots": 2}, cache_dir=tmp_path)
    assert load_cached_sequence(k1, cache_dir=tmp_path) == {"num_slots": 2}
    assert load_cached_sequence(k2, cache_dir=tmp_path) is None
    (tmp_path / f"{k1}.json").write_text("{corrupt", encoding="utf-8")
    assert load_cached_sequence(k1, cache_dir=tmp_path) is None
