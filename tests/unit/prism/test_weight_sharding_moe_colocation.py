"""Unit tests for #3546: MoE pair/triplet co-location in weight_sharding + B2/B3 Triton fixes."""
from __future__ import annotations

import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest


def _write_split_moe_index(tmp_path):
    wdir = tmp_path / "components" / "model.language_model"
    wdir.mkdir(parents=True)
    idx = {
        "tensors": {
            "block.3.ffn.expert.ffn_gate_up": {"shard": "shard_013.safetensors", "bytes": 400 * 1024 * 1024},
            "block.3.ffn.expert.down": {"shard": "shard_029.safetensors", "bytes": 200 * 1024 * 1024},
            "block.4.ffn.expert.7.gate.qweight": {"shard": "shard_013.safetensors", "bytes": 10 * 1024 * 1024},
            "block.4.ffn.expert.7.gate.scales": {"shard": "shard_029.safetensors", "bytes": 1 * 1024 * 1024},
            "block.4.ffn.expert.7.up.qweight": {"shard": "shard_013.safetensors", "bytes": 10 * 1024 * 1024},
            "block.4.ffn.expert.7.down.qweight": {"shard": "shard_029.safetensors", "bytes": 10 * 1024 * 1024},
            "block.0.attn.q_proj.weight": {"shard": "shard_013.safetensors", "bytes": 50 * 1024 * 1024},
        }
    }
    (wdir / "weights_index.json").write_text(json.dumps(idx), encoding="utf-8")
    return SimpleNamespace(path=tmp_path)


def test_triton_colocate_moe_weight_shards_and_b2_b3(tmp_path, monkeypatch):
    from neurobrix.triton.prism.fgp_sequential import colocate_moe_weight_shards
    from neurobrix.triton import moe as tr_moe
    import nbxtensor.device as nbx_dev
    import nbxtensor.memory as nbx_mem

    ctr = _write_split_moe_index(tmp_path)
    group = [SimpleNamespace(device_string="cuda:0"), SimpleNamespace(device_string="cuda:1")]
    loads = [470.0, 211.0]
    shard_map = {"shard_013.safetensors": "cuda:0", "shard_029.safetensors": "cuda:1"}

    out_map = colocate_moe_weight_shards(ctr, "model.language_model", shard_map, group, loads, 1.0)
    # B1 + R3a: stacked pair and quantized expert.7 triplet co-located on one card
    assert out_map["block.3.ffn.expert.ffn_gate_up"] == out_map["block.3.ffn.expert.down"]
    qkeys = [
        "block.4.ffn.expert.7.gate.qweight", "block.4.ffn.expert.7.gate.scales",
        "block.4.ffn.expert.7.up.qweight", "block.4.ffn.expert.7.down.qweight",
    ]
    assert len({out_map[k] for k in qkeys}) == 1
    assert abs(sum(loads) - 681.0) < 1e-3

    # R1: np.ndarray.device == "cpu" (str) never raises AttributeError
    assert tr_moe._gpu_dev_index(np.zeros((2, 4), dtype=np.float32)) is None

    # B3: choice_bias on cuda:1 aligned onto gate_scores's cuda:0 before choice_route_triton
    seen = {}
    monkeypatch.setattr(nbx_mem, "transfer_tensor", lambda t, idx: SimpleNamespace(device=SimpleNamespace(kind="cuda", index=idx)))
    monkeypatch.setattr(tr_moe, "choice_route_triton", lambda gs, **kw: (seen.update(cb_dev=kw["choice_bias"].device.index) or (None, None)))
    monkeypatch.setattr(tr_moe, "fused_moe", lambda *a, **kw: "OK")
    gs = SimpleNamespace(device=SimpleNamespace(kind="cuda", index=0))
    cb = SimpleNamespace(device=SimpleNamespace(kind="cuda", index=1))
    assert tr_moe.execute_moe_fused(gs, gs, [], [], [], 8, 128, choice_routing={"score_func": "sigmoid"}, choice_bias=cb, activation="silu") == "OK"
    assert seen["cb_dev"] == 0

    # B2 + R3b: run_moe_held_on_card syncs select + select_for_launch to card and restores op.device_idx (restore_dev)
    calls = []
    monkeypatch.setattr(nbx_dev, "select", lambda idx: calls.append(("select", idx)))
    monkeypatch.setattr(nbx_dev, "select_for_launch", lambda idx: calls.append(("launch", idx)))
    monkeypatch.setattr(tr_moe, "execute_moe_fused", lambda **kw: SimpleNamespace(device=SimpleNamespace(kind="cuda", index=1)))
    hs = SimpleNamespace(device=SimpleNamespace(kind="cuda", index=0))
    out_h = tr_moe.run_moe_held_on_card(
        ("cuda:1", ([], [], [])), hs, None, None, None, None,
        top_k=8, num_experts=128, norm_topk_prob=True, cache_key="k", expert_layer="l", choice_routing=None,
        restore_dev=2, activation="silu",
    )
    assert out_h.device.index == 0
    assert calls == [("select", 1), ("launch", 1), ("select", 2), ("launch", 2)]


def test_pytorch_colocate_moe_weight_shards(tmp_path):
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    from neurobrix.pytorch.prism.fgp_sequential import colocate_moe_weight_shards

    ctr = _write_split_moe_index(tmp_path)
    group = [SimpleNamespace(device_string="cuda:0"), SimpleNamespace(device_string="cuda:1")]
    loads = [470.0, 211.0]
    shard_map = {"shard_013.safetensors": "cuda:0", "shard_029.safetensors": "cuda:1"}

    out_map = colocate_moe_weight_shards(ctr, "model.language_model", shard_map, group, loads, 1.0)
    assert out_map["block.3.ffn.expert.ffn_gate_up"] == out_map["block.3.ffn.expert.down"]
    qkeys = [
        "block.4.ffn.expert.7.gate.qweight", "block.4.ffn.expert.7.gate.scales",
        "block.4.ffn.expert.7.up.qweight", "block.4.ffn.expert.7.down.qweight",
    ]
    assert len({out_map[k] for k in qkeys}) == 1
    assert abs(sum(loads) - 681.0) < 1e-3


def test_colocate_moe_weight_shards_reads_size_bytes_and_balances_48_blocks(tmp_path):
    """#3560: real nbx-weights-index uses size_bytes; 48 split MoE blocks must stay balanced across 2 GPUs."""
    from neurobrix.triton.prism.fgp_sequential import colocate_moe_weight_shards as tr_colocate

    wdir = tmp_path / "components" / "model.language_model"
    wdir.mkdir(parents=True)
    tensors = {}
    shard_map = {}
    gate_up_bytes = 768 * 1024 * 1024
    down_bytes = 384 * 1024 * 1024
    for b in range(48):
        s_gu = f"shard_{b // 2:03d}.safetensors"
        s_dn = f"shard_{24 + b // 4:03d}.safetensors"
        shard_map[s_gu] = "cuda:0" if b < 32 else "cuda:1"
        shard_map[s_dn] = "cuda:1" if b < 32 else "cuda:0"
        tensors[f"block.{b}.ffn.expert.ffn_gate_up"] = {"shard": s_gu, "size_bytes": gate_up_bytes}
        tensors[f"block.{b}.ffn.expert.down"] = {"shard": s_dn, "size_bytes": down_bytes}
    (wdir / "weights_index.json").write_text(json.dumps({"tensors": tensors}), encoding="utf-8")
    ctr = SimpleNamespace(path=tmp_path)

    init_0 = 32 * 768.0 + 16 * 384.0
    init_1 = 16 * 768.0 + 32 * 384.0
    group = [SimpleNamespace(device_string="cuda:0"), SimpleNamespace(device_string="cuda:1")]

    funcs = [tr_colocate]
    if importlib.util.find_spec("torch") is not None:
        from neurobrix.pytorch.prism.fgp_sequential import colocate_moe_weight_shards as pt_colocate
        funcs.append(pt_colocate)

    for fn in funcs:
        loads = [init_0, init_1]
        out_map = fn(ctr, "model.language_model", shard_map, group, loads, 1.0)
        for b in range(48):
            assert out_map[f"block.{b}.ffn.expert.ffn_gate_up"] == out_map[f"block.{b}.ffn.expert.down"]
        assert max(loads) <= 29000.0, f"Unbalanced loads after co-location: {loads}"
        assert abs(loads[0] - loads[1]) <= 1152.0 + 1e-3, f"Load skew exceeds 1 MoE block: {loads}"
        assert abs(sum(loads) - (init_0 + init_1)) < 1e-3
