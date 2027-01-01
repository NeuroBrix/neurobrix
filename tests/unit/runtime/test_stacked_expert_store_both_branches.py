"""The expert store serves a routed layer whose experts are slices of two stacked slabs, on both branches, with the
output of the same graph run without a store (zero3), and the host holds each slab once.

What these tests would do if the code were wrong: the halves swapped, a slab left in its stored (in x out) layout, a
slot handed to the wrong expert or the whole slab promoted changes the output or the bytes copied; experts cut before
the pinning would be pinned beside their slab. No card: the PyTorch store runs on the CPU device, the Triton one in a
child on host memory."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.expert_residency import routed_layers, stacked_layers
from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe
from tests.unit.runtime.test_moe_grouped_mm_581_and_gelu import (
    _MOE_TOKENS, _make_choice_score_581_dag, _make_gemma_plain_router_581_dag)

E, K, H, F = 6, 2, 16, 12
W_IN, W_OUT = "block.1.ffn.expert.ffn_gate_up", "block.1.ffn.expert.down"
INPUTS = ("hidden_in", "router_logits")
LAYOUTS = [(1, 1), (0, 0), (0, 1), (1, 0)]


def _dag(choice: bool, tokens: int, act: str = "silu", *, in_axis=1, out_in_axis=1, gate_offset=0, dtype="float32"):
    """The fused graph of one routed layer, its slabs declared in the layout asked for."""
    op, approx = ("aten::silu", None) if act == "silu" else ("aten::gelu", "tanh")
    make = _make_choice_score_581_dag if choice else _make_gemma_plain_router_581_dag
    dag = make(T=tokens, E=E, K=K, H=H, F_dim=F, act_op=op, act_approximate=approx, dtype=dtype)
    detect_and_fuse_moe(dag, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS)
    fused = next(o for o in dag["ops"].values() if o["op_type"] == "custom::moe_fused")
    fused["attributes"]["stacked_experts"].update(
        input_linear_in_axis=in_axis, output_linear_in_axis=out_in_axis, gate_offset=gate_offset)
    dag["tensors"][f"param::{W_IN}"]["shape"] = [E, 2 * F, H] if in_axis else [E, H, 2 * F]
    dag["tensors"][f"param::{W_OUT}"]["shape"] = [E, H, F] if out_in_axis else [E, F, H]
    for tid, meta in dag["tensors"].items():                    # a container's graph names the weight of each parameter
        if tid.startswith("param::"):
            meta.setdefault("weight_name", tid.split("::", 1)[1])
    dag["input_tensor_ids"] = list(INPUTS)
    text = json.dumps(dag)
    for tid in INPUTS:      # a container names its inputs `input::`: a replayed step rewrites those slots and no other
        text = text.replace(json.dumps(tid), json.dumps(f"input::{tid}"))
    return json.loads(text)


def _arrays(in_axis, out_in_axis, dtype=np.float32):
    rng = np.random.default_rng(4053)
    shape_in = (E, 2 * F, H) if in_axis else (E, H, 2 * F)
    shape_out = (E, H, F) if out_in_axis else (E, F, H)
    return {W_IN: (rng.standard_normal(shape_in) * 0.2).astype(dtype),
            W_OUT: (rng.standard_normal(shape_out) * 0.2).astype(dtype),
            "block.1.ffn.router.per_expert_scale": np.linspace(0.3, 2.5, E).astype(dtype),
            "block.1.ffn.router.e_score_correction_bias": np.linspace(-0.2, 0.2, E).astype(dtype)}


def _row_major(arrays, in_axis, out_in_axis):
    """The same experts, each matrix stored output x input: what the store serves."""
    turned = {W_IN: not in_axis, W_OUT: not out_in_axis}
    return {n: np.ascontiguousarray(a.transpose(0, 2, 1)) if turned.get(n) else a for n, a in arrays.items()}


def test_a_stacked_layer_is_routed_like_any_other_and_names_its_slabs():
    dag = _dag(False, 3, in_axis=0, out_in_axis=1, gate_offset=F)
    (key, (g, u, d)), = routed_layers(dag).items()
    assert key == g[0] and len(g) == len(u) == len(d) == E
    slabs = stacked_layers(dag)[key]
    assert (slabs.w_in, slabs.w_out, slabs.transposed) == (W_IN, W_OUT, (W_IN,))
    assert {dag["tensors"][t]["weight_name"] for t in g + u + d} == set(slabs.slices(H))


@pytest.mark.parametrize("gate_offset", [0, F])
def test_two_ops_that_read_one_slab_agree_on_its_layout_or_are_refused_by_name(gate_offset):
    dag = _dag(False, 3)
    uid = next(u for u, o in dag["ops"].items() if o["op_type"] == "custom::moe_fused")
    again = json.loads(json.dumps(dag["ops"][uid]))
    again["attributes"]["stacked_experts"]["gate_offset"] = gate_offset
    dag["ops"]["again"] = again
    dag["execution_order"].append("again")
    if gate_offset == 0:
        assert len(stacked_layers(dag)) == 1
        return
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: fused MoE op again reads the slabs of .* another layout"):
        stacked_layers(dag)


# ------------------------------------------------------------------------------------------------ PyTorch

def _torch_executor(dag, arrays, compute="float32", stored=None):
    torch = pytest.importorskip("torch")
    weights = {n: torch.from_numpy(a.copy()).to(getattr(torch, stored or compute)) for n, a in arrays.items()
               if f"param::{n}" in dag["tensors"]}
    return SimpleNamespace(_dag=dag, _weights=weights, _placement_torch_dtype=lambda: getattr(torch, compute))


def _torch_sequence(ex, compute="float32"):
    import torch
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    seq = CompiledSequence(ex._dag, torch.device("cpu"), getattr(torch, compute), amp_enabled=False)
    seq.compile()
    return seq


def _torch_run(seq, ex, tokens, seed):
    import torch
    from neurobrix.core.runtime.graph_weight_map import graph_weight_map
    gen = torch.Generator().manual_seed(seed)
    seq.bind_weights(graph_weight_map(ex._weights, ex._dag["tensors"], None)[0])
    seq.bind_inputs({"input::hidden_in": torch.randn(tokens, H, generator=gen), "input::router_logits": torch.randn(tokens, E, generator=gen)})
    seq.run()
    return seq.gather_outputs()["final_out"].clone()


def _torch_store(ex, seq, n_slots, host_tokens=0, monkeypatch=None):
    """The strategy's own state over the CPU device: only the dense block's trip to a card is left out."""
    import torch
    from neurobrix.pytorch.strategies import expert_store as es
    from neurobrix.pytorch.strategies.zero3 import Zero3Strategy
    z = Zero3Strategy.__new__(Zero3Strategy)
    slot = 3 * F * H * getattr(torch, "float32" if ex._placement_torch_dtype() is torch.float32 else "float16").itemsize
    z.context = SimpleNamespace(allocations={"m": {"strategy": "expert_store", "resident_weight_mb": 1.0,
                                                   "expert_cache_mb": n_slots * slot / (1 << 20),
                                                   "expert_decode_on_host": bool(host_tokens)}})
    z.exec_device, z._ratchet = "cpu", {}
    for name in ("_prefetch_block", "_wait_for_block", "_install_block_on_arena"):
        monkeypatch.setattr(z, name, lambda *a: None, raising=False)
    monkeypatch.setattr(es, "expert_host_compute_max_tokens", lambda: host_tokens)
    es.pin_with_stacked_experts(ex, lambda: None)
    state = es.build_expert_store_state(z, "m", ex, seq, False, seq.get_op_blocks(), 0, 0, None)
    return state


@pytest.mark.parametrize("in_axis,out_in_axis", LAYOUTS)
@pytest.mark.parametrize("gate_offset", [0, F])
@pytest.mark.parametrize("choice,act", [(False, "gelu_tanh"), (True, "silu"), (False, "silu")])
@pytest.mark.parametrize("n_slots,host_tokens", [(K, 0), (E, 0), (K + 1, 1)])
def test_pytorch_a_stacked_store_computes_what_zero3_computes(
        monkeypatch, in_axis, out_in_axis, gate_offset, choice, act, n_slots, host_tokens):
    torch = pytest.importorskip("torch")
    arrays = _arrays(in_axis, out_in_axis)
    for tokens in (7, 1):                                       # a prefill, a decode token
        dag = _dag(choice, tokens, act, in_axis=in_axis, out_in_axis=out_in_axis, gate_offset=gate_offset)
        plain = _torch_executor(dag, arrays)
        reference = _torch_sequence(plain)
        # A BLAS rounds a transposed operand its own way: the strict reference multiplies the store's own matrices.
        turned = _torch_executor(_dag(choice, tokens, act, gate_offset=gate_offset), _row_major(arrays, in_axis, out_in_axis))
        strict = _torch_sequence(turned)
        ex = _torch_executor(dag, arrays)
        seq = _torch_sequence(ex)
        state = _torch_store(ex, seq, n_slots, host_tokens, monkeypatch)
        store = state["expert_store"]
        assert seq._expert_store is store
        dense = state["blocks"][-1]["weight_tensor_ids"]
        assert not {f"param::{W_IN}", f"param::{W_OUT}"} & set(dense) and not any("::stacked::" in t for t in dense)
        for seed in range(4):
            served = _torch_run(seq, ex, tokens, seed)
            assert torch.equal(served, _torch_run(strict, turned, tokens, seed)), seed
            torch.testing.assert_close(served, _torch_run(reference, plain, tokens, seed), rtol=0, atol=1e-6)
        r = store.residency
        assert store.bytes_in == r.misses * store.slot_bytes, "only the missed experts are copied"
        if host_tokens and tokens == 1:
            assert store.cpu_experts > 0
        if n_slots == E and tokens > 1:
            assert r.hits > 0 and r.misses == 0, "every expert was laid in its slot at the store's start"


@pytest.mark.parametrize("in_axis,out_in_axis", LAYOUTS)
def test_pytorch_the_slab_is_pinned_once_and_its_experts_are_views_of_it(in_axis, out_in_axis):
    pytest.importorskip("torch")
    from neurobrix.pytorch.strategies.expert_store import pin_with_stacked_experts
    dag = _dag(False, 3, in_axis=in_axis, out_in_axis=out_in_axis)
    ex = _torch_executor(dag, _arrays(in_axis, out_in_axis))
    names, pinned = set(ex._weights), []

    def pin():
        pinned.append(set(ex._weights))
        for n in ex._weights:                                   # as `PinnedHostBlock.in_one_block`: every entry copied
            ex._weights[n] = ex._weights[n].clone()
    for _ in range(2):                                          # an install, then the next request's
        pin_with_stacked_experts(ex, pin)
        assert pinned[-1] == names, "an expert's slice was handed to the pinning beside its slab"
        slabs, = stacked_layers(dag).values()
        assert tuple(ex._weights[W_IN].shape) == (E, 2 * F, H) and tuple(ex._weights[W_OUT].shape) == (E, H, F)
        for name, (slab, first, shape) in slabs.slices(H).items():
            view, whole = ex._weights[name], ex._weights[slab]
            assert view.untyped_storage().data_ptr() == whole.untyped_storage().data_ptr()
            assert tuple(view.shape) == shape and view.is_contiguous()
            assert view.data_ptr() == whole.data_ptr() + first * whole.element_size()
    stored = _arrays(in_axis, out_in_axis)[W_IN]
    assert np.array_equal(ex._weights[W_IN].numpy(), stored if in_axis else stored.transpose(0, 2, 1))


@pytest.mark.parametrize("in_axis,out_in_axis", LAYOUTS)
def test_pytorch_a_slab_read_again_from_its_container_is_laid_out_again(in_axis, out_in_axis):
    """An eviction clears the weights and the loader reads the slabs as stored: the next cut starts from that layout."""
    pytest.importorskip("torch")
    from neurobrix.pytorch.strategies.expert_store import pin_with_stacked_experts
    arrays = _arrays(in_axis, out_in_axis)
    ex = _torch_executor(_dag(False, 3, in_axis=in_axis, out_in_axis=out_in_axis), arrays)
    for _ in range(2):
        pin_with_stacked_experts(ex, lambda: None)
        for name, want in _row_major(arrays, in_axis, out_in_axis).items():
            if name in (W_IN, W_OUT):
                assert np.array_equal(ex._weights[name].numpy(), want), name
        ex._weights.clear()
        ex._weights.update(_torch_executor(ex._dag, arrays)._weights)


def test_pytorch_a_slab_of_another_geometry_is_refused_by_name():
    pytest.importorskip("torch")
    from neurobrix.pytorch.strategies.expert_store import pin_with_stacked_experts
    arrays = _arrays(1, 1)
    arrays[W_OUT] = arrays[W_OUT][:, :, :-1]
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: the stacked slabs"):
        pin_with_stacked_experts(_torch_executor(_dag(False, 3), arrays), lambda: None)


def test_pytorch_a_bf16_expert_is_held_in_fp16_at_the_copy(monkeypatch):
    """On an fp16 plan an expert read from the files in bf16 fills an fp16 slot with the loader's own conversion."""
    torch = pytest.importorskip("torch")
    dag = _dag(False, 5, dtype="float16")
    ex = _torch_executor(dag, _arrays(1, 1), compute="float16", stored="bfloat16")
    seq = _torch_sequence(ex, "float16")
    store = _torch_store(ex, seq, E, 0, monkeypatch)["expert_store"]
    (key, _), = routed_layers(dag).items()
    slabs = stacked_layers(dag)[key]
    on_card, _ev = store.acquire(key, list(range(E)), lambda e: pytest.fail("every expert was already in its slot"))
    for e, triple in on_card.items():
        for t, name in zip(triple, slabs.expert_names(e)):
            assert ex._weights[name].dtype == torch.bfloat16
            assert t.dtype == torch.float16 and torch.equal(t, ex._weights[name].to(torch.float16))
    store._stream = object()                                    # a card's copy converts in the slot itself
    src = tuple(ex._weights[n] for n in slabs.expert_names(0))
    dst = tuple(torch.zeros(t.shape, dtype=torch.float16) for t in src)
    store._copy(key, 0, dst, src)
    assert all(torch.equal(d, s.to(torch.float16)) for d, s in zip(dst, src))


@pytest.mark.parametrize("in_axis,out_in_axis", LAYOUTS)
def test_pytorch_the_sequential_dispatcher_reads_the_experts_the_install_cut(in_axis, out_in_axis):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph_executor_torch import _bind_expert_weights
    from neurobrix.pytorch.strategies.expert_store import pin_with_stacked_experts
    dag = _dag(False, 3, in_axis=in_axis, out_in_axis=out_in_axis)
    attrs = next(o for o in dag["ops"].values() if o["op_type"] == "custom::moe_fused")["attributes"]
    ex = _torch_executor(dag, _arrays(in_axis, out_in_axis))
    ex._ctx = SimpleNamespace(tensors_metadata=dag["tensors"], weights=ex._weights)
    slab, cut = {}, {}
    _bind_expert_weights(ex, attrs, slab, None)
    pin_with_stacked_experts(ex, lambda: None)
    _bind_expert_weights(ex, attrs, cut, None)
    for ids in ("expert_gate_weight_ids", "expert_up_weight_ids", "expert_down_weight_ids"):
        assert all(torch.equal(slab[t], cut[t]) for t in attrs[ids])


# ------------------------------------------------------------------------------------------------- Triton

def test_triton_a_stacked_store_computes_what_zero3_computes():
    """Both Triton dispatchers, every layout, routing and slot count of `stacked_store_triton_child.py`."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join([os.path.join(root, "src"), root]))
    ran = subprocess.run([sys.executable, "-m", "tests.unit.runtime.stacked_store_triton_child"], cwd=root, env=env,
                         capture_output=True, text=True, timeout=600)
    assert ran.returncode == 0, ran.stderr[-3000:]
    assert "STORE == ZERO3: 144 cases" in ran.stdout and "BF16 HELD IN FP16" in ran.stdout, ran.stdout
    assert "LAID OUT AGAIN" in ran.stdout, ran.stdout
