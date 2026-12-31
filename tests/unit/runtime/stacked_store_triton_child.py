"""The Triton half of `test_stacked_expert_store_both_branches.py`, in a process of its own.

    python -m tests.unit.runtime.stacked_store_triton_child            no card: host memory stands in for the device's,
                                                                        a numpy evaluator for the fused kernels
    python -m tests.unit.runtime.stacked_store_triton_child --card     on a card, the library's own `fused_moe`

Every case runs one routed layer twice, its slabs promoted whole (zero3) and its experts served by the store, through
both Triton dispatchers, and compares the two outputs bit for bit."""
from __future__ import annotations

import ctypes
import itertools
import os
import sys
from types import SimpleNamespace

import neurobrix  # noqa: F401  the engine first: it puts its own tree's nbxtensor on the path
import nbxtensor as nt
import numpy as np
from nbxtensor import DType, Tensor

from neurobrix.core.runtime.expert_residency import stacked_layers
from tests.unit.runtime.stated_hardware import state_the_cards_rates
from tests.unit.runtime.test_stacked_expert_store_both_branches import (
    E, F, H, K, LAYOUTS, W_IN, W_OUT, _arrays, _dag, _row_major)

CARD = "--card" in sys.argv
COPIED = []            # bytes of each expert copy


def _without_a_card():
    """Host memory in place of the device allocator, and a numpy evaluator in place of the fused kernels."""
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    import neurobrix.triton.moe as moe
    keep = []

    def malloc(nbytes, *_a, **_k):
        keep.append(ctypes.create_string_buffer(max(int(nbytes), 1)))
        return ctypes.addressof(keep[-1])

    def memcpy(dst, src, nbytes, *_a, **_k):
        ctypes.memmove(dst, src, nbytes)

    def memcpy_async(dst, src, nbytes, *_a, **_k):
        COPIED.append(nbytes)
        ctypes.memmove(dst, src, nbytes)
    fakes = dict(alloc_device=malloc, memcpy=memcpy, memcpy_async=memcpy_async, create_stream=lambda *a, **k: 1,
                 create_event=lambda *a, **k: 1)
    for name in ("set_device", "ensure_launch_device", "free_device", "record_event", "stream_wait_event",
                 "destroy_event", "destroy_stream", "sync_device", "stream_synchronize"):
        fakes[name] = lambda *a, **k: None
    for name, fn in fakes.items():
        assert hasattr(DA, name), name
        setattr(DA, name, staticmethod(fn))
    moe.execute_moe_fused = _evaluate


def _read(t):
    """The values of tensor `t` (host memory, whatever device it says), through its strides."""
    np_type = {DType.float16: np.float16, DType.float32: np.float32, DType.int64: np.int64}[t.nbx_dtype]
    size = np.dtype(np_type).itemsize
    strides = [s * size for s in t._strides]
    span = sum((n - 1) * s for n, s in zip(t.shape, strides)) + size
    raw = (ctypes.c_char * span).from_address(t.data_ptr())
    return np.ndarray(tuple(t.shape), np_type, raw, strides=strides).copy()


def _evaluate(*, gate_scores, hidden_states, gate_weights, up_weights, down_weights, top_k, num_experts, activation,
              expert_store=None, expert_layer=None, weights_per_call=False, topk_indices=None, topk_weights=None,
              choice_routing=None, choice_bias=None, **_):
    """The fused op in numpy, asking the store what `nbxtensor.nn.functional.fused_moe` asks it for."""
    h = _read(hidden_states).astype(np.float64)
    if topk_indices is not None:                                # the graph routed (its softmax, top-k and scale)
        order, part = _read(topk_indices), _read(topk_weights).astype(np.float64)
    else:                                                       # the choice score: sigmoid, ranked with its bias
        scores = 1 / (1 + np.exp(-_read(gate_scores).astype(np.float64)))
        order = np.argsort(-(scores + _read(choice_bias)), axis=1, kind="stable")[:, :top_k]
        part = np.take_along_axis(scores, order, axis=1)
        part *= choice_routing["routed_scaling_factor"] / part.sum(axis=1, keepdims=True)
    given = (gate_weights, up_weights, down_weights)
    routed = sorted({int(e) for e in order.reshape(-1)})
    if expert_store is None:
        assert weights_per_call, "zero3 promotes a host slab for the call"
        experts = {e: [_read(ws[e]).astype(np.float64) for ws in given] for e in routed}
    else:
        assert gate_weights[0].nbx_dtype == DType.float16, "the op reads its compute type on the first gate"
        experts, wide = {}, expert_store.residency.n_slots
        for first in range(0, len(routed), wide):                # a call wider than the slots goes in runs
            run = routed[first:first + wide]
            lists = expert_store.acquire(expert_layer, run, num_experts, lambda e: tuple(ws[e] for ws in given))
            experts.update({e: [_read(ws[e]).astype(np.float64) for ws in lists] for e in run})
    out = np.zeros_like(h)
    for t, e in itertools.product(range(len(h)), routed):
        for share in part[t][order[t] == e]:
            g, u, d = experts[e]
            x = g @ h[t]
            x = x / (1 + np.exp(-x)) if activation == "silu" else (
                0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))))
            out[t] += share * (d @ (x * (u @ h[t])))
    return nt.Tensor.from_numpy(out.astype(np.float32), device=0)


def _host(array, stored=DType.float16):
    """`array` in page-locked host memory (plain host memory without a card), as the weight loader holds it."""
    t = Tensor.empty_host(array.shape, stored, pinned=CARD)
    half = array.astype(np.float16)
    if stored == DType.bfloat16:
        half = (array.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    ctypes.memmove(t.data_ptr(), half.ctypes.data, half.nbytes)
    return t


def _executor(dag, arrays, stored=DType.float16):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex._dag, ex.dtype = "triton_sequential", dag, "float16"
    ex._expert_store = ex._expert_cards = None
    ex._weights = {n: _host(a, stored if n in (W_IN, W_OUT) else DType.float16) for n, a in arrays.items()
                   if f"param::{n}" in dag["tensors"]}
    return ex


def _sequence(dag):
    from neurobrix.triton.sequence import TritonSequence
    seq = TritonSequence(dag, 0, DType.float16, stores_fp64=True)
    seq.compile()
    return seq


def _store(ex, seq, n_slots):
    """The strategy's own state; only the dense block's trip to the card is left out."""
    from neurobrix.triton.strategies import expert_store as es
    from neurobrix.triton.strategies.zero3 import Zero3Strategy
    z = Zero3Strategy.__new__(Zero3Strategy)
    z.context = SimpleNamespace(allocations={"m": {
        "strategy": "expert_store", "resident_weight_mb": 1.0, "expert_cache_mb": n_slots * 3 * F * H * 2 / (1 << 20)}})
    z._ratchet = {}
    z._prefetch_block = z._wait_for_block = z._install_block_on_arena = lambda *a: None
    before = {n: ex._weights[n].data_ptr() for n in (W_IN, W_OUT)}
    handed = []
    for _ in range(2):                                          # an install, then the next request's
        es.pin_with_stacked_experts(ex, lambda: handed.append(sorted(n for n in ex._weights if "::stacked::" in n)))
    assert handed == [[], []], "an expert's slice was handed to the pinning beside its slab"
    assert before == {n: ex._weights[n].data_ptr() for n in (W_IN, W_OUT)}, "a slab left the loader's block"
    for name, (slab, first, shape) in next(iter(stacked_layers(ex._dag).values())).slices(H).items():
        view = ex._weights[name]
        assert view.data_ptr() == before[slab] + 2 * first and tuple(view.shape) == shape and view.is_contiguous()
    state_the_cards_rates()
    state = es.build_expert_store_state(z, "m", ex, seq, True, seq.get_op_blocks(), 0, 0, None)
    dense = state["blocks"][-1]["weight_tensor_ids"]
    assert not {f"param::{W_IN}", f"param::{W_OUT}"} & set(dense) and not any("::stacked::" in t for t in dense)
    return state["expert_store"]


def _on_device(array, dtype=DType.float16):
    return Tensor.from_numpy(array, device=0).to(dtype) if CARD else Tensor.from_numpy(
        array.astype({DType.float16: np.float16, DType.float32: np.float32}[dtype]), device=0)


def _routed(logits, scale):
    """{tensor id: tensor} the graph's own router ops hand the fused op."""
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    order = np.argsort(-p, axis=1, kind="stable")[:, :K]
    share = np.take_along_axis(p, order, axis=1)
    share = share / share.sum(axis=1, keepdims=True) * scale[order]
    return {"topk_i": Tensor.from_numpy(order.astype(np.int64), device=0), "w_scaled": _on_device(share.astype(np.float32))}


def _numpy(t):
    return t.numpy() if CARD else _read(t)


def _run(how, ex, seq, tokens, seed):
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((tokens, E)).astype(np.float32)
    hidden, logits = _on_device(rng.standard_normal((tokens, H)).astype(np.float32)), _on_device(raw)
    fused = next(o for o in ex._dag["ops"].values() if o["op_type"] == "custom::moe_fused")["attributes"]
    handed = {fused["hidden_states_tid"]: hidden}
    if fused["gate_scores_tid"] is None:
        handed.update(_routed(raw, _arrays(1, 1)["block.1.ffn.router.per_expert_scale"]))
    else:
        handed[fused["gate_scores_tid"]] = logits
    if how == "compiled":
        if not hasattr(ex, "_bound"):                               # the dense block's one trip to the card
            ex._bound = {n: w if not CARD or n in (W_IN, W_OUT) or "::stacked::" in n else _on_device(_read_host(w))
                         for n, w in ex._weights.items()}
        seq.bind_weights(ex._bound)
        seq.bind_inputs({"input::hidden_in": hidden, "input::router_logits": logits})
        if CARD:
            seq.run()
            return _numpy(seq.gather_outputs()["final_out"])
        arena, slot = seq._arena, seq._tid_to_slot                  # no card: the fused op alone, over the bound arena
        for tid, tensor in handed.items():
            arena[slot[tid]] = tensor
        return _numpy(next(o for o in seq._ops if o.op_type == "custom::moe_fused").func(arena))
    held = {tid: ex._weights.get(meta.get("weight_name")) for tid, meta in ex._dag["tensors"].items()
            if meta.get("weight_name")}
    choice = fused.get("choice_routing") or {}
    if choice.get("choice_bias_tid"):
        held[choice["choice_bias_tid"]] = _on_device(_read_host(held[choice["choice_bias_tid"]]))
    held.update(handed)
    return _numpy(ex._execute_moe_fused_triton_sequential(fused, held))


def _read_host(t):
    return np.array(t.host_view()).astype(np.float32)


def _case(how, in_axis, out_in_axis, gate_offset, choice, act, n_slots, stored=DType.float16):
    arrays = _arrays(in_axis, out_in_axis)
    for tokens in (7, 1):
        def dag(**kw):
            return _dag(choice, tokens, act, dtype="float16", gate_offset=gate_offset, **kw)
        # on a card the two orders of a transposed slab may round apart: the reference reads the store's matrices
        plain = _executor(dag(), _row_major(arrays, in_axis, out_in_axis))
        plain_seq = _sequence(plain._dag)
        ex = _executor(dag(in_axis=in_axis, out_in_axis=out_in_axis), arrays, stored)
        seq = _sequence(ex._dag)
        store = _store(ex, seq, n_slots)
        del COPIED[:]
        for seed in range(8 if CARD and tokens == 1 else 4):        # a decode step is replayed from a frozen plan after three
            want, got = _run(how, plain, plain_seq, tokens, seed), _run(how, ex, seq, tokens, seed)
            assert np.isfinite(got).all() and np.abs(got).max() > 0
            assert np.array_equal(want, got), (how, tokens, seed, float(np.abs(want - got).max()))
        if CARD and tokens == 1 and how == "compiled" and store.device_decode:
            assert any(type(p).__name__ == "FrozenPlan" for p in seq._replay_plans.values()), "the decode step was never replayed"
        r = store.residency
        assert store.bytes_in == r.misses * store.slot_bytes, "only the missed experts are copied"
        if not CARD:
            assert sum(COPIED) == store.bytes_in
        if n_slots == E:
            assert (store.device_decode or r.hits > 0) and r.misses == 0, "every expert was laid in its slot at the store's start"
        else:
            assert store.device_decode or r.misses > 0
        store.release()


def _read_again(in_axis, out_in_axis):
    """An eviction clears the weights and the loader reads the slabs as stored: the next cut starts from that layout."""
    from neurobrix.triton.strategies.expert_store import pin_with_stacked_experts
    arrays = _arrays(in_axis, out_in_axis)
    ex = _executor(_dag(False, 3, dtype="float16", in_axis=in_axis, out_in_axis=out_in_axis), arrays)
    for _ in range(2):
        pin_with_stacked_experts(ex, lambda: None)
        for name in (W_IN, W_OUT):
            want = _row_major(arrays, in_axis, out_in_axis)[name].astype(np.float16)
            assert np.array_equal(_read_host(ex._weights[name]), want.astype(np.float32)), name
        ex._weights.clear()
        ex._weights.update(_executor(ex._dag, arrays)._weights)


def _declare_the_card():
    from neurobrix.triton.dtype import declare_hardware_profile
    from neurobrix.triton.prism import load_profile
    from neurobrix.triton.prism.autodetect import get_or_create_default_profile
    declare_hardware_profile(load_profile(get_or_create_default_profile()))


def main():
    if CARD:
        _declare_the_card()
    else:
        _without_a_card()
    n = 0
    for how in ("compiled", "sequential"):
        for (in_axis, out_in_axis), gate_offset, (choice, act), n_slots in itertools.product(
                LAYOUTS, (0, F), ((False, "gelu_tanh"), (True, "silu"), (False, "silu")), (K, K + 1, E)):
            _case(how, in_axis, out_in_axis, gate_offset, choice, act, n_slots)
            n += 1
    print(f"STORE == ZERO3: {n} cases", flush=True)
    if CARD:
        return
    for how in ("compiled", "sequential"):
        _bf16(how)
    print("BF16 HELD IN FP16", flush=True)
    for layout in LAYOUTS:
        _read_again(*layout)
    print("LAID OUT AGAIN", flush=True)


def _bf16(how):
    """Experts the files store in bf16, on an fp16 plan: converted at the copy, computed as their fp16 values."""
    arrays = {n: (np.round(a * 64) / 64).astype(np.float32) if n in (W_IN, W_OUT) else a
              for n, a in _arrays(1, 1).items()}                       # exact in both halves
    for n_slots, tokens in itertools.product((K + 1, E), (5, 1)):
        plain = _executor(_dag(False, tokens, dtype="float16"), arrays)
        ex = _executor(_dag(False, tokens, dtype="float16"), arrays, DType.bfloat16)
        plain_seq, seq = _sequence(plain._dag), _sequence(ex._dag)
        store = _store(ex, seq, n_slots)
        plain_views = {n: plain._weights[slab].view(-1).narrow(0, first, shape[0] * shape[1]).view(shape) for n, (
            slab, first, shape) in next(iter(stacked_layers(plain._dag).values())).slices(H).items()}
        for seed in range(3):
            assert np.array_equal(_run(how, plain, plain_seq, tokens, seed), _run(how, ex, seq, tokens, seed))
        assert store.slots[0][0].nbx_dtype == DType.float16
        (layer, slabs), = stacked_layers(ex._dag).items()
        of_files = [tuple(ex._weights[n] for n in slabs.expert_names(e)) for e in range(E)]
        gates = store.gates_read_in_held_dtype(layer, [trip[0] for trip in of_files])
        assert gates[0] is store.slots[0][0], "the op reads the dtype it computes in on the first gate"
        ctypes.memset(gates[0].data_ptr(), 0, F * H * 2)               # whatever expert that slot serves
        held = store._held(layer, lambda e: (gates[e], *of_files[e][1:]))(0)
        for t, name in zip(held, slabs.expert_names(0)):
            assert np.array_equal(_read(t), _read(plain_views[name])), name
        store.release()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
