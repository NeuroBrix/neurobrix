"""What a decode step repeats token after token is computed once and reused, with the bytes of recomputing it:

  * the op dispatch: a binding of the shape symbols seen again runs resolvers built once for it, where its symbols are
    constants (compiled_sequence.CompiledSequence.dispatch, decode_steps.py) - outputs equal the generic resolvers' at every binding;
  * a fixed-content mask's causal proof (attention_mask.hold_fixed_content) is read once, and only for a held mask;
  * a sequence's page ids are uploaded to the device once per page list, not at every layer of every step
    (paged_kv_cache.PagedKVCache._device_pages).

What these tests would do if the code were wrong: a plan keyed blind to the binding replays batch 1's constants at
batch 2 - red at the first batch-2 step; a proof memo that ignores the hold re-reads nothing for any mask and passes a
non-causal one - red; a page upload per update counts one upload per layer per step - red.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from neurobrix.core.runtime.shape_resolver import SymbolicShapeResolver  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import attention_mask as am  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import paged_kv_cache as pkv  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig  # noqa: E402


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _spec(shape, param=False, name=None):
    d = {"shape": list(shape), "dtype": "float32"}
    if param:
        d.update(is_parameter=True, weight_name=name)
    return d


def _dag():
    s0 = {"type": "symbol", "symbol_id": "s0", "trace_value": 1}
    ops = {
        "aten::mm::0": {"op_type": "aten::mm", "attributes": {"args": [_t("input::x"), _t("param::w")]},
                        "output_tensor_ids": ["t::h"]},
        "aten::view::1": {"op_type": "aten::view",
                          "attributes": {"args": [_t("t::h"), {"type": "list", "value": [s0, 2, 2]}]},
                          "output_tensor_ids": ["t::v"]},
        "aten::sum::2": {"op_type": "aten::sum", "attributes": {"args": [_t("t::v"), {"type": "list", "value": [2]}]},
                         "output_tensor_ids": ["t::y"]},
    }
    for op in ops.values():
        op["attributes"]["kwargs"] = {}
        op["input_tensor_ids"] = [a["tensor_id"] for a in op["attributes"]["args"] if a.get("type") == "tensor"]
    return {
        "component_name": "toy", "torch_dtype": "float32",
        "input_tensor_ids": ["input::x"], "output_tensor_ids": ["t::y"],
        "symbolic_context": {"symbols": {"s0": {"name": "batch", "trace_value": 1, "source": "input::x::dim_0"}}},
        "tensors": {"input::x": _spec((1, 4)), "param::w": _spec((4, 4), True, "w"), "t::h": _spec((1, 4)),
                    "t::v": _spec((1, 2, 2)), "t::y": _spec((1, 2))},
        "ops": ops, "execution_order": list(ops),
    }


def _sequence(w):
    dag = _dag()
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()
    seq.bind_weights({"param::w": w})
    return seq, SymbolicShapeResolver(dag["symbolic_context"])


def _run(seq, resolver, x):
    resolver.bind_from_inputs({"x": x}, seq.dag["tensors"])
    seq.bind_symbols(resolver)
    seq.bind_inputs({"input::x": x})
    seq.run()
    return seq.gather_outputs(["t::y"])["t::y"]


def test_a_repeated_binding_runs_frozen_resolvers_with_the_generic_resolvers_bytes():
    w = torch.randn(4, 4, generator=torch.Generator().manual_seed(0))
    frozen, fr = _sequence(w)
    generic, gr = _sequence(w)
    generic.dispatch = lambda: tuple((op.args_resolver, op.kwargs_resolver) for op in generic._ops)
    g = torch.Generator().manual_seed(1)
    for batch in (1, 1, 1, 2, 2, 1, 2, 3, 3):
        x = torch.randn(batch, 4, generator=g)
        assert _run(frozen, fr, x).numpy().tobytes() == _run(generic, gr, x).numpy().tobytes(), batch
    assert len(frozen._dispatch_plans) == 3          # batch 1, 2 and 3 each seen again


def test_a_mask_s_causal_proof_is_read_once_only_when_its_content_is_held_fixed(monkeypatch):
    reads = []
    real = am._slice_is_causal
    monkeypatch.setattr(am, "_slice_is_causal", lambda *a: (reads.append(1), real(*a))[1])
    held = torch.ones(4, 4, dtype=torch.bool).tril()[None, None]
    loose = held.clone()
    am.hold_fixed_content(held)
    assert am._is_causal_content(held)
    one_proof = len(reads)                         # the bands of one proof
    for _ in range(3):
        assert am._is_causal_content(held) and am._is_causal_content(loose)
    assert one_proof and len(reads) == one_proof * (1 + 3)
    loose.fill_(True)                              # a mask nobody held is read again, and its new content counts
    assert not am._is_causal_content(loose)


def test_a_sequence_s_page_ids_are_uploaded_once_per_page_list(monkeypatch):
    cfg = KVCacheConfig(num_layers=2, num_kv_heads=2, k_head_dim=4, v_head_dim=4, max_cache_len=128,
                        dtype="float32", initial_cache_len=0, page_tokens=4, async_release=False)
    cache = pkv.PagedKVCache(cfg, 4, False)
    uploads = []
    real = torch.tensor

    class _Torch:
        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def tensor(*a, **k):
            uploads.append(1)
            return real(*a, **k)

    monkeypatch.setattr(pkv, "torch", _Torch())
    g = torch.Generator().manual_seed(0)
    for t in [3] + [1] * 4:                        # 3 prompt rows, then 4 decode steps: positions 0..6, pages 0 and 1
        for layer in range(2):
            cache.update(layer, torch.randn(1, 2, t, 4, generator=g), torch.randn(1, 2, t, 4, generator=g))
    assert len(uploads) == 2                       # the first page list, then the list that gained page 1
