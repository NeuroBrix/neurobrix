"""A decode step reaches its sequence graph only through the flow, the graph refuses what a recorded graph cannot hold,
and every memo the step keeps forgets what changed (pytorch/core/runtime/graph/sequence_graph.py, decode_steps.py,
compiled_sequence.bind_weights, core/runtime/graph_weight_map.py, paged_kv_cache._device_pages, samplers.py).

What these tests would do if the code were wrong:
  * the flow never marks its stateful step a decode step: no step ever reaches the graph - red at the wiring;
  * a random op, a host read, an in-place write into memory the step does not own captured: red at the partition and at
    the warm-up check;
  * a tensor on another device read, or a slot the graph produced swapped, not noticed: red at the check and the feed;
  * the repetition penalty's sign rule flipped: red against the literal logits;
  * a page list kept across `clear`, a weight map keyed blind to its tensors, a bind or a reconcile that skips a
    changed weight dict: red at the stale upload, the stale map, the stale slot, the unbound key.
No card is needed.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from neurobrix.core.runtime.graph_weight_map import graph_weight_map  # noqa: E402
from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession  # noqa: E402
from neurobrix.pytorch.core.module.autoregressive.samplers import _apply_repetition_penalty  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import sequence_graph as cg  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import paged_kv_cache as pkv  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig  # noqa: E402


# ---------------------------------------------------------------------------
# The flow marks one token's step, and only for its run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fails", [False, True])
def test_the_flow_marks_its_stateful_step_a_decode_step_for_the_run_and_unmarks_it_after(fails):
    seen = []

    def run(inputs):
        seen.append(executor.decode_step)
        if fails:
            raise RuntimeError("out of memory")

    executor = SimpleNamespace(decode_step=False, run=run)
    session = object.__new__(GraphLMSession)
    session.executor, session.uses_absolute_position, session.uses_embeds = executor, False, False
    session.graph_inputs = {"input_ids"}
    session._advance_stateful_decode = lambda: 5
    session._add_visual_stubs = lambda inputs: None
    ids = torch.tensor([[7]])
    if fails:
        with pytest.raises(RuntimeError):
            session._run_stateful_decode_step(ids, None, 1, torch.device("cpu"))
    else:
        session._run_stateful_decode_step(ids, None, 1, torch.device("cpu"))
    assert seen == [True] and executor.decode_step is False


# ---------------------------------------------------------------------------
# What the graph refuses
# ---------------------------------------------------------------------------

def _op(op_type, reads, outputs, arg_specs=True):
    return SimpleNamespace(op_type=op_type, arg_specs=[SimpleNamespace(slot=s) for s in reads] if arg_specs else None,
                           kwarg_specs=(), output_slots=list(outputs), kill_slots=[], all_input_slots=list(reads))


def _graph(ops=(), device=torch.device("cpu"), protected=frozenset()):
    g = object.__new__(cg.DecodeSequenceGraph)
    g._seq = SimpleNamespace(ops=list(ops), protected_slots=lambda: protected, intercepted=lambda op: False)
    g._backend = SimpleNamespace(device=device)
    g._learnt_eager, g._part, g._part_key, g._steps = set(), None, None, {}
    return g


@pytest.mark.parametrize("op_type", ["aten::randn_like", "aten::bernoulli", "aten::native_dropout",
                                     "aten::item", "aten::nonzero", "aten::equal"])
def test_a_random_op_and_a_host_read_always_run_eagerly(op_type):
    g = _graph()
    assert g._statically_eager(0, _op(op_type, [0], [1]))
    assert not g._statically_eager(0, _op("aten::mm", [0, 1], [2]))


def test_an_in_place_write_into_a_tensor_the_segment_did_not_produce_is_cut_out_eager():
    # slot 0 the step's input, 1 a weight; op 1 writes into what op 0 produced in its segment (captured), op 2 into
    # the step's input (eager)
    ops = [_op("aten::mm", [0, 1], [2]), _op("aten::mul_", [2, 1], [2]), _op("aten::add_", [0, 2], [0]),
           _op("aten::mm", [2, 1], [3])]
    part = _graph(ops, protected=frozenset({3}))._partition()
    kinds = [it if type(it) is int else (it.start, it.end) for it in part.items]
    assert kinds == [(0, 2), 2, (3, 4)] and part.n_eager == 1


def test_the_warm_up_refuses_an_in_place_write_into_the_step_s_inputs_and_a_tensor_on_another_device():
    x, w = torch.zeros(2), torch.ones(2)
    seg = SimpleNamespace(reads=[[0]], consts=frozenset())
    g = _graph(device=torch.device("cpu"))
    with pytest.raises(cg._Refused, match="writes in place into memory the step does not own"):
        g._check_before(3, _op("aten::add_", [0], [0]), seg, 0, (x, w), [x], {cg._storage(x)})
    g._check_before(3, _op("aten::add_", [0], [0]), seg, 0, (x, w), [x], {cg._storage(w)})     # its own: held
    meta = _graph(device=torch.device("meta"))
    with pytest.raises(cg._Refused, match="it reads a tensor on cpu"):
        meta._check_before(4, _op("aten::mm", [0], [1]), seg, 0, (x,), [x], set())
    meta._check_before(4, _op("aten::mm", [0], [1]), SimpleNamespace(reads=[[0]], consts=frozenset({0})), 0,
                       (x,), [x], set())                                                       # a constant: held


def test_a_slot_the_graph_produced_and_another_writer_swapped_drops_the_step():
    mine, other = torch.zeros(2), torch.zeros(2)
    rec = SimpleNamespace(copies=(), weights=[], owned=((5, mine),))
    mem = [None] * 6
    mem[5] = mine
    assert _graph()._feed(mem, rec) == ""
    mem[5] = other
    assert _graph()._feed(mem, rec) == "slot 5 no longer holds the graph's tensor"


# ---------------------------------------------------------------------------
# The repetition penalty, against literal logits
# ---------------------------------------------------------------------------

def test_the_repetition_penalty_divides_a_positive_logit_and_multiplies_any_other_once_per_seen_id():
    logits = torch.tensor([[2.0, -1.0, 0.5, 3.0, 0.0],
                           [2.0, -1.0, 0.5, 3.0, -4.0]])
    ids = torch.tensor([[0, 1, 1, 9, -1],          # 9 and -1 lie outside the vocabulary: skipped
                        [3, 4, 4, 4, 3]])
    _apply_repetition_penalty(logits, ids, 2.0)
    assert logits.tolist() == [[1.0, -2.0, 0.5, 3.0, 0.0],
                               [2.0, -1.0, 0.5, 1.5, -8.0]]


# ---------------------------------------------------------------------------
# The memos forget what changed
# ---------------------------------------------------------------------------

def test_a_cleared_cache_uploads_its_page_ids_again(monkeypatch):
    cfg = KVCacheConfig(num_layers=1, num_kv_heads=2, k_head_dim=4, v_head_dim=4, max_cache_len=64,
                        dtype="float32", initial_cache_len=0, page_tokens=4, async_release=False)
    cache = pkv.PagedKVCache(cfg, 4, False)
    uploads, real = [], torch.tensor

    class _Torch:
        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def tensor(*a, **k):
            uploads.append(1)
            return real(*a, **k)

    monkeypatch.setattr(pkv, "torch", _Torch())
    g = torch.Generator().manual_seed(0)
    cache.update(0, torch.randn(1, 2, 2, 4, generator=g), torch.randn(1, 2, 2, 4, generator=g))
    assert len(uploads) == 1
    cache.clear()
    cache.update(0, torch.randn(1, 2, 2, 4, generator=g), torch.randn(1, 2, 2, 4, generator=g))
    assert len(uploads) == 2                       # the same page ids after a clear: uploaded again


def _resolve(name, weights):
    return name if name in weights else None


def test_the_weight_map_follows_a_replaced_weight_and_a_tensor_shared_by_two_keys():
    shared, other = torch.zeros(3), torch.ones(3)
    weights = {"a": shared, "b": shared}                 # one stored constant read under two names
    tensors = {"param::a": {}, "buffer::b": {}, "t::x": {}}
    m, held = graph_weight_map(weights, tensors, None, _resolve)
    assert m["param::a"] is shared and m["buffer::b"] is shared
    again, held = graph_weight_map(weights, tensors, held, _resolve)
    assert again is m                                    # nothing changed: the map held
    weights["a"] = other                                 # the same dict, one of the two names rebound
    m2, held = graph_weight_map(weights, tensors, held, _resolve)
    assert m2["param::a"] is other and m2["buffer::b"] is shared


def _bound_sequence():
    t = lambda tid: {"type": "tensor", "tensor_id": tid}     # noqa: E731
    dag = {"component_name": "toy", "torch_dtype": "float32",
           "input_tensor_ids": ["input::x"], "output_tensor_ids": ["t::y"],
           "symbolic_context": {"symbols": {}},
           "tensors": {"input::x": {"shape": [1, 2], "dtype": "float32"},
                       "param::w": {"shape": [2, 2], "dtype": "float32", "is_parameter": True, "weight_name": "w"},
                       "t::y": {"shape": [1, 2], "dtype": "float32"}},
           "ops": {"aten::mm::0": {"op_type": "aten::mm", "attributes": {"args": [t("input::x"), t("param::w")],
                                                                          "kwargs": {}},
                                   "input_tensor_ids": ["input::x", "param::w"], "output_tensor_ids": ["t::y"]}},
           "execution_order": ["aten::mm::0"]}
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()
    return seq, seq._tensor_id_to_slot["param::w"]


def test_a_settled_bind_rebinds_a_weight_dict_whose_tensors_changed_in_place_or_a_new_dict():
    seq, slot = _bound_sequence()
    w1, w2, w3 = torch.eye(2), torch.ones(2, 2), torch.zeros(2, 2)
    weights = {"param::w": w1}
    seq.bind_weights(weights)
    seq.bind_weights(weights)                            # settled: the same tensors in the same slots
    assert seq._arena[slot] is w1
    weights["param::w"] = w2                             # the same dict, a new tensor under its key
    seq.bind_weights(weights)
    assert seq._arena[slot] is w2
    seq.bind_weights({"param::w": w3})                   # another dict
    assert seq._arena[slot] is w3


@pytest.mark.parametrize("change", ["add", "rename"])
def test_a_settled_reconcile_binds_a_key_added_or_renamed_in_the_same_weight_dict(change):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    w, v = torch.zeros(2), torch.ones(2)
    ex = object.__new__(GraphExecutor)
    ex._dag = {"tensors": {"param::w": {}, "param::v": {}}}
    ex._weights = {"w": w}
    ex._reconcile_weight_keys()                          # every key a graph name: settled, the dict kept
    weights = ex._weights
    if change == "add":
        weights["model.v"] = v                           # the same dict, a loader key to bind
    else:
        weights["model.w"] = weights.pop("w")            # the same dict, a key renamed
        weights["model.v"] = v
    ex._reconcile_weight_keys()
    assert ex._weights["v"] is v and "model.v" not in ex._weights
    assert ex._weights["w"] is w


# ---------------------------------------------------------------------------
# The run-ahead and the mask proof refuse what they do not hold
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", ["cpu", "mps", "xpu", "meta"])
def test_the_run_ahead_runs_only_on_devices_torch_drives_as_cuda(device):
    from neurobrix.pytorch.core.flow.decode_run_ahead import TokenReadback
    readback, why = TokenReadback.on(torch.device(device))
    assert readback is None and f"which {device} devices are not driven by" in why


def test_a_held_mask_s_proof_never_stands_for_another_mask():
    import gc

    from neurobrix.pytorch.core.runtime.graph import attention_mask as am
    held = torch.ones(4, 4, dtype=torch.bool).tril()[None, None]
    am.hold_fixed_content(held)
    assert am._is_causal_content(held)
    del held
    gc.collect()
    for _ in range(8):                                  # fresh masks, any of which may reuse the dead mask's id
        assert not am._is_causal_content(torch.ones(1, 1, 4, 4, dtype=torch.bool))
