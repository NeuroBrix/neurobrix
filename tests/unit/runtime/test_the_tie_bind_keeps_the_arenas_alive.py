"""The tie bind holds a declared tied parameter beside its stored weight IN the component's own
weight dict; it never builds a new dict. A rebuilt dict once dropped `_arenas`, the Triton
loader's device blocks that every weight tensor points INTO: the dict was the arenas' last
reference, the blocks were freed under the weights and the first kernel to read one met a freed
address (Ming-Lite-Omni triton, 2026-09-16: the door refused `embedding_kernel`'s weight_ptr
inside a 14 GB block freed at malloc event 295 of 426, named by tools/address_origin.py).

Injection: with the bind writing a new dict of the graph's names, `_arenas` vanished and the
sentinel's finalizer ran - the first test was RED."""
from __future__ import annotations

import gc

from neurobrix.core.runtime.graph_executor import GraphExecutor


class _Arena:
    freed = []

    def __del__(self):
        _Arena.freed.append(id(self))


def _executor(weights, ties):
    ex = object.__new__(GraphExecutor)
    ex._dag = {"ops": {}, "tensors": {}}
    ex._weights = weights
    ex._tied_weights_memo = ties
    return ex


def test_the_arenas_survive_a_tie_bind():
    _Arena.freed.clear()
    arena = _Arena()
    w = {"token_embed.weight": "t0", "_arenas": {2: arena}}
    ex = _executor(w, {"encoder.token_embed.weight": "token_embed.weight"})
    ex._bind_tied_weights()
    arena_id = id(arena)
    del arena
    gc.collect()
    assert ex._weights is w, "the tie bind replaced the component's weight dict"
    assert ex._weights["encoder.token_embed.weight"] == "t0"
    assert "_arenas" in ex._weights, "the arenas' last reference was dropped by the tie bind"
    assert arena_id not in _Arena.freed


def test_a_dict_with_no_declared_tie_is_left_alone():
    w = {"block.0.attn.key.weight": "t0", "_arenas": {}}
    ex = _executor(dict(w), {})
    ex._bind_tied_weights()
    assert ex._weights == w
