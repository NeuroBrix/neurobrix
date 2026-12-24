"""QA 3889, deuxieme lecture : zero3 porte par lazy_sequential, et un composant decharge pendant la demande."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

try:
    import torch
except ImportError:
    torch = None

from test_qa_3889_lora import BASE, _lora, _runtime


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("first", ["sans_lora", "avec_lora"])
def test_lazy_sequential_ne_garde_pas_les_copies_de_sa_brique_zero3(branch, first, tmp_path):
    """`_zero3_brick` tient les copies ; l enveloppe n a pas de `_ratchet`."""
    if branch == "pytorch":
        if torch is None:
            pytest.skip("torch not installed")
        from neurobrix.pytorch.strategies.lazy_sequential import LazySequentialStrategy as L
        from neurobrix.pytorch.strategies.zero3 import Zero3Strategy as Z
    else:
        from neurobrix.triton.strategies.lazy_sequential import LazySequentialStrategy as L
        from neurobrix.triton.strategies.zero3 import Zero3Strategy as Z
    rt, _, back = _runtime(branch, tmp_path)
    ex = rt.executors["transformer"]
    lazy, z = L.__new__(L), Z.__new__(Z)
    lazy.context = z.context = NS(allocations={"transformer": {"strategy": "zero3", "device": "cuda:0"}}, component_executors=rt.executors)
    for s in (lazy, z):
        s._loaded_components, s._pinned_components = {"transformer"}, set()
    lazy._zero3_brick, rt.strategy = z, lazy
    blocks = {0: {"weight_tensor_ids": ["param::block.0.a", "param::block.0.b"], "first_op": 0, "last_op": 1}}

    def snapshot():
        z._ratchet = {"transformer": {"is_triton": branch == "triton", "cpu_originals": z._snapshot_cpu_originals(ex, blocks),
                                      "gpu_cache": {}, "block_events": {}, "resident": set()}}
        z._installed = {"transformer": ex}

    ask = {"global.lora_path": [_lora(tmp_path)], "global.lora_scale": 1.0}
    if first == "sans_lora":
        snapshot()
        rt._arm_user_lora(ask, {})
    else:
        z._ratchet, z._installed = {}, {}
        rt._arm_user_lora(ask, {})
        snapshot()
        rt._disarm_user_lora()
    kept, now = z._ratchet.get("transformer"), back(ex._weights["block.0.a"])
    assert kept is None or np.array_equal(back(kept["cpu_originals"]["param::block.0.a"]), now)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_un_composant_decharge_ne_recoit_pas_les_originaux(branch, tmp_path):
    """Le flux decharge le debruiteur avant le decodeur : la fin de la demande ne remet pas ses poids en memoire."""
    if branch == "pytorch" and torch is None:
        pytest.skip("torch not installed")
    rt, _, _ = _runtime(branch, tmp_path)
    ex = rt.executors["transformer"]
    rt._arm_user_lora({"global.lora_path": [_lora(tmp_path)], "global.lora_scale": 1.0}, {})
    ex._weights, ex._weights_loaded = {}, False                  # ce que fait GraphExecutor.unload_weights
    rt._disarm_user_lora()
    assert ex._weights == {}
