"""QA 3889 : ce qu'une demande avec LoRA laisse derriere elle. Vraies classes, sans carte."""
import json
import struct
from types import SimpleNamespace as NS

import numpy as np
import pytest
try:
    import torch
except ImportError:
    torch = None
from nbxtensor import Tensor

BASE = np.array([[2.0, 1.0], [-1.0, 3.0]], np.float32)


def _st(path, tensors):
    head, blob = {}, b""
    for k, a in tensors.items():
        raw = np.ascontiguousarray(a, np.float32).tobytes()
        head[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)
    return str(path)


def _runtime(branch, tmp, comps=("transformer",)):
    if branch == "pytorch":
        if torch is None:
            pytest.skip("torch not installed")
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as R
        make, back = (lambda a: torch.from_numpy(a.copy())), (lambda t: t.numpy())
    else:
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor as R
        make, back = (lambda a: Tensor.from_numpy(a.copy(), device="cpu")), (lambda t: np.asarray(t.numpy()))
    for c in comps:
        d = tmp / "c" / "components" / c
        d.mkdir(parents=True)
        (d / "neurotax_map.json").write_text(json.dumps({"mappings": {"a.weight": "block.0.a", "b.weight": "block.0.b"}}))
    rt = R.__new__(R)
    rt.pkg = NS(topology={"flow": {"type": "iterative_process", "loop": {"components": list(comps)}}}, cache_path=str(tmp / "c"))
    rt.executors = {c: NS(_weights={"block.0.a": make(BASE), "block.0.b": make(BASE)}, _weights_loaded=True) for c in comps}
    return rt, make, back


def _lora(tmp, name="ok", b_width=2):
    eye = np.eye(2, dtype=np.float32)
    return _st(tmp / f"{name}.safetensors", {"a.lora_A.weight": eye, "a.lora_B.weight": eye,
                                            "b.lora_A.weight": np.ones((2, b_width), np.float32), "b.lora_B.weight": eye})


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_un_lora_refuse_ne_change_pas_la_demande_suivante(branch, tmp_path):
    """Le deuxieme poids du fichier n'a pas la bonne forme : la demande est refusee, le moteur chaud doit rester intact."""
    rt, _, back = _runtime(branch, tmp_path)
    with pytest.raises(ValueError):
        rt._arm_user_lora({"global.lora_path": [_lora(tmp_path, "mauvais", 3)], "global.lora_scale": 1.0}, {})
    rt._arm_user_lora({}, {})                                          # la demande suivante, sans LoRA
    assert np.array_equal(back(rt.executors["transformer"]._weights["block.0.a"]), BASE)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_un_composant_recharge_dans_la_demande_garde_son_lora(branch, tmp_path):
    """Un re-plan apres manque de memoire recharge le composant : le LoRA doit y etre remis."""
    rt, make, back = _runtime(branch, tmp_path)
    rt._arm_user_lora({"global.lora_path": [_lora(tmp_path)], "global.lora_scale": 1.0}, {})
    first = back(rt.executors["transformer"]._weights["block.0.a"]).copy()
    assert not np.array_equal(first, BASE)
    again = NS(_weights={"block.0.a": make(BASE), "block.0.b": make(BASE)}, _weights_loaded=True)
    rt.executors["transformer"] = again
    rt._apply_user_lora_to_component("transformer", again)              # ce que fait _ensure_weights_loaded
    assert np.array_equal(back(again._weights["block.0.a"]), first)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_zero3_ne_garde_pas_les_poids_du_lora_pour_la_demande_suivante(branch, tmp_path):
    """zero3 garde ses copies hote entre deux demandes (`cpu_originals`) : prises pendant la demande avec LoRA, elles
    alimentent la carte a la demande suivante."""
    if branch == "pytorch":
        if torch is None:
            pytest.skip("torch not installed")
        from neurobrix.pytorch.strategies.zero3 import Zero3Strategy as Z
    else:
        from neurobrix.triton.strategies.zero3 import Zero3Strategy as Z
    rt, _, back = _runtime(branch, tmp_path)
    ex = rt.executors["transformer"]
    z = Z.__new__(Z)
    blocks = {0: {"weight_tensor_ids": ["param::block.0.a", "param::block.0.b"], "first_op": 0, "last_op": 1}}
    rt._arm_user_lora({"global.lora_path": [_lora(tmp_path)], "global.lora_scale": 1.0}, {})
    state = {"is_triton": branch == "triton", "cpu_originals": z._snapshot_cpu_originals(ex, blocks), "gpu_cache": {},
             "block_events": {}, "resident": set()}
    z._ratchet, z._installed = {"transformer": state}, {"transformer": ex}
    ex.strategy_uninstall = lambda: z.uninstall_for_executor("transformer")
    rt.strategy = z
    rt._disarm_user_lora()
    kept = z._ratchet.get("transformer")
    assert kept is None or np.array_equal(back(kept["cpu_originals"]["param::block.0.a"]), BASE)
