"""Isolation and parity tests for core/state/kv_tier.py and pytorch/kv_host_tier.py."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from nbxtensor.memory.host_spill import HostSpill as LibHostSpill
from neurobrix.pytorch.kv_host_tier import HostSpill as PtHostSpill

REPO = Path(__file__).resolve().parents[3]


def test_pytorch_host_spill_partial_matches_library():
    rng = np.random.default_rng(11)
    pt_spill = PtHostSpill(num_layers=2, kv_heads=2, k_dim=4, v_dim=4, budget_bytes=1024 * 1024)
    lib_spill = LibHostSpill(num_layers=2, kv_heads=2, k_dim=4, v_dim=4, budget_bytes=1024 * 1024)

    kp = rng.standard_normal((2, 2, 4, 4)).astype(np.float16)
    vp = rng.standard_normal((2, 2, 4, 4)).astype(np.float16)
    for layer in range(2):
        pt_spill.append(layer, kp, vp)
        lib_spill.append(layer, kp, vp)

    q = rng.standard_normal((4, 4)).astype(np.float32)
    pt_acc, pt_m, pt_l = pt_spill.partial(0, q, groups=2, scale=0.5)
    lib_acc, lib_m, lib_l = lib_spill.partial(0, q, groups=2, scale=0.5)
    assert np.allclose(pt_acc, lib_acc, atol=1e-6)
    assert np.allclose(pt_m, lib_m, atol=1e-6)
    assert np.allclose(pt_l, lib_l, atol=1e-6)


def test_kv_tier_compiled_runs_without_nbxtensor():
    script = """
import importlib.abc
import sys
from types import SimpleNamespace
import neurobrix

pre_nbxt = {k for k in sys.modules if k == "nbxtensor" or k.startswith("nbxtensor.")}

class _BlockNbxtensor(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname == "nbxtensor" or fullname.startswith("nbxtensor.")) and fullname not in pre_nbxt:
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockNbxtensor())

from neurobrix import branch_door
branch_door.choose("compiled")

import numpy as np
from neurobrix.core.state.kv_tier import KVTier, attach_spill, served_reach

class _Cache:
    def __init__(self):
        self.page_tokens = 4
        self.batch = 1
        self.spilled = 0
        self.tables = [SimpleNamespace(pages=[0, 1])]
        self.k = [np.ones((4, 1, 4, 2), np.float16)]
        self.v = [np.ones((4, 1, 4, 2), np.float16)]
        self.length = 8

    def tier_layout(self):
        return 1, 4 * 2 * 2, 4 * 2 * 2

    def tier_length(self):
        return self.length

    def tier_offload(self, pages, host, hps):
        for p, hp in zip(pages, hps):
            host.page_view(hp)[:16] = self.k[0][p].view(np.uint8).reshape(-1)
            host.page_view(hp)[16:] = self.v[0][p].view(np.uint8).reshape(-1)

    def tier_restore(self, host, hps, pages):
        for hp, p in zip(hps, pages):
            self.k[0][p] = host.page_view(hp)[:16].view(np.float16).reshape(1, 4, 2)
            self.v[0][p] = host.page_view(hp)[16:].view(np.float16).reshape(1, 4, 2)

    def tier_resume(self, n):
        self.length = n

    def truncate(self, n):
        self.length = n

cache = _Cache()
tier = KVTier(budget_mb=1, pinned=False, source="test", slice_positions=8)
assert tier.park(list(range(8)), cache) == 2
sess = SimpleNamespace(token_ids=[])
assert tier.prepare(sess, cache, list(range(9))) == 8
plan = SimpleNamespace(max_cache_len=8, num_layers=1, num_kv_heads=1, k_head_dim=2, v_head_dim=2)
reach, _ = served_reach(plan, tier, 128)
assert reach > 8
note = attach_spill(cache, tier, plan, 128)
assert "on" in note
newly = {k for k in sys.modules if (k == "nbxtensor" or k.startswith("nbxtensor.")) and k not in pre_nbxt}
assert not newly, f"unexpected nbxtensor imports: {newly}"
print("OK")
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO / "src"))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "OK" in proc.stdout
