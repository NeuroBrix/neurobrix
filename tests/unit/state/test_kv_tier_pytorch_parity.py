"""Isolation and parity tests for core/state/kv_tier.py and pytorch/kv_host_tier.py."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nbxtensor.backend.cpu.pool import threads as lib_threads
from nbxtensor.memory import host_spill as lib_spill
from nbxtensor.memory import kv_host_pages as lib_pages
from nbxtensor.memory import kv_host_tier as lib_tier
from nbxtensor.ops import host_decode_partial as lib_partial
from neurobrix.pytorch import kv_host_tier as pt_tier

REPO = Path(__file__).resolve().parents[3]


def test_host_page_pool_parity_exact():
    a = pt_tier.HostPagePool(4)
    b = lib_tier.HostPagePool(4)
    assert (a.capacity, a.free_pages) == (b.capacity, b.free_pages) == (4, 4)

    taken_a = [a.take() for _ in range(4)]
    taken_b = [b.take() for _ in range(4)]
    assert taken_a == taken_b == [0, 1, 2, 3]
    assert a.free_pages == b.free_pages == 0

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        a.take()
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        b.take()

    a.give(2)
    b.give(2)
    assert a.take() == b.take() == 2

    a.grow(3)
    b.grow(3)
    assert (a.capacity, a.free_pages) == (b.capacity, b.free_pages) == (7, 3)
    assert [a.take() for _ in range(3)] == [b.take() for _ in range(3)] == [4, 5, 6]

    with pytest.raises(RuntimeError):
        a.give(99)
    with pytest.raises(RuntimeError):
        b.give(99)
    with pytest.raises(ValueError):
        pt_tier.HostPagePool(-1)
    with pytest.raises(ValueError):
        lib_tier.HostPagePool(-1)


def test_prefix_index_parity_exact():
    a = pt_tier.PrefixIndex(tokens_per_page=4)
    b = lib_tier.PrefixIndex(tokens_per_page=4)

    # Insert two branches sharing a root page, plus trailing partial tokens (ignored)
    seq1 = [10, 11, 12, 13, 20, 21, 22, 23, 99]
    seq2 = [10, 11, 12, 13, 30, 31, 32, 33]
    na1 = a.insert(seq1, [0, 1])
    nb1 = b.insert(seq1, [0, 1])
    na2 = a.insert(seq2, [0, 2])
    nb2 = b.insert(seq2, [0, 2])

    assert [(n.ids, n.where, n.page) for n in na1] == [(n.ids, n.where, n.page) for n in nb1]
    assert [(n.ids, n.where, n.page) for n in na2] == [(n.ids, n.where, n.page) for n in nb2]

    # Offload both leaf nodes to host pages
    assert a.offloaded(na1[1], 10) == b.offloaded(nb1[1], 10) == 1
    assert a.offloaded(na2[1], 11) == b.offloaded(nb2[1], 11) == 2
    assert (na1[1].where, na1[1].page) == (nb1[1].where, nb1[1].page) == ("host", 10)

    # Match seq1 to refresh its stamp so seq2 becomes the LRU host victim
    ma = a.match(seq1)
    mb = b.match(seq1)
    assert [(n.ids, n.where, n.page) for n in ma] == [(n.ids, n.where, n.page) for n in mb]

    va = a.host_victims(2)
    vb = b.host_victims(2)
    assert [n.ids for n in va] == [n.ids for n in vb] == [(30, 31, 32, 33), (20, 21, 22, 23)]

    # Drop oldest victim (seq2 leaf) and verify match no longer finds it
    assert a.drop(va[0]) == b.drop(vb[0]) == 11
    assert [n.ids for n in a.match(seq2)] == [n.ids for n in b.match(seq2)] == [(10, 11, 12, 13)]

    # Non-leaf or device node cannot be dropped
    with pytest.raises(RuntimeError):
        a.drop(na1[0])
    with pytest.raises(RuntimeError):
        b.drop(nb1[0])


def test_host_pages_parity_exact():
    a = pt_tier.HostPages(slice_pages=2, max_pages=3, num_layers=2, k_page_bytes=8, v_page_bytes=8, pinned=False)
    b = lib_pages.HostPages(slice_pages=2, max_pages=3, num_layers=2, k_page_bytes=8, v_page_bytes=8, pinned=False)

    assert (a.page_bytes, a.capacity, a.nbytes()) == (b.page_bytes, b.capacity, b.nbytes()) == (32, 0, 0)
    assert a.grow() == b.grow() == 2
    assert a.grow() == b.grow() == 1
    assert a.grow() == b.grow() == 0
    assert (a.capacity, a.nbytes()) == (b.capacity, b.nbytes()) == (3, 96)

    payload = np.arange(32, dtype=np.uint8)
    a.page_view(2)[:] = payload
    b.page_view(2)[:] = payload
    assert torch.equal(torch.from_numpy(a.page_view(2).copy()), torch.from_numpy(b.page_view(2).copy()))

    with pytest.raises(IndexError):
        a.page_view(3)
    with pytest.raises(IndexError):
        b.page_view(3)


def test_host_tier_helpers_parity_exact():
    for args in [(0, 2, 16, 16), (63, 2, 16, 16), (64, 2, 16, 16), (200, 2, 16, 16)]:
        assert pt_tier.host_tier_pages(*args) == lib_tier.host_tier_pages(*args)
    with pytest.raises(ValueError):
        pt_tier.host_tier_pages(100, 0, 16, 16)
    with pytest.raises(ValueError):
        lib_tier.host_tier_pages(100, 0, 16, 16)

    tables = [SimpleNamespace(pages=[3, 1, 4])]
    assert pt_tier.sequence_pages(tables, 1) == lib_tier.sequence_pages(tables, 1) == [3, 1, 4]
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        pt_tier.sequence_pages(tables, 2)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        lib_tier.sequence_pages(tables, 2)

    for args in [(1, 1, 4, 4), (4, 8, 64, 128), (12, 2, 32, 32)]:
        assert pt_tier.spill_bytes_per_position(*args) == lib_spill.spill_bytes_per_position(*args)


def test_host_spill_partial_tight_budget_and_threshold_parity():
    rng = np.random.default_rng(11)
    num_layers, kv_heads, k_dim, v_dim = 1, 2, 4, 4
    heads, groups = 4, 2
    n_pages, page_tokens = 4, 4  # 16 positions total

    # Empty partial must be exact
    pt_empty = pt_tier.HostSpill(num_layers, kv_heads, k_dim, v_dim, budget_bytes=1024 * 1024)
    lib_empty = lib_spill.HostSpill(num_layers, kv_heads, k_dim, v_dim, budget_bytes=1024 * 1024)
    q = rng.standard_normal((heads, k_dim)).astype(np.float32)
    pt_e_acc, pt_e_m, pt_e_l = pt_empty.partial(0, q, groups=groups, scale=0.5)
    lib_e_acc, lib_e_m, lib_e_l = lib_empty.partial(0, q, groups=groups, scale=0.5)
    assert torch.equal(torch.from_numpy(pt_e_acc), torch.from_numpy(lib_e_acc))
    assert torch.equal(torch.from_numpy(pt_e_m), torch.from_numpy(lib_e_m))
    assert torch.equal(torch.from_numpy(pt_e_l), torch.from_numpy(lib_e_l))

    kp = rng.standard_normal((n_pages, kv_heads, page_tokens, k_dim)).astype(np.float16)
    vp = rng.standard_normal((n_pages, kv_heads, page_tokens, v_dim)).astype(np.float16)

    # Tight budget: scores_bytes allows block = 3 positions (< 16 positions), exercising blocked path
    n_threads = lib_threads()
    orig_threads = torch.get_num_threads()
    torch.set_num_threads(n_threads)
    try:
        per_pos_scores = 4 * heads * n_threads
        spill_bytes = n_pages * page_tokens * pt_tier.spill_bytes_per_position(num_layers, kv_heads, k_dim, v_dim)
        tight_budget = spill_bytes + per_pos_scores * 3

        pt_spill = pt_tier.HostSpill(num_layers, kv_heads, k_dim, v_dim, budget_bytes=tight_budget)
        lib_spill_obj = lib_spill.HostSpill(num_layers, kv_heads, k_dim, v_dim, budget_bytes=tight_budget)
        pt_spill.append(0, kp, vp)
        lib_spill_obj.append(0, kp, vp)
        assert pt_spill.nbytes() == lib_spill_obj.nbytes() == spill_bytes
        assert pt_spill.length == lib_spill_obj.length == 16
        assert pt_spill.reach() == lib_spill_obj.reach()

        pt_acc, pt_m, pt_l = pt_spill.partial(0, q, groups=groups, scale=0.5)
        lib_acc, lib_m, lib_l = lib_spill_obj.partial(0, q, groups=groups, scale=0.5)
        assert np.allclose(pt_acc, lib_acc, atol=1e-6)
        assert np.allclose(pt_m, lib_m, atol=1e-6)
        assert np.allclose(pt_l, lib_l, atol=1e-6)

        # Blocks and truncate parity
        pt_blocks = list(pt_spill.blocks(0, 6))
        lib_blocks = list(lib_spill_obj.blocks(0, 6))
        assert len(pt_blocks) == len(lib_blocks) == 3
        for (pk, pv), (lk, lv) in zip(pt_blocks, lib_blocks):
            assert torch.equal(torch.from_numpy(pk.copy()), torch.from_numpy(lk.copy()))
            assert torch.equal(torch.from_numpy(pv.copy()), torch.from_numpy(lv.copy()))

        # Tighter budget where block < 1 across threads: BOTH must raise ZERO FALLBACK
        too_tight_budget = spill_bytes + per_pos_scores - 1
        pt_tight = pt_tier.HostSpill(num_layers, kv_heads, k_dim, v_dim, budget_bytes=too_tight_budget)
        lib_tight = lib_spill.HostSpill(num_layers, kv_heads, k_dim, v_dim, budget_bytes=too_tight_budget)
        pt_tight.append(0, kp, vp)
        lib_tight.append(0, kp, vp)
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            pt_tight.partial(0, q, groups=groups, scale=0.5)
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            lib_tight.partial(0, q, groups=groups, scale=0.5)
    finally:
        torch.set_num_threads(orig_threads)


def test_kv_tier_compiled_runs_without_nbxtensor():
    script = """
import importlib.abc
import sys
from types import SimpleNamespace

class _BlockNbxtensor(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "nbxtensor" or fullname.startswith("nbxtensor."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockNbxtensor())
import neurobrix

from neurobrix import branch_door
branch_door.choose("compiled")

import numpy as np
from neurobrix.core.state.kv_tier import KVTier, attach_spill, served_reach
from neurobrix.pytorch import kv_host_tier as pt_tier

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
tier = KVTier(budget_mb=1, pinned=False, source="test", slice_positions=8, backend=pt_tier)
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


def test_host_decode_partial_parity_exact():
    rng = np.random.default_rng(7)
    q = rng.standard_normal((4, 8)).astype(np.float32)
    k = rng.standard_normal((2, 12, 8)).astype(np.float32)
    v = rng.standard_normal((2, 12, 8)).astype(np.float32)
    a1, m1, l1 = pt_tier._host_decode_partial(q, k, v, 10, 2, 0.25, scores_bytes=16384)
    a2, m2, l2 = lib_partial.host_decode_partial(q, k, v, 10, 2, 0.25, scores_bytes=16384)
    np.testing.assert_allclose(a1, a2, atol=1e-6)
    np.testing.assert_allclose(m1, m2, atol=1e-6)
    np.testing.assert_allclose(l1, l2, atol=1e-6)
