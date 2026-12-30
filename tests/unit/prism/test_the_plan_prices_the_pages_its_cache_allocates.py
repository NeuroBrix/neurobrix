"""The plan records the bytes its decode cache allocates: whole pages per layer, never the positions alone.

Sub-engine: Prism (`pytorch/prism`, `triton/prism`: `per_card_kv.kv_paged_bytes`, `solver._compute_kv_cache_plan`).

What each cell sees when the code is wrong: priced at its positions, a cache holds more than its plan says, and an
expert store sized to the rest of the card finds no room for the last layers' pools.
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

BRANCHES = pytest.mark.parametrize("branch", ("pytorch", "triton"))
ENTRY = {"kind": "kv", "layers": 3, "kv_heads": 4, "k_dim": 64, "v_dim": 32, "window": 8192, "dtype": "float16"}
TOKEN = 3 * 4 * (64 + 32) * 2                                # one position of every layer, in float16


def _twin(branch, name):
    pytest.importorskip("torch" if branch == "pytorch" else "nbxtensor")
    return importlib.import_module(f"neurobrix.{branch}.prism.{name}")


def _profile(branch, *indices):
    """The V100-16GB of the profiles, once per index asked."""
    from copy import copy
    out = []
    for i in indices:
        card = copy(_twin(branch, "loader").load_profile("v100-16g").devices[0])
        card.index = i
        out.append(card)
    return SimpleNamespace(devices=out)


def _page(branch, card):
    return _twin(branch, "per_card_kv").kv_page_tokens(ENTRY, "float16", "cuda:0", card, 1 << 34)


def _allocated(branch, page, positions):
    """The bytes the branch's own cache holds for `positions`."""
    if branch == "pytorch":
        import torch
        from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
        from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
        cache = PagedKVCache(KVCacheConfig(num_layers=3, num_kv_heads=4, k_head_dim=64, v_head_dim=32, dtype="float16",
                                           max_cache_len=positions, page_tokens=page, async_release=False), page, False)
        for layer in range(3):
            cache.update(layer, torch.zeros(1, 4, 5, 64, dtype=torch.float16), torch.zeros(1, 4, 5, 32, dtype=torch.float16))
        return sum(p.numel() * p.element_size() for pools in (cache.k_pools, cache.v_pools) for p in pools.values())
    from nbxtensor import DType
    from nbxtensor.memory import PagedKVCache
    cache = PagedKVCache(num_layers=3, num_kv_heads=4, k_head_dim=64, v_head_dim=32, max_cache_len=positions,
                         dtype=DType.float16, page_tokens=page, async_release=False)
    cache.capacity = cache.max_cache_len                     # what a first step gives its pools, whose memory is a card's
    return cache.pages_per_sequence * page * TOKEN


@BRANCHES
@pytest.mark.parametrize("beyond", (0, 1, -1))
def test_the_bytes_priced_are_the_bytes_the_cache_allocates(branch, beyond):
    profile = _profile(branch, 0)
    page = _page(branch, profile.devices[0])
    assert page > 1
    positions = 2 * page + beyond
    priced = _twin(branch, "per_card_kv").kv_paged_bytes(positions, TOKEN, ENTRY, "float16", {"cuda:0"}, profile, 1 << 34)
    assert priced == _allocated(branch, page, positions)


@BRANCHES
def test_the_largest_page_among_the_cache_s_own_cards_prices_it(branch, monkeypatch):
    pkv, profile = _twin(branch, "per_card_kv"), _profile(branch, 0, 1, 2)
    monkeypatch.setattr(pkv, "kv_page_tokens", lambda entry, dtype, device, spec, room, quant:
                        {0: 64, 1: 256, 2: 1024}[spec.index])
    def price(cards):
        return pkv.kv_paged_bytes(300, TOKEN, ENTRY, "float16", cards, profile, 1 << 34)
    assert price({"cuda:0"}) == 320 * TOKEN
    assert price({"cuda:0", "cuda:1"}) == 512 * TOKEN        # card 2 holds no layer of this decoder
    assert price({"cpu", "cuda:0"}) == 320 * TOKEN           # a unified pool: the host beside its card
    assert price({"cpu"}) == price(None) == 300 * TOKEN


@BRANCHES
def test_a_card_the_profile_does_not_state_is_refused_by_name(branch):
    with pytest.raises(RuntimeError, match=r"the decode cache on cuda:3 is priced in pages of its vendor file"):
        _twin(branch, "per_card_kv").kv_paged_bytes(300, TOKEN, ENTRY, "float16", {"cuda:3"}, _profile(branch, 0), 1 << 34)


@BRANCHES
def test_the_plan_records_whole_pages(branch, monkeypatch):
    solver, profile = _twin(branch, "solver"), _profile(branch, 0)
    s = solver.PrismSolver()
    for name, value in {"_kv_declared": ("lm", ENTRY), "_read_defaults": {"max_tokens": 32, "prompt_margin": 128},
                        "_kv_dtype": "float16", "_kv_token_bytes": TOKEN, "_max_context": None,
                        "_request_max_tokens": 32, "_request_prompt_rows": 300, "_prefill_chunk": (None, "unit")}.items():
        monkeypatch.setattr(s, name, lambda *a, _v=value, **k: _v)
    s._serve_mode = False
    plan = s._compute_kv_cache_plan(SimpleNamespace(cache_path=None), 1 << 30, profile=profile, kv_devices={"cuda:0"})
    page = _page(branch, profile.devices[0])
    assert plan.max_cache_len % page                         # a request that ends inside a page
    assert plan.memory_bytes == _allocated(branch, page, plan.max_cache_len) > plan.max_cache_len * TOKEN


def _sized(branch, monkeypatch, room_of, asked=4096):
    """(plan, page, room) of a run that asks `asked` positions, its cache sized in `room_of(page)` positions of room."""
    solver, profile = _twin(branch, "solver"), _profile(branch, 0)
    s = solver.PrismSolver()
    for name, value in {"_kv_declared": ("lm", ENTRY), "_read_defaults": {"max_tokens": asked, "prompt_margin": 128},
                        "_kv_dtype": "float16", "_kv_token_bytes": TOKEN, "_max_context": None,
                        "_request_max_tokens": 32, "_request_prompt_rows": 0, "_prefill_chunk": (None, "unit")}.items():
        monkeypatch.setattr(s, name, lambda *a, _v=value, **k: _v)
    s._serve_mode = False
    page = _page(branch, profile.devices[0])
    room = room_of(page) * TOKEN
    return s._compute_kv_cache_plan(SimpleNamespace(cache_path=None), room, profile=profile, kv_devices={"cuda:0"}), page, room


@BRANCHES
@pytest.mark.parametrize("beyond", (0, 1, -1))
def test_a_cache_cut_to_the_room_left_never_allocates_past_it(branch, monkeypatch, beyond):
    """A cache that takes all the room left ended inside a page and its last page passed the room (24 MB over on a
    decoder of 38349 positions): its own plan was then refused by the card it was sized for."""
    from neurobrix.core.state.price import kv_min_tokens
    pages = lambda page: kv_min_tokens(32, 128, False) // page + 3
    plan, page, room = _sized(branch, monkeypatch, lambda page: pages(page) * page + beyond)
    assert plan.memory_bytes <= room
    assert plan.max_cache_len == (pages(page) - (beyond < 0)) * page     # and no whole page of the room is left unused


@BRANCHES
def test_the_room_s_pages_never_cut_the_minimum_a_request_needs(branch, monkeypatch):
    from neurobrix.core.state.price import kv_min_tokens
    floor = kv_min_tokens(32, 128, False)
    plan, page, _room = _sized(branch, monkeypatch, lambda page: floor)
    assert floor % page and plan.max_cache_len == floor
