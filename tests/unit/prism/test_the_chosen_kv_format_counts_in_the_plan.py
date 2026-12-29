"""The KV format the user chose (`--kv-quant`) is the one Prism counts: a cache in 8 bits is granted about twice the
positions of a 16-bit one in the same memory, and one in 4 bits about four times.

Until 2026-12-29 the option reached the cache and not the plan: every format was priced as the model's own dtype, so a
user who chose 8 bits was granted the positions of 16.

What this test does if the code is wrong: the plan cells fail when a solver prices the cache without the request's
format (each format is granted the same positions) or does not say which format it priced; the tensor cells fail when
the price of a position leaves the bytes the branch's own cache allocates for it (scales and zero points included); the
7B cells fail when the format is lost between the command line and `solve()`.
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace as NS

import pytest

from neurobrix.core.state.price import kv_row_bytes, kv_token_bytes
from tests.unit.prism._pinned_machine import (V100_16GB, container_root, no_door, pin_dedicated_card, pin_host,
                                              pin_no_calibration, profile)

FORMATS = ("none", "int8", "fp8", "int4_asymmetric")
BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
MODEL = "Qwen2.5-Coder-7B-Instruct"
ENTRY = {"layers": 32, "kv_heads": 4, "k_dim": 256, "v_dim": 256}
ROOM = 1024 ** 3


def _itemsize(branch):
    if branch == "pytorch":
        from neurobrix.pytorch.torch_dtypes import itemsize
    else:
        from nbxtensor.dtype.itemsize import itemsize
    return itemsize


def _cache_plan(branch, kv_quant, window=131072):
    """The cache a branch's own `_compute_kv_cache_plan` sizes in ROOM bytes for a served request in `kv_quant`."""
    module = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = module.PrismSolver.__new__(module.PrismSolver)
    s._serve_mode = s._serve_requested = True
    s._mode = "triton" if branch == "triton" else "compiled"
    s._input_config = NS(kv_quant=kv_quant, max_context=None, seq_len=0)
    s._lm_component_name = "model.language_model"
    s._read_defaults = lambda c: {"max_tokens": None, "prompt_margin": 128}
    s._max_context = lambda: None
    s._kv_declared = lambda c: ("model.language_model", dict(ENTRY, window=window))
    s._kv_dtype = lambda d: "float16"
    s._kv_sequences = lambda c: 1
    s._request_max_tokens = lambda *a, **k: None
    s._request_prompt_rows = lambda *a, **k: 0
    return s._compute_kv_cache_plan(NS(cache_path=None), ROOM)


@BRANCHES
def test_the_same_memory_holds_the_positions_of_the_chosen_format(branch):
    plans = {f: _cache_plan(branch, f) for f in FORMATS}
    for f, plan in plans.items():
        assert plan.kv_quant == f, "the plan says the format it priced"
        a_position = kv_token_bytes(ENTRY, "float16", 1, _itemsize(branch), f)
        assert plan.max_cache_len * a_position <= ROOM < (plan.max_cache_len + 256) * a_position, (f, plan)
    held = {f: p.max_cache_len for f, p in plans.items()}
    assert 1.9 < held["int8"] / held["none"] <= 2.0, held
    assert held["fp8"] == held["int8"], held
    assert 3.7 < held["int4_asymmetric"] / held["none"] <= 4.0, held


@BRANCHES
def test_a_smaller_format_never_passes_the_window_of_the_model(branch):
    assert _cache_plan(branch, "int4_asymmetric", window=9000).max_cache_len <= 9000


def _layers(pools):
    return list(pools.values() if isinstance(pools, dict) else pools or [])


def _pytorch_bytes_per_position(kv_quant):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
    cache = PagedKVCache(KVCacheConfig(num_layers=2, num_kv_heads=2, k_head_dim=16, v_head_dim=32, max_cache_len=32,
                                       dtype="float16", initial_cache_len=16, page_tokens=8, kv_quant=kv_quant),
                         page_tokens=8, async_release=False)
    for layer in range(2):
        cache.update(layer, torch.randn(1, 2, 10, 16, dtype=torch.float16),
                     torch.randn(1, 2, 10, 32, dtype=torch.float16))
    pools = [p for name in ("k_pools", "v_pools", "k_scales", "v_scales", "k_zps", "v_zps")
             for p in _layers(getattr(cache, name)) if p is not None]
    positions = _layers(cache.k_pools)[0].shape[0] * 8
    return sum(p.numel() * p.element_size() for p in pools) / positions


def _triton_bytes_per_position(kv_quant, monkeypatch):
    from nbxtensor.dtype import DType
    from nbxtensor.dtype.itemsize import itemsize
    from nbxtensor.memory import paged_kv
    made = []

    def zeros(shape, dtype, device):
        n = itemsize(dtype.name if hasattr(dtype, "name") else str(dtype))
        for d in shape:
            n *= d
        made.append(n)
        return n
    monkeypatch.setattr(paged_kv, "_nt", NS(zeros=zeros))
    monkeypatch.setattr(paged_kv, "_gpu_backend", lambda: "cuda")
    cache = paged_kv.PagedKVCache(2, 2, 16, 32, 32, DType.float16, 8, False, kv_quant=kv_quant)
    for _ in range(2):
        cache._new_pools(3, 0)
    return sum(made) / (3 * 8)


@BRANCHES
@pytest.mark.parametrize("kv_quant", FORMATS)
def test_the_price_of_a_position_is_what_the_cache_allocates_for_it(branch, kv_quant, monkeypatch):
    held = (_pytorch_bytes_per_position(kv_quant) if branch == "pytorch"
            else _triton_bytes_per_position(kv_quant, monkeypatch))
    entry = {"layers": 2, "kv_heads": 2, "k_dim": 16, "v_dim": 32}
    assert kv_token_bytes(entry, "float16", 1, _itemsize(branch), kv_quant) == held


@BRANCHES
def test_an_odd_width_has_no_4_bit_row(branch):
    with pytest.raises(ValueError):
        kv_row_bytes(15, "float16", "int4_asymmetric", _itemsize(branch))


def _solved(monkeypatch, branch, kv_quant):
    """The 7B's cache on the rack's 16 GB card, from the command line's own arguments through `solve()`."""
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    from neurobrix.nbx import NBXContainer
    from neurobrix.pytorch.core.runtime.graph.sequence_graph import DISABLE_SWITCH
    root = str(container_root(MODEL))
    no_door(monkeypatch)
    pin_no_calibration(monkeypatch)
    pin_dedicated_card(monkeypatch, 16151, 306, "the rack's V100-16GB, nothing else on it")
    pin_host(monkeypatch, 257530, 230000, "the rack")
    monkeypatch.delenv(DISABLE_SWITCH, raising=False)
    c = NBXContainer.load(root)
    man = c.get_manifest() or {}
    argv = ["run", "--model", MODEL, "--prompt", "hello", "--max-tokens", "32000", "--kv-quant", kv_quant]
    solver = importlib.import_module(f"neurobrix.{branch}.prism").PrismSolver()
    if branch == "triton":
        from neurobrix.triton.prism import loader
        argv, hw, mode = argv + ["--triton"], profile(V100_16GB, loader=loader), "triton"
    else:
        hw, mode = profile(V100_16GB), "compiled"
    request = request_input_config(create_parser().parse_args(argv), man, man.get("family"), c.cache_path)
    return solver.solve(c, hw, request, mode=mode).kv_cache_plan


@BRANCHES
def test_the_7b_on_a_16_gb_card_is_granted_the_positions_of_the_format_asked_on_the_command_line(branch, monkeypatch):
    held = {}
    for f in ("none", "int8", "int4_asymmetric"):
        plan = _solved(monkeypatch, branch, f)
        assert plan.kv_quant == f
        held[f] = plan.max_cache_len
    assert held["int8"] > 1.7 * held["none"], held
    assert held["int4_asymmetric"] > held["int8"], held


@BRANCHES
def test_the_staging_buffer_is_priced_in_pages_of_the_chosen_format(branch):
    """A host tier's buffer holds whole pages: their bytes are the page's positions times a row of the format."""
    from types import SimpleNamespace
    P = importlib.import_module(f"neurobrix.{branch}.prism.per_card_kv")
    spec = importlib.import_module(f"neurobrix.{branch}.prism.loader").load_profile("v100-16g").devices[0]
    card = SimpleNamespace(device_string="cuda:0", spec=spec)
    entry = {"layers": 32, "kv_heads": 8, "k_dim": 128, "v_dim": 64}
    for f in ("none", "int8", "fp8", "int4_asymmetric"):
        kb, vb = P.kv_page_bytes(entry, "float16", card, 1 << 32, f)
        k_row, v_row = (kv_row_bytes(d, "float16", f, _itemsize(branch)) for d in (128, 64))
        assert kb % (8 * k_row) == 0 and kb // k_row == vb // v_row, f
