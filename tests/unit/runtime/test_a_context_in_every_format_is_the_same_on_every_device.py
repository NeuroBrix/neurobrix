"""A context kept in 8 or 4 bits holds the same bytes on the machine's accelerator as on the CPU, and its pages read,
spill to host memory, are parked and come back the same.

Until 2026-12-29 `--kv-quant fp8` raised a TypeError on Apple: Metal has no float8 tensor. The codes are held there as
the same E4M3FN bytes in uint8, written by `e4m3fn_bytes`.

What this test does if the code is wrong: the encoder cells fail on one byte that is not torch's own; the cache cells
fail when a format cannot be stored on a device, when a pool, a scale or a zero point differs from the CPU's, or when a
spilled or parked page comes back changed. The `held as uint8` device is the CPU storing fp8 as Metal does, so a
machine without Metal reads that path too.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from neurobrix.core.state.kv_tier import clone_spill_policy
from nbxtensor.memory.kv_host_pages import HostPages

from neurobrix.pytorch.core.flow import kv_quant as Q
from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
from neurobrix.pytorch.kv_host_tier import HostSpill

LAYERS, H, D, TPP = 2, 2, 16, 8
FORMATS = pytest.mark.parametrize("fmt", ["none", "int8", "fp8", "int4_asymmetric"])
AS_UINT8 = "cpu, held as uint8"
DEVICES = [AS_UINT8] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
ON_EACH_DEVICE = pytest.mark.parametrize("device", DEVICES)


def _bits(t):
    return None if t is None else (t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t).cpu()


def _held_as(monkeypatch, device):
    if device != AS_UINT8:
        return device
    monkeypatch.setattr(Q, "fp8_storage_dtype", lambda _device: torch.uint8)
    return "cpu"


def _every_edge():
    """Each code's value, each midpoint between two codes and the floats beside it, zeros, NaN, and random values."""
    codes = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    middle = (codes[1:] + codes[:-1]) / 2
    beside = [torch.nextafter(middle, torch.full_like(middle, s)) for s in (0.0, 1e9)]
    rand = torch.randn(200_000, generator=torch.Generator().manual_seed(1)) * torch.logspace(-6, 2, 200_000)
    x = torch.cat([codes, middle, *beside, rand.clamp(-448, 448)])
    return torch.cat([x, -x, torch.tensor([float("nan")])])


@pytest.mark.parametrize("device", ["cpu"] + DEVICES[1:])
def test_an_fp8_byte_is_the_one_torch_writes(device):
    x = _every_edge()
    assert torch.equal(Q.e4m3fn_bytes(x.to(device)).cpu(), x.to(torch.float8_e4m3fn).view(torch.uint8))


@ON_EACH_DEVICE
def test_an_fp8_byte_is_read_as_torch_reads_it(device, monkeypatch):
    codes = torch.arange(256, dtype=torch.uint8)
    want = codes.view(torch.float8_e4m3fn).float()
    got = Q.e4m3fn_floats(codes.to(_held_as(monkeypatch, device))).cpu()
    assert torch.equal(got.nan_to_num(-1.0), want.nan_to_num(-1.0)) and torch.equal(torch.isnan(got), torch.isnan(want))


def test_metal_holds_fp8_as_bytes_and_the_others_as_float8():
    assert Q.fp8_storage_dtype("mps") == torch.uint8 and Q.fp8_storage_dtype(torch.device("mps", 0)) == torch.uint8
    assert Q.fp8_storage_dtype("cpu") == Q.fp8_storage_dtype("cuda:1") == torch.float8_e4m3fn


@pytest.mark.parametrize("low,high", [(100.0, 101.0), (-101.0, -100.0), (7.0, 7.0), (-7.0, -7.0), (0.0, 0.0), (-3.0, 5.0), (-1.5, 13.5)])
def test_a_4_bit_row_far_from_zero_reads_back_within_half_a_step(low, high):
    row = torch.linspace(low, high, D)[None]
    codes, scale, zp = Q.quantize_kv_slot(row, "int4_asymmetric")
    back = Q.dequantize_kv_slot(codes, scale, zp, "int4_asymmetric", torch.float32)
    step = (max(high, 0.0) - min(low, 0.0)) / 15
    assert float((back - row).abs().max()) <= step * 0.5001 + 1e-6


def _cache(fmt, host_bytes=0):
    cfg = SimpleNamespace(num_layers=LAYERS, num_kv_heads=H, k_head_dim=D, v_head_dim=D, dtype="float16", kv_quant=fmt,
                          max_cache_len=128, initial_cache_len=16, ceiling_is_window=False)
    cache = PagedKVCache(cfg, page_tokens=TPP, async_release=False)
    if host_bytes:
        cache.card_pages, cache.host_spill = 2, HostSpill(LAYERS, H, D, D, host_bytes, dtype="float16", kv_quant=fmt)
    return cache


def _rows(n, seed):
    """Rows of one sign as well as of both: a 4-bit row's zero point then takes both ends of its range."""
    t = torch.randn(1, H, n, D, generator=torch.Generator().manual_seed(seed))
    t[:, :, 1::3] = t[:, :, 1::3].abs() + 2
    t[:, :, 2::3] = -t[:, :, 2::3].abs() - 2
    return t.half()


def _pools(cache):
    return [_bits(held.get(layer)) for layer in range(LAYERS) for held in
            (cache.k_pools, cache.v_pools, cache.k_scales, cache.v_scales, cache.k_zps, cache.v_zps)]


def _same(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert (a is None and b is None) or np.array_equal(np.asarray(a), np.asarray(b))


def _host_pages(cache):
    s = cache.host_spill
    return [np.asarray(a) for kept in (s.k, s.v, s.k_scales, s.v_scales, s.k_zps, s.v_zps) for a in kept]


@torch.inference_mode()
def _decode(cache, device, start, steps):
    out = []
    for i in range(start, start + steps):
        for layer in range(LAYERS):
            q, k, v = (_rows(1, 1000 * i + 10 * layer + j).to(device) for j in range(3))
            out.append(cache.decode(layer, q, k, v, 0.25).float().cpu())
    return torch.cat(out)


def _decoded(fmt, device):
    """A cache of two card pages that decoded 40 tokens: the cache, its pools, its host pages, and each step's answer."""
    cache = _cache(fmt, host_bytes=1 << 20)
    answers = _decode(cache, device, 0, 40)
    assert cache.spilled >= 3 * TPP
    return cache, _pools(cache), _host_pages(cache), answers


@ON_EACH_DEVICE
@FORMATS
def test_a_context_that_spills_holds_the_cpus_bytes_on_the_card_and_in_ram(fmt, device, monkeypatch):
    _, pools, host, answers = _decoded(fmt, "cpu")
    _, got_pools, got_host, got = _decoded(fmt, _held_as(monkeypatch, device))
    _same(got_pools, pools)
    _same(got_host, host)
    assert torch.allclose(got, answers, rtol=2e-3, atol=4e-3)


@ON_EACH_DEVICE
@FORMATS
def test_a_decode_branch_cloned_from_a_spilled_context_answers_as_its_source(fmt, device, monkeypatch):
    device = _held_as(monkeypatch, device)
    source, _, host, _ = _decoded(fmt, device)
    clone = _cache(fmt)
    clone_spill_policy(source, clone)
    clone.copy_from(source)
    _same(_host_pages(clone), host)
    # A clone writes the source's card pages again from the rows it reads: one float16 step for 4 bits, none for the others.
    drift = (_decode(clone, device, 40, 12) - _decode(source, device, 40, 12)).abs().max()
    assert drift <= (2e-3 if fmt == "int4_asymmetric" else 0)


@ON_EACH_DEVICE
@FORMATS
def test_a_parked_context_comes_back_bit_for_bit(fmt, device, monkeypatch):
    device = _held_as(monkeypatch, device)
    cache = _cache(fmt)
    with torch.inference_mode():
        for layer in range(LAYERS):
            cache.update(layer, _rows(24, layer).to(device), _rows(24, 50 + layer).to(device))
    want = [t.clone() for layer in range(LAYERS) for t in cache.get_cache(layer)]
    host = HostPages.fixed(3, *cache.tier_layout(), pinned=False)
    cache.tier_offload(cache.tables[0].pages[:3], host, [2, 0, 1])
    cache.clear()
    with torch.inference_mode():
        for layer in range(LAYERS):
            cache.update(layer, torch.ones(1, H, 40, D).half().to(device), torch.ones(1, H, 40, D).half().to(device))
    cache.truncate(0)
    cache.tier_resume(24)
    cache.tier_restore(host, [2, 0, 1], cache.tables[0].pages[:3])
    assert all(torch.equal(a, b) for a, b in zip([t for layer in range(LAYERS) for t in cache.get_cache(layer)], want))
