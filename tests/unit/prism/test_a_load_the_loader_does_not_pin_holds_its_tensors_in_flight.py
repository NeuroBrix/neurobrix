"""A compiled load onto a device the loader does not pin for holds the runs it reads, not the component read and
pinned; onto a card, its read buffers and pinned rings.

Measured 2026-10-12 on the M4 Pro (mq25 46b0a9b7, gate chain `results/apple_gate_mq25_rebuild8_2026_10_12/`):
PixArt-XL-2-1024-MS rebuilt stores its text encoder in float32 (18 GB). The native plan (mps, bf16,
eager) priced 50 170 MB of host, 32 740 MB of it "transient" = every component as read plus a pinned
copy at the plan's width, summed under eager - the CUDA rule (the caching host allocator keeps every
pinned block, pytorch#134332). The harness withheld the cell for hours; Sana-4K and Sana MultiLing
were refused at 31/32 GiB while their earlier native rows measured 2.6-7.2 GB of host peak.

The loader (core/io/weight_loader.py `_load_with_pinned_dma`, core/io/direct_safetensors.py) reads one shard per
worker (at most the workers, never more than the shards) by positioned reads, never a mapping, at most the load's
bound at a time (`core.workspace.direct_read_bound`: `io.direct_read_chunk_bytes`, 64 MiB here, never above the largest
tensor). Where it does not pin (anything but cuda/hip) a worker holds the run it reads - the bound, or a lone tensor
larger - and the tensor converted from it, moved and dropped: nothing outlives the load, so the passes do not add up
under eager. Onto a card a worker holds one read's buffer and a ring of `pinned_in_flight` pinned slots of the bound,
each at its power-of-two class in PyTorch's caching host allocator, twice where a worker reads more than one shard (a
ring of each smaller class may stay cached). The device copy is the device plan's (the unified `device` term).

Run: PYTHONPATH=src python -m pytest tests/unit/prism/test_a_load_the_loader_does_not_pin_holds_its_tensors_in_flight.py
"""
from types import SimpleNamespace as NS

import pytest

from neurobrix.pytorch.prism import host_footprint as H

MB = 1 << 20
DT = {"float16": 2, "bfloat16": 2, "float32": 4}


def _plan(loading, **comps):
    return NS(components={n: NS(device=d, dtype=t, shard_map={}) for n, (d, t) in comps.items()},
              component_memory={n: NS(weight_bytes=0, activation_bytes=0, overhead_bytes=0) for n in comps},
              loading_mode=loading)


def _block(k):
    return k.startswith("block.")


# text encoder: 4 shards of 400 MB, its largest tensors 250, 200, 100 MB; transformer: one 300 MB shard
KEYS = {"te": {"embed": 250 * MB, "block.0.w": 200 * MB, "block.1.w": 100 * MB,
               **{f"block.{i}.x": 50 * MB for i in range(2, 23)}},
        "tr": {"block.0.w": 120 * MB, "block.1.w": 180 * MB}}
SHARDS = {"te": {f"s{i}": 400 * MB for i in range(4)}, "tr": {"s0": 300 * MB}}
STORED = {"te": {"float32"}, "tr": {"bfloat16"}}


def _price(device, loading="eager", workers=2):
    plan = _plan(loading, te=(device, "bfloat16"), tr=(device, "bfloat16"))
    return H.host_footprint(plan, KEYS, SHARDS, "compiled", None, DT, _block, STORED,
                            load_workers=workers, pinned_in_flight=4)


def test_an_mps_load_holds_the_runs_it_reads_and_their_conversions():
    # te: 2 workers (of 4 shards) -> the 2 largest tensors, each a lone run larger than the 64 MiB bound, as read and
    #     converted (fp32 -> bf16: 250 + 125, 200 + 100); tr: one shard, one worker: 180, no conversion.
    te = (250 + 125) * MB + (200 + 100) * MB
    tr = 180 * MB
    f = _price("mps:0")
    assert f["transient_bytes"] == max(te, tr), (f["transient_bytes"] / MB, te / MB)


def test_nothing_outlives_an_mps_load_so_eager_takes_the_largest():
    assert _price("mps:0", "eager")["transient_bytes"] == _price("mps:0", "lazy")["transient_bytes"]


def test_the_cuda_rule_is_each_worker_s_read_and_pinned_ring():
    # The bound: 64 MiB (`io.direct_read_chunk_bytes`, under every largest tensor), a pinned class of 64 MiB. te: 2
    # workers of 4 shards, each a read of the bound + 4 slots, twice (a worker reads two shards); tr: one shard, one
    # worker, 4 slots once. Under eager the two loads add up.
    te = 2 * (64 + 4 * 2 * 64) * MB
    tr = (64 + 4 * 64) * MB
    assert _price("cuda:0")["transient_bytes"] == te + tr


def test_a_bound_under_the_read_size_is_priced_at_its_pinned_class():
    # tr's largest tensor 3 MB: the bound 3 MB (a multiple of 4096 already), its pinned class 4 MiB.
    keys = {"tr": {"block.0.w": 3 * MB, "block.1.w": 1 * MB}}
    plan = _plan("eager", tr=("cuda:0", "bfloat16"))
    f = H.host_footprint(plan, keys, {"tr": {"s0": 4 * MB}}, "compiled", None, DT, _block, {"tr": {"bfloat16"}},
                         load_workers=8, pinned_in_flight=2)
    assert f["transient_bytes"] == 3 * MB + 2 * 4 * MB
    assert H.pinned_class(3 * MB) == 4 * MB and H.pinned_class(4 * MB) == 4 * MB and H.pinned_class(1) == 1


def test_the_configured_read_size_sets_the_bound():
    keys = {"tr": {"block.0.w": 100 * MB}}
    plan = _plan("eager", tr=("cuda:0", "float16"))
    f = H.host_footprint(plan, keys, {"tr": {"s0": 100 * MB}}, "compiled", None, DT, _block, {"tr": {"float16"}},
                         load_workers=1, pinned_in_flight=2, read_chunk_bytes=16 * MB)
    assert f["transient_bytes"] == (16 + 2 * 16) * MB


def test_a_run_never_passes_its_shard_where_the_rounded_bound_would():
    # tr: one shard of 3000 bytes, tensors of 2000 and 1000: the bound rounds up to 4096 (DIRECT_READ_ALIGN), past the
    # shard; the run read is the shard's 3000 bytes, never the bound's 4096 (no conversion: stored as held).
    keys = {"tr": {"block.0.w": 2000, "block.1.w": 1000}}
    plan = _plan("eager", tr=("mps:0", "bfloat16"))
    f = H.host_footprint(plan, keys, {"tr": {"s0": 3000}}, "compiled", None, DT, _block, {"tr": {"bfloat16"}},
                         load_workers=2, pinned_in_flight=4)
    assert f["transient_bytes"] == 3000, f["transient_bytes"]


def test_an_mps_load_without_its_workers_is_refused_by_name():
    with pytest.raises(ValueError, match="te.*loader workers"):
        _price("mps:0", workers=0)


def test_a_streamed_cuda_component_still_adds_up_under_eager():
    """The Dell, 2026-10-12 15:26: the change must leave every pinning load's price as it was. Under eager two
    streamed CUDA components' passes were summed; they stay summed (only a load the loader does not pin for
    leaves the sum). Injection: streamed pinning passes priced as max(...) -> RED."""
    keys = {"lm": {"block.0.w": 100 * MB, "block.1.w": 100 * MB}, "te": {"block.0.w": 50 * MB, "block.1.w": 50 * MB}}
    shards = {"lm": {"s0": 200 * MB}, "te": {"s0": 100 * MB}}
    loads = {"lm": [{"block.0.w"}, {"block.1.w"}], "te": [{"block.0.w"}, {"block.1.w"}]}
    kw = dict(load_workers=1, pinned_in_flight=1)

    def price(*names):
        plan = _plan("eager", **{n: ("cuda:0", "float16") for n in names})
        return H.host_footprint(plan, {n: keys[n] for n in names}, {n: shards[n] for n in names}, "compiled", None,
                                DT, _block, {n: {"float16"} for n in names},
                                streamed_loads={n: loads[n] for n in names}, **kw)["transient_bytes"]
    assert price("lm", "te") == price("lm") + price("te"), (price("lm", "te") / MB, price("lm") / MB, price("te") / MB)
