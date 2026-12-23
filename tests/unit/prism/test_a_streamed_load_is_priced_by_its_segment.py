"""A component the compiled engine STREAMS is priced by what one load holds, not by the whole component.

deepseek-moe-16b-chat forced to layer_streaming on V100 (2026-10-10): the whole-component rule priced
61 670 MB of loading, where the mapped reader of the day held RssFile 9.4-14.7 GB. The direct reader
(core/io/direct_safetensors.py) maps nothing: a load holds, per worker (one shard each), one read of at most
the bound (`io.direct_read_chunk_bytes`, never above the largest tensor) and a ring of `pinned_in_flight`
pinned slots of the bound at its power-of-two class, twice where a worker reads more than one shard; a
conversion adds nothing on the host (of the stored width on the card, of another width into the slot).
Injection: the whole component priced for a streamed one -> the first test goes red.
"""
from types import SimpleNamespace as NS

import pytest

from neurobrix.pytorch.prism import host_footprint as H

MB = 1 << 20
DT = {"float16": 2, "bfloat16": 2, "float32": 4}


def _plan():
    return NS(components={"lm": NS(device="cuda:0", dtype="float16", shard_map={})},
              component_memory={"lm": NS(weight_bytes=0, activation_bytes=0, overhead_bytes=0)},
              loading_mode="lazy")


# 10 blocks of 4 tensors of 10 MB, an embedding of 50 MB, in 5 shards of 90 MB
KEYS = {f"block.{b}.w{i}": 10 * MB for b in range(10) for i in range(4)}
KEYS["embed.w"] = 50 * MB
SHARDS = {f"s{i}": 90 * MB for i in range(5)}
SEGMENTS = [{f"block.{b}.w{i}" for b in range(0, 6) for i in range(4)} | {"block.0.inv_freq"},
            {f"block.{b}.w{i}" for b in range(6, 10) for i in range(4)}]


def _price(workers, in_flight, stored="float16", shards=SHARDS):
    return H.host_footprint(_plan(), {"lm": KEYS}, {"lm": shards}, None, DT,
                            {"lm": {stored}}, streamed_loads={"lm": SEGMENTS},
                            load_workers=workers, pinned_in_flight=in_flight)["transient_bytes"]


def test_a_load_holds_a_read_and_a_ring_not_its_segment():
    # the bound: the 50 MB embedding (the largest tensor, under the 64 MiB read size), pinned at 64 MiB; one worker
    # on one shard: a read of the bound + 1 slot - never the 240 MB segment
    assert _price(1, 1, shards={"s0": 400 * MB}) == (50 + 64) * MB


def test_a_worker_reading_more_than_one_shard_is_priced_two_rings():
    # 2 workers over 5 shards: each a read of the bound + 1 slot, twice (a ring of a smaller class may stay cached)
    assert _price(2, 1) == 2 * (50 + 2 * 64) * MB


@pytest.mark.parametrize("stored", ["bfloat16", "float32"])
def test_a_conversion_adds_nothing_on_the_host(stored):
    # bf16 -> fp16 converts on the card, fp32 -> fp16 on the host straight into the slot
    assert _price(1, 1, stored=stored, shards={"s0": 400 * MB}) == _price(1, 1, shards={"s0": 400 * MB})


def test_a_segment_in_another_key_space_is_refused():
    with pytest.raises(ValueError, match="another key space"):
        H.host_footprint(_plan(), {"lm": KEYS}, {"lm": SHARDS}, None, DT,
                         {"lm": {"float16"}}, streamed_loads={"lm": [{"model.layers.0.w"}]},
                         load_workers=1, pinned_in_flight=1)


def test_a_streamed_component_without_the_loader_figures_is_refused():
    with pytest.raises(ValueError, match="no loader workers"):
        _price(0, 1)


def test_a_component_whose_every_weight_is_held_by_another_loads_nothing():
    """Ming's image denoiser: its file holds constants, its index no weight; an index that is absent is still refused."""
    def price(sizes):
        return H.host_footprint(_plan(), sizes, {"lm": SHARDS, "tied": {"constants": 432 * MB}}, None, DT, {"lm": {"float16"}},
                                streamed_loads={"lm": SEGMENTS}, load_workers=1, pinned_in_flight=1)["transient_bytes"]
    assert price({"lm": KEYS, "tied": {}}) == _price(1, 1)
    with pytest.raises(ValueError, match="tied is streamed and the weights index sizes none"):
        price({"lm": KEYS})
