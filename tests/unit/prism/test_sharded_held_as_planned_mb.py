"""A multi-GPU sharded component holds only its own shard on each card, and block spills honor act_reserve_mb.

In `_held_as_planned_mb`, a `pipeline_parallel` component whose `shard_map` spans >=2 cards fell through to
`_whole_component_mb`, charging 100% of the component weights onto each card (e.g. Wan2.1-I2V-14B-480P: 31 271 MB
weights + 2 496 MB activations = 33 767 MB on cuda:0 > 32 192 MB execution door on 2x V100-32GB).
Similarly, `_place_block_across_gpus` checked `d.can_fit(total_key)` without `act_reserve_mb`, letting key spills
erode the activation reserve guarded by `place_component_fgp_sequential`."""
from __future__ import annotations

import importlib
import importlib.util
from types import SimpleNamespace

import pytest

MB = 1024 * 1024
BRANCHES = ["triton"] + (
    ["pytorch"]
    if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("neurobrix.pytorch") is not None
    else []
)


def _solver(branch: str, key_sizes: dict[str, int]):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = mod.PrismSolver()
    s._mode = "triton" if branch == "triton" else "compiled"
    s._parse_blocks = lambda c, n: {"key_sizes": key_sizes}
    s._get_component_dtype = lambda c, n: "float16"
    s._live_activation_mb = lambda mem, dev=None: mem.activation_mb
    return s, mod


def _dev(name: str, capacity_mb: float = 32192.0, used_mb: float = 0.0):
    class _FakeDev:
        def __init__(self):
            self.device_string = name
            self.capacity_mb = capacity_mb
            self.used_mb = used_mb
            self.components: list[str] = []

        @property
        def free_mb(self) -> float:
            return self.capacity_mb - self.used_mb

        def can_fit(self, mb: float) -> bool:
            return self.used_mb + mb <= self.capacity_mb

        def get_cost_multiplier(self, dtype: str) -> float:
            return 1.0

        def get_real_block_size(self, mb: float, dtype: str) -> float:
            return mb

    return _FakeDev()


@pytest.mark.parametrize("keyed_by", ["tensor", "file"])
@pytest.mark.parametrize("branch", BRANCHES)
def test_sharded_component_held_as_planned_charges_per_card_share(branch: str, keyed_by: str):
    key_sizes = {"blocks.0.w": int(15635 * MB), "blocks.1.w": int(15636 * MB)}
    files = {"part-0.safetensors": int(15635 * MB), "part-1.safetensors": int(15636 * MB)}
    s, mod = _solver(branch, key_sizes)
    container = SimpleNamespace(get_shard_sizes=lambda: {"transformer": files})
    alloc = mod.ComponentAllocation(
        name="transformer",
        devices=["cuda:0", "cuda:1"],
        dtype="float16",
        memory_mb=0.0,
        architecture="volta",
        vendor="nvidia",
        strategy="pipeline_parallel",
        shard_map=dict(zip(key_sizes if keyed_by == "tensor" else files, ("cuda:0", "cuda:1"))),
    )
    mem = mod.ComponentMemory(
        component_name="transformer",
        weight_bytes=int(31271 * MB),
        activation_bytes=int(2496 * MB),
        overhead_bytes=0,
    )
    d0, d1 = _dev("cuda:0"), _dev("cuda:1")
    held0 = s._held_as_planned_mb(container, "transformer", mem, d0, alloc)
    held1 = s._held_as_planned_mb(container, "transformer", mem, d1, alloc)
    assert held0 == pytest.approx(15635.0 + 2496.0, rel=1e-4)
    assert held1 == pytest.approx(15636.0 + 2496.0, rel=1e-4)
    assert held0 <= 32192.0 and held1 <= 32192.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_sharded_component_uniform_fallback_when_container_absent(branch: str):
    s, mod = _solver(branch, {})
    alloc = mod.ComponentAllocation(
        name="transformer",
        devices=["cuda:0", "cuda:1"],
        dtype="float16",
        memory_mb=0.0,
        architecture="volta",
        vendor="nvidia",
        strategy="pipeline_parallel",
        shard_map={"k0": "cuda:0", "k1": "cuda:1"},
    )
    mem = mod.ComponentMemory(
        component_name="transformer",
        weight_bytes=int(20000 * MB),
        activation_bytes=int(1000 * MB),
        overhead_bytes=0,
    )
    held0 = s._held_as_planned_mb(None, "transformer", mem, _dev("cuda:0"), alloc)
    assert held0 == pytest.approx(10000.0 + 1000.0, rel=1e-4)


@pytest.mark.parametrize("branch", BRANCHES)
def test_place_block_across_gpus_honors_act_reserve_mb(branch: str):
    s, _ = _solver(branch, {})
    key_sizes = {"k0": int(4000 * MB), "k1": int(4000 * MB)}
    # 10 000 MB card with 4 000 MB used -> 6 000 MB free.
    # total_key = (4000 + 0) * 1.05 = 4200 MB. With act_reserve_mb=2500 MB -> 6700 > 6000 -> must refuse.
    d0 = _dev("cuda:0", capacity_mb=10000.0, used_mb=4000.0)
    d1 = _dev("cuda:1", capacity_mb=10000.0, used_mb=4000.0)
    assert s._place_block_across_gpus("t", 0, ["k0", "k1"], key_sizes, 0.0, [d0, d1], "float16", act_reserve_mb=2500.0) is None
    # With act_reserve_mb=1500 MB -> 4200 + 1500 = 5700 <= 6000 -> fits 1 key per card.
    d0 = _dev("cuda:0", capacity_mb=10000.0, used_mb=4000.0)
    d1 = _dev("cuda:1", capacity_mb=10000.0, used_mb=4000.0)
    placed = s._place_block_across_gpus("t", 0, ["k0", "k1"], key_sizes, 0.0, [d0, d1], "float16", act_reserve_mb=1500.0)
    assert placed == {"k0": "cuda:0", "k1": "cuda:1"}


@pytest.mark.parametrize("branch", BRANCHES)
def test_fgp_sequential_forwards_act_reserve_mb_to_place_block_fn(branch: str):
    fgp = importlib.import_module(f"neurobrix.{branch}.prism.fgp_sequential")
    seen_reserve: list[float] = []

    def _spy(comp_name, bnum, bkeys, scaled_ks, act_per_block, fresh, model_dtype, act_reserve_mb=0.0):
        seen_reserve.append(act_reserve_mb)
        return {k: fresh[0].device_string for k in bkeys}

    # Single oversized block that cannot fit whole on one 10 000 MB card (9 500 + 1 000 reserve > 10 000)
    # so place_component_fgp_sequential falls back to place_block_fn.
    blocks = {
        "blocks": {0: ["b0.k0", "b0.k1"]},
        "block_sizes": {0: 9500.0},
        "non_block_mb": 0.0,
        "non_block_keys": [],
        "key_sizes": {"b0.k0": int(4750 * MB), "b0.k1": int(4750 * MB)},
    }
    mem = SimpleNamespace(weight_mb=9500.0, activation_mb=1000.0)
    d0, d1 = _dev("cuda:0", capacity_mb=10000.0), _dev("cuda:1", capacity_mb=10000.0)
    res = fgp.place_component_fgp_sequential("t", mem, blocks, [d0, d1], "float16", 0.95, _spy)
    assert res is not None
    assert seen_reserve == [1000.0]
