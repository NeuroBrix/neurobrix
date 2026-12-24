"""The decode cache of a decoder whose weights are dealt over two cards is sized against the card that holds it.

Under `weight_sharding` the decoder's weightless ops - the cache's appends and reads - run on its first card
(`RuntimeFactory._extract_device`), so the whole cache lives there. Three counts were wrong in turn:

* the check summed the room of every card the decoder's files sit on: Qwen3-Coder-30B-A3B on two V100-32GB (Triton
  engine, 2026-11-11) was planned with a 3 084 MB cache beside 29 016 MB of weights on the first card and ran out of
  memory at layer 43 of its first prefill;
* the cache was granted from the whole rung, not from the part a dealt component may hold: the PyTorch engine ran out
  of memory at 31.7 GB on that plan;
* a routed layer's experts are brought together on one card, and the map is then keyed by TENSOR
  (`colocate_moe_weight_shards`). Looked up by weight file it answered that the first card held nothing, and 24 576 MB
  of cache was granted beside 28.8 GB of weights (2026-12-24).

What this test would do if the code were wrong: the first card's weights and the cache planned beside them exceed what
a dealt component may hold there - RED."""
import importlib

import pytest

from neurobrix.nbx import NBXContainer
from tests.unit.prism._pinned_machine import container_root, pin_dedicated_card, pin_host, pin_no_calibration

MODEL = "Qwen3-Coder-30B-A3B-Instruct"
PROFILE = "v100-32g-x2-nvlink"           # the committed profile: two V100-SXM2-32GB
# each branch's solver on the request that scores the dealt candidate: the Triton engine's own budget refuses the split
BRANCHES = [("pytorch", "compiled"), ("triton", "compiled")]


def _solver(branch):
    prism = importlib.import_module(f"neurobrix.{branch}.prism")
    return prism, importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver


@pytest.mark.parametrize("branch,mode", BRANCHES)
def test_a_dealt_plan_keeps_its_weights_and_its_cache_within_each_card(monkeypatch, branch, mode):
    """Whatever plan wins, the dealt candidate the solver scored holds its first card's weights and its cache."""
    pin_host(monkeypatch, 257530, 200000, "an idle rack host")
    pin_dedicated_card(monkeypatch, 32501, 306, "a dedicated V100-32GB as its runtime reads it")
    pin_no_calibration(monkeypatch)
    prism, Solver = _solver(branch)
    load_profile = importlib.import_module(f"neurobrix.{branch}.prism.loader").load_profile
    seen = []
    real = Solver._candidate_cache

    def watched(self, strat_name, strat_allocs, strat_devices, container, component_memory, profile):
        out = real(self, strat_name, strat_allocs, strat_devices, container, component_memory, profile)
        if strat_name == "weight_sharding":
            sizes = {k: v for k, v in self._parse_blocks(container, "model")["key_sizes"].items()}
            sizes.update(container.get_shard_sizes()["model"])
            smap = strat_allocs["model"][1]
            first = strat_allocs["model"][0].split(":", 1)[1].split(",")[0]
            assert set(smap) <= set(sizes), "a map keyed by neither weight file nor tensor"
            stored = sum(sizes[k] for k, d in smap.items())
            share = sum(sizes[k] for k, d in smap.items() if d == first) / stored
            card = next(d for d in strat_devices if d.device_string == first)
            held = component_memory["model"].weight_bytes * share / 2**20
            seen.append((held, out[0].memory_mb if out[0] is not None else 0.0, self._dealt_usable_mb(card)))
        return out

    monkeypatch.setattr(Solver, "_candidate_cache", watched)
    c = NBXContainer.load(str(container_root(MODEL)))
    Solver().solve_smart(c, load_profile(PROFILE), prism.InputConfig(batch_size=1, seq_len=17, max_tokens=40,
                                                                     decode_tokens=40), mode=mode)
    assert seen, "no dealt candidate was scored: this request proves nothing"
    for held, cache, usable in seen:
        assert held > 0, "the first card is counted as holding nothing"
        assert held + cache <= usable + 1, (f"the first card holds {held:,.0f} MB of the decoder and is given a "
                                            f"{cache:,.0f} MB cache: over the {usable:,.0f} MB it may hold")


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_map_keyed_by_tensor_is_weighed_as_one_keyed_by_file(branch):
    share = importlib.import_module(f"neurobrix.{branch}.prism.fgp_sequential").dealt_weight_share

    class Files:
        @staticmethod
        def get_shard_sizes():
            return {"model": {"a.safetensors": 300, "b.safetensors": 100}}

    keys = {"w.0": 100, "w.1": 200, "w.2": 100}
    by_file = {"a.safetensors": "cuda:0", "b.safetensors": "cuda:1"}
    by_tensor = {"w.0": "cuda:0", "w.1": "cuda:0", "w.2": "cuda:1"}
    assert share(Files, "model", by_file, keys, "cuda:0") == pytest.approx(0.75)
    assert share(Files, "model", by_tensor, keys, "cuda:0") == pytest.approx(0.75)


@pytest.mark.parametrize("branch,mode", BRANCHES)
def test_a_growth_measured_on_one_card_does_not_lift_the_reserve_of_a_dealt_plan(branch, mode):
    from types import SimpleNamespace
    _, Solver = _solver(branch)
    s = Solver()
    s._mode = mode
    s._usable_mb = lambda dev: 31953.0
    s._effective_capacity_mb = lambda dev: 31953.0
    assert s._dealt_usable_mb(None) == pytest.approx(31953.0 * s.whole_component_fraction)
    words = s._stated_margin("weight_sharding", SimpleNamespace(memory_mb=32000))
    assert words[0] == pytest.approx(32000 * (1 - s.whole_component_fraction), abs=1) and "several cards" in words[1]
