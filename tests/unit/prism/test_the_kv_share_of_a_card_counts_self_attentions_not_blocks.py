"""The KV cache of a decoder dealt over several cards lives where its self-attentions run, not where its blocks are.

A hybrid decoder keeps a KV cache in some of its blocks only (Qwen3.8: 16 of 64, the others are recurrent). Prism
charged each card `blocks on the card / all blocks` of the cache: a card holding 28 blocks and 10 of the 16
self-attentions was charged 43.75 % of the cache and received 62.5 % of it, and the next request ran out of memory
(2026-12-28). A decoder with one self-attention in each block keeps the plan it had."""
import importlib
from types import SimpleNamespace

import pytest

from neurobrix.core.flow import decoder_kv

MB = 1024 * 1024
BRANCHES = ["pytorch", "triton"]
N, BLOCK_MB, KV_MB, CARD_MB = 8, 1000.0, 4000.0, 6000.0
FIRST_HALF = {i: 1 for i in range(4)}      # the self-attentions of the hybrid: blocks 0 to 3 of 8


def _key(i):
    return f"model.layers.{i}.w"


def _blocks(layers):
    return {"blocks": {i: [_key(i)] for i in range(N)}, "block_sizes": {i: BLOCK_MB for i in range(N)},
            "kv_layers": layers, "non_block_mb": 0.0, "non_block_keys": [],
            "key_sizes": {_key(i): int(BLOCK_MB * MB) for i in range(N)}}


def _sdpa(q, k, v, out):
    return {"op_type": "aten::scaled_dot_product_attention", "input_tensor_ids": [q, k, v], "output_tensor_ids": [out]}


def _mm(x, w, out):
    return {"op_type": "aten::mm", "input_tensor_ids": [x, w], "output_tensor_ids": [out]}


def _hybrid_graph():
    """Block 0 recurrent; block 1 self-attention; block 2 cross-attention; block 3 self-attention on the keys of 1."""
    w = "param::model.layers.{}.{}".format
    return {"input_tensor_ids": ["input::input_ids", "input::encoder_hidden_states"], "ops": {
        "embed": {"op_type": "aten::embedding", "input_tensor_ids": ["param::embed.weight", "input::input_ids"], "output_tensor_ids": ["h0"]},
        "r0": _mm("h0", w(0, "mix.weight"), "h1"),
        "q1": _mm("h1", w(1, "q.weight"), "q1"), "k1": _mm("h1", w(1, "k.weight"), "k1"), "v1": _mm("h1", w(1, "v.weight"), "v1"),
        "view1": {"op_type": "aten::view", "input_tensor_ids": ["q1"], "output_tensor_ids": ["q1v"]},
        "a1": _sdpa("q1v", "k1", "v1", "h2"),
        "q2": _mm("h2", w(2, "q.weight"), "q2"),
        "k2": _mm("input::encoder_hidden_states", w(2, "k.weight"), "k2"),
        "v2": _mm("input::encoder_hidden_states", w(2, "v.weight"), "v2"),
        "a2": _sdpa("q2", "k2", "v2", "h3"),
        "q3": _mm("h3", w(3, "q.weight"), "q3"),
        "a3": _sdpa("q3", "k1", "v1", "h4"),
    }}


FAMILY = "model.layers."


def test_the_layers_of_the_cache_are_read_from_the_graph_at_the_block_that_asks():
    assert decoder_kv.kv_layers_by_block(_hybrid_graph()) == {(FAMILY, 1): 1, (FAMILY, 3): 1}
    assert decoder_kv.kv_layers_by_block(None) == {}
    assert decoder_kv.kv_layers_by_block({"input_tensor_ids": [], "ops": {}}) == {}


def test_an_attention_behind_no_block_weight_is_told_and_not_dropped():
    g = _hybrid_graph()
    g["ops"]["q1"]["input_tensor_ids"] = ["h0", "param::adapter.weight"]
    assert decoder_kv.kv_layers_by_block(g) == {None: 1, (FAMILY, 3): 1}


def test_two_attentions_of_one_block_hold_two_layers():
    g = _hybrid_graph()
    g["ops"]["a1b"] = _sdpa("q1v", "k1", "v1", "h2b")
    assert decoder_kv.kv_layers_by_block(g) == {(FAMILY, 1): 2, (FAMILY, 3): 1}


def test_the_cache_is_dealt_by_layer():
    assert decoder_kv.kv_mb_by_block("model", _blocks({0: 1, 5: 3}), 400.0) == {
        0: 100.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 300.0, 6: 0.0, 7: 0.0}
    assert decoder_kv.kv_mb_by_block("model", _blocks({}), 0.0) == dict.fromkeys(range(N), 0.0)


@pytest.mark.parametrize("n,kv_mb", [(47, 1556.3), (60, 5550.0), (3, 0.1)])
def test_one_attention_in_each_block_is_dealt_bit_for_bit_as_before(n, kv_mb):
    blocks = {"blocks": {i: [] for i in range(n)}, "kv_layers": {i: 1 for i in range(n)}}
    assert decoder_kv.kv_mb_by_block("model", blocks, kv_mb) == {i: kv_mb / n for i in range(n)}


@pytest.mark.parametrize("layers", [{}, {0: 1, None: 1}, {0: 1, 99: 1}])
def test_a_cache_whose_layers_are_not_placed_is_refused_by_name(layers):
    with pytest.raises(ValueError, match="model.lm keeps 4000 MB of KV cache"):
        decoder_kv.kv_mb_by_block("model.lm", _blocks(layers), KV_MB)


@pytest.mark.parametrize("preloaded", [False, True])
@pytest.mark.parametrize("branch", BRANCHES)
def test_the_parsed_blocks_carry_the_layers_of_their_component(branch, preloaded):
    pc = importlib.import_module(f"neurobrix.{branch}.prism.plan_cache")
    graphs = {"model": _hybrid_graph(), "vae": {"ops": {}}}
    container = SimpleNamespace(cache_path="x", has_preloaded_plan_metadata=preloaded,
                                get_component=lambda name: SimpleNamespace(graph=graphs[name]))
    parsed = lambda *a: {"blocks": {(FAMILY, i): [] for i in range(4)}}
    refused = lambda *a: pytest.fail("the other parser was called")
    fns = (refused, parsed) if preloaded else (parsed, refused)
    assert pc.memo_parse_blocks(container, "model", *fns, None)["kv_layers"] == {(FAMILY, 1): 1, (FAMILY, 3): 1}
    assert pc.memo_parse_blocks(container, "vae", *fns, None)["kv_layers"] == {}


def _solver(branch, blocks):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    solver = mod.PrismSolver()
    solver._mode = "triton" if branch == "triton" else "compiled"
    solver._parse_blocks = lambda container, name: blocks
    solver._get_component_dtype = lambda container, name: "float16"
    solver._weight_dtype_mult = {"model": 1.0}
    solver._unloaded_by_request = lambda container: set()
    solver._lm_component_name = "model"
    solver._declined = {}
    return mod, solver


def _cards(mod, *rooms):
    return [mod.DeviceState(device_string=f"cuda:{i}", capacity_mb=mb, used_mb=0.0, components=[], spec=SimpleNamespace(
        index=i, name=f"GPU{i}", memory_mb=mb, architecture="volta", vendor="nvidia", vendor_profile="nvidia_volta",
        brand=SimpleNamespace(value="nvidia"), supports_bf16=False, supports_fp16=True, has_unified_memory=False,
        supports_dtypes=["float16", "float32"])) for i, mb in enumerate(rooms)]


def _mem(mod, act_mb=0.0):
    return mod.ComponentMemory(component_name="model", weight_bytes=int(N * BLOCK_MB * MB),
                               activation_bytes=int((KV_MB + act_mb) * MB), overhead_bytes=0, kv_bytes=int(KV_MB * MB))


# no fast link between the cards: a strategy that follows the links fills a card before it opens the next
UNLINKED = SimpleNamespace(devices_have_fast_interconnect=lambda cards: False)


def _plan(branch, strategy, layers, rooms):
    """(shard map, cards) of the 8 blocks dealt over cards of `rooms` MB, None when the strategy refuses them."""
    blocks = _blocks(layers)
    mod, solver = _solver(branch, blocks)
    mem, cards = _mem(mod), _cards(mod, *rooms)
    if strategy == "fgp_sequential":
        place = importlib.import_module(f"neurobrix.{branch}.prism.fgp_sequential").place_component_fgp_sequential
        out = place("model", mem, blocks, cards, "float16", solver._place_block_across_gpus)
        return out and (out[1], cards)
    out = getattr(solver, f"_try_{strategy}")([("model", mem)], {"model": mem}, cards, {"model": {}},
                                              SimpleNamespace(topology=UNLINKED), None)
    return out and (out[0]["model"][1], out[1])


def _place(branch, strategy, layers, rooms=(CARD_MB, CARD_MB)):
    """(the card of each block, the cards) of a plan that is not refused."""
    smap, cards = _plan(branch, strategy, layers, rooms)
    return {i: smap[_key(i)] for i in range(N)}, cards


STRATEGIES = ["block_scatter", "pipeline_parallel", "fgp_sequential"]


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("branch", BRANCHES)
def test_each_card_keeps_the_room_of_the_attentions_it_receives(branch, strategy):
    """8 blocks of 1 000 MB, a 4 000 MB cache in the first four, two cards of 6 000 MB: four attentions on one card
    would need 8 000 MB there. Counted by block that card is charged 2 000 MB of cache and looks full to the brim."""
    placed, cards = _place(branch, strategy, FIRST_HALF)
    for card in cards:
        attentions = sum(1 for i in FIRST_HALF if placed[i] == card.device_string)
        assert card.used_mb + attentions * KV_MB / 4 <= CARD_MB, (card.device_string, placed)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("branch", BRANCHES)
def test_a_block_enters_a_card_with_the_cache_it_brings(branch, strategy):
    """Cards of 5 500 MB: after two blocks and their cache (4 000 MB) a third one fits by its weights (1 000 MB) and not
    with the 1 000 MB of cache it brings."""
    placed, cards = _place(branch, strategy, FIRST_HALF, rooms=(5500.0,) * 4)
    for card in cards:
        attentions = sum(1 for i in FIRST_HALF if placed[i] == card.device_string)
        assert card.used_mb + attentions * KV_MB / 4 <= 5500.0, (card.device_string, placed)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("branch", BRANCHES)
def test_a_cache_the_last_card_cannot_hold_is_refused(branch, strategy):
    """The one attention is in the last block: 4 000 MB of weights and 4 000 MB of cache on a card of 5 500 MB."""
    assert _plan(branch, strategy, {N - 1: 1}, (5500.0, 5500.0)) is None


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("branch", BRANCHES)
def test_room_on_the_other_card_does_not_seat_the_cache(branch, strategy):
    """The same decoder on 7 500 + 5 500 MB: the cards hold it together, the last one still cannot hold block 7."""
    plan = _plan(branch, strategy, {N - 1: 1}, (7500.0, 5500.0))
    if plan is not None:
        smap, cards = plan
        for card in cards:
            cache = KV_MB if smap[_key(N - 1)] == card.device_string else 0.0
            assert card.used_mb + cache <= card.capacity_mb, (card.device_string, smap)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_split_block_reserves_its_own_cache(branch):
    """A block whose weights are spread over cards reserves its own layers of the cache, none when it is recurrent."""
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    fgp = importlib.import_module(f"neurobrix.{branch}.prism.fgp_sequential")
    kv = decoder_kv.kv_mb_by_block("model", _blocks(FIRST_HALF), KV_MB)
    for bnum, own in ((0, 1000.0), (7, 0.0)):
        asked, kv_by_dev = [], {"cuda:0": 50.0}

        def place(*a, **kw):
            asked.append(kw["reserve_by_dev"])
            return {_key(bnum): "cuda:0"}

        kwargs = dict(comp_name="model", blocks=_blocks(FIRST_HALF), bnum=bnum, bkeys=[_key(bnum)], dtype_scale=1.0,
                      fresh=_cards(mod, CARD_MB, CARD_MB), model_dtype="float16", place_block_fn=place, default_non_kv=0.0,
                      kv_val=KV_MB, non_kv_act_by_dev=None, kv_by_dev=kv_by_dev, block_kv_mb=kv,
                      act_by_dev={"cuda:0": 7.0, "cuda:1": 9.0}, shard_map={})
        assert fgp._spill_block_keys(**kwargs)
        assert asked == [{"cuda:0": 57.0 + own, "cuda:1": 9.0 + own}]
        assert kv_by_dev == {"cuda:0": 50.0 + own}


# blocks 0-2 on cuda:0, 3-7 on cuda:1: 3 of the 4 self-attentions sit on the card with 3 of the 8 blocks
SMAP = {_key(i): "cuda:0" if i < 3 else "cuda:1" for i in range(N)}


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_room_of_the_cache_is_shared_by_attention(branch):
    mod, solver = _solver(branch, _blocks(FIRST_HALF))
    solver._loads_on_demand = lambda strat: False
    held, share = solver._per_card_kv_accounting(
        "block_scatter", {"model": ("fgp:cuda:0,cuda:1", SMAP)}, {"model": _mem(mod)}, _cards(mod, CARD_MB, CARD_MB),
        SimpleNamespace(), kv_already_counted=int(KV_MB * MB), container=SimpleNamespace())
    assert share == {"cuda:0": 0.75, "cuda:1": 0.25}
    assert held == {"cuda:0": 3000 * MB, "cuda:1": 5000 * MB}


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_card_is_held_by_the_attentions_it_carries(branch):
    mod, solver = _solver(branch, _blocks(FIRST_HALF))
    solver._live_activation_mb = lambda mem, dev=None: KV_MB + 100.0
    alloc = mod.ComponentAllocation(name="model", devices=["cuda:0", "cuda:1"], dtype="float16", memory_mb=0.0,
                                    architecture="volta", vendor="nvidia", strategy="block_scatter", shard_map=SMAP)
    held = [solver._held_as_planned_mb(SimpleNamespace(), "model", _mem(mod, 100.0), d, alloc) for d in _cards(mod, CARD_MB, CARD_MB)]
    assert held == pytest.approx([3000 + 100 + 3000, 5000 + 100 + 1000])


def test_triton_drains_a_card_at_the_attentions_it_carries():
    from neurobrix.triton.prism.per_card_kv import compute_fgp_drain_costs_mb, fgp_per_card_weights_bytes
    from neurobrix.triton.prism import solver as mod
    whole = {}
    compute_fgp_drain_costs_mb(
        lambda c, n, m, sm: fgp_per_card_weights_bytes(lambda _c, _n: _blocks(FIRST_HALF), c, n, m, sm),
        SimpleNamespace(), "model", _mem(mod, 100.0), SMAP, {"cuda:0": object(), "cuda:1": object()}, whole)
    assert whole == pytest.approx({"cuda:0": 3000 + 100 + 3000, "cuda:1": 5000 + 100 + 1000})
