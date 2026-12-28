"""A decoder streamed beside a SERVED cache holds pieces of itself in what the card leaves. The served cache is sized once
its KV host tier's staging buffer is off that room, so the cut keeps the buffer too: with only the cache's floor kept, a
request naming its length missed the floor by the buffer, and gemma-4 and medgemma on the Mac M4 Pro (24 GB unified) were
refused at a request the same plan served at its load (2026-12-28). MiniCPM-o-4_5 was refused at its load under a context
cap of 4096: 604 MB needed, 487 left once the buffer's 126 were off, and the two together held it. GLM-4.1V-9B-Thinking was
refused at its fifth turn: the conversation's 2048 rows and an answer of 256 need 94 MB, 59 were left.
No card, no Metal: the profile's figures only."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from neurobrix.core.state import kv_tier
from neurobrix.core.state.price import UNNAMED_ANSWER_TOKENS, kv_cache_size, kv_token_bytes

MB = 1 << 20
ROOM = int(12288 * 0.92) * MB                                         # the rung of the pool the request is planned at
BRANCHES = ("pytorch", "triton")
GEMMA = {"layers": 42, "kv_heads": 2, "k_dim": 512, "v_dim": 512, "window": 131072}
MINICPM = {"layers": 36, "kv_heads": 8, "k_dim": 128, "v_dim": 128, "window": 40960}     # its container's topology state
GLM = {"layers": 40, "kv_heads": 2, "k_dim": 128, "v_dim": 128, "window": 65536}         # its container's topology state
# (declared state, max_tokens, prompt margin, --max-context, the conversation's rows)
ASKED = [(GEMMA, 256, 408, None, 0), (GEMMA, 256, 1248, None, 0), (MINICPM, 4096, 8192, 4096, 0), (GLM, 256, 128, None, 2048)]
M4_PRO = SimpleNamespace(brand=SimpleNamespace(value="apple"), architecture="apple_silicon", compute_capability="0.0",
                         name="Apple M4 Pro", memory_class_gb=24, memory_mb=18186, has_unified_memory=True)
CARD = SimpleNamespace(device_string="mps:0", spec=M4_PRO)


def _floor(serve, max_tokens, margin, cap, rows=0):
    return min(max((2 if serve else 1) * max_tokens + margin, rows + max_tokens if serve and rows else 0), cap or 1 << 62)


def _solver(branch, serve, entry, max_tokens, margin, cap, rows=0):
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver
    s = solver.__new__(solver)
    token = kv_token_bytes(entry, "float16", 1, lambda _d: 2)
    s._serve_mode, s._lm_component_name = serve, None
    s._kv_declared, s._kv_dtype = (lambda _c: ("lm", entry)), (lambda _d: "float16")
    s._estimate_kv_cache_bytes = lambda _c: _floor(False, max_tokens, margin, cap) * token
    s._kv_min_bytes = lambda _c, *_a: _floor(serve, max_tokens, margin, cap, rows) * token
    return s, token


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("serve", [True, False])
@pytest.mark.parametrize("entry, max_tokens, margin, cap, rows", ASKED)
def test_the_room_the_cut_leaves_holds_the_cache_the_request_names(branch, serve, entry, max_tokens, margin, cap, rows, monkeypatch):
    """The pieces take every byte the reserve leaves them (a named length keeps nothing more): the cache still fits."""
    monkeypatch.setattr(kv_tier, "host_tier_cap_mb", lambda: None)
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])                  # its vendor files read on its side
    s, token = _solver(branch, serve, entry, max_tokens, margin, cap, rows)
    kept, in_window, buffer = s._kv_reserve_beside(None, [], set(), 0, CARD, ROOM)
    assert kept == in_window < ROOM
    rule = importlib.import_module(f"neurobrix.{branch}.prism.per_card_kv").served_stage_reserve
    left, stage = rule(serve, lambda: s._kv_declared(None), s._kv_dtype, "layer_streaming", [CARD], None, lambda _d: kept, kept)
    size = kv_cache_size(entry, token, max_tokens, margin, serve, left, max_context=cap, prompt_rows=rows)
    assert size["max_cache_len"] >= _floor(serve, max_tokens, margin, cap, rows)
    assert not rows or not serve or _floor(serve, max_tokens, margin, cap, rows) == 2304        # the conversation sets it
    assert bool(stage) is serve and sum(stage.values()) == buffer
    if not serve:
        assert kept == _floor(False, max_tokens, margin, cap) * token                  # `run` pays no buffer


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_tier_turned_off_reserves_no_buffer(branch, monkeypatch):
    monkeypatch.setattr(kv_tier, "host_tier_cap_mb", lambda: 0)
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])                  # its vendor files read on its side
    s, token = _solver(branch, True, *ASKED[0])
    assert s._kv_reserve_beside(None, [], set(), 0, CARD, ROOM) == (920 * token, 920 * token, 0)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_buffer_is_sized_in_the_room_the_segments_are_cut_against(branch, monkeypatch):
    """The second cut of a small rung is made against the part net of the drain FLOOR, where the part net of the
    profile's cliff is negative: the buffer is read from the budget handed in, never from that part."""
    monkeypatch.setattr(kv_tier, "host_tier_cap_mb", lambda: None)
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    s, token = _solver(branch, True, *ASKED[0])
    s._usable_mb = lambda _dev: -965.0
    kept, _, buffer = s._kv_reserve_beside(None, [], set(), 0, CARD, ROOM)
    assert buffer > 0 and kept == 920 * token + buffer


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_serve_plan_solved_again_on_the_cold_budget_keeps_the_buffer(branch, monkeypatch):
    """`solve` turns `_serve_mode` off while it cuts for the cold budget, and on again before the cache is sized."""
    monkeypatch.setattr(kv_tier, "host_tier_cap_mb", lambda: None)
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    s, _ = _solver(branch, True, *ASKED[0])
    warm = s._kv_reserve_beside(None, [], set(), 0, CARD, ROOM)
    s._serve_mode, s._serve_requested = False, True
    assert s._kv_reserve_beside(None, [], set(), 0, CARD, ROOM) == warm
    assert warm[2] > 0


SMALL = {"layers": 4, "kv_heads": 2, "k_dim": 64, "v_dim": 64, "window": 32768}   # 4096 positions weigh less than the buffer


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("serve", [True, False], ids=["serve", "run"])
def test_a_cut_that_holds_pieces_leaves_an_unnamed_answer_its_positions_beside_the_buffer(branch, serve, monkeypatch):
    """No length is named: the cut holds pieces of the decoder in what it leaves beside the positions an answer may take.
    The buffer already reserved is none of those positions."""
    from tests.unit.prism.test_normalized_graph_cut_memo import _build_chain_graph
    monkeypatch.setattr(kv_tier, "host_tier_cap_mb", lambda: None)
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    profiler = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    structure = importlib.import_module(f"neurobrix.{branch}.prism.structure")
    name, wanted = "model", []
    graph, sizes = _build_chain_graph([60] * 10)
    token = kv_token_bytes(SMALL, "float16", 1, lambda _d: 2)
    real = solver.cut_beside_the_cache
    monkeypatch.setattr(solver, "cut_beside_the_cache",
                        lambda cut, room, left: wanted.append(left) or real(cut, room, left))
    s = solver.PrismSolver.__new__(solver.PrismSolver)
    for attr, value in {
            "_needs_kv_cache": True, "_serve_mode": serve, "_lm_component_name": name, "ssd_stream_budget_mb": 0,
            "_mode": "triton" if branch == "triton" else "compiled",
            "_input_config": profiler.InputConfig(batch_size=1, seq_len=16), "_request_sizing": {name: ({}, 2, None)},
            "_component_graphs": lambda c: {name: graph}, "_reentered_components": lambda c: {name},
            "_flow_topology": lambda c: {"flow": {"type": "llm"}, "components": {name: {}}},
            "_resident_beside_streamed": lambda *a, **k: 0, "_constants_store_fp64": lambda t: False,
            "_run_dtype": lambda n: "float16", "_attention_scratch": lambda *a, **k: None,
            "_kv_declared": lambda c: (name, SMALL), "_kv_dtype": lambda d: "float16",
            "_estimate_kv_cache_bytes": lambda c: 64 * token,
            "_kv_min_bytes": lambda c, answer=1: (63 + answer) * token,
            "_resolve_component_dtypes": lambda *a, **k: {name: "float16"},
            "_moe_topology": lambda *a, **k: None, "_moe_declaration": lambda g, c: None,
            "_whole_component_mb": lambda c, n, mm, d: mm.total_bytes / MB}.items():
        setattr(s, attr, value)
    card = structure.DeviceSpec(index=0, name="Tesla V100-SXM2-32GB", memory_mb=32501, compute_capability="7.0",
                                supports_dtypes=["float32", "float16"], architecture="volta",
                                brand=structure.DeviceBrand.NVIDIA)
    memory = {name: solver.ComponentMemory(component_name=name, weight_bytes=sum(sizes.values()),
                                           activation_bytes=12 * MB, overhead_bytes=0)}
    container = SimpleNamespace(
        get_manifest=lambda: {"model_name": "fake", "family": "llm", "components": {name: {}}},
        get_shard_sizes=lambda: {name: sizes}, cache_path=None,
        get_neural_components=lambda: [SimpleNamespace(name=name, graph=graph)])
    device = solver.DeviceState(spec=card, device_string="cuda:0", capacity_mb=500.0, budget_mb=500.0)
    got = s._try_layer_streaming_against([(name, memory[name])], memory, [device], {name: sizes},
                                         SimpleNamespace(devices=[card]), container, usable_mb=500.0)
    assert got is not None, s._layer_streaming_declined
    assert wanted == [(UNNAMED_ANSWER_TOKENS - 1) * token]
    assert (s._layer_stream_kv_reserve_bytes > 64 * token) is serve           # the buffer is in the window beside them
