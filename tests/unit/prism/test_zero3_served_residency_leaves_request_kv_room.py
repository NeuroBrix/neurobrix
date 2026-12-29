"""Card #3960: served zero3 residency counts only decoder-cohabiting phase weights, guarantees
request KV floor and UNNAMED_ANSWER_TOKENS preference when max_tokens is null, and request_plan
replans served VLM / audio_llm requests that exceed the active plan's max_cache_len."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
import pytest

from neurobrix.core.state.price import UNNAMED_ANSWER_TOKENS, kv_min_tokens
from neurobrix.serving import request_plan

def _avail_branches():
    try:
        import torch  # noqa: F401
        return ["pytorch", "triton"]
    except ImportError:
        return ["triton"]

BRANCHES = pytest.mark.parametrize("branch", _avail_branches())
MIB = 1024 * 1024


def _twin(branch: str, module: str):
    import importlib
    return importlib.import_module(f"neurobrix.{branch}.prism.{module}")


def _make_solver(branch: str, *, defaults: dict, window: int = 131072,
                 usable_mb: float = 15000.0, phases=None, input_config=None,
                 loads_on_demand: bool = True, token_bytes: int = 131072):
    solver_mod = _twin(branch, "solver")
    s = solver_mod.PrismSolver.__new__(solver_mod.PrismSolver)
    s._serve_mode = True
    s._serve_requested = True
    s._input_config = input_config
    s._lm_component_name = "model.language_model"
    s._read_defaults = lambda c: dict(defaults)
    s._max_context = lambda: getattr(input_config, "max_context", None) if input_config is not None else None
    s._kv_declared = lambda c: (
        "model.language_model",
        {"layers": 32, "kv_heads": 4, "k_dim": 256, "v_dim": 256, "window": window},
    )
    s._kv_dtype = lambda d: "float16"
    s._kv_token_bytes = lambda c, dt: token_bytes
    s._kv_devices = lambda allocs, prof: {"cuda:0"}
    s._usable_mb = lambda d: usable_mb
    s._cost_multiplier_on = lambda card, name, c, prof: 1.0
    s._loads_on_demand = lambda strat: loads_on_demand
    s._unloaded_by_request = lambda c: set()
    s._flow_phases = lambda c: phases
    return s


def _card(name: str = "cuda:0", unified: bool = False):
    return SimpleNamespace(device_string=name, spec=SimpleNamespace(has_unified_memory=unified, brand=None, architecture=None),
                           get_cost_multiplier=lambda dtype: 1.0)


def _mem(mb: float):
    return SimpleNamespace(weight_bytes=int(mb * MIB))


@BRANCHES
def test_multicomponent_vlm_zero3_uses_decoder_phase_peak_not_all_towers(branch):
    """(a) Multi-component VLM with max_tokens=None under zero3 on 16 GB does not sum
    vision_tower + audio_tower with language_model in _served_residency_bytes, leaving
    thousands of KV positions."""
    phases = [
        {"model.vision_tower"},
        {"model.audio_tower"},
        {"model.embed_tokens", "model.language_model", "lm_head"},
    ]
    token_bytes = 128 * 1024  # 128 KiB / token
    solver = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=15000.0,
        phases=phases,
        token_bytes=token_bytes,
    )
    allocs = {
        "model.vision_tower": ("zero3:cuda:0", {}),
        "model.audio_tower": ("zero3:cuda:0", {}),
        "model.embed_tokens": ("zero3:cuda:0", {}),
        "model.language_model": ("zero3:cuda:0", {}),
        "lm_head": ("zero3:cuda:0", {}),
    }
    # Total = 15922 MB (> 15000 MB), decoder phase = 8800 MB
    comp_mem = {
        "model.vision_tower": _mem(3500),
        "model.audio_tower": _mem(3622),
        "model.embed_tokens": _mem(600),
        "model.language_model": _mem(7600),
        "lm_head": _mem(600),
    }
    container = SimpleNamespace(cache_path=None)
    allocated = int(800 * MIB)
    reserved = solver._served_residency_bytes(container, allocs, comp_mem, [_card()], None, allocated)
    assert reserved == int(8800 * MIB), f"expected decoder phase peak 8800 MiB, got {reserved / MIB:.1f} MiB"
    # Even when an earlier tower phase (12000 MiB) is heavier than the decoder phase (8800 MiB),
    # holding=declared[0] keeps only phases containing the decoder.
    heavy_tower_mem = {**comp_mem, "model.vision_tower": _mem(12000)}
    reserved_heavy_tower = solver._served_residency_bytes(container, allocs, heavy_tower_mem, [_card()], None, allocated)
    assert reserved_heavy_tower == int(8800 * MIB), (
        f"holding=declared[0] must ignore heavier unloaded tower phase, got {reserved_heavy_tower / MIB:.1f} MiB"
    )
    remaining = int(15000 * MIB) - allocated - reserved
    kv_positions = remaining // token_bytes
    assert kv_positions >= 40000, f"expected tens of thousands of KV positions, got {kv_positions}"

    # When loads_on_demand is False, all components sum and preference still protects KV room
    solver_eager = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=15000.0,
        phases=phases,
        loads_on_demand=False,
        token_bytes=token_bytes,
    )
    reserved_eager = solver_eager._served_residency_bytes(container, allocs, comp_mem, [_card()], None, allocated)
    assert reserved_eager > reserved
    remaining_eager = int(15000 * MIB) - allocated - reserved_eager
    assert remaining_eager // token_bytes == UNNAMED_ANSWER_TOKENS + 128


@BRANCHES
def test_single_component_decoder_over_16gb_keeps_unnamed_preference_and_request_floor(branch):
    """(b) Single-component decoder > 16 GB with max_tokens=None under zero3 keeps
    UNNAMED_ANSWER_TOKENS + prompt_margin when room allows, steps down /2, /4 under
    pressure, and at a request (96 / 192 tokens) keeps at least prompt_rows + decode_tokens."""
    token_bytes = 128 * 1024  # 128 KiB / token
    allocs = {"model.language_model": ("zero3:cuda:0", {})}
    comp_mem = {"model.language_model": _mem(20000)}
    container = SimpleNamespace(cache_path=None)
    card = _card()

    # 1. Cold load (no request max_tokens, defaults max_tokens=None): keeps UNNAMED_ANSWER_TOKENS + margin
    solver_cold = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=15000.0,
        token_bytes=token_bytes,
    )
    res_cold = solver_cold._served_residency_bytes(container, allocs, comp_mem, [card], None, 0)
    left_tokens_cold = (int(15000 * MIB) - res_cold) // token_bytes
    assert left_tokens_cold == UNNAMED_ANSWER_TOKENS + 128

    # 2. Tight card where full preference does not leave room for zero3 blocks -> steps down to /2
    # wanted = (4096 + 128) * 128 KiB = 528 MiB; card usable = 400 MiB -> full (528) >= 400, /2 (264) < 400!
    solver_half = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=400.0,
        token_bytes=token_bytes,
    )
    res_half = solver_half._served_residency_bytes(container, allocs, comp_mem, [card], None, 0)
    left_bytes_half = int(400 * MIB) - res_half
    wanted_bytes = (UNNAMED_ANSWER_TOKENS + 128) * token_bytes
    assert left_bytes_half == wanted_bytes // 2

    # 3. Very tight card where even /4 >= usable -> falls back to hard floor (never below floor)
    solver_floor = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=100.0,
        token_bytes=token_bytes,
    )
    res_floor = solver_floor._served_residency_bytes(container, allocs, comp_mem, [card], None, 0)
    left_tokens_floor = (int(100 * MIB) - res_floor) // token_bytes
    assert left_tokens_floor == 64

    # 4. Request with decode_tokens=192 and seq_len=800: 800 + 192 = 992 > 2*192 + 128 = 512,
    # proving req_rows is propagated (killing req_rows=0 mutant).
    ic = SimpleNamespace(decode_tokens=192, max_tokens=None, seq_len=800, max_context=None)
    solver_req = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=15000.0,
        input_config=ic,
        token_bytes=token_bytes,
    )
    res_req = solver_req._served_residency_bytes(container, allocs, comp_mem, [card], None, 0)
    left_tokens_req = (int(15000 * MIB) - res_req) // token_bytes
    expected_floor = max(kv_min_tokens(192, 128, True, prompt_rows=800), 800 + 192)
    assert expected_floor == 992
    assert left_tokens_req == 992


@BRANCHES
def test_compute_kv_floor_bytes_uses_prompt_margin_request_and_window(branch):
    pkv = _twin(branch, "per_card_kv")
    tok = 1024
    # With request_max_tokens=96, prompt_margin=384, prompt_rows=200
    got = pkv.compute_kv_floor_bytes(
        {"max_tokens": None}, None, tok,
        prompt_margin=384, request_max_tokens=96, prompt_rows=200, declared_window=4096,
    )
    assert got == (96 * 2 + 384) * tok
    # Prompt rows + request_max_tokens larger than 2*max_tokens + margin
    got_long = pkv.compute_kv_floor_bytes(
        {"max_tokens": None}, None, tok,
        prompt_margin=128, request_max_tokens=192, prompt_rows=1000, declared_window=4096,
    )
    assert got_long == (1000 + 192) * tok
    # Clamped by effective window (min(declared_window, max_context))
    got_cap = pkv.compute_kv_floor_bytes(
        {"max_tokens": None}, 512, tok,
        prompt_margin=128, request_max_tokens=192, prompt_rows=1000, declared_window=4096,
    )
    assert got_cap == 512 * tok


def test_request_plan_replans_vlm_and_audio_llm_when_request_exceeds_max_cache_len(tmp_path):
    """(c) request_plan.input_config_of replans served VLM (image or text-only) and audio_llm
    requests whenever rows + decode_tokens > max_cache_len, updating seq_len and decode_tokens."""
    @dataclasses.dataclass
    class _Cfg:
        batch_size: int = 1
        height: int = None
        width: int = None
        num_frames: int = None
        guidance_passes: int = None
        seq_len: int = 64
        decode_tokens: int = None
        flow: object = None

    class _FakeFlow:
        def __init__(self, seen=False, heard=False, messages=False):
            self.seen, self.voice = [("image", "a")] if seen else [], {}
            self.heard = [1] if heard else []
            self.messages = [1] if messages else []
            self.topology = {"flow": {"type": "autoregressive_generation", "vlm": {"vision_tower": "v"}}, "components": {}}
            self.graph = lambda c: {"ops": {}, "tensors": {}, "execution_order": []}

    planned_flow = _FakeFlow()
    planned = _Cfg(batch_size=1, seq_len=64, decode_tokens=None, flow=planned_flow)
    vlm_topo = {
        "flow": {"type": "autoregressive_generation", "vlm": {"vision_tower": "v"}},
        "components": {},
    }
    defaults = {"max_tokens": None, "lm_config": {"max_position_embeddings": 131072}}

    # 1. Text-only VLM request (seen=False, heard=False, messages=False) with max_tokens=192 > max_cache_len=64:
    # previously line 143 cleared `read, rows = None` and returned None!
    text_read = _FakeFlow(seen=False, heard=False, messages=False)
    asked = request_plan.input_config_of(
        {request_plan.READ: (text_read, 40), "max_tokens": 192},
        planned, defaults, vlm_topo, tmp_path, decode_session=True, max_cache_len=64,
    )
    assert asked is not None, "text-only VLM request exceeding max_cache_len=64 must trigger replan"
    assert asked.decode_tokens == 192
    assert asked.seq_len >= 64

    # 2. VLM request with image (rows=300, max_tokens=96) exceeding max_cache_len=256:
    img_read = _FakeFlow(seen=True)
    asked_img = request_plan.input_config_of(
        {request_plan.READ: (img_read, 300), "max_tokens": 96},
        planned, defaults, vlm_topo, tmp_path, decode_session=True, max_cache_len=256,
    )
    assert asked_img is not None
    assert asked_img.decode_tokens == 96
    assert asked_img.seq_len >= 300

    # 3. Same request when max_cache_len=4096 holds it: no spurious replan
    assert request_plan.input_config_of(
        {request_plan.READ: (text_read, 40), "max_tokens": 192},
        planned, defaults, vlm_topo, tmp_path, decode_session=True, max_cache_len=4096,
    ) is None

    # 4. audio_llm flow with rows=100, max_tokens=192 exceeding max_cache_len=200
    audio_topo = {"flow": {"type": "audio_llm"}, "components": {}}
    asked_audio = request_plan.input_config_of(
        {request_plan.READ: (_FakeFlow(heard=True), 100), "max_tokens": 192},
        planned, defaults, audio_topo, tmp_path, decode_session=True, max_cache_len=200,
    )
    assert asked_audio is not None
    assert asked_audio.decode_tokens == 192
    assert asked_audio.seq_len >= 128


@BRANCHES
def test_served_expert_store_under_zero3_reserves_unnamed_kv_before_expert_cache(branch):
    """ORCH 18:56 / 20:59 (Qwen3-Coder-30B-A3B / GLM-4.7-Flash): a routed MoE decoder placed as
    zero3 on a 32 GB card with max_tokens=None reserves UNNAMED_ANSWER_TOKENS + prompt_margin for KV
    in _served_residency_bytes, and zero3_device_room deducts kv_planned before expert_store_budget
    grants expert_cache_mb."""
    hrl = _twin(branch, "host_ram_ledger")
    et = _twin(branch, "expert_topology")
    token_bytes = 256 * 1024  # 256 KiB / token
    usable_mb = 30000.0
    solver = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=usable_mb,
        token_bytes=token_bytes,
    )
    allocs = {"model.language_model": ("zero3:cuda:0", {})}
    comp_mem = {"model.language_model": _mem(57000)}
    container = SimpleNamespace(cache_path=None)
    card = _card()

    reserved = solver._served_residency_bytes(container, allocs, comp_mem, [card], None, 0)
    kv_planned = int(usable_mb * MIB) - reserved
    assert kv_planned // token_bytes == UNNAMED_ANSWER_TOKENS + 128

    # Now zero3_device_room subtracts kv_planned before expert_store_budget grants expert_cache_mb
    layers = [
        et.RoutedLayer(op_uid=f"moe.{i}", block=i, n_experts=64, top_k=8, norm_topk_prob=True, expert_bytes=20 * MIB, shared_bytes=0, expert_weight_names=(f"e.{i}",))
        for i in range(40)
    ]
    topo = et.ExpertTopology(component="model.language_model", layers=layers)
    plan = SimpleNamespace(
        strategy="lazy_sequential",
        components={"model.language_model": SimpleNamespace(strategy="zero3", device="cuda:0")},
        component_memory={"model.language_model": SimpleNamespace(
            weight_mb=57000.0, activation_mb=400.0, overhead_bytes=0, total_bytes=57400 * MIB,
        )},
    )
    ops = {
        "is_unified": lambda dev_str, prof: False,
        "live_act_mb": (lambda m, d=None: float(m.activation_mb)),
        "graph_constants_mb": lambda c, n, d: 0.0,
        "dealt_mb": lambda c, n, m, d, a, **kw: 0.0,
        "loads_on_demand": lambda s: True,
        "phase_peak": lambda c, local, outliving=0, owner=None, holding=None: sum(local.values()) + outliving,
        "usable_mb": lambda d: usable_mb,
        "floor": lambda n, w, mult: None,
        "comp_dtype": lambda c, n: "bfloat16",
        "window_mb": lambda c, n, d, p: 0.0,
    }
    _held, room_mb = hrl.zero3_device_room(
        ops, plan, {"cuda:0": card}, card, None, container, {}, "model.language_model",
        0, kv_planned, "model.language_model", 0.0,
    )
    store = et.expert_store_budget({"model.language_model": topo}, "model.language_model", 57000.0, room_mb, 1.0)
    assert store is not None
    dense_mb, cache_mb = store
    assert dense_mb + cache_mb + kv_planned / MIB + 400.0 <= usable_mb + 1.0


def test_engine_plan_for_passes_max_cache_len_and_does_not_replan_identical_requests(tmp_path):
    """QA #3 & #4 + LECON: InferenceEngine._plan_for passes max_cache_len from self._plan to
    request_plan.input_config_of, replans once when a request exceeds max_cache_len, and does NOT
    replan or drop the conversation when an identical request arrives and the cache could not grow."""
    from neurobrix.serving.engine import InferenceEngine

    @dataclasses.dataclass
    class _Cfg:
        batch_size: int = 1
        height: int = None
        width: int = None
        num_frames: int = None
        guidance_passes: int = None
        seq_len: int = 64
        decode_tokens: int = None
        flow: object = None

    class _FakeFlow:
        def __init__(self):
            self.seen, self.voice = [], {}
            self.heard = []
            self.messages = []
            self.topology = {"flow": {"type": "autoregressive_generation", "vlm": {"vision_tower": "v"}, "generation": {"lm_component": "lm", "head_component": None}}, "components": {"lm": {}}}
            self.graph = lambda c: {"ops": {}, "tensors": {}, "execution_order": []}

    eng = InferenceEngine.__new__(InferenceEngine)
    eng.model_name = "fake-vlm"
    eng._container = SimpleNamespace(_cache_path=tmp_path)
    eng._pkg = SimpleNamespace(
        topology={"flow": {"type": "autoregressive_generation", "vlm": {"vision_tower": "v"}, "generation": {"lm_component": "lm", "head_component": None}}, "components": {"lm": {}}},
        defaults={"max_tokens": None, "lm_config": {"max_position_embeddings": 131072}},
    )
    eng._input_config = _Cfg(batch_size=1, seq_len=64, decode_tokens=None, flow=_FakeFlow())
    eng._hw_profile = None
    eng._topo_path = None
    eng._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=3456))
    eng._agent_kv = "kept"
    eng._agent_folds = ["kept"]
    released = []
    replan_calls = []

    def _fake_plan_asked(hw, asked, params):
        replan_calls.append(asked)
        # Card is full: new plan still returns max_cache_len=3456
        return SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=3456)), asked

    def _fake_replan(solve, persistent=None):
        new_plan = solve()
        eng._executor.plan = new_plan
        return []

    eng._plan_asked = _fake_plan_asked
    eng._resolve_warm_serving = lambda plan, topo: False
    eng._adopt_plan = lambda plan: setattr(eng, "_plan", plan)
    eng._executor = SimpleNamespace(
        plan=eng._plan,
        release_kept_kv_caches=lambda: released.append(1),
        replan_between_requests=_fake_replan,
    )
    eng.holds_decode_session = lambda: True

    new_conv_calls = []
    eng.new_conversation = lambda: new_conv_calls.append(1)

    req = {request_plan.READ: (_FakeFlow(), 40), "max_tokens": 8192}

    # Turn 0: 40 + 8192 > 3456 and planned.decode_tokens was None -> replans ONCE.
    # (If _plan_for dropped max_cache_len=max_cache_len, replan_calls would stay 0!)
    eng._plan_for(req)
    assert len(replan_calls) == 1
    assert len(new_conv_calls) == 1
    assert replan_calls[0].decode_tokens == 8192

    # Turn 1 & Turn 2: identical request (40 rows, max_tokens=8192) under the same max_cache_len=3456:
    # MUST NOT replan again and MUST NOT call new_conversation()!
    eng._agent_kv = "turn1_kept"
    eng._plan_for(req)
    eng._plan_for(req)
    assert len(replan_calls) == 1, f"identical request replanned {len(replan_calls)} times"
    assert len(new_conv_calls) == 1, "identical request dropped kept conversation"
    assert eng._agent_kv == "turn1_kept"


@BRANCHES
def test_zero3_residency_quarter_tier_multicard_reserved_so_far_and_floor_prompt_margin(branch):
    """ORCH 30310 (QA dues #3960): (1) /4 preference tier when /2 does not fit;
    (2) reserved_so_far deducted on second KV card; (3) prompt_margin affects floor bytes."""
    pkv = _twin(branch, "per_card_kv")
    token_bytes = 128 * 1024  # 128 KiB / token
    wanted_bytes = (UNNAMED_ANSWER_TOKENS + 128) * token_bytes  # 528 MiB

    # 1. /4 tier: usable = 200 MiB -> full (528) >= 200, /2 (264) >= 200, /4 (132) < 200 -> keeps 132 MiB
    solver_q = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=200.0,
        token_bytes=token_bytes,
    )
    allocs = {"model.language_model": ("zero3:cuda:0", {})}
    comp_mem = {"model.language_model": _mem(20000)}
    container = SimpleNamespace(cache_path=None)
    res_q = solver_q._served_residency_bytes(container, allocs, comp_mem, [_card("cuda:0")], None, 0)
    assert int(200 * MIB) - res_q == wanted_bytes // 4

    # 2. Multi-card reserved_so_far: card 0 takes 4000 MiB, card 1 sees room_for_both = 5000 - 4000 = 1000 MiB
    solver_2c = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=5000.0,
        token_bytes=token_bytes,
    )
    solver_2c._kv_devices = lambda a, p: {"cuda:0", "cuda:1"}
    allocs_2c = {
        "model.part0": ("zero3:cuda:0", {}),
        "model.part1": ("zero3:cuda:1", {}),
    }
    comp_mem_2c = {"model.part0": _mem(4000), "model.part1": _mem(4000)}
    res_2c = solver_2c._served_residency_bytes(
        container, allocs_2c, comp_mem_2c, [_card("cuda:0"), _card("cuda:1")], None, 0
    )
    # card 0 reserves 4000 MiB (leaves 1000 MiB >= 528 MiB wanted);
    # card 1 has room_for_both = 5000 - 4000 = 1000 MiB -> reserves 1000 - 528 = 472 MiB (total 4472 MiB).
    assert res_2c == int(4000 * MIB) + (int(1000 * MIB) - wanted_bytes)

    # 3. prompt_margin on compute_kv_floor_bytes: changing prompt_margin changes floor bytes
    f_128 = pkv.compute_kv_floor_bytes({"max_tokens": 64}, None, token_bytes, prompt_margin=128)
    f_512 = pkv.compute_kv_floor_bytes({"max_tokens": 64}, None, token_bytes, prompt_margin=512)
    assert f_512 - f_128 == (512 - 128) * token_bytes


def test_request_plan_exact_max_cache_len_boundary_seq_len_growth_and_planned_decode_max(tmp_path):
    """ORCH 30310 (QA dues #3960): (1) exact boundary rows + eff_decode == max_cache_len does not replan,
    +1 does; (2) growth by seq_len alone triggers replan; (3) max(planned_decode, eff_decode) preserves
    larger planned_decode when exceeds_cache is True."""
    @dataclasses.dataclass
    class _Cfg:
        batch_size: int = 1
        height: int = None
        width: int = None
        num_frames: int = None
        guidance_passes: int = None
        seq_len: int = 64
        decode_tokens: int = None
        flow: object = None

    class _FakeFlow:
        def __init__(self):
            self.seen, self.voice = [], {}
            self.heard = []
            self.messages = []
            self.topology = {
                "flow": {"type": "autoregressive_generation", "vlm": {"vision_tower": "v"}, "generation": {"lm_component": "lm", "head_component": None}},
                "components": {"lm": {}},
            }
            self.graph = lambda c: {"ops": {}, "tensors": {}, "execution_order": []}

    topo = {
        "flow": {"type": "autoregressive_generation", "vlm": {"vision_tower": "v"}, "generation": {"lm_component": "lm", "head_component": None}},
        "components": {"lm": {}},
    }
    defaults = {"max_tokens": None, "lm_config": {"max_position_embeddings": 131072}}
    planned = _Cfg(batch_size=1, seq_len=64, decode_tokens=None, flow=_FakeFlow())

    # 1. Exact boundary: 64 + 192 == 256 -> does NOT exceed max_cache_len=256
    assert request_plan.input_config_of(
        {request_plan.READ: (_FakeFlow(), 64), "max_tokens": 192},
        planned, defaults, topo, tmp_path, decode_session=True, max_cache_len=256,
    ) is None
    # +1 token: 65 + 192 == 257 > 256 -> exceeds max_cache_len=256 -> replans
    over = request_plan.input_config_of(
        {request_plan.READ: (_FakeFlow(), 65), "max_tokens": 192},
        planned, defaults, topo, tmp_path, decode_session=True, max_cache_len=256,
    )
    assert over is not None and over.decode_tokens == 192

    # 2. Growth by seq_len alone (decode_tokens unchanged at 192, seq_len grows 64 -> 256)
    planned_192 = _Cfg(batch_size=1, seq_len=64, decode_tokens=192, flow=_FakeFlow())
    grew_seq = request_plan.input_config_of(
        {request_plan.READ: (_FakeFlow(), 200), "max_tokens": 192},
        planned_192, defaults, topo, tmp_path, decode_session=True, max_cache_len=256,
    )
    assert grew_seq is not None and grew_seq.seq_len == 256 and grew_seq.decode_tokens == 192

    # 3. max(planned_decode, eff_decode): planned_decode=512 > req_decode=128 while seq_len grows -> keeps 512
    planned_512 = _Cfg(batch_size=1, seq_len=64, decode_tokens=512, flow=_FakeFlow())
    kept_max = request_plan.input_config_of(
        {request_plan.READ: (_FakeFlow(), 200), "max_tokens": 128},
        planned_512, defaults, topo, tmp_path, decode_session=True, max_cache_len=256,
    )
    assert kept_max is not None and kept_max.decode_tokens == 512 and kept_max.seq_len == 256


@BRANCHES
def test_crushed_served_cache_declines_single_gpu_and_lazy_sequential_for_zero3(branch):
    """Card #4003 + ORCH 30419: in serve mode with unnamed max_tokens, single_gpu and lazy_sequential
    whose remaining KV window is crushed below prompt_margin + UNNAMED_ANSWER_TOKENS // 4 are declined
    when zero3 fits and leaves at least that served reach; healthy windows (>= min_reach) are untouched."""
    pkv = _twin(branch, "per_card_kv")
    defaults = {"max_tokens": None, "prompt_margin": 128}
    container = SimpleNamespace(cache_path=None, topology={"flow": {}})
    declared = ("lm", {"layers": 32, "kv_heads": 4, "k_dim": 256, "v_dim": 256, "window": 131072})
    min_reach = 128 + UNNAMED_ANSWER_TOKENS // 4  # 1152

    ranked = [
        (500.0, "single_gpu", {}, []),
        (414.0, "lazy_sequential", {}, []),
        (300.0, "zero3", {}, []),
    ]
    z3_kv = SimpleNamespace(max_cache_len=3456)
    kw = dict(
        read_defaults_fn=lambda c: defaults,
        request_max_tokens_fn=lambda d: 0,
        kv_declared_fn=lambda c: declared,
        max_context_fn=lambda: None,
        declined_why_fn=lambda name: None,
        candidate_cache_fn=lambda name, a, cards, c, cm, prof: (z3_kv, None) if name == "zero3" else (None, "no"),
    )

    # Crushed lazy_sequential (392 < 1152) -> declined in favor of zero3 (3456)
    why_lazy = pkv.crushed_served_cache(
        True, "lazy_sequential", SimpleNamespace(max_cache_len=392), ranked, container, {}, None, **kw
    )
    assert why_lazy is not None and "zero3" in why_lazy

    # Crushed single_gpu (507 < 1152, ORCH 30419 Janus-Pro-7B) -> declined in favor of zero3 (3456)
    why_sg = pkv.crushed_served_cache(
        True, "single_gpu", SimpleNamespace(max_cache_len=507), ranked, container, {}, None, **kw
    )
    assert why_sg is not None and "zero3" in why_sg

    # Real served window (2048 >= 1152) -> kept untouched
    assert pkv.crushed_served_cache(
        True, "lazy_sequential", SimpleNamespace(max_cache_len=2048), ranked, container, {}, None, **kw
    ) is None
    assert pkv.crushed_served_cache(
        True, "single_gpu", SimpleNamespace(max_cache_len=min_reach), ranked, container, {}, None, **kw
    ) is None

    # When zero3 cannot deliver >= min_reach, do not decline
    kw_small_z3 = {**kw, "candidate_cache_fn": lambda *a: (SimpleNamespace(max_cache_len=500), None)}
    assert pkv.crushed_served_cache(
        True, "lazy_sequential", SimpleNamespace(max_cache_len=392), ranked, container, {}, None, **kw_small_z3
    ) is None

    # Boundary mutants: (1) //4 vs //8 (640 < 1152 must still be declined); (2) named max_tokens returns None;
    # (3) serve_mode=False returns None; (4) declined lower strategy is skipped.
    assert pkv.crushed_served_cache(
        True, "lazy_sequential", SimpleNamespace(max_cache_len=128 + UNNAMED_ANSWER_TOKENS // 8),
        ranked, container, {}, None, **kw
    ) is not None
    assert pkv.crushed_served_cache(
        True, "lazy_sequential", SimpleNamespace(max_cache_len=392), ranked, container, {}, None,
        **{**kw, "request_max_tokens_fn": lambda d: 256}
    ) is None
    assert pkv.crushed_served_cache(
        False, "lazy_sequential", SimpleNamespace(max_cache_len=392), ranked, container, {}, None, **kw
    ) is None
    assert pkv.crushed_served_cache(
        True, "lazy_sequential", SimpleNamespace(max_cache_len=392), ranked, container, {}, None,
        **{**kw, "declined_why_fn": lambda name: "declined" if name == "zero3" else None}
    ) is None


@BRANCHES
def test_served_replan_enforces_prompt_rows_decode_tokens_and_vlm_margin(branch, tmp_path):
    """Card #4003 + ORCH 30419: (1) prompt_margin_of reads topology.json from cache_path on real
    NBXContainer-like objects without .topology; (2) kv_min_tokens enforces prompt_margin + 1 for served
    VLMs while keeping 64 for plain text LLMs; (3) served replan InputConfig.seq_len and decode_tokens
    raise _request_prompt_rows and _request_max_tokens."""
    import json
    from neurobrix.core.state.price import prompt_margin_of

    # Container on disk without .topology attribute (matches real NBXContainer)
    (tmp_path / "topology.json").write_text(json.dumps({"flow": {"vlm": {"vision_component": "v"}}}), encoding="utf-8")
    proc = tmp_path / "modules" / "processor"
    proc.mkdir(parents=True)
    (proc / "preprocessor_config.json").write_text(
        json.dumps({"type": "fixed_square_vlm", "image_size": 384, "min_size": 384, "max_size": 384, "patch_size": 16, "merge_size": 1, "image_seq_length": 576, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "rescale_factor": 0.00392156862745098, "do_resize": True, "do_rescale": True, "do_normalize": True, "do_pad": True, "background_color": [127, 127, 127], "resample": 3, "exif_transpose": False}),
        encoding="utf-8",
    )
    real_like = SimpleNamespace(cache_path=tmp_path)  # no .topology attribute
    pm = prompt_margin_of(real_like, {})
    assert pm == 128 + 576  # 704 (Janus-Pro-7B geometry)

    # Served VLM floor >= 705 (rejects 507), while plain LLM (margin 128) keeps 64
    assert kv_min_tokens(0, pm, True) == 705
    assert kv_min_tokens(0, 128, True) == 64

    # Served replan with seq_len=1024, decode_tokens=192 raises solver floor
    solver_mod = _twin(branch, "solver")
    s = solver_mod.PrismSolver.__new__(solver_mod.PrismSolver)
    s._serve_mode = True
    s._serve_requested = True
    s._input_config = SimpleNamespace(seq_len=1024, decode_tokens=192, max_tokens=32)
    assert s._request_prompt_rows() == 1024
    assert s._request_max_tokens({"max_tokens": None}) == 192
    assert s._request_max_tokens({"max_tokens": 512}) == 512
    assert kv_min_tokens(192, 128, True, prompt_rows=1024) == 1216


@BRANCHES
def test_real_solver_declines_crushed_whole_gpu_for_zero3_and_pads_stage_reserve(branch, monkeypatch, tmp_path):
    """QA #4003 Bloquants 2 & stage_pad mutant: exercises the REAL PrismSolver._solve_at_rung candidate
    selection loop (kills crushed_served_cache callsite removal on both branches) and REAL
    PrismSolver._candidate_cache with non-zero served_stage_reserve (kills _stage_pad removal)."""
    solver_mod = _twin(branch, "solver")
    struct_mod = _twin(branch, "structure")
    prof_mod = _twin(branch, "profiler")

    token_bytes = 128 * 1024  # 128 KiB / token
    s = _make_solver(
        branch,
        defaults={"max_tokens": None, "prompt_margin": 128},
        usable_mb=2000.0,
        input_config=SimpleNamespace(seq_len=1024, decode_tokens=192, max_context=None),
        token_bytes=token_bytes,
    )
    stage_bytes = 100 * MIB
    pkv_mod = _twin(branch, "per_card_kv")
    _fake_stage = lambda serve, decl, dt, strat, cards, pck, room_of, rem, kv_quant: (max(rem - stage_bytes, 0), {"cuda:0": stage_bytes})
    monkeypatch.setattr(solver_mod, "served_stage_reserve", _fake_stage)
    monkeypatch.setattr(pkv_mod, "served_stage_reserve", _fake_stage)
    s._mode = "compiled" if branch == "pytorch" else "triton"
    s._kv_sequences = lambda c: 1
    s._component_dtypes = {"model.language_model": "float16"}
    s._flow_topology = lambda c: {"flow": {"type": "autoregressive_generation", "generation": {"lm_component": "model.language_model", "head_component": None}}, "state": {"model.language_model": [{"kind": "kv", "layers": 32, "kv_heads": 4, "k_dim": 256, "v_dim": 256, "window": 131072}]}}
    s._estimate_kv_cache_bytes = lambda c: 0
    s._cache_capacity_bytes = lambda *a, **kw: int(2000 * MIB)
    s._held_beside_cache_bytes = lambda *a, **kw: int(200 * MIB)
    s._kv_card_room = lambda *a, **kw: None
    s._unified_store_mb = lambda *a, **kw: 0.0
    s._prefill_chunk = lambda *a, **kw: (None, "unit")
    s._state_policy_for = lambda *a, **kw: SimpleNamespace(name="none", reason="none")

    dev = _card("cuda:0", unified=False)
    comp_mem = {"model.language_model": SimpleNamespace(weight_bytes=int(1900 * MIB), activation_bytes=int(200 * MIB), overhead_bytes=0, total_bytes=int(2100 * MIB))}
    allocs = {"model.language_model": ("zero3:cuda:0", {})}
    container = SimpleNamespace(cache_path=None, topology={"flow": {}})
    profile = SimpleNamespace(devices=_twin(branch, "loader").load_profile("v100-16g").devices[:1], cpu=SimpleNamespace(ram_mb=65536))

    res = s._candidate_cache("zero3", allocs, [dev], container, comp_mem, profile)
    kv_plan = res[0]
    assert kv_plan is not None, f"expected zero3 _candidate_cache to succeed with _stage_pad, got {res}"
    assert kv_plan.max_cache_len >= 1216

    s2 = solver_mod.PrismSolver()
    s2._lm_component_name = "model.language_model"
    prof2 = _twin(branch, "loader").load_profile("v100-16g")
    dev_spec = prof2.devices[0]
    comp_obj = SimpleNamespace(name="model.language_model", component_type="transformer", graph=None)
    import json
    (tmp_path / "runtime").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"max_tokens": None, "prompt_margin": 128}), encoding="utf-8")
    cont2 = SimpleNamespace(
        cache_path=tmp_path,
        topology={"flow": {"type": "autoregressive_generation", "generation": {"lm_component": "model.language_model", "head_component": None}}},
        get_neural_components=lambda: [comp_obj],
        get_manifest=lambda: {"model_name": "fake-llm", "components": {"model.language_model": {}}},
        get_shard_sizes=lambda: {"model.language_model": {}},
    )
    cm2 = {"model.language_model": solver_mod.ComponentMemory(
        component_name="model.language_model",
        weight_bytes=int(14000 * MIB), activation_bytes=int(200 * MIB), overhead_bytes=0,
    )}
    fake_sg_kv = solver_mod.KVCachePlan(
        max_cache_len=300, num_layers=32, num_kv_heads=4, k_head_dim=256, v_head_dim=256,
        dtype="float16", memory_bytes=300 * token_bytes, per_token_bytes=token_bytes,
    )
    fake_z3_kv = solver_mod.KVCachePlan(
        max_cache_len=3456, num_layers=32, num_kv_heads=4, k_head_dim=256, v_head_dim=256,
        dtype="float16", memory_bytes=3456 * token_bytes, per_token_bytes=token_bytes,
    )
    dev_state = solver_mod.DeviceState(spec=dev_spec, device_string="cuda:0", capacity_mb=16160.0, budget_mb=15500.0)
    sg_alloc = {"model.language_model": ("cuda:0", {})}
    z3_alloc = {"model.language_model": ("zero3:cuda:0", {})}

    s2._prepare_devices = lambda p: [dev_state]
    s2._resolve_component_dtypes = lambda comps, p, c: {"model.language_model": "float16"}
    s2._compute_memory = lambda *a, **kw: cm2
    s2._flow_topology = lambda c: cont2.topology
    s2._read_defaults = lambda c: {"max_tokens": None, "prompt_margin": 128}
    s2._kv_declared = lambda c: ("model.language_model", {"layers": 32, "kv_heads": 4, "k_dim": 256, "v_dim": 256, "window": 131072})
    s2._detect_model_category = lambda *a, **kw: "llm"
    s2._cuts_of_candidate = {"single_gpu": {}, "zero3": {}}      # the evaluation replaced below cuts nothing
    s2._evaluate_all_strategies = lambda *a, **kw: [
        (500.0, "single_gpu", sg_alloc, [dev_state]),
        (300.0, "zero3", z3_alloc, [dev_state]),
    ]
    s2._split_guidance_batch = lambda *a, **kw: None
    s2._split_token_axis = lambda *a, **kw: None
    s2._park_values_between_pieces = lambda *a, **kw: None
    s2._score_candidates = lambda *a, **kw: [
        (500.0, "single_gpu", sg_alloc, [dev_state]),
        (300.0, "zero3", z3_alloc, [dev_state]),
    ]
    s2._declined_why = lambda name: None
    s2._arena_door = lambda *a, **kw: None
    s2._estimate_times = lambda *a, **kw: {}
    s2._assign_drain_cliffs = lambda *a, **kw: None
    s2._attach_disk_streams = lambda *a, **kw: None
    if branch == "pytorch":
        s2._candidate_cache = lambda name, *a, **kw: (fake_sg_kv, None) if name == "single_gpu" else (fake_z3_kv, None)
    else:
        s2._candidate_cache = lambda name, *a, **kw: (fake_sg_kv, None, None) if name == "single_gpu" else (fake_z3_kv, None, None)
    monkeypatch.setattr(
        solver_mod, "settle_candidate_host_budget",
        lambda build_fn, z3_fn, host_fn, st, c, strat, allocs, devs, cm, dtypes, kv, p, opt: (
            solver_mod.ExecutionPlan(strategy=strat, kv_cache_plan=kv, components={}, component_memory=cm, target_dtype="float16", total_memory_mb=14200.0), cm, None
        ),
    )
    monkeypatch.setattr(solver_mod.OF, "each_rank_priced", lambda ranked, *a, **kw: ranked)

    ic = prof_mod.InputConfig(batch_size=1)
    plan = s2._solve_at_rung(cont2, prof2, ic, serve_mode=True, mode="compiled" if branch == "pytorch" else "triton")
    assert plan.strategy == "zero3", f"expected real _solve_at_rung to decline crushed single_gpu for zero3, got {plan.strategy}"
    assert any(r[0] == "single_gpu" and "served KV window too small" in r[2] for r in s2._rejected)


def test_request_plan_preserves_served_prefill_chunk_for_multimodal_within_cache(tmp_path):
    """#4018 Point 1: multimodal conversing requests (vlm / audio_llm) that fit in max_cache_len
    keep planned.seq_len (prefill chunk) instead of bumping it to causal_ar_bucket(orig_rows),
    while non-conversing kinds, max_cache_len=None, and exceeding requests keep existing behavior."""
    from neurobrix.serving import request_plan as rp
    InputConfig = _twin(_avail_branches()[0], "profiler").InputConfig

    def _lm_graph(comp_name: str):
        return {
            "component_name": comp_name,
            "input_tensor_ids": ["x"],
            "output_tensor_ids": ["y"],
            "tensors": {
                "x": {"shape": [1, "s0", 16], "dtype": "float16", "symbolic_shape": [1, "s0", 16]},
                "y": {"shape": [1, "s0", 16], "dtype": "float16", "symbolic_shape": [1, "s0", 16]},
            },
            "ops": {},
            "execution_order": [],
            "symbolic_context": {"symbols": {"s0": {"name": "seq_len", "trace_value": 128}}},
        }

    def _media_graph(comp_name: str, sym_name: str, default_len: int):
        return {
            "component_name": comp_name,
            "input_tensor_ids": ["m"],
            "output_tensor_ids": ["o"],
            "tensors": {
                "m": {"shape": [1, default_len, 8], "dtype": "float16", "symbolic_shape": [1, sym_name, 8]},
                "o": {"shape": [1, default_len, 8], "dtype": "float16", "symbolic_shape": [1, sym_name, 8]},
            },
            "ops": {},
            "execution_order": [],
            "symbolic_context": {"symbols": {sym_name: {"name": "media", "trace_value": default_len}}},
        }

    class _FakeFlow:
        def __init__(self, topology, *, seen=False, heard=False, media_len=64):
            self.topology = topology
            self.seen = [("image", "a")] if seen else []
            self.heard = ["a"] if heard else []
            self.messages, self.voice = None, {}
            self.container_name = "fake-mm"
            self._media_len = media_len
            self._graphs = {
                "language_model": _lm_graph("language_model"),
                "encoder": _media_graph("encoder", "s_med", media_len),
            }

        def graph(self, comp):
            return self._graphs[comp]

        def overrides(self, dag, ic):
            if dag.get("component_name") == "encoder":
                return {"s_med": self._media_len}
            return {}

        def freeze_media(self, ic=None):
            return None

    for kind, flag_kw in (("vlm", {"seen": True}), ("audio_llm", {"heard": True})):
        topo = {
            "flow": {"type": kind, "generation": {"lm_component": "language_model", "head_component": None}},
            "components": {"language_model": {}, "encoder": {}},
        }
        planned_flow = _FakeFlow(topo, media_len=64)
        planned = InputConfig(batch_size=1, seq_len=128, prefill_keys=3456, decode_tokens=128, flow=planned_flow)
        defaults = {"max_tokens": 128}

        # (a) Fits within max_cache_len AND media fits planned -> no replan at all (None)
        req_flow_fit = _FakeFlow(topo, media_len=64, **flag_kw)
        got_fit = rp._spoken_config({rp.READ: (req_flow_fit, 644)}, planned, defaults, topo, tmp_path, max_cache_len=3456)
        assert got_fit is None, f"{kind}: expected no replan when media and prompt fit cache, got {got_fit}"

        # (b) Fits within max_cache_len, media tower outgrows planned -> replans but preserves planned.seq_len=128
        req_flow_big = _FakeFlow(topo, media_len=550, **flag_kw)
        got_big = rp._spoken_config({rp.READ: (req_flow_big, 644)}, planned, defaults, topo, tmp_path, max_cache_len=3456)
        assert got_big is not None
        assert got_big.seq_len == 128, f"{kind}: expected planned.seq_len=128 preserved, got {got_big.seq_len}"

        # (c) Exceeds max_cache_len -> seq_len grows to causal_ar_bucket(4000) = 4096
        got_over = rp._spoken_config({rp.READ: (req_flow_fit, 4000)}, planned, defaults, topo, tmp_path, max_cache_len=3456)
        assert got_over is not None and got_over.seq_len >= 4096

        # (d) max_cache_len=None -> existing behavior preserved (seq_len grows to causal_ar_bucket(644)=1024)
        got_none = rp._spoken_config({rp.READ: (req_flow_fit, 644)}, planned, defaults, topo, tmp_path, max_cache_len=None)
        assert got_none is not None and got_none.seq_len == 1024

    # (e) Non-conversing kind with media -> existing behavior preserved even with max_cache_len > 0
    topo_nc = {
        "flow": {"type": "asr", "generation": {"lm_component": "language_model", "head_component": None}},
        "components": {"language_model": {}, "encoder": {}},
    }
    planned_nc = InputConfig(batch_size=1, seq_len=128, prefill_keys=3456, decode_tokens=128, flow=_FakeFlow(topo_nc, media_len=64))
    req_nc = _FakeFlow(topo_nc, media_len=64, heard=True)
    got_nc = rp._spoken_config({rp.READ: (req_nc, 644)}, planned_nc, {"max_tokens": 128}, topo_nc, tmp_path, max_cache_len=3456)
    assert got_nc is not None and got_nc.seq_len == 1024

    # (f) max_cache_len=0 (not > 0) -> existing behavior preserved (seq_len grows to 1024)
    topo_vlm = {
        "flow": {"type": "vlm", "generation": {"lm_component": "language_model", "head_component": None}},
        "components": {"language_model": {}, "encoder": {}},
    }
    planned_vlm = InputConfig(batch_size=1, seq_len=128, prefill_keys=3456, decode_tokens=128, flow=_FakeFlow(topo_vlm, media_len=64))
    got_zero = rp._spoken_config({rp.READ: (_FakeFlow(topo_vlm, media_len=64, seen=True), 644)}, planned_vlm, {"max_tokens": 128}, topo_vlm, tmp_path, max_cache_len=0)
    assert got_zero is not None and got_zero.seq_len == 1024
    got_zero_small = rp._spoken_config(
        {rp.READ: (_FakeFlow(topo_vlm, media_len=64, seen=True), 10), "max_tokens": 256},
        planned_vlm, {"max_tokens": 128}, topo_vlm, tmp_path, max_cache_len=0,
    )
    assert got_zero_small is None, "max_cache_len=0 is not a positive cache size so exceeds_cache must stay False" 

    # (g) one_pass flow with conversing vlm flag and prompt -> one_pass wins, rows not cleared
    import neurobrix.core.runtime.prompt_length as pl_mod
    orig_rpt = pl_mod.run_prompt_tokens
    pl_mod.run_prompt_tokens = lambda *a, **kw: 644
    try:
        topo_op = {
            "flow": {"type": "tts_llm", "vlm": True, "generation": {"lm_component": "language_model", "head_component": None}},
            "components": {"language_model": {}, "encoder": {}},
        }
        planned_op = InputConfig(batch_size=1, seq_len=128, prefill_keys=3456, decode_tokens=128, flow=_FakeFlow(topo_op, media_len=64))
        got_op = rp._spoken_config(
            {rp.READ: (_FakeFlow(topo_op, media_len=64, seen=True), 644), "prompt": "hello"},
            planned_op, {"max_tokens": 128}, topo_op, tmp_path, max_cache_len=3456,
        )
        assert got_op is not None and got_op.seq_len == 1024
    finally:
        pl_mod.run_prompt_tokens = orig_rpt


@BRANCHES
def test_qa4003_window_cap_freeze_born_and_media_cache_reset(branch, monkeypatch, tmp_path):
    """#4018 Point 3: kill the 5 surviving QA mutants from #4003:
    - {pytorch,triton} Q window cap off (crushed_served_cache caps min_reach by eff window)
    - {pytorch,triton} Q freeze no born (FlowBindings.freeze_media populates born_lengths)
    - Q cache not reset (use_media_cache resets _MEDIA_CACHE on exit)."""
    from neurobrix.core.runtime import spoken_lengths as sl

    # 1. Q cache not reset
    assert sl._MEDIA_CACHE.get() is None
    outer_cache = {"k": 1}
    inner_cache = {"k": 2}
    with sl.use_media_cache(outer_cache):
        assert sl._MEDIA_CACHE.get() is outer_cache
        with sl.use_media_cache(inner_cache):
            assert sl._MEDIA_CACHE.get() is inner_cache
        assert sl._MEDIA_CACHE.get() is outer_cache
    assert sl._MEDIA_CACHE.get() is None

    # 2. {branch} Q window cap off: effective window (300) < prompt_margin (128) + UNNAMED_ANSWER_TOKENS // 4 (1024)
    pck = _twin(branch, "per_card_kv")
    kv_at_window = SimpleNamespace(max_cache_len=300)
    other_kv = SimpleNamespace(max_cache_len=1500)
    ranked = [
        (500.0, "single_gpu", {}, []),
        (300.0, "zero3", {}, []),
    ]
    why = pck.crushed_served_cache(
        True, "single_gpu", kv_at_window, ranked, SimpleNamespace(), {}, SimpleNamespace(),
        read_defaults_fn=lambda c: {"max_tokens": None, "prompt_margin": 128},
        request_max_tokens_fn=lambda d: False,
        kv_declared_fn=lambda c: ("lm", {"window": 300}),
        max_context_fn=lambda: None,
        declined_why_fn=lambda name: None,
        candidate_cache_fn=lambda name, *a: (other_kv, None),
    )
    assert why is None, f"{branch}: expected window cap eff=300 to prevent declining kv_plan=300, got {why!r}"

    # 3. {branch} Q freeze no born: freeze_media must call born_lengths(self.graph(comp)) and cache self._born[comp]
    fb_mod = _twin(branch, "flow_bindings")
    topo = {
        "flow": {"type": "tts", "generation": {"lm_component": "talker"}},
        "components": {"talker": {}},
    }
    fb = fb_mod.FlowBindings(topo, tmp_path, "fake-tts")
    fb.graph = lambda comp: {"component_name": comp, "ops": {}, "tensors": {}, "execution_order": []}
    calls = []
    monkeypatch.setattr(sl, "spoken_frames", lambda t, c, d, v: calls.append(d.get("component_name")) or {"s_frames": 42})
    fb.freeze_media()
    assert calls == ["talker"], f"{branch}: freeze_media did not populate born_lengths (calls={calls})"
    assert fb.born_lengths({"component_name": "talker"}) == {"s_frames": 42}
    assert calls == ["talker"], f"{branch}: born_lengths re-computed after freeze_media"
