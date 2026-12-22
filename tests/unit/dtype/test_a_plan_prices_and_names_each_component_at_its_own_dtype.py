"""Every figure of a plan that depends on a width is read at the dtype of the component it describes, in both branches'
planners: its weights, its streamed blocks, its files dealt over cards, its cache, its operations' transients, its
slices, and the dtype its allocation carries to the executor.

A plan once carried one dtype for the whole model. A float32 VAE beside a float16 denoiser was priced at the
denoiser's width where a reader asked the plan instead of the component: its overflowing operations were sized at half
of what they hold, and no line said so."""
import importlib
import os
from types import SimpleNamespace

import pytest

from tests.unit.prism.test_a_quantized_request_is_priced_at_the_width_it_holds import _component, _container

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
MB = 1024 * 1024
STORED = {"pytorch": "compiled", "triton": "triton"}


def _twin(branch, module="solver"):
    return importlib.import_module(f"neurobrix.{branch}.prism.{module}")


def _solver(branch, **dtypes):
    solver = _twin(branch).PrismSolver()
    solver._mode = STORED[branch]
    solver._component_dtypes = dict(dtypes)
    return solver


def _memory(branch, name, weight_mb, activation_mb=0):
    return _twin(branch).ComponentMemory(component_name=name, weight_bytes=int(weight_mb * MB),
                                         activation_bytes=int(activation_mb * MB), overhead_bytes=0)


def _cards(branch, *capacities):
    S = _twin(branch)
    return [S.DeviceState(device_string=f"cuda:{i}", capacity_mb=mb, used_mb=0.0, components=[],
                          spec=SimpleNamespace(device_string=f"cuda:{i}", supports_dtypes=["float32", "float16"]))
            for i, mb in enumerate(capacities)]


# ───────────────────────────── the weights ─────────────────────────────

@BRANCHES
def test_a_component_s_weights_are_priced_at_the_width_it_holds_them_in(branch):
    """The toy decoder is stored in float16: computed in float32, it holds twice its stored bytes."""
    profile = _twin(branch, "loader").load_profile("v100-16g")
    request = _twin(branch, "profiler").InputConfig(batch_size=1, seq_len=2)

    def priced(dtype):
        comp = _component()
        comp.name = "lm"
        solver = _solver(branch, lm=dtype)
        dtypes = {"lm": dtype, "vae": {"float16": "float32", "float32": "float16"}[dtype]}    # a neighbour at the other
        weight = solver._compute_memory(_container(comp), [comp], request, profile, dtypes)["lm"].weight_bytes
        return weight, solver._weight_dtype_mult["lm"], sum(t["size_bytes"] for t in comp.weights_index["tensors"].values())

    half, half_mult, stored = priced("float16")
    full, full_mult, _ = priced("float32")
    assert (half, half_mult) == (stored, 1.0)
    assert (full, full_mult) == (2 * stored, 2.0)


@BRANCHES
def test_a_component_with_no_resolved_dtype_is_refused_by_name(branch):
    solver = _solver(branch, lm="float16")
    assert solver._run_dtype("lm") == "float16"
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: no run dtype is resolved for 'vae'"):
        solver._run_dtype("vae")


@BRANCHES
def test_a_scattered_component_s_blocks_weigh_what_the_cards_hold(branch):
    """Stored in float16 and computed in float32, a block packs twice its stored size on its card."""
    def used(mult):
        solver = _solver(branch, model="float32")
        solver._parse_blocks = lambda c, n: {"non_block_mb": 100.0, "non_block_keys": ["embed"],
                                             "blocks": {i: [f"b{i}"] for i in range(4)},
                                             "block_sizes": {i: 1000.0 for i in range(4)}}
        solver._get_component_dtype = lambda c, n: solver._run_dtype(n)
        solver._weight_dtype_mult = {"model": mult}
        mem = _memory(branch, "model", 20000, 10)
        _, cards = solver._try_block_scatter([("model", mem)], {"model": mem}, _cards(branch, 8000.0, 8000.0),
                                             {"model": {}}, SimpleNamespace(topology=None), container=None)
        return sum(card.used_mb for card in cards)
    stored = used(1.0)
    assert stored > 4100.0
    assert used(2.0) == pytest.approx(2 * stored)


@BRANCHES
def test_a_file_dealt_to_a_card_weighs_what_the_card_holds(branch):
    def used(mult):
        solver = _solver(branch, model="float32")
        solver._get_component_dtype = lambda c, n: solver._run_dtype(n)
        solver._usable_mb = lambda d: d.capacity_mb
        solver._weight_dtype_mult = {"model": mult}
        mem = _memory(branch, "model", 20000)
        files = {"model": {"a.safetensors": 1000 * MB, "b.safetensors": 1000 * MB}}
        container = SimpleNamespace(cache_path=None, get_graph=lambda n: {}, get_component=lambda n: None)
        placed = solver._try_weight_sharding([("model", mem)], {"model": mem}, _cards(branch, 8000.0, 8000.0), files,
                                             SimpleNamespace(topology=None), container)
        assert placed is not None
        return [card.used_mb for card in placed[1]]
    assert used(1.0) == [1000.0, 1000.0]
    assert used(2.0) == [2000.0, 2000.0]


# ───────────────────────────── the plan ─────────────────────────────

@BRANCHES
def test_each_allocation_carries_its_component_s_dtype_and_the_plan_the_widest(branch):
    dtypes = {"lm": "float16", "vae": "float32"}
    solver = _solver(branch, **dtypes)
    memory = {name: _memory(branch, name, 10) for name in dtypes}
    profile = _twin(branch, "loader").load_profile("v100-16g")
    plan = solver._build_plan({name: ("cuda:0", {}) for name in dtypes}, memory, _cards(branch, 16000.0), dtypes,
                              profile, "single_gpu")
    assert {name: a.dtype for name, a in plan.components.items()} == dtypes
    assert plan.target_dtype == "float32"


@BRANCHES
def test_the_reason_of_a_component_s_dtype_stays_with_the_plan(branch, tmp_path):
    """Printed under its component, and kept by a plan saved and loaded again."""
    dtypes, twin = {"lm": "float16", "vae": "float32"}, _twin(branch)
    memory = {name: _memory(branch, name, 10) for name in dtypes}
    plan = _solver(branch, **dtypes)._build_plan({name: ("cuda:0", {}) for name in dtypes}, memory,
                                                 _cards(branch, 16000.0), dtypes,
                                                 _twin(branch, "loader").load_profile("v100-16g"), "single_gpu")
    plan.components["lm"].dtype_reason = "why it is so"
    plan.save(tmp_path / "plan.json")
    loaded = twin.ExecutionPlan.load(tmp_path / "plan.json")
    assert {n: a.dtype_reason for n, a in loaded.components.items()} == {"lm": "why it is so", "vae": None}
    said = twin.explain_plan(plan)
    assert said.count("computed in") == 1 and "computed in float16: why it is so" in said


# ───────────────────────────── the decode cache ─────────────────────────────

def _decoding(branch, lm_dtype):
    """A planner whose decoder computes in `lm_dtype` beside a component that computes in the other width."""
    solver = _solver(branch, lm=lm_dtype, vae="float32" if lm_dtype == "float16" else "float16")
    solver._read_defaults = lambda c: {"max_tokens": 64, "prompt_margin": 32}
    solver._max_context = lambda: None
    solver._kv_sequences = lambda c: 1
    solver._kv_declared = lambda c: ("lm", {"layers": 2, "kv_heads": 4, "k_dim": 64, "v_dim": 64, "window": 512})
    return solver


@BRANCHES
def test_the_cache_is_priced_and_made_at_its_decoder_s_dtype(branch):
    container = SimpleNamespace(cache_path=None)
    half, full = _decoding(branch, "float16"), _decoding(branch, "float32")
    position = 2 * 4 * (64 + 64) * 2
    assert half._kv_token_bytes(container, "float16") == position
    for figure in ("_estimate_kv_cache_bytes", "_kv_min_bytes"):
        small = getattr(half, figure)(container)
        assert small and small % position == 0
        assert getattr(full, figure)(container) == 2 * small, figure
    for solver, dtype, width in ((half, "float16", 1), (full, "float32", 2)):
        plan = solver._compute_kv_cache_plan(container, remaining_vram_bytes=1 << 30)
        assert plan.dtype == dtype and plan.per_token_bytes == width * position


@BRANCHES
def test_a_flow_that_decodes_nothing_prices_no_cache(branch):
    solver = _solver(branch, vae="float32")
    solver._kv_declared = lambda c: None
    assert solver._estimate_kv_cache_bytes(None) == 0
    assert solver._kv_min_bytes(None) == 0
    assert solver._compute_kv_cache_plan(None, 1 << 30) is None
    assert solver._served_residency_bytes(None, {"vae": ("zero3:cuda:0", {})}, {}, [], None, 0) == 0


@BRANCHES
def test_the_floor_kept_for_a_served_session_is_at_its_decoder_s_dtype(branch):
    """What a streamed component may keep on the cache's card is the usable part less the session's floor cache."""
    def reserved(dtype):
        solver = _decoding(branch, dtype)
        solver._lm_component_name = None
        solver._usable_mb = lambda d: 100.0
        solver._cost_multiplier_on = lambda *a: 1.0
        card = _cards(branch, 200.0)[0]
        return solver._served_residency_bytes(SimpleNamespace(cache_path=None), {"vae": ("zero3:cuda:0", {})},
                                              {"vae": _memory(branch, "vae", 1000)}, [card], None, 0)
    floor_half = 100 * MB - reserved("float16")
    assert floor_half > 0
    assert 100 * MB - reserved("float32") == 2 * floor_half


# ───────────────────────────── the operations ─────────────────────────────

@BRANCHES
def test_an_operation_s_transient_is_sized_at_its_component_s_dtype(branch, monkeypatch):
    """The overflowing operations of a float32 component beside a float16 one, asked at four bytes, not at two."""
    profiler = _twin(branch, "profiler")
    asked = []
    real = profiler.ActivationProfiler.estimate_peak_memory

    def spy(self, *a, **kw):
        asked.append(kw["dtype_bytes"])
        return real(self, *a, **kw)
    monkeypatch.setattr(profiler.ActivationProfiler, "estimate_peak_memory", spy)
    solver = _solver(branch, vae="float32", lm="float16")
    solver._graph_as_executed = lambda comp, container: comp
    shape = [1, 4]
    graph = {"tensors": {t: {"shape": shape, "dtype": "float32"} for t in ("x", "y")}, "input_tensor_ids": ["x"],
             "output_tensor_ids": ["y"], "execution_order": ["r"],
             "ops": {"r": {"op_uid": "r", "op_type": "aten::relu", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"],
                           "input_shapes": [shape], "output_shapes": [shape], "attributes": {"args": []}}}}
    comps = [SimpleNamespace(name=n, graph=graph) for n in ("vae", "lm")]
    alloc = SimpleNamespace(device="cuda:0", memory_mb=1, shard_map={})
    profile = SimpleNamespace(devices=[SimpleNamespace(memory_mb=16000, get_device_string=lambda: "cuda:0")])
    solver._detect_op_level_tiling_pairs(None, comps, {"vae": alloc, "lm": alloc}, profile, profiler.InputConfig(batch_size=1))
    assert asked == [4, 2]


@BRANCHES
def test_a_slice_is_priced_at_its_component_s_dtype(branch, monkeypatch):
    work, TE = _twin(branch, "work"), _twin(branch, "time_estimate")
    asked = []
    monkeypatch.setattr(work, "component_work", lambda *a, weight_dtype, **k: asked.append(weight_dtype) or "work")
    monkeypatch.setattr(TE, "compute_seconds", lambda w, facts, dtype: asked.append(dtype) or 1.0)
    solver = _solver(branch, vae="float32", lm="float16")
    graph = {"execution_order": ["a", "b"], "ops": {}, "tensors": {}}
    solver._neural_components = [SimpleNamespace(name="vae", graph=graph)]
    solver._layer_stream_partitions = {"vae": SimpleNamespace(chunks=[
        {"first_op": "a", "last_op": "b", "symbol": "s", "unit": 1, "count": 2, "margin": 1}])}
    solver._request_sizing = {"vae": ({"s": 8}, None, None)}
    seconds = solver._sliced_stretch_seconds({"vae": ("cuda:0", {})}, {"vae": 3}, {"cuda:0": object()}, None)
    assert asked == ["float32", "float32"]
    assert seconds > 0


# ───────────────────────────── the seconds ─────────────────────────────

@BRANCHES
def test_each_component_s_work_is_counted_at_its_own_width(branch, monkeypatch):
    """The prompt pass and the token of a decoder, and the single pass of the component beside it."""
    work, profiler = _twin(branch, "work"), _twin(branch, "profiler")
    asked = []
    monkeypatch.setattr(work, "component_work", lambda *a, weight_dtype, **k: asked.append(weight_dtype) or work.Work(1, 1, 1))
    dtypes = {"vae": "float32", "lm": "float16"}
    solver = _solver(branch, **dtypes)
    graph = {"execution_order": [], "ops": {}, "tensors": {}, "input_tensor_ids": [], "output_tensor_ids": []}
    solver._neural_components = [SimpleNamespace(name=n, graph=graph) for n in dtypes]
    work.build_estimate_works(solver, None, profiler.InputConfig(batch_size=1, seq_len=2),
                              {"vae": ("once", 1), "lm": ("token", 4)}, {}, {}, [], set(),
                              profiler.ActivationProfiler, dtypes)
    assert asked == ["float32", "float16", "float16"]


@BRANCHES
def test_each_component_s_seconds_are_read_at_its_own_dtype(branch, monkeypatch):
    TE, work = _twin(branch, "time_estimate"), _twin(branch, "work")
    asked = []
    monkeypatch.setattr(TE, "compute_seconds", lambda w, facts, dtype: asked.append(("compute", dtype)) or 1.0)
    monkeypatch.setattr(TE, "decode_seconds", lambda w, facts, dtype, *a: asked.append(("decode", dtype)) or 1.0)
    rates = {"BF16": {side: {"cold": 12.0, "warm": 12.0} for side in ("device", "host")}}
    facts = TE.DeviceFacts(matmul_flops={}, memory_bps=9e11, h2d_bps=12e9, load_rates={STORED[branch]: rates}, gemv_rates={})
    one = work.Work(1, 1, 1)
    TE.plan_seconds("single_gpu", {"vae": "cuda:0", "lm": "cuda:0"}, {"vae": one, "lm": one}, {"vae": 1, "lm": 4},
                    {"cuda:0": facts}, None, {"vae": "float32", "lm": "float16"}, prompt={"lm": one},
                    engine=STORED[branch], stored={"vae": "bfloat16", "lm": "bfloat16"})
    assert asked == [("compute", "float32"), ("decode", "float16"), ("compute", "float16")]


@BRANCHES
def test_a_store_s_files_are_judged_at_the_dtype_its_allocation_carries(branch):
    """A float32 allocation cannot read float16 files as they are: the question names the allocation's dtype."""
    asked = []
    mode = ("triton",) if branch == "triton" else ()
    engine = (_twin(branch).engine_of,) if branch == "triton" else ()
    for dtype in ("float32", "float16"):
        _twin(branch, "host_ram_ledger").discrete_store_can_read_files(
            None, {"lm": "blocks"}, *mode, "lm", SimpleNamespace(dtype=dtype),
            lambda topo, container, wanted, *a: asked.append((topo, wanted)) or True, *engine)
    assert asked == [("blocks", "float32"), ("blocks", "float16")]


@BRANCHES
def test_a_component_s_cost_is_read_at_its_run_dtype_and_an_undeclared_one_is_refused(branch):
    solver = _solver(branch, vae="float32", lm="float16")
    container = SimpleNamespace(get_neural_components=lambda: [SimpleNamespace(name=n) for n in ("vae", "lm")])
    assert [solver._get_component_dtype(container, n) for n in ("vae", "lm")] == ["float32", "float16"]
    with pytest.raises(RuntimeError, match="no neural component named 'other'"):
        solver._get_component_dtype(container, "other")


# ───────────────────────────── the float16 range ─────────────────────────────

@BRANCHES
def test_a_weight_file_written_since_the_kept_answer_is_scanned_again(branch, tmp_path, monkeypatch):
    from neurobrix.core.dtype import calibration
    from tests.unit.prism.test_prism_asks_the_library_whether_weights_fit_float16 import _write_bf16_container
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path / "store")
    container = _write_bf16_container(tmp_path / "M", 0x477F)                     # 65280: in range
    shard = tmp_path / "M" / "components" / "model" / "weights" / "model.safetensors"
    os.utime(shard, (1, 1))
    assert _solver(branch)._component_beyond_float16(container, "model") is None
    raw = bytearray(shard.read_bytes())
    raw[-2:] = (0x4780).to_bytes(2, "little")                                     # 65536: past it
    shard.write_bytes(bytes(raw))
    os.utime(shard, (1, 1))
    assert _solver(branch)._component_beyond_float16(container, "model") is None  # the same file: the kept answer
    os.utime(shard, (2, 2))
    assert "65536" in _solver(branch)._component_beyond_float16(container, "model")


@BRANCHES
def test_weights_that_are_not_on_this_machine_are_answered_not_checked(branch, tmp_path):
    from neurobrix.core.dtype.creator import NOT_CHECKED
    (tmp_path / "components" / "model").mkdir(parents=True)
    assert _solver(branch)._component_beyond_float16(SimpleNamespace(cache_path=tmp_path), "model") == NOT_CHECKED


@BRANCHES
def test_a_scan_stopped_while_it_is_kept_leaves_the_answers_kept_before(branch, tmp_path, monkeypatch):
    """Written in place, a run stopped there left half a file and every later plan failed to parse it."""
    from neurobrix.core.dtype import calibration
    from tests.unit.prism.test_prism_asks_the_library_whether_weights_fit_float16 import _write_bf16_container
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path / "store")
    container = _write_bf16_container(tmp_path / "M", 0x477F)
    assert _solver(branch)._component_beyond_float16(container, "model") is None
    (kept,) = (tmp_path / "store").rglob("float16_range.json")
    before = kept.read_bytes()
    shard = tmp_path / "M" / "components" / "model" / "weights" / "model.safetensors"
    os.utime(shard, (7, 7))                                                       # to be scanned, and kept, again

    class Stopped(BaseException):
        pass

    def stopped(_src, _dst):
        raise Stopped
    monkeypatch.setattr(calibration.os, "replace", stopped)
    with pytest.raises(Stopped):
        _solver(branch)._component_beyond_float16(container, "model")
    assert kept.read_bytes() == before and [p.name for p in kept.parent.iterdir()] == [kept.name]


@BRANCHES
def test_a_container_not_open_on_disk_is_never_taken_as_fitting_float16(branch):
    with pytest.raises(RuntimeError, match="'model' is not open on disk"):
        _solver(branch)._component_beyond_float16(SimpleNamespace(cache_path=None), "model")
