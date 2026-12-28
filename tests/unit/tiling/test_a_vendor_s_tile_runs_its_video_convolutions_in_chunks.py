"""A vendor's tile that does not fit whole runs the 3-D convolutions its peak sits at in chunks of output frames
(`triton/prism/conv3d_chunks.py`), as a whole component over its budget already did. The plan prices each one as
nbxtensor declares the path it takes, and hands the run their names. A tile that runs in chunks of time takes the
longest exact ones that fit.

Red if a tile is priced whole when it runs in chunks (Open-Sora at 768x768 over 129 frames was refused on a 32 GB card),
if a convolution that gains nothing is cut, or if the plan forgets to name what it priced."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("nbxtensor")
from nbxtensor.shape import contiguous_strides  # noqa: E402
from nbxtensor.tuning import OperandSpec, conv3d_chunked_cost, conv3d_cost, tiling_sizes  # noqa: E402

from neurobrix.triton.core.module.operation_splitter import OperationSplitPlan  # noqa: E402
from neurobrix.triton.prism import conv3d_chunks as C3  # noqa: E402
from tests.unit.tiling.test_a_vendor_tiles_the_requests_it_says_and_runs_its_tail_once import (  # noqa: E402
    ABOVE, MB, RAMP, _solver, _sym, _write)

BIG, WEIGHT = (1, 256, 131, 258, 258), (256, 256, 3, 3, 3)
CONV = {"stride": [1, 1, 1], "padding": [0, 1, 1], "dilation": [1, 1, 1], "groups": 1, "has_bias": True, "transposed": False}


def _held(cost, x, w, padding=(0, 1, 1), dtype="float16"):
    priced = cost(*(OperandSpec(s, contiguous_strides(s), dtype) for s in (x, w)), [1, 1, 1], list(padding), [1, 1, 1], 1,
                  True, dtype, None)
    return priced.peak_bytes - sum(b.nbytes for b in priced.outputs)


def test_a_convolution_is_priced_as_the_path_it_takes():
    priced = C3.DeclaredWorkspace([None], "float16", ["cut"])
    whole, cut = (priced(BIG, WEIGHT, dict(CONV, op_uid=uid), 2, 2) for uid in ("whole", "cut"))
    assert (whole, cut) == (_held(conv3d_cost, BIG, WEIGHT), _held(conv3d_chunked_cost, BIG, WEIGHT))
    assert cut < whole
    wide = C3.DeclaredWorkspace([None], "float32")(BIG, WEIGHT, dict(CONV, op_uid="a"), 4, 4)
    assert wide == _held(conv3d_cost, BIG, WEIGHT, dtype="float32")


@pytest.mark.parametrize("dtype, two_bytes", [("float16", "float16"), ("bfloat16", "bfloat16"), ("float32", "float16"), (None, "float16")])
def test_a_convolution_is_priced_as_its_graph_states_it(monkeypatch, dtype, two_bytes):
    """Its bias, and the half its two bytes are: the component's own, fp16 where it computes wider."""
    met = []
    monkeypatch.setattr("nbxtensor.tuning.conv3d_cost", lambda x, w, s, p, d, groups, bias, out, unit: met.append(
        (x.dtype, out, groups, bias, unit)) or SimpleNamespace(peak_bytes=10 * unit, outputs=[SimpleNamespace(nbytes=4)]))
    priced = C3.DeclaredWorkspace([1, 3, 2], dtype)
    assert priced(BIG, WEIGHT, dict(CONV, op_uid="a"), 2, 2) == 26           # the dearest card's, less its result
    priced(BIG, WEIGHT, dict(CONV, op_uid="b", has_bias=False, groups=2), 2, 4)
    assert met[1] == (two_bytes, two_bytes, 1, True, 3) and met[3] == (two_bytes, "float32", 2, False, 1)


def test_the_ones_that_hold_as_much_go_with_it_and_a_small_one_stays_whole():
    priced = C3.DeclaredWorkspace([None], "float16", ["done"])
    larger, small = (1, 256, 140, 258, 258), (1, 16, 5, 30, 30)
    for uid, x, w in (("a", BIG, WEIGHT), ("b", larger, WEIGHT), ("small", small, (16, 16, 3, 3, 3)), ("done", BIG, WEIGHT)):
        priced(x, w, dict(CONV, op_uid=uid), 2, 2)
    priced(BIG, WEIGHT, dict(CONV, op_uid="turned", transposed=True), 2, 2)
    assert priced.lighter_in_chunks("a") == {"a", "b"} and priced.lighter_in_chunks("b") == {"b"}
    for uid in ("small", "done", "turned", "a_group_norm"):      # gains nothing, already cut, transposed, not one of them
        assert priced.lighter_in_chunks(uid) == set(), uid


class _Priced(C3.DeclaredWorkspace):
    def __init__(self, light):
        self.light = light

    def lighter_in_chunks(self, uid):
        return self.light.get(uid, frozenset())


def test_a_tile_cuts_what_its_peak_sits_at_until_it_fits_or_nothing_is_gained():
    peaks = {frozenset(): (90, "a"), frozenset("ab"): (70, "c"), frozenset("abc"): (50, "norm")}
    asked = []

    def peak_of(chunked):
        asked.append(chunked)
        return (*peaks[chunked], _Priced({"a": frozenset("ab"), "c": frozenset("c")}))
    assert C3.of_a_tile(peak_of, 90) == (frozenset(), 90) and asked == [frozenset()]
    assert C3.of_a_tile(peak_of, 89) == (frozenset("ab"), 70)
    assert C3.of_a_tile(peak_of, 60) == (frozenset("abc"), 50)
    assert C3.of_a_tile(peak_of, 10) == (frozenset("abc"), 50)               # the least it can hold, over the budget
    assert C3.of_a_tile(lambda chunked: (90, "a", None), 10) == (frozenset(), 90)     # an engine that has no such path


def test_a_whole_component_cuts_the_convolutions_over_its_budget():
    def conv(uid, x, w, **at):
        nd = len(x) - 2
        at.setdefault("stride", [1] * nd)
        at.setdefault("padding", [0] * nd)
        at.setdefault("dilation", [1] * nd)
        at.setdefault("transposed", False)
        at.setdefault("groups", 1)
        return uid, {"op_type": "aten::convolution", "input_tensor_ids": [uid + "x", uid + "w"], "attributes": at}, x, w
    graph = {"ops": {}, "tensors": {}, "execution_order": []}
    for uid, op, x, w in (conv("big", BIG, WEIGHT, padding=[0, 1, 1]), conv("small", (1, 16, 5, 30, 52), (16, 16, 3, 3, 3)),
                          conv("flat", (1, 128, 480, 832), (128, 128, 3, 3)), conv("turned", BIG, WEIGHT, padding=[0, 1, 1], transposed=True)):
        graph["ops"][uid] = op
        graph["tensors"].update({uid + "x": {"shape": x}, uid + "w": {"shape": w}})
        graph["execution_order"].append(uid)
    graph["ops"]["add"] = {"op_type": "aten::add", "input_tensor_ids": ["bigx", "bigx"]}
    graph["ops"]["mix"] = {"op_type": "aten::matmul", "input_tensor_ids": ["bigx", "bigw"],         # five axes, and no convolution
                           "attributes": {"padding": [0, 1, 1]}}
    graph["ops"]["fed"] = {"op_type": "aten::convolution", "input_tensor_ids": ["bigx"]}         # its weight is no tensor
    graph["execution_order"] += ["add", "mix", "fed"]
    sized = SimpleNamespace(_resolve_shape=lambda meta, symbols: meta["shape"])
    need, _frame = tiling_sizes().conv3d_need(BIG, WEIGHT, 1, [0, 1, 1], 1, 2, 2)
    assert C3.over_the_op_budget(graph, sized, {}, 2, need - 1) == ["big"]
    assert C3.over_the_op_budget(graph, sized, {}, 2, need) == []


def test_a_component_in_tiles_keeps_only_what_its_tile_asked():
    whole = {"vae": OperationSplitPlan("vae"), "upscaler": OperationSplitPlan("upscaler")}
    whole["vae"].add_tiled_op("norm", "custom::rms_norm", 8)
    kept = C3.of_tiled_components(whole, {"vae": {"vendor": "ramp_crop", "conv3d_chunks": ["b", "a"]}}, OperationSplitPlan)
    assert kept["upscaler"] is whole["upscaler"] and kept["vae"].component_name == "vae"
    assert kept["vae"].conv3d_chunks == ["b", "a"] and kept["vae"].tiled_ops == [] and kept["vae"].inplace_adds == []
    for spec in ({"vendor": "ramp_crop"}, "a tile"):
        assert set(C3.of_tiled_components(whole, {"vae": spec}, OperationSplitPlan)) == {"upscaler"}


def _convolution(channels):
    """[batch, channels, time, height, width] through one 3-D convolution of three taps that keeps its extents."""
    dims = [_sym("s0"), channels, _sym("s1"), _sym("s2", 14), _sym("s3", 22)]
    held = [1, channels, 1, 14, 22]
    weight = [channels, channels, 3, 3, 3]
    return {"format": "tensor_dag", "version": "0.1", "input_tensor_ids": ["input::z"], "output_tensor_ids": ["conv::out_0"],
            "tensors": {"input::z": {"input_name": "z", "dtype": "float16", "shape": held, "symbolic_shape": {"dims": dims}},
                        "param::w": {"dtype": "float16", "shape": weight, "is_parameter": True,
                                     "symbolic_shape": {"dims": weight}},
                        "conv::out_0": {"dtype": "float16", "shape": held, "symbolic_shape": {"dims": dims}}},
            "ops": {"conv": {"op_type": "aten::convolution", "input_tensor_ids": ["input::z", "param::w"],
                             "output_tensor_ids": ["conv::out_0"], "input_shapes": [held, weight],
                             "attributes": {"stride": [1, 1, 1], "padding": [1, 1, 1], "dilation": [1, 1, 1], "transposed": False, "groups": 1}}},
            "execution_order": ["conv"],
            "symbolic_context": {"symbols": {
                sid: {"name": name, "trace_value": 1, "source": f"input::z::dim_{dim}", "constraints": {"min": 1}}
                for sid, name, dim in (("s0", "batch", 0), ("s1", "time", 2), ("s2", "height", 3), ("s3", "width", 4))},
                "expressions": {}}}


def _v100():
    from neurobrix.triton.prism.loader import load_profile
    return load_profile("v100-32g")


def _planned(tmp_path, monkeypatch, budget_mb=None):
    if not (tmp_path / "components").exists():
        _write(tmp_path, "vae", _convolution(2048), dict(RAMP, **ABOVE))
    s, container, memory = _solver("triton", tmp_path, monkeypatch, (60, 90), frames=1601)
    s._planned_profile = profile = _v100()
    s._container_of_the_test = container
    if budget_mb is not None:
        monkeypatch.setattr(s, "_tile_budget", lambda name, beside: budget_mb * MB)
    s._declared_streams(container, memory, profile)
    return s, s._component_tiling["vae"]


def test_the_plan_names_the_convolutions_it_priced_in_chunks(tmp_path, monkeypatch):
    s, whole = _planned(tmp_path, monkeypatch, budget_mb=1 << 20)
    s, cut = _planned(tmp_path, monkeypatch, budget_mb=1)
    assert "conv3d_chunks" not in whole and cut["conv3d_chunks"] == ["conv"]
    tile = (1, 2048, 401, 30, 45)
    saved = [_held(c, tile, (2048, 2048, 3, 3, 3), padding=(1, 1, 1)) for c in (conv3d_cost, conv3d_chunked_cost)]
    # the graph's convolution has no bias: the two paths lose the same buffer or none by it
    assert 0 < whole["tiled_activation_bytes"] - cut["tiled_activation_bytes"] <= saved[0]


def test_the_room_of_a_tile_leaves_the_images_held_beside_it(tmp_path, monkeypatch):
    """What the plan counts beside the tile (its ends, and the seam it keeps to blend) is what the tile's room leaves."""
    held, cut = [], C3.of_a_tile
    monkeypatch.setattr(C3, "of_a_tile", lambda walk, room: held.append((room, *cut(walk, room))) or held[-1][1:])
    _write(tmp_path, "vae", _convolution(2048), dict(RAMP, **ABOVE))
    s, container, memory = _solver("triton", tmp_path, monkeypatch, (60, 90), frames=161)
    monkeypatch.setattr(s, "_tile_budget", lambda name, beside: -beside)
    s._planned_profile = profile = _v100()
    s._declared_streams(container, memory, profile)
    (room, _names, peak), = held
    assert -room == s._component_tiling["vae"]["tiled_activation_bytes"] - peak


def test_a_component_tiled_op_by_op_is_priced_with_its_convolutions_as_they_run(tmp_path, monkeypatch):
    from neurobrix.triton.prism.profiler import InputConfig
    s, _spec = _planned(tmp_path, monkeypatch)
    s._container_of_the_test.cache_path = tmp_path
    s._neural_components = [SimpleNamespace(name="vae", graph=_convolution(2048), weights_index=None)]
    asked = InputConfig(batch_size=1, height=480, width=720, num_frames=1601, vae_scale=8, temporal_compression=4)
    whole, cut = OperationSplitPlan("vae"), OperationSplitPlan("vae")
    cut.add_conv3d_chunk("conv")
    held = [s._tiled_peak_bytes(s._container_of_the_test, "vae", plan, s._profile, asked)[0] for plan in (whole, cut)]
    assert held[1] < held[0]


def test_the_solved_plan_hands_the_run_the_convolutions_of_the_tile(tmp_path, monkeypatch):
    """From a container on disk to the plan the runner reads, through the solve and its record."""
    import json
    from neurobrix import branch_door
    from neurobrix.nbx import NBXContainer
    from neurobrix.triton.prism.profiler import InputConfig
    from neurobrix.triton.prism.solver import PrismSolver, explain_plan, plan_record
    from tests.unit.prism._pinned_machine import V100_32GB, pin_dedicated_card, pin_host, pin_no_calibration, profile
    pin_dedicated_card(monkeypatch, 32501, 306, "a 32 GB V100")
    pin_host(monkeypatch, 257530, 200000, "its host")
    pin_no_calibration(monkeypatch)
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])     # the vendor files are read on this branch's side
    root = tmp_path / "Synth-Tiled-VAE"
    root.mkdir()
    _write(root, "vae", _convolution(1024), dict(RAMP, **ABOVE))
    (root / "runtime").mkdir(exist_ok=True)
    for path, held in (
            ("manifest.json", {"nbx_container_version": "0.2", "model_name": "Synth-Tiled-VAE", "family": "video", "dtype": "float16",
                               "components": {"vae": {"type": "neural", "backbone": "vae", "blocks": 0, "globals": 1}}}),
            ("topology.json", {"flow": {"type": "iterative_process", "pre_loop": [], "loop": {"components": []},
                                        "post_loop": ["vae"]}}),
            ("runtime/variables.json", {}), ("runtime/defaults.json", {}),
            ("components/vae/profile.json", {"config": {"creator_dtype": "float16"}}), ("components/vae/runtime.json", {}),
            ("components/vae/neurotax_map.json", {}), ("components/vae/weights_index.json", {"tensors": {}})):
        (root / path).write_text(json.dumps(held))
    monkeypatch.setattr(PrismSolver, "_tile_budget", lambda self, name, beside: 1 * MB)
    request = InputConfig(batch_size=1, height=480, width=720, num_frames=2001, vae_scale=8, temporal_compression=4)
    solver = PrismSolver()
    plan = solver.solve_smart(NBXContainer.load(str(root)), profile(V100_32GB), request, mode="triton")
    assert solver._unmeasured == {"vae"}                         # fp16, and no record of its magnitudes
    assert plan.component_tiling["vae"]["conv3d_chunks"] == ["conv"]
    assert plan.operation_split["vae"].conv3d_chunks == ["conv"]
    assert "1 3-D convolutions in chunks of frames" in explain_plan(plan)
    assert plan_record(plan)["component_tiling"]["vae"]["conv3d_chunks"] == ["conv"]


def test_a_tile_is_held_beside_the_weights_and_the_clip_as_the_arena_holds_them(tmp_path, monkeypatch):
    s, _spec = _planned(tmp_path, monkeypatch)
    card = min(d.memory_mb for d in s._profile.devices) * MB
    room = tiling_sizes().op_budget_bytes(int(card), 1 * MB)                      # the memory stub's one MB of weights
    assert s._tile_budget("vae", 5 * MB) == pytest.approx(room / s._triton_arena_factor() - 5 * MB)
    s._profile = SimpleNamespace(devices=[SimpleNamespace(memory_mb=m) for m in (32000, 16000)])      # the smallest card's
    assert s._tile_budget("vae", 0) == pytest.approx(tiling_sizes().op_budget_bytes(16000 * MB, 1 * MB) / s._triton_arena_factor())
    s._profile = None
    assert s._tile_budget("vae", 5 * MB) == float("inf")


@pytest.mark.parametrize("fits, asked, schedule", [(True, 1, [1, 14]), (False, 2, [1, 27])])
def test_a_tile_s_stream_takes_the_longest_chunks_that_fit(tmp_path, monkeypatch, fits, asked, schedule):
    from neurobrix.triton.prism.loader import load_profile
    _write(tmp_path, "vae", _convolution(4), dict(RAMP, **ABOVE))
    s, container, memory = _solver("triton", tmp_path, monkeypatch, (60, 90))
    s._planned_profile = profile = load_profile("v100-32g")
    monkeypatch.setattr(s, "_stream_declaration", lambda c, name: {"states": []})
    rooms, held = [], []
    monkeypatch.setattr(s, "_tile_budget", lambda name, beside: held.append(beside) or 77 * MB)

    def stream(container, name, room):
        rooms.append(room)
        if room is None:
            return {"schedule": [1, 27], "activation_bytes": 99 * MB, "park_states": False}
        return {"schedule": [1, 14], "activation_bytes": 70 * MB, "park_states": False} if fits else None
    monkeypatch.setattr(s, "_temporal_stream", stream)
    s._declared_streams(container, memory, profile)
    assert s._component_tiling["vae"]["tile_stream"] == schedule and rooms == [77 * MB, None][:asked]
    assert held == [s._component_tiling["vae"]["tiled_activation_bytes"] - (70 if fits else 99) * MB]     # its ends and its seam


def test_the_solver_prices_a_component_s_two_bytes_as_its_own_half(tmp_path, monkeypatch):
    s, _container, _memory = _solver("triton", tmp_path, monkeypatch, (60, 90))
    priced = s._conv3d_workspace(_v100(), "bfloat16", ["cut"])
    assert priced._names[2] == "bfloat16" and priced._chunked == {"cut"}


@pytest.mark.parametrize("unmeasured", [set(), {"vae"}])
def test_the_solver_s_refusal_names_the_components_it_never_measured(tmp_path, monkeypatch, unmeasured):
    s, _container, memory = _solver("triton", tmp_path, monkeypatch, (60, 90))
    s._unmeasured = unmeasured
    card = SimpleNamespace(device_string="cuda:0", capacity_mb=300.0, spec=SimpleNamespace(has_unified_memory=False))
    with pytest.raises(RuntimeError, match="No plan fits") as refused:
        s._fail_error(list(memory.items()), [card], host_mb=1000.0)
    assert ("`neurobrix calibrate`" in str(refused.value)) is bool(unmeasured)


def test_a_refusal_says_what_was_never_measured(monkeypatch):
    """A plan refused on activations held in fp32 for want of a record names the command that measures one."""
    from neurobrix.core.runtime import first_measure, precision_contract
    from neurobrix.triton.prism import runtime_widths
    said = first_measure.unmeasured_said({"vae", "transformer"})
    assert "`neurobrix calibrate`" in said and "transformer, vae held in fp32" in said and said.endswith("\n")
    assert first_measure.unmeasured_said(()) == ""
    monkeypatch.delenv(precision_contract.FLAG_ENV, raising=False)
    monkeypatch.setattr(precision_contract, "load_calibration", lambda *a: None)
    priced = {dtype: runtime_widths.plan_time_contract("a_model", "vae", {"ops": {}}, dtype) for dtype in ("float16", "float32")}
    assert priced["float16"].unmeasured and not priced["float16"].safe and not priced["float32"].unmeasured
    monkeypatch.setenv(precision_contract.FLAG_ENV, "0")        # asked for: nothing is missing
    assert not runtime_widths.plan_time_contract("a_model", "vae", {"ops": {}}, "float16").unmeasured
