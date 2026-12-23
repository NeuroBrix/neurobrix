"""A vendor's tiling says which requests it tiles (`tiles_when`) and what it runs once on the whole output
(`tail_component`). CogVideoX tiles a latent larger than a tile and decodes any other whole, in its chunks of time;
Allegro tiles every request, and its encoder's last layer reads the sum of the tiles, never one tile. Open-Sora tiles
only a large picture, and what follows its encoder runs on a small one too.

The engine tiled every request of a component that declares a tiling and ran nothing after the join. The plan and the
run each read the two facts, on both branches; a declaration without them is refused by name.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module import vendor_tiling as cut

BRANCHES = ("pytorch", "triton")
MB = 1024 * 1024
AXES = {"in_axes": [3, 4], "out_axes": [3, 4]}
RAMP = {"method": "ramp_crop", "tile": [30, 45], "stride": [25, 36], "blend": [40, 72], "crop": [200, 288],
        "source": ["the vendor's file"], **AXES}
SUM = {"method": "mask_sum", "tile_in": [6, 40, 40], "stride_in": [4, 25, 30], "tile_out": [24, 40, 40],
       "stride_out": [16, 25, 30], "in_axes": [2, 3, 4], "out_axes": [2, 3, 4],
       "out_scale": [[4, 1], [1, 1], [1, 1]], "source": ["the vendor's file"]}
ABOVE = {"tiles_when": "latent_extent_above_tile", "tail_component": None}
EVERY = {"tiles_when": "always", "tail_component": None}


def _module(branch, path):
    if branch == "pytorch":
        pytest.importorskip("torch")
    return importlib.import_module(f"neurobrix.{branch}.{path}")


# ---- the two facts

@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("facts, said", [
    ({"tail_component": None}, "no 'tiles_when'"),
    ({"tiles_when": "always"}, "no 'tail_component'"),
    ({"tiles_when": "sometimes", "tail_component": None}, "'tiles_when' = 'sometimes'"),
    ({"tiles_when": "always", "tail_component": 3}, "'tail_component' = 3"),
])
def test_a_declaration_that_does_not_say_is_refused_by_name(branch, facts, said, tmp_path):
    ts = _module(branch, "prism.temporal_stream")
    _write(tmp_path, "vae", {}, dict(RAMP, **facts))
    with pytest.raises(ContractRefusal) as refused:
        ts.load_vendor_tiling(tmp_path, "vae")
    assert said in str(refused.value) and "vendor_tiling.json" in str(refused.value)


@pytest.mark.parametrize("decl, extents, tiled", [
    (dict(RAMP, **ABOVE), [30, 45], False), (dict(RAMP, **ABOVE), [31, 45], True), (dict(RAMP, **ABOVE), [30, 46], True),
    (dict(RAMP, **ABOVE), [1, 1], False), (dict(RAMP, **EVERY), [1, 1], True),
    (dict(SUM, **ABOVE), [99, 40, 40], False), (dict(SUM, **ABOVE), [1, 41, 40], True), (dict(SUM, **ABOVE), [1, 40, 41], True)])
def test_a_vendor_tiles_above_its_tile_s_height_or_width_alone(decl, extents, tiled):
    assert cut.tiles(decl, extents) is tiled


# ---- the graph the cut feeds

def _sym(sid, built=1):
    return {"type": "symbol", "id": sid, "trace": built}


def _times(dim, n):
    return {"type": "mul", "left": dim, "right": n, "trace": dim["trace"] * n} if n != 1 else dim


def _graph(channels_in=4, channels_out=4, scale_t=1, scale=1, fixed_height=None, coupled=False):
    """[batch, channels, time, height, width] through one operation: `scale_t` frames out for each one in, `scale` rows
    and columns."""
    b, t, h, w = _sym("s0"), _sym("s1"), _sym("s2", 14), _sym("s3", 22)
    head = [b, channels_in, t, fixed_height or h, w]
    tail = [b, channels_out, _times(t, scale_t), fixed_height or _times(h, scale), _times(w, scale)]
    kind = "aten::native_group_norm" if coupled else "aten::relu"
    return {"format": "tensor_dag", "version": "0.1", "input_tensor_ids": ["input::z"], "output_tensor_ids": ["op::out_0"],
            "tensors": {"input::z": {"input_name": "z", "dtype": "float16", "shape": [1, channels_in, 1, 14, 22],
                                      "symbolic_shape": {"dims": head}},
                        "op::out_0": {"dtype": "float16", "shape": [1, channels_out, scale_t, 14 * scale, 22 * scale],
                                        "symbolic_shape": {"dims": tail}}},
            "ops": {"op": {"op_type": kind, "input_tensor_ids": ["input::z"], "output_tensor_ids": ["op::out_0"],
                           "attributes": {"args": [{"type": "tensor", "tensor_id": "input::z"}]}}},
            "execution_order": ["op"],
            "symbolic_context": {"symbols": {
                sid: {"name": name, "trace_value": 1, "source": f"input::z::dim_{dim}", "constraints": {"min": 1}}
                for sid, name, dim in (("s0", "batch", 0), ("s1", "time", 2), ("s2", "height", 3), ("s3", "width", 4))},
                "expressions": {}}}


def _write(root: Path, comp: str, graph: dict, decl=None) -> None:
    d = root / "components" / comp
    d.mkdir(parents=True)
    (d / "graph.json").write_text(json.dumps(graph))
    (d / "profile.json").write_text(json.dumps({"config": {}}))
    if decl is not None:
        sha = hashlib.sha256((d / "graph.json").read_bytes()).hexdigest()
        (d / "vendor_tiling.json").write_text(json.dumps(dict(decl, format="vendor_tiling", version=1, clip_graph_sha256=sha)))


def test_the_axes_a_vendor_cuts_are_symbols_of_the_graph():
    assert cut.tiled_symbols(_graph(), "vae", SUM) == ["s1", "s2", "s3"]
    assert cut.tiled_symbols(_graph(), "vae", dict(RAMP, in_axes=[4, 3])) == ["s3", "s2"]
    with pytest.raises(RuntimeError, match=r"'vae' cuts axis 3 of its input, and its graph holds that axis at 60"):
        cut.tiled_symbols(_graph(fixed_height=60), "vae", RAMP)


def test_a_tensor_fed_to_a_component_binds_its_symbols_or_is_refused():
    assert cut.fed_symbols(_graph(), "tail", [2, 4, 5, 6, 7]) == {"batch": 2, "time": 5, "height": 6, "width": 7}
    for shape in ([2, 3, 5, 6, 7], [4, 5, 6, 7], [2, 4, 5, 6, 7, 8]):
        with pytest.raises(RuntimeError, match="'tail' reads .* feeds it"):
            cut.fed_symbols(_graph(), "tail", shape)
    two = _graph()
    two["input_tensor_ids"].append("op::out_0")
    with pytest.raises(RuntimeError, match="feeds 'tail' one tensor"):
        cut.fed_symbols(two, "tail", [2, 4, 5, 6, 7])
    two["tensors"]["op::out_0"]["is_parameter"] = True                      # a weight is not fed
    assert cut.fed_symbols(two, "tail", [2, 4, 5, 6, 7])["width"] == 7


def test_the_ends_of_a_component_are_its_output_and_what_it_is_fed():
    clip = _graph(scale=8)
    clip["input_tensor_ids"].append("param::w")
    clip["tensors"]["param::w"] = {"is_parameter": True, "symbolic_shape": {"dims": [1000]}}               # a weight is not fed
    out, given = 4 * 2 * 40 * 48, 4 * 2 * 5 * 6
    assert cut.ends_of(clip, {"s0": 1, "s1": 2, "s2": 5, "s3": 6}, 2) == ([1, 4, 2, 40, 48], out * 2, given * 2)


def test_the_tiles_are_summed_into_the_extent_the_vendor_states():
    decl = dict(SUM, out_axes=[1, 3, 4], out_scale=[[1, 4], [1, 8], [2, 8]])
    assert cut.summed_shape(decl, [1, 9, 4, 9, 9], [88, 720, 1280]) == [1, 22, 4, 90, 320]


# ---- the plan

def _solver(branch, root, monkeypatch, latent, frames=16, held=()):
    prism = _module(branch, "prism.solver")
    s = prism.PrismSolver()
    s._mode = "compiled" if branch == "pytorch" else "triton"
    s._input_config = _module(branch, "prism.profiler").InputConfig(
        batch_size=1, height=latent[0] * 8, width=latent[1] * 8, num_frames=frames, vae_scale=8, temporal_compression=4)
    s._component_tiling, s._component_stream, s._component_tails = {}, {}, {}
    monkeypatch.setattr(s, "_run_dtype", lambda name: "float16")
    monkeypatch.setattr(s, "_activation_widths", lambda *a, **k: None)
    monkeypatch.setattr(s, "_overhead_bytes", lambda *a: 0)
    monkeypatch.setattr(s, "_kv_declared", lambda c: None)
    monkeypatch.setattr(_module(branch, "prism.served_prefill"), "price_chunk_mask", lambda *a, **k: None)
    memory = {name: prism.ComponentMemory(name, weight_bytes=w * MB, activation_bytes=9000 * MB, overhead_bytes=0)
              for name, w in dict(held or {"vae": 1}).items()}
    return s, SimpleNamespace(_cache_path=root), memory


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("latent, tiled", [((30, 45), False), ((31, 45), True), ((30, 46), True)])
def test_the_plan_tiles_the_requests_the_vendor_tiles(branch, latent, tiled, tmp_path, monkeypatch):
    _write(tmp_path, "vae", _graph(coupled=True, scale=8), dict(RAMP, **ABOVE))
    s, container, memory = _solver(branch, tmp_path, monkeypatch, latent)
    s._declared_streams(container, memory, None)
    assert (s._component_tiling.get("vae") or {}).get("vendor") == ("ramp_crop" if tiled else None)
    spec = s._spatial_component_tiling(container, "vae", memory["vae"], 16384)
    assert bool(spec) is tiled, s._tiling_declined
    assert s._tiling_exactness["vae"]["exact"] is tiled
    if tiled:
        assert spec["vendor"] == "ramp_crop"
        assert s._component_tails == {}
        assert spec["tiled_activation_bytes"] == s._component_tiling["vae"]["tiled_activation_bytes"]
    else:                                # its group norm couples space: no tile the engine sizes takes the vendor's place
        assert "not the untiled component" in s._tiling_exactness["vae"]["why"]


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("latent, tiled", [((30, 45), False), ((30, 46), True)])
def test_a_request_the_vendor_does_not_tile_runs_in_its_chunks_of_time(branch, latent, tiled, tmp_path, monkeypatch):
    _write(tmp_path, "vae", _graph(coupled=True, scale=8), dict(RAMP, **ABOVE))
    s, container, memory = _solver(branch, tmp_path, monkeypatch, latent)
    chunks = {"schedule": [3, 2], "activation_bytes": 70 * MB, "park_states": False}
    monkeypatch.setattr(s, "_stream_declaration", lambda c, name: {"vendor_chunks": {"length": 2}})
    monkeypatch.setattr(s, "_temporal_stream", lambda *a, **k: dict(chunks))
    s._declared_streams(container, memory, None)
    spec = s._spatial_component_tiling(container, "vae", memory["vae"], 16384)
    if tiled:                            # each tile in its chunks, and the component is no stream of its own
        assert "vae" not in s._component_stream and spec["vendor"] == "ramp_crop" and spec["tile_stream"] == [3, 2]
        joined, fed = 4 * 4 * 240 * 368 * 2, 4 * 4 * 30 * 46 * 2             # float16
        overlapping = int(joined * (30 / 25) * (45 / 36))                    # every decoded tile, kept until the blend
        assert spec["tiled_activation_bytes"] == 70 * MB + joined + fed + overlapping
    else:
        assert "vae" not in s._component_tiling and s._component_stream["vae"]["schedule"] == [3, 2]
        assert spec == {"stream": True, "tiled_activation_bytes": 70 * MB, "schedule": [3, 2]}


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_stream_no_vendor_asks_for_is_left_to_the_rung_that_needs_it(branch, tmp_path, monkeypatch):
    _write(tmp_path, "vae", _graph(coupled=True, scale=8), dict(RAMP, **ABOVE))
    s, container, memory = _solver(branch, tmp_path, monkeypatch, (30, 45))
    monkeypatch.setattr(s, "_stream_declaration", lambda c, name: {"min_length": 2})
    monkeypatch.setattr(s, "_temporal_stream", lambda *a, **k: pytest.fail("streamed before any rung needs it"))
    s._declared_streams(container, memory, None)
    assert s._component_stream == {} and memory["vae"].activation_bytes == 9000 * MB


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_vendor_s_chunks_with_no_schedule_refuse_the_plan(branch, tmp_path, monkeypatch):
    _write(tmp_path, "vae", _graph(coupled=True, scale=8), dict(RAMP, **ABOVE))
    s, container, memory = _solver(branch, tmp_path, monkeypatch, (30, 45))
    monkeypatch.setattr(s, "_stream_declaration", lambda c, name: {"vendor_chunks": {"length": 2}})
    monkeypatch.setattr(s, "_temporal_stream", lambda *a, **k: None)
    s._stream_declined = {"vae": "an odd clip"}
    with pytest.raises(RuntimeError, match="'?vae'?s vendor runs it in temporal chunks.*an odd clip"):
        s._declared_streams(container, memory, None)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_request_that_gives_a_tiled_axis_no_extent_is_refused(branch, tmp_path, monkeypatch):
    _write(tmp_path, "vae", _graph(), dict(RAMP, **ABOVE))
    s, container, memory = _solver(branch, tmp_path, monkeypatch, (31, 45))
    profiler = _module(branch, "prism.profiler").ActivationProfiler
    monkeypatch.setattr(profiler, "build_symbol_map", lambda self, ic, *a, **k: {"s0": 1, "s1": 1, "s2": 31})
    with pytest.raises(_module(branch, "prism.solver").PlanNotComputable, match=r"tiled axes \['s3'\]"):
        s._declared_streams(container, memory, None)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_plan_prices_the_tail_at_the_joined_tiles_with_its_weights(branch, tmp_path, monkeypatch):
    """The tail reads the whole joined tensor: its weights, its run, and the tensors around it are beside no tile. The
    joined extent is the one the vendor states (4 frames for 1), not the one a tile's graph computes (3 for 1)."""
    _write(tmp_path, "vae", _graph(scale_t=3), dict(SUM, tiles_when="always", tail_component="tail"))
    _write(tmp_path, "tail", _graph())
    prices = {}
    for weight in (5, 9000):
        s, container, memory = _solver(branch, tmp_path, monkeypatch, (90, 160), frames=85, held={"vae": 1, "tail": weight})
        s._declared_streams(container, memory, None)
        spec = s._component_tiling["vae"]
        tail = s._component_tails["vae"]
        assert tail["component"] == "tail"
        assert tail["extents"] == {"batch": 1, "time": 88, "height": 90, "width": 160}     # 22 latent frames, 4 out
        prices[weight] = (spec["tiled_activation_bytes"], tail["bytes"])
    joined, fed = 4 * 88 * 90 * 160 * 2, 4 * 22 * 90 * 160 * 2                                      # float16
    run = prices[5][1] - 5 * MB
    assert run >= joined and prices[9000][1] == 9000 * MB + run
    assert prices[9000][0] == 9000 * MB + run + joined + fed
    assert prices[5][0] == max(prices[5][1] + joined + fed, prices[5][0]) < prices[9000][0]


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("weight, chunks, dearest", [(9000, 0, "tail"), (5, 0, "whole"), (9000, 70, "tail"), (5, 8000, "chunks")])
def test_the_plan_prices_the_tail_of_a_request_the_vendor_does_not_tile(branch, weight, chunks, dearest, tmp_path, monkeypatch):
    """The tail follows a component run whole as it follows its tiles: at the extent the component gives, beside that
    output and its input, or the component's own run when that is dearer."""
    _write(tmp_path, "vae", _graph(scale=8), dict(RAMP, tiles_when="latent_extent_above_tile", tail_component="tail"))
    _write(tmp_path, "tail", _graph())
    s, container, memory = _solver(branch, tmp_path, monkeypatch, (30, 45), held={"vae": 1, "tail": weight})
    if chunks:
        monkeypatch.setattr(s, "_stream_declaration", lambda c, name: {"vendor_chunks": {"length": 2}} if name == "vae" else None)
        monkeypatch.setattr(s, "_temporal_stream", lambda *a, **k: {"schedule": [3, 2], "activation_bytes": chunks * MB})
    s._declared_streams(container, memory, None)
    assert "vae" not in s._component_tiling
    tail = s._component_tails["vae"]
    assert tail["component"] == "tail" and tail["extents"] == {"batch": 1, "time": 4, "height": 240, "width": 360}
    ends = 4 * 4 * 240 * 360 * 2 + 4 * 4 * 30 * 45 * 2                                                # float16
    assert tail["bytes"] > weight * MB
    assert memory["vae"].activation_bytes == {"tail": tail["bytes"] + ends, "whole": 9000 * MB, "chunks": 8000 * MB}[dearest]


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_tail_the_container_does_not_hold_is_refused_by_the_plan(branch, tmp_path, monkeypatch):
    _write(tmp_path, "vae", _graph(), dict(SUM, tiles_when="always", tail_component="tail"))
    s, container, memory = _solver(branch, tmp_path, monkeypatch, (90, 160))
    with pytest.raises(_module(branch, "prism.solver").PlanNotComputable, match=r"runs 'tail' .* \(it holds \['vae'\]\)"):
        s._declared_streams(container, memory, None)


# ---- the run

class _Fed:
    def __init__(self, *shape):
        self.shape = shape


def _executor(branch, monkeypatch, decl, planned=True, held=("vae", "tail")):
    """The branch's executor around components that answer by name, and what it did in order."""
    module = _module(branch, "core.runtime.executor")
    did = []

    def component(name):
        def run(inputs):
            did.append((name, inputs))
            return {"op::out_0": f"{name}'s output"}
        return SimpleNamespace(_dag=_graph(), run=run)
    rt = module.RuntimeExecutor.__new__(module.RuntimeExecutor)
    rt.executors = {name: component(name) for name in held}
    rt.plan = SimpleNamespace(component_tiling={"vae": {"vendor": decl["method"]}} if planned else {}, component_stream=None)
    rt._component_tiling, rt._nbx_path_str, rt.strategy = {}, "model.nbx", None
    rt._is_tp_component = rt._component_manages_own_residency = lambda name: False
    rt._is_hybrid_strategy = lambda: False
    rt._ensure_weights_loaded = lambda name: did.append(("load", name))
    rt._unload_component_weights = lambda name: did.append(("unload", name))
    monkeypatch.setattr(module, "ensure_extracted", lambda path: path)
    stream = _module(branch, "prism.temporal_stream")
    monkeypatch.setattr(module._branch_door, "names", lambda *a: (stream,))
    monkeypatch.setattr(stream, "load_vendor_tiling", lambda path, name: did.append(("declaration", name)) or decl)

    def join(x, declared, run_tile):
        assert declared is decl
        return ("joined", run_tile("tile one"), run_tile("tile two"))
    monkeypatch.setattr(_module(branch, "core.module.vendor_tiling"), "run_vendor_tiling", join)
    return rt, did


def _run(rt, **inputs):
    return rt._run_component_once("vae", "post_loop", rt.executors["vae"], inputs)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_tail_runs_once_on_the_joined_tiles_and_its_output_is_the_component_s(branch, monkeypatch):
    rt, did = _executor(branch, monkeypatch, dict(SUM, tiles_when="always", tail_component="tail"))
    joined = ("joined", "vae's output", "vae's output")
    for _ in range(2):                                                      # the declaration is read once for the two runs
        assert _run(rt, z=_Fed(1, 4, 22, 90, 160)) == "tail's output"
    run = [("vae", {"z": "tile one"}), ("vae", {"z": "tile two"}), ("load", "tail"), ("tail", {"z": joined}), ("unload", "tail")]
    assert did == [("declaration", "vae"), *run, *run]


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_vendor_that_runs_nothing_after_its_tiles_gives_the_joined_tiles(branch, monkeypatch):
    rt, did = _executor(branch, monkeypatch, dict(SUM, **EVERY))
    assert _run(rt, z=_Fed(1, 4, 22, 90, 160)) == ("joined", "vae's output", "vae's output")
    assert [name for name, _ in did] == ["declaration", "vae", "vae"]


@pytest.mark.parametrize("branch", BRANCHES)
def test_an_input_the_vendor_does_not_tile_runs_whole(branch, monkeypatch):
    rt, did = _executor(branch, monkeypatch, dict(RAMP, **ABOVE), planned=False)
    fed = _Fed(1, 4, 22, 30, 45)
    _run(rt, z=fed)
    assert did == [("declaration", "vae"), ("vae", {"z": fed})]


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_tail_runs_once_on_the_output_of_an_input_the_vendor_does_not_tile(branch, monkeypatch):
    decl = dict(RAMP, tiles_when="latent_extent_above_tile", tail_component="tail")
    fed = _Fed(1, 4, 22, 30, 45)
    rt, did = _executor(branch, monkeypatch, decl, planned=False)
    assert _run(rt, z=fed) == "tail's output"
    after = [("load", "tail"), ("tail", {"z": "vae's output"}), ("unload", "tail")]
    assert did == [("declaration", "vae"), ("vae", {"z": fed}), *after]
    rt, did = _executor(branch, monkeypatch, decl, planned=False)          # in its chunks of time: a tensor, no dictionary
    rt.plan.component_stream = {"vae": {"schedule": [3, 2]}}
    rt._run_temporal_stream = lambda name, executor, inputs, stream: "the stream's output"
    assert _run(rt, z=fed) == "tail's output" and ("tail", {"z": "the stream's output"}) in did


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("planned, shape, said", [
    (True, (1, 4, 22, 30, 45), r"runs 'vae' in its vendor's tiles and its vendor does not tile an input of \[30, 45\]"),
    (False, (1, 4, 22, 30, 46), r"runs 'vae' without its vendor's tiles and its vendor tiles an input of \[30, 46\]")])
def test_a_plan_made_for_another_input_is_refused(branch, planned, shape, said, monkeypatch):
    rt, did = _executor(branch, monkeypatch, dict(RAMP, **ABOVE), planned=planned)
    with pytest.raises(RuntimeError, match=said):
        _run(rt, z=_Fed(*shape))
    assert did == [("declaration", "vae")]


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_plan_that_tiles_a_component_without_a_declaration_is_refused(branch, monkeypatch):
    rt, _ = _executor(branch, monkeypatch, dict(RAMP, **ABOVE))
    rt._vendor_cuts = {"vae": None}
    with pytest.raises(RuntimeError, match="its vendor does not tile an input"):
        _run(rt, z=_Fed(1, 4, 22, 30, 46))


@pytest.mark.parametrize("branch", BRANCHES)
def test_what_the_cut_cannot_hand_over_is_refused_by_name(branch, monkeypatch):
    decl = dict(SUM, tiles_when="always", tail_component="tail")
    fed = _Fed(1, 4, 22, 90, 160)
    rt, _ = _executor(branch, monkeypatch, decl)
    with pytest.raises(RuntimeError, match=r"tiles one input, 'z'; the run gives \['t', 'z'\]"):
        _run(rt, z=fed, t=fed)
    rt, did = _executor(branch, monkeypatch, decl, held=("vae",))
    with pytest.raises(RuntimeError, match=r"runs 'tail' on the whole output of a component .* \(it holds \['vae'\]\)"):
        _run(rt, z=fed)
    for name in ("vae", "tail"):
        rt, _ = _executor(branch, monkeypatch, decl)
        rt.executors[name]._dag["output_tensor_ids"].append("op::out_1")
        with pytest.raises(RuntimeError, match=f"one output of '{name}'"):
            _run(rt, z=fed)


# ---- the census

def test_the_census_walks_the_tail_at_the_shape_of_the_whole_output(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    had = set(sys.modules)
    census = importlib.import_module("derived_census")
    try:
        plan = {"component_tails": {"vae": {"component": "tail",
                                            "extents": {"batch": 1, "time": 88, "height": 90, "width": 160}}},
                "component_tiling": {"up": {"tile_size": 64}}}
        syms = {"s0": 1, "s1": 22, "s2": 7, "s3": 7}
        assert census.cut_bindings("model", "tail", _graph(), syms, plan) == [
            ("tail", {"s0": 1, "s1": 88, "s2": 90, "s3": 160})]
        assert census.cut_bindings("model", "other", _graph(), syms, plan) == [("other", syms)]
    finally:
        for name in set(sys.modules) - had:
            if name.startswith("derived_census"):
                del sys.modules[name]
