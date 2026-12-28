"""A model served on the compiled engine is priced as the daemon holds it (every component resident), and its re-plan
after a device out-of-memory is solved served, at the demand torch's allocator showed at the failure (PyTorch Prism,
the twin of the Triton fix in test_a_served_component_whose_tiled_activations_overflow_is_never_planned_whole_at_load_or_at_replan.py).

Why: a warm daemon releases no component between a request's stages, on either engine. The compiled Prism's lifecycle
rung priced the encoder and decoder of a served image model as transient, released one at a time, and the out-of-memory
re-plan was solved as a one-shot run without the failure's figures: it could derive the very plan that had failed.

No card, no container: the solver's rungs over a decoder-shaped component, the executor's re-plan over fake executors
and a torch out-of-memory message, `arm_replan`'s solve. Red without the fix: the served lifecycle rung accepts the
plan, the observation never reaches the price or the solve, the floor outlives its solve, the compiled re-plan is
solved cold."""
from __future__ import annotations

import ast
import inspect
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from neurobrix.core.memory.observed_demand import priced_at_observed
from neurobrix.pytorch.prism.solver import ComponentMemory, DeviceState, PrismSolver

pytestmark = [pytest.mark.usefixtures("branch_side"), pytest.mark.branch_side("pytorch")]   # tests/conftest.py

_MB = 1024 * 1024
_GIB = 1024 * _MB
_FLOW = {"flow": {"type": "iterative_process", "pre_loop": ["encoder"], "loop": {"components": ["denoiser"]},
                  "post_loop": ["decoder"]}}
# weights and activations (MB) at the request: the decoder's 20 480 MB are its conv/upsample chain at 4096x4096
_FIGURES = {"encoder": (4986, 56), "denoiser": (6121, 3565), "decoder": (1191, 20480)}
_CARD = DeviceState("cuda:0", capacity_mb=32105.0, budget_mb=32105.0)
_TOPOLOGY = []          # the container's folder, its topology.json the flow above (`_classify_lifecycle` reads it)


@pytest.fixture(autouse=True)
def _container_folder(tmp_path):
    (tmp_path / "topology.json").write_text(json.dumps(_FLOW))
    _TOPOLOGY[:] = [tmp_path]


def _solver(serve: bool, observed=None, cold_fallback: bool = False):
    s = PrismSolver()
    s.oom_reserve_mb = 3072
    s._serve_mode, s._serve_cold_fallback = serve, cold_fallback
    s._model_category, s._needs_kv_cache = "diffusion", False
    s._flow_topology = lambda _c: _FLOW
    s._arena_over_allocation = lambda *_a, **_k: None
    s._live_floor = {}
    s._neural_components = [SimpleNamespace(name=n) for n in _FIGURES]
    s._input_config = SimpleNamespace(height=4096, width=4096)
    tiled = SimpleNamespace(fusion_pairs=[1, 2, 3], tiled_ops=[1] * 23, residual_chains=[1] * 9)
    s._detect_operation_split_pairs = lambda *_a: {"decoder": tiled}
    s._tiled_peak_bytes = lambda _c, _n, _p, _pr, _ic: (20480 * _MB, "aten.pixel_shuffle::4")
    s._oom_observed = dict(observed or {})
    mem = {n: ComponentMemory(n, weight_bytes=w * _MB, activation_bytes=a * _MB, overhead_bytes=0)
           for n, (w, a) in _FIGURES.items()}
    container = MagicMock()
    container.cache_path = _TOPOLOGY[0]
    container.get_manifest.return_value = {"components": {n: {} for n in _FIGURES}}
    return s, priced_at_observed(s._oom_observed, mem), container


def _verdicts(serve: bool, observed=None):
    s, mem, container = _solver(serve, observed)
    comps = sorted(mem.items(), key=lambda x: -x[1].total_bytes)
    profile = SimpleNamespace(devices=[SimpleNamespace(index=0)])
    tiling = s._try_operation_split(comps, mem, [_CARD], {}, profile, container)
    lifecycle = s._try_single_gpu_lifecycle(comps, mem, [_CARD], {}, profile, container)
    return tiling, lifecycle, getattr(s, "_operation_split_declined", None)


# --- 1. served pricing: no component is transient under a warm daemon ---

def test_served_every_component_is_persistent_and_a_cold_fallback_or_a_run_keeps_its_lifecycle_classes():
    for serve, cold, transient in ((True, False, set()), (True, True, {"encoder", "decoder"}),
                                   (False, False, {"encoder", "decoder"})):
        s, _, container = _solver(serve, cold_fallback=cold)
        persistent, swapped = s._classify_lifecycle(container)
        assert swapped == transient and persistent | swapped == set(_FIGURES)


def test_served_the_lifecycle_rung_reads_the_room_the_tiling_rung_reads_and_a_run_s_cold_flow_fits():
    tiling, lifecycle, why = _verdicts(serve=True)
    assert tiling is None and "20480 MB at aten.pixel_shuffle::4 over the 16735 MB room" in why
    assert lifecycle is None          # every weight held warm beside the decoder: 12 298 + 20 480 MB over 32 105 MB
    _, lifecycle, _ = _verdicts(serve=False)
    assert lifecycle is not None      # a run releases its stages: the decoder alone beside its own weights


# --- 2. the observation reaches the re-plan ---

def test_the_observed_demand_raises_the_price_whole_and_tiled():
    _, mem, _ = _solver(serve=True, observed={"decoder": 22639.0})
    assert mem["decoder"].activation_mb == pytest.approx(22639 - 1191)
    assert mem["denoiser"].activation_mb == 3565            # a component that never ran out keeps its estimate
    _, _, why = _verdicts(serve=True, observed={"decoder": 22639.0})
    assert "21448 MB at its observed out-of-memory over the 16735 MB room" in why


def test_the_solve_floors_its_own_request_and_at_the_guidance_and_token_splits():
    import neurobrix.pytorch.prism.solver as S
    tree = ast.parse(inspect.getsource(S))
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    def calls(fn):
        parents = {c: p for p in ast.walk(funcs[fn]) for c in ast.iter_child_nodes(p)}
        return [isinstance(parents.get(n), ast.Call) and getattr(parents[n].func, "id", "") == "priced_at_observed"
                for n in ast.walk(funcs[fn])
                if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "_compute_memory"]
    assert calls("_solve_at_rung") == [True]
    assert calls("_split_guidance_batch") == [True] and calls("_split_token_axis") == [False]
    # the token split prices its request apart (`raw`) and floors it, but a component it cuts, after placement
    assert any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "priced_at_observed"
               for n in ast.walk(funcs["_split_token_axis"]))
    # both vendor cut pricers floor the price they return at the demand observed under the cut
    for fn in ("_vendor_tiling", "_temporal_stream"):
        assert any(isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "_observed_cut_bytes"
                   for n in ast.walk(funcs[fn])), fn


def test_a_guidance_split_keeps_the_observation_of_a_component_outside_its_loop():
    """The split runs the loop's denoiser one branch per pass: its request changes, the decoder's does not. The
    decoder's 22 000 MB observed demand stays its floor; the denoiser's observation, made at the guidance batch, is
    not its split price."""
    from dataclasses import dataclass

    @dataclass
    class _Request:
        guidance_passes: int
        flow: object

    s = PrismSolver()
    s._oom_observed = {"decoder": 1191.0 + 22000.0, "denoiser": 6121.0 + 9000.0}
    s._compute_memory = lambda *_a, **_k: {n: ComponentMemory(n, weight_bytes=w * _MB, activation_bytes=a * _MB,
                                                              overhead_bytes=0) for n, (w, a) in _FIGURES.items()}
    s._declared_streams = lambda *_a: None
    s._prepare_devices = lambda _p: []
    s._guidance_loop = lambda *_a: {"denoiser"}
    s._plan_class = lambda candidates: 2 if candidates == "split" else 0
    s._evaluate_all_strategies = lambda *_a: "split"
    request = _Request(2, SimpleNamespace(split_guidance=lambda loop: ("one pass each", tuple(loop))))
    _, memory, _, _ = s._split_guidance_batch("batch", None, [], request, None, None, [], [], {})
    assert memory["decoder"].activation_mb == 22000
    assert memory["denoiser"].activation_mb == 3565 and memory["encoder"].activation_mb == 56


@pytest.mark.parametrize("guidance", ["none", "here", "earlier"])
def test_the_token_slices_keep_the_observation_of_every_component_they_do_not_cut(guidance):
    """The token-axis slices cut a streamed component's ops, not a request: the decoder's 22 000 MB observed demand
    stays its floor when the denoiser is sliced; the denoiser, observed whole, is priced in its slices. Where a
    guidance split runs the encoder one branch per pass, here or adopted before this rung (the request it is given is
    then the split one, its flow naming no loop), the encoder's request changed and its observation is not its
    price."""
    from dataclasses import dataclass

    @dataclass
    class _Request:
        guidance_passes: int
        flow: object

    s = PrismSolver()
    s._oom_observed = {"decoder": 1191.0 + 22000.0, "denoiser": 6121.0 + 9000.0, "encoder": 4986.0 + 500.0}
    s._compute_memory = lambda *_a, **_k: {n: ComponentMemory(n, weight_bytes=w * _MB, activation_bytes=a * _MB,
                                                              overhead_bytes=0) for n, (w, a) in _FIGURES.items()}
    s._prepare_devices = lambda _p: []
    s._holds_on_accelerator = lambda c: c == "sliced"
    s._guidance_loop = lambda *_a: {"encoder"} if guidance == "here" else set()
    s._cfg_split, s._cfg_split_reason = (["encoder"] if guidance == "earlier" else []), None
    s._layer_stream_partitions = {"denoiser": SimpleNamespace(chunks=[{"slice": 2}])}
    s._evaluate_all_strategies = lambda *_a: ["sliced"]
    request = _Request(2, SimpleNamespace(split_guidance=lambda loop: ("one pass each", tuple(loop))))
    _, memory, _, _ = s._split_token_axis(["whole"], None, [], request, None, None, [], [], {})
    assert memory["decoder"].activation_mb == 22000 and memory["denoiser"].activation_mb == 3565
    assert memory["encoder"].activation_mb == (500 if guidance == "none" else 56)


def test_a_vendor_cut_is_floored_at_the_demand_observed_under_it():
    """A vendor's chunks run at every request: a decoder observed at 600 MB of activations under them is never priced
    at the 400 MB its chunk estimate says, though 600 MB is under its 1000 MB whole-clip estimate."""
    s = PrismSolver()
    s._oom_observed = {"decoder": 1191.0 + 600.0}
    assert s._observed_cut_bytes("decoder") == 0                       # before `_declared_streams` read its weights
    s._cut_basis = {"decoder": ComponentMemory("decoder", weight_bytes=1191 * _MB, activation_bytes=1000 * _MB,
                                               overhead_bytes=0)}
    assert s._observed_cut_bytes("decoder") == 600 * _MB
    assert s._observed_cut_bytes("encoder") == 0
    s._oom_observed = {}
    assert s._observed_cut_bytes("decoder") == 0                       # the floor ends with its solve


def test_a_vendor_tile_run_in_chunks_is_floored_once_over_its_whole_cost(tmp_path, monkeypatch):
    """A decoder tiled by its vendor runs each tile in its vendor's chunks. The demand observed under that run (700 MB)
    already holds the clip input and output the tile reads and fills: the tile is priced at the larger of the chunk
    price plus those buffers (400 + 100 + 100 MB) and the observation, never the observation plus the buffers."""
    from neurobrix.pytorch.prism.profiler import ActivationProfiler
    comp = tmp_path / "components" / "decoder"
    comp.mkdir(parents=True)
    dims = [{"type": "symbol", "id": s} for s in ("t", "h", "w")]    # 100 MB at fp16
    tensor = {"symbolic_shape": {"dims": dims}}
    comp.joinpath("graph.json").write_text(json.dumps(
        {"tensors": {"x": tensor, "y": tensor}, "input_tensor_ids": ["x"], "output_tensor_ids": ["y"],
         "symbolic_context": {"symbols": {"t": {"name": "time"}, "h": {"name": "height"}, "w": {"name": "width"}}}}))
    monkeypatch.setattr(ActivationProfiler, "build_symbol_map", lambda self, ic, *a, **k: {"t": 50, "h": 1024, "w": 1024})
    s = PrismSolver()
    s._input_config = SimpleNamespace()
    monkeypatch.setattr("dataclasses.replace", lambda ic, **kw: ic)
    s._vendor_tiling_declaration = lambda _n: {
        "method": "mask_sum", "tile_in": [4, 32, 32], "source": "vendor", "in_axes": [0, 1, 2], "out_axes": [0, 1, 2],
        "out_scale": [[1, 1]] * 3, "tiles_when": "always", "tail_component": None}
    s._container_for_cuts = SimpleNamespace(_cache_path=tmp_path)
    s._stream_declaration = lambda _c, _n: {"vendor_chunks": {"source": "vendor"}}
    s._run_dtype = lambda _n: "float16"
    asked = []
    s._temporal_stream = lambda _c, _n, _r, floored=True: asked.append(floored) or {
        "activation_bytes": (max(400, 700) if floored else 400) * _MB, "schedule": [1, 2], "park_states": False}
    s._oom_observed = {"decoder": 1191.0 + 700.0}
    s._cut_basis = {"decoder": ComponentMemory("decoder", weight_bytes=1191 * _MB, activation_bytes=1000 * _MB,
                                               overhead_bytes=0)}
    spec = s._vendor_tiling(SimpleNamespace(_cache_path=tmp_path), "decoder", None)
    assert asked == [False] and spec["tiled_activation_bytes"] == 700 * _MB
    s._oom_observed = {"decoder": 1191.0 + 300.0}                     # observed below the tile: the tile's price stands
    assert s._vendor_tiling(SimpleNamespace(_cache_path=tmp_path), "decoder", None)["tiled_activation_bytes"] == 600 * _MB


def test_neither_another_component_s_kv_cache_nor_a_graph_pool_is_the_failing_component_s_demand(monkeypatch):
    """GPU 0 holds 1110 MB live at a 100 MB ask: 200 MB of it in a captured graph's private pool (priced apart, as the
    decoder's reserve), 300 MB the language model's int8 KV pages as allocated and 30 MB their scales and zero points,
    80 MB the pages a served autoregressive session keeps open (`_kv_served_wrapper`). The language model's weights are
    unloaded (a cold served request): its cache stays on the card and is subtracted, its weights are not.
    The decoder needed 600 MB. A pool and a KV cache on GPU 1 are not on the card that ran out; a component that
    opened no cache (NBX_KV_RECOMPUTE, a refused cache) holds no KV, whatever its plan priced for one: nothing is
    subtracted for it."""
    import torch

    import neurobrix.pytorch.core.device_utils as D
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
    monkeypatch.setattr(D, "allocator_figures", lambda device, kind: {"allocated_mb": 1110.0})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: [
        {"device": 0, "segment_pool_id": (0, 0), "allocated_size": 500 * _MB},
        {"device": 0, "segment_pool_id": (1, 2), "allocated_size": 200 * _MB},
        {"device": 1, "segment_pool_id": (1, 3), "allocated_size": 50 * _MB}])
    # a page pool stands in by (device, MB): the selection of what is subtracted is what is shown
    monkeypatch.setattr(D, "tensor_bytes_on", lambda ts, dev: sum(mb for d, mb in ts if d == dev) * _MB)

    def cache(device, k_mb, v_mb, **quantized):
        return SimpleNamespace(cache=SimpleNamespace(k_pools={0: (device, k_mb)}, v_pools={0: (device, v_mb)},
                                                     **{k: {0: (device, mb)} for k, mb in quantized.items()}))
    loaded = {"_weights_loaded": True, "_weights": {}}
    ex = SimpleNamespace(
        executors={"decoder": SimpleNamespace(device="cuda:0", **loaded),
                   "lm": SimpleNamespace(device="cuda:0", _weights_loaded=False, _weights={"w": ("cuda:0", 999)},
                                         _decoder_kv_wrapper=cache(                                  # an int8 cache
                       "cuda:0", 150, 150, k_scales=10, v_scales=10, k_zps=5, v_zps=5)),
                   "tts": SimpleNamespace(device="cuda:0", **loaded),                       # no cache opened
                   "talker": SimpleNamespace(device="cuda:0", _kv_served_wrapper=cache("cuda:0", 40, 40), **loaded),
                   "encoder": SimpleNamespace(device="cuda:1", _decoder_kv_wrapper=cache("cuda:1", 500, 499), **loaded)},
        plan=SimpleNamespace(component_memory={"tts": SimpleNamespace(kv_bytes=400 * _MB)}))
    oom = RuntimeError("CUDA out of memory. Tried to allocate 100.00 MiB. GPU 0 has a total capacity of 31.74 GiB")
    assert RuntimeExecutor._observed_demand_mb(ex, "decoder", oom) == pytest.approx(1110 - 200 + 100 - 300 - 30 - 80)


def test_a_quantized_weight_loaded_beside_is_subtracted_as_its_payload():
    """`--quantize-weights` holds a weight as its int8 data and fp32 scales: both are on the device beside the
    component that ran out, never its demand."""
    import torch

    from neurobrix.pytorch.core.device_utils import tensor_bytes_on
    from neurobrix.pytorch.core.dtype.weight_quant import quantize_tensor
    qw = quantize_tensor(torch.ones(256, 1024), "int8")              # 256 KiB of int8, 256 fp32 scales
    assert tensor_bytes_on([qw, torch.zeros(1024)], "cpu") == 256 * 1024 + 256 * 4 + 4096


def test_solve_smart_prices_its_solve_at_the_observation_and_the_floor_ends_with_it(monkeypatch):
    """`solve_smart(observed=)` holds the observation for its own solve; a later solve of the same solver (a served
    prefill raise reuses one) reads nothing observed, so the floor never outlives the re-plan that measured it."""
    seen = []
    plan = SimpleNamespace(execution_door=None)
    monkeypatch.setattr(PrismSolver, "solve", lambda self, *a, **k: seen.append(dict(self._oom_observed)) or plan)
    s = PrismSolver()
    assert s.solve_smart("container", "profile", observed={"decoder": 22639.0}) is plan
    assert s._oom_observed == {}                              # nothing left for a direct `solve` of the same solver
    s.solve_smart("container", "profile")
    assert seen == [{"decoder": 22639.0}, {}]


def test_the_floored_record_is_a_new_record_and_the_estimate_is_kept():
    held = {"decoder": ComponentMemory("decoder", weight_bytes=1191 * _MB, activation_bytes=20480 * _MB,
                                       overhead_bytes=0)}
    floored = priced_at_observed({"decoder": 1191.0 + 22000.0}, held)
    assert floored["decoder"].activation_mb == 22000 and floored["decoder"].activation_estimate_bytes == 20480 * _MB
    assert held["decoder"].activation_mb == 20480 and held["decoder"].activation_estimate_bytes is None


def test_a_torch_oom_s_figures_reach_prism_less_the_weights_loaded_beside(monkeypatch):
    """The executor reads the failure from torch's message and allocator (`device_utils.oom_figures`): the live bytes
    and the failed ask, less the weights the other loaded components hold on that device, kept per component and passed
    to every re-plan (`solve(observed=)`)."""
    import torch

    import neurobrix.pytorch.core.device_utils as D
    from tests.unit.runtime.test_a_run_re_plans_once_after_a_device_oom_at_a_component import _OOM, _plan, _run

    class _TorchOOM(_OOM):
        def __init__(self, _message):
            super().__init__("CUDA out of memory. Tried to allocate 4.00 GiB. GPU 0 has a total capacity of 31.74 GiB")

    monkeypatch.setattr(D, "allocator_figures", lambda device, kind: {"allocated_mb": 26 * 1024.0}
                        if (device, kind) == ("cuda:0", "cuda") else {})
    asked = []
    ex, _, outputs, _ = _run([_plan("single_gpu_lifecycle"), _plan("lazy_sequential")], {"vae": 1}, asked=asked,
                             error=_TorchOOM)
    assert asked == [{"observed": {"vae": 30 * 1024.0}}]         # 26 GiB live + the 4 GiB ask
    assert ex.plan.strategy == "lazy_sequential" and outputs["vae.output_0"] == "vae under lazy_sequential"

    shared = torch.zeros(256 * 1024, dtype=torch.float32)          # 1 MB, viewed twice by the encoder
    ex.executors["text_encoder"] = SimpleNamespace(_weights_loaded=True, _weights={"a": shared, "b": shared[:10]})
    ex.executors["transformer"] = SimpleNamespace(_weights_loaded=False, _weights={"c": torch.zeros(1 << 20)})
    ex.executors["vae"] = SimpleNamespace(device="cpu", _weights_loaded=True, _weights={"d": torch.zeros(1 << 20)})
    monkeypatch.setattr(D, "allocator_figures", lambda device, kind: {"allocated_mb": 100.0})
    said = _OOM("DefaultCPUAllocator: Tried to allocate 3.00 MiB")
    assert ex._observed_demand_mb("vae", RuntimeError("Failed at op aten.conv::1")) is None
    wrapped = RuntimeError("Failed at op aten.conv::1")
    wrapped.__cause__ = said
    assert ex._observed_demand_mb("vae", wrapped) == pytest.approx(100 + 3 - 1)    # the encoder's storage once


# --- 3. a compiled daemon's re-plan is solved served ---

@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_a_compiled_daemon_s_re_plan_is_solved_served_as_its_load_was_and_a_run_s_as_a_run(monkeypatch, mode):
    from neurobrix.cli.commands import run as R
    seen = []

    class _Solver:
        def solve_smart(self, *a, **kw):
            seen.append(kw)
            return SimpleNamespace()

    monkeypatch.setattr(R._branch_door, "names", lambda *a, **k: [_Solver])
    monkeypatch.setattr(R._branch_door, "module", lambda *a, **k: SimpleNamespace(device_oom_test=lambda *_a: None))
    for persistent in (lambda plan: True, None):
        ex = SimpleNamespace()
        R.arm_replan(ex, mode, "container", "profile", "input", "cache", None, None, persistent=persistent)
        ex.replan.solve(declined=("single_gpu_lifecycle",), observed={"vae": 30720.0})
    assert [kw["serve_mode"] for kw in seen] == [True, False]          # a daemon's priced warm, a run's cold
    assert all(kw["observed"] == {"vae": 30720.0} for kw in seen)
