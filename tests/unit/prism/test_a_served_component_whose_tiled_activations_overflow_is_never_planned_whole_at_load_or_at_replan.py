"""A served component whose activations overflow the room it runs in, even tiled, is never planned whole by a resident
rung - at the daemon's load nor at its re-plan after a device out-of-memory (Triton Prism).

Why: a served image model at 4096x4096 on one V100-32GB (triton, 2026-12-14). At load the op-level tiling rung read its
decoder's tiled activations over the room the daemon leaves (every component's weights held warm), yet
single_gpu_lifecycle accepted the plan, priced as if the text encoder were released before the decoder ran - a warm
daemon releases nothing. The decoder met the 13.5 GB the daemon still held and ran out of device memory; the re-plan was
then priced cold (no component held beside the decoder), read "no component's activation overflows the room it runs
in", gave the same plan and refused. The same figures must give the same verdict at load and at the re-plan, and the
out-of-memory's own figure must raise the estimate it refuted.

No card, no container: the solver's rungs over a decoder-shaped component (a conv/upsample chain whose tiled peak the
stubbed profiler prices at a 4096x4096 request), an iterative flow's topology, and `arm_replan`'s solve. Red without the
fix: the lifecycle rung accepts the served plan, the re-plan is solved cold, the observed demand never reaches the price."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from neurobrix.triton.prism.solver import ComponentMemory, DeviceState, PrismSolver
from neurobrix.triton.prism.observed_demand import priced_at_observed

pytestmark = pytest.mark.usefixtures("branch_side")   # the Triton side (tests/conftest.py): `arm_replan` asks the door

_MB = 1024 * 1024
_FLOW = {"flow": {"type": "iterative_process", "pre_loop": ["encoder"], "loop": {"components": ["denoiser"]},
                  "post_loop": ["decoder"]}}
# weights and activations (MB) at the request: the decoder's 20 480 MB are its conv/upsample chain at 4096x4096
_FIGURES = {"encoder": (4986, 56), "denoiser": (6121, 3565), "decoder": (1191, 20480)}
_CARD = DeviceState("cuda:0", capacity_mb=32105.0, budget_mb=32105.0)


def _solver(serve: bool, observed=None) -> tuple:
    s = PrismSolver()
    s.oom_reserve_mb = 3072
    s._serve_mode, s._serve_cold_fallback = serve, False
    s._model_category, s._needs_kv_cache = "diffusion", False
    s._flow_topology = lambda _c: _FLOW
    s._arena_over_allocation = lambda *_a, **_k: None
    s._live_floor = {}
    s._neural_components = [SimpleNamespace(name=n) for n in _FIGURES]
    s._input_config, s._target_dtype_str = SimpleNamespace(height=4096, width=4096), "bfloat16"
    tiled = SimpleNamespace(fusion_pairs=[1, 2, 3], tiled_ops=[1] * 23, residual_chains=[1] * 9)
    s._detect_op_level_tiling_pairs = lambda *_a: {"decoder": tiled}
    # the chain's peak under the detector's tiling: its pixel shuffle's output stays whole whatever the bands
    s._tiled_peak_bytes = lambda _c, _n, _p, _pr, _ic: (20480 * _MB, "aten.pixel_shuffle::4")
    s._oom_observed = dict(observed or {})
    mem = {n: ComponentMemory(n, weight_bytes=w * _MB, activation_bytes=a * _MB, overhead_bytes=0)
           for n, (w, a) in _FIGURES.items()}
    mem = priced_at_observed(s._oom_observed, mem)
    container = MagicMock()
    container.get_manifest.return_value = {"components": {n: {} for n in _FIGURES}}
    return s, mem, container


def _verdicts(serve: bool, observed=None):
    s, mem, container = _solver(serve, observed)
    comps = sorted(mem.items(), key=lambda x: -x[1].total_bytes)
    profile = SimpleNamespace(devices=[SimpleNamespace(index=0)])
    tiling = s._try_op_level_tiling(comps, mem, [_CARD], {}, profile, container)
    lifecycle = s._try_single_gpu_lifecycle(comps, mem, [_CARD], {}, profile, container)
    return tiling, lifecycle, getattr(s, "_op_tiling_declined", None)


def test_served_the_overflow_the_tiling_rung_reads_is_one_no_whole_component_rung_accepts():
    tiling, lifecycle, why = _verdicts(serve=True)
    assert tiling is None and "20480 MB at aten.pixel_shuffle::4 over the 16735 MB room" in why
    assert lifecycle is None          # every weight held warm beside the decoder: 12 298 + 20 480 MB over 32 105 MB


def test_a_run_s_cold_flow_releases_its_stages_and_both_rungs_agree_the_decoder_fits():
    tiling, lifecycle, _ = _verdicts(serve=False)
    assert tiling is None and lifecycle is not None    # the decoder alone beside its own weights: 21 671 MB


def test_the_observed_demand_raises_the_price_the_card_refuted_whole_and_tiled():
    _, mem, _ = _solver(serve=True, observed={"decoder": 22639.0})
    assert mem["decoder"].activation_mb == pytest.approx(22639 - 1191)
    assert mem["denoiser"].activation_mb == 3565            # a component that never ran out keeps its estimate
    _, _, why = _verdicts(serve=True, observed={"decoder": 22639.0})
    assert "21448 MB at its observed out-of-memory over the 16735 MB room" in why


def test_a_daemon_s_re_plan_is_solved_as_its_load_was_served_and_carries_the_observed_demand(monkeypatch):
    from neurobrix.cli.commands import run as R
    seen = []
    monkeypatch.setattr(PrismSolver, "solve_smart", lambda self, *a, **kw: seen.append(kw) or SimpleNamespace())
    for persistent in (lambda plan: True, None):
        ex = SimpleNamespace()
        R.arm_replan(ex, "triton", "container", "profile", "input", "cache", None, None, persistent=persistent)
        ex.replan.solve(declined=("single_gpu_lifecycle",), observed={"decoder": 22639.0})
    assert [kw["serve_mode"] for kw in seen] == [True, False]          # a daemon's priced warm, a run's cold
    assert all(kw["observed"] == {"decoder": 22639.0} and kw["declined"] == ("single_gpu_lifecycle",) for kw in seen)


@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_a_compiled_daemon_s_re_plan_keeps_its_own_lifecycle_pricing(monkeypatch, mode):
    """The served pricing is the Triton re-plan's: the compiled one, daemon or run, is solved as a run is."""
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
        ex.replan.solve(declined=("single_gpu_lifecycle",))
    assert [kw["serve_mode"] for kw in seen] == [False, False]


def test_only_the_solve_s_own_request_is_floored_and_the_memory_cache_keeps_the_estimate(monkeypatch):
    """The demand observed under the solve's request floors that request only: `_compute_memory` at another request (a
    guidance branch, a token-axis slice) prices from its estimate, and flooring never rewrites the cached record."""
    import neurobrix.triton.prism.solver as S
    cached = {"denoiser": ComponentMemory("denoiser", weight_bytes=6121 * _MB, activation_bytes=9000 * _MB,
                                          overhead_bytes=0)}
    monkeypatch.setattr(S, "lookup_memory_cache", lambda *_a, **_k: (dict(cached), None))
    s = PrismSolver()
    s._oom_observed = {"denoiser": 6121.0 + 18000.0}
    split = s._compute_memory("container", [], "input at one guidance branch", "bfloat16")
    assert split["denoiser"].activation_mb == 9000                        # the split's request: its own estimate
    solved = priced_at_observed(s._oom_observed, s._compute_memory("container", [], "input", "bfloat16"))
    assert solved["denoiser"].activation_mb == 18000                      # the observed request: floored
    assert cached["denoiser"].activation_mb == 9000                       # the cached record is never rewritten
    assert s._compute_memory("container", [], "input", "bfloat16")["denoiser"].activation_mb == 9000


def test_the_solve_floors_its_own_request_at_both_sites_and_the_splits_never():
    """Where the floor is wired (solver.py): both `_compute_memory` calls of `_solve_at_rung` (its request and its fp32
    fallback) are the argument of `priced_at_observed`; the splits' calls are not."""
    import ast
    import inspect

    import neurobrix.triton.prism.solver as S
    tree = ast.parse(inspect.getsource(S))
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    def calls(fn):
        parents = {c: p for p in ast.walk(funcs[fn]) for c in ast.iter_child_nodes(p)}
        out = []
        for node in ast.walk(funcs[fn]):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "_compute_memory":
                up = parents.get(node)
                out.append(isinstance(up, ast.Call) and getattr(up.func, "id", "") == "priced_at_observed")
        return out
    assert calls("_solve_at_rung") == [True, True]
    assert calls("_split_guidance_batch") == [False] and calls("_split_token_axis") == [False]


def _floored(est_mb, seen_mb, weight_mb=1000):
    mem = {"vae": ComponentMemory("vae", weight_bytes=weight_mb * _MB, activation_bytes=est_mb * _MB, overhead_bytes=0)}
    return priced_at_observed({"vae": float(weight_mb + seen_mb)} if seen_mb else {}, mem)["vae"]


@pytest.mark.parametrize("est_mb, seen_mb, arena_mb", [(9000, 18000, 18000.0),      # observed: never scaled again
                                                        (16000, 18000, 16000 * 1.35),  # the scaled estimate is higher
                                                        (9000, 0, 9000 * 1.35)])      # nothing observed: as before
def test_the_arena_factor_scales_the_estimate_and_never_the_observed_demand(est_mb, seen_mb, arena_mb):
    s = PrismSolver()
    s._mode, s._triton_arena_factor = "triton", lambda _dev: 1.35
    assert s._live_activation_mb(_floored(est_mb, seen_mb)) == pytest.approx(arena_mb)


def test_a_vendor_declared_tiling_replaces_the_estimate_and_never_the_observed_floor(monkeypatch):
    import neurobrix.triton.prism.served_prefill as SP
    monkeypatch.setattr(SP, "price_chunk_mask", lambda *_a, **_k: None)
    s = PrismSolver()
    s._mode, s._component_tiling, s._input_config = "triton", {}, None
    s._kv_declared = lambda _c: None
    s._vendor_tiling_declaration = lambda _n: {"declared": True}
    s._vendor_tiling = lambda _c, _n, _r: {"tiled_activation_bytes": 5000 * _MB}
    s._overhead_bytes = lambda *_a: 0
    mem = {"vae": _floored(9000, 18000), "other": _floored(9000, 0)}
    s._declared_streams("container", mem, None)
    assert mem["vae"].activation_mb == 18000 and mem["vae"].activation_estimate_bytes == 5000 * _MB
    assert mem["other"].activation_mb == 5000 and mem["other"].activation_estimate_bytes is None
    late = _floored(9000, 4000)                                                    # observed below the declared tiles
    s._declared_streams("container", {"vae": late}, None)
    assert late.activation_mb == 5000 and late.activation_estimate_bytes is None
