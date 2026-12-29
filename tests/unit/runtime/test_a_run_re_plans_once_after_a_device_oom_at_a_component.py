"""A run that meets a device out-of-memory at a component re-plans once and re-enters its flow there (Dell + Mac,
2026-11-08 18:51, release 0.6.3; core/runtime/replan.py, RuntimeExecutor._execute_component).

Why: mochi-1-preview native on the M4 Pro, first run on a fresh home: the VAE, after the streamed transformer, met an MPS
out-of-memory; the run recorded its growth (10 033 MB) and exited 1, and only a second run, planned with the record, was
green. Now the first run records, releases, re-solves and calls the VAE again with the transformer's latents kept.

No card: a three-component flow over fake executors and fake plans; the executor's own boundary, signature and refusals.
What each cell would do if the code were wrong: a run that dies at the first OOM, re-runs a finished component, loses its
output, loops on re-plans, or re-enters with the same plan (red); a non-OOM error or an unarmed run re-planned (red); an
untyped MPS message not recognised, or any RuntimeError taken for an OOM (red); the cache released while the failed
call's frames still hold its tensors (red)."""
import gc
import types
import weakref

import pytest

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)


class _Held:
    """A tensor the failed call held in its frame."""


def _plan(strategy, vae_stream=None):
    alloc = lambda: types.SimpleNamespace(devices=["mps:0"], dtype="bfloat16", strategy=strategy)
    return types.SimpleNamespace(strategy=strategy, loading_mode="lazy",
                                 components={c: alloc() for c in ("text_encoder", "transformer", "vae")},
                                 component_stream={"vae": vae_stream} if vae_stream else {})


class _OOM(RuntimeError):
    pass


def _run(plans, fails, armed=True, error=None, kv=(), loaded=(), persistent=None, sink=None, consented=None,
         consent=None, asked=None, topology=None):
    """The flow text_encoder -> transformer -> vae over a fake executor; `fails` = {component: calls that raise}; `kv`:
    components whose executor holds a flow's interceptors; `loaded`: components still loaded when the vae runs;
    `persistent`: a serving daemon's warm decision for a plan (the executor starts warm), None: a run's; `consented`,
    `consent`: the user's consent to a slow plan and its gate (`Replan`); `asked`: a list each solve's kwargs go to;
    `topology`: the container's (its flow's phases), none by default."""
    from neurobrix import branch_door
    E = branch_door.module("core.runtime.executor")    # the copy of the side the `branch_side` fixture chose
    RuntimeExecutor = E.RuntimeExecutor
    ex = RuntimeExecutor.__new__(RuntimeExecutor)
    if sink is not None:
        sink.append(ex)                     # the executor of a run that ends in a refusal
    ex.mode, ex.plan, ex._strategy_name, ex.strategy = "compiled", plans[0], plans[0].strategy, "S0"
    ex.pkg = types.SimpleNamespace(topology=topology or {})
    ex._persistent_mode = persistent is not None
    ex.executors = {c: types.SimpleNamespace(name=f"exec-{c}-0", _op_uid_interceptors={"sdpa::3": "kv"} if c in kv else {},
                                             _weights_loaded=c in loaded, _persistent=ex._persistent_mode, take_the_request_of=lambda _old: None)
                    for c in ("text_encoder", "transformer", "vae")}
    ex._stream_runtime = {"vae": "pieces borrowing exec-vae-0"}
    ex._completed, ex._ended, ex._replanned, ex._oom_strategies, ex._oom_observed = set(), set(), set(), set(), {}
    ex._flow_ctx = types.SimpleNamespace(plan=ex.plan, strategy=ex.strategy, persistent_mode=ex._persistent_mode)
    ex._input_synthesizer = types.SimpleNamespace(plan=ex.plan)
    log, outputs, calls, refs = [], {}, {}, []
    solves = iter(plans[1:])

    def call(comp, phase, ts):
        calls[comp] = calls.get(comp, 0) + 1
        if calls[comp] <= fails.get(comp, 0):
            held = _Held()
            refs.append(weakref.ref(held))
            try:
                raise (error or _OOM)("MPS backend out of memory (MPS allocated: 11.97 GiB, other allocations: 4.71 GiB)")
            except Exception as inner:   # the sequences' wrapping, `from` the allocator's own
                raise RuntimeError(f"Failed at op aten.conv3d::7 (aten::conv3d): {inner}") from inner
        outputs[f"{comp}.output_0"] = f"{comp} under {ex.plan.strategy}"
        return outputs[f"{comp}.output_0"]

    def release(device):
        gc.collect()
        log.append(("release", [r() is None for r in refs]))

    def solve(**kw):
        log.append("solve")
        if asked is not None:
            asked.append(kw)
        nxt = next(solves)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    ex._execute_component_call = call
    # as `_unload_component_weights` does: a persistent executor (a warm daemon's) keeps its weights
    ex._unload_component_weights = lambda c: log.append(("kept" if ex.executors[c]._persistent else "unload", c))
    ex._ensure_weights_loaded = lambda c: log.append(("load", c))
    # as `_build_executor` does: the new executor takes the executor's persistence at its creation
    ex._build_executor = lambda c: log.append(("build", c)) or types.SimpleNamespace(name=f"exec-{c}-1",
                                                                                     _persistent=ex._persistent_mode, take_the_request_of=lambda _old: None)
    ex._init_strategy = lambda: setattr(ex, "strategy", "S1")
    ex._apply_plan_tiling = lambda components=None: log.append(("tiling", sorted(components)))
    ex._get_primary_device = lambda: "mps:0"
    ex.replan = None
    if armed:
        from neurobrix.core.runtime.replan import Replan, in_chain
        ex.replan = Replan(is_device_oom=lambda e: in_chain(e, lambda x: isinstance(x, _OOM)),
                           record_growth=lambda: log.append("record") or 10033.0, solve=solve,
                           **({"persistent": persistent} if persistent is not None else {}),
                           consented=consented, consent=consent)
    kept, E._release_device_memory = E._release_device_memory, lambda *a, **k: release(a[-1])   # (device) / (mode, device)
    try:
        for comp in ("text_encoder", "transformer", "vae"):
            ex._execute_component(comp, "forward", None)
    finally:
        E._release_device_memory = kept
    return ex, log, outputs, calls


def test_the_failed_component_is_re_planned_and_called_again_with_the_finished_outputs_kept(caplog):
    import logging
    caplog.set_level(logging.WARNING, logger="neurobrix.core.runtime.executor")
    ex, log, outputs, calls = _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})],
                                   {"vae": 1})
    assert calls == {"text_encoder": 1, "transformer": 1, "vae": 2}       # nothing finished runs again
    assert outputs["transformer.output_0"] == "transformer under lazy_sequential"   # the latents kept
    assert ex.plan.component_stream == {"vae": {"chunks": 4}}               # the new plan in force
    assert ex._flow_ctx.plan is ex.plan and ex._input_synthesizer.plan is ex.plan and ex._flow_ctx.strategy == "S1"
    assert ex.executors["vae"].name == "exec-vae-1" and ex.executors["transformer"].name == "exec-transformer-0"
    assert ex._stream_runtime == {}                    # the old vae's stream pieces are not reused
    # recorded first, every component unloaded and the cache released before Prism is asked, then the vae re-placed
    assert log[0] == "record" and log.index("solve") > log.index(("release", [True]))
    assert [e for e in log if isinstance(e, tuple) and e[0] in ("build", "tiling")] == [("build", "vae"), ("tiling", ["vae"])]
    # one WARNING record: shown on the terminal whatever the level (nbxtensor.terminal: WARNING always shown)
    said = [r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and "re-planned after a device out-of-memory" in r.getMessage()]
    assert len(said) == 1 and "vae ran out of device memory" in said[0] and "10033 MB" in said[0]
    assert "re-enters at vae" in said[0] and "text_encoder, transformer kept" in said[0]


def test_a_warm_daemon_re_planned_to_a_cold_plan_is_cold_before_its_executors_are_rebuilt():
    """A served request re-planned from a plan that holds its components together to one priced phase by phase: the
    daemon's cold decision for the new plan is taken before any executor is rebuilt, and reaches every executor and
    the flow the request re-enters. Before: the rebuilt vae took the old warm flag at its creation, the kept executors
    and the flow kept theirs, and the components stayed resident together under a plan that budgets them one phase
    at a time (red)."""
    warm = lambda plan: plan.component_stream == {}
    ex, _, _, _ = _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})], {"vae": 1},
                       persistent=warm)
    assert ex.executors["vae"].name == "exec-vae-1"
    assert ex._persistent_mode is False and ex._flow_ctx.persistent_mode is False
    assert {c: e._persistent for c, e in ex.executors.items()} == {"text_encoder": False, "transformer": False,
                                                                     "vae": False}


@pytest.mark.parametrize("new_plan_warm", [True, False])
def test_a_warm_daemon_s_release_before_the_re_plan_frees_every_component(new_plan_warm):
    """On a warm daemon the release before the re-plan really unloads every component (the persistence guard of
    `_unload_component_weights` kept them all, so Prism re-planned with every weight still on the card, red); then the
    daemon's decision for the new plan is in force, warm again or cold."""
    ex, log, _, _ = _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})], {"vae": 1},
                         persistent=lambda plan: new_plan_warm)
    assert not [e for e in log if isinstance(e, tuple) and e[0] == "kept"]
    assert {e[1] for e in log if isinstance(e, tuple) and e[0] == "unload"} == {"text_encoder", "transformer", "vae"}
    assert log.index(("unload", "vae")) < log.index("solve")
    assert ex._persistent_mode is new_plan_warm and ex._flow_ctx.persistent_mode is new_plan_warm
    assert all(e._persistent is new_plan_warm for e in ex.executors.values())


def test_a_warm_daemon_s_refused_re_plan_stays_warm():
    """Prism refuses the re-plan: the request fails by name, and the daemon's components keep the warm decision they
    had (the release before the re-plan does not leave a warm daemon serving cold)."""
    sink = []
    with pytest.raises(RuntimeError, match="Prism refuses"):
        _run([_plan("lazy_sequential"), RuntimeError("no plan")], {"vae": 1}, persistent=lambda plan: True, sink=sink)
    ex = sink[0]
    assert ex._persistent_mode is True and ex._flow_ctx.persistent_mode is True
    assert all(e._persistent for e in ex.executors.values())


def test_a_run_s_re_plan_leaves_its_persistence_as_it_was():
    ex, _, _, calls = _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})], {"vae": 1})
    # the re-plan happened (its plan in force, the vae rebuilt and called again), so the persistence read below is
    # the one the re-plan left - never the run's untouched start
    assert ex.plan.component_stream == {"vae": {"chunks": 4}} and ex.executors["vae"].name == "exec-vae-1"
    assert calls["vae"] == 2
    assert ex._persistent_mode is False and ex._flow_ctx.persistent_mode is False
    assert not any(e._persistent for e in ex.executors.values())


def test_the_failed_call_s_frames_are_gone_before_the_cache_is_released():
    _, log, _, _ = _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})], {"vae": 1})
    assert ("release", [True]) in log and ("release", [False]) not in log


def test_the_same_plan_for_the_components_left_is_a_named_refusal():
    with pytest.raises(RuntimeError, match=r"same plan \(lazy_sequential\) for the components left \(vae\)") as e:
        _run([_plan("lazy_sequential"), _plan("lazy_sequential")], {"vae": 1})
    assert "10033 MB) is recorded" in str(e.value)


def test_prism_s_refusal_is_the_run_s_named_refusal():
    refusal = RuntimeError("No plan fits the memory free: 31 000 MB required, 24 000 MB available")
    with pytest.raises(RuntimeError, match=r"Prism refuses:\nNo plan fits the memory free"):
        _run([_plan("lazy_sequential"), refusal], {"vae": 1})


def test_a_component_is_re_planned_once_never_in_a_loop():
    with pytest.raises(RuntimeError, match=r"vae ran out of device memory again after its one re-plan"):
        _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4}),
              _plan("lazy_sequential", vae_stream={"chunks": 8})], {"vae": 2})


def test_an_error_that_is_no_device_oom_or_an_unarmed_run_fails_as_before():
    with pytest.raises(RuntimeError, match=r"^Failed at op aten.conv3d::7") as e:
        _run([_plan("lazy_sequential"), _plan("x")], {"vae": 1}, error=ValueError)
    assert isinstance(e.value.__cause__, ValueError)
    with pytest.raises(RuntimeError, match=r"^Failed at op aten.conv3d::7"):
        _run([_plan("lazy_sequential"), _plan("x")], {"vae": 1}, armed=False)


def test_each_engine_knows_its_device_oom_from_its_own_facts():
    """compiled: torch's typed OutOfMemoryError, or the message the vendor file declares (Apple: MPS raises it untyped);
    triton: the allocator's OutOfDeviceMemory - anywhere in the chain the sequences raise."""
    import torch
    from nbxtensor.errors import OutOfDeviceMemory
    from neurobrix.cli.commands.run import arm_replan

    def armed(mode, brand, arch, dev):
        d = types.SimpleNamespace(brand=brand, architecture=arch, get_device_string=lambda: dev)
        ex = types.SimpleNamespace()
        arm_replan(ex, mode, None, types.SimpleNamespace(devices=[d]), None, None, None, None)
        return ex.replan.is_device_oom

    def wrapped(inner):
        try:
            raise inner
        except Exception as e:
            try:
                raise RuntimeError(f"Failed at op aten.conv3d::7 (aten::conv3d): {e}") from e
            except RuntimeError as outer:
                return outer

    if hasattr(torch, "OutOfMemoryError"):
        mps = armed("compiled", "apple", "apple_m4_pro", "mps:0")
        assert mps(wrapped(RuntimeError("MPS backend out of memory (MPS allocated: 11.97 GiB, other allocations: 4.71 GiB)")))
        assert not mps(wrapped(RuntimeError("shapes cannot be multiplied")))
        cuda = armed("compiled", "nvidia", "volta", "cuda:0")
        assert cuda(wrapped(torch.OutOfMemoryError("CUDA out of memory.")))
        assert not cuda(wrapped(RuntimeError("MPS backend out of memory")))      # a message another vendor declares
    tri = armed("triton", "nvidia", "volta", "cuda:0")
    assert tri(wrapped(OutOfDeviceMemory("GPU malloc failed (error 2) for 8589934592 bytes")))
    if hasattr(torch, "OutOfMemoryError"):
        assert not tri(wrapped(torch.OutOfMemoryError("CUDA out of memory.")))


def test_what_the_flow_had_loaded_is_loaded_again_under_the_new_plan():
    _, log, _, _ = _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})], {"vae": 1},
                        loaded=("transformer",))
    assert ("load", "transformer") in log and log.index(("load", "transformer")) > log.index(("build", "vae"))


_PHASED = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": ["transformer"]},
                    "post_loop": ["vae"]}}


def _reloaded(log):
    return [e[1] for e in log if isinstance(e, tuple) and e[0] == "load"]


@pytest.mark.parametrize("persistent", [None, "cold daemon"])
def test_a_cold_replacement_reloads_only_what_its_phase_holds_beside_the_failed_component(persistent):
    """A warm daemon re-planned to a plan priced phase by phase (or a run's cold plan): the text encoder and transformer
    the warm plan held when the vae failed are not loaded again beside it - the cold plan budgets the vae alone
    (red: both were reloaded before the retry)."""
    ex, log, _, calls = _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})],
                             {"vae": 1}, loaded=("text_encoder", "transformer"), topology=_PHASED,
                             persistent=(lambda plan: plan.component_stream == {}) if persistent else None)
    assert ex.plan.component_stream == {"vae": {"chunks": 4}} and calls["vae"] == 2     # re-planned and retried
    assert ex._persistent_mode is False
    assert _reloaded(log) == []


def test_a_cold_replacement_reloads_what_shares_the_failed_component_s_phase():
    phased = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": []},
                       "post_loop": ["transformer", "vae"]}}
    _, log, _, _ = _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})], {"vae": 1},
                        loaded=("text_encoder", "transformer"), topology=phased)
    assert _reloaded(log) == ["transformer"]


def test_a_warm_replacement_reloads_everything_it_had():
    _, log, _, _ = _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})], {"vae": 1},
                        loaded=("text_encoder", "transformer"), topology=_PHASED, persistent=lambda plan: True)
    assert _reloaded(log) == ["text_encoder", "transformer"]


def test_a_component_holding_a_flow_s_state_is_never_run_again_or_rebuilt():
    """A decoder's KV cache lives in interceptors on its executor: a call that failed part way has written some layers,
    and a rebuilt executor has none - re-running either computes wrong tokens; the run refuses by name instead."""
    with pytest.raises(RuntimeError, match=r"vae holds state between its calls \(_op_uid_interceptors\)") as e:
        _run([_plan("lazy_sequential"), _plan("lazy_sequential", vae_stream={"chunks": 4})], {"vae": 1}, kv=("vae",))
    assert "10033 MB) is recorded" in str(e.value)
    moved = _plan("lazy_sequential", vae_stream={"chunks": 4})
    moved.components["transformer"].devices = ["cpu"]
    with pytest.raises(RuntimeError, match=r"Prism moves transformer, which holds state between its calls"):
        _run([_plan("lazy_sequential"), moved], {"vae": 1}, kv=("transformer",))


def test_the_triton_recovery_imports_no_torch():
    """R33: the Triton engine's recovery (its classifier, the executor's boundary) loads no torch."""
    import subprocess
    import sys
    code = ("import sys, types; sys.modules['torch'] = None\n"
            "from neurobrix.cli.commands.run import arm_replan\n"
            "from neurobrix import branch_door; branch_door._CHOSEN[0] = \"triton\"\n"
            "from neurobrix import branch_door as _bd\nRuntimeExecutor = _bd.module('core.runtime', 'executor').RuntimeExecutor\n"
            "from nbxtensor.errors import OutOfDeviceMemory\n"
            "ex = types.SimpleNamespace()\n"
            "arm_replan(ex, 'triton', None, types.SimpleNamespace(devices=[]), None, None, None, None)\n"
            "assert ex.replan.is_device_oom(OutOfDeviceMemory('GPU malloc failed'))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
