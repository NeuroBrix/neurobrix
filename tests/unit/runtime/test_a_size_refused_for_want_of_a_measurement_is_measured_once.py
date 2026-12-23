"""A size refused only because nothing measured its components yet is measured once, on a smaller request, and planned
again (`core/runtime/first_measure`): by `run` and by a daemon, on both branches.

Red if: a second refusal measures again; a refusal of another cause measures; the plan of the real request is asked with
another request than its own; what the measurement makes outlives it, or its process touches this one's seed; a request
that has no smaller one is measured at its own size; a calibration, whose reference arm is conservative by order, asks for
a measurement in its turn, or leaves its small request's growth to the plan of the large one; the daemon's own measurement is refused because the daemon runs.
No card, no model: the planner and the child process are stand-ins, the rest is the engine's own."""
from __future__ import annotations

import os
import random
import subprocess
from types import SimpleNamespace

import pytest

from neurobrix.core.config import get_family_config
from neurobrix.core.runtime import first_measure as F

ASKED = SimpleNamespace(height=768, width=768, num_frames=129)


def _refused(*names):
    return F.naming(RuntimeError("No plan fits"), names)


def _planner(*answers):
    left, asked = list(answers), []

    def solve():
        asked.append(1)
        answer = left.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    return solve, asked


def test_a_plan_that_fits_measures_nothing():
    solve, asked = _planner("plan")
    assert F.planned(solve, lambda names: pytest.fail("measured")) == "plan" and len(asked) == 1


def test_a_refusal_for_want_of_a_measurement_is_planned_again_once():
    measured = []
    solve, asked = _planner(_refused("vae", "transformer"), "plan")
    assert F.planned(solve, lambda names: measured.append(names) or True) == "plan"
    assert measured == [("transformer", "vae")] and len(asked) == 2


def test_the_second_refusal_stands():
    measured, second = [], _refused("vae")
    solve, asked = _planner(_refused("vae"), second)
    with pytest.raises(RuntimeError) as said:
        F.planned(solve, lambda names: measured.append(names) or True)
    assert said.value is second and len(measured) == 1 and len(asked) == 2


@pytest.mark.parametrize("measured", [True, False])
def test_another_refusal_and_a_measurement_that_gave_nothing_stand(measured):
    first = _refused(*([] if measured else ["vae"]))
    solve, asked = _planner(first)
    with pytest.raises(RuntimeError) as said:
        F.planned(solve, lambda names: measured)
    assert said.value is first and len(asked) == 1


def test_a_wrapped_refusal_is_read_through_its_chain():
    try:
        raise RuntimeError("at this size") from _refused("vae")
    except RuntimeError as wrapped:
        solve, _asked = _planner(wrapped, "plan")
    assert F.planned(solve, lambda names: names == ("vae",)) == "plan"


@pytest.mark.parametrize("asked, family, stated, small", [
    (ASKED, "video", {"envelope": {"min": {"height": 192, "width": 336}}},
     {"height": 192, "width": 336, "num_frames": 129, "steps": 2}),
    (SimpleNamespace(height=480, width=848, num_frames=163), "video",
     {"confirmation": {"height": 480, "width": 848, "num_frames": 25}},
     {"height": 480, "width": 848, "num_frames": 25, "steps": 2}),
    (ASKED, "video", {"gate": {"num_frames": 9}}, {"height": 384, "width": 384, "num_frames": 9, "steps": 2}),
    (SimpleNamespace(height=256, width=256, num_frames=49), "video",                # the size stated is larger: this one, shorter
     {"confirmation": {"height": 480, "width": 848}, "gate": {"num_frames": 9}},
     {"height": 256, "width": 256, "num_frames": 9, "steps": 2}),
    (SimpleNamespace(height=4096, width=4096, num_frames=None), "image", {}, {"height": 2048, "width": 2048, "steps": 8}),
])
def test_the_smaller_request_is_the_container_s_then_the_family_s(asked, family, stated, small):
    assert F.smaller_request(asked, get_family_config(family), stated) == small


@pytest.mark.parametrize("asked, stated", [
    (SimpleNamespace(height=None, width=None, num_frames=None), {}),                                  # a text model
    (SimpleNamespace(height=192, width=336, num_frames=9), {"envelope": {"min": {"height": 192, "width": 336}}}),
    (SimpleNamespace(height=64, width=64, num_frames=1), {}),
])
def test_a_request_with_no_smaller_one_is_not_measured(asked, stated):
    assert F.smaller_request(asked, get_family_config("video"), stated) is None


@pytest.fixture
def child(monkeypatch):
    seen = SimpleNamespace(code=0, commands=[], env=None)

    def run(command, **kw):
        folder = os.path.dirname(command[command.index("--output") + 1])
        assert os.path.isdir(folder)
        seen.commands.append(command)
        seen.folder, seen.env = folder, kw["env"]
        return subprocess.CompletedProcess(command, seen.code, stdout="a line\nout of memory\n")
    monkeypatch.setattr(F.subprocess, "run", run)
    return seen


@pytest.mark.parametrize("mode, flag", [("triton", "--triton"), ("compiled", "--compiled"),
                                        ("triton_sequential", "--triton-sequential")])
def test_calibrate_reads_the_command_it_is_given(child, mode, flag):
    from neurobrix.cli import create_parser
    request = SimpleNamespace(input_image="a.png", mode="i2v", seed=7, prompt="mine")
    draws = random.getstate()
    assert F.measure_apart("org/m", mode, ["vae"], {"height": 192, "width": 336, "num_frames": 9, "steps": 2}, request,
                           hardware="v100-32g", accept_slow=True)
    command = child.commands[0]
    args = create_parser().parse_args(command[command.index("calibrate"):])
    assert flag in command and args.only_missing and args.accept_slow and args.model == "org/m"
    assert (args.height, args.width, args.num_frames, args.steps) == (192, 336, 9, 2)
    assert (args.input_image, args.mode, args.hardware) == ("a.png", "i2v", "v100-32g")
    assert args.seed is None and args.prompt is None                 # the real request's own stay its own
    assert random.getstate() == draws and not os.path.exists(child.folder)


def test_a_measurement_that_fails_is_said_and_gives_nothing(child, caplog):
    child.code = 1
    with caplog.at_level("INFO"):
        assert F.measure_apart("m", "triton", ["vae"], {"height": 64, "width": 64}, SimpleNamespace()) is False
    assert "out of memory" in caplog.text and not os.path.exists(child.folder)


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_a_calibration_in_progress_asks_for_no_measurement(monkeypatch, branch):
    import importlib
    from neurobrix.cli.commands.calibrate import _arm
    from neurobrix.core.runtime import precision_contract
    widths = importlib.import_module(f"neurobrix.{branch}.prism.runtime_widths")
    monkeypatch.delenv(precision_contract.FLAG_ENV, raising=False)
    monkeypatch.setattr(precision_contract, "load_calibration", lambda *a: None)
    priced = lambda: widths.plan_time_contract("m", "vae", {"ops": {}}, "float16").unmeasured     # noqa: E731
    assert priced() is True
    with _arm("0"):
        assert priced() is False


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_either_planner_s_refusal_carries_the_names(branch):
    import importlib
    prism = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    solver = prism.PrismSolver()
    card = SimpleNamespace(device_string="cuda:0", capacity_mb=300.0, spec=SimpleNamespace(has_unified_memory=False))
    memory = prism.ComponentMemory("vae", weight_bytes=100 << 20, activation_bytes=800 << 20, overhead_bytes=0)
    solver._unmeasured = {"vae"}
    with pytest.raises(RuntimeError, match="No plan fits") as said:
        solver._fail_error([("vae", memory)], [card], host_mb=100.0)
    assert said.value.unmeasured == ("vae",) and "`neurobrix calibrate`" in str(said.value)


@pytest.mark.parametrize("pid, other", [("41", False), ("42", True), (None, True)])
def test_the_daemon_s_own_measurement_runs_beside_it(monkeypatch, pid, other):
    from neurobrix.serving import client
    monkeypatch.setattr(client.DaemonClient, "is_running", staticmethod(lambda: True))
    monkeypatch.setattr(client.DaemonClient, "get_pid", staticmethod(lambda: 41))
    monkeypatch.setenv(client.MEASURES_FOR, pid) if pid else monkeypatch.delenv(client.MEASURES_FOR, raising=False)
    assert client.DaemonClient.another_is_running() is other


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_a_daemon_measures_apart_then_plans_the_request_it_was_asked(monkeypatch, mode):
    from neurobrix.serving import client, engine
    planned, measured = [], []

    def solve_served(container, hw, config, mode, **kw):
        planned.append(config)
        if len(planned) == 1:
            raise _refused("vae")
        return "plan", config
    monkeypatch.setattr(engine._branch_door, "names", lambda *a: (solve_served,))
    monkeypatch.setattr("neurobrix.core.state.price.require_ssd_stream_support", lambda *a: {})
    monkeypatch.setattr(F, "measured_for", lambda *a, **k: measured.append((a, k)) or True)
    e = engine.InferenceEngine.__new__(engine.InferenceEngine)
    e.mode, e.hardware_id, e.ssd_stream_budget_mb, e._container = mode, None, 0, object()
    e._slow_consented = lambda: False
    assert e._solve_served(None, ASKED, {"image_path": "a.png"}) == ("plan", ASKED)
    (args, how), = measured
    assert planned == [ASKED, ASKED] and args[1:4] == (mode, ("vae",), ASKED) and args[4].input_image == "a.png"
    assert how["env"][client.MEASURES_FOR] == str(os.getpid()) and client.MEASURES_FOR not in os.environ


@pytest.mark.parametrize("census, small", [(True, False), (False, True)])
def test_a_shadow_census_measures_nothing(monkeypatch, tmp_path, census, small):
    from neurobrix.kernels import census as shadow
    monkeypatch.setattr(shadow, "active", lambda: census)
    monkeypatch.setattr(F, "measure_apart", lambda *a, **k: True)
    container = SimpleNamespace(cache_path=tmp_path, get_manifest=lambda: {"family": "video", "model_name": "m"})
    assert F.measured_for(container, "triton", ("vae",), ASKED, SimpleNamespace()) is small


@pytest.mark.parametrize("about_to_run, plays", [(True, 1), (False, 0)])
def test_run_measures_and_a_plan_that_is_read_plays_nothing(monkeypatch, about_to_run, plays):
    from neurobrix.cli.commands import run as R
    solved, played = [], []

    def solve(container, hw, config, *a, **k):
        solved.append(config)
        if len(solved) == 1:
            raise _refused("vae")
        return SimpleNamespace(execution_door=None), config
    monkeypatch.setattr(R, "_solve", solve)
    monkeypatch.setattr(R, "container_defaults", lambda path: {})
    monkeypatch.setattr(R, "note_the_size", lambda *a: None)
    monkeypatch.setattr(R, "request_input_config", lambda *a: ASKED)
    monkeypatch.setattr(F, "measured_for", lambda *a, **k: played.append(a) or True)
    args = SimpleNamespace(hardware=None, accept_slow=False)
    settle = lambda: R._plan_settled(SimpleNamespace(cache_path="c"), {}, "video", None, args, "triton", [], None,      # noqa: E731
                                     SimpleNamespace(id="p", total_vram_gb=32.0), True, about_to_run)
    if about_to_run:
        assert settle()["input_config"] is ASKED and solved == [ASKED, ASKED]
    else:
        with pytest.raises(RuntimeError, match="No plan fits"):
            settle()
    assert len(played) == plays


@pytest.mark.parametrize("only_missing, stored, kept", [(True, "same", True), (True, "other", False), (True, "empty", False),
                                                        (True, None, False), (False, "same", False)])
def test_only_missing_keeps_a_record_its_runs_read(monkeypatch, tmp_path, only_missing, stored, kept):
    from neurobrix.cli.commands import calibrate as C
    from neurobrix.core.dtype import calibration as cal
    path, dag, saved = tmp_path / "vae.json", {"ops": {}}, []
    if stored:
        path.write_text("{}")
    monkeypatch.setattr(cal, "store_path", lambda *a: path)
    monkeypatch.setattr(cal.CalibrationRecord, "load", staticmethod(lambda p: SimpleNamespace(
        observed_nothing=lambda: stored == "empty", matches=lambda d: d is dag and stored != "other")))
    record = SimpleNamespace(save=saved.append, max_abs={}, passes=1, non_finite=[])
    monkeypatch.setattr(cal, "record_of", lambda *a, **k: record)
    monkeypatch.setattr(cal.CalibrationRecord, "build", staticmethod(lambda *a, **k: record))
    census = SimpleNamespace(dag=dag, passes=1, decode_steps=0, signature="s", finalize=lambda: {}, non_finite_ops=lambda: [])
    written = C._write_records({(None, "vae"): census}, "m", {}, "triton", only_missing)
    assert written == saved == ([] if kept else [path])


@pytest.mark.parametrize("engine", ["triton", "compiled"])
def test_a_calibration_leaves_no_growth_to_plan_with(monkeypatch, tmp_path, engine):
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.core.runtime import runtime_growth
    monkeypatch.setattr(runtime_growth, "path", lambda *a: tmp_path / "growth.json")
    cal.begin_calibration()
    try:
        assert runtime_growth.record("m", engine, "volta", {0: 1.0}, {0: 9.0}) is None
    finally:
        cal.end_calibration()
    assert runtime_growth.load("m", engine, "volta") is None
    assert runtime_growth.record("m", engine, "volta", {0: 1.0}, {0: 9.0}) == 8.0 == runtime_growth.load("m", engine, "volta")
