"""A request that measures a component's precision writes its record at its end, and the next load reads it: the fusions
the measured run left out are made. A component the plan cut in pieces was cut on the measured run's graph, so a second
request on the same executor built its pieces on another graph than the plan's and was refused: Open-Sora-v2, two videos on
a 16 GB card, wrote the first and lost the second. The plan is made again before the second request's first step."""
import types

import pytest

from neurobrix import branch_door
from neurobrix.core.dtype import calibration as cal
from neurobrix.core.optim.passes.normalize import graph_fingerprint
from neurobrix.core.runtime.replan import Replan

MEASURED = {"ops": {"a": {}, "b": {}, "c": {}}, "execution_order": ["a", "b", "c"]}
FUSED = {"ops": {"ab": {}, "c": {}}, "execution_order": ["ab", "c"]}
STREAMED, WHOLE = ("text_encoder", "transformer"), "vae"


class Stop(Exception):
    pass


@pytest.fixture(params=["compiled", "triton"])
def run(request, monkeypatch):
    mode = request.param
    branch_door.choose(mode)
    module = branch_door.module("core.runtime", "executor")
    records = set()
    side = "triton" if mode == "triton" else "pytorch"
    normalize = __import__(f"neurobrix.{side}.core.optim.passes.normalize", fromlist=["x"])
    asked_graph = []

    def graph_now(_dag, _mode, _family, _pkg, component, _dtype):
        asked_graph.append(component)
        return FUSED if component in records else MEASURED
    monkeypatch.setattr(normalize, "normalize_for_container", graph_now)

    def plan():
        return types.SimpleNamespace(
            strategy="layer_streaming", loading_mode="lazy", kv_cache_plan=None, primary_device="cuda:0",
            layer_stream_graph={c: graph_fingerprint(graph_now(None, mode, "", None, c, "")) for c in STREAMED},
            components={c: types.SimpleNamespace(devices=["cuda:0"]) for c in (*STREAMED, WHOLE)})

    ex = module.RuntimeExecutor.__new__(module.RuntimeExecutor)
    ex.mode, ex.pkg, ex._persistent_mode = mode, None, False
    ex._container_id = "container"
    ex.executors = {c: types.SimpleNamespace(source_graph=dict, family="", compute_dtype_name=lambda: "float16")
                    for c in (*STREAMED, WHOLE)}
    ex.plan, ex.log = plan(), []
    ex.replan = Replan(is_device_oom=None, record_growth=None, solve=lambda **facts: ex.log.append(("solve", facts)) or plan(),
                       consent=lambda _p: ex.log.append("consent"))
    ex._release_for_a_new_plan = lambda: ex.log.append("release") or False
    ex.hold_components = lambda _held: None

    def take(new, changed, persistent):
        ex.plan = new
        ex.log.append(("take", sorted(changed), persistent))
    ex._take_plan = take
    ex.setup = lambda: None

    def stop():
        raise Stop                                   # past the plan: the request itself is not this test's
    ex._request_state = stop

    def ends(*components, observed=True, completed=True):
        """The request that measured `components` ends."""
        monkeypatch.setattr(cal, "take_enrolled", lambda _c: {c: None for c in components})

        def write(_container, component, _census, _mode):
            if observed:
                records.add(component)
            return object() if observed else None
        monkeypatch.setattr(cal, "write_measured", write)
        ex._write_measured_records({} if completed else None)

    def next_request(**kw):
        ex.log.clear()
        asked_graph.clear()
        with pytest.raises(Stop):
            ex.execute_steps({}, **kw)
        return list(ex.log)
    return types.SimpleNamespace(ex=ex, ends=ends, next=next_request, asked_graph=asked_graph)


def _door_agrees(run):
    records_graph = __import__(f"neurobrix.{'triton' if run.ex.mode == 'triton' else 'pytorch'}.core.optim.passes.normalize",
                               fromlist=["x"]).normalize_for_container
    return all(run.ex.plan.layer_stream_graph[c] == graph_fingerprint(records_graph(None, "", "", None, c, ""))
               for c in STREAMED)


def test_the_second_request_runs_on_the_plan_of_the_measured_graph(run):
    run.ends("text_encoder", WHOLE)
    assert not _door_agrees(run)                      # what the pieces were refused on
    assert run.next() == ["release", ("solve", {}), "consent", ("take", ["text_encoder"], False)]
    assert _door_agrees(run)
    assert run.next() == [] and run.asked_graph == []       # read once: the third request plans nothing


def test_the_lengths_the_plan_covers_are_kept(run):
    run.ex.plan.awaited_lengths = {WHOLE: {"s1": 40}}
    run.ends("text_encoder")
    assert ("solve", {"lengths": {WHOLE: {"s1": 40}}}) in run.next()


def test_a_record_that_moves_no_cut_plans_nothing(run):
    run.ends(WHOLE)                                   # held whole: its next load reads the record by itself
    assert run.next() == []
    run.ends("transformer", observed=False)           # nothing written
    assert run.next() == [] and run.asked_graph == []
    run.ends("transformer", completed=False)          # a failed request writes nothing
    assert run.next() == [] and run.asked_graph == []


def test_a_plan_made_since_on_the_record_stands(run):
    run.ends("text_encoder")
    run.ex.plan = run.ex.replan.solve()               # a daemon's request of another size planned before this one
    assert run.next() == []


def test_a_live_request_or_a_conversation_keeps_its_contract_and_the_next_one_reads_the_record(run):
    run.ends("text_encoder")
    assert run.next(kv_session=object()) == []
    run.ex.__dict__["_request_shared"] = types.SimpleNamespace(has_live=True)
    assert run.next() == []
    del run.ex.__dict__["_request_shared"]
    assert run.next()[-1][0] == "take"


def test_a_refused_plan_is_asked_again_by_the_next_request(run):
    run.ends("text_encoder")
    good = run.ex.replan.solve

    def refuse(**_facts):
        raise RuntimeError("no plan holds it")
    run.ex.replan.solve = refuse
    with pytest.raises(RuntimeError, match="no plan holds it"):
        run.ex.execute_steps({})
    run.ex.replan.solve = good
    assert run.next()[-1][0] == "take"
