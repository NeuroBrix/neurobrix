"""A voice whose length is born as it speaks is not refused for ten minutes of sound it almost never makes.

A model that reads phonemes says 510 at once at most, each of 50 frames at most: its decoder was planned at 25 600 frames
(640 s of sound) whatever the text, and the plan refused where that alone did not hold. Kokoro-82M on a 24 GB Mac with
13 009 MB free, Triton: 10 118 MB planned, the decoder's activations counted 1.477 times for the arena: REFUSED, for a
sentence of two seconds whose decoder holds 352 MB.

Now the plan at the most stands wherever it holds, unchanged. Elsewhere the decoder is planned at the longest share that
holds, and a longer sound is decided when its predictor has made it, before the decoder runs.

The container is synthetic and has the voice's own shape: a predictor whose frames no expression of its inputs bounds, a
decoder fed by it that holds 9 000 MB at the most. No card. Both branches."""
from __future__ import annotations

import copy
import importlib
import json
from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from neurobrix.cli.commands.run import request_input_config
from neurobrix.nbx import NBXContainer
from tests.unit.flow.test_a_text_is_spoken_segment_by_segment import BLOCK, VOCAB, _voices
from tests.unit.prism._graph import as_graph
from tests.unit.prism._pinned_machine import APPLE_M4_PRO, pin_host, pin_no_calibration, profile

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
PHONEMES, FRAMES = 510, 50                       # the most a segment holds, the most one of them lasts
MOST = (PHONEMES + 2) * FRAMES
WIDE, HELD = 15360, 6                            # six tensors of 1 500 MB at the most are alive at once in the decoder
ROOMY, CALM, BUSY = 20000, 13009, 8000           # MB free on the Mac: the most holds in both branches, the card's two cases


def _sym(sid, built):
    return {"type": "symbol", "id": sid, "trace": built}


def _component(name, symbols, tensors, ops):
    """`tensors`: {id: (dims, dtype)}; `ops`: [(uid, type, inputs, output)], the last one's output is the component's."""
    held = {}
    for tid, (dims, dtype) in tensors.items():
        built = [d if isinstance(d, int) else d["trace"] for d in dims]
        fed = tid.startswith("input::")
        held[tid] = {"tensor_id": tid, "shape": built, "dtype": dtype, "is_input": fed, "is_parameter": False,
                     "input_name": tid[7:] if fed else None, "symbolic_shape": {"dims": dims, "concrete": built}}
    held[ops[-1][3]]["output_name"] = "output" if name == "decoder" else "asr"
    return as_graph({
        "component_name": name, "tensors": held, "execution_order": [op[0] for op in ops],
        "ops": {uid: {"op_uid": uid, "op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": [out],
                      "input_shapes": [held[i]["shape"] for i in ins], "output_shapes": [held[out]["shape"]],
                      # each op its own computation: equal ones are run once (`cse`) and would hold one tensor, not six
                      "attributes": {"kwargs": {"alpha": 1} if kind == "aten::add" else {"of": uid}}} for uid, kind, ins, out in ops},
        "input_tensor_ids": [t for t in tensors if t.startswith("input::")], "output_tensor_ids": [ops[-1][3]],
        "symbolic_context": {"symbols": symbols, "expressions": {}}})


def _graphs():
    said, born, heard = _sym("s1", 23), _sym("s8", 28), _sym("s1", 23)
    predictor = _component("predictor", {
        "s1": {"name": "seq_len", "trace_value": 23, "source": "input::input_ids::dim_1", "constraints": {"min": 1}},
        "s8": {"name": "count", "trace_value": 28, "source": "aten.repeat_interleave::0::out_0::dim_0",
               "constraints": {"min": 0, "max": None}}},
        {"input::input_ids": ([1, said], "int64"), "aten.repeat_interleave::0::out_0": ([born], "float32"),
         "asr": ([1, 64, born], "float32")},
        [("aten.repeat_interleave::0", "aten::repeat_interleave", ["input::input_ids"], "aten.repeat_interleave::0::out_0"),
         ("aten.repeat::0", "aten::repeat", ["aten.repeat_interleave::0::out_0"], "asr")])
    wide = {f"wide{i}": ([1, WIDE, heard], "float32") for i in range(HELD)}
    ops = [(f"aten.repeat::{i}", "aten::repeat", ["input::asr"], f"wide{i}") for i in range(HELD)]
    narrow = {f"narrow{i}": ([1, 1, heard], "float32") for i in range(HELD)}
    ops += [(f"aten.mean::{i}", "aten::mean", [f"wide{i}"], f"narrow{i}") for i in range(HELD)]
    sums = ["narrow0", *(f"sum{i}" for i in range(1, HELD))]
    ops += [(f"aten.add::{i}", "aten::add", [sums[i - 1], f"narrow{i}"], sums[i]) for i in range(1, HELD)]
    decoder = _component("decoder", {
        "s1": {"name": "seq_len", "trace_value": 23, "source": "input::asr::dim_2", "constraints": {"min": 1}}},
        {"input::asr": ([1, 64, heard], "float32"), **wide, **narrow,
         **dict.fromkeys(sums[1:], ([1, 1, heard], "float32"))}, ops)
    return {"predictor": predictor, "decoder": decoder}


@pytest.fixture
def voice(tmp_path):
    root = tmp_path / "Synth-Voice"
    (root / "runtime").mkdir(parents=True)
    _voices(root)
    graphs = _graphs()
    (root / "manifest.json").write_text(json.dumps({
        "nbx_container_version": "0.2", "model_name": "Synth-Voice", "family": "tts", "dtype": "float32",
        "components": {c: {"type": "neural", "blocks": 0, "globals": 1} for c in graphs}}))
    (root / "topology.json").write_text(json.dumps({
        "components": {c: {} for c in graphs},
        "connections": [{"from": "global.input_ids", "to": "predictor.input_ids"}, {"from": "predictor.asr", "to": "decoder.asr"}],
        "flow": {"type": "audio", "text_front_end": {**BLOCK, "max_phonemes": PHONEMES}, "audio": {
            "direction": "tts", "stages": [{"component": c, "execution": "forward"} for c in graphs]}}}))
    (root / "runtime" / "variables.json").write_text("{}")
    (root / "runtime" / "defaults.json").write_text(json.dumps({
        "voice": "af_x", "speed": 1.0, "max_frames_per_token": FRAMES, "phoneme_vocab": VOCAB, "phoneme_pad_id": 9}))
    for name, graph in graphs.items():
        comp = root / "components" / name
        (comp / "weights").mkdir(parents=True)
        for file, said in (("graph", graph), ("profile", {"config": {"creator_dtype": "float32"}}), ("runtime", {}),
                           ("neurotax_map", {}), ("weights_index", {"tensors": {}})):
            (comp / f"{file}.json").write_text(json.dumps(said))
    return root


class _Args(SimpleNamespace):
    def __getattr__(self, name):                 # an option the command line did not carry
        return None


@pytest.fixture
def planned(voice, monkeypatch):
    """`planned(branch, free_mb, prompt, lengths=, **options)`: Prism's plan of a request, on the Mac with that much free."""
    def ask(branch, free_mb, prompt="ab", lengths=None, **options):
        if branch == "pytorch":
            pytest.importorskip("torch")
        monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
        pin_no_calibration(monkeypatch)
        pin_host(monkeypatch, 24576, free_mb, "the owner's Mac")
        container = NBXContainer.load(str(voice))
        manifest = container.get_manifest()
        asked = request_input_config(_Args(prompt=prompt, model="Synth-Voice", **options), manifest, "tts", container.cache_path)
        solver = importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver()
        loader = importlib.import_module(f"neurobrix.{branch}.prism.loader")
        return solver.solve_smart(container, profile(copy.deepcopy(APPLE_M4_PRO), loader), asked,
                                  mode="compiled" if branch == "pytorch" else "triton", lengths=lengths)
    return ask


def _untouched(plan):
    """What a run reads of a plan."""
    return (plan.strategy, plan.loading_mode, plan.total_memory_mb, plan.awaited_lengths,
            {c: (a.strategy, a.devices, a.memory_mb) for c, a in plan.components.items()})


@BRANCHES
@pytest.mark.parametrize("free_mb", [CALM, BUSY])
@pytest.mark.parametrize("prompt", ["ab", "ab ca " * 85], ids=["a short text", "510 phonemes"])
def test_a_text_is_planned_where_ten_minutes_of_its_sound_do_not_hold(branch, free_mb, prompt, planned):
    plan = planned(branch, free_mb, prompt)
    assert plan.execution_door is None and plan.strategy == "single_gpu", "the fast plan, not a slower one"
    # PyTorch holds the most in the calm case; Triton counts its arena there, 1.477 times these 9 000 MB
    held = branch == "pytorch" and free_mb == CALM
    assert plan.awaited_lengths == ({} if held else {"decoder": {"s1": MOST // 2}})


@BRANCHES
def test_a_plan_that_holds_at_the_most_is_the_same_as_before_and_is_solved_once(branch, planned, monkeypatch):
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver
    solved, now = [], solver._solve_now
    monkeypatch.setattr(solver, "_solve_now", lambda self, *a, **k: solved.append(1) or now(self, *a, **k))
    plan = planned(branch, ROOMY)
    assert plan.awaited_lengths == {} and len(solved) == 1
    assert _untouched(plan) == _untouched(planned(branch, ROOMY, lengths={})), "`{}`: planned at the most, no share sought"


@BRANCHES
@pytest.mark.parametrize("free_mb", [CALM, BUSY])
def test_the_longest_sound_there_can_be_is_still_planned(branch, free_mb, planned):
    plan = planned(branch, free_mb, lengths={"decoder": {"s1": MOST}})
    assert plan.execution_door is None and plan.awaited_lengths == {"decoder": {"s1": MOST}}
    assert plan.strategy == ("single_gpu" if branch == "pytorch" and free_mb == CALM else "layer_streaming")


@BRANCHES
def test_a_plan_made_again_in_the_run_at_the_most_seeks_no_share(branch, planned):
    plan = planned(branch, BUSY, lengths={})
    assert plan.awaited_lengths == {} and plan.strategy == "layer_streaming" and plan.execution_door is None


@BRANCHES
def test_phonemes_given_are_counted(branch, planned):
    """`--phonemes`: the request says how many there are, so nothing is awaited and a longer text costs what it holds."""
    short, longer = (planned(branch, BUSY, "ab" * n, phonemes=True) for n in (1, 40))
    assert short.awaited_lengths == longer.awaited_lengths == {}
    assert short.components["decoder"].memory_mb == pytest.approx(9000 * 4 / (PHONEMES + 2), abs=1)
    assert longer.components["decoder"].memory_mb == pytest.approx(9000 * 82 / (PHONEMES + 2), abs=1)


@BRANCHES
def test_a_machine_that_holds_no_length_refuses_as_it_did(branch, planned):
    with pytest.raises(RuntimeError):
        planned(branch, 60)


FED_BY = {"asr": ["predictor.asr"]}


class _Run:
    """The run's executor as `cover_the_length_made` reads it: a decoder fed by the predictor's frames."""
    def __init__(self, plan, ask, consent=None):
        self.plan, self.asked, self.consented = plan, [], []
        self.executors = {"decoder": SimpleNamespace(source_graph=lambda: _graphs()["decoder"])}
        self.variable_resolver = SimpleNamespace(resolved={})
        self.replan = SimpleNamespace(solve=lambda lengths: self.asked.append(lengths) or ask(lengths),
                                      consent=self.consented.append, persistent=None)

    def replan_between_requests(self, solve, persistent):
        self.plan = solve()
        assert persistent(self.plan) is False

    def makes(self, branch, frames):
        from neurobrix.core.runtime.replan import cover_the_length_made
        bind = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").bind_from_shapes
        self.variable_resolver.resolved = {"predictor.asr": SimpleNamespace(shape=(1, 64, frames))} if frames else {}
        cover_the_length_made(self, "decoder", FED_BY, bind, False)


@BRANCHES
def test_only_a_longer_sound_is_decided_again_and_never_twice(branch, planned):
    run = _Run(planned(branch, BUSY), lambda lengths: planned(branch, BUSY, lengths=lengths))
    first = run.plan
    for frames in (100, MOST // 2):
        run.makes(branch, frames)
    assert run.plan is first and run.asked == [], "a sound the plan covers is run as planned"
    run.makes(branch, 14000)
    assert run.asked == [{"decoder": {"s1": 14000}}] and run.consented == [run.plan] and run.plan.execution_door is None
    for frames in (14000, 13000, 100):
        run.makes(branch, frames)
    assert len(run.asked) == 1, "the lengths covered only grow"
    run.makes(branch, MOST)
    assert run.asked[1:] == [{"decoder": {"s1": MOST}}] and run.plan.strategy == "layer_streaming"


def test_a_length_already_covered_is_not_shortened_by_another_that_grows():
    from neurobrix.core.runtime.replan import cover_the_length_made
    run = _Run(SimpleNamespace(awaited_lengths={"decoder": {"s1": 100, "s3": 100}}), lambda lengths: SimpleNamespace())
    cover_the_length_made(run, "decoder", FED_BY, lambda graph, shapes: {"s1": 200, "s3": 50}, False)
    assert run.asked == [{"decoder": {"s1": 200, "s3": 100}}]


@BRANCHES
def test_a_length_that_cannot_be_read_or_planned_is_said(branch, planned):
    run = _Run(planned(branch, BUSY), None)
    with pytest.raises(RuntimeError, match="decoder was planned for a length made before it, and no output .* gives s1"):
        run.makes(branch, None)
    run.replan = None
    with pytest.raises(RuntimeError, match="given no way to plan again"):
        run.makes(branch, 14000)


@BRANCHES
def test_a_plan_made_again_in_the_run_covers_what_the_plan_in_force_covers(branch):
    """After a device out-of-memory: a plan at the most is not made again shorter than the sound being run."""
    if branch == "pytorch":
        pytest.importorskip("torch")
    executor = importlib.import_module(f"neurobrix.{branch}.core.runtime.executor").RuntimeExecutor
    for covered in ({}, {"decoder": {"s1": 14000}}):
        asked, run = [], object.__new__(executor)

        def plan(strategy):
            return SimpleNamespace(strategy=strategy, loading_mode="lazy", kv_cache_plan=None, awaited_lengths=covered, components={
                "decoder": SimpleNamespace(devices=["cuda:0"], dtype="float32", strategy=strategy)})
        run.plan, run.executors, run._completed = plan("single_gpu"), {"decoder": object()}, set()
        run._oom_strategies, run._oom_observed = set(), {}
        run.replan = SimpleNamespace(solve=lambda **said: asked.append(said) or plan("layer_streaming"), consent=None, consented=None)
        run._replanned_plan("decoder", "out of memory", held={})
        assert asked == [{"lengths": covered}]
