"""A generative-speech answer after a text decoder that has its precision record already, on both branches.

What stood wrong, each cell red on it:
- the speech components' calibration ran to the end of the request (minutes of fp32 passes, then an out-of-memory):
  their request was never known to decode, the text decoder being unmeasured. They settle at their second pass, and the
  contract that pass wrote is loaded at once;
- the demand recorded at an out-of-memory counted the experts another component holds whole on that card, its expert
  slots and its streamed blocks as the failing component's own: Prism was asked for a plan no card can give;
- a text decoder whose loop had ended kept the speech components from being planned again ("holds state");
- the experts zero3 uploads again at each pass were not told to the MoE op, whose cached pointer table then named
  addresses of a former pass.

No card: fakes for the runs, fake addresses for the device tensors, a second torch device standing for the other card.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from neurobrix.core.dtype import calibration as cal

MIB = 1024 * 1024
BOTH = [pytest.param("pytorch", marks=pytest.mark.branch_side("pytorch")),
        pytest.param("triton", marks=pytest.mark.branch_side("triton"))]


def _executor_module():
    from neurobrix import branch_door
    if branch_door._CHOSEN[0] == "pytorch":
        pytest.importorskip("torch")
    return branch_door.module("core.runtime.executor")      # the copy of the side `branch_side` chose


# (a) the calibration of the speech components -------------------------------------------------------------------------

@pytest.fixture
def container(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "store")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False)
    monkeypatch.setattr(cal, "_DECODING", set())
    monkeypatch.delenv("NBX_ACTIVATIONS_FP16_SAFE", raising=False)
    monkeypatch.delenv("NBX_DISABLE_FUSION", raising=False)
    root = tmp_path / "ModelM"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"model_name": "ModelM", "family": "vlm"}))
    (root / "topology.json").write_text(json.dumps({"flow": {}, "components": {}}))
    return str(root)


def _dag(component):
    def t(tid):
        return {"type": "tensor", "tensor_id": tid}
    ops = {"op_mm": {"op_type": "aten::mm", "input_tensor_ids": ["x", "param::w"], "output_tensor_ids": ["h"],
                     "attributes": {"args": [t("x"), t("param::w")]}},
           "op_add": {"op_type": "aten::add", "input_tensor_ids": ["h", "x"], "output_tensor_ids": ["y"],
                      "attributes": {"args": [t("h"), t("x")], "kwargs": {"alpha": 1}}}}
    tensors = {tid: {"shape": [4, 16], "dtype": "float16"} for tid in ("x", "h", "y")}
    tensors["param::w"] = {"shape": [16, 16], "dtype": "float16", "is_weight": True}
    return {"component_name": component, "ops": ops, "execution_order": list(ops), "tensors": tensors,
            "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]}


MODE = {"pytorch": "compiled", "triton": "triton"}               # the mode each side's sequence names itself by
SPEECH = ("backbone", "predictor", "text_projection", "hidden_projection")


class _Engine:
    """The runtime executor as a speech leg calls it: it enrols a component without a record when its weights load, and
    ends each run as both sequences do (`calibration.end_of_run`)."""

    def __init__(self, container, side, reload_through_the_run=True):
        self.container, self.side, self.log = container, side, []
        self.recorded: set = set()
        self.executors = {c: SimpleNamespace(decode_step=False, name=c,
                                             reload_from_source_graph=lambda c=c: self._reload(c)) for c in SPEECH}
        self.ctx = SimpleNamespace(
            pkg=SimpleNamespace(cache_path=container), executors=self.executors, compute_dtype=lambda comp: None,
            variable_resolver=SimpleNamespace(resolved={}),
            reload_component_contract=self._reload if reload_through_the_run else None)

    def _reload(self, comp):
        self.recorded.add(comp)
        self.log.append(("reload", comp))

    def _ensure_weights_loaded(self, comp):
        if comp not in self.recorded:
            cal.enroll(self.container, comp, _dag(comp))

    def _execute_component(self, comp, phase, step):
        census = cal.current_census(comp, self.container)
        if census is not None:
            for uid in ("op_mm", "op_add"):
                census.observe_host(uid, 3.0, False)
        decode = self.executors[comp].decode_step
        self.log.append(("run", comp, census is not None, decode))
        cal.end_of_run(census, self.container, comp, MODE[self.side], decode, pass_done=True)

    def _get_component_output(self, comp):
        return f"{comp} output"


def _speak(engine, frames=4):
    from neurobrix.core.flow.speech import MeasuredSpeechLeg
    leg = MeasuredSpeechLeg(engine)
    for step in range(frames):
        for comp in ("text_projection", "hidden_projection"):
            assert leg._run_step(comp) == f"{comp} output"
        for comp in ("backbone", "predictor"):
            leg._run_step(comp, step)


def _text_decoder_answers(container, side):
    """The upstream decoder's decode step, its record already stored: nothing measures while it runs."""
    assert not cal.measuring()
    assert cal.end_of_run(None, container, "lm", MODE[side], True) is False


@pytest.mark.parametrize("side", BOTH)
@pytest.mark.parametrize("through_the_run", [True, False])
def test_each_speech_component_settles_at_its_second_pass_and_runs_the_third_under_its_contract(
        branch_side, side, through_the_run, container):
    _text_decoder_answers(container, side)
    engine = _Engine(container, side, through_the_run)
    _speak(engine)
    for comp in SPEECH:
        mine = [e for e in engine.log if e[1] == comp]
        assert [e[2] if e[0] == "run" else "reload" for e in mine] == [True, True, "reload", False, False], (comp, mine)
    assert not cal.measuring()                                               # nothing left to the end of the request
    records = [p for p in (cal.STORE_ROOT).rglob("*.json")]
    assert records, "no record written"
    assert all(ex.decode_step is False for ex in engine.executors.values())


@pytest.mark.parametrize("side", BOTH)
def test_an_unmeasured_step_is_never_marked_as_a_decode_step(branch_side, side, container):
    """The leg feeds its whole context again at each step: a decode step would be captured once per length."""
    _text_decoder_answers(container, side)
    engine = _Engine(container, side)
    _speak(engine)
    assert {e[3] for e in engine.log if e[0] == "run" and not e[2]} == {False}


@pytest.mark.parametrize("side", BOTH)
def test_the_mark_of_a_decoding_request_leaves_with_the_request(branch_side, side, container):
    _text_decoder_answers(container, side)
    assert cal._DECODING
    assert cal.take_enrolled(container) == {}
    assert not cal._DECODING


# (b) what a component was seen to need, less what the others hold on that card ----------------------------------------

LIVE, ASKED = 1000 * MIB, 40 * MIB


class _OOM(RuntimeError):
    live, requested, device_idx = LIVE, ASKED, 1


def _fail(executors, ratchets, module):
    ex = object.__new__(module.RuntimeExecutor)
    ex.executors = {"backbone": SimpleNamespace(device="cpu", _weights_loaded=False, _weights={}), **executors}
    ex.strategy = SimpleNamespace(_ratchet=ratchets)
    return ex


@pytest.mark.branch_side("triton")
@pytest.mark.parametrize("holder", ["strategy", "zero3 brick"])
def test_triton_counts_what_the_others_hold_on_the_failing_card_once(branch_side, holder):
    from nbxtensor import DType, Tensor
    address = iter(range(1 << 32, 1 << 40, 1 << 30))

    def arena(mib, card):
        return Tensor.from_raw(next(address), (mib * MIB,), DType.uint8, "cuda", owns_data=False, device_idx=card)

    def views(base, n, card):
        size = base.nbytes() // n
        return [Tensor.from_raw(base.data_ptr() + i * size, (size,), DType.uint8, "cuda", owns_data=False,
                                device_idx=card, base=base) for i in range(n)]

    def held(mib, card):
        g, u, d = views(arena(mib, card), 3, card)
        return SimpleNamespace(layers={"block.0": ([g], [u], [d])})

    def state():
        return {"gpu_cache": {0: {"w": arena(20, 1)}, 1: {"w": arena(400, 0)}},
                "expert_store": SimpleNamespace(slots=[tuple(views(arena(60, 1), 3, 1))]),
                "held_experts": [held(300, 1), held(500, 2)]}

    ratchets = {"lm": state(), "lm::head": {"gpu_cache": {0: {"w": arena(5, 1)}}},
                "backbone": state()}                                          # its own: part of its demand
    lm = SimpleNamespace(_weights_loaded=True, _weights={"near": arena(100, 1), "far": arena(700, 0)})
    ex = _fail({"lm": lm}, ratchets, _executor_module())
    if holder == "zero3 brick":
        ex.strategy = SimpleNamespace(_zero3_brick=ex.strategy)
    assert ex._observed_demand_mb("backbone", _OOM("out of memory")) == 1040 - (20 + 60 + 300 + 5 + 100)


@pytest.mark.branch_side("pytorch")
@pytest.mark.parametrize("holder", ["strategy", "zero3 brick"])
def test_pytorch_counts_what_the_others_hold_on_the_failing_card_once(branch_side, holder, monkeypatch):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core import device_utils
    from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore, TorchHeldExperts

    def tensor(mib, device="cpu"):
        return torch.empty(mib * MIB, dtype=torch.uint8, device=device)       # "meta" stands for another card

    def state():
        like = (tensor(2), tensor(2), tensor(2))
        return {"gpu_cache": {0: {"w": tensor(20)}, 1: {"w": tensor(400, "meta")}},
                "expert_store": TorchExpertStore(SimpleNamespace(n_slots=5), "cpu", like, host_compute_max_tokens=0),
                "held_experts": [TorchHeldExperts("cpu", {"block.0": [like, like]}, lambda d: d),
                                 TorchHeldExperts("meta", {"block.1": [like]}, lambda d: d)]}

    ratchets = {"lm": state(), "lm::head": {"gpu_cache": {0: {"w": tensor(5)}}}, "backbone": state()}
    lm = SimpleNamespace(_weights_loaded=True, _weights={"near": tensor(10), "far": tensor(700, "meta")})
    ex = _fail({"lm": lm}, ratchets, _executor_module())
    if holder == "zero3 brick":
        ex.strategy = SimpleNamespace(_zero3_brick=ex.strategy)
    monkeypatch.setattr(device_utils, "oom_figures", lambda exc, device=None: ("cpu", LIVE, ASKED))
    beside = 20 + 5 * 6 + 12 + 5 + 10
    assert ex._observed_demand_mb("backbone", _OOM("out of memory")) == 1040 - beside


# (c) a text decoder whose loop ended holds nothing back ---------------------------------------------------------------

def _plan(lm_card, stream=None):
    cards = {"lm": lm_card, "backbone": "cuda:0"}
    return SimpleNamespace(strategy="lazy_sequential", loading_mode="lazy",
                           components={c: SimpleNamespace(devices=[d], dtype="float16", strategy="single_gpu")
                                       for c, d in cards.items()},
                           component_stream={"backbone": stream} if stream else {})


def _replanned(session=None, ended=True):
    """`backbone` ran out of memory; the plan Prism gives moves the text decoder too, whose executor holds its KV."""
    ex = object.__new__(_executor_module().RuntimeExecutor)
    ex.plan = _plan("cuda:0")
    new = _plan("cuda:1", {"chunks": 2})
    ex.executors = {"lm": SimpleNamespace(_op_uid_interceptors={"sdpa::0": "kv"}, _kv_wrapper_taken=True),
                    "backbone": SimpleNamespace()}
    ex._completed, ex._ended, ex._oom_strategies, ex._oom_observed = {"lm"}, set(), set(), {}
    ex._flow_ctx = SimpleNamespace(kv_session=session)
    ex.strategy = None
    ex.replan = SimpleNamespace(solve=lambda **kw: new, consent=None, consented=None)
    if ended:
        ex.component_ended("lm")
    return ex, new, lambda: ex._replanned_plan("backbone", "backbone ran out", {"lm": ["_op_uid_interceptors"]})


@pytest.mark.parametrize("side", BOTH)
def test_a_speech_component_is_planned_again_once_the_text_decoder_has_ended(branch_side, side):
    ex, new, replanned = _replanned()
    plan, changed = replanned()
    assert plan is new and sorted(changed) == ["backbone", "lm"]
    assert not hasattr(ex.executors["lm"], "_kv_wrapper_taken")               # its kept cache is no live request's


@pytest.mark.parametrize("side", BOTH)
@pytest.mark.parametrize("why", [{"ended": False}, {"session": "a kept conversation"}])
def test_a_decoder_still_in_its_loop_or_its_conversation_is_not_moved(branch_side, side, why):
    """Each call of a decoder completes: between two steps of its loop it still holds the cache the next one reads."""
    with pytest.raises(RuntimeError, match="moves lm, which holds state between its calls"):
        _replanned(**why)[2]()


# (d) the experts zero3 uploads again at each pass ---------------------------------------------------------------------

def _moe(block):
    return {"num_experts": 2, "top_k": 1, "norm_topk_prob": True, "activation": "silu", "gate_scores_tid": "gs",
            "hidden_states_tid": "h",
            **{f"expert_{p}_weight_ids": [f"param::{block}.{e}.{p}" for e in range(2)] for p in ("gate", "up", "down")}}


def _ids(attrs):
    return [i for p in ("gate", "up", "down") for i in attrs[f"expert_{p}_weight_ids"]]


@pytest.fixture
def per_call(monkeypatch):
    pytest.importorskip("triton")
    import neurobrix.triton.moe as moe
    seen = []
    monkeypatch.setattr(moe, "execute_moe_fused", lambda **kw: seen.append(kw["weights_per_call"]))
    return seen


@pytest.mark.branch_side("triton")
def test_the_compiled_moe_op_reads_a_streamed_layer_s_weights_per_call(branch_side, per_call):
    from neurobrix.triton.sequence import TritonSequence
    seq = TritonSequence.__new__(TritonSequence)
    streamed, resident = _moe("block.0"), _moe("block.1")
    tids = ["gs", "h", *_ids(streamed), *_ids(resident)]
    seq._tid_to_slot = {t: i for i, t in enumerate(tids)}
    ops = [seq._compile_moe_fused_op(f"moe_fused::{n}", {"attributes": a, "output_tensor_ids": [f"o{n}"]}, ())
           for n, a in enumerate((streamed, resident))]
    arena = list(tids) + [None, None]
    for op in ops:
        op.func(arena)
    seq.streamed_weight_ids = frozenset(_ids(streamed))      # what the ratchet says once built, after the compile
    for op in ops:
        op.func(arena)
    assert per_call == [False, False, True, False]


@pytest.mark.branch_side("triton")
def test_the_sequential_moe_op_reads_a_streamed_layer_s_weights_per_call(branch_side, per_call):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode = "triton_sequential"
    streamed, resident = _moe("block.0"), _moe("block.1")
    store = {t: t for t in ["gs", "h", *_ids(streamed), *_ids(resident)]}
    ex._execute_moe_fused_triton_sequential(streamed, store)
    ex.streamed_weight_ids = frozenset(_ids(streamed))
    ex._execute_moe_fused_triton_sequential(streamed, store)
    ex._execute_moe_fused_triton_sequential(resident, store)
    assert per_call == [False, True, False]


@pytest.mark.branch_side("triton")
def test_zero3_says_which_weights_it_streams_and_takes_it_back_with_its_ratchet(branch_side):
    """Two blocks and a budget for one: the kept one is resident, the other's weights are named to the sequence and to
    the executor, until the ratchet is dropped."""
    from nbxtensor import DType, Tensor
    from neurobrix.triton.strategies.zero3 import Zero3Strategy
    names = ["layers.0.w", "layers.1.w"]

    class _Seq:
        _arena = [None, None]

        def get_op_blocks(self):
            return {b: {"first_op": b, "last_op": b, "ops": [b], "weight_slots": [b],
                        "weight_tensor_ids": [f"param::{n}"]} for b, n in enumerate(names)}

    seq = _Seq()
    ex = SimpleNamespace(_triton_seq=seq, _triton_seq_eager=None,
                         _weights={n: Tensor.empty_host((MIB,), DType.uint8, pinned=False) for n in names})
    strategy = Zero3Strategy(SimpleNamespace(hardware_profile=None, allocations={
        "lm": {"device": "zero3:cuda:0", "strategy": "zero3", "resident_weight_mb": 1.0}}))
    strategy.exec_device = "cuda:0"
    state = strategy._build_ratchet_state("lm", ex)
    assert state["resident"] == {0} and state["streamed"] == [1]
    assert seq.streamed_weight_ids == ex.streamed_weight_ids == frozenset({"param::layers.1.w"})
    strategy._drop_ratchet("lm")
    assert seq.streamed_weight_ids == ex.streamed_weight_ids == frozenset()
