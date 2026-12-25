"""A compiled run of a component with no usable precision record measures one.

The component runs the conservative path (no record: fp32 matmul store on fp16 compute); the census
`neurobrix calibrate` installs observes that run, and at the end of the request the record is written to
the engine store by the builder calibrate uses. The next resolve reads it and takes the contract. A
stored record refused as stale or empty is measured again and overwritten; any legacy
`precision_calibration` section in a container's `profile.json` is ignored and measured into the
branch's store without modifying `profile.json`; a forced `NBX_ACTIVATIONS_FP16_SAFE` measures
nothing. The census only observes: the measuring run's output equals a plain conservative run's bit for
bit over the same ops (it runs them unfused, as calibrate does).

Card-less: a synthetic graph through the PyTorch CompiledSequence on the CPU; the store is under tmp.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch

from neurobrix.core.dtype import calibration as cal
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor

MODEL = "ModelM"


@pytest.fixture(autouse=True)
def _store(tmp_path, monkeypatch):
    """The store under tmp, no session left behind, no env switch from the caller; the process runs the PyTorch branch
    (its records are read from that branch's part of the store, RED_LINES A.3; reset by tests/conftest.py)."""
    from neurobrix import branch_door
    branch_door._CHOSEN[0] = "pytorch"
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "store")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False, raising=False)
    monkeypatch.setattr(cal, "_DECODING", set())
    monkeypatch.delenv("NBX_ACTIVATIONS_FP16_SAFE", raising=False)
    monkeypatch.delenv("NBX_DISABLE_FUSION", raising=False)
    yield


def _dag(component, fusable=False):
    """x, r -> add -> (rms_norm -> silu * n) when `fusable` (the fusion store's residual-RMSNorm and SwiGLU
    sites), else x -> mm(w) -> add(r) -> mul(x)."""
    def t(tid):
        return {"type": "tensor", "tensor_id": tid}
    if fusable:
        ops = {
            "op_add": {"op_type": "aten::add", "input_tensor_ids": ["x", "r"], "output_tensor_ids": ["h"],
                       "attributes": {"args": [t("x"), t("r")], "kwargs": {"alpha": 1}}},
            "op_norm": {"op_type": "custom::rms_norm", "input_tensor_ids": ["h", "param::w"],
                        "output_tensor_ids": ["n"], "attributes": {"args": [t("h"), t("param::w")], "epsilon": 1e-6}},
            "op_silu": {"op_type": "aten::silu", "input_tensor_ids": ["n"], "output_tensor_ids": ["s"],
                        "attributes": {"args": [t("n")]}},
            "op_mul": {"op_type": "aten::mul", "input_tensor_ids": ["s", "n"], "output_tensor_ids": ["y"],
                       "attributes": {"args": [t("s"), t("n")]}},
        }
        w_shape = [16]
    else:
        ops = {
            "op_mm": {"op_type": "aten::mm", "input_tensor_ids": ["x", "param::w"], "output_tensor_ids": ["h"],
                      "attributes": {"args": [t("x"), t("param::w")]}},
            "op_add": {"op_type": "aten::add", "input_tensor_ids": ["h", "r"], "output_tensor_ids": ["n"],
                       "attributes": {"args": [t("h"), t("r")], "kwargs": {"alpha": 1}}},
            "op_mul": {"op_type": "aten::mul", "input_tensor_ids": ["n", "x"], "output_tensor_ids": ["y"],
                       "attributes": {"args": [t("n"), t("x")]}},
        }
        w_shape = [16, 16]
    tensors = {tid: {"shape": [4, 16], "dtype": "float16"} for tid in ("x", "r", "h", "n", "s", "y")}
    tensors["param::w"] = {"shape": w_shape, "dtype": "float16", "is_weight": True}
    return {"component_name": component, "ops": ops, "execution_order": list(ops), "tensors": tensors,
            "input_tensor_ids": ["x", "r"], "output_tensor_ids": ["y"]}


def _feeds(dag):
    g = torch.Generator().manual_seed(7)
    w_shape = dag["tensors"]["param::w"]["shape"]
    x = (torch.randn(4, 16, generator=g) * 30).half()
    r = (torch.randn(4, 16, generator=g) * 30).half()
    w = (torch.randn(*w_shape, generator=g) * 0.5).half()
    return {"x": x, "r": r}, {"param::w": w}


def _container(tmp_path, embedded=None):
    cache = tmp_path / MODEL
    cache.mkdir(exist_ok=True)
    (cache / "manifest.json").write_text(json.dumps({"model_name": MODEL, "family": "llm"}))
    (cache / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive_generation"}, "components": {}}))
    for component, record in (embedded or {}).items():
        d = cache / "components" / component
        d.mkdir(parents=True, exist_ok=True)
        (d / "profile.json").write_text(json.dumps({"precision_calibration": record.to_dict()}))
    return str(cache)


def _executor(cache, dag, mode="compiled"):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    ex = GraphExecutor.__new__(GraphExecutor)
    ex._cache_path, ex._component_name, ex._dag, ex.mode = cache, dag["component_name"], dag, mode
    return ex


def _run(dag, cache=None):
    """One pass of the component, as the compiled engine runs it inside the runtime executor of the container at
    `cache` (its setup and units run as that container's work); its output tensor."""
    inputs, weights = _feeds(dag)
    with cal.container_scope(cache):
        seq = CompiledSequence(copy.deepcopy(dag), torch.device("cpu"), torch.float32, amp_enabled=False)
        seq.compile()
        seq.bind_weights(weights)
        seq.bind_inputs(inputs)
        seq.run()
    return seq._arena[seq._tensor_id_to_slot["y"]].clone()


REQUEST = {"global.prompt": "a stimulus", "global.max_tokens": 8, "global.seed": 1, "global.image": [0.0]}


def _end_request(cache, completed=REQUEST):
    """The PyTorch executor's end of a request that ran to its end (`completed` = its inputs) or failed (None)."""
    me = SimpleNamespace(executors={}, _nbx_path_str=cache, mode="compiled", _disarm_user_lora=lambda: None)
    me._container_identity = lambda: RuntimeExecutor._container_identity(me)
    me._write_measured_records = lambda c: RuntimeExecutor._write_measured_records(me, c)
    RuntimeExecutor._end_of_request(me, SimpleNamespace(alone=lambda: True), completed)


def _start_request(cache, inputs=REQUEST):
    """The PyTorch executor's start of a request on the container at `cache`: the stimulus its records will name."""
    if cal.measuring():
        cal.measure_request(cache, cal.stimulus_of_inputs(inputs))


def test_a_stimulus_names_the_files_and_the_texts_of_its_request():
    assert cal.stimulus_of({"audio": "/a/b.wav", "reference_audio": ["/a/c.wav", "d.wav"], "prompt": None}) == {
        "audio": "b.wav", "reference_audio": ["c.wav", "d.wav"]}
    assert cal.stimulus_of_inputs({"prompt": "no", "speech.prompt": "no", "global.prompt": ["a", 1], "global.speaker": ["Ana", "Bob"], "global.seed": 3,
                                   "global.width": object()}) == {"speaker": ["Ana", "Bob"], "seed": 3}


def _first_run(cache, dags):
    """Load (resolve on the PyTorch branch's site), one pass per component, the request's end."""
    triples = [_executor(cache, d)._resolve_fp16_activation_policy(torch.float16) for d in dags]
    _start_request(cache)
    outs = [_run(d, cache) for d in dags]
    _end_request(cache)
    return triples, outs


def test_a_conservative_run_with_no_record_writes_one_store_record_per_component(tmp_path, engine_log):
    cache = _container(tmp_path)
    dags = [_dag("text_encoder"), _dag("model", fusable=True)]
    triples, _ = _first_run(cache, dags)
    assert triples == [(False, frozenset(), frozenset())] * 2          # this run: the conservative path
    for d in dags:
        rec = cal.CalibrationRecord.load(cal.store_path(MODEL, d["component_name"]))
        assert rec.graph_signature == cal.graph_signature(d)
        assert set(rec.max_abs) == set(d["ops"]) and rec.passes == 1
        assert rec.reference == "conservative" and rec.stimulus == {"prompt": "a stimulus", "max_tokens": 8, "seed": 1}
    log = engine_log()
    assert "this run measures one on the conservative path" in log and "precision record measured" in log
    assert str(cal.store_path(MODEL, "model")) in log
    assert not cal.measuring()                                          # the measurement ended with the request


def test_the_next_resolve_reads_the_record_and_takes_the_contract(tmp_path):
    cache = _container(tmp_path)
    dag = _dag("text_encoder")
    _first_run(cache, [dag])
    safe, pins, narrow = _executor(cache, dag)._resolve_fp16_activation_policy(torch.float16)
    assert safe is True
    assert cal.active_census("text_encoder", cache) is None and not cal.measuring()   # nothing measured a second time


@pytest.mark.parametrize("kind", ["stale signature", "observed nothing"])
def test_a_refused_store_record_is_measured_again_and_overwritten(tmp_path, engine_log, kind):
    cache = _container(tmp_path)
    dag = _dag("text_encoder")
    if kind == "stale signature":
        other = copy.deepcopy(dag)
        other["ops"]["op_mul"]["op_type"] = "aten::div"
        old = cal.CalibrationRecord.build(MODEL, "text_encoder", other, {"op_mm": 1.0}, stimulus={}, passes=1,
                                          reference="conservative")
    else:
        old = cal.CalibrationRecord.build(MODEL, "text_encoder", dag, {}, stimulus={}, passes=0,
                                          reference="conservative")
    from neurobrix.core.runtime.precision_contract import measured_by_this_run
    old.save(cal.store_path(MODEL, "text_encoder"))
    assert measured_by_this_run(cache, "text_encoder", dag, "float16") is True
    triples, _ = _first_run(cache, [dag])
    assert triples == [(False, frozenset(), frozenset())]               # never trusted on this run
    assert "measures it again" in engine_log()
    rec = cal.CalibrationRecord.load(cal.store_path(MODEL, "text_encoder"))
    assert rec.graph_signature == cal.graph_signature(dag) and rec.passes == 1 and rec.max_abs
    assert measured_by_this_run(cache, "text_encoder", dag, "float16") is False
    assert _executor(cache, dag)._resolve_fp16_activation_policy(torch.float16)[0] is True


@pytest.mark.parametrize("kind", ["valid", "stale", "empty"])
def test_an_embedded_profile_section_is_ignored_and_measured_into_the_store(tmp_path, kind):
    from neurobrix.core.runtime.precision_contract import measured_by_this_run
    dag = _dag("text_encoder")
    if kind == "valid":
        embedded = cal.CalibrationRecord.build(MODEL, "text_encoder", dag, {"op_mm": 1.0, "op_add": 1.0, "op_mul": 1.0},
                                               stimulus={}, passes=1, reference="conservative")
    elif kind == "stale":
        other = copy.deepcopy(dag)
        other["ops"]["op_mul"]["op_type"] = "aten::div"
        embedded = cal.CalibrationRecord.build(MODEL, "text_encoder", other, {"op_mm": 1.0}, stimulus={}, passes=1,
                                               reference="conservative")
    else:
        embedded = cal.CalibrationRecord.build(MODEL, "text_encoder", dag, {}, stimulus={}, passes=0,
                                               reference="conservative")
    cache = _container(tmp_path, {"text_encoder": embedded})
    profile = tmp_path / MODEL / "components" / "text_encoder" / "profile.json"
    before = profile.read_bytes()
    assert measured_by_this_run(cache, "text_encoder", dag, "float16") is True
    triples, _ = _first_run(cache, [dag])
    assert triples == [(False, frozenset(), frozenset())]               # embedded section ignored: conservative first run
    assert profile.read_bytes() == before                               # profile.json never touched
    rec = cal.CalibrationRecord.load(cal.store_path(MODEL, "text_encoder"))
    assert rec.graph_signature == cal.graph_signature(dag) and rec.passes == 1 and set(rec.max_abs) == set(dag["ops"])
    assert measured_by_this_run(cache, "text_encoder", dag, "float16") is False
    assert _executor(cache, dag)._resolve_fp16_activation_policy(torch.float16)[0] is True


@pytest.mark.parametrize("flag", ["0", "1"])
def test_a_forced_env_flag_measures_nothing(tmp_path, monkeypatch, flag):
    monkeypatch.setenv("NBX_ACTIVATIONS_FP16_SAFE", flag)
    cache = _container(tmp_path)
    dag = _dag("text_encoder")
    _first_run(cache, [dag])
    assert cal.active_census("text_encoder", cache) is None
    assert not cal.store_path(MODEL, "text_encoder").exists()


def test_a_triton_mode_executor_measures_nothing(tmp_path):
    cache = _container(tmp_path)
    dag = _dag("text_encoder")
    _executor(cache, dag, mode="triton")._resolve_fp16_activation_policy(torch.float16)
    assert cal.active_census("text_encoder", cache) is None and not cal.measuring()


@pytest.mark.parametrize("fusable", [False, True])
def test_the_measuring_run_s_output_equals_a_plain_conservative_run_bit_for_bit(tmp_path, monkeypatch, fusable):
    """The census observes; it changes no value. On a graph the fusion store rewrites, the measuring run runs the
    ops unfused (as `neurobrix calibrate` does, so every op is observed): its bytes are those of a plain
    conservative run over the same ops."""
    dag = _dag("model", fusable=fusable)
    if fusable:
        monkeypatch.setenv("NBX_DISABLE_FUSION", "1")
    plain = _run(dag)
    monkeypatch.delenv("NBX_DISABLE_FUSION", raising=False)
    cache = _container(tmp_path)
    _, (measured,) = _first_run(cache, [dag])
    assert cal.store_path(MODEL, "model").exists()
    assert torch.equal(measured, plain)


def test_a_failed_request_writes_nothing_and_the_next_run_measures_again(tmp_path):
    cache = _container(tmp_path)
    dag = _dag("text_encoder")
    _executor(cache, dag)._resolve_fp16_activation_policy(torch.float16)
    _run(dag, cache)
    _end_request(cache, completed=None)
    assert not cal.store_path(MODEL, "text_encoder").exists() and not cal.measuring()
    _first_run(cache, [dag])
    assert cal.store_path(MODEL, "text_encoder").exists()


def test_a_store_that_cannot_be_written_is_said_by_name_and_the_run_goes_on(tmp_path, monkeypatch, engine_log):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    monkeypatch.setattr(cal, "STORE_ROOT", blocker / "store")             # mkdir under a file: an OSError
    cache = _container(tmp_path)
    _first_run(cache, [_dag("text_encoder")])
    log = engine_log()
    assert "could not be written" in log and str(blocker / "store") in log
    assert not cal.measuring()


def _container_named(tmp_path, name):
    cache = tmp_path / name
    cache.mkdir()
    (cache / "manifest.json").write_text(json.dumps({"model_name": name, "family": "llm"}))
    (cache / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive_generation"}, "components": {}}))
    return str(cache)


def test_a_serving_warmup_request_measures_nothing_and_the_next_request_does(tmp_path):
    """The daemon's warmup request (InferenceEngine._prewarm) leaves no record and keeps the component enrolled; the
    first real request writes the record, measured over its own pass only, with its own stimulus."""
    from neurobrix.serving.engine import InferenceEngine
    cache = _container(tmp_path)
    dag = _dag("text_encoder")
    _executor(cache, dag)._resolve_fp16_activation_policy(torch.float16)      # the daemon's load

    def execute(inputs):                                                      # one request on the executor
        _start_request(cache, inputs)
        _run(dag, cache)
        _end_request(cache, completed=inputs)
    engine = InferenceEngine.__new__(InferenceEngine)
    engine._warm_serving, engine._family, engine._executor = True, "llm", SimpleNamespace(execute=execute)
    engine._prewarm()
    assert not cal.store_path(MODEL, "text_encoder").exists()
    assert cal.measuring() and cal.active_census("text_encoder", cache).passes == 0
    execute(REQUEST)
    rec = cal.CalibrationRecord.load(cal.store_path(MODEL, "text_encoder"))
    assert rec.passes == 1 and rec.stimulus == {"prompt": "a stimulus", "max_tokens": 8, "seed": 1}
    assert not cal.measuring()


def test_a_component_the_census_did_not_see_is_said_once_by_name_and_writes_nothing(tmp_path, engine_log):
    """An enrolled component whose census observed no op is a gap of the census: one warning naming the model and the
    component, no record on disk, and the next run measures it again."""
    cache = _container(tmp_path)
    seen, blind = _dag("text_encoder"), _dag("model")
    for d in (seen, blind):
        _executor(cache, d)._resolve_fp16_activation_policy(torch.float16)
    _start_request(cache)
    _run(seen, cache)                                                         # `model` runs where no census sees it
    engine_log()
    _end_request(cache)
    lines = [ln for ln in engine_log().splitlines() if "census could not see" in ln]
    assert len(lines) == 1 and f"{MODEL}/model" in lines[0]
    assert not cal.store_path(MODEL, "model").exists() and cal.store_path(MODEL, "text_encoder").exists()
    _first_run(cache, [blind])
    assert cal.CalibrationRecord.load(cal.store_path(MODEL, "model")).max_abs


def test_two_containers_with_the_same_component_name_each_measure_their_own_record(tmp_path):
    """Two models in one process, both with a `transformer`: each is enrolled, observed and written on its own."""
    a, b = _container_named(tmp_path, "ModelA"), _container_named(tmp_path, "ModelB")
    dag_a, dag_b = _dag("transformer"), _dag("transformer", fusable=True)
    for cache, d in ((a, dag_a), (b, dag_b)):
        _executor(cache, d)._resolve_fp16_activation_policy(torch.float16)
    _start_request(a)
    _start_request(b)
    _run(dag_a, a)
    _run(dag_b, b)
    _run(dag_b, b)
    _end_request(a)
    _end_request(b)
    rec_a = cal.CalibrationRecord.load(cal.store_path("ModelA", "transformer"))
    rec_b = cal.CalibrationRecord.load(cal.store_path("ModelB", "transformer"))
    assert (rec_a.graph_signature, set(rec_a.max_abs), rec_a.passes) == (cal.graph_signature(dag_a), set(dag_a["ops"]), 1)
    assert (rec_b.graph_signature, set(rec_b.max_abs), rec_b.passes) == (cal.graph_signature(dag_b), set(dag_b["ops"]), 2)


def test_a_calibration_keeps_one_census_per_container_for_a_shared_component_name(tmp_path, monkeypatch):
    """The session `neurobrix calibrate` installs: the same component name in two containers gives two censuses, each
    bound to its own graph and fed by its own runs."""
    monkeypatch.setenv("NBX_ACTIVATIONS_FP16_SAFE", "0")                     # calibrate's reference arm
    a, b = _container_named(tmp_path, "ModelA"), _container_named(tmp_path, "ModelB")
    dag_a, dag_b = _dag("transformer"), _dag("transformer", fusable=True)
    session = cal.begin_calibration()
    try:
        for cache, d in ((a, dag_a), (b, dag_b)):
            _executor(cache, d)._resolve_fp16_activation_policy(torch.float16)
        _run(dag_a, a)
        _run(dag_b, b)
        _run(dag_b, b)
    finally:
        cal.end_calibration()
    got = {key: (c.signature, set(c.finalize()), c.passes) for key, c in session.items()}
    assert got == {(a, "transformer"): (cal.graph_signature(dag_a), set(dag_a["ops"]), 1),
                   (b, "transformer"): (cal.graph_signature(dag_b), set(dag_b["ops"]), 2)}


# ---------------------------------------------------------------------------
# The bounded census: a measuring request observes its prefill and its decode steps until one adds no op, writes the
# record there, and runs the rest of the request as a conservative run does.
# ---------------------------------------------------------------------------

def _decode_dag(component="model"):
    """x, r -> add -> rms_norm -> silu * n = y (the fusion store's residual-RMSNorm and SwiGLU sites), and q * q = z: the
    prefill hands an empty q, so `op_sq` is first observed on a decode step (a decode-only op)."""
    def t(tid):
        return {"type": "tensor", "tensor_id": tid}
    ops = {
        "op_add": {"op_type": "aten::add", "input_tensor_ids": ["input::x", "input::r"], "output_tensor_ids": ["h"],
                   "attributes": {"args": [t("input::x"), t("input::r")], "kwargs": {"alpha": 1}}},
        "op_norm": {"op_type": "custom::rms_norm", "input_tensor_ids": ["h", "param::w"], "output_tensor_ids": ["n"],
                    "attributes": {"args": [t("h"), t("param::w")], "epsilon": 1e-6}},
        "op_silu": {"op_type": "aten::silu", "input_tensor_ids": ["n"], "output_tensor_ids": ["s"],
                    "attributes": {"args": [t("n")]}},
        "op_mul": {"op_type": "aten::mul", "input_tensor_ids": ["s", "n"], "output_tensor_ids": ["y"],
                   "attributes": {"args": [t("s"), t("n")]}},
        "op_sq": {"op_type": "aten::mul", "input_tensor_ids": ["input::q", "input::q"], "output_tensor_ids": ["z"],
                  "attributes": {"args": [t("input::q"), t("input::q")]}},
    }
    tensors = {tid: {"shape": [4, 16], "dtype": "float16"} for tid in ("h", "n", "s", "y", "z")}
    for i in ("x", "r", "q"):
        rows = {"type": "symbol", "id": f"rows_{i}", "trace": 4}         # the prefill hands no row of q
        tensors[f"input::{i}"] = {"shape": [4, 16], "symbolic_shape": {"dims": [rows, 16]}, "dtype": "float16",
                                  "is_input": True, "input_name": i}
    tensors["param::w"] = {"shape": [16], "dtype": "float16", "is_weight": True}
    return {"format": "tensor_dag", "version": "0.1", "component_name": component, "ops": ops,
            "execution_order": list(ops), "tensors": tensors,
            "input_tensor_ids": ["input::x", "input::r", "input::q"], "output_tensor_ids": ["y", "z"]}


def _graph_executor(cache, component="model"):
    """The compiled graph executor of the stand-in, loaded as the factory loads one (its container's cache path set
    before the graph), on the host with a V100's vendor profile (its fusion store listing)."""
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    ex = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu", dtype="float16", mode="compiled",
                       vendor_profile="volta")
    ex._cache_path = cache
    ex.load_graph_from_dict(_decode_dag(component))
    ex._weights = {"w": (torch.randn(16, generator=torch.Generator().manual_seed(3)) * 0.5).half()}
    return ex


def _decode_feeds():
    g = torch.Generator().manual_seed(7)
    return {k: (torch.randn(4, 16, generator=g) * 30).half() for k in ("x", "r", "q")}


def _step(ex, cache, feeds, decode):
    """One run of the component inside a unit of its request; the flow flags a decode step as the flow does."""
    with cal.container_scope(cache):
        ex.decode_step = decode
        try:
            return ex.run(dict(feeds))
        finally:
            ex.decode_step = False


def _measuring_request(tmp_path, monkeypatch, steps):
    """A first request with no record: load (resolve), prefill (empty q), then `steps` decode steps. Yields after each
    decode step whether the record is on disk and whether the component is still measured."""
    monkeypatch.setenv("NBX_DUMP_PLANNED_OPS", str(tmp_path / "planned.jsonl"))
    cache = _container(tmp_path)
    ex = _graph_executor(cache)
    ex._resolve_fp16_activation_policy(torch.float16)
    _start_request(cache)
    feeds = _decode_feeds()
    _step(ex, cache, {**feeds, "q": feeds["q"][:0]}, decode=False)
    seen = []
    for _ in range(steps):
        _step(ex, cache, feeds, decode=True)
        seen.append((cal.store_path(MODEL, "model").exists(), cal.active_census("model", cache) is not None))
    return cache, ex, seen


def _planned(tmp_path):
    """The op lists each compile of the component planned (NBX_DUMP_PLANNED_OPS), one list per compile."""
    lists, cur = [], []
    for line in (tmp_path / "planned.jsonl").read_text().splitlines():
        uid = json.loads(line)["op_uid"]
        if cur and uid == "op_add":
            lists.append(cur)
            cur = []
        cur.append(uid)
    return lists + [cur]


def test_the_census_stops_at_the_first_decode_step_that_adds_no_op_and_writes_the_record_there(tmp_path, monkeypatch,
                                                                                               engine_log):
    _, _, seen = _measuring_request(tmp_path, monkeypatch, steps=4)
    # decode step 1 observes op_sq (new): still measured; decode step 2 adds nothing: written there, measured no more
    assert seen == [(False, True), (True, False), (True, False), (True, False)]
    rec = cal.CalibrationRecord.load(cal.store_path(MODEL, "model"))
    assert set(rec.max_abs) == set(_decode_dag()["ops"]) and rec.passes == 3 and rec.decode_steps == 2
    assert rec.stimulus == {"prompt": "a stimulus", "max_tokens": 8, "seed": 1}
    assert "2 decode step(s), settled" in engine_log()
    assert not cal.measuring()


def test_the_rest_of_the_request_runs_the_conservative_path_a_plain_run_has(tmp_path, monkeypatch):
    """After the stop the component is no longer measured (its decode step may be captured) and its sequence is rebuilt
    with the fusion store, as a run with no measurement compiles it; its values are that run's."""
    cache, ex, _ = _measuring_request(tmp_path, monkeypatch, steps=3)
    after = _step(ex, cache, _decode_feeds(), decode=True)["y"].clone()
    measuring, *rebuilt = _planned(tmp_path)
    assert set(measuring) == set(_decode_dag()["ops"])                 # the measured steps: every op, unfused
    plain_ex = _graph_executor(None)
    (tmp_path / "planned.jsonl").unlink()
    plain = _step(plain_ex, None, _decode_feeds(), decode=True)["y"]
    assert rebuilt and rebuilt[-1] == _planned(tmp_path)[0] != measuring
    assert cal.active_census("model", cache) is None
    assert torch.equal(after, plain)


# ---------------------------------------------------------------------------
# A component outside the decode step (a head run once per token) ends its measurement at its first pass that adds no
# op once the request decodes; a measuring request runs its measurement first and the request after it, on the path a
# request with no measurement runs.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tokens", [4, 32])
def test_a_component_outside_the_decode_step_stops_at_its_first_pass_that_adds_no_op(tmp_path, tokens, engine_log):
    """The head runs once per token after the decode step: its second pass (the request decodes by then) adds no op, so
    its record is written there with 2 passes whatever the request's length, and it is measured no more."""
    cache = _container(tmp_path)
    model, head = _graph_executor(cache), _graph_executor(cache, "head")
    for ex in (model, head):
        ex._resolve_fp16_activation_policy(torch.float16)
    _start_request(cache)
    feeds = _decode_feeds()
    _step(model, cache, {**feeds, "q": feeds["q"][:0]}, decode=False)
    _step(head, cache, feeds, decode=False)
    for _ in range(tokens):
        _step(model, cache, feeds, decode=True)
        _step(head, cache, feeds, decode=False)
    rec = cal.CalibrationRecord.load(cal.store_path(MODEL, "head"))
    assert rec.passes == 2 and set(rec.max_abs) == set(_decode_dag()["ops"])
    assert cal.CalibrationRecord.load(cal.store_path(MODEL, "model")).passes == 3
    assert "0 decode step(s), settled" in engine_log() and not cal.measuring()


def test_a_component_run_with_no_decode_step_measures_the_whole_request(tmp_path):
    """No decode step (a diffusion denoiser run once per step): the component keeps measuring to the request's end."""
    cache = _container(tmp_path)
    head = _graph_executor(cache, "head")
    head._resolve_fp16_activation_policy(torch.float16)
    _start_request(cache)
    for _ in range(5):
        _step(head, cache, _decode_feeds(), decode=False)
    assert not cal.store_path(MODEL, "head").exists() and cal.active_census("head", cache).passes == 5
    _end_request(cache)
    assert cal.CalibrationRecord.load(cal.store_path(MODEL, "head")).passes == 5


VOCAB = 8


class _Session:
    """A stand-in language-model session over the stand-in graph executor: the hidden state carries the next token,
    the last token plus one - plus two on a run the census observes, standing for the unfused measuring path whose
    logits differ from the conservative path's. `kv` is the sequence the session holds."""

    def __init__(self, cache):
        self.cache, self.executor, self.kv = cache, _graph_executor(cache), []

    def _hidden(self, measured):
        return torch.nn.functional.one_hot(torch.tensor([[(self.kv[-1] + 1 + int(measured)) % VOCAB]]), VOCAB).float()

    def _run(self, feeds, decode):
        measured = cal.active_census("model", self.cache) is not None
        _step(self.executor, self.cache, feeds, decode)
        return self._hidden(measured)

    def prefill_steps(self, input_ids, batch_size, start=0, chunk=None):
        if False:
            yield
        self.kv = [int(t) for t in input_ids[0].tolist()]
        feeds = _decode_feeds()
        return self._run({**feeds, "q": feeds["q"][:0]}, decode=False)

    def decode_step(self, ids, inputs_embeds=None):
        self.kv.append(int(ids.reshape(-1)[0]))
        return self._run(_decode_feeds(), decode=True)


class _Strategy:
    """The head: a real graph executor run once per token (measured like any component), the logits read off the
    hidden state."""

    def __init__(self, cache):
        self.cache, self.head = cache, _graph_executor(cache, "head")

    def get_logits(self, last_hidden, step_idx):
        _step(self.head, self.cache, _decode_feeds(), decode=False)
        return last_hidden

    def embed_token(self, next_token, step_idx):
        return next_token

    def prepare_decode_input(self, next_token, token_embed, batch_size):
        return next_token, None


class _Generator:
    def __init__(self, max_tokens):
        self.max_tokens, self.tokens = max_tokens, []

    def __iter__(self):
        return iter(range(self.max_tokens))

    def sample(self, logits, step_idx):
        return logits[:, -1, :].argmax(dim=-1, keepdim=True)

    def commit(self, next_token, step_idx, token_id=None):
        self.tokens.append(int(next_token.reshape(-1)[0]))
        return len(self.tokens) >= self.max_tokens


def _request(cache, max_tokens, enrolled):
    """One request of the autoregressive flow over the stand-ins (the container's work, as the runtime executor runs it);
    `enrolled`: loaded with no record, so this request measures. Its generated tokens."""
    from neurobrix.core.runtime.steps import drain
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    session, strategy, generator = _Session(cache), _Strategy(cache), _Generator(max_tokens)
    if enrolled:
        for ex in (session.executor, strategy.head):
            ex._resolve_fp16_activation_policy(torch.float16)
        _start_request(cache)
    handler = AutoregressiveHandler.__new__(AutoregressiveHandler)
    handler.ctx = SimpleNamespace(speculative="none")
    with cal.container_scope(cache):
        drain(handler._request_steps(session, strategy, generator, torch.tensor([[3, 5]]), 1, 0, None, None, None))
    return generator.tokens


@pytest.mark.parametrize("max_tokens", [1, 6])
def test_a_measuring_request_s_output_equals_a_request_that_measures_nothing(tmp_path, max_tokens):
    """The measured path's logits differ from the conservative path's (the stand-in's census path adds one): the
    measuring request runs its measurement first and its own prefill and decode after it, so its tokens are a request
    with no measurement's, and the records are written (ended at the request's length when it is shorter than the
    censuses need)."""
    plain = _request(_container_named(tmp_path, "Plain"), max_tokens, enrolled=False)
    cache = _container(tmp_path)
    measured = _request(cache, max_tokens, enrolled=True)
    assert measured == plain == [(5 + 1 + i) % VOCAB for i in range(max_tokens)]
    for component in ("model", "head"):
        assert cal.CalibrationRecord.load(cal.store_path(MODEL, component)).max_abs
    assert not cal.measuring()


def test_an_op_by_op_run_counts_its_pass_and_a_compiled_run_leaves_it_to_its_sequence():
    """The end of one run of a component (`calibration.end_of_run`): an op-by-op run counts its pass on the census
    bound to it, with its decode flag (the compiled sequence counts its own, so a compiled run's end counts none);
    a run observed by no census counts nothing; outside a measuring model run nothing settles."""
    class _Census:
        def __init__(self):
            self.calls = []

        def pass_done(self, decode=False):
            self.calls.append(decode)

    c = _Census()
    assert cal.end_of_run(c, "/c", "model", "sequential", True, pass_done=True) is False   # no model run measures
    assert cal.end_of_run(c, "/c", "model", "sequential", False, pass_done=True) is False
    assert c.calls == [True, False]
    cal.end_of_run(c, "/c", "model", "compiled", True)
    assert c.calls == [True, False], "a compiled run's sequence counts its own pass"
    assert cal.end_of_run(None, "/c", "model", "sequential", True, pass_done=True) is False


def test_the_executor_s_op_by_op_pass_ends_through_end_of_run_with_its_pass_counted():
    """The op-by-op loop of `GraphExecutor._execute_all_ops` ends each pass through `end_of_run(..., pass_done=True)`
    and its compiled path through `end_of_run` without it (driving the op-by-op loop needs a full executor)."""
    import inspect
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    src = inspect.getsource(GraphExecutor._execute_all_ops)
    assert src.count("_cal_seq.end_of_run(self._range_census,") == 2
    assert src.count("self.decode_step, pass_done=True)") == 1


def test_two_writers_of_one_record_never_share_a_temporary_file(tmp_path, monkeypatch):
    """`CalibrationRecord.save` writes through a temporary file of its own (two processes measuring the same model
    write the same record path): each save asks for a fresh name beside the record, and a failed write leaves
    neither a temporary file nor a torn record."""
    import os as _os
    rec = cal.CalibrationRecord.__new__(cal.CalibrationRecord)
    monkeypatch.setattr(rec, "to_dict", lambda: {"k": 1}, raising=False)
    path = tmp_path / "store" / "model.json"
    names = []
    real = _os.replace
    monkeypatch.setattr(cal.os, "replace", lambda a, b: (names.append(str(a)), real(a, b)))
    rec.save(path)
    rec.save(path)
    assert len(set(names)) == 2 and all(n != str(path) + ".tmp" for n in names), names
    assert json.loads(path.read_text()) == {"k": 1}

    def boom(a, b):
        raise OSError("disk full")
    monkeypatch.setattr(cal.os, "replace", boom)
    with pytest.raises(OSError):
        rec.save(path)
    assert sorted(p.name for p in path.parent.iterdir()) == ["model.json"], "no temporary file left behind"
