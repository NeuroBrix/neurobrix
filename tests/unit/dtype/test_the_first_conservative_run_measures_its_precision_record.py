"""A compiled run of a component with no usable precision record measures one.

The component runs the conservative path (no record: fp32 matmul store on fp16 compute); the census
`neurobrix calibrate` installs observes that run, and at the end of the request the record is written to
the engine store by the builder calibrate uses. The next resolve reads it and takes the contract. A
stored record refused as stale or empty is measured again and overwritten; a record the container
carries keeps precedence and is never measured over; a forced `NBX_ACTIVATIONS_FP16_SAFE` measures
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
    """The store under tmp, no session left behind, no env switch from the caller."""
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "store")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False, raising=False)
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
                       "attributes": {"args": [t("x"), t("r")]}},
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
                       "attributes": {"args": [t("h"), t("r")]}},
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
    for component, record in (embedded or {}).items():
        d = cache / "components" / component
        d.mkdir(parents=True, exist_ok=True)
        (d / "profile.json").write_text(json.dumps({cal.EMBED_KEY: record.to_dict()}))
    return str(cache)


def _executor(cache, dag, mode="compiled"):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    ex = GraphExecutor.__new__(GraphExecutor)
    ex._cache_path, ex._component_name, ex._dag, ex.mode = cache, dag["component_name"], dag, mode
    return ex


def _run(dag):
    """One pass of the component, as the compiled engine runs it; its output tensor."""
    inputs, weights = _feeds(dag)
    seq = CompiledSequence(copy.deepcopy(dag), torch.device("cpu"), torch.float32, amp_enabled=False)
    seq.compile()
    seq.bind_weights(weights)
    seq.bind_inputs(inputs)
    seq.run()
    return seq._arena[seq._tensor_id_to_slot["y"]].clone()


REQUEST = {"global.prompt": "a stimulus", "global.max_tokens": 8, "global.seed": 1, "global.image": [0.0]}


def _end_request(cache, completed=REQUEST):
    """The PyTorch executor's end of a request that ran to its end (`completed` = its inputs) or failed (None)."""
    me = SimpleNamespace(executors={}, _nbx_path_str=cache, mode="compiled")
    me._write_measured_records = lambda c: RuntimeExecutor._write_measured_records(me, c)
    RuntimeExecutor._end_of_request(me, SimpleNamespace(alone=lambda: True), completed)


def _first_run(cache, dags):
    """Load (resolve on the PyTorch branch's site), one pass per component, the request's end."""
    triples = [_executor(cache, d)._resolve_fp16_activation_policy(torch.float16) for d in dags]
    outs = [_run(d) for d in dags]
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
    assert cal.active_census("text_encoder") is None and not cal.measuring()   # nothing measured a second time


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
    old.save(cal.store_path(MODEL, "text_encoder"))
    triples, _ = _first_run(cache, [dag])
    assert triples == [(False, frozenset(), frozenset())]               # never trusted on this run
    assert "measures it again" in engine_log()
    rec = cal.CalibrationRecord.load(cal.store_path(MODEL, "text_encoder"))
    assert rec.graph_signature == cal.graph_signature(dag) and rec.passes == 1 and rec.max_abs
    assert _executor(cache, dag)._resolve_fp16_activation_policy(torch.float16)[0] is True


def test_an_embedded_record_is_never_measured_over(tmp_path):
    dag = _dag("text_encoder")
    other = copy.deepcopy(dag)
    other["ops"]["op_mul"]["op_type"] = "aten::div"                      # refused (stale), still the container's
    embedded = cal.CalibrationRecord.build(MODEL, "text_encoder", other, {"op_mm": 1.0}, stimulus={}, passes=1,
                                           reference="conservative")
    cache = _container(tmp_path, {"text_encoder": embedded})
    profile = tmp_path / MODEL / "components" / "text_encoder" / "profile.json"
    before = profile.read_bytes()
    assert _executor(cache, dag)._resolve_fp16_activation_policy(torch.float16) == (False, frozenset(), frozenset())
    assert cal.active_census("text_encoder") is None                    # no census installed
    _run(dag)
    _end_request(cache)
    assert profile.read_bytes() == before
    assert not cal.store_path(MODEL, "text_encoder").exists()


@pytest.mark.parametrize("flag", ["0", "1"])
def test_a_forced_env_flag_measures_nothing(tmp_path, monkeypatch, flag):
    monkeypatch.setenv("NBX_ACTIVATIONS_FP16_SAFE", flag)
    cache = _container(tmp_path)
    dag = _dag("text_encoder")
    _first_run(cache, [dag])
    assert cal.active_census("text_encoder") is None
    assert not cal.store_path(MODEL, "text_encoder").exists()


def test_a_triton_mode_executor_measures_nothing(tmp_path):
    cache = _container(tmp_path)
    dag = _dag("text_encoder")
    _executor(cache, dag, mode="triton")._resolve_fp16_activation_policy(torch.float16)
    assert cal.active_census("text_encoder") is None and not cal.measuring()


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
    _run(dag)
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
