"""What the exact passes leave in the graph, and what Prism counts of the run they leave.

Two ops recorded alike are not one value when an interceptor answers one of them, when the precision contract rounds one
of them otherwise, or when an op outside the `aten` set names one of their tensors by a bare string."""
from __future__ import annotations

import copy
import importlib
import types

import pytest

from neurobrix.core.optim.passes import const_fold
from neurobrix.core.runtime.sequence_steps import SEQUENCE_KEYS, SequenceSteps

ROWS = [1, 1024, 2048]
MB = 1024 * 1024


def _graph(*ops, weights=("w",)):
    """`ops`: (uid, op type, what it reads: a tensor's name or a scalar, output); the last output is the graph's."""
    tensors = {"x": {"shape": ROWS, "dtype": "float16", "is_input": True, "input_name": "x"},
               **{w: {"shape": ROWS, "dtype": "float16", "is_parameter": True, "weight_name": w} for w in weights}}
    table = {}
    for uid, kind, reads, out in ops:
        tensors[out] = {"shape": ROWS, "dtype": "float16"}
        args = [{"type": "tensor", "tensor_id": r} if isinstance(r, str) else {"type": "scalar", "value": r} for r in reads]
        kwargs = {"alpha": {"type": "scalar", "value": 1}} if kind == "add" else {}
        table[uid] = {"op_type": kind if "::" in kind else f"aten::{kind}", "output_tensor_ids": [out],
                      "input_tensor_ids": [r for r in reads if isinstance(r, str)],
                      "attributes": {"args": args, "kwargs": kwargs}}
    return {"component_name": "toy_kept_apart", "tensors": tensors, "ops": table, "execution_order": list(table),
            "input_tensor_ids": ["x"], "output_tensor_ids": [ops[-1][3]]}


class _Steps(SequenceSteps):
    """The passes' part of a compile, no tensor bound."""

    def __init__(self, dag, by_uid=None, by_type=None, fp32=(), narrow=()):
        self.dag, self._op_uid_interceptors, self._op_interceptors = dag, by_uid or {}, by_type or {}
        self._extract_const_fold_partition(dag["tensors"], dag["execution_order"])
        self._alias_repeated_ops(dag["tensors"], dag["execution_order"],
                                 types.SimpleNamespace(fp32_op_uids=frozenset(fp32), narrow_op_uids=frozenset(narrow)))


def _left(dag, **engine):
    return _Steps(dag, **engine).dag["execution_order"]


def _twins(kind="neg"):
    return _graph(("a", kind, ["x"], "ta"), ("b", kind, ["x"], "tb"), ("c", "mul", ["ta", "tb"], "z"))


def test_two_ops_recorded_alike_are_computed_once():
    dag = _twins()
    steps = _Steps(dag)
    assert dag["execution_order"] == ["a", "c"]
    assert dag["ops"]["c"]["input_tensor_ids"] == ["ta", "ta"]
    assert dag["_merged_ops"] == {"b": "a"} and steps.detach_rewire == {"tb": "ta"}


@pytest.mark.parametrize("engine", [
    {"by_uid": {"b": print}}, {"by_uid": {"a": print}}, {"by_type": {"aten::neg": print}}, {"fp32": ["b"]}, {"narrow": ["a"]}])
def test_an_op_the_engine_tells_apart_is_kept(engine):
    assert _left(_twins(), **engine) == ["a", "b", "c"]


def test_two_ops_under_the_same_pin_are_one():
    assert _left(_twins(), fp32=["a", "b"]) == ["a", "c"]


@pytest.mark.parametrize("kind", ["randn_like", "bernoulli", "scaled_dot_product_attention"])
def test_a_draw_and_an_attention_are_never_merged(kind):
    assert _left(_twins(kind)) == ["a", "b", "c"]


def test_a_tensor_named_by_a_bare_string_keeps_its_name():
    dag = _graph(("a", "neg", ["x"], "ta"), ("b", "neg", ["x"], "tb"), ("m", "custom::moe_fused", ["x"], "tm"),
                 ("c", "mul", ["ta", "tm"], "z"))
    dag["ops"]["m"]["attributes"]["topk_indices_tid"] = "tb"
    assert "b" in _left(dag)


def test_a_fused_op_reads_the_twin_when_it_reads_by_reference():
    """Two layers fused with their own copy of the RoPE tables' cos: the second reads the first one's."""
    dag = _graph(("a", "cos", ["x"], "ta"), ("r1", "custom::rope", ["x", "ta"], "t1"), ("b", "cos", ["x"], "tb"),
                 ("r2", "custom::rope", ["t1", "tb"], "z"))
    assert _left(dag) == ["a", "r1", "r2"]
    assert dag["ops"]["r2"]["input_tensor_ids"] == ["t1", "ta"]
    assert dag["ops"]["r2"]["attributes"]["args"][1]["tensor_id"] == "ta"


def test_a_view_only_the_merged_op_read_leaves_with_it():
    dag = _graph(("v1", "alias", ["x"], "tv1"), ("a", "neg", ["tv1"], "ta"), ("v2", "alias", ["x"], "tv2"),
                 ("b", "neg", ["tv2"], "tb"), ("c", "mul", ["ta", "tb"], "z"))
    for uid in ("v1", "v2"):
        dag["ops"][uid]["op_type"] = "aten::unsqueeze"      # a view that is no identity
    dag["tensors"]["tv1"]["shape"] = dag["tensors"]["tv2"]["shape"] = [1, *ROWS]
    assert _left(copy.deepcopy(dag)) == ["v1", "a", "c"]
    dag["ops"]["c"]["input_tensor_ids"].append("tv2")       # read by an op that stays
    dag["ops"]["c"]["attributes"]["args"].append({"type": "tensor", "tensor_id": "tv2"})
    assert _left(dag) == ["v1", "a", "v2", "c"]


def test_an_op_an_interceptor_answers_is_not_folded():
    def graph():
        return _graph(("f", "mul", ["w", 2.0], "tf"), ("c", "mul", ["x", "tf"], "z"))
    assert _left(graph()) == ["c"]
    assert _left(graph(), by_uid={"f": print}) == ["f", "c"]
    assert _left(graph(), by_type={"aten::mul": print}) == ["f", "c"]


def test_a_second_compile_of_the_graph_takes_the_same_ops_out():
    dag = _graph(("f", "mul", ["w", 2.0], "tf"), ("a", "neg", ["x"], "ta"), ("b", "neg", ["x"], "tb"),
                 ("c", "mul", ["ta", "tb"], "tc"), ("d", "add", ["tc", "tf"], "z"))
    first = list(_left(dag))
    assert first == ["a", "c", "d"] and _left(dag) == first
    assert dag["_merged_ops"] == {"b": "a"}
    assert const_fold.PLAN_KEY in SEQUENCE_KEYS and "_merged_ops" in SEQUENCE_KEYS


def test_a_calibration_reads_the_graph_as_recorded(monkeypatch):
    from neurobrix.core.dtype import calibration
    monkeypatch.setattr(calibration, "census_exists", lambda name: True)
    assert _left(_twins()) == ["a", "b", "c"]


def test_a_plan_s_pin_on_a_merged_op_goes_to_the_one_computed():
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    ex = object.__new__(GraphExecutor)
    ex._dag, ex._plan_fp32_pins, ex._dtype_engine = {"_merged_ops": {"b": "a", "c": "b"}}, frozenset(), None
    ex.pin_fp32_ops(["c", "d"])
    assert ex._plan_fp32_pins == {"a", "d"}


# what Prism counts

def _peak(branch, dag):
    profiler = importlib.import_module(f"neurobrix.{branch}.prism.profiler").ActivationProfiler(dag)
    before = copy.deepcopy(dag)
    peak = profiler.estimate_peak_memory(None, dtype_bytes=2, mode="triton" if branch == "triton" else "compiled",
                                         handed_inputs=True).peak_bytes / MB
    assert dag == before                        # a plan reads the graph, it compiles nothing
    return peak


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_repeated_value_lives_in_its_twin_to_the_last_reader_of_both(branch):
    def graph(last):
        middle = [("m1", "gelu", ["ta"], "t1"), ("m2", "tanh", ["t1"], "t2"), ("m3", "gelu", ["t2"], "t3")]
        again = [("b", "neg", ["x"], "tb")] if last == "tb" else []
        return _graph(("a", "neg", ["x"], "ta"), *middle, *again, ("c", "mul", ["t3", last], "z"))
    assert _peak(branch, graph("tb")) == _peak(branch, graph("ta")) == 12


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_folded_constant_is_held_through_the_run_and_its_steps_are_not(branch):
    plain = _graph(("a", "mul", ["x", "w"], "ta"), ("b", "gelu", ["ta"], "z"))
    folded = _graph(("f", "mul", ["w", 2.0], "tf"), ("g", "add", ["tf", "w"], "tg"),
                    ("a", "mul", ["x", "tg"], "ta"), ("b", "gelu", ["ta"], "z"))
    assert _peak(branch, folded) == _peak(branch, plain) + 4
