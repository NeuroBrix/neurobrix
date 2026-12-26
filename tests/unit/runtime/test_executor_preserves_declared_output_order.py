"""Unit tests: executor preserves declared order of dag["output_tensor_ids"].

Covers:
1. TritonSequence and CompiledSequence preserve exact dag["output_tensor_ids"]
   order even when dag["tensors"] lists an early secondary output before the
   primary output (e.g. chatterbox/s3gen_tokenizer, s3gen_flow_encoder,
   canary-qwen-2.5b/perception, s1-mini/model).
2. A declared output produced by an op in ops_meta but absent from dag["tensors"]
   is registered in _output_ids / _output_tensor_ids at its declared position,
   protected from liveness GC, and returned by gather_outputs().
3. GraphExecutor._run_triton / _run_triton_compiled with protect_tensor_id(mid_tid)
   (including when a declared output passes through an eliminated aten::detach)
   returns only declared outputs in declared order without leaking mid_tid,
   while tensors_of_last_run([mid_tid]) reads the protected tensor from the arena.
"""
from __future__ import annotations

import copy
import numpy as np
import pytest


def _t(tid: str) -> dict:
    return {"type": "tensor", "tensor_id": tid}


def _spec(shape, dtype="float32", **extra) -> dict:
    return {"shape": list(shape), "dtype": dtype, **extra}


def _reversed_order_dag(*, with_detach: bool = False) -> dict:
    """Two-output DAG where secondary output_1 is produced first and appears first in tensors."""
    tensors = {
        "input::x": _spec((1, 4), is_input=True, input_name="x"),
        "input::l": _spec((1,), is_input=True, input_name="l"),
        "early_out": _spec((1,), is_output=True, output_name="output_1"),
        "mid_tid": _spec((1, 4)),
    }
    ops = {
        "op::0": {
            "op_type": "aten::add",
            "attributes": {"args": [_t("input::l"), {"type": "scalar", "value": 1.0}], "kwargs": {"alpha": {"type": "scalar", "value": 1}}},
            "input_tensor_ids": ["input::l"],
            "output_tensor_ids": ["early_out"],
        },
        "op::1": {
            "op_type": "aten::mul",
            "attributes": {"args": [_t("input::x"), {"type": "scalar", "value": 2.0}], "kwargs": {}},
            "input_tensor_ids": ["input::x"],
            "output_tensor_ids": ["mid_tid"],
        },
    }
    exec_order = ["op::0", "op::1"]

    if with_detach:
        tensors["last_src"] = _spec((1, 4))
        tensors["last_detach_out"] = _spec((1, 4), is_output=True, output_name="output")
        ops["op::2"] = {
            "op_type": "aten::add",
            "attributes": {"args": [_t("mid_tid"), {"type": "scalar", "value": 3.0}], "kwargs": {"alpha": {"type": "scalar", "value": 1}}},
            "input_tensor_ids": ["mid_tid"],
            "output_tensor_ids": ["last_src"],
        }
        ops["op::3"] = {
            "op_type": "aten::detach",
            "attributes": {"args": [_t("last_src")], "kwargs": {}},
            "input_tensor_ids": ["last_src"],
            "output_tensor_ids": ["last_detach_out"],
        }
        exec_order.extend(["op::2", "op::3"])
        declared = ["last_detach_out", "early_out"]
    else:
        tensors["last_out"] = _spec((1, 4), is_output=True, output_name="output")
        ops["op::2"] = {
            "op_type": "aten::add",
            "attributes": {"args": [_t("mid_tid"), {"type": "scalar", "value": 3.0}], "kwargs": {"alpha": {"type": "scalar", "value": 1}}},
            "input_tensor_ids": ["mid_tid"],
            "output_tensor_ids": ["last_out"],
        }
        exec_order.append("op::2")
        declared = ["last_out", "early_out"]

    return {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": "toy_multi_out",
        "torch_dtype": "float32",
        "input_tensor_ids": ["input::x", "input::l"],
        "output_tensor_ids": declared,
        "tensors": tensors,
        "ops": ops,
        "execution_order": exec_order,
    }


def _missing_from_tensors_dag() -> dict:
    """DAG where declared output 0 is produced by an op but absent from dag[tensors]."""
    return {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": "toy_reassembled_out",
        "torch_dtype": "float32",
        "input_tensor_ids": ["input::x", "input::l"],
        "output_tensor_ids": ["reassembled_out", "early_out"],
        "tensors": {
            "input::x": _spec((1, 4), is_input=True, input_name="x"),
            "input::l": _spec((1,), is_input=True, input_name="l"),
            "early_out": _spec((1,), is_output=True, output_name="output_1"),
        },
        "ops": {
            "op::0": {
                "op_type": "aten::add",
                "attributes": {"args": [_t("input::l"), {"type": "scalar", "value": 1.0}], "kwargs": {"alpha": {"type": "scalar", "value": 1}}},
                "input_tensor_ids": ["input::l"],
                "output_tensor_ids": ["early_out"],
            },
            "op::1": {
                "op_type": "aten::mul",
                "attributes": {"args": [_t("input::x"), {"type": "scalar", "value": 4.0}], "kwargs": {}},
                "input_tensor_ids": ["input::x"],
                "output_tensor_ids": ["reassembled_out"],
            },
        },
        "execution_order": ["op::0", "op::1"],
    }


def _host_add(a, b, alpha=1):
    if hasattr(a, "numpy"):
        from nbxtensor import Tensor
        return Tensor.from_numpy((a.numpy() + float(b)).astype(np.float32), device="cpu")
    return a + b


def _host_mul(a, b):
    if hasattr(a, "numpy"):
        from nbxtensor import Tensor
        return Tensor.from_numpy((a.numpy() * float(b)).astype(np.float32), device="cpu")
    return a * b


@pytest.fixture
def _triton_cpu_env(monkeypatch):
    import types
    from nbxtensor.dtype import set_compute
    from neurobrix import branch_door
    from neurobrix.triton.core.runtime import graph_executor_triton as _get_mod
    from tests.unit._compute_kept import keep_compute

    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    keep_compute(monkeypatch)
    monkeypatch.setattr(_get_mod._nbx_device, "select", lambda _idx: None)
    monkeypatch.setattr(_get_mod._nbx_device, "select_for_launch", lambda _idx: None)
    fake_profile = types.SimpleNamespace(
        devices=[types.SimpleNamespace(brand="nvidia", vendor="nvidia", architecture="volta", index=0)]
    )
    set_compute(hardware_profile=fake_profile, native_bf16=False)


def test_triton_sequence_preserves_declared_output_order(_triton_cpu_env):
    from neurobrix.triton.sequence import TritonSequence

    dag = _reversed_order_dag(with_detach=False)
    seq = TritonSequence(dag, device_idx=0, stores_fp64=False)
    seq.register_op_interceptor("aten::add", _host_add)
    seq.register_op_interceptor("aten::mul", _host_mul)
    seq.compile()

    assert seq._output_ids == ["last_out", "early_out"]

    from nbxtensor import Tensor
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    l = np.array([249.0], dtype=np.float32)
    seq.bind_inputs({
        "input::x": Tensor.from_numpy(x, device="cpu"),
        "input::l": Tensor.from_numpy(l, device="cpu"),
    })
    seq.run(skip_kills=False)

    outputs = seq.gather_outputs()
    assert list(outputs.keys()) == ["last_out", "early_out"]
    np.testing.assert_allclose(outputs["last_out"].numpy(), x * 2.0 + 3.0)
    np.testing.assert_allclose(outputs["early_out"].numpy(), l + 1.0)
    # Unprotected intermediate must still be freed by liveness GC.
    assert seq._arena[seq._tid_to_slot["mid_tid"]] is None


def test_compiled_sequence_preserves_declared_output_order():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence

    dag = _reversed_order_dag(with_detach=False)
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()

    assert seq._output_tensor_ids == ["last_out", "early_out"]

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    l = torch.tensor([249.0], dtype=torch.float32)
    seq.bind_inputs({"input::x": x, "input::l": l})
    seq.run()

    outputs = seq.gather_outputs()
    assert list(outputs.keys()) == ["last_out", "early_out"]
    torch.testing.assert_close(outputs["last_out"], x * 2.0 + 3.0)
    torch.testing.assert_close(outputs["early_out"], l + 1.0)


def test_triton_sequence_retains_declared_output_absent_from_tensors(_triton_cpu_env):
    from neurobrix.triton.sequence import TritonSequence

    dag = _missing_from_tensors_dag()
    seq = TritonSequence(dag, device_idx=0, stores_fp64=False)
    seq.register_op_interceptor("aten::add", _host_add)
    seq.register_op_interceptor("aten::mul", _host_mul)
    seq.compile()

    assert seq._output_ids == ["reassembled_out", "early_out"]
    out_slot = seq._tid_to_slot["reassembled_out"]
    for op in seq._ops:
        assert out_slot not in op.kill_slots

    from nbxtensor import Tensor
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    l = np.array([10.0], dtype=np.float32)
    seq.bind_inputs({
        "input::x": Tensor.from_numpy(x, device="cpu"),
        "input::l": Tensor.from_numpy(l, device="cpu"),
    })
    seq.run(skip_kills=False)

    outputs = seq.gather_outputs()
    assert list(outputs.keys()) == ["reassembled_out", "early_out"]
    np.testing.assert_allclose(outputs["reassembled_out"].numpy(), x * 4.0)
    np.testing.assert_allclose(outputs["early_out"].numpy(), l + 1.0)


def test_compiled_sequence_retains_declared_output_absent_from_tensors():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence

    dag = _missing_from_tensors_dag()
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()

    assert seq._output_tensor_ids == ["reassembled_out", "early_out"]

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    l = torch.tensor([10.0], dtype=torch.float32)
    seq.bind_inputs({"input::x": x, "input::l": l})
    seq.run()

    outputs = seq.gather_outputs()
    assert list(outputs.keys()) == ["reassembled_out", "early_out"]
    torch.testing.assert_close(outputs["reassembled_out"], x * 4.0)
    torch.testing.assert_close(outputs["early_out"], l + 1.0)


@pytest.mark.parametrize("with_detach", [False, True])
def test_run_triton_compiled_isolates_persistent_tids_and_preserves_declared_order(
    _triton_cpu_env, with_detach
):
    from nbxtensor import Tensor
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    dag = _reversed_order_dag(with_detach=with_detach)
    ex = GraphExecutor(
        family="tts",
        vendor="nvidia",
        arch="volta",
        device="cpu",
        dtype="float32",
        mode="triton",
    )
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._weights = {}
    ex._component_name = "toy_multi_out"
    ex.protect_tensor_id("mid_tid")
    ex.register_triton_interceptors({
        "aten::add": _host_add,
        "aten::mul": _host_mul,
    })

    x_np = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    l_np = np.array([249.0], dtype=np.float32)
    out = ex._run_triton({
        "x": Tensor.from_numpy(x_np, device="cpu"),
        "l": Tensor.from_numpy(l_np, device="cpu"),
    })

    assert list(out.keys()) == ["output", "output_1"]
    assert "mid_tid" not in out
    np.testing.assert_allclose(out["output"].numpy(), x_np * 2.0 + 3.0)
    np.testing.assert_allclose(out["output_1"].numpy(), l_np + 1.0)

    # Persistent tensor must stay protected in the arena and readable via tensors_of_last_run.
    assert "mid_tid" in ex._triton_seq._output_ids
    persisted = ex.tensors_of_last_run(["mid_tid"])
    assert list(persisted.keys()) == ["mid_tid"]
    np.testing.assert_allclose(persisted["mid_tid"].numpy(), x_np * 2.0)


def test_output_order_deduplicates_and_appends_extra_is_output():
    from neurobrix.triton.sequence import TritonSequence

    dag = _reversed_order_dag(with_detach=False)
    dag["tensors"]["mid_tid"]["is_output"] = True
    dag["output_tensor_ids"] = ["last_out", "early_out", "last_out"]

    seq = TritonSequence(dag, device_idx=0, stores_fp64=False)
    seq.register_op_interceptor("aten::add", _host_add)
    seq.register_op_interceptor("aten::mul", _host_mul)
    seq.compile()

    assert seq._output_ids == ["last_out", "early_out", "mid_tid"]


@pytest.mark.parametrize("how", ["pin_fp32_ops", "unload_weights"])
def test_run_triton_compiled_preserves_detach_rewired_outputs_across_recompilation(
    _triton_cpu_env, monkeypatch, how
):
    from nbxtensor import Tensor
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.triton.core.runtime import graph_executor_triton as g

    monkeypatch.setattr(g._nbx_memory, "release_store", lambda *a, **k: None)

    dag = _reversed_order_dag(with_detach=True)
    ex = GraphExecutor(
        family="tts",
        vendor="nvidia",
        arch="volta",
        device="cpu",
        dtype="float32",
        mode="triton",
    )
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._weights = {}
    ex._component_name = "toy_multi_out"
    ex.protect_tensor_id("mid_tid")
    ex.register_triton_interceptors({"aten::add": _host_add, "aten::mul": _host_mul})

    x_np = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    l_np = np.array([249.0], dtype=np.float32)

    def _inputs():
        return {
            "x": Tensor.from_numpy(x_np, device="cpu"),
            "l": Tensor.from_numpy(l_np, device="cpu"),
        }

    first = ex._run_triton(_inputs())
    assert list(first.keys()) == ["output", "output_1"]

    if how == "pin_fp32_ops":
        ex.pin_fp32_ops(["op::1"])
    else:
        ex.unload_weights()
        ex._weights = {}
    assert ex._triton_seq is None

    second = ex._run_triton(_inputs())
    assert list(second.keys()) == ["output", "output_1"]
    np.testing.assert_allclose(second["output"].numpy(), x_np * 2.0 + 3.0)
    np.testing.assert_allclose(second["output_1"].numpy(), l_np + 1.0)
    persisted = ex.tensors_of_last_run(["mid_tid"])
    assert list(persisted.keys()) == ["mid_tid"]
    np.testing.assert_allclose(persisted["mid_tid"].numpy(), x_np * 2.0)


def test_run_triton_compiled_persistent_tid_on_detach_output_readable_across_recompilation(
    _triton_cpu_env,
):
    from nbxtensor import Tensor
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    dag = _reversed_order_dag(with_detach=True)
    dag["output_tensor_ids"] = ["early_out"]
    dag["tensors"]["last_detach_out"].pop("is_output")

    ex = GraphExecutor(
        family="tts",
        vendor="nvidia",
        arch="volta",
        device="cpu",
        dtype="float32",
        mode="triton",
    )
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._weights = {}
    ex._component_name = "toy_multi_out"
    ex.protect_tensor_id("last_detach_out")
    ex.register_triton_interceptors({"aten::add": _host_add, "aten::mul": _host_mul})

    x_np = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    l_np = np.array([249.0], dtype=np.float32)

    def _inputs():
        return {
            "x": Tensor.from_numpy(x_np, device="cpu"),
            "l": Tensor.from_numpy(l_np, device="cpu"),
        }

    for _pass in range(2):
        out = ex._run_triton(_inputs())
        assert list(out.keys()) == ["output_1"]
        persisted = ex.tensors_of_last_run(["last_detach_out"])
        assert list(persisted.keys()) == ["last_detach_out"]
        np.testing.assert_allclose(persisted["last_detach_out"].numpy(), x_np * 2.0 + 3.0)
        ex._triton_seq = None
        ex._triton_declared_output_ids = None


def test_compiled_sequence_transfers_output_name_across_detach():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence

    dag = _reversed_order_dag(with_detach=True)
    assert "output_name" not in dag["tensors"]["last_src"]
    assert dag["tensors"]["last_detach_out"]["output_name"] == "output"

    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()

    assert dag["output_tensor_ids"] == ["last_src", "early_out"]
    assert dag["tensors"]["last_src"]["output_name"] == "output"


def test_run_triton_compiled_without_declared_output_tensor_ids_filters_persistent_extras(
    _triton_cpu_env,
):
    """QA #4025-3: on a graph with NO declared output_tensor_ids, a protected extra tid must stay
    out of _run_triton()'s returned outputs while remaining readable via tensors_of_last_run."""
    from nbxtensor import Tensor
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    dag = _reversed_order_dag(with_detach=False)
    dag.pop("output_tensor_ids", None)

    ex = GraphExecutor(
        family="tts",
        vendor="nvidia",
        arch="volta",
        device="cpu",
        dtype="float32",
        mode="triton",
    )
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._weights = {}
    ex._component_name = "toy_no_declared_outputs"
    ex.protect_tensor_id("mid_tid")
    ex.register_triton_interceptors({"aten::add": _host_add, "aten::mul": _host_mul})

    x_np = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    l_np = np.array([249.0], dtype=np.float32)
    out = ex._run_triton({
        "x": Tensor.from_numpy(x_np, device="cpu"),
        "l": Tensor.from_numpy(l_np, device="cpu"),
    })
    assert "mid_tid" not in out
    persisted = ex.tensors_of_last_run(["mid_tid"])
    assert list(persisted.keys()) == ["mid_tid"]
    np.testing.assert_allclose(persisted["mid_tid"].numpy(), x_np * 2.0)


def test_run_triton_compiled_protect_detach_output_after_first_compile_visible_next_run(
    _triton_cpu_env, monkeypatch,
):
    """QA #4025-2: protecting a detach output AFTER the 1st Triton compile must apply known
    _triton_detach_rewire before building extras so the very next run exposes it."""
    from nbxtensor import Tensor
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.triton.core.runtime import graph_executor_triton as g
    monkeypatch.setattr(g._nbx_memory, "release_store", lambda *a, **k: None)

    dag = _reversed_order_dag(with_detach=True)
    dag["output_tensor_ids"] = ["early_out"]
    dag["tensors"]["last_detach_out"].pop("is_output")

    ex = GraphExecutor(
        family="tts",
        vendor="nvidia",
        arch="volta",
        device="cpu",
        dtype="float32",
        mode="triton",
    )
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._weights = {}
    ex._component_name = "toy_late_protect"
    ex.register_triton_interceptors({"aten::add": _host_add, "aten::mul": _host_mul})

    x_np = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    l_np = np.array([249.0], dtype=np.float32)

    def _inputs():
        return {
            "x": Tensor.from_numpy(x_np, device="cpu"),
            "l": Tensor.from_numpy(l_np, device="cpu"),
        }

    first = ex._run_triton(_inputs())
    assert list(first.keys()) == ["output_1"]
    assert ex._triton_detach_rewire.get("last_detach_out") == "last_src"

    # Protect AFTER the 1st compile: the very next run must expose it!
    ex.protect_tensor_id("last_detach_out")
    second = ex._run_triton(_inputs())
    assert list(second.keys()) == ["output_1"]
    persisted = ex.tensors_of_last_run(["last_detach_out"])
    assert list(persisted.keys()) == ["last_detach_out"]
    np.testing.assert_allclose(persisted["last_detach_out"].numpy(), x_np * 2.0 + 3.0)


def test_run_pytorch_compiled_persistent_detach_output_readable_across_recompilation():
    """QA #4025-1: CompiledSequence._eliminate_detach_ops records detach_rewire so a protected
    detach output is readable via tensors_of_last_run on 1st run, after late protect, and across
    recompilations."""
    torch = pytest.importorskip("torch")
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    dag = _reversed_order_dag(with_detach=True)
    dag["output_tensor_ids"] = ["early_out"]
    dag["tensors"]["last_detach_out"].pop("is_output")

    ex = GraphExecutor(
        family="tts",
        vendor="nvidia",
        arch="volta",
        device="cpu",
        dtype="float32",
        mode="compiled",
    )
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._weights = {}
    ex._component_name = "toy_pt_detach"
    ex.protect_tensor_id("last_detach_out")

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    l = torch.tensor([249.0], dtype=torch.float32)

    for _pass in range(2):
        out = ex.run({"x": x, "l": l})
        assert list(out.keys()) == ["output_1"]
        persisted = ex.tensors_of_last_run(["last_detach_out"])
        assert list(persisted.keys()) == ["last_detach_out"]
        torch.testing.assert_close(persisted["last_detach_out"], x * 2.0 + 3.0)
        ex._compiled_seq = None
        ex._interceptors_dirty = True
