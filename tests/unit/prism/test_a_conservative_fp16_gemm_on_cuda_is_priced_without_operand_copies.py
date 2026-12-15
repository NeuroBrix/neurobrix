"""Prism prices the conservative fp16 GEMM as `DtypeEngine._make_fp32_wrapper` runs it.

Outside an fp16-safe contract an fp16 `mm`, `addmm` or `bmm` on a CUDA device reads its half operands through the
op's `.dtype` overload (fp32 accumulate and store): no operand copy, so `ExecutedWidths.casts` names none. Elsewhere
(a host device, an fp32 operand, an addend at another half dtype, a GEMM with no such overload) the half operands are
upcast in their own layout and nothing is made contiguous: the casts are priced, the op is in
`ExecutedWidths.casts_keep_layout` and the captured step's reserve prices no dense copy after them. A pinned op, a
build island and a non-GEMM op keep the fp32 wrapper's contiguous copies. The engine side is read on fake CUDA tensors
(no card, no CUDA dispatch: it passes on a torch built without CUDA).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.pytorch.prism import runtime_widths as R
from neurobrix.pytorch.prism.sequence_graph_reserve import _op_events

UID = "op::0"


def _dag(op_type, dtypes, shapes=None):
    ins = [f"input::x{i}" for i in range(len(dtypes))]
    shapes = shapes or [[4, 4]] * len(dtypes)
    T = {t: {"shape": s, "dtype": d, "is_input": True, "seam_alias_of": "test"} for t, d, s in zip(ins, dtypes, shapes)}
    T["out"] = {"shape": [4, 4], "dtype": "float16"}
    op = {"op_uid": UID, "op_type": op_type, "input_tensor_ids": ins, "output_tensor_ids": ["out"],
          "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins]}}
    return {"tensors": T, "ops": {UID: op}, "execution_order": [UID], "input_tensor_ids": ins,
            "output_tensor_ids": ["out"], "torch_dtype": "float16"}


def _widths(op_type, dtypes, cuda, contract=None, shapes=None):
    return R.runtime_widths(_dag(op_type, dtypes, shapes), "float16", "compiled", has_native_bf16=False,
                            attention_operands="narrowest", stores_fp64=False, cuda_devices=cuda,
                            contract=contract or R.conservative_contract("test: no contract"))


GEMMS = [("aten::mm", ["float16", "float16"]), ("aten::addmm", ["float16", "float16", "float16"]),
         ("aten::addmm", ["float32", "float16", "float16"]), ("aten::bmm", ["float16", "float16"])]


@pytest.mark.parametrize("op_type,dtypes", GEMMS, ids=[f"{o}:{'/'.join(d)}" for o, d in GEMMS])
def test_a_half_gemm_on_cuda_reads_its_operands_as_they_are(op_type, dtypes):
    w = _widths(op_type, dtypes, cuda=True)
    assert w.casts.get(UID) is None and w.layout.get(UID) is None
    assert w.dtypes["out"] == "float32"


@pytest.mark.parametrize("op_type,dtypes", GEMMS, ids=[f"{o}:{'/'.join(d)}" for o, d in GEMMS])
def test_on_the_host_the_half_operands_are_upcast_in_their_layout(op_type, dtypes):
    w = _widths(op_type, dtypes, cuda=False)
    assert [width for _t, width in w.casts[UID]] == [4] * sum(d == "float16" for d in dtypes)
    assert UID in w.casts_keep_layout and w.layout.get(UID) is None
    assert w.dtypes["out"] == "float32"


@pytest.mark.parametrize("op_type,dtypes", [
    ("aten::mm", ["float32", "float16"]),                       # an fp32 operand: the overload does not take it
    ("aten::addmm", ["bfloat16", "float16", "float16"]),        # an addend at another half dtype
    ("aten::matmul", ["float16", "float16"]),                   # no `.dtype` overload
    ("aten::linear", ["float16", "float16", "float16"]),
])
def test_on_cuda_a_gemm_the_overload_does_not_take_upcasts_and_makes_nothing_contiguous(op_type, dtypes):
    w = _widths(op_type, dtypes, cuda=True)
    assert [width for _t, width in w.casts[UID]] == [4] * sum(d != "float32" for d in dtypes)
    assert UID in w.casts_keep_layout and w.layout.get(UID) is None


@pytest.mark.parametrize("cuda", [True, False])
def test_a_pinned_gemm_and_a_non_gemm_op_keep_the_contiguous_fp32_copies(cuda):
    pinned = R.PrecisionContract(False, frozenset({UID}), frozenset(), "test: pinned")
    w = _widths("aten::mm", ["float32", "float16"], cuda, contract=pinned)
    assert [width for _t, width in w.casts[UID]] == [4]
    assert UID not in w.casts_keep_layout and w.layout[UID] == ["input::x0"]
    w = _widths("aten::div", ["float16", "float16"], cuda)
    assert [width for _t, width in w.casts[UID]] == [4, 4] and UID not in w.casts_keep_layout


def test_a_calibrated_gemm_is_untouched():
    w = _widths("aten::mm", ["float16", "float16"], cuda=True,
                contract=R.PrecisionContract(True, frozenset(), frozenset(), "test: safe"))
    assert w.casts.get(UID) is None and w.dtypes["out"] == "float16"


def test_the_reserve_prices_no_dense_copy_after_a_cast_that_keeps_its_layout():
    # a transposed fp16 weight read by mm on the host: one fp32 copy in its layout, never a contiguous one after it
    w = _widths("aten::mm", ["float16", "float16"], cuda=False)
    op = _dag("aten::mm", ["float16", "float16"])["ops"][UID]
    events = _op_events(UID, op, w.casts, {"input::x1": "permuted"}, lambda t: 16, w, {"out": "out"})
    assert [e[1][0] for e in events if e[0] == "alloc" and isinstance(e[1], tuple)] == ["copy", "copy"]
    # the fp32 wrapper's own path (a pinned op) still copies the permuted operand contiguous
    pinned = R.PrecisionContract(False, frozenset({UID}), frozenset(), "test: pinned")
    w = _widths("aten::mm", ["float16", "float16"], cuda=False, contract=pinned)
    events = _op_events(UID, op, w.casts, {"input::x1": "permuted"}, lambda t: 16, w, {"out": "out"})
    assert [e[1][0] for e in events if e[0] == "alloc" and isinstance(e[1], tuple)] == ["copy", "copy", "dense"]


# ---- the engine's side: the same cases on fake CUDA tensors ---------------------------------------------------------

def _engine_copies(op_type, dtypes):
    """How many operand copies the compiled engine's conservative wrapper makes, and of which width, on fake CUDA
    tensors (an `aten._to_copy` is an upcast, an `aten.clone` a contiguous copy)."""
    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine

    class Calls(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(func)
            return func(*args, **(kwargs or {}))

    name = op_type.split("::")[-1]
    fn = DtypeEngine(torch.float16, graph_dtype=torch.float16).compile_op(op_type, getattr(torch.ops.aten, name), {})
    shapes = {"mm": [(4, 4), (4, 4)], "bmm": [(2, 4, 4), (2, 4, 4)], "addmm": [(4,), (4, 4), (4, 4)]}[name]
    with FakeTensorMode():
        args = [torch.empty(*s, dtype=getattr(torch, d), device="cuda") for s, d in zip(shapes, dtypes)]
        with Calls() as calls:
            fn(*args)
    aten = torch.ops.aten
    return calls.ops.count(aten._to_copy.default), calls.ops.count(aten.clone.default)


@pytest.mark.parametrize("op_type,dtypes", GEMMS + [("aten::mm", ["float32", "float16"]),
                                                    ("aten::addmm", ["bfloat16", "float16", "float16"])])
def test_prism_on_cuda_prices_the_copies_the_engine_makes(op_type, dtypes):
    shapes = {"aten::bmm": [[2, 4, 4], [2, 4, 4]], "aten::addmm": [[4], [4, 4], [4, 4]]}.get(op_type)
    w = _widths(op_type, dtypes, cuda=True, shapes=shapes)
    upcasts, dense = _engine_copies(op_type, dtypes)
    assert len(w.casts.get(UID, [])) == upcasts and dense == 0


def test_the_overload_gemms_are_the_installed_torch_s():
    torch = pytest.importorskip("torch")
    assert R.ATEN_FP32_OUT_OVERLOAD_GEMMS == frozenset(
        n for n in R.ATEN_FP16_GEMM_OPS if "dtype" in getattr(torch.ops.aten, n).overloads())


def test_the_plan_reads_cuda_from_every_device_of_its_profile():
    def profile(*brands):
        return SimpleNamespace(devices=[SimpleNamespace(brand=b) for b in brands])
    assert R.profile_runs_cuda(profile("nvidia")) and R.profile_runs_cuda(profile("nvidia", "amd"))
    assert not R.profile_runs_cuda(profile("apple")) and not R.profile_runs_cuda(profile("nvidia", "intel"))
    assert not R.profile_runs_cuda(profile()) and not R.profile_runs_cuda(None)
    from neurobrix.pytorch.prism.structure import DeviceBrand
    assert R.profile_runs_cuda(profile(DeviceBrand.NVIDIA)) and not R.profile_runs_cuda(profile(DeviceBrand.APPLE))


class _Profiler:
    def build_symbol_map(self, input_config, placement_floor=False):
        return {}

    def _resolve_shape(self, tensor, symbol_map):
        return tuple(tensor["shape"])


def test_the_solver_prices_the_overload_on_a_cuda_profile_and_the_copies_on_the_host():
    from neurobrix.pytorch.prism.loader import load_profile
    from neurobrix.pytorch.prism.solver import PrismSolver
    solver = PrismSolver()
    solver._mode = "compiled"
    comp = SimpleNamespace(name="c", graph=_dag("aten::mm", ["float16", "float16"]))
    container = SimpleNamespace(cache_path=None)
    on_card = solver._activation_widths(comp, container, _Profiler(), None, "float16", load_profile("v100-16g"))
    on_host = solver._activation_widths(comp, container, _Profiler(), None, "float16", load_profile("cpu-only-x86"))
    assert on_card.casts.get(UID) is None
    assert [width for _t, width in on_host.casts[UID]] == [4, 4]
