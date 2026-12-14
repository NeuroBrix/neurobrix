"""The PyTorch branch runs a fused op through Inductor (`torch.compile`) only where the device's vendor file lists it
in `precision.compiled_inductor_fusions` - each listed op measured there bit-equal to its eager chain and faster, the
branch being the referee the Triton kernels are held to (`pytorch/kernels/ops/fusion_store_torch.inductor_fusions`).

Injections, each RED:
  * every fused op compiled whatever the profile says -> test_an_unlisted_op_runs_its_eager_chain;
  * a profile without the key read as "none"          -> test_a_profile_without_the_key_is_refused_by_name;
  * an unknown name accepted                          -> test_a_profile_naming_no_fused_op_is_refused;
  * GeGLU's two approximations under one name         -> test_geglu_s_two_approximations_are_listed_apart.
"""
from __future__ import annotations

import pytest
import torch

import neurobrix.core.config.loader as loader
from neurobrix.pytorch.kernels.ops import fusion_store_torch as fs


def test_the_m4_pro_lists_no_op_until_a_model_runs_faster_with_it():
    """Bit-equal and faster as ops is not enough: compiled SwiGLU decoded TinyLlama 4 % slower on the M4 Pro."""
    assert fs.inductor_fusions(("apple", "apple_m4_pro")) == frozenset()


@pytest.fixture
def m4_pro_lists_swiglu(monkeypatch):
    """A stand-in listing on the M4 Pro's CHIP file alone (its family file `apple_silicon` keeps none): what the
    wiring tests read is which file the resolver reads, not what the shipped file lists today."""
    real = loader.get_vendor_config

    def get(vendor, arch, *a, **k):
        cfg = real(vendor, arch, *a, **k)
        if (vendor, arch) == ("apple", "apple_m4_pro"):
            cfg = {**cfg, "precision": {**cfg["precision"], "compiled_inductor_fusions": ["swiglu"]}}
        return cfg
    monkeypatch.setattr(loader, "get_vendor_config", get)


@pytest.mark.parametrize("hardware", [None, ("cpu", "arm64"), ("nvidia", "volta")])
def test_no_profile_the_host_or_an_unmeasured_device_compiles_nothing(hardware):
    assert fs.inductor_fusions(hardware) == frozenset()


def test_a_profile_without_the_key_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(loader, "get_vendor_config", lambda *a, **k: {"precision": {"supports_fp16": True}})
    with pytest.raises(RuntimeError, match="declares no precision.compiled_inductor_fusions"):
        fs.inductor_fusions(("nvidia", "volta"))


def test_a_profile_naming_no_fused_op_is_refused(monkeypatch):
    monkeypatch.setattr(loader, "get_vendor_config",
                        lambda *a, **k: {"precision": {"compiled_inductor_fusions": ["swiglu", "softmax"]}})
    with pytest.raises(RuntimeError, match=r"names \['softmax'\], not fused ops"):
        fs.inductor_fusions(("nvidia", "volta"))


def test_a_listed_op_is_compiled_once_and_shared():
    a = fs.resolve_fused_op("custom::swiglu", {}, frozenset({"swiglu"}))
    b = fs.resolve_fused_op("swiglu", {}, frozenset({"swiglu"}))
    assert a is b is fs._COMPILED["swiglu"] and a is not fs.fused_swiglu


def test_an_unlisted_op_runs_its_eager_chain():
    assert fs.resolve_fused_op("custom::swiglu", {}, frozenset()) is fs.fused_swiglu
    assert fs.resolve_fused_op("custom::adaln_modulate", {}, frozenset({"swiglu"})) is fs.fused_adaln_modulate


def test_geglu_s_two_approximations_are_listed_apart():
    erf = fs.resolve_fused_op("custom::geglu", {"approximate": "none"}, frozenset({"geglu"}))
    tanh = fs.resolve_fused_op("custom::geglu", {"approximate": "tanh"}, frozenset({"geglu"}))
    assert erf is fs._COMPILED["geglu"] and tanh is fs.INDUCTOR_FUSABLE["geglu_tanh"]
    with pytest.raises(ValueError, match="Unsupported GeGLU approximation"):
        fs.resolve_fused_op("custom::geglu", {"approximate": "fast"}, frozenset())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="the M4 Pro's listing is proved on its own device")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_swiglu_and_geglu_are_bit_equal_compiled_on_mps(dtype):
    """The measurement a listing rests on, re-proved: each candidate op compiled gives its eager chain's bits, at three
    extents of one dynamic graph."""
    for name in ("geglu", "swiglu"):
        compiled = fs.resolve_fused_op(name, {}, frozenset({name}))
        for rows in (3, 64, 257):
            g = torch.randn(rows, 512, device="mps", dtype=dtype)
            u = torch.randn_like(g)
            assert torch.equal(compiled(g, u), fs.INDUCTOR_FUSABLE[name](g, u)), (name, dtype, rows)


@pytest.mark.parametrize("hardware,profile,compiled", [(("apple", "apple_silicon"), "apple_m4_pro", True),
                                                      (("nvidia", "volta"), "volta", False)])
def test_the_compiled_op_resolver_hands_the_op_its_device_lists(m4_pro_lists_swiglu, hardware, profile, compiled):
    """The one call site (`CompiledOpResolver`) reads its CHIP's listing, built as the runtime builds it: `hardware` the
    (vendor, architecture) of Prism's allocation, `vendor_profile` the chip's profile. A fused op the profile lists
    resolves to the compiled callable, one it does not to the eager chain. Injections: the resolver reading the
    architecture's file (apple_silicon lists none), or passing no listing -> RED."""
    from neurobrix import branch_door
    from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver
    branch_door.choose("compiled")          # a run chooses its branch first (the conftest unchooses it after)
    r = CompiledOpResolver(torch.device("meta"), torch.float16, hardware=hardware, vendor_profile=profile)
    got = r._resolve_op_func("custom::swiglu", {})
    assert (got is fs._COMPILED.get("swiglu")) is compiled and (got is fs.fused_swiglu) is not compiled


def test_an_accelerator_with_no_vendor_profile_is_refused_by_name():
    """An accelerator whose plan resolved no chip profile (a plan saved before the field) is refused, never read as
    "compiles nothing"; the host needs none. Injection: an empty profile read as no listing -> RED."""
    with pytest.raises(RuntimeError, match="names no vendor profile"):
        fs.inductor_fusions(("apple", ""))
    assert fs.inductor_fusions(("cpu", "")) == frozenset()


class _Built(Exception):
    """Stops the factory once its executor is built: what the test reads is what the factory handed it."""


@pytest.mark.parametrize("machine,device,arch,profile,compiled", [
    ("APPLE_M4_PRO", "mps:0", "apple_silicon", "apple_m4_pro", True),
    ("V100_16GB", "cuda:0", "volta", "volta", False)])
def test_prism_s_plan_hands_the_resolver_its_chip_s_listing(m4_pro_lists_swiglu, monkeypatch, tmp_path, machine,
                                                            device, arch, profile, compiled):
    """END TO END, the wiring a served M4 Pro run proved broken (2026-12-14): Prism's plan names the device's
    architecture `apple_silicon` (the family, whose file lists no fused op) and its CHIP's vendor profile
    `apple_m4_pro`; the plan round-trips both through its file; the factory hands the profile to the executor; the
    resolver built from the executor, as the compiled sequence builds it, hands `custom::swiglu` the compiled
    callable. A V100's profile is its architecture, `volta`, which lists none: the eager chain. Injections: Prism not
    resolving the profile, the plan file dropping it, the factory or the resolver not carrying it -> RED."""
    from neurobrix import branch_door
    from neurobrix.core.runtime import factory as F
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver
    from neurobrix.pytorch.prism.solver import ComponentMemory, DeviceState, ExecutionPlan, PrismSolver
    from tests.unit.prism import _pinned_machine as PM
    branch_door.choose("compiled")
    prof = PM.profile(getattr(PM, machine))
    spec = prof.devices[0]
    dev = DeviceState(device_string=device, capacity_mb=float(spec.memory_mb), spec=spec,
                      recommended_mb=float(spec.memory_mb))
    plan = PrismSolver()._build_plan({"m": (device, {})}, {"m": ComponentMemory("m", 2**20, 2**20, 0)}, [dev],
                                     {"m": "float16"}, prof, "single_gpu")
    plan.save(tmp_path / "plan.json")
    alloc = ExecutionPlan.load(tmp_path / "plan.json").components["m"]
    assert (alloc.architecture, alloc.vendor_profile) == (arch, profile)

    built = []

    class _Recorder(GraphExecutor):
        def __init__(self, **kw):
            super().__init__(**kw)
            built.append(self)
            raise _Built
    monkeypatch.setattr(F, "GraphExecutor", _Recorder)
    monkeypatch.setattr(F.ExecutorFactory, "_extract_family", classmethod(lambda cls, nbx_path: "llm"))
    with pytest.raises(_Built):
        F.ExecutorFactory.create("m", alloc, str(tmp_path), {"format": "tensor_dag", "version": "0.1"},
                                 mode="compiled")
    ex = built[0]
    assert (ex.vendor, ex.arch, ex.vendor_profile) == (alloc.vendor, arch, profile)
    r = CompiledOpResolver(torch.device("meta"), torch.float16, hardware=(ex.vendor, ex.arch),
                           vendor_profile=ex.vendor_profile)
    got = r._resolve_op_func("custom::swiglu", {})
    assert (got is fs._COMPILED.get("swiglu")) is compiled and (got is fs.fused_swiglu) is not compiled


def test_a_compiled_op_is_one_dynamic_graph_and_keeps_its_attributes(monkeypatch):
    """Each listed op is compiled once with dynamic shapes (one graph for every extent, never a recompile per
    request) and whole (`fullgraph`); the compiled residual + RMSNorm keeps the epsilon its graph carries. Torch's
    compiler stood in by a recorder, so this holds on any host. Injections: `dynamic=True` dropped, the compiled path
    dropping `eps` -> RED."""
    calls = []

    def recorder(fn, **kw):
        calls.append(kw)
        return fn
    monkeypatch.setattr(fs, "_COMPILED", {})
    monkeypatch.setattr(torch, "compile", recorder)
    f = fs.resolve_fused_op("custom::residual_rms_norm", {"epsilon": 0.5}, frozenset({"residual_rms_norm"}))
    assert calls == [{"dynamic": True, "fullgraph": True}]
    x, res, w = torch.randn(2, 8), torch.randn(2, 8), torch.randn(8)
    want = fs.fused_residual_rms_norm(x, res, w, eps=0.5)
    assert all(torch.equal(a, b) for a, b in zip(f(x, res, w), want))
    assert not torch.equal(f(x, res, w)[0], fs.fused_residual_rms_norm(x, res, w)[0])     # 0.5 is not the default


# The hops between the executor and every resolver it builds (QA #3195 r3, B1): each drives the real code path and goes
# RED when its hop drops the chip's vendor profile (an accelerator's compiled fused op would then be refused by name).
_TINY_DAG = {"ops": {}, "execution_order": [], "tensors": {}, "output_tensor_ids": [], "input_tensor_ids": []}
_M4 = ("apple", "apple_silicon")


def _hands_swiglu_compiled(resolver) -> bool:
    """Whether `resolver` hands `custom::swiglu` the compiled callable (the M4 Pro's stand-in listing names it)."""
    got = resolver._resolve_op_func("custom::swiglu", {})
    return got is fs._COMPILED.get("swiglu") and got is not fs.fused_swiglu


def test_the_executor_hands_its_compiled_sequence_its_chip_profile(m4_pro_lists_swiglu):
    """The executor's compiled sequence (`graph_executor_torch.compile_execution_sequence`) builds its resolver with
    the executor's chip profile, so a fused op the chip lists runs compiled. Injection: the sequence built without
    `vendor_profile=self.vendor_profile` -> RED (the resolver then refuses the M4 Pro by name)."""
    from types import SimpleNamespace
    from neurobrix import branch_door
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    branch_door.choose("compiled")
    ex = GraphExecutor(family="llm", vendor=_M4[0], arch=_M4[1], device="cpu", dtype="float16", mode="compiled",
                       vendor_profile="apple_m4_pro")
    ex._dag = dict(_TINY_DAG)
    ex._config_constants = {0}
    ex._dtype_engine = SimpleNamespace(amp_enabled=False, activations_fp16_safe=False, fp32_op_uids=None,
                                       narrow_op_uids=None, hardware=_M4, compute_dtype=torch.float16)
    ex._compile_execution_sequence()
    assert ex._compiled_seq.op_resolver.vendor_profile == "apple_m4_pro"
    assert _hands_swiglu_compiled(ex._compiled_seq.op_resolver)


def test_the_const_fold_sub_sequence_keeps_its_parent_s_chip_profile(m4_pro_lists_swiglu, monkeypatch):
    """The const-fold partition runs through a nested compiled sequence (`CompiledSequence._execute_const_fold`) whose
    resolver must read the parent's chip profile: a fused op in the folded partition is resolved there. Injection: the
    nested sequence built without `vendor_profile=self.op_resolver.vendor_profile` -> RED."""
    from neurobrix.pytorch.core.runtime.graph import compiled_sequence as CS
    parent = CS.CompiledSequence(dict(_TINY_DAG), torch.device("cpu"), torch.float32, hardware=_M4,
                                 vendor_profile="apple_m4_pro")
    parent._const_fold_plan = {"op_uids": [], "frontier_tids": []}
    nested = []

    class _Nested(CS.CompiledSequence):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            nested.append(self)
            raise _Built
    monkeypatch.setattr(CS, "CompiledSequence", _Nested)
    with pytest.raises(_Built):
        parent._execute_const_fold({})
    assert nested[0].op_resolver.vendor_profile == "apple_m4_pro"
    assert _hands_swiglu_compiled(nested[0].op_resolver)


def test_a_streamed_piece_inherits_its_base_s_chip_profile():
    """A layer-streamed piece (`LayerStreamingStrategy._piece_executor`) is an executor of the base's own type built
    with the base's device facts, the chip profile among them. Injection: the piece built without
    `vendor_profile=getattr(base, "vendor_profile", None)` -> RED."""
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    got = []

    class _Base:
        def __init__(self, **kw):
            got.append(kw)
            raise _Built
    base = object.__new__(_Base)
    base.__dict__.update(family="llm", vendor=_M4[0], arch=_M4[1], device="mps:0", dtype="float16",
                         mode="compiled", vendor_profile="apple_m4_pro")
    with pytest.raises(_Built):
        LayerStreamingStrategy._piece_executor(base, dict(_TINY_DAG), "m", None)
    assert got[0]["vendor_profile"] == "apple_m4_pro" and (got[0]["vendor"], got[0]["arch"]) == _M4


def _stub_m4_pro():
    """An M4 Pro device as both branches' profile loaders give it: the family architecture, the chip's model name."""
    from types import SimpleNamespace
    spec = SimpleNamespace(brand=SimpleNamespace(value="apple"), architecture="apple_silicon",
                           compute_capability="0.0", name="Apple M4 Pro", get_device_string=lambda: "mps:0")
    return SimpleNamespace(devices=[spec])


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_compiled_reload_probe_plans_its_chip_profile(monkeypatch, tmp_path, branch):
    """The compiled reload probe of the first launch (`<branch>/prism/arena_probe.reloads`, reached from
    `owed_facts` with engine `compiled` on BOTH branches' Prism) builds its allocation by hand; the factory then hands
    the executor that allocation's chip profile. An allocation without one is refused at the first fused op.
    Injections: either probe building its ComponentAllocation without `vendor_profile=vendor_profile_of(dev)` -> RED."""
    import importlib
    import json
    from neurobrix import branch_door
    from neurobrix.core.runtime.factory import ExecutorFactory
    from neurobrix.nbx.container import NBXContainer
    branch_door.choose("compiled")
    probe = importlib.import_module(f"neurobrix.{branch}.prism.arena_probe")
    loader_mod = importlib.import_module(f"neurobrix.{branch}.prism.loader")
    solver_mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    autodetect = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")
    (tmp_path / "components" / "m").mkdir(parents=True)
    (tmp_path / "components" / "m" / "graph.json").write_text(json.dumps(_TINY_DAG), encoding="utf-8")
    got = []

    def create(cls, component, alloc, *a, **k):
        got.append((alloc, k.get("mode")))
        raise _Built
    monkeypatch.setattr(ExecutorFactory, "create", classmethod(create))
    monkeypatch.setattr(NBXContainer, "load", staticmethod(lambda d: type("C", (), {
        "get_neural_components": lambda self: []})()))
    monkeypatch.setattr(loader_mod, "load_profile", lambda hid: _stub_m4_pro())
    monkeypatch.setattr(solver_mod.PrismSolver, "_resolve_component_dtypes", lambda self, *a: {"m": "float16"})
    monkeypatch.setattr(autodetect, "ACTIVE_HARDWARE_ID", getattr(autodetect, "ACTIVE_HARDWARE_ID", None))
    with pytest.raises(_Built):
        probe.reloads(str(tmp_path), "m", "scenario-apple-m4-pro-18g", "compiled")
    alloc, mode = got[0]
    assert mode == "compiled" and (alloc.vendor, alloc.architecture, alloc.vendor_profile) == (*_M4, "apple_m4_pro")
