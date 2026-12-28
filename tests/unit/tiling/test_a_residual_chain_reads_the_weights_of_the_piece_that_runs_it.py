"""A band-streamed residual chain reads the weights and the graph of the executor that RUNS it.

The chain's nodes are registered once, on the component's executor. When the component is streamed by pieces, its
pieces run the ops and hold the weights: a node that kept reading the component found no weight and refused the run
("Residual-chain weight resolution failed for chain 'vae::aten.add::66->aten.add::69'": Sana 4K served on a 16 GB
card, 2026-12-26). Each piece now takes the node bound to itself, and a node keeps no weight of its own.

Both branches run the real executor, the real `OperationSplitter` and the real `LayerStreamingStrategy` on a small
graph (one residual block, then a scale), on the CPU. In the Triton branch the library's kernels alone, which need a
card, are computed on the host (the banded one by the PyTorch branch's copy of it): what the nodes read is the real
path.
"""
from __future__ import annotations

import gc
import sys
from types import SimpleNamespace

import pytest
import torch

import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg<->runtime import cycle)
from neurobrix.core.optim.passes.normalize import graph_fingerprint
from neurobrix.core.runtime.graph_executor import GraphExecutor

COMPONENT = "vae"
N, C, H, W = 1, 4, 16, 6
X = "input::x"
FORK, MERGE = "aten.add::0", "aten.add::2"
CHAIN = ["aten.convolution::0", "aten.silu::0", "aten.convolution::1", "aten.permute::0", "custom.rms_norm::0",
         "aten.add::1", "aten.permute::1"]
TAIL = "aten.mul::0"
CHAIN_ID = f"{COMPONENT}::{FORK}->{MERGE}"
SHAPES = {"shift": [1, C, 1, 1], "conv1.weight": [C, C, 3, 3], "conv1.bias": [C], "conv2.weight": [C, C, 3, 3],
          "norm.weight": [C], "norm.bias": [C], "scale": [1, C, 1, 1]}


def _weights(seed):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randn(shape, generator=g) * 0.5 for name, shape in SHAPES.items()}


def _graph(dtype="float32"):
    tensors, ops = {}, {}

    def tensor(tid, shape, **kw):
        tensors[tid] = {"tensor_id": tid, "shape": shape, "dtype": dtype, "device": "cpu", "is_parameter": False,
                        "is_input": False, "weight_name": None, "input_name": None, "output_name": None,
                        "symbolic_shape": {"dims": shape, "concrete": shape}, **kw}
        return {"type": "tensor", "tensor_id": tid}

    def op(uid, typ, args, shape, stated=(), **kw):
        ids = [a["tensor_id"] for a in args if isinstance(a, dict) and a.get("type") == "tensor"]
        out = tensor(f"{uid}::out_0", shape, **kw)
        ops[uid] = {"op_uid": uid, "op_type": typ, "input_tensor_ids": ids, "output_tensor_ids": [out["tensor_id"]],
                    "attributes": {"args": args, "kwargs": {}, **dict(stated)}}
        return out

    def ints(*v):
        return {"type": "list", "value": list(v)}

    def scalar(v):
        return {"type": "scalar", "value": v}

    x = tensor(X, [N, C, H, W], is_input=True, input_name="x")
    p = {name: tensor(f"param::{name}", shape, is_parameter=True, weight_name=name) for name, shape in SHAPES.items()}
    nchw, nhwc = [N, C, H, W], [N, H, W, C]
    conv = [ints(1, 1), ints(1, 1), ints(1, 1), scalar(False), ints(0, 0), scalar(1)]
    fork = op(FORK, "aten::add", [x, p["shift"], scalar(1)], nchw)
    h = op(CHAIN[0], "aten::convolution", [fork, p["conv1.weight"], p["conv1.bias"], *conv], nchw)
    h = op(CHAIN[1], "aten::silu", [h], nchw)
    h = op(CHAIN[2], "aten::convolution", [h, p["conv2.weight"], scalar(None), *conv], nchw)
    h = op(CHAIN[3], "aten::permute", [h, ints(0, 2, 3, 1)], nhwc)
    h = op(CHAIN[4], "custom::rms_norm", [h, p["norm.weight"], scalar(1e-5)], nhwc, stated={"epsilon": 1e-5})
    h = op(CHAIN[5], "aten::add", [h, p["norm.bias"], scalar(1)], nhwc)
    h = op(CHAIN[6], "aten::permute", [h, ints(0, 3, 1, 2)], nchw)
    merged = op(MERGE, "aten::add", [fork, h, scalar(1)], nchw)
    out = op(TAIL, "aten::mul", [merged, p["scale"]], nchw, output_name="sample")
    return {"component_name": COMPONENT, "format": "tensor_dag", "version": "0.1", "torch_dtype": dtype,
            "tensors": tensors, "ops": ops, "execution_order": list(ops), "input_tensor_ids": [X],
            "output_tensor_ids": [out["tensor_id"]], "symbolic_context": {"symbols": {}, "expressions": {}}}


def _host(value, dtype="float32"):
    """`value` as a tensor of the library on the host."""
    from nbxtensor import DType, Tensor
    t = Tensor.empty_host(tuple(value.shape), dtype=getattr(DType, dtype), pinned=False)
    t.host_view()[...] = value.to(getattr(torch, dtype)).numpy()
    return t


def _torch(value):
    return value if isinstance(value, torch.Tensor) else torch.from_numpy(value.host_view().copy())


class _Executor(GraphExecutor):
    """The real executor; only where its weights come from is replaced (no container on disk): `SEED` picks the
    values, each load makes new tensors, and `LOADED` keeps them to
    count who else holds them (a native tensor takes no weak reference)."""
    SEED = 0
    MISSING = ()
    LOADED: list = []

    def load_weights(self, nbx_path, component, *args, **kwargs):
        held = {t.get("weight_name") for t in self._dag["tensors"].values()} - {None, *self.MISSING}
        values = {name: w for name, w in _weights(self.SEED).items() if name in held}
        self._weights = {n: _host(w, self.dtype_name) if self.mode == "triton" else w for n, w in values.items()}
        self._weights_loaded, self._weights_bound = True, False
        _Executor.LOADED += self._weights.items()

    @property
    def dtype_name(self):
        return self._dag["torch_dtype"]

    @staticmethod
    def non_block_keys(nbx_path, component):
        return set()

    def load_flow_read_weights(self, nbx_path, component, shard_map=None, keys=None):
        return 0


STORE_HALF: list = []


@pytest.fixture
def branch(request, monkeypatch):
    from nbxtensor import dtype
    monkeypatch.setattr(_Executor, "SEED", 0)
    monkeypatch.setattr(_Executor, "MISSING", ())
    monkeypatch.setattr(_Executor, "LOADED", [])
    before = dtype.compute()
    if request.param == "triton":
        _host_triton(monkeypatch)
    yield request.param
    dtype.set_compute(hardware_profile=before.hardware_profile, native_bf16=before.native_bf16)


both_branches = pytest.mark.parametrize("branch", ["compiled", "triton"], indirect=True)


def _host_triton(monkeypatch):
    """The Triton branch on a machine without a card: device doors inert, the kernels of the graph on the host."""
    from nbxtensor import Tensor, device, dtype, memory
    from nbxtensor.memory import allocator, deferred_frees
    from nbxtensor.nn import functional as F
    from neurobrix import branch_door
    from neurobrix.pytorch.kernels.ops.residual_chain_torch import band_streamed_chain_torch
    from neurobrix.triton.strategies import layer_streaming

    STORE_HALF.clear()
    monkeypatch.setattr(branch_door, "chosen", lambda: "triton")
    monkeypatch.setattr(dtype, "has_native_bf16", lambda: False)
    volta = SimpleNamespace(devices=[SimpleNamespace(brand="nvidia", architecture="volta")])
    dtype.set_compute(hardware_profile=volta, native_bf16=False)
    monkeypatch.setattr(layer_streaming, "_reset_segment_peak", lambda seg: None)
    monkeypatch.setattr(layer_streaming, "_segment_memory_line", lambda seg: "")
    for name in ("select", "select_for_launch", "synchronize"):
        monkeypatch.setattr(device, name, lambda *a, **k: None)
    monkeypatch.setattr(allocator, "sync_device", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(allocator.DeviceAllocator, "get_device", staticmethod(lambda: 0))
    for name in ("set_device", "sync_device", "device_synchronize"):
        monkeypatch.setattr(allocator.DeviceAllocator, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(deferred_frees, "sync_devices_of", lambda tensors: None)

    def banded(t_base, chain_weights, tile_factor, halo, contract_half=False):
        STORE_HALF.append(contract_half)
        read = {k: _torch(v).float() if hasattr(v, "host_view") else v for k, v in chain_weights.items()}
        out = band_streamed_chain_torch(_torch(t_base).float(), read, tile_factor=tile_factor, halo=halo)
        t_base.host_view()[...] = out.numpy()
        return t_base

    monkeypatch.setattr(F, "band_streamed_chain", banded)
    monkeypatch.setattr(Tensor, "__add__", _host_op(torch.add))   # the fork's own add
    monkeypatch.setattr(device, "current", lambda: 0)
    monkeypatch.setattr(memory, "bytes_in_use", lambda *a: 0)


def _host_op(fn):
    def run(a, b, *args, **kwargs):
        return _host(fn(_torch(a).float(), _torch(b).float()), str(a.host_view().dtype))
    return run


def _executor(mode, dtype="float32"):
    ex = _Executor(family="vae", vendor="nvidia", arch="volta", device="cpu", dtype=dtype, mode=mode)
    ex.load_graph_from_dict(_graph(dtype))
    ex._component_name = COMPONENT
    return ex


def _register_chain(ex):
    if ex.mode == "triton":
        from neurobrix.triton.core.module.operation_splitter import OperationSplitter, OperationSplitPlan
        ex.register_triton_interceptors({"aten::add": _host_op(torch.add), "aten::mul": _host_op(torch.mul)})
    else:
        from neurobrix.pytorch.core.module.operation_splitter import OperationSplitter, OperationSplitPlan
    plan = OperationSplitPlan(COMPONENT)
    plan.inplace_adds = []
    plan.add_residual_chain({"fork_uid": FORK, "merge_uid": MERGE, "chain_uids": CHAIN, "tile_factor": 4,
                             "spatial_axis": 2, "halo": 2, "shape": [N, C, H, W]})
    OperationSplitter(plan).register_into_graph_executor(ex)
    return ex


def _streamed(mode, last_of_first_piece=MERGE, dtype="float32"):
    """The component cut in two pieces after `last_of_first_piece`, its strategy installed."""
    if mode == "triton":
        from neurobrix.triton.core.optim.passes.normalize import normalize_for_branch
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy
    else:
        from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_branch
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    class Strategy(LayerStreamingStrategy):
        def _nbx_path(self, component_name):
            return "<no container: weights come from the test>"

    base = _executor(mode, dtype)
    cut = normalize_for_branch(base._dag, base.mode, base.family, declared_moe=None)
    order = cut["execution_order"]
    split = order.index(last_of_first_piece) + 1
    ctx = SimpleNamespace(
        get_device=lambda _c: "cpu", component_executors={COMPONENT: base}, topology={"components": {COMPONENT: {}}},
        layer_segments={COMPONENT: [[order[0], order[split - 1]], [order[split], order[-1]]]},
        layer_graphs={COMPONENT: graph_fingerprint(cut)}, layer_moe={})
    strategy = Strategy(ctx, "layer_streaming")
    assert strategy.install_for_executor(COMPONENT, base) is True
    return base, strategy


def _run(ex, x):
    value = x.clone() if ex.mode == "compiled" else _host(x, ex.dtype_name)
    (out,) = ex.run({"x": value}).values()
    return _torch(out).clone()


def _whole(mode, x, dtype="float32"):
    ex = _executor(mode, dtype)
    ex.load_weights(None, COMPONENT)
    return _run(_register_chain(ex), x)


def _by_hand(x):
    """The block written out, unbanded: the value both branches owe."""
    import torch.nn.functional as TF
    w = _weights(_Executor.SEED)
    fork = x + w["shift"]
    h = TF.conv2d(TF.silu(TF.conv2d(fork, w["conv1.weight"], w["conv1.bias"], padding=1)), w["conv2.weight"], padding=1)
    h = h.permute(0, 2, 3, 1)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5) * w["norm.weight"] + w["norm.bias"]
    return (fork + h.permute(0, 3, 1, 2)) * w["scale"]


def _input():
    return torch.randn(N, C, H, W, generator=torch.Generator().manual_seed(7))


@both_branches
def test_a_streamed_chain_returns_what_the_whole_component_returns(branch, monkeypatch):
    """Two passes the same, then the pieces reloaded with other values: a node that kept what it read would answer
    with the first ones."""
    x = _input()
    base, _ = _streamed(branch)
    _register_chain(base)
    for seed in (0, 0, 1):
        monkeypatch.setattr(_Executor, "SEED", seed)
        want = _whole(branch, x)
        torch.testing.assert_close(want, _by_hand(x), rtol=1e-4, atol=1e-4)
        assert torch.equal(_run(base, x), want), f"weights {seed}"


@both_branches
def test_no_weight_of_a_piece_outlives_it(branch):
    base, strategy = _streamed(branch)
    _register_chain(base)
    _Executor.LOADED.clear()
    _run(base, _input())
    assert {item[0] for item in _Executor.LOADED} == set(SHAPES), "the pieces did not load the watched weights"
    for piece in strategy._installed_pieces[COMPONENT]:
        piece.unload_weights(keep_compiled=True)
    gc.collect()
    probe = ("held by its tuple alone", object())
    assert [item[0] for item in _Executor.LOADED if sys.getrefcount(item[1]) > sys.getrefcount(probe[1])] == []


@both_branches
def test_the_component_s_own_nodes_stay_its_own(branch):
    """A piece takes a node of its own; the one the component holds still reads the component."""
    base, strategy = _streamed(branch)
    _register_chain(base)
    first = strategy._installed_pieces[COMPONENT][0]
    for uid in (FORK, MERGE, *CHAIN):
        assert first._op_uid_interceptors[uid] is not base._op_uid_interceptors[uid], uid


@both_branches
def test_a_chain_split_across_two_pieces_is_refused_by_name(branch):
    base, _ = _streamed(branch, last_of_first_piece=CHAIN[2])
    with pytest.raises(RuntimeError, match=r"aten\.add::0.*split across pieces \[0, 1\]"):
        _register_chain(base)


@both_branches
def test_a_weight_the_piece_does_not_hold_is_still_refused_by_name(branch, monkeypatch):
    monkeypatch.setattr(_Executor, "MISSING", ("conv2.weight",))
    ex = _executor(branch)
    chain = _register_chain(ex)._op_uid_interceptors
    ex.load_weights(None, COMPONENT)
    fork = _host(_input()) if branch == "triton" else _input()
    zero = _host(torch.zeros(N, C, H, W)) if branch == "triton" else torch.zeros(N, C, H, W)
    chain[FORK](fork, zero)
    with pytest.raises(RuntimeError, match=f"weight resolution failed for chain '{CHAIN_ID}'"):
        chain[CHAIN[0]](fork)


@pytest.mark.parametrize("islands, half", [((), True), ((CHAIN[2],), False)],
                         ids=["no_island", "a_product_is_an_island"])
@pytest.mark.parametrize("branch", ["triton"], indirect=True)
def test_a_streamed_chain_stores_at_the_width_the_whole_component_stores(branch, islands, half, monkeypatch):
    """The store width is the decision of the compiled sequence that runs the chain, here under a calibration record
    that lets fp16 results be stored. Read on the component, which compiles none while its pieces run, it was always
    the wide one."""
    from neurobrix.core.runtime import precision_contract
    monkeypatch.setattr(precision_contract, "resolve", lambda *a, **k: (True, frozenset(islands), frozenset()))
    monkeypatch.setattr(precision_contract, "is_short_record", lambda *a, **k: False)
    _whole(branch, _input(), "float16")
    base, _ = _streamed(branch, dtype="float16")
    _run(_register_chain(base), _input())
    assert STORE_HALF == [half, half]


def _graph_with_leading_op(dtype="float32"):
    """Same residual block preceded by a leading mul op (`aten.mul::pre`) with its own weight,
    so the graph can be cut into [pieces[0]=leading op, pieces[1]=entire residual chain]."""
    g = _graph(dtype)
    tensors, ops = g["tensors"], g["ops"]
    pre_w = "param::pre_scale"
    tensors[pre_w] = {"tensor_id": pre_w, "shape": [1, C, 1, 1], "dtype": dtype, "device": "cpu",
                      "is_parameter": True, "is_input": False, "weight_name": "pre_scale",
                      "input_name": None, "output_name": None,
                      "symbolic_shape": {"dims": [1, C, 1, 1], "concrete": [1, C, 1, 1]}}
    pre_out = "aten.mul::pre::out_0"
    tensors[pre_out] = {"tensor_id": pre_out, "shape": [N, C, H, W], "dtype": dtype, "device": "cpu",
                        "is_parameter": False, "is_input": False, "weight_name": None,
                        "input_name": None, "output_name": None,
                        "symbolic_shape": {"dims": [N, C, H, W], "concrete": [N, C, H, W]}}
    pre_op = {
        "op_uid": "aten.mul::pre",
        "op_type": "aten::mul",
        "input_tensor_ids": [X, pre_w],
        "output_tensor_ids": [pre_out],
        "attributes": {"args": [{"type": "tensor", "tensor_id": X}, {"type": "tensor", "tensor_id": pre_w}], "kwargs": {}},
    }
    # Rewire FORK to consume pre_out instead of X
    ops[FORK]["input_tensor_ids"][0] = pre_out
    ops[FORK]["attributes"]["args"][0] = {"type": "tensor", "tensor_id": pre_out}
    g["ops"] = {"aten.mul::pre": pre_op, **ops}
    g["execution_order"] = ["aten.mul::pre", *g["execution_order"]]
    return g


@both_branches
def test_a_chain_in_the_second_piece_reads_piece1_weights(branch, monkeypatch):
    """Anti-mutant (4074 QA a): when the residual chain lives in pieces[1] (with weights absent
    from pieces[0]), binding to pieces[0] fails; binding to pieces[1] matches whole execution."""
    monkeypatch.setitem(SHAPES, "pre_scale", [1, C, 1, 1])
    x = _input()

    # Whole reference
    whole = _Executor(family="vae", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode=branch)
    whole.load_graph_from_dict(_graph_with_leading_op("float32"))
    whole._component_name = COMPONENT
    whole.load_weights(None, COMPONENT)
    want = _run(_register_chain(whole), x)

    # Streamed: pieces[0] = [aten.mul::pre], pieces[1] = [FORK .. TAIL]
    if branch == "triton":
        from neurobrix.triton.core.optim.passes.normalize import normalize_for_branch
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy
    else:
        from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_branch
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy

    class Strategy(LayerStreamingStrategy):
        def _nbx_path(self, component_name):
            return "<no container: weights come from the test>"

    base = _Executor(family="vae", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode=branch)
    base.load_graph_from_dict(_graph_with_leading_op("float32"))
    base._component_name = COMPONENT
    cut = normalize_for_branch(base._dag, base.mode, base.family, declared_moe=None)
    order = cut["execution_order"]
    ctx = SimpleNamespace(
        get_device=lambda _c: "cpu", component_executors={COMPONENT: base}, topology={"components": {COMPONENT: {}}},
        layer_segments={COMPONENT: [[order[0], order[0]], [order[1], order[-1]]]},
        layer_graphs={COMPONENT: graph_fingerprint(cut)}, layer_moe={})
    strategy = Strategy(ctx, "layer_streaming")
    assert strategy.install_for_executor(COMPONENT, base) is True
    _register_chain(base)

    pieces = strategy._installed_pieces[COMPONENT]
    assert FORK not in (getattr(pieces[0], "_op_uid_interceptors", None) or {})
    assert FORK in pieces[1]._op_uid_interceptors
    assert torch.equal(_run(base, x), want)


def test_pytorch_chain_node_bound_to_preserves_reuse_index_inplace_add():
    """Anti-mutant (4074 QA b): _ChainNode.bound_to(piece) must preserve reuse_index so the fork's
    broadcast add reuses the dying input tensor buffer in place (same data_ptr())."""
    from neurobrix.pytorch.core.module.operation_splitter import OperationSplitter, OperationSplitPlan

    base, strategy = _streamed("compiled")
    plan = OperationSplitPlan(COMPONENT)
    plan.inplace_adds = [(FORK, 0)]
    plan.add_residual_chain({"fork_uid": FORK, "merge_uid": MERGE, "chain_uids": CHAIN, "tile_factor": 4,
                             "spatial_axis": 2, "halo": 2, "shape": [N, C, H, W]})
    OperationSplitter(plan).register_into_graph_executor(base)

    piece = strategy._installed_pieces[COMPONENT][0]
    node = piece._op_uid_interceptors[FORK]
    assert node.reuse_index == 0

    a = _input().clone()
    b = torch.ones(1, C, 1, 1) * 0.25
    ptr_before = a.data_ptr()
    out = node(a, b, 1)
    assert out.data_ptr() == ptr_before


@pytest.mark.parametrize("branch", ["triton"], indirect=True)
def test_triton_piece_chain_resolves_weights_from_piece_dag_not_base_dag(branch):
    """Anti-mutant (4074 QA c): Triton's _resolve inside make_unified_node_interceptor must read
    _executor._dag (the piece's DAG), not graph_executor._dag (the base DAG)."""
    x = _input()
    want = _whole(branch, x)
    base, strategy = _streamed(branch)
    _register_chain(base)

    # Corrupt chain op and parameter entries in base._dag while leaving the piece's own _dag intact.
    for uid in CHAIN:
        base._dag["ops"].pop(uid, None)
    for tid in list(base._dag["tensors"]):
        if tid.startswith("param::"):
            del base._dag["tensors"][tid]

    assert torch.equal(_run(base, x), want)
