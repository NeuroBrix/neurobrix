"""A stretch staged from the host, run for real: the engine's executor, `LayerStreamingStrategy`, a graph in three pieces.

A small component of three pieces, the middle one a chain of one-pass elementwise ops planned by
`plan_host_staged_stretch` and run in slices from host RAM, answers what the whole component answers, in both
branches. On a machine without a card the Triton branch's kernels alone are computed on the host, by numpy; on a card
nothing is doubled but the container the weights come from. No line here needs Torch for the Triton branch."""
from __future__ import annotations

import copy
import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg<->runtime import cycle)
from nbxtensor import DType, Tensor
from nbxtensor import device as nbx_device
from neurobrix.core.module.operation_splitter import OperationSplitPlan
from neurobrix.core.optim.passes.normalize import graph_fingerprint
from neurobrix.core.runtime.graph_executor import GraphExecutor
from tests.unit._compute_kept import declare_profile

COMPONENT = "vae"
SHAPE = [1, 24, 8, 8]          # 64 values a channel: Torch's host GELU rounds the rest of a vector otherwise
GATE = [1, 1, 8, 8]
WEIGHTS = {"scale": [1, 24, 1, 1], "bias": [1, 1, 8, 1], "tail": [1, 24, 1, 1]}
HEAD = ["aten.mul::0", "aten.mul::1"]
CHAIN = ["aten.add::0", "aten.gelu::0", "aten.mul::2", "aten.mul::3", "aten.sin::0", "aten.div::0", "aten.to::0"]
TAIL = ["aten.add::1", "aten.mul::4"]
H0, KEPT, LEFT = "aten.mul::0::out_0", "aten.sin::0::out_0", "aten.to::0::out_0"
ENGINE = Path(importlib.util.find_spec("neurobrix").origin).parent
HAS_TORCH_BRANCH = importlib.util.find_spec("torch") is not None and (ENGINE / "pytorch").exists()
CHANNELS = {"type": "symbol", "id": "s1", "symbol_id": "s1"}
WIDTH = {"float16": 2, "float32": 4}


def _graph(dtype, channels=False):
    """x, carrier -> [h0 = x*scale; gate = carrier*0.5] [the chain] [(chain + h0) * tail]. The chain reads `carrier`
    for a length alone (`rows`), and its sine is an output of the component. `channels`: the axis of 24 is a symbol."""
    tensors, ops = {}, {}

    def tensor(tid, shape, **kw):
        dims = [CHANNELS if channels and n == SHAPE[1] and not kw.get("is_parameter") else n for n in shape]
        tensors[tid] = {"tensor_id": tid, "shape": shape, "dtype": dtype, "device": "cpu", "is_parameter": False,
                        "is_input": False, "weight_name": None, "input_name": None, "output_name": None,
                        "symbolic_shape": {"dims": dims, "concrete": shape}, **kw}
        return {"type": "tensor", "tensor_id": tid}

    def op(uid, args, shape, kwargs=None, **kw):
        ids = [a["tensor_id"] for a in args if a.get("type") == "tensor"]
        out = tensor(f"{uid}::out_0", shape, producer_op_uid=uid, output_index=0, **kw)
        ops[uid] = {"op_uid": uid, "op_type": uid.split("::")[0].replace("aten.", "aten::"), "input_tensor_ids": ids,
                    "output_tensor_ids": [out["tensor_id"]], "attributes": {"args": args, "kwargs": kwargs or {}}}
        return out

    def scalar(v):
        return {"type": "scalar", "value": v}

    x = tensor("input::x", SHAPE, is_input=True, input_name="x")
    carrier = tensor("input::carrier", GATE, is_input=True, input_name="carrier")
    p = {n: tensor(f"param::{n}", s, is_parameter=True, weight_name=n) for n, s in WEIGHTS.items()}
    rows = {"type": "symbol", "id": "rows", "symbol_id": "rows"}
    h0 = op(HEAD[0], [x, p["scale"]], SHAPE)
    gate = op(HEAD[1], [carrier, scalar(0.5)], GATE)
    h = op(CHAIN[0], [h0, p["bias"]], SHAPE, {"alpha": scalar(1)})
    h = op(CHAIN[1], [h], SHAPE, {"approximate": scalar("tanh")})
    h = op(CHAIN[2], [h, gate], SHAPE)
    h = op(CHAIN[3], [h, rows], SHAPE)
    h = op(CHAIN[4], [h], SHAPE, output_name="kept")
    h = op(CHAIN[5], [h, scalar(0.25)], SHAPE, {"rounding_mode": scalar("floor")})
    h = op(CHAIN[6], [h, {"type": "dtype", "value": "float32"}, scalar(False), scalar(False)], SHAPE, dtype="float32")
    h = op(TAIL[0], [h, h0], SHAPE, {"alpha": scalar(1)}, dtype="float32")
    out = op(TAIL[1], [h, p["tail"]], SHAPE, dtype="float32", output_name="sample")
    return {"component_name": COMPONENT, "format": "tensor_dag", "version": "0.1", "torch_dtype": dtype,
            "tensors": tensors, "ops": ops, "execution_order": list(ops),
            "input_tensor_ids": ["input::x", "input::carrier"], "output_tensor_ids": [out["tensor_id"], KEPT],
            "symbolic_context": {"symbols": {
                "rows": {"source": "input::carrier::dim_2", "trace_value": GATE[2], "constraints": {}},
                **({"s1": {"source": "input::x::dim_1", "trace_value": SHAPE[1], "constraints": {}}} if channels else {})},
                "expressions": {}}}


def _values(shapes, seed):
    rng = np.random.default_rng(seed)
    return {n: rng.standard_normal(s).astype(np.float32) for n, s in shapes.items()}


def _nbx(value, dtype):
    t = Tensor.empty_host(tuple(value.shape), dtype=getattr(DType, dtype), pinned=False)
    t.host_view()[...] = value.astype(dtype)
    return t


def _numpy(value):
    if hasattr(value, "host_view"):
        return np.array((value.to_host(pinned=False) if value.device.kind != "cpu" else value).contiguous().host_view())
    return value.detach().cpu().numpy().copy()


# -- the Triton branch's kernels of this graph on the host -------------------------------------------


def _on_host(fn):
    def run(*args, **kwargs):
        width = next(str(a.host_view().dtype) for a in args if hasattr(a, "host_view"))
        read = [a.host_view().astype(np.float32) if hasattr(a, "host_view") else a for a in args]
        out = fn(*read, **kwargs)
        wide = any(hasattr(a, "host_view") and a.nbx_dtype == DType.float32 for a in args)
        return _nbx(np.asarray(out), "float32" if wide else width)
    return run


def _to_float32(x, *args, **kwargs):
    return _nbx(x.host_view(), "float32")


def _gelu_tanh(x, approximate="none", **_):
    assert approximate == "tanh", approximate
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def _floor_div(x, y, rounding_mode=None, **_):
    assert rounding_mode == "floor", rounding_mode
    return np.floor(x / y)


KERNELS = {"aten::add": _on_host(lambda a, b, alpha=1, **_: a + alpha * b), "aten::mul": _on_host(lambda a, b, **_: a * b),
           "aten::gelu": _on_host(_gelu_tanh), "aten::sin": _on_host(lambda a, **_: np.sin(a)),
           "aten::div": _on_host(_floor_div), "aten::to": _to_float32}


class _Executor(GraphExecutor):
    """The real executor; its weights come from `_values(WEIGHTS, 1)`, no container being on disk, and on a machine
    without a card its Triton kernels from `KERNELS`."""

    def load_weights(self, nbx_path, component, *args, **kwargs):
        held = {t.get("weight_name") for t in self._dag["tensors"].values()} - {None}
        dtype, side = self._dag["torch_dtype"], _side(self.mode)
        self._weights = {n: side.put(w, dtype, self.device) for n, w in _values(WEIGHTS, 1).items() if n in held}
        self._weights_loaded, self._weights_bound = True, False
        if self.mode == "triton" and str(self.device) == "cpu":
            self.register_triton_interceptors(KERNELS)

    @staticmethod
    def non_block_keys(nbx_path, component):
        return set()

    def load_flow_read_weights(self, nbx_path, component, shard_map=None, keys=None):
        return 0


# -- the two branches --------------------------------------------------------------------------------


def _side(mode):
    """The branch's own modules, and `put`: a numpy value as its tensor on a device."""
    name = "triton" if mode == "triton" else "pytorch"

    def module(path):
        return importlib.import_module(f"neurobrix.{name}.{path}")

    def put(value, dtype, device):
        if name == "triton":
            host = _nbx(value, dtype)
            return host if str(device) == "cpu" else host.to_device(str(device))
        import torch
        return torch.from_numpy(value.astype(dtype)).to(str(device))

    return SimpleNamespace(name=name, module=module, put=put)


@pytest.fixture(params=["compiled", "triton"])
def branch(request):
    if request.param == "compiled" and not HAS_TORCH_BRANCH:
        pytest.skip("the PyTorch branch is not installed here")
    return request.param


@pytest.fixture(params=["cpu", "card"])
def place(request, branch, monkeypatch):
    """(mode, device, dtype) of a run."""
    from nbxtensor import dtype
    if request.param == "card":
        if not nbx_device.available():
            pytest.skip("no accelerator on this machine")
        if branch == "triton":
            declare_profile(monkeypatch)
        else:
            from neurobrix import branch_door
            monkeypatch.setattr(branch_door, "_CHOSEN", ["pytorch"])
        kind = "cuda:0" if _cuda() else ("metal:0" if branch == "triton" else "mps")
        yield branch, kind, "float16"
        return
    before = dtype.compute()
    if branch == "triton":
        _host_triton(monkeypatch)
    yield branch, "cpu", "float32"
    dtype.set_compute(hardware_profile=before.hardware_profile, native_bf16=before.native_bf16)


def _cuda():
    probe = Tensor.empty_host((1,), DType.uint8, pinned=False)
    try:
        return probe.to_device("cuda:0").device.kind == "cuda"
    except Exception:
        return False


def _host_triton(monkeypatch):
    """The Triton branch on a machine without a card: the device doors are inert."""
    from nbxtensor import dtype, memory
    from nbxtensor.memory import allocator, deferred_frees
    from neurobrix import branch_door
    from neurobrix.triton.strategies import layer_streaming

    monkeypatch.setattr(branch_door, "chosen", lambda: "triton")
    monkeypatch.setattr(dtype, "has_native_bf16", lambda: False)
    volta = SimpleNamespace(devices=[SimpleNamespace(brand="nvidia", architecture="volta")])
    dtype.set_compute(hardware_profile=volta, native_bf16=False)
    monkeypatch.setattr(layer_streaming, "_reset_segment_peak", lambda seg: None)
    monkeypatch.setattr(layer_streaming, "_segment_memory_line", lambda seg: "")
    for name in ("select", "select_for_launch", "synchronize"):
        monkeypatch.setattr(nbx_device, name, lambda *a, **k: None)
    monkeypatch.setattr(allocator, "sync_device", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(allocator.DeviceAllocator, "get_device", staticmethod(lambda: 0))
    for name in ("set_device", "sync_device", "device_synchronize"):
        monkeypatch.setattr(allocator.DeviceAllocator, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(deferred_frees, "sync_devices_of", lambda tensors: None)
    monkeypatch.setattr(nbx_device, "current", lambda: 0)
    monkeypatch.setattr(memory, "bytes_in_use", lambda *a: 0)


def _executor(place, channels=False):
    mode, device, dtype = place
    ex = _Executor(family="vae", vendor="nvidia", arch="volta", device=device, dtype=dtype, mode=mode,
                   vendor_profile="volta")
    ex.load_graph_from_dict(_graph(dtype, channels))
    ex._component_name = COMPONENT
    return ex


def _cut(ex):
    normalize = _side(ex.mode).module("core.optim.passes.normalize").normalize_for_branch
    return normalize(ex._dag, ex.mode, ex.family, declared_moe=None)


def _plan(dag, mode, *, pinned=True, rows=5, first=CHAIN[0], last=CHAIN[-1]):
    """The chain planned at `rows` channels a slice at the most."""
    host = _side(mode).module("core.module.operation_split_host")
    order = dag["execution_order"]
    shapes = {t: m["shape"] for t, m in dag["tensors"].items()}
    widths = {t: WIDTH[m["dtype"]] for t, m in dag["tensors"].items()}

    def plan(budget):
        return host.plan_host_staged_stretch(dag, order.index(first), order.index(last), shapes, widths,
                                             lambda uid: 32 if uid == CHAIN[0] else 0, budget, pinned=pinned)
    whole = plan(1 << 30)
    assert isinstance(whole, host.HostStagedSpec), whole
    fixed = 32 + 64 * widths["input::carrier"]
    return plan(fixed + (whole.peak_device_bytes - fixed + 32) * rows // SHAPE[1])


def _chunk(dag, mode):
    """The chain up to its cast (no rule of the token axis), cut along the channels, its outputs assembled on the host."""
    region = _side(mode).module("prism.chunked_region")
    ax = region.TokenAxis(dag, "s1")
    passes = region.plan_region(ax, ax.index[CHAIN[0]], ax.index[CHAIN[-2]])[0].passes
    return {"first_op": CHAIN[0], "last_op": CHAIN[-2], "symbol": "s1", "slice": 7, "count": 4, "passes": len(passes),
            "peak_bytes": 0, "host_outputs": True}


def _streamed(place, *, swapped=False, pinned=True, held=(), chunked=False):
    """The component in three pieces, the strategy installed on its executor."""
    mode = place[0]
    streaming = _side(mode).module("strategies.layer_streaming").LayerStreamingStrategy

    class Strategy(streaming):
        def _nbx_path(self, component_name):
            return "<no container: weights come from the test>"

    base = _executor(place, channels=chunked)
    dag = _cut(base)
    chunk = _chunk(dag, mode) if chunked else None
    assert dag["execution_order"] == [*HEAD, *CHAIN, *TAIL]
    pieces = (HEAD, CHAIN[:-1], [CHAIN[-1], *TAIL]) if chunked else (HEAD, CHAIN, TAIL)
    spec = None if chunk else _plan(dag, mode, pinned=pinned)
    ctx = SimpleNamespace(
        get_device=lambda _c: place[1], component_executors={COMPONENT: base}, topology={"components": {COMPONENT: {}}},
        layer_segments={COMPONENT: [[s[0], s[-1]] for s in pieces]},
        layer_graphs={COMPONENT: graph_fingerprint(dag)}, layer_moe={},
        layer_host_staged={COMPONENT: [spec.to_dict()]} if spec else {}, layer_chunks={COMPONENT: [chunk]} if chunk else {},
        layer_swapped=[COMPONENT] if swapped or chunked else [], layer_swapped_pinned={COMPONENT: pinned},
        layer_resident={COMPONENT: list(held)})
    strategy = Strategy(ctx, "layer_streaming")
    assert strategy.install_for_executor(COMPONENT, base) is True
    return base, strategy, spec


def _inputs(place, seed=7):
    mode, device, dtype = place
    return {n: _side(mode).put(v, dtype, device) for n, v in _values({"x": SHAPE, "carrier": GATE}, seed).items()}


def _answer(ex, inputs):
    return {n: _numpy(v) for n, v in ex.run(inputs).items() if n in ("sample", "kept")}


def _whole(place, seed=7):
    ex = _executor(place)
    ex.load_weights(None, COMPONENT)
    return _answer(ex, _inputs(place, seed))


def _by_hand(seed=7):
    w, v = _values(WEIGHTS, 1), _values({"x": SHAPE, "carrier": GATE}, seed)
    h0 = v["x"] * w["scale"]
    kept = np.sin(_gelu_tanh(h0 + w["bias"], "tanh") * (v["carrier"] * 0.5) * GATE[2])
    return {"kept": kept, "sample": (np.floor(kept / 0.25) + h0) * w["tail"]}


@pytest.fixture
def stages(place, monkeypatch):
    """Every transit stage the run made."""
    made = []
    stage = _side(place[0]).module("core.module.operation_split_host")._HostTransitStage
    init = stage.__init__

    def noted(self, *args, **kwargs):
        init(self, *args, **kwargs)
        made.append(self)
    monkeypatch.setattr(stage, "__init__", noted)
    return made


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "pageable"])
@pytest.mark.parametrize("swapped", [True, False], ids=["swapped", "on_device"])
def test_a_staged_component_answers_what_the_whole_one_answers(place, stages, swapped, pinned):
    want = {seed: _whole(place, seed) for seed in (7, 8)}
    if place[1] == "cpu":
        for n, v in _by_hand().items():
            np.testing.assert_allclose(want[7][n], v, rtol=2e-3, atol=2e-3)
    base, strategy, spec = _streamed(place, swapped=swapped, pinned=pinned)
    assert spec.op_uids == CHAIN and spec.split_axis == 1
    assert spec.num_slices > 2 and spec.total_extent % spec.slice_len, "the last slice is a shorter one"
    assert spec.sliced_input_tids == [H0] and set(spec.host_output_tids) == {KEPT, LEFT}
    for seed in (7, 8, 7):
        out = base.run(_inputs(place, seed))
        assert {str(v.device).split(":")[0] for v in out.values()} == {place[1].split(":")[0]}
        for n, v in want[seed].items():
            np.testing.assert_array_equal(_numpy(out[n]), v, err_msg=f"{n}, inputs {seed}")
    for stage in stages:
        crosses = place[1] not in ("cpu", "mps") and not pinned         # Torch has no page to lock for Metal
        assert stage.allocations == int(crosses), "one buffer for fp16 read and fp32 written, none when page-locked"
        assert stage.buffer_bytes == (spec.max_slice_bytes if crosses else 0)
    assert stages


def test_a_held_stretch_keeps_its_weights_and_nothing_of_its_run(place):
    """`layer_stream_resident`: loaded once, its run's tensors dropped after each run, released with the component."""
    want = _whole(place)
    base, strategy, _ = _streamed(place, held=[1])
    for _ in range(2):
        for n, v in _answer(base, _inputs(place)).items():
            np.testing.assert_array_equal(v, want[n])
        head, piece, tail = strategy._installed_pieces[COMPONENT]
        assert piece._loaded and piece._weights_loaded and piece._last_run == {}
        assert not head._weights_loaded and not tail._weights_loaded and not piece._splitter._ex._weights_loaded
    strategy.uninstall_for_executor(COMPONENT, base)
    assert not piece._loaded and not piece._weights_loaded
    with pytest.raises(RuntimeError, match="run before load_weights"):
        piece.run({})


def test_a_stretch_evicted_between_two_runs_keeps_its_compiled_sequence(place):
    """`_evict_piece_weights`: the next denoising step binds fresh weights to the sequence already compiled."""
    base, strategy, _ = _streamed(place)
    piece, kept = strategy._installed_pieces[COMPONENT][1], []
    attribute = {"compiled": "_compiled_seq", "triton": "_triton_seq"}[place[0]]
    for _ in range(2):
        base.run(_inputs(place))
        assert not piece._loaded and not piece._splitter._ex._weights_loaded
        kept.append(getattr(piece._splitter._ex, attribute))
    assert kept[0] is not None and kept[0] is kept[1]


def test_a_value_protected_inside_the_stretch_is_kept_whole(place):
    """`protect_tensor_id` on a value the chain makes and does not hand out: what `get_hidden_states` reads of a streamed base after the run."""
    base, _, spec = _streamed(place)
    inside = "aten.add::0::out_0"
    assert inside not in spec.host_output_tids
    base.protect_tensor_id(inside)
    want = _whole(place)
    for n, v in _answer(base, _inputs(place)).items():
        np.testing.assert_array_equal(v, want[n])
    x, w = _values({"x": SHAPE, "carrier": GATE}, 7)["x"], _values(WEIGHTS, 1)
    kept = _numpy(base._pieces_capture[inside])
    np.testing.assert_allclose(kept, x * w["scale"] + w["bias"], rtol=2e-2, atol=2e-2)


def test_a_stretch_that_fails_is_named_and_releases_its_weights(place, monkeypatch):
    """The second slice fails: the plan reads which stretch it was and what weights the card held, and nothing stays."""
    base, strategy, spec = _streamed(place)
    stage = _side(place[0]).module("core.module.operation_split_host")._HostTransitStage
    bring, calls = stage.stage_to_device, []

    def second_fails(self, view):
        calls.append(view.shape)
        if len(calls) == 2:
            raise RuntimeError("out of memory (provoked)")
        return bring(self, view)
    monkeypatch.setattr(stage, "stage_to_device", second_fails)
    with pytest.raises(RuntimeError, match="provoked"):
        base.run(_inputs(place))
    failed = strategy.failed_pieces[COMPONENT]
    assert set(failed) == {"first_op", "last_op", "weight_bytes"}
    assert (failed["first_op"], failed["last_op"]) == (spec.first_op, spec.last_op) == (CHAIN[0], CHAIN[-1])
    if place[1] != "cpu":
        assert failed["weight_bytes"] >= 8 * WIDTH[place[2]]
    assert not strategy._installed_pieces[COMPONENT][1]._loaded
    monkeypatch.setattr(stage, "stage_to_device", bring)
    want = _whole(place)
    for n, v in _answer(base, _inputs(place)).items():
        np.testing.assert_array_equal(v, want[n])


@pytest.mark.parametrize("pinned, lockable", [(True, True), (False, True), (True, False)],
                         ids=["pinned", "pageable", "no_card_to_lock_for"])
def test_a_chunked_stretch_makes_on_the_host_what_the_next_piece_reads(place, pinned, lockable, monkeypatch):
    """`ChunkedPiece` with `host_outputs`: the value read after it is assembled on the host, page-locked as the plan
    says where the machine can lock pages; the one the component gives back is made on the device."""
    ex = _executor(place, channels=True)
    ex.load_weights(None, COMPONENT)
    want = _answer(ex, _inputs(place))
    base, strategy, _ = _streamed(place, pinned=pinned, chunked=True)
    made = _host_allocations(place[0], lockable, monkeypatch)
    got = _answer(base, _inputs(place))
    assert type(strategy._installed_pieces[COMPONENT][1]).__name__ == "ChunkedPiece"
    for n, v in want.items():
        np.testing.assert_allclose(got[n], v, rtol=1e-6, atol=1e-6)
    assert made == [(tuple(SHAPE), pinned and lockable)]


def test_the_loop_s_own_door_runs_the_stretch_too(place):
    """`execute_component`, the door the executor's loop calls, over pieces of its own."""
    base, strategy, spec = _streamed(place)
    strategy.uninstall_for_executor(COMPONENT, base)
    out = strategy.execute_component(COMPONENT, "loop", _inputs(place))
    head, piece, tail = strategy._segment_executors[COMPONENT]
    assert type(piece).__name__ == "HostStagedPiece" and not piece._loaded
    for n, v in _whole(place).items():
        np.testing.assert_array_equal(_numpy(out[n]), v)


def _host_allocations(mode, lockable, monkeypatch):
    """[(shape, page-locked)] of the tensors `chunked_piece` asks for on the host of a machine whose driver locks pages
    or not (`lockable`); the memory it is given is locked only where this machine can."""
    chunked = _side(mode).module("strategies.chunked_piece")
    made, answer, really = [], SimpleNamespace(available=lambda: lockable), nbx_device.available()
    if mode == "triton":
        class Spied(Tensor):
            @staticmethod
            def empty_host(shape, *args, pinned, **kwargs):
                made.append((tuple(shape), pinned))
                return Tensor.empty_host(shape, *args, pinned=pinned and really, **kwargs)
        monkeypatch.setattr(chunked, "Tensor", Spied)
        monkeypatch.setattr(chunked, "_nbx_device", answer)
        return made
    import torch

    class Torch:
        cuda = SimpleNamespace(is_available=answer.available)

        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def empty(shape, *args, pin_memory=False, **kwargs):
            if kwargs.get("device") == "cpu":
                made.append((tuple(shape), pin_memory))
            return torch.empty(shape, *args, pin_memory=pin_memory and really, **kwargs)
    monkeypatch.setattr(chunked, "torch", Torch())
    return made


# -- where a value waits: the rules alone, the moves doubled -----------------------------------------


@pytest.fixture
def moves(branch, monkeypatch):
    """The doors to the host and to the device, noted instead of taken: a value is (name, place, page-locked)."""
    parking = _side(branch).module("strategies.value_parking")
    monkeypatch.setattr(parking, "to_device", lambda v, device: (v[0], "card", None))
    monkeypatch.setattr(parking, "to_host", lambda v, *, pinned=True: (v[0], "host", pinned))
    monkeypatch.setattr(parking, "is_parked", lambda v, device: device is not None and v[1] == "host")
    return _side(branch).module("strategies.layer_streaming")


def _values_on(place_of):
    return {n: (n, p, None) for n, p in place_of.items()}


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "pageable"])
@pytest.mark.parametrize("swapped, staged, want", [
    (False, False, {"whole": "host", "sliced": "card", "other": "card", "out": "card"}),
    (True, False, {"whole": "card", "sliced": "host", "other": "host", "out": "card"}),
    (False, True, {"whole": "card", "sliced": "host", "other": "card", "out": "card"}),
    (True, True, {"whole": "card", "sliced": "host", "other": "host", "out": "card"})])
def test_what_a_stretch_reads_in_slices_waits_on_the_host(moves, swapped, staged, want, pinned):
    piece = SimpleNamespace(device="cuda:0", sliced_input_names=lambda: {"sliced"})
    values = _values_on({"whole": "host", "sliced": "card", "other": "card", "out": "card"})
    moves._place_values(values, piece, ["whole", "sliced"], {"out"}, swapped=swapped, staged=staged, pinned=pinned)
    assert {n: v[1] for n, v in values.items()} == want
    assert all(v[2] is pinned for v in values.values() if v[1] == "host" and v[0] != "whole")


def test_a_component_output_read_in_slices_is_parked_then_given_back_on_the_card(moves):
    piece = SimpleNamespace(device="cuda:0", sliced_input_names=lambda: {"out"})
    values = _values_on({"out": "card"})
    moves._place_values(values, piece, ["out"], {"out"}, staged=True, swapped=False)
    assert values["out"][1] == "host"
    tensors = {"out": {"tensor_id": "out", "output_name": None}}
    assert moves._declared_outputs(COMPONENT, ["out"], tensors, values, device="cuda:0")["out"][1] == "card"
    assert moves._declared_outputs(COMPONENT, ["out"], tensors, values)["out"][1] == "host"


def test_an_input_read_for_a_length_never_reaches_the_card_whole(place, monkeypatch):
    base, strategy, _ = _streamed(place)
    host = _side(place[0]).module("core.module.operation_split_host")
    crossed, real = [], host.to_device
    monkeypatch.setattr(host, "to_device", lambda v, device: crossed.append(tuple(v.shape)) or real(v, device))
    inputs = _inputs(place)
    base.run(inputs)
    piece = strategy._installed_pieces[COMPONENT][1]
    assert {"carrier", H0} <= piece.sliced_input_names()
    gate = "aten.mul::1::out_0"
    assert gate not in piece.sliced_input_names()
    # the gate, of the carrier's shape, is read whole once; the carrier is one element of it
    assert crossed.count(tuple(GATE)) == 1 and crossed.count((1, 1, 1, 1)) == 1, crossed


def test_one_buffer_serves_every_dtype_of_a_stretch(branch, monkeypatch):
    """fp16 read, fp32 written, through pageable memory: one allocation, of the plan's largest slice."""
    host = _side(branch).module("core.module.operation_split_host")
    put, wide = _side(branch).put, 4 * 2 * 3
    monkeypatch.setattr(host, "is_parked", lambda v, device: True)
    monkeypatch.setattr(host, "to_device", lambda v, device: v)
    stage = host._HostTransitStage("cuda:0", wide)
    read = np.arange(12, dtype=np.float32).reshape(2, 6)
    narrow = put(read, "float16", "cpu").narrow(1, 2, 3)              # not contiguous: through the buffer
    np.testing.assert_array_equal(_numpy(stage.stage_to_device(narrow)), read[:, 2:5].astype(np.float16))
    whole = put(np.zeros((2, 6)), "float32", "cpu")
    monkeypatch.setattr(host, "is_parked", lambda v, device: v is not part)
    part = put(read[:, :3] / 7, "float32", "cpu")
    stage.copy_from_device(part, whole.narrow(1, 3, 3))
    np.testing.assert_array_equal(_numpy(whole)[:, 3:], (read[:, :3] / 7).astype(np.float32))
    assert not _numpy(whole)[:, :3].any()
    assert (stage.allocations, stage.buffer_bytes) == (1, wide)


def _every_dtype(mode):
    """(dtype, bytes of an element) of the branch's tensors."""
    if mode == "triton":
        return [(d, Tensor.empty_host((1,), d, pinned=False).nbytes()) for d in DType]
    import torch
    names = ("float16 bfloat16 float32 float64 int8 int16 int32 int64 uint8 bool complex64 complex128").split()
    return [(getattr(torch, n), getattr(torch, n).itemsize) for n in names]


def _of_bits(mode, bits, dtype, shape):
    """The host tensor of `dtype` over `bits` (a `uint8` array)."""
    if mode == "triton":
        out = Tensor.empty_host(shape, dtype, pinned=False)
        out.host_view().reshape(-1).view(np.uint8)[...] = bits
        return out
    import torch
    return torch.from_numpy(bits.copy()).view(dtype).view(shape)


def _bits(mode, value):
    if mode == "triton":
        return np.ascontiguousarray(value.contiguous().host_view()).reshape(-1).view(np.uint8)
    import torch
    return value.contiguous().view(-1).view(torch.uint8).numpy()


def test_every_dtype_crosses_the_buffer_bit_for_bit(branch, monkeypatch):
    """Both ways, and a slice of no element at all."""
    host = _side(branch).module("core.module.operation_split_host")
    monkeypatch.setattr(host, "is_parked", lambda v, device: v is not part)
    monkeypatch.setattr(host, "to_device", lambda v, device: v)
    part = None
    for dtype, width in _every_dtype(branch):
        bits = np.random.default_rng(3).integers(0, 2, 12 * width, dtype=np.uint8)      # 0 and 1: a bool's own bytes
        rows = bits.reshape(2, 6, width)
        stage = host._HostTransitStage("cuda:0", 6 * width)
        crossed = stage.stage_to_device(_of_bits(branch, bits, dtype, (2, 6)).narrow(1, 2, 3))
        np.testing.assert_array_equal(_bits(branch, crossed), rows[:, 2:5].reshape(-1), err_msg=str(dtype))
        whole = _of_bits(branch, np.zeros_like(bits), dtype, (2, 6))
        part = _of_bits(branch, rows[:, :3].reshape(-1), dtype, (2, 3))
        stage.copy_from_device(part, whole.narrow(1, 3, 3))
        np.testing.assert_array_equal(_bits(branch, whole).reshape(2, 6, width)[:, 3:], rows[:, :3], err_msg=str(dtype))
        assert (stage.allocations, stage.buffer_bytes) == (1, 6 * width), dtype
        assert tuple(stage._window(whole.narrow(1, 0, 0)).shape) == (2, 0)
        assert host._HostTransitStage("cuda:0", 8)._window(whole.narrow(1, 0, 0)).shape[1] == 0


@pytest.mark.parametrize("card_reads_locked_pages", [True, False], ids=["cuda", "mps"])
def test_a_dense_pageable_window_takes_the_buffer_only_where_pages_are_locked(card_reads_locked_pages, branch,
                                                                              monkeypatch):
    """Torch has no page to lock for Metal: the window crosses as it is. nbxtensor's Metal reads shared memory, so the
    Triton branch locks on both."""
    host, put = _side(branch).module("core.module.operation_split_host"), _side(branch).put
    if branch == "compiled":
        import torch
        real = torch.empty
        monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **k: real(*a, **k))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: card_reads_locked_pages)
        monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, *a: False)
    monkeypatch.setattr(host, "is_parked", lambda v, device: v is not part)
    monkeypatch.setattr(host, "to_device", lambda v, device: v)
    window, part = put(np.ones((4, 8)), "float16", "cpu"), None
    for step in ("in", "out"):
        stage = host._HostTransitStage("cuda:0", 64)
        if step == "in":
            part = stage.stage_to_device(window)
        else:
            stage.copy_from_device(part, window)
        assert stage.allocations == int(branch == "triton" or card_reads_locked_pages), step


@pytest.mark.parametrize("asked, locked", [({}, True), ({"pinned": True}, True), ({"pinned": False}, False)],
                         ids=["unsaid", "pinned", "pageable"])
def test_a_value_waits_in_page_locked_memory_unless_told_otherwise(branch, asked, locked, monkeypatch):
    """What `value_parking.to_host` asks of an NVIDIA card's value, the card doubled."""
    to_host = _side(branch).module("strategies.value_parking").to_host
    if branch == "triton":
        value = SimpleNamespace(device=SimpleNamespace(kind="cuda"), to_host=lambda *, pinned: ("host", pinned))
        assert to_host(value, **asked) == ("host", locked)
        return
    import torch

    class OnCard(torch.Tensor):
        device = SimpleNamespace(type="cuda")

        def to(self, *args, **kwargs):
            return self.as_subclass(torch.Tensor).clone()
    asked_for, real = [], torch.empty_like

    def empty_like(value, *, pin_memory=False, **kwargs):
        asked_for.append(pin_memory)
        return real(value.as_subclass(torch.Tensor), **kwargs)
    monkeypatch.setattr(torch, "empty_like", empty_like)
    plain = torch.arange(6.0).view(2, 3).t()
    held = to_host(plain.as_subclass(OnCard), **asked)
    assert asked_for == ([True] if locked else []) and torch.equal(held.as_subclass(torch.Tensor), plain)
    assert held.is_contiguous() or not locked, "a transposed value waits dense"


# -- what is refused ---------------------------------------------------------------------------------


def test_nothing_that_runs_on_the_whole_op_is_put_inside_a_stretch(place):
    _, strategy, spec = _streamed(place)
    piece = strategy._installed_pieces[COMPONENT][1]
    register = piece.register_triton_interceptors if place[0] == "triton" else piece.register_op_interceptors
    with pytest.raises(RuntimeError, match="would run on slices inside the stretch"):
        register({"aten::gelu": lambda *a: None})
    register({"aten::conv2d": lambda *a: None})
    with pytest.raises(RuntimeError, match="the plan tiles"):
        piece.register_op_uid_interceptors({CHAIN[1]: lambda *a: None}, planned=[CHAIN[1]])
    piece.register_op_uid_interceptors({CHAIN[1]: lambda *a: None})      # derived from the whole graph: left out
    assert CHAIN[1] not in (getattr(piece._holder, "_op_uid_interceptors", None) or {})
    assert piece.drop_op_uid_interceptors([CHAIN[1]]) == 0


def test_a_stretch_is_one_piece_of_a_streamed_component_or_is_refused(place):
    base, strategy, spec = _streamed(place)
    host = _side(place[0]).module("core.module.operation_split_host")
    dag = _cut(_executor(place))
    record = {**spec.to_dict(), "last_op": CHAIN[2]}
    strategy.context.layer_host_staged = {COMPONENT: [record]}
    with pytest.raises(RuntimeError, match="not one of its pieces"):
        strategy._host_stage_stretches(COMPONENT, base, dag, [[s[0], s[-1]] for s in (HEAD, CHAIN, TAIL)], [None] * 3)
    with pytest.raises(RuntimeError, match="not this graph's"):
        host.HostStagedPiece(dag, SimpleNamespace(_dag={"segment_index": 1}), record, None)
    with pytest.raises(ValueError, match="unknown field.*surprise"):
        host.HostStagedSpec.from_dict({**spec.to_dict(), "surprise": 1})
    assert host.HostStagedSpec.from_dict(spec.to_dict()) == spec


def test_a_component_run_whole_refuses_a_stretch_staged_from_the_host(branch):
    splitter = _side(branch).module("core.module.operation_splitter").OperationSplitter
    plan = OperationSplitPlan(COMPONENT)
    assert plan.is_empty()
    plan.host_staged_chains.append({"first_op": CHAIN[0], "last_op": CHAIN[-1], "op_uids": CHAIN})
    assert not plan.is_empty()
    with pytest.raises(RuntimeError, match="only LayerStreamingStrategy runs them"):
        splitter(plan).register_into_graph_executor(SimpleNamespace())


def test_a_stretch_whose_op_is_dropped_leaves_the_plan():
    plan = OperationSplitPlan(COMPONENT)
    first, second = ({"first_op": u[0], "last_op": u[-1], "op_uids": u} for u in (["a", "b", "c"], ["d", "e"]))
    plan.host_staged_chains += [first, second]
    assert plan.drop_ops({"z"}) == 0 and plan.host_staged_chains == [first, second]
    assert plan.drop_ops({"b", "z"}) == 1 and plan.host_staged_chains == [second]
    assert plan.drop_ops({"d", "e"}) == 1 and plan.is_empty()


# -- the plan ----------------------------------------------------------------------------------------


def _one_op(op_type, args, shapes, kwargs=None, dtype="float16", out="float16"):
    """A graph of one op over inputs t0, t1 ... of `shapes`, and what the planner is told of it."""
    names = list(shapes)
    tensors = {n: {"tensor_id": n, "shape": list(s), "dtype": dtype, "is_input": n != "out"} for n, s in shapes.items()}
    tensors["out"]["dtype"] = out
    dag = {"execution_order": ["op::0"], "tensors": tensors, "input_tensor_ids": names[:-1], "output_tensor_ids": ["out"],
           "ops": {"op::0": {"op_uid": "op::0", "op_type": op_type, "output_tensor_ids": ["out"],
                             "input_tensor_ids": [a["tensor_id"] for a in args if a["type"] == "tensor"],
                             "attributes": {"args": args, "kwargs": kwargs or {}}}}}
    return dag, {n: list(s) for n, s in shapes.items()}, {n: WIDTH[t["dtype"]] for n, t in tensors.items()}


def _t(name):
    return {"type": "tensor", "tensor_id": name}


def _v(value):
    return {"type": "none"} if value is None else {"type": "scalar", "value": value}


def _times_its_rows(shape):
    """x * x.shape[0]: its first axis is not to be cut."""
    dag, shapes, widths = _one_op("aten::mul", [_t("a"), {"type": "symbol", "id": "n", "symbol_id": "n"}],
                                  {"a": shape, "out": shape})
    dag["tensors"]["input::a"] = {**dag["tensors"].pop("a"), "tensor_id": "input::a", "input_name": "a"}
    dag["ops"]["op::0"]["input_tensor_ids"] = dag["input_tensor_ids"] = ["input::a"]
    dag["ops"]["op::0"]["attributes"]["args"][0] = _t("input::a")
    dag["symbolic_context"] = {"symbols": {"n": {"source": "input::a::dim_0", "trace_value": shape[0],
                                               "constraints": {}}}}
    shapes["input::a"], widths["input::a"] = shapes.pop("a"), widths.pop("a")
    return dag, shapes, widths


def _planned(branch, graph, budget, **kw):
    host = _side(branch).module("core.module.operation_split_host")
    dag, shapes, widths = graph
    return host, host.plan_host_staged_stretch(dag, 0, 0, shapes, widths, lambda uid: 0, budget, **kw)


@pytest.mark.parametrize("op_type, one, two, axis", [
    ("aten::add", [35, 6, 256, 576], [1, 6, 256, 576], 0), ("aten::mul", [24744, 2816], [24744, 1], 0),
    ("aten::mul", [1, 512, 64], [512, 1], 1), ("aten::add", [1, 1, 64, 8], [1, 1, 64, 8], 2)])
def test_a_broadcast_operand_is_read_whole_where_it_does_not_carry_the_cut(branch, op_type, one, two, axis):
    graph = _one_op(op_type, [_t("a"), _t("b")], {"a": one, "b": two, "out": one})
    need = 2 * (2 * int(np.prod(one)) + int(np.prod(two)))
    host, spec = _planned(branch, graph, need // 3)
    assert isinstance(spec, host.HostStagedSpec), spec.message()
    assert spec.split_axis == axis and spec.num_slices >= 3 and spec.peak_device_bytes <= need // 3
    assert -(-spec.total_extent // spec.slice_len) == spec.num_slices
    from_end = len(one) - axis
    carries = len(two) >= from_end and two[-from_end] == one[axis]
    assert spec.sliced_input_tids == (["a", "b"] if carries else ["a"])
    price = host.price_host_staged_split(spec)
    assert price["transit_bytes"] == 0 and price["h2d_bytes"] == 2 * (int(np.prod(one)) + int(np.prod(two)))
    assert price["d2h_bytes"] == 2 * int(np.prod(one)) and price["device_bytes"] == spec.peak_device_bytes
    _, pageable = _planned(branch, graph, need // 3, pinned=False)
    assert host.price_host_staged_split(pageable)["transit_bytes"] == pageable.max_slice_bytes > 0


def _chain_of(shape, widths):
    """silu after silu, the value `v<n>` of element width `widths[n]`: v0 is read, the last one is given back."""
    names = [f"v{n}" for n in range(len(widths))]
    tensors = {n: {"tensor_id": n, "shape": list(shape), "is_input": n == "v0"} for n in names}
    ops = {f"op::{n}": {"op_uid": f"op::{n}", "op_type": "aten::silu", "input_tensor_ids": [a],
                        "output_tensor_ids": [b], "attributes": {"args": [_t(a)], "kwargs": {}}}
           for n, (a, b) in enumerate(zip(names, names[1:]))}
    return ({"execution_order": list(ops), "tensors": tensors, "input_tensor_ids": names[:1], "ops": ops,
             "output_tensor_ids": names[-1:]}, {n: list(shape) for n in names}, dict(zip(names, widths)))


def test_an_intermediate_counts_until_its_last_reader_and_no_further(branch):
    """v0 -> v1 -> v2 -> v3 -> v4: the input stays to the end of the slice, two of the others live at a time."""
    plan = _side(branch).module("core.module.operation_split_host").plan_host_staged_stretch
    dag, shapes, widths = _chain_of([6, 10], [2, 4, 8, 4, 2])
    row = 10 * (2 + 4 + 8)                                  # v0 with v1 and v2, or with v2 and v3: the fullest op
    spec = plan(dag, 0, 3, shapes, widths, lambda uid: 0, 2 * row)
    assert spec.op_uids == list(dag["ops"]) and (spec.slice_len, spec.num_slices) == (2, 3)
    assert spec.peak_device_bytes == 2 * row


@pytest.mark.parametrize("batch, axis, budget, dense", [(2, 1, 100, False), (1, 1, 100, True), (6, 0, 200, True),
                                                       (2, 1, 1000, True)],
                         ids=["inner_axis", "batch_of_one", "outermost_axis", "one_slice"])
def test_the_price_says_the_buffer_the_run_allocates(branch, batch, axis, budget, dense, monkeypatch):
    """Page-locked values: a slice that is not one run of bytes crosses the buffer all the same."""
    shape = [batch, 12, 4]
    graph = (_times_its_rows(shape) if axis == 1 and batch > 1
             else _one_op("aten::silu", [_t("a")], {"a": shape, "out": shape}))
    host, spec = _planned(branch, graph, budget)
    assert isinstance(spec, host.HostStagedSpec), spec.message()
    assert (spec.split_axis, spec.pinned, spec.num_slices == 1) == (axis, True, budget == 1000)
    transit = host.price_host_staged_split(spec)["transit_bytes"]
    assert transit == (0 if dense else spec.max_slice_bytes) and spec.max_slice_bytes > 0
    # the values as the card's own page-locked memory would hold them
    monkeypatch.setattr(host, "is_parked", lambda v, device: v is not part)
    monkeypatch.setattr(host, "to_device", lambda v, device: v)
    parked = _side(branch).put(np.ones(shape), "float16", "cpu")
    _locked(host, branch, monkeypatch)
    stage = host._HostTransitStage("cuda:0", spec.max_slice_bytes)
    window, part = parked.narrow(axis, 0, spec.slice_len), None
    part = stage.stage_to_device(window)
    stage.copy_from_device(part, window)
    assert stage.buffer_bytes == transit


def _locked(host, mode, monkeypatch):
    """Every host tensor answers that its pages are locked, and a card is there to read them."""
    if mode == "triton":
        monkeypatch.setattr(Tensor, "is_pinned", property(lambda self: True))
        return
    import torch
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, *a: True)
    if not torch.cuda.is_available():
        real = torch.empty
        monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **k: real(*a, **k))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def test_the_weights_of_a_stretch_take_their_share_of_the_budget(branch):
    """A budget that holds every row holds one at a time once the stretch's weights are counted."""
    dag, shapes, widths = _one_op("aten::silu", [_t("a")], {"a": [4, 8], "out": [4, 8]})
    host = _side(branch).module("core.module.operation_split_host")
    bare, heavy = (host.plan_host_staged_stretch(dag, 0, 0, shapes, widths, lambda uid: w, 128) for w in (0, 90))
    assert (bare.num_slices, bare.weight_bytes) == (1, 0)
    assert heavy.num_slices > 2 and heavy.weight_bytes == 90 and heavy.peak_device_bytes + 90 <= 128
    no = host.plan_host_staged_stretch(dag, 0, 0, shapes, widths, lambda uid: 120, 128)
    assert isinstance(no, host.HostStagedRefusal) and no.required_bytes > 128


X, Y = {"a": [4, 8]}, {"a": [4, 8], "b": [4, 8]}
SPELLINGS = [
    *((f"aten::{n}", [_t("a")], X, {}) for n in ("silu", "gelu", "leaky_relu", "relu", "sigmoid", "tanh", "sin", "cos", "neg",
                                               "abs", "exp", "rsqrt", "sqrt", "reciprocal", "clone", "contiguous")),
    ("aten::pow", [_t("a"), _v(2)], X, {}), ("aten::pow", [_v(2), _t("a")], X, {}),
    ("aten::clamp", [_t("a"), _v(0), _v(1)], X, {}), ("aten::clamp", [_t("a"), _v(None), _v(1)], X, {}),
    ("aten::clamp", [_t("a"), _t("b"), _t("c")], {**X, "b": [], "c": []}, {}), ("aten::clamp_min", [_t("a"), _v(0.0)], X, {}),
    ("aten::masked_fill", [_t("a"), _t("b"), _v(0)], Y, {}), ("aten::where", [_t("a"), _t("b"), _t("c")], {**Y, "c": []}, {}),
    ("aten::add", [_t("a"), _t("b")], Y, {"alpha": _v(2)}), ("aten::sub", [_t("a"), _v(1), _v(1)], X, {}),
    ("aten::rsub", [_t("a"), _v(1), _v(1)], X, {}), ("aten::div", [_t("a"), _t("b")], Y, {}),
    ("aten::div", [_t("a"), _v(2)], X, {"rounding_mode": _v("trunc")}),
    ("aten::clone", [_t("a")], X, {"memory_format": {"type": "memory_format", "value": "contiguous_format"}}),
    ("aten::_to_copy", [_t("a")], X, {"dtype": {"type": "dtype", "value": "float32"}}),
    ("aten::to", [_t("a"), {"type": "device", "value": "cuda:0"}, {"type": "dtype", "value": "float32"}], X, {})]


@pytest.mark.parametrize("op_type, args, shapes, kwargs", SPELLINGS, ids=[f"{i}-{s[0][6:]}" for i, s in enumerate(SPELLINGS)])
def test_every_spelling_of_a_one_pass_op_is_cut(branch, op_type, args, shapes, kwargs):
    graph = _one_op(op_type, args, {**shapes, "out": [4, 8]}, kwargs)
    host, spec = _planned(branch, graph, 100)
    assert isinstance(spec, host.HostStagedSpec), spec.message()
    assert host.can_split_host_staged(op_type, graph[0]["ops"]["op::0"], graph[1])


@pytest.mark.parametrize("op_type, args, shapes, kwargs, budget, reason", [
    ("aten::softmax", [_t("a"), _v(-1)], X, {}, 100, "not a one-pass elementwise op"),
    ("custom::moe_fused", [_t("a")], X, {}, 100, "not a one-pass elementwise op"),
    ("custom::rms_norm", [_t("a")], X, {"epsilon": _v(1e-5)}, 100, "its weight is no tensor"),
    ("aten::mul", [_t("a"), {"type": "unknown"}], X, {}, 100, "its argument '1' is of no kind a slice can read"),
    ("aten::div", [_t("a"), _v(2)], X, {"rounding_mode": _v("up")}, 100, "its rounding_mode is 'up'"),
    ("aten::silu", [_t("a")], X, {}, 10, "one entry of the cut axis is over the budget")])
def test_what_is_not_cut_is_refused_with_its_name_and_its_bytes(branch, op_type, args, shapes, kwargs, budget, reason):
    host, no = _planned(branch, _one_op(op_type, args, {**shapes, "out": [4, 8]}, kwargs), budget)
    assert isinstance(no, host.HostStagedRefusal) and no.reason == reason
    assert (no.op_uid, no.op_type, no.budget_bytes) == ("op::0", op_type, budget) and no.required_bytes > budget
    for part in ("ZERO FALLBACK", "op::0", op_type, reason, f"required={no.required_bytes}", f"budget={budget}"):
        assert part in no.message()


def test_the_axis_a_length_is_read_from_is_not_cut(branch):
    """x * x.shape[0]: a slice would read its own length, so the other axis is the one cut."""
    host, spec = _planned(branch, _times_its_rows([8, 4]), 100)
    assert isinstance(spec, host.HostStagedSpec) and spec.split_axis == 1


def test_the_planner_is_told_every_shape_and_a_real_range(branch):
    dag, shapes, widths = _one_op("aten::silu", [_t("a")], {**X, "out": [4, 8]})
    plan = _side(branch).module("core.module.operation_split_host").plan_host_staged_stretch
    with pytest.raises(ValueError, match=r"ops 0\.\.1 of 1"):
        plan(dag, 0, 1, shapes, widths, lambda uid: 0, 100)
    with pytest.raises(RuntimeError, match="no element width given for tensor 'a'"):
        plan(dag, 0, 0, shapes, {"out": 2}, lambda uid: 0, 100)



# -- every other one-pass op: real ATen writings, whole and in slices, against numpy ------------------

INTEGERS = np.random.default_rng(3)


def _whole_numbers(*shape):
    """Small integers: a product of them is exact in float16, whatever kernel adds it up."""
    return INTEGERS.integers(-3, 4, shape).astype(np.float32)


def _reals(*shape):
    return INTEGERS.standard_normal(shape).astype(np.float32)


def _ref_norm(x, axes, eps, *, weight=None, bias=None, rms=False):
    mean = 0.0 if rms else x.mean(axes, keepdims=True)
    out = (x - mean) / np.sqrt((np.square(x - mean)).mean(axes, keepdims=True) + eps)
    return out * (1 if weight is None else weight) + (0 if bias is None else bias)


def _ref_native_layer_norm(x, shape, weight, bias, eps):
    axes = tuple(range(x.ndim - len(shape), x.ndim))
    return (_ref_norm(x, axes, eps, weight=weight, bias=bias), x.mean(axes, keepdims=True),
            1 / np.sqrt(x.var(axes, keepdims=True) + eps))


def _ref_batch_norm(x, weight, bias, mean, var, training, momentum, eps, *_):
    def along(v):
        return v.reshape(1, -1, *[1] * (x.ndim - 2))
    assert training is False
    out = (x - along(mean)) / np.sqrt(along(var) + eps)
    return (out if weight is None else out * along(weight)) + (0 if bias is None else along(bias))


#: how the attention under test reads its K, and where the triangle of its causal flag ends
ATTENTION = {"k_last": False, "v_last": False, "corner": True}


def _ref_attention(q, k, v, mask=None, dropout=0.0, is_causal=False, *_, scale=None, attn_mask=None, **__):
    k = np.swapaxes(k, -1, -2) if ATTENTION["k_last"] else k
    v = np.swapaxes(v, -1, -2) if ATTENTION["v_last"] else v
    groups = q.shape[-3] // k.shape[-3]
    k, v = (np.repeat(t, groups, axis=-3) for t in (k, v))
    score = q @ np.swapaxes(k, -1, -2) * (scale or 1 / np.sqrt(q.shape[-1]))
    mask = attn_mask if mask is None else mask
    if is_causal:
        assert mask is None
        rows, keys = score.shape[-2:]
        mask = np.tril(np.ones((rows, keys), bool), keys - rows if ATTENTION["corner"] else 0)
    if mask is not None:
        score = np.where(mask, score, -np.inf) if mask.dtype == bool else score + mask
    score = np.exp(score - score.max(-1, keepdims=True))
    return score / score.sum(-1, keepdims=True) @ v


def _ref_efficient(q, k, v, mask=None, _log_sums=False, dropout=0.0, is_causal=False, *_, scale=None, **kw):
    return _ref_attention(q, k, v, mask, dropout, is_causal, scale=scale, **kw), np.zeros((*q.shape[:2], 0), np.float32)


def _ref_shuffle(x, r):
    *batch, c, h, w = x.shape
    x = x.reshape(-1, c // r ** 2, r, r, h, w).transpose(0, 1, 4, 2, 5, 3)
    return x.reshape(*batch, c // r ** 2, h * r, w * r)


def _ref_scatter(x, dim, index, src):
    out = x.copy()
    np.put_along_axis(out, index.astype(np.int64), src, dim)
    return out


def _ref_slice(x, dim=0, start=None, end=None, step=1):
    return x[(slice(None),) * (dim % x.ndim) + (slice(start, end, step),)]


def _ref_flatten(x, start=0, end=-1):
    start, end = start % x.ndim, end % x.ndim
    return x.reshape(*x.shape[:start], -1, *x.shape[end + 1:])


def _ref_squeeze(x, dim):
    gone = [d % x.ndim for d in ([dim] if isinstance(dim, int) else dim)]
    return x.reshape([n for a, n in enumerate(x.shape) if a not in gone or n != 1])


def _ref_addmm(x, one, two, beta=1, alpha=1):
    return beta * x + alpha * (one @ two)


def _ref_gelu(x, approximate="none"):
    assert approximate == "tanh"
    return _gelu_tanh(x, "tanh")


def _ref_residual(x, residual, weight, epsilon):
    return _ref_norm(x + residual, (-1,), epsilon, weight=weight, rms=True), x + residual


REFERENCE = {
    "aten::silu": lambda x: x / (1 + np.exp(-x)), "aten::mul": lambda a, b: a * b, "aten::neg": lambda x: -x,
    "aten::mm": np.matmul, "aten::matmul": np.matmul, "aten::bmm": np.matmul,
    "aten::linear": lambda x, w, b=None: x @ w.T + (0 if b is None else b),
    "aten::addmm": _ref_addmm, "aten::baddbmm": _ref_addmm,
    "aten::embedding": lambda w, i, *_: w[i.astype(np.int64)],
    "aten::rms_norm": lambda x, shape, w, eps: _ref_norm(x, tuple(range(-len(shape), 0)), eps, weight=w, rms=True),
    "custom::rms_norm": lambda x, w, epsilon: _ref_norm(x, (-1,), epsilon, weight=w, rms=True),
    "custom::residual_rms_norm_fused": _ref_residual,
    "custom::swiglu_fused": lambda gate, up: gate / (1 + np.exp(-gate)) * up,
    "custom::geglu_fused": lambda gate, up, approximate="none": _ref_gelu(gate, approximate) * up,
    "aten::layer_norm": lambda x, shape, w, b, eps, *_: _ref_native_layer_norm(x, shape, w, b, eps)[0],
    "aten::native_layer_norm": _ref_native_layer_norm, "aten::batch_norm": _ref_batch_norm,
    "aten::native_batch_norm": lambda x, w, b, rm, rv, *a: (_ref_batch_norm(x, w, b, rm, rv, *a),
                                                          np.zeros(0, np.float32), np.zeros(0, np.float32)),
    "aten::scaled_dot_product_attention": _ref_attention, "aten::_scaled_dot_product_efficient_attention": _ref_efficient,
    "aten::pixel_shuffle": _ref_shuffle, "aten::scatter": _ref_scatter,
    "aten::view": lambda x, size: x.reshape(size), "aten::reshape": lambda x, shape: x.reshape(shape),
    "aten::_unsafe_view": lambda x, size: x.reshape(size), "aten::flatten": _ref_flatten,
    "aten::unsqueeze": np.expand_dims, "aten::squeeze": _ref_squeeze, "aten::permute": np.transpose,
    "aten::transpose": np.swapaxes, "aten::t": np.transpose, "aten::slice": _ref_slice,
    "aten::select": lambda x, dim, index: np.take(x, index, dim),
    "aten::expand": lambda x, size, *_: np.broadcast_to(x, [n if s == -1 else s for s, n in zip(
        size, [1] * (len(size) - x.ndim) + list(x.shape))]),
    "aten::alias": lambda x: x, "aten::detach": lambda x: x,
    "aten::view_as_complex": lambda x: x[..., 0] + 1j * x[..., 1],
    "aten::view_as_real": lambda x: np.stack([x.real, x.imag], -1)}
VIEWS = {"aten::view", "aten::reshape", "aten::_unsafe_view", "aten::flatten", "aten::unsqueeze", "aten::squeeze",
         "aten::permute", "aten::transpose", "aten::t", "aten::slice", "aten::select", "aten::expand", "aten::alias",
         "aten::detach", "aten::view_as_complex", "aten::view_as_real"}
WIDTH |= {"int64": 8, "bool": 1, "complex64": 8, "complex32": 4}


def _reference_kernel(fn):
    """`fn` as a host kernel of the Triton branch; what it makes has the dtype of its first float operand."""
    def run(*args, **kwargs):
        def read(a):
            if not hasattr(a, "host_view"):
                return a
            a = a.contiguous().host_view()
            return a.astype(np.float32) if a.dtype.kind == "f" else a
        held = [a.contiguous().host_view().dtype for a in args if hasattr(a, "host_view")]
        width = next(str(d) for d in held if d.kind == "f")
        out = fn(*map(read, args), **{k: read(v) for k, v in kwargs.items()})
        return tuple(_nbx(np.ascontiguousarray(o), width) for o in out) if isinstance(out, tuple) else _nbx(
            np.ascontiguousarray(out), width)
    return run


def _op(kind, *args, kw=None, attrs=None, out=None):
    """One op of a net: a name for a tensor, anything else for a value. `out`: its first output's name."""
    return SimpleNamespace(kind=kind, args=args, kw=kw or {}, attrs=attrs or {}, out=out)


class _Net:
    """Two ends (x * 1 before, the last value * 1 after) and the ops of the test between them, each its own piece.
    `before`: ops of the first piece, whose values the chain is fed."""

    def __init__(self, inputs, params, ops, dtype, outputs=(), before=()):
        self.inputs, self.params, self.dtype = inputs, params, dtype
        self.tensors, self.ops, self.values = {}, {}, {}
        for n, v in inputs.items():
            self._tensor(f"input::{n}", v, n, is_input=True, input_name=n)
        for n, v in params.items():
            self._tensor(f"param::{n}", v, n, is_parameter=True, weight_name=n)
        first = next(n for n, v in inputs.items() if v.dtype.kind == "f")
        self.names[first] = self._add(_op("aten::mul", first, 1.0, out="head"))[0]
        self.values[self.names[first]] = inputs[first]
        self.first = 1 + len(before)
        for op in before:
            self._add(op)
        self.chain = [self._add(op)[1] for op in ops]
        last = next((o.out for o in reversed(ops) if o.out in outputs), None) or "last"
        self.names["last"] = self.ops[self.chain[-1]]["output_tensor_ids"][0]
        end = self._add(_op("aten::mul", last, 1.0, out="end"))[0]
        self.outputs = {"end": end, **{n: self.names[n] for n in outputs}}
        for n, t in self.outputs.items():
            self.tensors[t]["output_name"] = n
        self.want = {n: self.values[t] for n, t in self.outputs.items()}

    names = property(lambda self: self.__dict__.setdefault("_names", {}))

    def _tensor(self, tid, value, name, **kw):
        kind = {"f": self.dtype, "i": "int64", "b": "bool", "c": "complex64"}[value.dtype.kind]
        self.tensors[tid] = {"tensor_id": tid, "shape": list(value.shape), "dtype": kind, "device": "cpu",
                             "is_parameter": False, "is_input": False, "weight_name": None, "input_name": None,
                             "output_name": None, "symbolic_shape": {"dims": list(value.shape),
                                                                     "concrete": list(value.shape)}, **kw}
        self.values[tid], self.names[name] = value, tid

    def _add(self, op):
        uid = f"{op.kind.replace('::', '.')}::{sum(o['op_type'] == op.kind for o in self.ops.values())}"

        def said(a):
            if isinstance(a, str) and a in self.names:
                return _t(self.names[a])
            return {"type": "list", "value": a} if isinstance(a, list) else {"type": "scalar", "value": a}

        def read(a):
            return self.values[self.names[a]] if isinstance(a, str) and a in self.names else a
        args, kw = [said(a) for a in op.args], {k: said(v) for k, v in op.kw.items()}
        made = REFERENCE[op.kind](*map(read, op.args), **{k: read(v) for k, v in op.kw.items()})
        made = made if isinstance(made, tuple) else (made,)
        outs = [f"{uid}::out_{i}" for i in range(len(made))]
        for i, (tid, value) in enumerate(zip(outs, made)):
            self._tensor(tid, value, op.out if op.out and not i else tid, producer_op_uid=uid, output_index=i)
        self.names["last"] = outs[0]
        self.ops[uid] = {"op_uid": uid, "op_type": op.kind, "output_tensor_ids": outs,
                         "input_tensor_ids": [a["tensor_id"] for a in (*args, *kw.values()) if a["type"] == "tensor"],
                         "attributes": {"args": args, "kwargs": kw, **op.attrs}}
        return outs[0], uid

    def dag(self):
        # a copy: the engine folds a weight's transpose into its reader at load, in the ops it was given
        return copy.deepcopy({"component_name": COMPONENT, "format": "tensor_dag", "version": "0.1", "torch_dtype": self.dtype,
                "tensors": self.tensors, "ops": self.ops, "execution_order": list(self.ops),
                "input_tensor_ids": [f"input::{n}" for n in self.inputs], "output_tensor_ids": list(self.outputs.values()),
                "symbolic_context": {"symbols": {}, "expressions": {}}})

    def executor(self, place):
        net = self

        class Executor(_Executor):
            def load_weights(self, nbx_path, component, *args, **kwargs):
                held = {t.get("weight_name") for t in self._dag["tensors"].values()} - {None}
                self._weights = {n: _side(self.mode).put(net.params[n], net.dtype, self.device) for n in held}
                self._weights_loaded, self._weights_bound = True, False
                if self.mode == "triton" and str(self.device) == "cpu":
                    self.register_triton_interceptors(
                        {k: _reference_kernel(fn) for k, fn in REFERENCE.items() if k not in VIEWS})
        mode, device, dtype = place
        ex = Executor(family="vae", vendor="nvidia", arch="volta", device=device, dtype=dtype, mode=mode,
                      vendor_profile="volta")
        ex.load_graph_from_dict(self.dag())
        ex._component_name = COMPONENT
        return ex

    def feed(self, place):
        return {n: _side(place[0]).put(v, self.tensors[f"input::{n}"]["dtype"], place[1])
                for n, v in self.inputs.items()}

    def planner(self, dag, mode, **kw):
        """budget -> the plan of the chain."""
        host = _side(mode).module("core.module.operation_split_host")
        order, tensors = dag["execution_order"], dag["tensors"]
        shapes = {t: m["shape"] for t, m in tensors.items()}
        widths = {t: WIDTH[m["dtype"]] for t, m in tensors.items()}

        def stored(uid):
            return sum(int(np.prod(shapes[t])) * widths[t] for t in set(dag["ops"][uid]["input_tensor_ids"])
                       if tensors[t].get("is_parameter"))
        return lambda budget: host.plan_host_staged_stretch(dag, self.first, len(order) - 2, shapes, widths, stored, budget, **kw)


def _only(mode, cut, monkeypatch):
    """The planner tries this one cut of the chain's first op."""
    if cut is not None:
        host = _side(mode).module("core.module.operation_split_host")
        monkeypatch.setattr(host, "_axes_of", lambda *a: [cut])


def _few_at_a_time(plan, host, banded=False):
    """The chain cut in three slices at the least, the last a shorter one where its length allows it."""
    whole = plan(1 << 40)
    assert isinstance(whole, host.HostStagedSpec), whole.message()
    high = whole.peak_device_bytes + whole.weight_bytes
    found = [s for s in map(plan, range(high // 64, high + 1, max(1, high // 64)))
             if isinstance(s, host.HostStagedSpec) and s.op_uids == whole.op_uids and bool(s.banded_tids) == banded]
    assert found, f"no smaller budget holds {whole.op_uids}: {plan(high - 1)}"
    uneven = [s for s in found if s.num_slices > 2 and s.total_extent % s.slice_len]
    return whole, (uneven or [s for s in found if s.num_slices > 1] or found)[-1]


def _container(path, params, dtype, ties=()):
    """The least of a container a band is read from: one shard and its index."""
    import json
    import struct
    held, at, header = [], 0, {}
    for n, v in params.items():
        held.append(v.astype(dtype).tobytes())
        header[n] = {"dtype": {"float16": "F16", "float32": "F32"}[dtype], "shape": list(v.shape),
                     "data_offsets": [at, at + len(held[-1])]}
        at += len(held[-1])
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    (path / "manifest.json").write_text(json.dumps({"model_name": path.name}))
    (path / "topology.json").write_text(json.dumps({"components": {COMPONENT: {"tied_weights": [
        dict(param=p, source_component=COMPONENT, source_weight=w) for p, w in ties]}}}))
    folder = path / "components" / COMPONENT
    (folder / "weights").mkdir(parents=True)
    (folder / "weights" / "one.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"".join(held))
    (folder / "weights_index.json").write_text(json.dumps(
        {"tensors": {n: {"shard": "one.safetensors"} for n in params}}))
    return str(path)


def _in_slices(net, place, spec, base, dag, nbx_path="<no container: weights come from the test>"):
    """The net's three pieces through the loop's own door."""
    streaming = _side(place[0]).module("strategies.layer_streaming").LayerStreamingStrategy

    class Strategy(streaming):
        def _nbx_path(self, component_name):
            return nbx_path
    order = dag["execution_order"]
    end = order.index(spec.last_op) + 1
    pieces = (order[:net.first], order[net.first:end], order[end:])
    ctx = SimpleNamespace(
        get_device=lambda _c: place[1], component_executors={COMPONENT: base}, topology={"components": {COMPONENT: {}}},
        layer_segments={COMPONENT: [[s[0], s[-1]] for s in pieces]}, layer_graphs={COMPONENT: graph_fingerprint(dag)},
        layer_moe={}, layer_host_staged={COMPONENT: [spec.to_dict()]}, layer_chunks={}, layer_swapped=[],
        layer_swapped_pinned={}, layer_resident={})
    strategy = Strategy(ctx, "layer_streaming")
    outs = [strategy.execute_component(COMPONENT, "loop", net.feed(place)) for _ in range(2)]
    return [{n: _numpy(o[n]) for n in net.outputs} for o in outs]


def _staged_as_whole(net, place, monkeypatch, *, cut=None, ops=None, exact=False, path=None):
    """The net whole, in slices, and by numpy: one answer. Gives the plan it ran."""
    mode = place[0]
    base = net.executor(place)
    dag = _cut(base)
    host = _side(mode).module("core.module.operation_split_host")
    _only(mode, cut, monkeypatch)
    plan = net.planner(dag, mode)
    _, spec = _few_at_a_time(plan, host, banded=path is not None)
    assert len(spec.op_uids) == (len(dag["execution_order"]) - net.first - 1 if ops is None else ops), spec.op_uids
    whole = net.executor(place)
    whole.load_weights(None, COMPONENT)
    whole = {n: _numpy(v) for n, v in whole.run(net.feed(place)).items() if n in net.outputs}
    near = dict(rtol=0, atol=0) if exact else (dict(rtol=2e-2, atol=1e-2) if net.dtype == "float16"
                                               else dict(rtol=1e-5, atol=1e-5))
    by_hand = near if exact or net.dtype == "float16" else dict(rtol=1e-4, atol=1e-4)
    for got in _in_slices(net, place, spec, base, dag, *([path] if path else [])):
        for n, want in whole.items():
            np.testing.assert_allclose(want, net.want[n], **by_hand, err_msg=f"{n}, whole against numpy")
            np.testing.assert_allclose(got[n], want, **near, err_msg=f"{n}, slices against whole")
    return spec


def _triton_card(place):
    return place[0] == "triton" and place[1] != "cpu"


W, R = _whole_numbers, _reals
# A bias of its own per row has 4 rows: nbxtensor refuses more of them on a card by name, cut or not.
PRODUCTS = {
    "mm_rows": (dict(x=W(11, 8)), dict(w=W(8, 6)), [_op("aten::mm", "x", "w")], (0, 1)),
    "mm_of_a_transposed_weight": (dict(x=W(11, 8)), dict(w=W(6, 8)),
                                  [_op("aten::t", "w", out="turned"), _op("aten::mm", "x", "turned")], (0, 1)),
    "matmul_rows": (dict(x=W(2, 11, 8)), dict(w=W(8, 6)), [_op("aten::matmul", "x", "w")], (1, 1)),
    "matmul_batch": (dict(x=W(7, 3, 8), y=W(7, 8, 5)), {}, [_op("aten::matmul", "x", "y")], (0, 1)),
    "matmul_columns": (dict(x=W(2, 3, 8), y=W(2, 8, 11)), {}, [_op("aten::matmul", "x", "y")], (2, 1)),
    "matmul_broadcast_batch": (dict(x=W(7, 1, 3, 8), y=W(5, 8, 4)), {}, [_op("aten::matmul", "x", "y")], (0, 1)),
    "bmm": (dict(x=W(7, 3, 8), y=W(7, 8, 5)), {}, [_op("aten::bmm", "x", "y")], (0, 1)),
    "bmm_rows": (dict(x=W(2, 11, 8), y=W(2, 8, 5)), {}, [_op("aten::bmm", "x", "y")], (1, 1)),
    "linear": (dict(x=W(2, 11, 8)), dict(w=W(6, 8), b=W(6)), [_op("aten::linear", "x", "w", "b")], (1, 1)),
    "linear_no_bias": (dict(x=W(11, 8)), dict(w=W(6, 8)), [_op("aten::linear", "x", "w", None)], (0, 1)),
    "baddbmm_one_row": (dict(x=W(7, 3, 8), s=W(7, 1, 5), y=W(7, 8, 5)), {},
                        [_op("aten::baddbmm", "s", "x", "y", kw=dict(beta=2, alpha=1))], (0, 1)),
    "baddbmm_rows": (dict(x=W(2, 11, 8), s=W(2, 1, 5), y=W(2, 8, 5)), {}, [_op("aten::baddbmm", "s", "x", "y")], (1, 1)),
    "baddbmm_whole_self": (dict(x=W(2, 11, 8), s=W(2, 11, 5), y=W(2, 8, 5)), {},
                           [_op("aten::baddbmm", "s", "x", "y")], (1, 1)),
    **{f"addmm_{'x'.join(map(str, s)) or 'scalar'}_{'rows' if a == 0 else 'columns'}": (
        dict(x=W(n, 8), s=W(*s), w=W(8, 7)), {}, [_op("aten::addmm", "s", "x", "w", kw=dict(beta=0.5, alpha=2.0))],
        (a, 1)) for n, s in ((11, (7,)), (4, (4, 7)), (11, (1, 7)), (4, (4, 1)), (11, (1, 1))) for a in (0, 1)},
    "addmm_stored": (dict(x=W(11, 8)), dict(s=W(7), w=W(8, 7)), [_op("aten::addmm", "s", "x", "w")], (0, 1))}


@pytest.mark.parametrize("name", PRODUCTS)
def test_a_product_in_slices_is_the_product(place, name, monkeypatch):
    inputs, params, ops, cut = PRODUCTS[name]
    spec = _staged_as_whole(_Net(inputs, params, ops, place[2]), place, monkeypatch, cut=cut, exact=True)
    assert [spec.split_axis, spec.op_class] == [cut[0], "one_pass"]
    assert spec.num_slices > (2 if spec.total_extent > 4 else 1)
    assert spec.weight_bytes == sum(v.size for v in params.values()) * WIDTH[place[2]]


def test_an_embedding_is_cut_along_its_indices(place, monkeypatch):
    net = _Net(dict(x=W(1), i=INTEGERS.integers(0, 9, (2, 11))), dict(w=W(9, 6)),
               [_op("aten::embedding", "w", "i", -1, False, False)], place[2])
    spec = _staged_as_whole(net, place, monkeypatch, cut=(1, 1), exact=True)
    assert spec.sliced_input_tids == ["input::i"] and spec.num_slices > 2 and not spec.banded_tids


BANDS = {
    "mm": (dict(x=W(3, 4)), dict(w=W(4, 95)), [_op("aten::mm", "x", "w")], 1),
    "mm_of_a_transposed_weight": (dict(x=W(3, 4)), dict(w=W(95, 4)),
                                  [_op("aten::t", "w", out="turned"), _op("aten::mm", "x", "turned")], 1),
    "linear": (dict(x=W(2, 3, 4)), dict(w=W(95, 4), b=W(95)), [_op("aten::linear", "x", "w", "b")], 2),
    "matmul": (dict(x=W(2, 3, 4)), dict(w=W(4, 95)), [_op("aten::matmul", "x", "w")], 2),
    "addmm": (dict(x=W(3, 4)), dict(s=W(95), w=W(4, 95)), [_op("aten::addmm", "s", "x", "w")], 1),
    "embedding": (dict(x=W(1), i=INTEGERS.integers(0, 40, (1, 5))), dict(w=W(40, 95)),
                  [_op("aten::embedding", "w", "i", -1, False, False)], 2)}


@pytest.mark.parametrize("name", BANDS)
def test_a_stored_matrix_too_large_for_the_card_is_read_in_bands(place, name, monkeypatch, tmp_path):
    """The weight alone is over the budget: it waits in host RAM and each slice reads the columns it makes."""
    inputs, params, ops, axis = BANDS[name]
    net = _Net(inputs, params, ops, place[2])
    spec = _staged_as_whole(net, place, monkeypatch, exact=True, path=_container(tmp_path, params, place[2]))
    assert spec.split_axis == axis and spec.weight_bytes == 0 and spec.num_slices > 2
    assert len(spec.banded_tids) == len(params)
    assert spec.peak_device_bytes < params["w"].size * WIDTH[place[2]]


def test_a_band_of_a_weight_the_container_does_not_store_is_an_error_that_names_it(place, monkeypatch, tmp_path):
    inputs, params, ops, _ = BANDS["mm"]
    net = _Net(inputs, params, ops, place[2])
    with pytest.raises(RuntimeError, match="stores no weight 'w'"):
        _staged_as_whole(net, place, monkeypatch, path=_container(tmp_path, {"other": params["w"]}, place[2]))


def test_a_band_of_a_tied_weight_is_read_from_the_one_stored(place, tmp_path, monkeypatch):
    inputs, params, ops, _ = BANDS["mm"]
    net = _Net(inputs, params, ops, place[2])
    path = _container(tmp_path, {"stored": params["w"]}, place[2], ties=[("w", "stored")])
    spec = _staged_as_whole(net, place, monkeypatch, exact=True, path=path)
    assert len(spec.banded_tids) == 1


def test_a_band_of_a_weight_quantized_at_its_load_is_an_error_that_names_it(branch, tmp_path):
    inputs, params, ops, _ = BANDS["mm"]
    net = _Net(inputs, params, ops, "float16")
    host = _side(branch).module("core.module.operation_split_host")
    with pytest.raises(RuntimeError, match="weight 'w' is quantized at its load \\(int8\\)"):
        host._banded_on_host(net.dag(), "param::w", SimpleNamespace(quantize_weights="int8", dtype="float16"),
                             _container(tmp_path, params, "float16"), COMPONENT)


def test_a_table_no_band_makes_fit_is_refused_by_its_name(branch):
    params = dict(table=W(4096, 4))
    net = _Net(dict(x=W(1), i=INTEGERS.integers(0, 9, (1, 5))), params,
               [_op("aten::embedding", "table", "i", -1, False, False)], "float16")
    host = _side(branch).module("core.module.operation_split_host")
    no = net.planner(net.dag(), branch)(4096)
    assert isinstance(no, host.HostStagedRefusal) and "table" in no.message(), no
    assert no.required_bytes > 4096


NORMS = {
    "layer_norm": (dict(x=R(2, 11, 8)), dict(w=R(8), b=R(8)), [_op("aten::layer_norm", "x", [8], "w", "b", 1e-5, False)], (1, 1)),
    "layer_norm_bare": (dict(x=R(11, 8)), {}, [_op("aten::layer_norm", "x", [8], None, None, 1e-6, False)], (0, 1)),
    "layer_norm_two_axes": (dict(x=R(7, 6, 4)), dict(w=R(6, 4), b=R(6, 4)),
                            [_op("aten::layer_norm", "x", [6, 4], "w", "b", 1e-5, False)], (0, 1)),
    "native_layer_norm": (dict(x=R(2, 11, 8)), dict(w=R(8), b=R(8)),
                          [_op("aten::native_layer_norm", "x", [8], "w", "b", 1e-5)], (1, 1)),
    "native_layer_norm_no_weight": (dict(x=R(2, 11, 8)), dict(b=R(8)),
                                    [_op("aten::native_layer_norm", "x", [8], None, "b", 1e-5)], (1, 1)),
    "custom_rms_norm": (dict(x=R(1, 11, 6, 8)), dict(w=R(8)), [_op("custom::rms_norm", "x", "w", kw=dict(epsilon=0.3))], (1, 1)),
    "residual_rms_norm": (dict(x=R(1, 11, 8), r=R(1, 11, 8)), dict(w=R(8)),
                          [_op("custom::residual_rms_norm_fused", "x", "r", "w", kw=dict(epsilon=0.3))], (1, 1)),
    "swiglu": (dict(x=R(1, 11, 8), u=R(1, 11, 8)), {}, [_op("custom::swiglu_fused", "x", "u")], (1, 1)),
    "geglu": (dict(x=R(1, 11, 8), u=R(1, 11, 8)), {},
              [_op("custom::geglu_fused", "x", "u", kw=dict(approximate="tanh"))], (1, 1)),
    **{f"{kind}_{'affine' if affine else 'running_only'}_{len(shape)}d": (
        dict(x=R(*shape)), {**(dict(w=R(6), b=R(6)) if affine else {}), "rm": R(6), "rv": np.abs(R(6)) + 0.5},
        [_op(f"aten::{kind}", "x", *(("w", "b") if affine else (None, None)), "rm", "rv", False, 0.1, 1e-5,
             *([True] if kind == "batch_norm" else []))], cut)
       for kind in ("batch_norm", "native_batch_norm") for affine in (True, False)
       for shape, cut in (((11, 6), (0, 1)), ((1, 6, 11, 4), (2, 1)))}}


@pytest.mark.parametrize("name", NORMS)
def test_a_norm_in_slices_is_the_norm(place, name, monkeypatch):
    inputs, params, ops, cut = NORMS[name]
    if ops[0].kind.endswith("_fused") and place[0] == "compiled":
        pytest.skip("only the Triton branch fuses these ops")
    if name == "native_layer_norm_no_weight" and _triton_card(place):
        pytest.skip("nbxtensor's kernel adds a bias only beside a weight, cut or not")
    spec = _staged_as_whole(_Net(inputs, params, ops, place[2]), place, monkeypatch, cut=cut)
    assert spec.split_axis == cut[0] and spec.num_slices > 2


def test_the_rms_norm_of_aten_is_cut_along_a_row(branch, monkeypatch):
    """No engine kernel reads this writing (a container carries `custom::rms_norm`): its plan alone."""
    net = _Net(dict(x=R(2, 12, 8)), dict(w=R(8)), [_op("aten::rms_norm", "x", [8], "w", 1e-2)], "float16")
    _only(branch, (1, 1), monkeypatch)
    spec = net.planner(net.dag(), branch)(16 + 2 * 3 * 2 * 16)
    assert (spec.split_axis, spec.slice_len, spec.weight_bytes) == (1, 3, 16)
    assert spec.cuts == {t: [1, 1] for t in (net.names["head"], net.ops[net.chain[-1]]["output_tensor_ids"][0])}


def test_the_three_outputs_of_a_layer_norm_are_made(place, monkeypatch):
    """The mean and the inverse deviation are read by the component too: one entry a row, cut with it."""
    net = _Net(dict(x=R(2, 11, 8)), dict(w=R(8), b=R(8)), [_op("aten::native_layer_norm", "x", [8], "w", "b", 1e-5)],
               place[2], outputs=("aten.native_layer_norm::0::out_1", "aten.native_layer_norm::0::out_2"))
    if _triton_card(place):
        # nbxtensor's kernel gives the two as one flat list of rows, not in ATen's [2, 11, 1]: no axis to write them on
        with pytest.raises(RuntimeError, match=r"made .*out_1 in \[\d+\], which has no axis 1"):
            _staged_as_whole(net, place, monkeypatch, cut=(1, 1))
        return
    spec = _staged_as_whole(net, place, monkeypatch, cut=(1, 1))
    assert len(spec.host_output_tids) == 3 and spec.num_slices > 2


def _attention(q, k, v, *rest, params=None, efficient=False, k_last=False, v_last=False, cut=(2, 1), corner=True,
               attrs=None, before=(), key="k", **kw):
    kind = "aten::_scaled_dot_product_efficient_attention" if efficient else "aten::scaled_dot_product_attention"
    return SimpleNamespace(inputs=dict(x=q, k=k, v=v, **(params or {})), cut=cut, corner=corner, k_last=k_last, v_last=v_last,
                           before=before,
                           op=_op(kind, "x", key, "v", *rest, kw=kw, attrs=attrs))


TURNED = dict(k_last=True, key="turned", before=[_op("aten::transpose", "k", -1, -2, out="turned")])
MASKED = {"nbx_causal_from_mask": True}
ATTENTIONS = {
    "plain": _attention(R(1, 2, 11, 8), R(1, 2, 5, 8), R(1, 2, 5, 8), None, 0.0, False),
    "batch": _attention(R(7, 2, 3, 8), R(7, 2, 5, 8), R(7, 2, 5, 8), None, 0.0, False, cut=(0, 1)),
    "heads": _attention(R(1, 7, 3, 8), R(1, 7, 5, 8), R(1, 7, 5, 8), None, 0.0, False, cut=(1, 1)),
    "scaled": _attention(R(1, 2, 11, 8), R(1, 2, 5, 8), R(1, 2, 5, 8), None, 0.0, False, scale=0.1),
    "mask_rows": _attention(R(2, 2, 11, 8), R(2, 2, 5, 8), R(2, 2, 5, 8), "m", 0.0, False, params=dict(m=R(2, 1, 11, 5))),
    "mask_one_row": _attention(R(1, 2, 11, 8), R(1, 2, 5, 8), R(1, 2, 5, 8), "m", 0.0, False, params=dict(m=R(1, 1, 1, 5))),
    "mask_two_axes": _attention(R(1, 2, 11, 8), R(1, 2, 5, 8), R(1, 2, 5, 8), "m", 0.0, False, params=dict(m=R(11, 5))),
    "causal": _attention(R(1, 2, 11, 8), R(1, 2, 11, 8), R(1, 2, 11, 8), None, 0.0, True),
    "causal_by_name": _attention(R(1, 2, 11, 8), R(1, 2, 11, 8), R(1, 2, 11, 8), None, 0.0, is_causal=True),
    "causal_after_a_cache": _attention(R(1, 2, 7, 8), R(1, 2, 16, 8), R(1, 2, 16, 8), None, 0.0, True, attrs=MASKED),
    "causal_after_a_cache_by_its_flag": _attention(R(1, 2, 7, 8), R(1, 2, 16, 8), R(1, 2, 16, 8), None, 0.0, True,
                                                   corner=False),
    "causal_batch": _attention(R(7, 2, 5, 8), R(7, 2, 5, 8), R(7, 2, 5, 8), None, 0.0, True, cut=(0, 1)),
    "causal_grouped": _attention(R(1, 6, 11, 8), R(1, 2, 11, 8), R(1, 2, 11, 8), None, 0.0, is_causal=True,
                                 enable_gqa=True),
    "grouped": _attention(R(1, 6, 11, 8), R(1, 2, 5, 8), R(1, 2, 5, 8), None, 0.0, False, enable_gqa=True),
    "k_transposed": _attention(R(1, 2, 11, 8), R(1, 2, 5, 8), R(1, 2, 5, 8), None, 0.0, is_causal=False, **TURNED),
    "k_transposed_causal": _attention(R(1, 2, 11, 8), R(1, 2, 11, 8), R(1, 2, 11, 8), None, 0.0, is_causal=True, **TURNED),
    "k_transposed_square": _attention(R(1, 2, 8, 8), R(1, 2, 8, 8), R(1, 2, 8, 8), None, 0.0, is_causal=True, **TURNED),
    "efficient": _attention(R(1, 2, 11, 8), R(1, 2, 5, 8), R(1, 2, 5, 8), None, False, 0.0, False, efficient=True),
    "efficient_mask": _attention(R(1, 2, 11, 8), R(1, 2, 5, 8), R(1, 2, 5, 8), "m", False, 0.0, False, efficient=True,
                                 params=dict(m=R(1, 1, 11, 5)), scale=0.2),
    "efficient_causal": _attention(R(1, 2, 11, 8), R(1, 2, 11, 8), R(1, 2, 11, 8), None, False, 0.0, True,
                                   efficient=True)}


@pytest.mark.parametrize("name", ATTENTIONS)
def test_an_attention_in_slices_is_the_attention(place, name, monkeypatch):
    case = ATTENTIONS[name]
    for key in ("k_last", "v_last", "corner"):
        monkeypatch.setitem(ATTENTION, key, getattr(case, key))
    if place[0] == "triton":                     # its kernels read the queries as the last keys, mask or flag alike
        monkeypatch.setitem(ATTENTION, "corner", True)
    net = _Net(case.inputs, {}, [case.op], place[2], before=case.before)
    if name in ("grouped", "causal_grouped") and (place[0] == "compiled" or _triton_card(place)):
        # the KV cache alone runs grouped keys (`enable_gqa`), the plain kernel does not, whole or cut: the plan is read
        _only(place[0], case.cut, monkeypatch)
        dag = net.dag()
        dag["ops"][net.chain[0]]["attributes"].update(KNOWN)
        spec = net.planner(dag, place[0])(1 << 20)
        assert spec.cuts[net.names["x"]] == list(case.cut) and net.names["k"] not in spec.sliced_input_tids
        return
    spec = _staged_as_whole(net, place, monkeypatch, cut=case.cut)
    assert spec.split_axis == case.cut[0] and spec.num_slices > 2
    if case.cut[0] == 2:
        assert {net.names["turned" if case.before else "k"], net.names["v"]}.isdisjoint(spec.sliced_input_tids), "K and V are whole in each slice"
        kv = sum(case.inputs[n].size for n in "kv") * WIDTH[place[2]]
        assert spec.peak_device_bytes > kv


#: inputs, params, the ops, the cut asked of the first (None: the planner's), how many of the ops are cut together
FAR = 9223372036854775807
MOVED = {
    "view_splits_another_axis": (dict(x=W(1, 11, 24)), {}, [_op("aten::silu", "x"), _op("aten::view", "last", [1, 11, 4, 6]),
                                 _op("aten::transpose", "last", 1, 2), _op("aten::neg", "last")], (1, 1), 4),
    "view_merges_other_axes": (dict(x=W(11, 4, 6)), {}, [_op("aten::silu", "x"), _op("aten::reshape", "last", [11, 24]),
                               _op("aten::_unsafe_view", "last", [11, 2, 12]), _op("aten::neg", "last")], (0, 1), 4),
    "flatten_past_the_cut": (dict(x=W(1, 11, 4, 6)), {}, [_op("aten::silu", "x"), _op("aten::flatten", "last", 2, 3),
                             _op("aten::neg", "last")], (1, 1), 3),
    "axes_added_and_dropped": (dict(x=W(11, 8)), {}, [_op("aten::silu", "x"), _op("aten::unsqueeze", "last", 0),
                               _op("aten::unsqueeze", "last", -1), _op("aten::squeeze", "last", 0),
                               _op("aten::squeeze", "last", -1), _op("aten::neg", "last")], (0, 1), 6),
    "permuted_and_turned": (dict(x=W(3, 11, 4)), {}, [_op("aten::silu", "x"), _op("aten::permute", "last", [1, 0, 2]),
                            _op("aten::select", "last", 1, 1), _op("aten::t", "last"), _op("aten::neg", "last")], (1, 1), 5),
    "selected_from_the_end": (dict(x=W(3, 11, 4)), {}, [_op("aten::silu", "x"), _op("aten::select", "last", 0, -1),
                              _op("aten::alias", "last"), _op("aten::detach", "last"), _op("aten::neg", "last")], (1, 1), 5),
    "expanded": (dict(x=W(1, 11, 1)), {}, [_op("aten::silu", "x"), _op("aten::expand", "last", [3, 11, 4]),
                 _op("aten::neg", "last")], (1, 1), 3),
    "sliced_by_two_from_the_end": (dict(x=W(11, 10)), {}, [_op("aten::silu", "x"), _op("aten::slice", "last", 1, 0, -2, 2),
                                   _op("aten::neg", "last")], (0, 1), 3),
    "sliced_from_a_negative_start": (dict(x=W(11, 10)), {}, [_op("aten::silu", "x"), _op("aten::slice", "last", 1, -3, FAR, 1),
                                     _op("aten::slice", "last", 0, 0, FAR, 1), _op("aten::neg", "last")], (0, 1), 4),
    "attention_of_split_heads": (dict(x=R(1, 11, 24), k=R(1, 2, 5, 12), v=R(1, 2, 5, 12)), dict(q=W(24, 24)), [
        _op("aten::linear", "x", "q", None), _op("aten::view", "last", [1, 11, 2, 12]), _op("aten::transpose", "last", 1, 2),
        _op("aten::scaled_dot_product_attention", "last", "k", "v", None, 0.0, False), _op("aten::transpose", "last", 1, 2),
        _op("aten::reshape", "last", [1, 11, 24])], (1, 1), 6),
    "pixels_batch": (dict(x=W(7, 8, 3, 2)), {}, [_op("aten::pixel_shuffle", "x", 2)], (0, 1), 1),
    "pixels_rows": (dict(x=W(1, 8, 7, 3)), {}, [_op("aten::silu", "x"), _op("aten::pixel_shuffle", "last", 2),
                    _op("aten::neg", "last")], (2, 1), 3),
    "pixels_first_rows": (dict(x=W(1, 9, 7, 2)), {}, [_op("aten::pixel_shuffle", "x", 3)], (2, 3), 1),
    "pixels_first_rows_seen_flat": (dict(x=W(1, 9, 7, 2)), {}, [_op("aten::pixel_shuffle", "x", 3),
                                    _op("aten::view", "last", [1, 21, 6]), _op("aten::neg", "last")], (2, 3), 3),
    "pixels_columns": (dict(x=W(1, 8, 2, 7)), {}, [_op("aten::silu", "x"), _op("aten::pixel_shuffle", "last", 2)], (3, 1), 2),
    "scatter_a_number": (dict(x=W(2, 11, 8), i=INTEGERS.integers(0, 8, (2, 11, 1))), {},
                         [_op("aten::scatter", "x", -1, "i", 1.0)], (1, 1), 1),
    "scatter_a_tensor": (dict(x=W(11, 8), i=INTEGERS.permuted(np.tile(np.arange(8), (11, 1)), axis=1)[:, :3], s=W(11, 3)),
                         {}, [_op("aten::scatter", "x", 1, "i", "s")], (0, 1), 1)}


@pytest.mark.parametrize("name", MOVED)
def test_a_value_moved_beside_the_cut_axis_stays_in_the_chain(place, name, monkeypatch):
    inputs, params, ops, cut, count = MOVED[name]
    spec = _staged_as_whole(_Net(inputs, params, ops, place[2]), place, monkeypatch, cut=cut, ops=count)
    assert (spec.split_axis, spec.num_slices > 2) == (cut[0], True)


@pytest.mark.parametrize("name, inputs, params, ops, refused", [
    ("view", dict(x=W(1, 16, 16)), {}, [_op("aten::silu", "x"), _op("aten::view", "last", [4, 16, 4])], (1, 2)),
    ("view_linear", dict(x=W(2, 8, 4)), dict(w=W(5, 4)), [_op("aten::silu", "x"), _op("aten::view", "last", [16, 4]),
                                                          _op("aten::linear", "last", "w", None)], (0, 1)),
    ("flatten_linear", dict(x=W(2, 8, 4)), dict(w=W(5, 4)), [_op("aten::silu", "x"), _op("aten::flatten", "last", 0, 1),
                                                             _op("aten::linear", "last", "w", None)], (0, 1)),
    ("transpose_linear", dict(x=W(2, 16, 8)), dict(w=W(5, 8)), [_op("aten::silu", "x"), _op("aten::transpose", "last", 0, 1),
                                                                _op("aten::linear", "last", "w", None)], ()),
    ("unsqueeze_linear", dict(x=W(16, 8)), dict(w=W(5, 8)), [_op("aten::silu", "x"), _op("aten::unsqueeze", "last", 0),
                                                             _op("aten::linear", "last", "w", None)], ()),
    ("transpose", dict(x=W(16, 16)), {}, [_op("aten::silu", "x"), _op("aten::transpose", "last", 0, 1)], ()),
    ("select", dict(x=W(3, 16, 16, 4)), {}, [_op("aten::silu", "x"), _op("aten::select", "last", 0, 0)], (0,))],
    ids=lambda v: v if isinstance(v, str) else "")
def test_a_chain_goes_past_a_view_along_the_axes_it_keeps_whole(place, name, inputs, params, ops, refused, monkeypatch):
    """Every axis of the first op, one by one: where the view mixes it the chain ends before the view, and either way
    the component answers as the whole does."""
    shape = next(iter(inputs.values())).shape
    for axis in range(len(shape)):
        if shape[axis] == 1:
            continue
        with monkeypatch.context() as patch:
            net = _Net(inputs, params, ops, place[2])
            cut_together = 1 if axis in refused else None
            if cut_together is None and "linear" in name and axis == len(shape) - 1:
                cut_together = 2                 # the product reads the whole of its rows
            spec = _staged_as_whole(net, place, patch, cut=(axis, 1), ops=cut_together)
            assert spec.split_axis == axis


@pytest.mark.parametrize("ops", [
    [_op("aten::view", "x", [16, 4])], [_op("aten::view", "x", [16, 4]), _op("aten::t", "last"), _op("aten::alias", "last")]],
    ids=["one", "three"])
def test_a_stretch_of_views_alone_is_none(branch, ops):
    net = _Net(dict(x=W(2, 8, 4)), {}, ops, "float16")
    dag = net.dag()
    host = _side(branch).module("core.module.operation_split_host")
    no = net.planner(dag, branch)(1 << 30)
    assert isinstance(no, host.HostStagedRefusal)
    for softmax in ("aten::softmax", "aten::conv2d"):
        dag["ops"][dag["execution_order"][-1]]["op_type"] = softmax
        assert isinstance(net.planner(dag, branch)(1 << 30), host.HostStagedRefusal)


def _refused(branch, net, cut, monkeypatch, attrs=None):
    dag = net.dag()
    for uid in net.chain:
        dag["ops"][uid]["attributes"].update(attrs or {})
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, cut, monkeypatch)
    no = net.planner(dag, branch)(1 << 30)
    assert isinstance(no, host.HostStagedRefusal), no
    assert no.op_uid == net.chain[0] and "ZERO FALLBACK" in no.message()
    return no.reason


KNOWN = {"nbx_k_pre_transposed": False, "nbx_v_pre_transposed": False}
REFUSED = {
    "layer_norm_its_axis": (dict(x=R(1, 16, 8)), dict(w=R(16, 8), b=R(16, 8)),
                            _op("aten::layer_norm", "x", [16, 8], "w", "b", 1e-5, False), (1, 1), {}, "normalizes over"),
    "layer_norm_its_last": (dict(x=R(1, 16, 8)), {}, _op("aten::native_layer_norm", "x", [8], None, None, 1e-5), (2, 1), {},
                            "normalizes over"),
    "rms_norm_its_axis": (dict(x=R(4, 8)), dict(w=R(8)), _op("aten::rms_norm", "x", [8], "w", 1e-5), (1, 1), {},
                          "normalizes over"),
    "custom_rms_norm_its_axis": (dict(x=R(4, 8)), dict(w=R(8)), _op("custom::rms_norm", "x", "w", kw=dict(epsilon=1e-5)),
                                 (1, 1), {}, "normalizes over"),
    "batch_norm_channels": (dict(x=R(4, 6)), dict(rm=R(6), rv=np.ones(6, np.float32)),
                            _op("aten::batch_norm", "x", None, None, "rm", "rv", False, 0.1, 1e-5, True), (1, 1), {}, "channels"),
    "attention_width": (dict(x=R(1, 2, 5, 8), k=R(1, 2, 5, 8), v=R(1, 2, 5, 8)), {},
                        _op("aten::scaled_dot_product_attention", "x", "k", "v", None, 0.0, False), (3, 1), KNOWN, "width"),
    "attention_layout_unknown": (dict(x=R(1, 2, 8, 8), k=R(1, 2, 8, 8), v=R(1, 2, 8, 8)), {},
                                 _op("aten::scaled_dot_product_attention", "x", "k", "v", None, 0.0, True), (2, 1), {},
                                 "nbx_k_pre_transposed"),
    "attention_dropout": (dict(x=R(1, 2, 5, 8), k=R(1, 2, 5, 8), v=R(1, 2, 5, 8)), {},
                          _op("aten::scaled_dot_product_attention", "x", "k", "v", None, 0.1, False), (2, 1), KNOWN, "dropout"),
    "pixel_shuffle_channels": (dict(x=W(1, 8, 4, 4)), {}, _op("aten::pixel_shuffle", "x", 2), (1, 1), {}, "channels"),
    "scatter_its_axis": (dict(x=W(4, 8), i=np.zeros((4, 1), np.int64)), {}, _op("aten::scatter", "x", -1, "i", 1.0), (1, 1), {},
                         "scatters along"),
    "slice_of_the_cut": (dict(x=W(8, 4)), {}, _op("aten::slice", "x", 0, 0, -2, 1), (0, 1), {}, "a part of the cut axis"),
    "slice_step_on_the_cut": (dict(x=W(8, 4)), {}, _op("aten::slice", "x", 0, 0, FAR, 2), (0, 1), {}, "a part of the cut axis"),
    "real_pair": (dict(x=W(1, 4, 6, 2)), {}, _op("aten::view", "x", [1, 24, 2]), (1, 1), {}, "mixes the cut axis"),
    "pixel_shuffle_half_a_row": (dict(x=W(1, 8, 4, 4)), {}, _op("aten::pixel_shuffle", "x", 2), (2, 1), {},
                                 "not a whole number of its 2 rows"),
    "squeeze_of_the_cut": (dict(x=W(4, 8)), {}, _op("aten::squeeze", "x", 0), (0, 1), {}, "drops the cut axis"),
    "square_of_a_matrix": (dict(x=W(8, 8)), {}, _op("aten::mm", "x", "x"), (0, 1), {}, "needed in two ways")}


@pytest.mark.parametrize("name", REFUSED)
def test_an_op_cut_along_the_axis_it_works_on_is_refused(branch, name, monkeypatch):
    inputs, params, op, cut, attrs, reason = REFUSED[name]
    assert reason in _refused(branch, _Net(inputs, params, [op], "float16"), cut, monkeypatch, attrs)


def test_a_tensor_no_rule_reads_is_refused_by_its_name(branch):
    dag, shapes, widths = _one_op("aten::mm", [_t("a"), _t("b")], {"a": [8, 4], "b": [4, 6], "c": [8, 6], "out": [8, 6]})
    dag["ops"]["op::0"]["input_tensor_ids"].append("c")
    host, no = _planned(branch, (dag, shapes, widths), 1 << 30)
    assert isinstance(no, host.HostStagedRefusal) and "no rule says what a slice needs of its tensor c" in no.reason


def test_a_causal_attention_with_a_mask_besides_is_not_cut_along_its_rows(branch, monkeypatch):
    case = ATTENTIONS["mask_two_axes"]
    net = _Net(case.inputs, {}, [case.op], "float16")
    net.ops[net.chain[0]]["attributes"]["args"][5] = {"type": "scalar", "value": True}
    assert "causal and has a mask besides" in _refused(branch, net, (2, 1), monkeypatch, KNOWN)


def test_an_attention_whose_second_output_is_read_is_not_cut(branch, monkeypatch):
    case = ATTENTIONS["efficient"]
    net = _Net(case.inputs, {}, [case.op], "float16")
    second = net.ops[net.chain[0]]["output_tensor_ids"][1]
    net.outputs["log_sums"] = second
    assert f"its output {second} is read" in _refused(branch, net, (2, 1), monkeypatch, KNOWN)


def test_what_an_attention_holds_beside_its_tensors_is_priced(branch, monkeypatch):
    """The rows of the causal triangle fed to it (a byte per key), and the zeros of the efficient op's second output."""
    _only(branch, (2, 1), monkeypatch)

    def plan(*rest, **kw):
        case = _attention(R(1, 2, 11, 8), R(1, 2, 11, 8), R(1, 2, 11, 8), None, *rest, **kw)
        net = _Net(case.inputs, {}, [case.op], "float16")
        for uid in net.chain:
            net.ops[uid]["attributes"].update(KNOWN)
        spec = net.planner(net.dag(), branch)(1 << 30)
        return spec.peak_device_bytes, spec.h2d_bytes
    plain, causal = plan(0.0, False), plan(0.0, True)
    assert plain == (2 * 4 * 2 * 11 * 8, 2 * 3 * 2 * 11 * 8)
    assert causal == (plain[0] + 11 * 11, plain[1] + 11 * 11)
    assert plan(False, 0.0, False, efficient=True) == (plain[0] + 2 * 2 * 11, plain[1])


def _together(branch, net, cut, monkeypatch):
    """The kinds of op the planner cuts together, from the first of the net's chain."""
    _only(branch, cut, monkeypatch)
    spec = net.planner(net.dag(), branch)(1 << 30)
    host = _side(branch).module("core.module.operation_split_host")
    assert isinstance(spec, host.HostStagedSpec), spec.message()
    return [net.ops[u]["op_type"].removeprefix("aten::") for u in spec.op_uids]


def test_a_weight_is_read_in_bands_or_whole_never_both(branch, monkeypatch):
    """`turned` is `w` seen the other way: the chain ends before the op that needs the one kept the other way."""
    x, w = dict(x=W(4, 4)), W(4, 95)
    rows = [_op("aten::t", "made", out="rows"), _op("aten::t", "w", out="turned"),
            _op("aten::linear", "rows", "turned", None, out="square")]
    net = _Net(x, dict(w=w), [_op("aten::mm", "x", "w", out="made"), *rows], "float16")
    assert "linear" not in _together(branch, net, (1, 1), monkeypatch), "in bands first"
    net = _Net({**x, "y": W(3, 4)}, dict(a=W(4, 95), w=w),
               [_op("aten::mm", "x", "a", out="made"), *rows, _op("aten::mm", "y", "w")], "float16")
    assert _together(branch, net, (1, 1), monkeypatch) == ["mm", "t", "t", "linear"], "whole first"


def test_a_view_of_a_weight_the_component_hands_out_ends_the_chain(branch, monkeypatch):
    ops = [_op("aten::silu", "x", out="soft"), _op("aten::t", "w", out="turned"), _op("aten::mm", "soft", "turned")]
    for outputs, want in (((), ["silu", "t", "mm"]), (("turned",), ["silu"])):
        net = _Net(dict(x=W(11, 4)), dict(w=W(5, 4)), ops, "float16", outputs=outputs)
        assert _together(branch, net, (0, 1), monkeypatch) == want


@pytest.mark.parametrize("args, reason", [
    ((None, None, "rm", "rv", True), "its training is True"), ((None, None, None, None, False), "no running_mean"),
    (("w", "b", None, None, True), "its training is True"), ((None, None, "rm", None, False), "no running_var")])
@pytest.mark.parametrize("kind", ["batch_norm", "native_batch_norm"])
def test_a_batch_norm_of_the_batch_itself_is_refused(branch, kind, args, reason):
    names = [a for a in args if isinstance(a, str)]
    dag, shapes, widths = _one_op(f"aten::{kind}", [_t("x"), *(_t(a) if isinstance(a, str) else {"type": "scalar", "value": a}
                                                              for a in args), _v(0.1), _v(1e-5)],
                                  {"x": [4, 6], **{n: [6] for n in names}, "out": [4, 6]})
    host, no = _planned(branch, (dag, shapes, widths), 1 << 30)
    assert isinstance(no, host.HostStagedRefusal) and reason in no.reason


def test_a_pair_of_reals_is_a_complex_number_on_every_axis_but_its_own(branch, monkeypatch):
    """`view_as_complex` of [1, 40, 4522, 64, 2]: cut along its axes 0..3, never through a number."""
    host = _side(branch).module("core.module.operation_split_host")
    shape = [2, 40, 4522, 64, 2]
    for to_real, (one, two) in enumerate(((shape, shape[:-1]), (shape[:-1], shape))):
        kind = ("aten::view_as_complex", "aten::view_as_real")[to_real]
        dag, shapes, _ = _one_op(kind, [_t("a")], {"a": one, "out": two})
        for axis in range(4):
            assert host._asked_by(dag["ops"]["op::0"], shapes.get, axis).asked["a"] == (axis, 1)
    with pytest.raises(host._NoCut):
        host._asked_by(dag["ops"]["op::0"], shapes.get, 4)


def test_a_rotation_by_complex_numbers_is_cut_with_its_chain(place, monkeypatch):
    if place[0] == "triton":
        pytest.skip("the Triton branch rewrites a complex rotation before a plan is made")
    net = _Net(dict(x=R(1, 11, 4, 2)), {}, [_op("aten::silu", "x"), _op("aten::view_as_complex", "last"),
                                            _op("aten::view_as_real", "last"), _op("aten::neg", "last")],
               "float32")
    place = (place[0], place[1], "float32")
    if place[1] == "mps":
        pytest.skip("no complex number on this device")
    _staged_as_whole(net, place, monkeypatch, cut=(1, 1), ops=4)


@pytest.mark.parametrize("op_type", ["custom::moe_fused", "custom::gated_delta_rule", "custom::adaln_modulate_fused",
                                     "aten::conv2d", "aten::group_norm", "aten::cat"])
def test_an_op_with_no_rule_is_refused_by_its_name(branch, op_type):
    host, no = _planned(branch, _one_op(op_type, [_t("a"), _t("b")], {**Y, "out": [4, 8]}), 1 << 30)
    assert isinstance(no, host.HostStagedRefusal) and no.reason == "not a one-pass elementwise op"
    assert op_type in no.message() and not host.can_split_host_staged(op_type)


def test_the_peak_of_a_product_is_what_a_slice_holds(branch, monkeypatch):
    """x[M, K] @ w[K, N]: three rows of x and of the product, beside the whole stored weight."""
    net = _Net(dict(x=W(12, 8)), dict(w=W(8, 6)), [_op("aten::mm", "x", "w")], "float16")
    _only(branch, (0, 1), monkeypatch)
    spec = net.planner(net.dag(), branch)(2 * 48 + 3 * 2 * (8 + 6))
    assert (spec.num_slices, spec.slice_len, spec.weight_bytes) == (4, 3, 96)
    assert spec.peak_device_bytes == 3 * 2 * (8 + 6)
    assert spec.h2d_bytes == 2 * 96 and spec.d2h_bytes == 2 * 72


def test_a_plan_that_does_not_say_how_a_value_is_cut_is_refused(place):
    base, strategy, spec = _streamed(place)
    record = spec.to_dict()
    record["cuts"].pop(H0)
    host = _side(place[0]).module("core.module.operation_split_host")
    with pytest.raises((RuntimeError, ValueError), match="does not say how"):
        host.HostStagedSplitter(_cut(_executor(place)), host.HostStagedSpec.from_dict(record), lambda *a: None)


def test_no_long_dash_in_the_files_of_this_brick():
    root = Path(__file__).resolve().parents[3]
    files = [ENGINE / b / "core" / "module" / "operation_split_host.py" for b in ("triton", "pytorch")]
    read = [f for f in (*files, root / "tests/unit/module" / Path(__file__).name) if f.exists()]
    assert len(read) >= 2 and not [f for f in read if chr(0x2014) in f.read_text(encoding="utf-8")]


# -- from Prism's plan to the strategy ---------------------------------------------------------------


@pytest.mark.parametrize("said", [True, False], ids=["planned", "unplanned"])
def test_the_strategy_is_told_what_the_plan_says(branch, said, monkeypatch):
    executor = _side(branch).module("core.runtime.executor")
    told, real = {}, executor._branch_door.names

    def names(package, module, *wanted):
        if wanted == ("get_strategy",):
            return [lambda _name, context: told.setdefault("context", context)]
        if wanted == ("StrategyContext",):
            return [_side(branch).module("strategies").StrategyContext]
        return real(package, module, *wanted)
    monkeypatch.setattr(executor._branch_door, "names", names)
    plan = SimpleNamespace(**({"layer_stream_host_staged": {COMPONENT: [{"first_op": "a"}]},
                               "layer_stream_swapped_pinned": {COMPONENT: False}} if said else {}))
    executor.RuntimeExecutor._init_strategy(SimpleNamespace(
        executors={}, _strategy_name="layer_streaming", variable_resolver=None, pkg=SimpleNamespace(topology={}),
        plan=plan, keep_host_tier=False, kv_quant=None, chunked_prefill_tokens=0, mode=branch))
    assert told["context"].layer_host_staged == ({COMPONENT: [{"first_op": "a"}]} if said else {})
    assert told["context"].layer_swapped_pinned == ({COMPONENT: False} if said else {})


def test_a_partition_hands_its_stretches_to_the_plan():
    from neurobrix.triton.disk_stream_specs import attach_disk_stream_to_plan
    part = dict(segments=[], chunks=[], swapped=False, resident=[], sizes={}, budget_bytes=0, card_mb=0)
    parts = {"plain": SimpleNamespace(**part),
             "staged": SimpleNamespace(**part, host_staged=[{"first_op": "a"}], swapped_pinned=False)}
    plan = SimpleNamespace(selection_reason="")
    attach_disk_stream_to_plan(plan, parts, None, None, None)
    assert plan.layer_stream_host_staged == {"staged": [{"first_op": "a"}]}
    assert plan.layer_stream_swapped_pinned == {"staged": False}
    bare = SimpleNamespace(selection_reason="")
    attach_disk_stream_to_plan(bare, {"plain": parts["plain"]}, None, None, None)
    assert not hasattr(bare, "layer_stream_host_staged") and not hasattr(bare, "layer_stream_swapped_pinned")
