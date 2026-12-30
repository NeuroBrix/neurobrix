"""A stretch staged from the host, run for real: the engine's executor, `LayerStreamingStrategy`, a graph in three pieces.

A small component of three pieces, the middle one a chain of one-pass elementwise ops planned by
`plan_host_staged_stretch` and run in slices from host RAM, answers what the whole component answers, in both
branches. On a machine without a card the Triton branch's kernels alone are computed on the host, by numpy; on a card
nothing is doubled but the container the weights come from. No line here needs Torch for the Triton branch."""
from __future__ import annotations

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
    ("custom::rms_norm", [_t("a")], X, {}, 100, "not a one-pass elementwise op"),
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
