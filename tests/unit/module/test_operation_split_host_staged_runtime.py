"""A stretch staged from the host, run for real: the engine's executor, `LayerStreamingStrategy`, a graph in three pieces.

A small component of three pieces, the middle one a chain of one-pass elementwise ops planned by
`plan_host_staged_stretch` and run in slices from host RAM, answers what the whole component answers, in both
branches. On a machine without a card the Triton branch's kernels alone are computed on the host, by numpy; on a card
nothing is doubled but the container the weights come from. No line here needs Torch for the Triton branch."""
from __future__ import annotations

import copy
import gc
import importlib
import importlib.util
from dataclasses import replace
from pathlib import Path
from types import FrameType, SimpleNamespace

import numpy as np
import pytest

import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg<->runtime import cycle)
from nbxtensor import DType, Tensor
from nbxtensor import device as nbx_device
from neurobrix.core.module.operation_splitter import OperationSplitPlan
from neurobrix.core.optim.passes.normalize import graph_fingerprint
from neurobrix.core.runtime.graph_executor import GraphExecutor
from neurobrix.core.runtime.op_arguments import optional_argument
from neurobrix.core.runtime.symexpr import SHAPE as EXTENT
from neurobrix.core.runtime.symexpr import evaluate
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
                                             lambda uid: 32 if uid == CHAIN[0] else 0, budget)
    whole = plan(1 << 30)
    assert isinstance(whole, host.HostStagedSpec), whole
    fixed = 32 + 64 * widths["input::carrier"]
    spec = plan(fixed + (whole.peak_device_bytes - fixed + 32) * rows // SHAPE[1])
    return replace(spec, pinned=pinned)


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


def test_a_slice_starts_with_nothing_of_the_one_before_on_the_card(place, monkeypatch):
    """The price of a stretch counts one slice's values: what the arena of the last one still held came on top of it
    (Allegro at 8 GB: 2475 MiB of the slice before, refused by the card)."""
    base, strategy, spec = _streamed(place)
    base.run(_inputs(place))
    slices, before, alive = strategy._installed_pieces[COMPONENT][1]._splitter._ex, {}, []
    run = slices.run

    def watched(feed, *args, **kwargs):
        gc.collect()
        alive.append([n for n in before if any(r is not before and not isinstance(r, FrameType)
                                               for r in gc.get_referrers(before[n]))])
        made = run(feed, *args, **kwargs)
        before.clear()
        before.update(made)                      # a Triton tensor takes no weak reference: who else holds it is asked
        return made
    monkeypatch.setattr(slices, "run", watched)
    base.run(_inputs(place))
    assert len(alive) == spec.num_slices > 2 and before
    assert alive == [[]] * spec.num_slices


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
    assert set(failed) == {"first_op", "last_op", "order", "priced_bytes", "weight_bytes"}
    assert failed["priced_bytes"] == spec.peak_device_bytes              # what a re-plan compares its measure with
    assert failed["order"] == base._dag["execution_order"]               # what tells a re-plan the ops two cuts share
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
        value = SimpleNamespace(device=SimpleNamespace(kind="cuda"), is_contiguous=lambda: True,
                                to_host=lambda *, pinned: ("host", pinned))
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
    assert asked_for == [locked] and torch.equal(held.as_subclass(torch.Tensor), plain)
    assert held.is_contiguous(), "a transposed value waits dense"


class _Place:
    """A host tensor that notes the bytes of every strided source it is handed: what the card packs to send it."""

    def __init__(self, tensor, packed):
        self.tensor, self.packed = tensor, packed

    def narrow(self, *window):
        return _Place(self.tensor.narrow(*window), self.packed)

    def copy_(self, source):
        self.packed.append(0 if source.is_contiguous() else source.numel() * source.element_size())
        self.tensor.copy_(source)


@pytest.mark.parametrize("view, packs", [
    (lambda t: t.narrow(2, 5, 7), 0), (lambda t: t.transpose(1, 2), 64), (lambda t: t.narrow(3, 1, 3), 64),
    (lambda t: t.narrow(1, 0, 1).expand(1, 6, 21, 4), 64), (lambda t: t, 0), (lambda t: t.narrow(2, 0, 0), 0)],
    ids=["split", "transposed", "inner", "expanded", "dense", "empty"])
def test_a_strided_value_leaves_the_card_without_being_packed_there_whole(branch, view, packs, monkeypatch):
    """A split of a decoder's map is a view of it: Sana 4K's asked a card of 4 GB for 1 GB more to send 1 GB away."""
    parking = _side(branch).module("strategies.value_parking")
    monkeypatch.setattr(parking, "_PACKED_BYTES", 64)
    put = _side(branch).put
    value = view(put(np.arange(6 * 21 * 4).reshape(1, 6, 21, 4), "float32", "cpu"))
    packed, held = [], put(np.zeros(tuple(value.shape)), "float32", "cpu")
    parking._cross_in_runs(value, _Place(held, packed))
    seen = [np.asarray(t.contiguous().numpy()) for t in (value, held)]
    assert np.array_equal(*seen) and max(packed) <= packs, packed


@pytest.mark.parametrize("pinned", [True, False])
def test_the_door_to_the_host_sends_a_strided_value_in_runs(branch, pinned, monkeypatch):
    parking, sent = _side(branch).module("strategies.value_parking"), []
    monkeypatch.setattr(parking, "_cross_in_runs", lambda value, place: sent.append(place) or place)
    if branch == "triton":
        from nbxtensor import Tensor
        monkeypatch.setattr(Tensor, "empty_host", staticmethod(lambda shape, dt, pinned: (shape, dt, pinned)))
        value = SimpleNamespace(device=SimpleNamespace(kind="cuda"), is_contiguous=lambda: False, shape=(3, 2),
                                nbx_dtype="float16", to_host=None)
        assert parking.to_host(value, pinned=pinned) == ((3, 2), "float16", pinned) and len(sent) == 1
        return
    import torch
    real = torch.empty_like
    monkeypatch.setattr(torch, "empty_like", lambda v, *, pin_memory, **kw: (pin_memory, real(v, **kw)))

    class OnCard(torch.Tensor):
        device = SimpleNamespace(type="cuda")
    locked, held = parking.to_host(torch.arange(6.0).view(2, 3).t().as_subclass(OnCard), pinned=pinned)
    assert locked is pinned and held.is_contiguous() and len(sent) == 1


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
    pageable = replace(spec, pinned=False)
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
    ("aten::multinomial", [_t("a"), _v(1)], X, {}, 100, "not a one-pass elementwise op"),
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


def _ref_slice_scatter(x, src, dim=0, start=None, end=None, step=1):
    out = x.copy()
    _ref_slice(out, dim, start, end, step)[...] = src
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


def _per_axis(said, axes, default):
    """A list of ATen on every spatial axis: one number stands for all of them."""
    said = [default] if said is None else [said] if np.isscalar(said) else list(said) or [default]
    return said * axes if len(said) == 1 else said


def _ref_convolution(x, w, b=None, stride=1, padding=0, dilation=1, transposed=False, output_padding=0, groups=1, *_):
    assert not transposed
    n = w.ndim - 2
    stride, padding, dilation = (_per_axis(v, n, d) for v, d in ((stride, 1), (padding, 0), (dilation, 1)))
    x = np.pad(x, [(0, 0), (0, 0)] + [(p, p) for p in padding])
    reach = [d * (k - 1) + 1 for d, k in zip(dilation, w.shape[2:])]
    windows = np.lib.stride_tricks.sliding_window_view(x, reach, axis=tuple(range(2, 2 + n)))
    windows = windows[(slice(None), slice(None), *(slice(None, None, s) for s in stride),
                       *(slice(None, None, d) for d in dilation))]
    each = [np.tensordot(part, kernel, axes=([1, *range(2 + n, 2 + 2 * n)], list(range(1, 2 + n))))
            for part, kernel in zip(np.split(windows, groups, 1), np.split(w, groups, 0))]
    y = np.moveaxis(np.concatenate(each, -1), -1, 1)
    return y if b is None else y + b.reshape(-1, *[1] * n)


def _ref_conv(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    return _ref_convolution(x, w, b, stride, padding, dilation, False, 0, groups)


def _ref_pad(x, pad, mode="constant", value=None):
    sides = [(0, 0)] * (x.ndim - len(pad) // 2) + list(zip(pad[::2], pad[1::2]))[::-1]
    if mode == "constant":
        return np.pad(x, sides, constant_values=value or 0)
    return np.pad(x, sides, {"replicate": "edge", "reflect": "reflect"}[mode])


def _ref_upsample(kind):
    """ATen's upsamples, `(x, sizes, [align_corners], scales...)` and `.vec` `(x, None, [align_corners], factors)`."""
    def run(x, sizes, *rest):
        n, corners = x.ndim - 2, False
        if kind == "linear":
            corners, *rest = rest
        said = rest[0] if rest and isinstance(rest[0], (list, tuple)) else list(rest)
        said = list(said or []) + [None] * (n - len(said or []))
        sizes = sizes or [int(np.floor(i * f)) for i, f in zip(x.shape[2:], said)]
        for axis, (out, scale) in enumerate(zip(sizes, said), 2):
            size = x.shape[axis]
            step, i = 1 / scale if scale else size / out, np.arange(out)
            if kind != "linear":
                at = np.floor((i + (0.5 if kind == "exact" else 0)) * step).astype(np.int64)
                x = np.take(x, np.minimum(at, size - 1), axis)
                continue
            at = i * ((size - 1) / (out - 1) if out > 1 else 0) if corners else np.maximum((i + 0.5) * step - 0.5, 0)
            low = np.minimum(np.floor(at).astype(np.int64), size - 1)
            part = (at - low).astype(x.dtype).reshape(-1, *[1] * (x.ndim - axis - 1))
            x = np.take(x, low, axis) * (1 - part) + np.take(x, np.minimum(low + 1, size - 1), axis) * part
        return x
    return run


def _ref_native_group_norm(x, weight, bias, n, c, hxw, groups, eps):
    assert (n, c, hxw) == (*x.shape[:2], int(np.prod(x.shape[2:]))), "a count that is not the one of the tensor"
    held = x.reshape(n, groups, -1)
    mean, rstd = held.mean(-1), 1 / np.sqrt(held.var(-1) + eps)
    y = ((held - mean[..., None]) * rstd[..., None]).reshape(x.shape)
    rows = (-1, *[1] * (x.ndim - 2))
    y = y * (1 if weight is None else weight.reshape(rows)) + (0 if bias is None else bias.reshape(rows))
    return y, mean, rstd


def _ref_softmax(x, dim, *_, **__):
    e = np.exp(x - x.max(dim, keepdims=True))
    return e / e.sum(dim, keepdims=True)


def _ref_safe_softmax(x, dim, *_, **__):
    """A softmax whose row of nothing but -inf is zero."""
    masked = np.isneginf(x).all(dim, keepdims=True)
    return np.where(masked, 0, _ref_softmax(np.where(masked, 0, x), dim)).astype(x.dtype)


def _ref_reduced(fn):
    return lambda x, dim=None, keepdim=False, **_: fn(x, axis=None if dim in (None, []) else tuple(np.atleast_1d(dim)),
                                                      keepdims=keepdim)


def _ref_cat(tensors, dim=0):
    return np.concatenate([t for t in tensors if t.shape != (0,)], dim)


def _ref_split(x, size, dim=0):
    if np.isscalar(size):
        size = [min(size, x.shape[dim] - at) for at in range(0, x.shape[dim], size)]
    return tuple(np.split(x, np.cumsum(size)[:-1], dim))


REFERENCE = {
    "aten::convolution": _ref_convolution, "aten::conv1d": _ref_conv, "aten::conv2d": _ref_conv,
    "aten::constant_pad_nd": lambda x, pad, value=0: _ref_pad(x, pad, "constant", value), "aten::pad": _ref_pad,
    **{f"aten::{said}_pad{n}d": lambda x, padding, mode=mode: _ref_pad(x, padding, mode)
       for said, mode in (("replication", "replicate"), ("reflection", "reflect")) for n in (1, 2, 3)},
    **{f"aten::upsample_nearest{n}d": _ref_upsample("nearest") for n in (1, 2, 3)},
    "aten::_upsample_nearest_exact2d": _ref_upsample("exact"),
    **{f"aten::upsample_{said}": _ref_upsample("linear") for said in ("linear1d", "bilinear2d", "trilinear3d")},
    "aten::native_group_norm": _ref_native_group_norm,
    "aten::group_norm": lambda x, groups, w=None, b=None, eps=1e-5, *_: _ref_native_group_norm(
        x, w, b, *x.shape[:2], int(np.prod(x.shape[2:])), groups, eps)[0],
    "aten::_softmax": _ref_softmax, "aten::softmax": _ref_softmax,
    "aten::_safe_softmax": _ref_safe_softmax,
    "aten::sum": _ref_reduced(np.sum), "aten::mean": _ref_reduced(np.mean),
    "aten::amax": _ref_reduced(np.max), "aten::amin": _ref_reduced(np.min),
    "aten::linalg_vector_norm": lambda x, ord=2.0, dim=None, keepdim=False, **_: _ref_reduced(
        lambda v, **kw: np.sum(np.abs(v) ** ord, **kw) ** (1 / ord))(x, dim, keepdim),
    "aten::cat": _ref_cat, "aten::stack": lambda tensors, dim=0: np.stack(tensors, dim),
    "aten::split": _ref_split, "aten::split_with_sizes": _ref_split,
    "aten::chunk": lambda x, chunks, dim=0: _ref_split(x, -(-x.shape[dim] // chunks), dim),
    "aten::index_select": lambda x, dim, index: np.take(x, index, dim), "aten::add": lambda a, b, alpha=1: a + alpha * b,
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
    "aten::pixel_shuffle": _ref_shuffle, "aten::scatter": _ref_scatter, "aten::slice_scatter": _ref_slice_scatter,
    "aten::view": lambda x, size: x.reshape(size), "aten::reshape": lambda x, shape: x.reshape(shape),
    "aten::_unsafe_view": lambda x, size: x.reshape(size), "aten::flatten": _ref_flatten,
    "aten::unsqueeze": np.expand_dims, "aten::squeeze": _ref_squeeze, "aten::permute": np.transpose,
    "aten::transpose": np.swapaxes, "aten::t": np.transpose, "aten::slice": _ref_slice,
    "aten::select": lambda x, dim, index: np.take(x, index, dim),
    "aten::expand": lambda x, size, *_: np.broadcast_to(x, [n if s == -1 else s for s, n in zip(
        size, [1] * (len(size) - x.ndim) + list(x.shape))]),
    "aten::empty_like": lambda x, *_: np.full_like(x, np.nan), "aten::zeros_like": lambda x, *_: np.zeros_like(x),
    "aten::ones_like": lambda x, *_: np.ones_like(x), "aten::alias": lambda x: x, "aten::detach": lambda x: x,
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
            if isinstance(a, (list, tuple)):
                return type(a)(map(read, a))
            if not hasattr(a, "host_view"):
                return a
            a = a.contiguous().host_view()
            return a.astype(np.float32) if a.dtype.kind == "f" else a
        flat = [t for a in args for t in (a if isinstance(a, (list, tuple)) else [a])]
        held = [a.contiguous().host_view().dtype for a in flat if hasattr(a, "host_view")]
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
    `before`: ops of the first piece, whose values the chain is fed. `symbols`: name -> the (input, axis) it is read from,
    for the calls that write a number as an expression."""

    def __init__(self, inputs, params, ops, dtype, outputs=(), before=(), symbols=None):
        self.inputs, self.params, self.dtype = inputs, params, dtype
        self.symbols = {s: {"source": f"input::{n}::dim_{axis}", "trace_value": inputs[n].shape[axis], "constraints": {}}
                        for s, (n, axis) in (symbols or {}).items()}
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
            if isinstance(a, tuple):
                return {"type": "tensor_tuple", "tensor_ids": [self.names[n] for n in a]}
            if isinstance(a, dict):
                return a
            return {"type": "list", "value": a} if isinstance(a, list) else {"type": "scalar", "value": a}

        def read(a):
            if isinstance(a, tuple):
                return tuple(map(read, a))
            if isinstance(a, list):
                return [read(v) for v in a]
            if isinstance(a, dict):
                return evaluate(a, lambda sid, _node: self.symbols[sid]["trace_value"], EXTENT)
            return self.values[self.names[a]] if isinstance(a, str) and a in self.names else a
        args, kw = [said(a) for a in op.args], {k: said(v) for k, v in op.kw.items()}
        made = REFERENCE[op.kind](*map(read, op.args), **{k: read(v) for k, v in op.kw.items()})
        made = made if isinstance(made, tuple) else (made,)
        outs = [f"{uid}::out_{i}" for i in range(len(made))]
        for i, (tid, value) in enumerate(zip(outs, made)):
            self._tensor(tid, value, op.out if op.out and not i else tid, producer_op_uid=uid, output_index=i)
        self.names["last"] = outs[0]
        self.ops[uid] = {"op_uid": uid, "op_type": op.kind, "output_tensor_ids": outs,
                         "input_tensor_ids": [t for a in (*args, *kw.values()) for t in
                                              a.get("tensor_ids", [a["tensor_id"]] if a["type"] == "tensor" else [])],
                         "attributes": {"args": args, "kwargs": kw, **op.attrs}}
        return outs[0], uid

    def dag(self):
        # a copy: the engine folds a weight's transpose into its reader at load, in the ops it was given
        return copy.deepcopy({"component_name": COMPONENT, "format": "tensor_dag", "version": "0.1", "torch_dtype": self.dtype,
                "tensors": self.tensors, "ops": self.ops, "execution_order": list(self.ops),
                "input_tensor_ids": [f"input::{n}" for n in self.inputs], "output_tensor_ids": list(self.outputs.values()),
                "symbolic_context": {"symbols": self.symbols, "expressions": {}}})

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


def _host_statistics(place, monkeypatch):
    """Without a card the Triton branch's statistics are computed by numpy, as its kernels are."""
    if place[:2] != ("triton", "cpu"):
        return

    def of(fn):
        def run(*args, dtype=None, **kwargs):
            read = [a.host_view() if hasattr(a, "host_view") else a for a in args]
            return _nbx(np.asarray(fn(*read, **kwargs)), str((dtype or args[0].nbx_dtype).name))
        return run

    def least(x, dim, keepdim=False):
        return of(lambda x: x.min(dim, keepdims=keepdim))(x), None

    def norm(slices, groups, eps):
        x = np.concatenate([x.host_view().astype(np.float32) for x in slices], 2)
        _, mean, rstd = _ref_native_group_norm(x, None, None, x.shape[0], x.shape[1], x[0, 0].size, groups, eps)
        return _nbx(mean, "float32"), _nbx(rstd, "float32")

    def normed(x, weight, bias, groups, mean, rstd):
        n, c = x.shape[:2]
        along = [n, groups, -1] + [1] * (len(x.shape) - 2)
        by = np.repeat(np.stack([mean.host_view(), rstd.host_view()]), c // groups, 2).reshape([2, n, c] + along[3:])
        y = (x.host_view() - by[0]) * by[1]
        y = y if weight is None else y * weight.host_view().reshape([1, c] + along[3:])
        y = y if bias is None else y + bias.host_view().reshape([1, c] + along[3:])
        return _nbx(y, x.nbx_dtype.name), mean, rstd

    import nbxtensor
    brick = _side("triton").module("core.module.operation_split_host")
    monkeypatch.setattr(brick, "nbxtensor", SimpleNamespace(
        add=of(np.add), sub=of(np.subtract), mul=of(np.multiply), div=of(np.divide), exp=of(np.exp),
        maximum=of(np.maximum), minimum=of(np.minimum), clamp=of(lambda x, min: np.maximum(x, min)),
        sum=of(lambda x, dim, keepdim=False: x.astype(np.float64).sum(tuple(np.atleast_1d(dim)), keepdims=keepdim)),
        eq=lambda a, b: of(np.equal)(a, b, dtype=nbxtensor.DType.bool_), ones_like=of(np.ones_like),
        where=lambda c, a, b: of(np.where)(c, a, b, dtype=a.nbx_dtype),
        amax=of(lambda x, dim, keepdim=False: x.max(tuple(np.atleast_1d(dim)), keepdims=keepdim)),
        min=least, finfo=nbxtensor.finfo))
    monkeypatch.setattr(brick, "norm_statistics_of_slices", norm)
    monkeypatch.setattr(brick, "group_norm_apply", normed)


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


def _runs_here(net, place):
    """An op the Triton branch has no kernel for stops the component whole or cut: nothing to compare."""
    from neurobrix.triton.kernels.classification import kernel_for
    lacking = {o["op_type"] for o in net.ops.values()} & {"aten::amin", "aten::conv3d", "aten::upsample_trilinear3d"}
    lacking = sorted(k for k in lacking if kernel_for(k) is None)
    if place[0] == "triton" and lacking:
        pytest.skip(f"the Triton branch has no kernel for {', '.join(lacking)}, whole or cut")
    if _triton_card(place) and any(o["op_type"] == "aten::_upsample_nearest_exact2d" and
                                   optional_argument(o["attributes"], "scales_h", 2) == 0.5 for o in net.ops.values()):
        pytest.skip("nbxtensor's card kernel repeats entries a whole number of times, whole or cut")


def _staged_as_whole(net, place, monkeypatch, *, cut=None, ops=None, exact=False, path=None):
    """The net whole, in slices, and by numpy: one answer. Gives the plan it ran."""
    mode = place[0]
    _runs_here(net, place)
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

    def by_hand(told):
        if exact:
            return near
        if net.dtype != "float16":
            return dict(rtol=1e-4, atol=1e-4)
        # each op rounds what it gives: where large terms cancel, what is left is off by a step of the large ones
        most = np.abs(told, where=np.isfinite(told), out=np.zeros(told.shape)).max(initial=0)
        return dict(rtol=2e-2, atol=max(1e-2, float(np.finfo(np.float16).eps * most)))
    for got in _in_slices(net, place, spec, base, dag, *([path] if path else [])):
        for n, want in whole.items():
            told = net.want[n].astype(want.dtype) if exact else net.want[n]     # an exact answer, at the run's width
            np.testing.assert_allclose(want, told, **by_hand(told), err_msg=f"{n}, whole against numpy")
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
    "mm_of_a_weight_transposed_by_its_dims": (dict(x=W(3, 4)), dict(w=W(95, 4)), [
        _op("aten::transpose", "w", 0, -1, out="turned"), _op("aten::mm", "x", "turned")], 1),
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


@pytest.mark.parametrize("dims, banded", [((0, 1), True), ((-2, 1), True), ((1, -2), True), ((1, 1), False),
                                          ((0, -2), False), ((-1, 1), False)])
def test_a_transpose_of_an_axis_with_itself_turns_no_weight(branch, dims, banded, monkeypatch):
    """`transpose(w, 1, -1)` of a matrix is the matrix: read in bands as a turned one, its rows would be its columns."""
    net = _Net(dict(x=W(3, 9)), dict(w=W(9, 9)),
               [_op("aten::transpose", "w", *dims, out="turned"), _op("aten::mm", "x", "turned")], "float16")
    _only(branch, (1, 1), monkeypatch)
    plan = net.planner(net.dag(), branch)
    host = _side(branch).module("core.module.operation_split_host")
    plans = [s for s in map(plan, range(2, 2000, 2)) if isinstance(s, host.HostStagedSpec)]
    assert any(s.banded_tids for s in plans) is banded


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


def _statistics_at_the_build(outputs=(), dtype="float16"):
    """A layer norm whose mean and inverse deviation a container records at its build length, 5 rows for the 11 asked."""
    net = _Net(dict(x=R(2, 11, 8)), dict(w=R(8), b=R(8)), [_op("aten::native_layer_norm", "x", [8], "w", "b", 1e-5)],
               dtype, outputs=outputs)
    for n in (1, 2):
        net.tensors[f"aten.native_layer_norm::0::out_{n}"].update(
            shape=[2, 5, 1], symbolic_shape={"dims": [2, 5, 1], "concrete": [2, 5, 1]})
    return net


def test_the_statistics_no_op_reads_do_not_refuse_a_layer_norm(place, monkeypatch):
    spec = _staged_as_whole(_statistics_at_the_build(dtype=place[2]), place, monkeypatch, cut=(1, 1))
    assert spec.split_axis == 1 and spec.num_slices > 2
    assert not [t for t in spec.cuts if t.endswith(("out_1", "out_2"))]


def test_the_statistics_an_op_reads_refuse_it_at_another_length(branch, monkeypatch):
    assert "no slice makes a part of it" in _refused(
        branch, _statistics_at_the_build(("aten.native_layer_norm::0::out_1",)), (1, 1), monkeypatch)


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
    "causal_by_its_attribute_too": _attention(R(1, 2, 11, 8), R(1, 2, 11, 8), R(1, 2, 11, 8), None, 0.0, True,
                                              attrs={"is_causal": True}),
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
                         {}, [_op("aten::scatter", "x", 1, "i", "s")], (0, 1), 1),
    "slice_scatter_pairs": (dict(x=W(1, 11, 3, 8), even=W(1, 11, 3, 4), odd=W(1, 11, 3, 4)), {}, [
        _op("aten::slice_scatter", "x", "even", 3, 0, FAR, 2), _op("aten::slice_scatter", "last", "odd", 3, 1, FAR, 2)],
        (1, 1), 2),
    "slice_scatter_from_the_end": (dict(x=W(8, 11), s=W(3, 11)), {}, [_op("aten::slice_scatter", "x", "s", -2, -5, -2)],
                                   (1, 1), 1),
    "pairs_put_in_an_empty_value": (dict(x=W(11, 3, 8), even=W(11, 3, 4), odd=W(11, 3, 4)), {}, [
        _op("aten::empty_like", "x"), _op("aten::slice_scatter", "last", "even", 2, 0, FAR, 2),
        _op("aten::slice_scatter", "last", "odd", 2, 1, FAR, 2)], (0, 1), 3),
    "added_to_zeros_and_ones": (dict(x=W(11, 8)), {}, [_op("aten::zeros_like", "x", out="nought"), _op("aten::ones_like", "x"),
                                _op("aten::add", "last", "nought", kw=dict(alpha=1)), _op("aten::mul", "last", "x")], (0, 1), 4),
    "rows_folded_into_the_batch": (dict(x=W(7, 5, 8)), dict(w=W(8, 6), b=W(6)), [
        _op("aten::silu", "x"), _op("aten::view", "last", [35, 8]), _op("aten::addmm", "b", "last", "w"),
        _op("aten::view", "last", [7, 5, 6]), _op("aten::neg", "last")], (0, 1), 5),
    "rows_folded_beside_an_axis_before": (dict(x=W(2, 11, 3, 4)), {}, [
        _op("aten::silu", "x"), _op("aten::reshape", "last", [2, 33, 4]), _op("aten::neg", "last"),
        _op("aten::flatten", "last", 1, 2), _op("aten::neg", "last")], (1, 1), 5)}


@pytest.mark.parametrize("name", MOVED)
def test_a_value_moved_beside_the_cut_axis_stays_in_the_chain(place, name, monkeypatch):
    inputs, params, ops, cut, count = MOVED[name]
    spec = _staged_as_whole(_Net(inputs, params, ops, place[2]), place, monkeypatch, cut=cut, ops=count)
    assert (spec.split_axis, spec.num_slices > 2) == (cut[0], True)


@pytest.mark.parametrize("name, inputs, params, ops, refused", [
    ("view", dict(x=W(1, 16, 16)), {}, [_op("aten::silu", "x"), _op("aten::view", "last", [4, 16, 4])], (1, 2)),
    ("view_linear", dict(x=W(2, 8, 4)), dict(w=W(5, 4)), [_op("aten::silu", "x"), _op("aten::view", "last", [16, 4]),
                                                          _op("aten::linear", "last", "w", None)], (1,)),
    ("flatten_linear", dict(x=W(2, 8, 4)), dict(w=W(5, 4)), [_op("aten::silu", "x"), _op("aten::flatten", "last", 0, 1),
                                                             _op("aten::linear", "last", "w", None)], (1,)),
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
    "slice_scatter_its_axis": (dict(x=W(8, 4), s=W(6, 4)), {}, _op("aten::slice_scatter", "x", "s", 0, 0, -2, 1), (0, 1), {},
                               "writes a part of"),
    "slice_of_the_cut": (dict(x=W(8, 4)), {}, _op("aten::slice", "x", 0, 0, -2, 1), (0, 1), {}, "a part of the cut axis"),
    "slice_step_on_the_cut": (dict(x=W(8, 4)), {}, _op("aten::slice", "x", 0, 0, FAR, 2), (0, 1), {}, "a part of the cut axis"),
    "real_pair": (dict(x=W(1, 4, 6, 2)), {}, _op("aten::view", "x", [1, 24, 2]), (1, 1), {}, "mixes the cut axis"),
    "pixel_shuffle_half_a_row": (dict(x=W(1, 8, 4, 4)), {}, _op("aten::pixel_shuffle", "x", 2), (2, 1), {},
                                 "not a whole number of its 2 rows"),
    "squeeze_of_the_cut": (dict(x=W(4, 8)), {}, _op("aten::squeeze", "x", 0), (0, 1), {}, "drops the cut axis"),
    "square_of_a_matrix": (dict(x=W(8, 8)), {}, _op("aten::mm", "x", "x"), (0, 1), {}, "needed in two ways"),
    "conv_channels": (dict(x=R(2, 4, 8, 6)), dict(w=R(6, 4, 3, 3)),
                      _op("aten::convolution", "x", "w", None, [1, 1], [1, 1], [1, 1], False, [0], 1), (1, 1), {},
                      "its channels', which it mixes"),
    "conv_depthwise_channels": (dict(x=R(2, 4, 8, 6)), dict(w=R(4, 1, 3, 3)),
                                _op("aten::conv2d", "x", "w", None, [1, 1], [1, 1], [1, 1], 4), (1, 1), {},
                                "its channels', which it mixes"),
    "group_norm_channels": (dict(x=R(2, 4, 8, 6)), dict(w=R(4), b=R(4)),
                            _op("aten::native_group_norm", "x", "w", "b", 2, 4, 48, 2, 1e-5), (1, 1), {},
                            "which its groups are made of"),
    "cat_along_the_cut": (dict(x=W(8, 4), y=W(8, 4)), {}, _op("aten::cat", ("x", "y"), 0), (0, 1), {}, "it joins along"),
    "stack_along_the_cut": (dict(x=W(8, 4), y=W(8, 4)), {}, _op("aten::stack", ("x", "y"), -2), (1, 1), {}, "it joins along"),
    "split_along_the_cut": (dict(x=W(8, 4)), {}, _op("aten::split", "x", 3, 0), (0, 1), {}, "it splits"),
    "split_with_sizes_along_the_cut": (dict(x=W(8, 4)), {}, _op("aten::split_with_sizes", "x", [6, 2], -2), (0, 1), {},
                                       "it splits"),
    "chunk_along_the_cut": (dict(x=W(8, 4)), {}, _op("aten::chunk", "x", 2, 0), (0, 1), {}, "it splits"),
    "vector_norm_its_axis": (dict(x=R(4, 8)), {}, _op("aten::linalg_vector_norm", "x", 2.0, [1], True), (1, 1), {}, "another extent"),
    "vector_norm_of_all": (dict(x=R(4, 8)), {}, _op("aten::linalg_vector_norm", "x", 2.0, None, True), (0, 1), {}, "another extent")}


@pytest.mark.parametrize("name", REFUSED)
def test_an_op_cut_along_the_axis_it_works_on_is_refused(branch, name, monkeypatch):
    inputs, params, op, cut, attrs, reason = REFUSED[name]
    assert reason in _refused(branch, _Net(inputs, params, [op], "float16"), cut, monkeypatch, attrs)


CONV_ARGS = [_t("x"), _t("w"), _v(None), *({"type": "list", "value": [n]} for n in (2, 1, 1))]


@pytest.mark.parametrize("op_type, args, shapes, cut, reason", [
    ("aten::convolution", [*CONV_ARGS, _v(True), {"type": "list", "value": [1]}, _v(1)],
     {"x": [1, 4, 32], "w": [4, 6, 3], "out": [1, 6, 64]}, (2, 1), "it is transposed"),
    ("aten::conv_transpose1d", CONV_ARGS[:5], {"x": [1, 4, 32], "w": [4, 6, 3], "out": [1, 6, 63]}, (2, 1),
     "not a one-pass"),
    ("aten::conv1d", [*CONV_ARGS, _v(1)], {"x": [4, 32], "w": [6, 4, 3], "out": [6, 16]}, (1, 1),
     "its input has no batch axis"),
    ("aten::conv2d", [_t("x"), _t("w"), _v(None), *({"type": "list", "value": [1, 1]},) * 3, _v(1)],
     {"x": [4, 16, 16], "w": [6, 4, 3, 3], "out": [6, 16, 16]}, (1, 1), "its input has no batch axis"),
    ("aten::conv1d", [*CONV_ARGS[:4], _v("same"), CONV_ARGS[5], _v(1)],
     {"x": [1, 4, 32], "w": [6, 4, 3], "out": [1, 6, 16]}, (2, 1), "its padding is 'same'"),
    ("aten::conv1d", [*CONV_ARGS[:3], {"type": "list", "value": [2, 2]}, *CONV_ARGS[4:], _v(1)],
     {"x": [1, 4, 32], "w": [6, 4, 3], "out": [1, 6, 16]}, (2, 1), "its stride is [2, 2]"),
    ("aten::upsample_nearest1d", [_t("x"), {"type": "list", "value": [64]}, {"type": "device", "value": "cpu"}],
     {"x": [1, 4, 32], "out": [1, 4, 64]}, (2, 1), "its scale is"),
    ("aten::pad", [_t("x"), {"type": "list", "value": [1, 1]}, _v("circular"), _v(None)],
     {"x": [1, 4, 32], "out": [1, 4, 34]}, (2, 1), "its mode is 'circular'"),
    ("aten::constant_pad_nd", [_t("x"), {"type": "list", "value": [-1, 2]}, _v(0.0)],
     {"x": [1, 4, 32], "out": [1, 4, 33]}, (2, 1), "it takes entries off the cut axis"),
    ("aten::sum", [_t("x"), {"type": "list", "value": ["last"]}, _v(True)], {"x": [4, 32], "out": [4, 1]}, (0, 1), "its dim is")])
def test_a_call_no_slice_can_follow_is_refused_by_the_plan(branch, op_type, args, shapes, cut, reason, monkeypatch):
    _only(branch, cut, monkeypatch)
    dag, shapes, widths = _one_op(op_type, args, shapes)
    for budget in (40, 200, 1 << 30):
        host, no = _planned(branch, (dag, shapes, widths), budget)
        assert isinstance(no, host.HostStagedRefusal) and "ZERO FALLBACK" in no.message(), no
        assert op_type in no.message()
    assert reason in no.reason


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


@pytest.mark.parametrize("flags", [{"is_causal": True}, {"is_causal": True, "nbx_causal_from_mask": True}])
def test_the_rows_fed_to_an_attention_leave_it_no_causal_flag(branch, flags):
    """Beside the rows of the triangle, a flag left anywhere in the op would ask for the triangle twice."""
    case = _attention(R(1, 2, 11, 8), R(1, 2, 5, 8), R(1, 2, 5, 8), None, 0.0, is_causal=True, attrs={**KNOWN, **flags})
    net = _Net(case.inputs, {}, [case.op], "float16")
    uid, sub = net.chain[0], {**net.dag(), "segment_input_names": []}
    _side(branch).module("core.module.operation_split_host")._with_causal_rows(sub, uid, net.names["k"], 1)
    said = sub["ops"][uid]["attributes"]
    assert {k for k in said if "causal" in k} == set() and said["kwargs"]["is_causal"] == {"type": "scalar", "value": False}
    assert said["args"][3]["type"] == "tensor" and said["args"][3]["tensor_id"] in sub["ops"][uid]["input_tensor_ids"]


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
    rules = _side(branch).module("core.module.operation_split_host_rules")
    shape = [2, 40, 4522, 64, 2]
    for to_real, (one, two) in enumerate(((shape, shape[:-1]), (shape[:-1], shape))):
        kind = ("aten::view_as_complex", "aten::view_as_real")[to_real]
        dag, shapes, _ = _one_op(kind, [_t("a")], {"a": one, "out": two})
        for axis in range(4):
            assert rules.asked_by(dag["ops"]["op::0"], shapes.get, axis).asked["a"] == (axis, 1)
    with pytest.raises(rules.NoCut):
        rules.asked_by(dag["ops"]["op::0"], shapes.get, 4)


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
                                     "aten::cumsum", "aten::sort", "aten::einsum"])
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


# -- halos: a slice reads the rows its kernel reaches, padded as the whole is ------------------------------------------
def _conv(name, x, w, *rest, b=None, groups=1, n=None):
    """`aten::convolution` of 9 arguments, or a `conv{n}d` of 7."""
    said = [_op("aten::convolution", x, w, b, *rest, False, [0], groups) if n is None else
            _op(f"aten::conv{n}d", x, w, b, *rest, groups)]
    return said if name is None else [*name, *said]


G2 = dict(x=R(2, 4, 19, 6))
WINDOWS = {
    # one op, along the axis its kernel slides on
    "conv1d": (dict(x=R(2, 4, 37)), dict(w=R(6, 4, 3), b=R(6)), _conv(None, "x", "w", [1], [1], [1], b="b"), 2),
    "conv2d": (G2, dict(w=R(6, 4, 3, 3), b=R(6)), _conv(None, "x", "w", [1, 1], [1, 1], [1, 1], b="b"), 2),
    "conv2d_columns": (dict(x=R(2, 4, 6, 19)), dict(w=R(6, 4, 3, 3)), _conv(None, "x", "w", [1, 1], [1, 1], [1, 1]), 3),
    "conv3d": (dict(x=R(1, 4, 13, 5, 5)), dict(w=R(4, 4, 3, 3, 3), b=R(4)),
               _conv(None, "x", "w", [1, 1, 1], [1, 1, 1], [1, 1, 1], b="b"), 2),
    # one op, along an axis its kernel does not slide on
    "conv2d_batch": (dict(x=R(11, 4, 7, 6)), dict(w=R(6, 4, 3, 3), b=R(6)), _conv(None, "x", "w", [1, 1], [1, 1], [1, 1], b="b"), 0),
    "conv3d_batch": (dict(x=R(11, 4, 3, 5, 5)), dict(w=R(4, 4, 3, 3, 3)), _conv(None, "x", "w", [1, 1, 1], [1, 1, 1], [1, 1, 1]), 0),
    "nearest2d_batch": (dict(x=R(11, 4, 5, 5)), {}, [_op("aten::upsample_nearest2d", "x", [10, 10], 2.0, 2.0)], 0),
    "nearest2d_channels": (dict(x=R(2, 11, 5, 5)), {}, [_op("aten::upsample_nearest2d", "x", [10, 10], 2.0, 2.0)], 1),
    "bilinear2d_batch": (dict(x=R(11, 4, 5, 5)), {}, [_op("aten::upsample_bilinear2d", "x", [10, 10], False, 2.0, 2.0)], 0),
    "bilinear2d_channels": (dict(x=R(2, 11, 5, 5)), {}, [_op("aten::upsample_bilinear2d", "x", [10, 10], False, 2.0, 2.0)], 1),
    "conv2d_stride": (G2, dict(w=R(6, 4, 3, 3)), _conv(None, "x", "w", [2, 2], [1, 1], [1, 1]), 2),
    "conv2d_stride_no_padding": (G2, dict(w=R(6, 4, 2, 2)), _conv(None, "x", "w", [2, 2], [0, 0], [1, 1]), 2),
    "conv2d_dilation": (G2, dict(w=R(6, 4, 3, 3)), _conv(None, "x", "w", [1, 1], [2, 2], [2, 2]), 2),
    "conv2d_mixed_lists": (dict(x=R(2, 4, 20, 8)), dict(w=R(6, 4, 2, 2), b=R(6)),
                           _conv(None, "x", "w", [2, 2], [0], [1], b="b"), 2),
    "conv2d_even_kernel": (G2, dict(w=R(6, 4, 4, 3)), _conv(None, "x", "w", [1, 1], [2, 1], [1, 1]), 2),
    "conv2d_unlike_axes": (dict(x=R(2, 4, 9, 20)), dict(w=R(6, 4, 3, 3)), _conv(None, "x", "w", [1, 2], [0, 1], [2, 1]), 3),
    "conv2d_stride_of_one_entry": (G2, dict(w=R(6, 4, 1, 1)), _conv(None, "x", "w", [2, 2], [0, 0], [1, 1]), 2),
    "conv2d_of_padding_alone": (dict(x=R(2, 4, 9, 6)), dict(w=R(6, 4, 1, 1)), _conv(None, "x", "w", [1, 1], [3, 3], [1, 1]), 2),
    "conv2d_groups": (G2, dict(w=R(6, 2, 3, 3), b=R(6)), _conv(None, "x", "w", [1, 1], [1, 1], [1, 1], b="b", groups=2), 2),
    "conv2d_depthwise": (G2, dict(w=R(4, 1, 3, 3)), _conv(None, "x", "w", [1, 1], [1, 1], [1, 1], groups=4), 2),
    "conv1d_of_seven": (dict(x=R(2, 4, 37)), dict(w=R(4, 1, 3), b=R(4)),
                        _conv(None, "x", "w", [1], [1], [1], b="b", groups=4, n=1), 2),
    "conv2d_of_seven": (G2, dict(w=R(6, 4, 3, 3)), _conv(None, "x", "w", [2, 2], [1, 1], [1, 1], n=2), 2),
    # pads, alone and under a convolution
    "constant_pad": (G2, {}, [_op("aten::constant_pad_nd", "x", [1, 0, 2, 3], 1.0)], 2),
    "constant_pad_below": (G2, {}, [_op("aten::constant_pad_nd", "x", [0, 0, 0, 1], 0.0)], 2),
    "constant_pad_beside": (G2, {}, [_op("aten::constant_pad_nd", "x", [1, 2], 1.0)], 2),
    "aten_pad": (G2, {}, [_op("aten::pad", "x", [1, 1, 2, 1], "constant", 1.0)], 2),
    "aten_pad_reflect": (G2, {}, [_op("aten::pad", "x", [1, 1, 2, 1], "reflect", None)], 2),
    "aten_pad_replicate": (G2, {}, [_op("aten::pad", "x", [1, 1, 2, 1], "replicate", None)], 2),
    "replication_pad1d": (dict(x=R(2, 4, 37)), {}, [_op("aten::replication_pad1d", "x", [3, 2])], 2),
    "replication_pad2d": (G2, {}, [_op("aten::replication_pad2d", "x", [1, 1, 3, 2])], 2),
    "replication_pad3d": (dict(x=R(1, 4, 13, 5, 5)), {}, [_op("aten::replication_pad3d", "x", [1, 1, 1, 1, 2, 0],
                                                              attrs={"padding": [1, 1, 1, 1, 2, 0]})], 2),
    "replication_pad3d_of_nothing": (dict(x=R(1, 4, 13, 5, 5)), {},
                                     [_op("aten::replication_pad3d", "x", [0] * 6, attrs={"padding": [0] * 6})], 2),
    "reflection_pad1d": (dict(x=R(2, 4, 37)), {}, [_op("aten::reflection_pad1d", "x", [3, 2])], 2),
    "reflection_pad2d": (G2, {}, [_op("aten::reflection_pad2d", "x", [1, 1, 3, 2])], 2),
    "reflection_pad3d": (dict(x=R(1, 4, 13, 5, 5)), {}, [_op("aten::reflection_pad3d", "x", [1, 1, 1, 1, 2, 1])], 2),
    **{f"{said}_pad_then_conv": (G2, dict(w=R(6, 4, 3, 3), b=R(6)), _conv(
        [_op(kind, "x", [0, 1, 0, 1] if said == "constant" else [1, 1, 1, 1], *value, out="padded")],
        "padded", "w", [2, 2], [0, 0], [1, 1], b="b"), 2)
       for said, kind, value in (("constant", "aten::constant_pad_nd", (0.0,)), ("ones", "aten::constant_pad_nd", (1.0,)),
                                 ("replication", "aten::replication_pad2d", ()),
                                 ("reflection", "aten::reflection_pad2d", ()))},
    "replication_pad3d_then_conv": (dict(x=R(1, 4, 13, 5, 5)), dict(w=R(4, 4, 3, 3, 3)), _conv(
        [_op("aten::replication_pad3d", "x", [1, 1, 1, 1, 2, 0], out="padded")],
        "padded", "w", [1, 1, 1], [0, 0, 0], [1, 1, 1]), 2),
    # upsamples: the frame is the whole one's, whatever the slice
    "nearest1d": (dict(x=R(2, 4, 13)), {}, [_op("aten::upsample_nearest1d", "x", [26], 2.0)], 2),
    "nearest1d_no_scale": (dict(x=R(2, 4, 13)), {}, [_op("aten::upsample_nearest1d", "x", [31], None)], 2),
    "nearest1d_by_its_scale": (dict(x=R(2, 4, 13)), {}, [_op("aten::upsample_nearest1d", "x", [26], 2.07)], 2),
    "nearest2d": (dict(x=R(2, 4, 8, 8)), {}, [_op("aten::upsample_nearest2d", "x", [16, 16], 2.0, 2.0)], 2),
    "nearest2d_columns": (dict(x=R(2, 4, 8, 8)), {}, [_op("aten::upsample_nearest2d", "x", [16, 16], 2.0, 2.0)], 3),
    "nearest2d_vec": (dict(x=R(2, 4, 8, 8)), {}, [_op("aten::upsample_nearest2d", "x", None, [2.0, 2.0])], 2),
    "nearest2d_to_15": (dict(x=R(2, 4, 8, 8)), {}, [_op("aten::upsample_nearest2d", "x", [15, 15], None, None)], 2),
    "nearest3d": (dict(x=R(1, 4, 8, 4, 4)), {}, [_op("aten::upsample_nearest3d", "x", [16, 8, 8], 2.0, 2.0, 2.0)], 2),
    "exact2d": (dict(x=R(2, 4, 8, 8)), {}, [_op("aten::_upsample_nearest_exact2d", "x", [16, 16], 2.0, 2.0)], 2),
    "exact2d_vec": (dict(x=R(2, 4, 8, 8)), {}, [_op("aten::_upsample_nearest_exact2d", "x", None, [2.0, 2.0])], 2),
    "exact2d_to_half": (dict(x=R(2, 4, 16, 16)), {}, [_op("aten::_upsample_nearest_exact2d", "x", [8, 8], 0.5, 0.5)], 2),
    "linear1d": (dict(x=R(2, 4, 13)), {}, [_op("aten::upsample_linear1d", "x", [26], False, 2.0)], 2),
    **{f"bilinear2d_{'corners' if c else 'centres'}_to_{n}": (
        dict(x=R(2, 4, 8, 8)), {}, [_op("aten::upsample_bilinear2d", "x", [n, n], c, None, None)], 2)
       for c in (True, False) for n in (16, 15)},
    **{f"bilinear2d_vec_{'corners' if c else 'centres'}": (
        dict(x=R(2, 4, 8, 8)), {}, [_op("aten::upsample_bilinear2d", "x", None, c, [2.0, 2.0])], 2) for c in (True, False)},
    **{f"bilinear2d_to_half_{'corners' if c else 'centres'}": (
        dict(x=R(2, 4, 16, 16)), {}, [_op("aten::upsample_bilinear2d", "x", [8, 8], c, 0.5, 0.5)], 2)
       for c in (True, False)},
    "trilinear3d": (dict(x=R(1, 4, 8, 4, 4)), {}, [_op("aten::upsample_trilinear3d", "x", [16, 8, 8], False, 2.0, 2.0, 2.0)], 2),
    # chains
    "upsample_then_conv": (dict(x=R(2, 4, 8, 8)), dict(w=R(4, 4, 3, 3), b=R(4)), _conv(
        [_op("aten::upsample_nearest2d", "x", None, [2.0, 2.0], out="up")], "up", "w", [1, 1], [1, 1], [1, 1], b="b"), 2),
    "upsample_then_conv_stride": (dict(x=R(2, 4, 16, 8)), dict(w=R(4, 4, 3, 3)), _conv(
        [_op("aten::upsample_bilinear2d", "x", [32, 16], True, None, None, out="up")],
        "up", "w", [2, 2], [1, 1], [1, 1]), 2),
    "pixel_shuffle_then_conv": (dict(x=R(2, 16, 9, 4)), dict(w=R(4, 4, 3, 3)), _conv(
        [_op("aten::pixel_shuffle", "x", 2, out="spread")], "spread", "w", [1, 1], [1, 1], [1, 1]), 2),
    "conv_silu_conv": (G2, dict(w=R(4, 4, 3, 3), v=R(6, 4, 3, 3), b=R(6)),
                       [*_conv(None, "x", "w", [1, 1], [1, 1], [1, 1]), _op("aten::silu", "last", out="mid"),
                        *_conv(None, "mid", "v", [2, 2], [1, 1], [1, 1], b="b")], 2),
    "conv_then_rows_taken_apart": (dict(x=R(2, 4, 24, 5)), dict(w=R(4, 4, 3, 3)), [
        *_conv(None, "x", "w", [1, 1], [1, 1], [1, 1]), _op("aten::view", "last", [2, 4, 6, 4, 5]),
        _op("aten::neg", "last")], 2),
    "conv_beside_what_it_read": (G2, dict(w=R(4, 4, 3, 3)), [
        *_conv(None, "x", "w", [1, 1], [1, 1], [1, 1]), _op("aten::add", "last", "x", kw=dict(alpha=1))], 2)}


def _of_rows(kind, right, rows="rows"):
    return {"type": kind, "left": {"type": "symbol", "id": rows, "symbol_id": rows}, "right": right}


ROWS = {"type": "symbol", "id": "rows", "symbol_id": "rows"}
SYMBOLIC = {                                     # the numbers of a call written as lengths of its whole input
    "pad_to_a_multiple": (G2, dict(w=R(6, 4, 3, 3)), _conv(
        [_op("aten::constant_pad_nd", "x", [0, 0, 0, _of_rows("sub", 16)], 1.0, out="padded")],
        "padded", "w", [2, 2], [0, 0], [1, 1]), 2, {"rows": ("x", 2)}),
    "pad_of_a_remainder": (G2, {}, [_op("aten::pad", "x", [0, 0, _of_rows("mod", 4), 1], "replicate", None)], 2,
                           {"rows": ("x", 2)}),
    "nearest_to_a_length": (dict(x=R(2, 4, 8, 8)), {}, [
        _op("aten::upsample_nearest2d", "x", [_of_rows("mul", 2), 16], 2.0, 2.0)], 2, {"rows": ("x", 2)}),
    "group_norm_by_its_batch": (dict(x=R(5, 4, 11, 6)), dict(w=R(4), b=R(4)), [
        _op("aten::native_group_norm", "x", "w", "b", ROWS, 4, 66, 2, 1e-5)], 0, {"rows": ("x", 0)}),
    "group_norm_by_its_plane": (dict(x=R(5, 4, 11, 6)), dict(w=R(4), b=R(4)), [
        _op("aten::native_group_norm", "x", "w", "b", 5, 4, _of_rows("mul", 6), 2, 1e-5)], 2, {"rows": ("x", 2)})}


@pytest.mark.parametrize("name", SYMBOLIC)
def test_a_number_written_as_a_length_is_the_whole_input_s_in_every_slice(place, name, monkeypatch):
    inputs, params, ops, axis, symbols = SYMBOLIC[name]
    _host_statistics(place, monkeypatch)
    _cut_along(axis, place[0], monkeypatch)
    spec = _staged_as_whole(_Net(inputs, params, ops, place[2], symbols=symbols), place, monkeypatch)
    assert spec.split_axis == axis and spec.num_slices > 1


@pytest.mark.parametrize("name", SYMBOLIC)
def test_a_number_written_as_the_length_of_the_cut_input_is_the_slice_s(branch, name, monkeypatch):
    """The chain reads the input the length is taken from: a slice's graph writes its own number, or none is planned."""
    inputs, params, ops, axis, symbols = SYMBOLIC[name]
    net = _Net(dict(beside=R(1), **inputs), params, ops, "float16", symbols=symbols)
    host = _side(branch).module("core.module.operation_split_host")
    _cut_along(axis, branch, monkeypatch)
    spec = net.planner(net.dag(), branch)(1 << 30)
    assert isinstance(spec, host.HostStagedSpec) and spec.sliced_input_tids == ["input::x"], spec
    assert spec.split_axis == axis and spec.op_uids == net.chain


def test_a_number_no_length_gives_is_refused_by_its_symbol(branch, monkeypatch):
    net = _Net(G2, {}, [_op("aten::constant_pad_nd", "x", [0, 0, 0, _of_rows("sub", 16)], 1.0)], "float16",
               symbols={"rows": ("x", 2)})
    net.symbols["rows"]["source"] = "input::gone::dim_2"
    assert "reads the symbol rows" in _refused(branch, net, (2, 1), monkeypatch)
    net.ops[net.chain[0]]["attributes"]["args"][1]["value"][3] = {"type": "sub", "left": True, "right": 16}
    assert "not a number" in _refused(branch, net, (2, 1), monkeypatch)


@pytest.mark.parametrize("ops, params, n", [
    (_conv([_op("aten::view", "x", [2, 4, 16, 6], out="seen")], "seen", "w", [1, 1], [1, 1], [1, 1]), dict(w=R(6, 4, 3, 3)), 2),
    ([_op("aten::view", "x", [2, 4, 96], out="seen"), _op("aten::softmax", "seen", 2, None)], {}, 2)],
    ids=["convolution", "softmax"])
def test_views_alone_are_never_what_a_plan_cuts(branch, ops, params, n):
    """A view before an op that reads past its share: the plan holds both, or names the one it cannot cut."""
    net = _Net(dict(x=R(2, 4, 16, 6)), params, ops, "float16")
    host = _side(branch).module("core.module.operation_split_host")
    plan, held = net.planner(net.dag(), branch), []
    for budget in (*range(16, 4096, 64), 1 << 30):
        said = plan(budget)
        if isinstance(said, host.HostStagedSpec):
            assert len(said.op_uids) == n, (budget, said.op_uids)
            held.append(said)
        else:
            assert "ZERO FALLBACK" in said.message()
    assert held and any(s.num_slices > 1 for s in held)


CONV1 = _op("aten::conv1d", "x", "w", None, [1], [1], [1], 1, out="made")
C1 = (dict(x=R(2, 4, 24)), dict(w=R(6, 4, 3)))
STOPS = {                                        # what ends a chain of windows: inputs, the op that is left to the next
    "softmax_of_the_axis": ({}, [_op("aten::softmax", "made", 2, None)]),
    "sum_of_the_axis": ({}, [_op("aten::sum", "made", [2], True)]),
    "a_value_of_its_own": (dict(y=R(2, 6, 24)), [_op("aten::mul", "y", 2.0)]),
    "one_entry_expanded": (dict(y=R(2, 6, 1)), [_op("aten::expand", "y", [2, 6, 24])])}


@pytest.mark.parametrize("name", STOPS)
def test_a_chain_of_windows_ends_before_an_op_its_slices_do_not_place(branch, name, monkeypatch):
    more, after = STOPS[name]
    net = _Net({**C1[0], **more}, C1[1], [CONV1, *after], "float16", outputs=("made",))
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, (2, 1), monkeypatch)
    spec = net.planner(net.dag(), branch)(1 << 30)
    assert isinstance(spec, host.HostStagedSpec) and spec.op_class == "windows"
    assert net.chain[-1] not in spec.op_uids and spec.op_uids[0] == net.chain[0]


def test_a_chain_of_windows_ends_before_a_causal_attention_on_its_rows(branch, monkeypatch):
    """Its mask is counted from the first row of a slice, which a window does not start at."""
    net = _Net(dict(x=R(2, 4, 24, 6), k=R(2, 6, 5, 6)), dict(w=R(6, 4, 3, 3)), [
        _op("aten::conv2d", "x", "w", None, [1, 1], [1, 1], [1, 1], 1, out="made"),
        _op("aten::scaled_dot_product_attention", "made", "k", "k", None, 0.0, True, attrs=KNOWN)], "float16",
        outputs=("made",))
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, (2, 1), monkeypatch)
    spec = net.planner(net.dag(), branch)(1 << 30)
    assert isinstance(spec, host.HostStagedSpec) and spec.op_uids == net.chain[:1]


def test_a_causal_attention_on_its_rows_is_kept_where_a_window_reads_it(branch, monkeypatch):
    """A chain of windows ends before it: the longer chain that holds it is the plan, without the convolution."""
    net = _Net(dict(x=R(2, 6, 11, 6), k=R(2, 6, 11, 6)), dict(w=R(4, 6, 3, 3)), [
        _op("aten::mul", "x", 2.0, out="kept"),
        _op("aten::scaled_dot_product_attention", "kept", "k", "k", None, 0.0, True, out="seen", attrs=KNOWN),
        *_conv(None, "seen", "w", [1, 1], [1, 1], [1, 1])], "float16")
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, (2, 1), monkeypatch)
    spec = net.planner(net.dag(), branch)(1 << 30)
    assert isinstance(spec, host.HostStagedSpec) and spec.op_uids == net.chain[:2], spec


@pytest.mark.parametrize("room", [1700, 1200, 700])
def test_the_peak_of_an_upsample_a_convolution_reads_counts_the_upsampled_window(branch, room, monkeypatch):
    """The value between the two is twice as long as what comes in and what goes out: it is what fills the card."""
    net = _Net(dict(x=R(1, 2, 16, 4)), dict(w=R(2, 2, 3, 3)), _conv(
        [_op("aten::upsample_nearest2d", "x", [32, 8], None, None, out="up")], "up", "w", [2, 2], [1, 1], [1, 1]), "float16")
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, (2, 1), monkeypatch)
    weights = net.params["w"].size * 2
    spec = net.planner(net.dag(), branch)(room + weights)
    assert isinstance(spec, host.HostStagedSpec) and len(spec.op_uids) == 2 and spec.total_extent == 16
    most = 0
    for lo in range(0, 16, spec.slice_len):
        hi = min(16, lo + spec.slice_len)
        first, last = max(0, 2 * lo - 2), 2 * hi   # from an entry its own first step starts at
        read, up = (last + 1) // 2 - first // 2, last - first
        held = 16 * read + 32 * up               # 2 channels of 4, then of 8, in fp16
        most = max(most, held + (16 + 24) * up, held + 16 * (up // 2))      # the rows gathered and their places; the output
    assert spec.peak_device_bytes == most <= room


def test_the_part_an_op_reads_of_a_wider_value_is_priced(branch, monkeypatch):
    """The sum reads its own rows of two values held with the rows around them: a copy of each, beside them."""
    net = _Net(dict(x=R(1, 2, 32, 4)), dict(w=R(2, 2, 3, 3)), [
        *_conv(None, "x", "w", [1, 1], [1, 1], [1, 1]), _op("aten::add", "last", "x", kw=dict(alpha=1))], "float16")
    _only(branch, (2, 1), monkeypatch)
    spec = net.planner(net.dag(), branch)(600 + net.params["w"].size * 2)
    assert len(spec.op_uids) == 2 and spec.num_slices > 2
    wide, rows = spec.slice_len + 2, spec.slice_len
    assert spec.peak_device_bytes == 16 * (2 * wide + rows + 2 * rows) <= 600


@pytest.mark.parametrize("which, row, whole", [("x", 32, 0), ("w", 0, 144), ("rest", 32, 0)])
def test_a_window_is_priced_with_the_copies_of_what_its_op_reads(branch, which, row, whole, monkeypatch):
    """The casts of a convolution: of its rows, as many as the slice reads; of its kernel, whole; the rest follows the
    rows it makes."""
    net = _Net(dict(x=R(1, 2, 32, 4)), dict(w=R(2, 2, 3, 3)), _conv(None, "x", "w", [1, 1], [1, 1], [1, 1]), "float16")
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, (2, 1), monkeypatch)
    uid = net.chain[0]
    x, w = net.ops[uid]["input_tensor_ids"][:2]
    more = whole or 32 * row
    casts = {"x": {x: more}, "w": {w: more}, "rest": {}}[which]
    spec = net.planner(net.dag(), branch, beside={uid: more}, casts={uid: casts})(600 + net.params["w"].size * 2)
    assert isinstance(spec, host.HostStagedSpec) and spec.op_class == "windows" and spec.num_slices > 2, spec
    rows = spec.slice_len + 2                                  # read, and made before the edges are dropped; 16 bytes each
    assert spec.peak_device_bytes == (16 + 16 + row) * rows + whole <= 600


@pytest.mark.parametrize("n, made", [(100, 73), (64, 27), (40, 59), (171, 168), (161, 79)])
def test_no_slice_of_a_plan_is_over_its_budget(branch, n, made, monkeypatch):
    """The windows of a resampling are not all as wide: the plan holds the widest, wherever it falls."""
    net = _Net(dict(x=R(1, 2, n)), {}, [_op("aten::upsample_nearest1d", "x", [made], None)], "float16")
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, (2, 1), monkeypatch)
    plan, held = net.planner(net.dag(), branch), 0
    for budget in range(40, 1600, 4):
        spec = plan(budget)
        if isinstance(spec, host.HostStagedSpec):
            held += 1
            assert spec.peak_device_bytes <= budget, (budget, spec.num_slices)
    assert held


def _steps_of(branch, ops, params, symbols, monkeypatch):
    """(the module, the steps of a plan along the rows of `x`, the names of `x` and of what the last one makes)"""
    net = _Net(dict(x=R(2, 4, 13, 6)), params, ops, "float16", symbols=symbols)
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, (2, 1), monkeypatch)
    spec = net.planner(net.dag(), branch)(1 << 30)
    assert isinstance(spec, host.HostStagedSpec) and spec.op_class == "windows", spec
    return host, spec.windows, net.names["x"], next(iter(spec.windows[-1]["made"]))


def test_an_upsample_of_a_scale_alone_follows_the_length_it_is_fed(branch, monkeypatch):
    host, steps, x, out = _steps_of(branch, [_op("aten::upsample_nearest2d", "x", None, [2.5, 2.0])], {}, {}, monkeypatch)
    for n in (13, 20, 7):
        assert host._extents(steps, {x: n})[out] == int(n * 2.5)


def test_sizes_read_from_a_length_are_refused_at_another(branch, monkeypatch):
    host, steps, x, out = _steps_of(branch, [_op("aten::constant_pad_nd", "x", [0, 0, 0, _of_rows("sub", 5)], 1.0)], {},
                                   {"rows": ("x", 2)}, monkeypatch)
    assert host._extents(steps, {x: 13})[out] == 21
    with pytest.raises(RuntimeError, match="was planned on 13 entries"):
        host._extents(steps, {x: 14})


def test_inputs_of_two_lengths_are_refused_where_they_meet(branch, monkeypatch):
    ops = [_op("aten::constant_pad_nd", "x", [0, 0, 1, 1], 1.0, out="padded"), _op("aten::mul", "padded", 2.0)]
    host, steps, x, out = _steps_of(branch, ops, {}, {}, monkeypatch)
    last = {**steps[-1], "reads": {**steps[-1]["reads"], "beside": 1}}
    assert host._extents([*steps[:-1], last], {x: 13, "beside": 15})[out] == 15
    with pytest.raises(RuntimeError, match="differ on the cut axis"):
        host._extents([*steps[:-1], last], {x: 13, "beside": 16})


def test_a_chain_of_windows_does_not_start_at_an_op_none_of_whose_inputs_is_cut(branch, monkeypatch):
    net = _Net(dict(x=R(2, 4, 1)), dict(w=R(6, 4, 3)), [
        _op("aten::expand", "x", [2, 4, 24], out="wide"), *_conv(None, "wide", "w", [1], [1], [1])], "float16")
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, (2, 1), monkeypatch)
    said = net.planner(net.dag(), branch)(1 << 30)
    assert isinstance(said, host.HostStagedRefusal) or net.chain[-1] not in said.op_uids


def test_an_output_with_fewer_entries_than_slices_is_whole(place, monkeypatch):
    """Some slices write none of it, and its op still runs in each."""
    net = _Net(dict(x=R(2, 4, 24, 6)), dict(w=R(4, 4, 3, 3), v=R(6, 4, 3, 3)), [
        _op("aten::convolution", "x", "w", None, [12, 1], [1, 1], [1, 1], False, [0], 1, out="few"),
        _op("aten::mul", "few", 2.0, out="fewer"),
        _op("aten::convolution", "x", "v", None, [1, 1], [1, 1], [1, 1], False, [0], 1, out="wide")], place[2],
        outputs=("fewer", "wide"))
    _cut_along(2, place[0], monkeypatch)
    spec = _staged_as_whole(net, place, monkeypatch)
    assert spec.num_slices > net.want["fewer"].shape[2] == 2


def test_a_slice_that_writes_none_of_an_output_reads_near_its_own_rows(branch, monkeypatch):
    """Row 12 makes the second entry of the short output: a slice past it reads nothing before its own window."""
    net = _Net(dict(x=R(2, 4, 24, 6)), dict(v=R(6, 4, 3, 3)), [
        _op("aten::upsample_nearest2d", "x", [2, 6], None, None, out="few"),
        _op("aten::convolution", "x", "v", None, [1, 1], [1, 1], [1, 1], False, [0], 1, out="wide")], "float16",
        outputs=("few", "wide"))
    _only(branch, (2, 1), monkeypatch)
    host, plan = _side(branch).module("core.module.operation_split_host"), net.planner(net.dag(), branch)
    spec = next(s for s in map(plan, range(256, 1 << 14, 64)) if isinstance(s, host.HostStagedSpec) and len(s.op_uids) == 2)
    assert spec.num_slices > 3
    rows = sum(min(24, lo + spec.slice_len + 1) - (0 if lo < 12 else min(12, lo - 1)) for lo in range(0, 24, spec.slice_len))
    assert spec.h2d_bytes == rows * 2 * 4 * 6 * 2


def _a_splitter(branch, net, cut, budget, monkeypatch):
    """(the module, a plan of the net, a splitter of it whose executors only count)"""
    host, dag = _side(branch).module("core.module.operation_split_host"), net.dag()
    _only(branch, cut, monkeypatch)
    spec = net.planner(dag, branch)(budget)
    assert isinstance(spec, host.HostStagedSpec), spec
    return host, spec, host.HostStagedSplitter(
        dag, spec, lambda graph, _lender: SimpleNamespace(graph=graph, unload_weights=lambda **_: None))


def test_a_slice_graph_is_written_again_where_the_slices_read_otherwise(branch, monkeypatch):
    """Whole, the sum reads all the convolution holds; in slices, less: the graph of the first run lacks that."""
    inputs, params, ops, axis = WINDOWS["conv_beside_what_it_read"]
    net = _Net(inputs, params, ops, "float16")
    weights = params["w"].size * 2
    whole = _a_splitter(branch, net, (axis, 1), 1 << 30, monkeypatch)[1].peak_device_bytes
    _, spec, splitter = _a_splitter(branch, net, (axis, 1), whole * 2 // 3 + weights, monkeypatch)
    x, rows = spec.sliced_input_tids[0], net.values[net.names["x"]].shape[axis]
    assert 1 < spec.slice_len < rows

    def ran(n):
        shape = list(net.values[net.names["x"]].shape)
        shape[axis] = n
        return splitter._executor(splitter._parts_of({x: np.zeros(shape)})[1])
    short, long = ran(spec.slice_len), ran(rows)
    assert long is not short and long is ran(rows)


def test_a_slice_of_another_length_than_planned_is_never_written(branch, monkeypatch):
    net = _Net(G2, dict(w=R(4, 4, 3, 3)), _conv(None, "x", "w", [1, 1], [1, 1], [1, 1]), "float16")
    host, spec, splitter = _a_splitter(branch, net, (2, 1), 1 << 30, monkeypatch)
    out, shape = splitter.outputs[0], list(net.values[splitter.outputs[0]].shape)
    shape[2] -= 1
    part = host._Part({out: (0, shape[2] + 1)}, {}, {out: (0, shape[2] + 1)})
    made = {host.output_key(net.dag()["tensors"][out], out): np.zeros(shape)}
    with pytest.raises(RuntimeError, match=f"made {shape[2]} entries of .* not {shape[2] + 1}"):
        splitter._write({}, made, {out: shape[2] + 1}, part)


HALOS = [*(dict(kind="reach", stride=s, pad=p, reach=r) for s in (1, 2, 3) for p in (0, 1, 3) for r in (0, 1, 2, 4)),
         *(dict(kind="pad", left=a, right=b, mode=m) for a in (0, 1, 3) for b in (0, 1, 3)
           for m in ("constant", "replicate", "reflect"))]


@pytest.mark.parametrize("step", HALOS, ids=lambda s: "-".join(map(str, s.values())))
def test_every_window_of_a_halo_gives_the_whole_axis_entries(branch, step):
    """Every window of short axes: the op run on the part it reads makes there what it makes on the whole."""
    host = _side(branch).module("core.module.operation_split_host")

    def run(x):
        if step["kind"] == "pad":
            return _ref_pad(x, [step["left"], step["right"]], step["mode"], 7.0)
        return _ref_conv(x, np.arange(1.0, step["reach"] + 2).reshape(1, 1, -1), None, [step["stride"]], [step["pad"]])
    thin = max(step["left"], step["right"]) if step.get("mode") == "reflect" else 0
    for n in range(max(4, step.get("reach", 0) + 1), 9):
        x = np.arange(1.0, n + 1).reshape(1, 1, -1) ** 2
        whole = run(x)
        made = whole.shape[-1]
        assert host._extent_made(step, n) == made
        for lo in range(made):
            for hi in range(lo + 1, made + 1):
                (start, stop), (first, last) = host._read_window(step, (lo, hi), n, made)
                assert 0 <= start < stop <= n and stop - start > thin and first <= lo and hi <= last, (n, lo, hi)
                part = run(x[..., start:stop])
                assert part.shape[-1] == last - first
                np.testing.assert_array_equal(part[..., lo - first:hi - first], whole[..., lo:hi], err_msg=str((n, lo, hi)))


def test_the_two_passes_of_a_softmax_are_priced(branch, monkeypatch):
    net = _Net(dict(x=R(12, 5)), {}, [_op("aten::softmax", "x", 0, None)], "float16")
    _only(branch, (0, 1), monkeypatch)
    spec = net.planner(net.dag(), branch)(500)
    assert spec.op_class == "two_pass" and spec.num_slices > 1 and spec.h2d_bytes == 2 * 12 * 5 * 2
    assert spec.peak_device_bytes == 6 * 4 * 5 + (2 * 2 * 5 + 3 * 4 * 5) * spec.slice_len


def _cut_along(axis, mode, monkeypatch):
    """The planner tries this axis alone, whatever the op it starts a chain at."""
    host = _side(mode).module("core.module.operation_split_host")
    was = host._axes_of
    monkeypatch.setattr(host, "_axes_of", lambda *a: [c for c in was(*a) if c[0] == axis])


@pytest.mark.parametrize("name", WINDOWS)
def test_a_window_reads_what_its_kernel_reaches(place, name, monkeypatch):
    inputs, params, ops, axis = WINDOWS[name]
    _cut_along(axis, place[0], monkeypatch)
    spec = _staged_as_whole(_Net(inputs, params, ops, place[2]), place, monkeypatch)
    assert spec.split_axis == axis and spec.num_slices > 1


# -- two passes, and values joined or parted --------------------------------------------------------------------------
def test_a_reduction_over_the_cut_axis_is_priced_and_runs_its_op_once(branch, monkeypatch):
    net = _Net(dict(x=R(12, 5)), {}, [_op("aten::sum", "x", [0], False)], "float16")
    host = _side(branch).module("core.module.operation_split_host")
    monkeypatch.setattr(host, "_axes_of", lambda *a: [])
    dag = net.dag()
    spec = net.planner(dag, branch)(200)
    assert isinstance(spec, host.HostStagedSpec) and spec.op_class == "two_pass" and spec.num_slices > 1
    assert spec.peak_device_bytes == 5 * 2 * spec.slice_len + 3 * 8 * 5 <= 200      # its rows; three sums
    parts = host.HostStagedSplitter(dag, spec, lambda *a: None)._parts_of({spec.sliced_input_tids[0]: np.zeros((12, 5))})[1]
    assert len(parts) == 1


@pytest.mark.parametrize("cast, held", [({}, 0), ({"x": 4}, 4), ({"x": 1}, 2)])
def test_a_reduction_is_priced_with_the_wider_of_its_two_copies(branch, cast, held, monkeypatch):
    """Its slice in the narrower dtype it is asked (2 bytes an entry of fp32), or the op's own cast of it."""
    net = _Net(dict(x=R(12, 5)), {}, [_op("aten::sum", "x", [0], False)], "float32")
    host = _side(branch).module("core.module.operation_split_host")
    monkeypatch.setattr(host, "_axes_of", lambda *a: [])
    dag, uid = net.dag(), net.chain[0]
    dag["tensors"][dag["ops"][uid]["output_tensor_ids"][0]]["dtype"] = "float16"
    casts = {uid: {net.ops[uid]["input_tensor_ids"][0]: 60 * n for n in cast.values()}}
    spec = net.planner(dag, branch, casts=casts, beside={u: sum(c.values()) for u, c in casts.items()})(300)
    assert isinstance(spec, host.HostStagedSpec) and spec.op_class == "two_pass", spec
    assert spec.peak_device_bytes == 5 * (4 + max(held, 2)) * spec.slice_len + 3 * 8 * 5


@pytest.mark.parametrize("cast, more", [(4, 0), (12, 0), (16, 4)])
@pytest.mark.parametrize("windowed", [False, True])
def test_the_casts_of_an_op_in_two_passes_are_in_what_it_works_in(branch, windowed, cast, more, monkeypatch):
    """A normalisation holds 12 bytes an entry beside its slice, its fp32 cast among them: only a wider one adds."""
    after = _conv(None, "last", "v", [1, 1], [1, 1], [1, 1]) if windowed else []
    params = dict(w=R(4), b=R(4), **({"v": R(4, 4, 3, 3)} if windowed else {}))
    net = _Net(dict(x=R(1, 4, 32, 6)), params,
               [_op("aten::native_group_norm", "x", "w", "b", 1, 4, 192, 2, 1e-5), *after], "float16")
    host = _side(branch).module("core.module.operation_split_host")
    _only(branch, (2, 1), monkeypatch)
    uid, big = net.chain[0], 1 << 30
    x, most = net.ops[uid]["input_tensor_ids"][0], []
    for n in (0, cast):
        said = {uid: {x: n * 768}}
        spec = net.planner(net.dag(), branch, casts=said, beside={uid: n * 768})(big)
        assert isinstance(spec, host.HostStagedSpec) and bool(spec.windows) == windowed, spec
        most.append((spec.num_slices, spec.peak_device_bytes))
    (slices, bare), (same, held) = most
    rows = spec.slice_len + windowed * min(slices - 1, 2)      # and the edges the convolution after it reads
    assert same == slices and held - bare == more * 4 * 6 * rows


@pytest.mark.parametrize("asked", ["float16", "bfloat16"])
def test_a_reduction_adds_entries_of_the_dtype_it_is_asked(branch, asked, monkeypatch):
    host = _side(branch).module("core.module.operation_split_host")
    if branch != "triton":
        import torch
    x = np.full((4, 6), 1 + 2.0 ** -12, np.float32)            # 1 in either dtype, once cast
    if branch == "triton":
        monkeypatch.setattr(host.nbxtensor, "sum", lambda t, dims, keepdim, dtype: _nbx(
            _numpy(t).astype(np.float32).sum(tuple(dims), keepdims=keepdim), dtype.name))
        monkeypatch.setattr(host.nbxtensor, "add", lambda a, b: _nbx(_numpy(a) + _numpy(b), a.nbx_dtype.name))
        if asked == "bfloat16":                                # numpy has none: the cast asked is what is read
            seen, was = [], Tensor.to
            monkeypatch.setattr(Tensor, "to", lambda t, d: seen.append(d) or was(t, DType.float16))
        dtype, value = getattr(DType, asked), lambda a: _nbx(a, "float32")
    else:
        dtype, value = getattr(torch, asked), torch.from_numpy
    found = host._reduction_statistics(iter([value(x[:3]), value(x[3:])]), "aten::sum", [0], False, 4, dtype)
    np.testing.assert_array_equal(_numpy(found), np.full(6, 4.0, np.float32))
    if branch == "triton" and asked == "bfloat16":
        assert seen == [DType.bfloat16] * 2


@pytest.mark.parametrize("which", ["sliced", "whole", "rest"])
def test_an_op_of_a_chain_is_priced_with_the_copies_of_its_operands(branch, which):
    """`x + w`, x in slices and w a line read whole: the cast of x and what has no operand follow the slice."""
    op_type, shapes = "aten::add", {"x": [12, 5], "w": [1, 5], "out": [12, 5]}
    graph = _one_op(op_type, [_t("x"), _t("w")], shapes)
    uid = graph[0]["execution_order"][0]
    host, plain = _planned(branch, graph, 170)
    said = {"sliced": {"x": 240}, "whole": {"w": 20}, "rest": {}}[which]
    more = {"sliced": 240, "whole": 20, "rest": 120}[which]
    host, spec = _planned(branch, graph, 170, beside={uid: more}, casts={uid: said})
    assert isinstance(spec, host.HostStagedSpec), spec.message()
    fixed = plain.peak_device_bytes - 5 * 2 * 2 * plain.slice_len
    row, whole = {"sliced": (20, 0), "whole": (0, 20), "rest": (10, 0)}[which]
    assert spec.peak_device_bytes == fixed + whole + (5 * 2 * 2 + row) * spec.slice_len <= 170


def test_a_reduction_of_a_whole_stored_tensor_is_refused_by_its_name(branch, monkeypatch):
    net = _Net(dict(x=R(3)), dict(w=R(12, 5)), [_op("aten::sum", "w", [0, 1], False)], "float16")
    host = _side(branch).module("core.module.operation_split_host")
    no = net.planner(net.dag(), branch)(1 << 30)
    assert isinstance(no, host.HostStagedRefusal) and "it reads param::w, a stored tensor" in no.reason, no


def _group_norm(x, w="w", b="b", groups=2, eps=1e-5):
    n, c, *rest = x.shape
    return [_op("aten::native_group_norm", "x", w, b, n, c, int(np.prod(rest)), groups, eps)]


GX, GW = R(5, 4, 11, 6), dict(w=R(4), b=R(4))
TWO_PASS = {
    "native_group_norm_batch": (dict(x=GX), GW, _group_norm(GX), 0, "one_pass"),
    "native_group_norm_rows": (dict(x=GX), GW, _group_norm(GX), 2, "two_pass"),
    "native_group_norm_columns": (dict(x=GX), GW, _group_norm(GX), 3, "two_pass"),
    "native_group_norm_no_weight": (dict(x=GX), {}, _group_norm(GX, None, None), 2, "two_pass"),
    "native_group_norm_bias_alone": (dict(x=GX), dict(b=R(4)), _group_norm(GX, None, "b"), 2, "two_pass"),
    "native_group_norm_eps": (dict(x=GX), GW, _group_norm(GX, eps=0.5), 2, "two_pass"),
    "group_norm_eps": (dict(x=GX), GW, [_op("aten::group_norm", "x", 2, "w", "b", 0.5, True)], 2, "two_pass"),
    "group_norm_batch": (dict(x=GX), GW, [_op("aten::group_norm", "x", 2, "w", "b", 1e-5, True)], 0, "one_pass"),
    "group_norm_rows": (dict(x=GX), GW, [_op("aten::group_norm", "x", 2, "w", "b", 1e-5, True)], 2, "two_pass"),
    "group_norm_then_silu": (dict(x=GX), GW, [*_group_norm(GX), _op("aten::silu", "last")], 2, "two_pass"),
    "group_norm_silu_conv": (dict(x=GX), dict(GW, v=R(6, 4, 3, 3)), [
        *_group_norm(GX), _op("aten::silu", "last", out="mid"),
        *_conv(None, "mid", "v", [1, 1], [1, 1], [1, 1])], 2, "two_pass"),
    "softmax_beside": (dict(x=R(11, 7)), {}, [_op("aten::softmax", "x", -1, None)], 0, "one_pass"),
    "_softmax_beside": (dict(x=R(11, 7)), {}, [_op("aten::_softmax", "x", 1, False)], 0, "one_pass"),
    "softmax_along": (dict(x=R(3, 41)), {}, [_op("aten::softmax", "x", -1, None)], 1, "two_pass"),
    "_softmax_along": (dict(x=R(41, 3)), {}, [_op("aten::_softmax", "x", 0, False)], 0, "two_pass"),
    "_safe_softmax_beside": (dict(x=R(11, 7)), {}, [_op("aten::_safe_softmax", "x", -1)], 0, "one_pass"),
    "_safe_softmax_along": (dict(x=R(3, 41)), {}, [_op("aten::_safe_softmax", "x", -1)], 1, "two_pass"),
    "softmax_then_silu": (dict(x=R(3, 41)), {}, [_op("aten::softmax", "x", 1, None), _op("aten::silu", "last")], 1, "two_pass"),
    **{f"{said}_beside_{'kept' if keep else 'dropped'}": (
        dict(x=R(11, 7, 3)), {}, [_op(f"aten::{said}", "x", [1], keep)], 0, "one_pass")
       for said in ("sum", "mean", "amax", "amin") for keep in (True, False)},
    **{f"vector_norm_{ord:g}_beside_{'kept' if keep else 'dropped'}": (
        dict(x=R(11, 7, 3)), {}, [_op("aten::linalg_vector_norm", "x", ord, [1], keep, kw=dict(dtype=None))], 2 if keep else 1,
        "one_pass") for ord in (1.0, 2.0) for keep in (True, False)},
    "vector_norm_of_an_axis_before": (
        dict(x=R(7, 11, 3)), {}, [_op("aten::linalg_vector_norm", "x", 2.0, [0], False)], 0, "one_pass"),
    "sum_of_an_axis_before": (dict(x=R(7, 11, 3)), {}, [_op("aten::sum", "x", [0], False)], 0, "one_pass")}


@pytest.mark.parametrize("name", TWO_PASS)
def test_a_statistic_of_every_slice_makes_the_whole_answer(place, name, monkeypatch):
    inputs, params, ops, axis, kind = TWO_PASS[name]
    _host_statistics(place, monkeypatch)
    _cut_along(axis, place[0], monkeypatch)
    net = _Net(inputs, params, ops, place[2])
    spec = _staged_as_whole(net, place, monkeypatch)
    assert spec.op_class == kind and spec.num_slices > 1


@pytest.mark.parametrize("axis", [0, 2])
def test_the_three_outputs_of_a_group_norm_are_made(place, axis, monkeypatch):
    _host_statistics(place, monkeypatch)
    _cut_along(axis, place[0], monkeypatch)
    net = _Net(dict(x=GX), GW, _group_norm(GX), place[2])
    outs = net.ops[net.chain[0]]["output_tensor_ids"]
    for i, name in ((1, "mean"), (2, "rstd")):
        net.outputs[name], net.want[name] = outs[i], net.values[outs[i]]
        net.tensors[outs[i]]["output_name"] = name
    spec = _staged_as_whole(net, place, monkeypatch)
    assert spec.num_slices > 1


@pytest.mark.parametrize("keep", [True, False], ids=["kept", "dropped"])
@pytest.mark.parametrize("said", ["sum", "mean", "amax", "amin"])
def test_a_reduction_of_the_cut_axis_is_put_together_from_its_slices(place, said, keep, monkeypatch):
    _host_statistics(place, monkeypatch)
    net = _Net(dict(x=R(41, 6)), {}, [_op(f"aten::{said}", "x", [0], keep)], place[2])
    _runs_here(net, place)
    base = net.executor(place)
    dag = _cut(base)
    host = _side(place[0]).module("core.module.operation_split_host")
    monkeypatch.setattr(host, "_axes_of", lambda *a: [])
    plan = net.planner(dag, place[0])
    spec = plan(41 * 6 * WIDTH[place[2]])
    assert isinstance(spec, host.HostStagedSpec) and spec.op_class == "two_pass", spec
    for got in _in_slices(net, place, spec, base, dag):
        np.testing.assert_allclose(got["end"], net.want["end"], rtol=2e-3 if place[2] == "float16" else 1e-5,
                                   atol=1e-2 if place[2] == "float16" else 1e-5)


@pytest.mark.parametrize("axis, kind", [(0, "one_pass"), (1, "two_pass")])
def test_a_masked_line_of_a_safe_softmax_is_zero_and_never_a_nan(place, axis, kind, monkeypatch):
    if place[0] == "triton" and kind == "one_pass":
        pytest.skip("one pass runs the library's own kernel, whole or cut: nothing of this brick to compare")
    _host_statistics(place, monkeypatch)
    _cut_along(axis, place[0], monkeypatch)
    x = R(11, 41)
    x[2], x[5, ::3] = -np.inf, -np.inf
    net = _Net(dict(x=x), {}, [_op("aten::_safe_softmax", "x", 1)], place[2])
    base = net.executor(place)
    dag = _cut(base)
    host = _side(place[0]).module("core.module.operation_split_host")
    spec = net.planner(dag, place[0])(11 * 41 * WIDTH[place[2]])
    assert isinstance(spec, host.HostStagedSpec) and spec.op_class == kind and spec.num_slices > 1, spec
    assert not net.want["end"][2].any() and np.isfinite(net.want["end"]).all()
    for got in _in_slices(net, place, spec, base, dag):
        near = 2e-2 if place[2] == "float16" else 1e-5
        np.testing.assert_allclose(got["end"], net.want["end"], rtol=near, atol=near)


def _two_passes(place, op, x, *args, **kwargs):
    """`op` on `x` from two slices of its rows, as the splitter calls the two passes: (the answer, its dtype's name)."""
    side = _side(place[0])
    host = side.module("core.module.operation_split_host")
    slices = [side.put(part, place[2], place[1]) for part in np.split(x, 2)]
    found = host._statistics_of(iter(slices), op, x.shape)
    made = [host._from_statistics(op, lambda: found)(part, *args, **kwargs) for part in slices]
    said = made[0].nbx_dtype.name if place[0] == "triton" else str(made[0].dtype)
    return [_numpy(m) for m in made], said.removeprefix("torch.").replace("fp", "float")


@pytest.mark.parametrize("op_type, args, kwargs, wide", [
    ("aten::_softmax", (0, True), {}, True), ("aten::_softmax", (0, False), {}, False),
    ("aten::_softmax", (0,), {"half_to_float": True}, True), ("aten::softmax", (0,), {}, False)])
def test_a_softmax_in_two_passes_answers_in_the_dtype_its_call_asks(place, op_type, args, kwargs, wide, monkeypatch):
    _host_statistics(place, monkeypatch)
    place = (*place[:2], "float16")
    x = R(8, 3)
    op = {"op_type": op_type, "attributes": {"args": [_t("x"), *map(_v, args)], "kwargs": {k: _v(v) for k, v in kwargs.items()}}}
    made, dtype = _two_passes(place, op, x, *args, **kwargs)
    assert dtype == ("float32" if wide else "float16")
    np.testing.assert_allclose(np.concatenate(made), _ref_softmax(x, 0), rtol=2e-2, atol=1e-2)


@pytest.mark.parametrize("op_type, zero", [("aten::softmax", False), ("aten::_softmax", False), ("aten::_safe_softmax", True)])
def test_only_the_safe_softmax_answers_a_masked_line_with_zeros(place, op_type, zero, monkeypatch):
    _host_statistics(place, monkeypatch)
    x = R(8, 3)
    x[:, 1] = -np.inf
    args = (0, False) if op_type == "aten::_softmax" else (0,)
    op = {"op_type": op_type, "attributes": {"args": [_t("x"), *map(_v, args)], "kwargs": {}}}
    made = np.concatenate(_two_passes(place, op, x, *args)[0])
    assert np.isfinite(made[:, [0, 2]]).all()
    assert (made[:, 1] == 0).all() if zero else np.isnan(made[:, 1]).all()


@pytest.mark.parametrize("asked", ["float32", None])
def test_a_sum_in_two_passes_is_not_cut_short_by_the_width_it_reads(place, asked, monkeypatch):
    _host_statistics(place, monkeypatch)
    place = (*place[:2], "float16")
    x = np.full((8, 2), 20000.0, np.float32)
    x[4:, 1] = -20000.0
    dtype = asked and _side(place[0]).put(np.zeros(1), asked, "cpu")
    dtype = dtype if dtype is None else dtype.nbx_dtype if place[0] == "triton" else dtype.dtype
    kwargs = {} if asked is None else {"dtype": dtype}
    op = {"op_type": "aten::sum", "attributes": {
        "args": [_t("x"), {"type": "list", "value": [0]}, _v(False)],
        "kwargs": {} if asked is None else {"dtype": _v(f"torch.{asked}")}}}
    made, said = _two_passes(place, op, x, [0], False, **kwargs)
    # 160000 is over the greatest fp16: an answer asked in fp32 keeps it, one in fp16 is what the
    # branch narrows it to (infinite, or the greatest fp16); the slices add up in fp32 on the way either way
    assert said == (asked or "float16")
    assert made[0][0] == 160000.0 if asked else made[0][0] >= 65504.0
    assert made[0][1] == 0.0


A, B_, C = R(11, 4, 3), R(11, 2, 3), R(11, 4, 3)
JOINED = {
    "cat": (dict(a=A, b=B_), [_op("aten::cat", ("a", "b"), 1)], 0),
    "cat_with_an_empty_one": (dict(a=A, e=np.zeros(0, np.float32), b=B_), [_op("aten::cat", ("a", "e", "b"), 1)], 0),
    "cat_of_one_twice": (dict(a=A), [_op("aten::cat", ("a", "a"), -1)], 0),
    "stack": (dict(a=A, b=C), [_op("aten::stack", ("a", "b"), 1)], 0),
    "stack_before": (dict(a=A, b=C), [_op("aten::stack", ("a", "b"), 0)], 1),
    "split": (dict(a=A), [_op("aten::split", "a", 3, 1)], 0),
    "split_with_sizes": (dict(a=A), [_op("aten::split_with_sizes", "a", [1, 3], 1)], 0),
    "chunk": (dict(a=A), [_op("aten::chunk", "a", 2, 1)], 0),
    "cat_then_silu": (dict(a=A, b=B_), [_op("aten::cat", ("a", "b"), 1), _op("aten::silu", "last")], 0)}


@pytest.mark.parametrize("name", JOINED)
def test_values_joined_beside_the_cut_axis_are_joined_a_slice_at_a_time(place, name, monkeypatch):
    inputs, ops, axis = JOINED[name]
    _cut_along(axis, place[0], monkeypatch)
    spec = _staged_as_whole(_Net(inputs, {}, ops, place[2]), place, monkeypatch, exact="silu" not in name)
    assert spec.op_class == "one_pass" and spec.num_slices > 1


def test_no_long_dash_in_the_files_of_this_brick():
    root = Path(__file__).resolve().parents[3]
    files = [ENGINE / b / "core" / "module" / f"operation_split_{name}.py" for b in ("triton", "pytorch")
             for name in ("host", "host_rules")]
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
