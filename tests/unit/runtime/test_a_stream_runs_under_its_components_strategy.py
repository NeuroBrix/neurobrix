"""A component cut in time runs its chunk graphs under the strategy its plan gave it, as its clip graph does.

Wan2.1-VACE's VAE on a 16 GB card, held on the host by zero3 inside `lazy_sequential`, ran its chunks with no strategy at
all: the chunk stayed on the host and no block of weights came to the card (2026-12-27). Each piece now has a ratchet
of its own, on the component's one grant: a window and a resident budget.

The component is the causal sum of `test_a_flow_opens_a_component_s_stream`, with a weight per block. Both branches'
real executors and strategies; only the moves to the card are recorded instead of made, so no card is needed. A piece refuses
an op whose block is not on the card and a chunk that was not moved there."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.core.module import temporal_stream_runner as TS

pytestmark = pytest.mark.cardless
MIB = 1024 * 1024
OPS, OPS_PER_BLOCK = 6, 2
CARD, HOST = "cuda:0", "cpu"
T = {"type": "symbol", "id": "s1"}


class _Array(np.ndarray):
    """An array that says where it is; what is made from it is on the host until moved."""
    where = HOST

    def contiguous(self):
        return self.copy()

    def copy_(self, other):
        self[...] = other


def _array(values):
    return np.array(values, dtype=np.float32).reshape(1, 1, -1).view(_Array)


def _graph(state_in):
    tensors = {"input::z": {"input_name": "z"}, "out": {"output_name": "wave", "symbolic_shape": {"dims": [1, 1, T]}}}
    if state_in:
        tensors["input::carry"] = {"input_name": "carry"}
    return {"tensors": tensors, "input_tensor_ids": [t for t in tensors if t.startswith("input::")],
            "output_tensor_ids": ["out"]}


def _container(root):
    d = root / "components" / "vae"
    d.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"model_name": root.name}))
    (d / "graph.json").write_text("{}")
    (d / "stream_first.json").write_text(json.dumps(_graph(False)))
    (d / "stream_next.json").write_text(json.dumps(_graph(True)))
    (d / "stream.json").write_text(json.dumps({
        "format": "temporal_stream", "version": 1, "symbol": "s1", "input": "input::z", "output": "out",
        "output_axis": 2, "graphs": {"first": "stream_first.json", "next": "stream_next.json"},
        "clip_graph_sha256": hashlib.sha256(b"{}").hexdigest(), "states": [{"name": "carry"}],
        "conditions": [{"graph": "next", "kind": "multiple", "s": 2, "op": "conv::1", "extent": T}]}))
    return root


class _Seq:
    def get_op_blocks(self):
        return {b: {"first_op": b * OPS_PER_BLOCK, "last_op": b * OPS_PER_BLOCK + 1,
                    "weight_tensor_ids": [f"param::layers.{b}.w"]} for b in range(OPS // OPS_PER_BLOCK)}

    def mark_cpu_weighted_ops_for_transfer(self, _dev):
        return 0

    def override_weightless_op_devices(self, _dev):
        pass


def _host_weight(side):
    """1 MiB held on the host, as the branch reads one."""
    if side == "compiled":
        import torch
        return torch.zeros(MIB // 4)
    return SimpleNamespace(device=SimpleNamespace(kind="cpu"), nbytes=lambda: MIB)


class _Piece:
    """An executor of the component: its clip graph's or a chunk graph's."""

    def __init__(self, kind, bench):
        self.kind, self.bench = kind, bench
        self._weights, self._compiled_seq, self._triton_seq = dict(bench.weights), None, None
        setattr(self, "_compiled_seq" if bench.side == "compiled" else "_triton_seq", _Seq())
        self._persistent_pre_op_callback = self._post_run_hook = None
        self.device = CARD

    def register_op_uid_interceptors(self, _interceptors):
        pass

    def load_weights(self, *_a):
        self._weights = dict(self.bench.weights)

    def unload_weights(self):
        assert self._persistent_pre_op_callback is None, f"{self.kind}: weights given back under a live ratchet"
        self._weights = {}

    def release_run_tensors(self):
        pass

    def run(self, inputs):
        bench = self.bench
        if bench.offloaded:
            assert inputs["z"].where == CARD, f"{self.kind}: its chunk is on the host"
            for op in range(OPS):
                self._persistent_pre_op_callback(op, None)
                held = [s for s in bench.ratchets().values() if s["gpu_cache"]]
                assert [s["executor"] for s in held] == [self], f"{self.kind}: the card holds another graph's blocks"
                assert op // OPS_PER_BLOCK in held[0]["gpu_cache"], f"{self.kind}: op {op} reads a weight on the host"
            self._post_run_hook()
        else:
            assert self._persistent_pre_op_callback is None
        bench.ran.append((self.kind, int(inputs["z"].shape[2])))
        x = inputs["z"]
        before = np.concatenate([inputs.get("carry", _array([0.0])), x], axis=2)
        inputs.clear()
        return {"wave": (x + 10 * before[:, :, :-1]).view(_Array), "carry": x[:, :, -1:]}


class _Bench:
    """One branch's executor over the container, its component `vae` placed by one strategy."""

    def __init__(self, side, plan_strategy, own_strategy, root, monkeypatch):
        self.side, self.offloaded, self.ran, self.moved = side, own_strategy == "zero3", [], []
        self.weights = {f"layers.{b}.w": _host_weight(side) for b in range(OPS // OPS_PER_BLOCK)}
        ex = branch_door.module("core.runtime", "executor", mode=side)
        branch_door.choose(side)
        monkeypatch.setattr(TS, "empty_like_shape", lambda ref, shape: np.empty(shape, dtype=ref.dtype).view(_Array))
        monkeypatch.setattr(ex, "_release_device_memory", lambda *_a, **_k: None)      # the runtime's cache, asked of a card
        LayerStreaming = branch_door.module("strategies", "layer_streaming").LayerStreamingStrategy
        monkeypatch.setattr(LayerStreaming, "_piece_executor", staticmethod(
            lambda _whole, dag, *_a, **_k: _Piece("next" if "input::carry" in dag["tensors"] else "first", self)))
        self._record_the_card(monkeypatch)
        # 1 MiB of resident budget: one block stays on the card between two passes of an executor
        allocations = {"vae": {"device": CARD, "strategy": own_strategy, "resident_weight_mb": 1.0}}
        base = branch_door.module("strategies", "base")
        run = self.run = object.__new__(ex.RuntimeExecutor)
        run.mode, run._nbx_path_str, run._strategy_name = side, str(_container(root)), plan_strategy
        self.clip = _Piece("clip", self)
        run.executors = {"vae": self.clip}
        run.plan = SimpleNamespace(components={"vae": SimpleNamespace(strategy=own_strategy, device=CARD)})
        run.strategy = self._strategy_class(plan_strategy)(base.StrategyContext(
            strategy_name=plan_strategy, allocations=allocations, component_executors=run.executors), plan_strategy)
        if self.offloaded:                      # a strategy that holds the weights itself installs on each executor
            run.strategy.install_for_executor("vae", self.clip)

    @staticmethod
    def _strategy_class(name):
        module, cls = {"zero3": ("zero3", "Zero3Strategy"), "single_gpu": ("single_gpu", "SingleGPUStrategy"),
                       "lazy_sequential": ("lazy_sequential", "LazySequentialStrategy")}[name]
        return getattr(branch_door.module("strategies", module), cls)

    def _record_the_card(self, monkeypatch):
        Zero3 = self._strategy_class("zero3")

        def fetch(_s, state, bidx, _t):
            if bidx in state["blocks"]:
                state["gpu_cache"][bidx] = {}

        def move(_s, tensors, device, async_transfer=False):
            self.moved.extend(tensors)
            out = {k: v.view(_Array) for k, v in tensors.items()}
            for v in out.values():
                v.where = device
            return out
        monkeypatch.setattr(Zero3, "_prefetch_block", fetch)
        monkeypatch.setattr(Zero3, "_wait_for_block", lambda *_a: None)
        monkeypatch.setattr(Zero3, "_install_block_on_arena", lambda *_a: None)
        monkeypatch.setattr(Zero3, "_evict_block", lambda _s, state, bidx, _t: state["gpu_cache"].pop(bidx, None))
        monkeypatch.setattr(Zero3, "_pin_cpu_weights", lambda *_a: None)
        for name in ("zero3", "lazy_sequential"):
            monkeypatch.setattr(self._strategy_class(name), "transfer_dict", move)
        if self.side == "compiled":
            import torch
            monkeypatch.setattr(torch.cuda, "Stream", lambda *_a, **_k: None)

    @property
    def zero3(self):
        s = self.run.strategy
        return s if type(s).__name__ == "Zero3Strategy" else s._zero3_brick

    def ratchets(self):
        return self.zero3._ratchet

    def stream(self, values, schedule):
        return self.run._run_temporal_stream("vae", self.clip, {"z": _array(values)},
                                             {"schedule": schedule}).reshape(-1).tolist()


@pytest.fixture(params=["compiled", "triton"])
def bench(request, monkeypatch, tmp_path):
    if request.param == "compiled":
        pytest.importorskip("torch")
    return lambda plan, own: _Bench(request.param, plan, own, tmp_path / "model", monkeypatch)


PLACED = pytest.mark.parametrize("plan, own", [("single_gpu", "single_gpu"), ("zero3", "zero3"),
                                               ("lazy_sequential", "zero3")])


@PLACED
def test_a_stream_gives_its_clip_under_every_strategy(bench, plan, own):
    b = bench(plan, own)
    assert b.stream([1.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 2]) == [1, 12, 23, 34, 45]
    assert b.ran == [("first", 1), ("next", 2), ("next", 2)]
    # the chunks went to the card and nothing else did: a carried state waits on the host for the op that reads it
    assert b.moved == (["z"] * 3 if b.offloaded else [])


@PLACED
def test_a_reference_image_runs_the_plan_made_for_its_clip(bench, plan, own):
    b = bench(plan, own)
    assert b.stream([7.0], [1, 2, 2]) == [7]
    assert b.stream([1.0, 2.0, 3.0], [1, 2, 2]) == [1, 12, 23]
    assert b.stream([1.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 2]) == [1, 12, 23, 34, 45]
    assert b.ran == [("first", 1), ("first", 1), ("next", 2), ("first", 1), ("next", 2), ("next", 2)]


def test_an_input_no_exact_cut_holds_is_refused_by_name(bench):
    b = bench("single_gpu", "single_gpu")
    with pytest.raises(RuntimeError, match=r"'vae' is given 4 frames and no exact cut.*first chunk of 1 and later ones of 2"):
        b.stream([1.0, 2.0, 3.0, 4.0], [1, 2, 2])
    assert b.ran == []


@pytest.mark.parametrize("plan", ["zero3", "lazy_sequential"])
def test_the_pieces_leave_and_the_component_s_own_graph_stays(bench, plan):
    b = bench(plan, "zero3")
    b.clip.run({"z": b.run._where_it_runs("vae", {"z": _array([1.0])})["z"]})
    assert list(b.ratchets()) == ["vae"]
    b.stream([1.0, 2.0, 3.0], [1, 2])
    assert b.ratchets() == {} and b.zero3._installed == {"vae": b.clip}
    b.clip.run({"z": b.run._where_it_runs("vae", {"z": _array([1.0])})["z"]})       # its ratchet is built again
    assert sorted(b.ratchets()["vae"]["gpu_cache"]) == [0]
    b.run.strategy.uninstall_for_executor("vae", b.clip)
    assert b.ratchets() == {} and b.zero3._installed == {}


@pytest.mark.parametrize("plan", ["zero3", "lazy_sequential"])
@pytest.mark.parametrize("end", ["uninstall_for_executor", "weights_replaced"])
def test_a_component_that_leaves_takes_its_pieces_blocks_with_it(bench, plan, end):
    """The component is unloaded, or its weights replaced, while its stream is open: no piece keeps a block on the card."""
    b = bench(plan, "zero3")
    with b.run.open_stream("vae", (1, 2)) as stream:
        stream.step({"z": _array([1.0])})
        stream.step({"z": _array([2.0, 3.0])})
        held = [s for s in b.ratchets().values() if s["gpu_cache"]]
        assert [sorted(s["gpu_cache"]) for s in held] == [[0]]
        getattr(b.run.strategy, end)("vae")
        assert b.ratchets() == {} and held[0]["gpu_cache"] == {}
        assert set(b.zero3._installed) == (set() if end == "uninstall_for_executor"
                                           else {"vae", "vae::first", "vae::next"})


@pytest.mark.parametrize("plan", ["zero3", "lazy_sequential"])
def test_a_vendor_s_tile_runs_where_the_component_does(bench, plan, monkeypatch):
    b = bench(plan, "zero3")
    b.clip._dag = {"tensors": {"input::z": {"input_name": "z"}, "out": {"output_name": "wave"}},
                   "input_tensor_ids": ["input::z"], "output_tensor_ids": ["out"]}
    tiling = branch_door.module("core.module", "vendor_tiling")
    monkeypatch.setattr(tiling, "run_vendor_tiling", lambda x, _decl, run_tile: run_tile(x))
    out = b.run._run_vendor_tiling("vae", "post_loop", b.clip, {"z": _array([1.0, 2.0])}, {}, {})
    assert out.reshape(-1).tolist() == [1, 12] and b.moved == ["z"]
