"""Unit tests for generalized SSD/RAM/VRAM cascade and NeuroTax across strategies (Lot C2 / #4258).

Covers both PyTorch (`nbx_t214`) and Triton (`nbx_notorch`, zero Torch, works without `pytorch/`):
1. `layer_streaming`: Triton `_TransferStream` + `_PieceWindow` parity with PyTorch, plus SSD->RAM
   readahead of piece `i+1` via `SSDReadaheadRing` (skipping VRAM-resident and host-held pieces).
2. `LOAD_PER_PHASE` strategies (`lazy_sequential`, `component_placement_lazy`, `single_gpu_lifecycle`)
   + cold initial load of resident strategies (`single_gpu`, `component_placement`, `pipeline_parallel`,
   `block_scatter`): NeuroTax `demote_after_phase` (VRAM first, then RAM) and inter-phase RAM preload.
3. `cpu_streaming` (`CPUExecutionStrategy` lazy mode): next-component SSD->RAM prefetch within `cpu_ram_mb`.
4. `disk_tensor_stream.stream_linear_chunks`: bounded 2-slot `SSDReadaheadRing` double-buffer with
   bit-identical outputs and preserved `give_back` / `MADV_DONTNEED`.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import nbxtensor
    _HAS_NBX = True
except ImportError:
    _HAS_NBX = False


def _write_safetensors(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    """Write a minimal valid safetensors shard using numpy only (zero torch)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dt_map = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("int32"): "I32",
        np.dtype("uint16"): "BF16",
    }
    header: Dict[str, Any] = {}
    chunks: List[bytes] = []
    offset = 0
    for name, arr in arrays.items():
        c = np.ascontiguousarray(arr)
        raw = c.tobytes()
        sf_dt = dt_map[c.dtype]
        header[name] = {
            "dtype": sf_dt,
            "shape": list(c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def _payload_offsets(path: Path) -> Dict[str, int]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    base = 8 + hlen
    return {k: base + int(v["data_offsets"][0]) for k, v in hdr.items() if k != "__metadata__"}


class _FakeExecutor:
    """Minimal component executor recording load/unload/run calls and host_held delivery."""

    def __init__(self, device: str, weight_keys: List[str], shard_paths: Optional[List[str]] = None):
        self.device = device
        self._weight_keys = list(weight_keys)
        self._shard_paths = list(shard_paths or [])
        self._weights: Dict[str, Any] = {}
        self._weights_loaded = False
        self.quantize_weights = "none"
        self.load_calls: List[Dict[str, Any]] = []
        self.unload_calls: int = 0
        self.run_calls: int = 0
        self.events: List[str] = []

    def consumed_weight_names(self) -> List[str]:
        return list(self._weight_keys)

    def load_weights(self, nbx_path: str, component: str, shard_map: Any = None, host_held: Any = None) -> None:
        self.load_calls.append({"nbx_path": nbx_path, "component": component, "host_held": host_held})
        self._weights = dict(host_held.host) if host_held is not None and getattr(host_held, "host", None) else {
            k: np.ones((2, 2), dtype=np.float32) for k in self._weight_keys
        }
        self._weights_loaded = True
        self.events.append("load")

    def unload_weights(self) -> None:
        self.unload_calls += 1
        self._weights = {}
        self._weights_loaded = False
        self.events.append("unload")

    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self.run_calls += 1
        self.events.append("run")
        return {"out": inputs.get("x", 1)}


class _FakePiece:
    """Minimal segment executor for testing `_piece_window` + SSD readahead without GPU."""

    def __init__(self, idx: int, device: str, weight_keys: List[str]):
        self.idx = idx
        self.device = device
        self._weight_keys = list(weight_keys)
        self._weights_loaded = False
        self.quantize_weights = "none"
        self.load_calls: List[Any] = []
        self.unload_calls = 0
        self.released_run = 0

    def consumed_weight_names(self) -> List[str]:
        return list(self._weight_keys)

    def load_weights(self, nbx_path: str, component: str, host_held: Any = None) -> None:
        self.load_calls.append(host_held)
        self._weights_loaded = True

    def unload_weights(self, keep_compiled: bool = False) -> None:
        self.unload_calls += 1
        self._weights_loaded = False

    def release_run_tensors(self) -> None:
        self.released_run += 1


# =========================================================================
# 1. layer_streaming: Triton _TransferStream / _PieceWindow parity + SSD->RAM readahead
# =========================================================================


@pytest.mark.skipif(not _HAS_NBX, reason="nbxtensor not installed")
def test_triton_transfer_stream_inert_on_cpu_and_metal(monkeypatch):
    import nbxtensor.device as nbx_dev
    import nbxtensor.memory as nbx_mem
    from neurobrix.triton.strategies.layer_streaming import _TransferStream

    class _DummyStream:
        def __init__(self, dev_idx):
            self.dev_idx = dev_idx
        def close(self):
            pass

    monkeypatch.setattr(nbx_mem, "Stream", _DummyStream)
    monkeypatch.setattr(nbx_dev, "runtime", lambda: SimpleNamespace(gpu_backend=lambda: "cuda"))
    ts = _TransferStream.on("cuda:0")
    assert ts is not None
    ts.close()

    assert _TransferStream.on(None) is None
    assert _TransferStream.on("cpu") is None
    assert _TransferStream.on("mps:0") is None
    assert _TransferStream.on("metal:0") is None

    monkeypatch.setattr(nbx_dev, "runtime", lambda: SimpleNamespace(gpu_backend=lambda: "metal"))
    assert _TransferStream.on("cuda:0") is None


@pytest.mark.skipif(not _HAS_NBX, reason="nbxtensor not installed")
def test_triton_piece_window_overlaps_and_orders_events_and_cleans_on_error():
    from neurobrix.triton.strategies.layer_streaming import _PieceWindow

    events: List[str] = []

    class _FakeTransfer:
        def __init__(self):
            self.closed = False

        def load(self, fn, after):
            events.append(f"t_load(after={after})")
            fn()
            return "ev_ready"

        def compute_waits(self, ready):
            events.append(f"c_wait({ready})")

        def computed(self):
            events.append("c_done")
            return "ev_done"

        def close(self):
            self.closed = True
            events.append("t_close")

    loaded: List[int] = []
    freed: List[int] = []
    prefetched: List[int] = []
    tr = _FakeTransfer()

    with _PieceWindow(
        load=lambda i: loaded.append(i),
        free=lambda i: freed.append(i),
        needs=lambda i: i != 1,  # piece 1 is VRAM-resident
        count=4,
        depth=2,
        transfer=tr,
        ssd_prefetch=lambda i: prefetched.append(i),
    ) as win:
        for i in range(4):
            win.acquire(i)
            events.append(f"compute({i})")
            win.release(i)

    assert loaded == [0, 2, 3], f"held piece 1 must not reload: {loaded}"
    assert freed == [0, 1, 2, 3]
    assert prefetched == [0, 1, 2, 3]
    assert tr.closed
    assert "c_wait(ev_ready)" in events and "c_done" in events and "t_close" in events

    # Error mid-run: unrun prefetched pieces must be freed on __exit__
    freed_err: List[int] = []
    tr2 = _FakeTransfer()
    with pytest.raises(RuntimeError, match="boom"):
        with _PieceWindow(
            load=lambda i: None,
            free=lambda i: freed_err.append(i),
            needs=lambda i: True,
            count=3,
            depth=2,
            transfer=tr2,
        ) as win:
            win.acquire(0)
            raise RuntimeError("boom")
    assert 1 in freed_err and tr2.closed


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_layer_streaming_piece_window_ssd_readahead_skips_held_and_host_held(branch, tmp_path):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("torch not installed")
    if branch == "triton" and not _HAS_NBX:
        pytest.skip("nbxtensor not installed")

    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy

    comp = "model"
    wdir = tmp_path / "components" / comp / "weights"
    _write_safetensors(
        wdir / "model-00001-of-00001.safetensors",
        {
            "block.0.attn.weight": np.arange(4, dtype=np.float32).reshape(2, 2),
            "block.1.attn.weight": np.arange(4, 8, dtype=np.float32).reshape(2, 2),
            "block.2.attn.weight": np.arange(8, 12, dtype=np.float32).reshape(2, 2),
            "block.3.attn.weight": np.arange(12, 16, dtype=np.float32).reshape(2, 2),
        },
    )
    pkg = SimpleNamespace(root_path=str(tmp_path))
    ctx = StrategyContext(
        strategy_name="layer_streaming",
        allocations={comp: ("cpu", {})},
        runtime_package=pkg,
        layer_resident={comp: frozenset({1})},
        layer_host_held={comp: {"pieces": [2], "pinned": []}},
        cpu_ram_mb=256,
    )
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    pieces = [_FakePiece(i, "cpu", [f"block.{i}.attn.weight"]) for i in range(4)]
    pieces[1]._weights_loaded = True  # piece 1 is VRAM-resident

    prefetched_slots: List[Any] = []
    ring = strat._ssd_ring_for(comp, "cpu")
    orig_prefetch = ring.prefetch

    def spy_prefetch(gk, spans):
        prefetched_slots.append(gk)
        return orig_prefetch(gk, spans)

    ring.prefetch = spy_prefetch  # type: ignore[method-assign]

    held = frozenset({1})
    with strat._piece_window(comp, pieces, held, str(tmp_path)) as win:
        # Acquire piece 0 -> should skip piece 1 (VRAM-resident) and piece 2 (host-held) and prefetch piece 3!
        win.acquire(0)
        assert prefetched_slots == [(comp, 3)], f"expected skip of 1 (held) and 2 (host_held), got {prefetched_slots}"
        win.release(0)

        # Acquire piece 3 -> should consume prefetched RAM slot via host_held adapter and release slot!
        win.acquire(3)
        assert pieces[3].load_calls and pieces[3].load_calls[0] is not None
        assert (comp, 3) not in ring, "ring slot must be released after load_weights"
        win.release(3)

    strat.release_host_tier(comp)
    assert comp not in strat._ssd_rings
    if branch == "triton":
        assert "torch" not in sys.modules or _HAS_TORCH


# =========================================================================
# 2. LOAD_PER_PHASE (lazy_sequential, component_placement_lazy, single_gpu_lifecycle)
#    + cold initial load (single_gpu, component_placement, pipeline_parallel, block_scatter)
# =========================================================================


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_single_gpu_lifecycle_neurotax_demotion_and_plain_eager_parity(branch):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("torch not installed")
    if branch == "triton" and not _HAS_NBX:
        pytest.skip("nbxtensor not installed")

    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.single_gpu import SingleGPUStrategy
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.single_gpu import SingleGPUStrategy

    # 2a. Plain eager without topology or transient_components keeps everything
    execs_plain = {c: _FakeExecutor("cuda:0", ["norm.weight"]) for c in ("text_encoder", "transformer", "vae")}
    ctx_plain = StrategyContext(
        strategy_name="single_gpu",
        allocations={c: ("cuda:0", {}) for c in execs_plain},
        component_executors=execs_plain,
        loading_mode="eager",
    )
    s_plain = SingleGPUStrategy(ctx_plain)
    for c in execs_plain:
        assert s_plain._keeps(c)

    # 2b. Iterative topology: NeuroTax weight_residency_tier marks pre_loop text_encoder demote_after_phase=True
    topo = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": ["transformer"]}, "post_loop": ["vae"]},
        "components": {"text_encoder": {"role": "text_encoder"}, "transformer": {"role": "transformer"}, "vae": {"role": "vae"}},
    }
    execs = {c: _FakeExecutor("cuda:0", ["norm.weight"]) for c in ("text_encoder", "transformer", "vae")}
    for e in execs.values():
        e._weights = {"norm.weight": object()}
        e._weights_loaded = True
    ctx = StrategyContext(
        strategy_name="single_gpu_lifecycle",
        allocations={c: ("cuda:0", {}) for c in execs},
        component_executors=execs,
        loading_mode="eager",
        transient_components=frozenset({"text_encoder"}),
        topology=topo,
    )
    s = SingleGPUStrategy(ctx, "single_gpu_lifecycle")
    assert not s._keeps("text_encoder")
    assert s._keeps("transformer")

    # Demotion order: VRAM unloaded first, then RAM slot released
    release_order: List[str] = []
    orig_ul = execs["text_encoder"].unload_weights
    execs["text_encoder"].unload_weights = lambda: (release_order.append("vram"), orig_ul())
    orig_demote_ram = s._demote_component_ram
    s._demote_component_ram = lambda c: (release_order.append("ram"), orig_demote_ram(c))

    s.unload_weights("text_encoder")
    assert release_order == ["vram", "ram"], f"VRAM must be freed before RAM: {release_order}"
    s.unload_weights("transformer")
    assert execs["transformer"].unload_calls == 0


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
@pytest.mark.parametrize("strat_kind", ["lazy_sequential", "component_placement_lazy", "single_gpu_lifecycle", "cpu_streaming"])
def test_phase_and_cpu_streaming_prefetch_next_component_and_demote(branch, strat_kind, tmp_path):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("torch not installed")
    if branch == "triton" and not _HAS_NBX:
        pytest.skip("nbxtensor not installed")

    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.component_placement import ComponentPlacementLazyStrategy
        from neurobrix.pytorch.strategies.cpu_execution import CPUExecutionStrategy
        from neurobrix.pytorch.strategies.lazy_sequential import LazySequentialStrategy
        from neurobrix.pytorch.strategies.single_gpu import SingleGPUStrategy
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.component_placement import ComponentPlacementLazyStrategy
        from neurobrix.triton.strategies.cpu_execution import CPUExecutionStrategy
        from neurobrix.triton.strategies.lazy_sequential import LazySequentialStrategy
        from neurobrix.triton.strategies.single_gpu import SingleGPUStrategy

    comps = ("text_encoder", "transformer", "vae")
    for idx, c in enumerate(comps):
        _write_safetensors(
            tmp_path / "components" / c / "weights" / "model.safetensors",
            {"norm.weight": np.full((2, 2), float(idx + 1), dtype=np.float32)},
        )
    dev = "cpu" if strat_kind == "cpu_streaming" else "cuda:0"
    execs = {c: _FakeExecutor(dev, ["norm.weight"]) for c in comps}
    topo = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": ["transformer"]}, "post_loop": ["vae"]},
    }
    ctx = StrategyContext(
        strategy_name=strat_kind,
        allocations={c: (dev, {}) for c in comps},
        component_executors=execs,
        runtime_package=SimpleNamespace(root_path=str(tmp_path)),
        loading_mode="lazy" if strat_kind != "single_gpu_lifecycle" else "eager",
        transient_components=frozenset({"text_encoder", "vae"}) if strat_kind == "single_gpu_lifecycle" else frozenset(),
        topology=topo,
        cpu_ram_mb=256,
    )
    if strat_kind == "lazy_sequential":
        strat = LazySequentialStrategy(ctx, "lazy_sequential")
    elif strat_kind == "component_placement_lazy":
        strat = ComponentPlacementLazyStrategy(ctx, "component_placement_lazy")
    elif strat_kind == "single_gpu_lifecycle":
        strat = SingleGPUStrategy(ctx, "single_gpu_lifecycle")
    else:
        strat = CPUExecutionStrategy(ctx, "cpu_execution")

    try:
        # Phase 1: run text_encoder -> should prefetch transformer into SSDReadaheadRing!
        strat.execute_component("text_encoder", "pre_loop", {"x": 1})
        ring = getattr(strat, "_cascade_ssd_ring", None)
        assert ring is not None and "transformer" in ring, f"{strat_kind} ({branch}) must prefetch next component"
        strat.unload_weights("text_encoder")
        assert execs["text_encoder"].unload_calls == 1
        assert "text_encoder" not in ring

        # Phase 2: run transformer -> should consume prefetched host_held and prefetch vae!
        strat.execute_component("transformer", "loop", {"x": 2})
        assert execs["transformer"].load_calls[-1]["host_held"] is not None, "must load from prefetched RAM buffer"
        assert "vae" in ring, "must prefetch vae during transformer compute"
    finally:
        ring_c = getattr(strat, '_cascade_ssd_ring', None)
        if ring_c is not None:
            ring_c.close()


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_cold_initial_load_resident_strategies_prefetches_in_execution_order(branch, tmp_path):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("torch not installed")
    if branch == "triton" and not _HAS_NBX:
        pytest.skip("nbxtensor not installed")

    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.block_scatter import BlockScatterStrategy
        from neurobrix.pytorch.strategies.component_placement import ComponentPlacementStrategy
        from neurobrix.pytorch.strategies.pipeline_parallel import PipelineParallelStrategy
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.block_scatter import BlockScatterStrategy
        from neurobrix.triton.strategies.component_placement import ComponentPlacementStrategy
        from neurobrix.triton.strategies.pipeline_parallel import PipelineParallelStrategy

    comps = ("enc", "core")
    for c in comps:
        _write_safetensors(
            tmp_path / "components" / c / "weights" / "model.safetensors",
            {"norm.weight": np.ones((2, 2), dtype=np.float32)},
        )
    topo = {"flow": {"type": "iterative_process", "pre_loop": ["enc"], "loop": {"components": ["core"]}, "post_loop": []}}

    for cls in (ComponentPlacementStrategy, BlockScatterStrategy, PipelineParallelStrategy):
        execs = {c: _FakeExecutor("cpu", ["norm.weight"]) for c in comps}
        ctx = StrategyContext(
            strategy_name=cls.__name__.lower(),
            allocations={c: ("cpu", {}) for c in comps},
            component_executors=execs,
            runtime_package=SimpleNamespace(root_path=str(tmp_path)),
            loading_mode="eager",
            topology=topo,
            cpu_ram_mb=256,
        )
        strat = cls(ctx)
        try:
            if cls is PipelineParallelStrategy:
                strat._load_pp_weights("enc")
            else:
                strat.execute_component("enc", "pre_loop", {"x": 1})
            ring = getattr(strat, "_cascade_ssd_ring", None)
            assert ring is not None and "core" in ring, f"{cls.__name__} ({branch}) must prefetch next component on cold load"
        finally:
            ring_c = getattr(strat, '_cascade_ssd_ring', None)
        if ring_c is not None:
            ring_c.close()


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_phase_cascade_respects_ram_budget_and_metal_inert(branch, tmp_path):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("torch not installed")
    if branch == "triton" and not _HAS_NBX:
        pytest.skip("nbxtensor not installed")

    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.lazy_sequential import LazySequentialStrategy
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.lazy_sequential import LazySequentialStrategy

    # Create a 2 MB shard so cpu_ram_mb=1 refuses prefetch
    big = np.zeros((512, 1024), dtype=np.float32)  # 2 MiB
    _write_safetensors(tmp_path / "components" / "c1" / "weights" / "m.safetensors", {"norm.weight": np.ones((2, 2), dtype=np.float32)})
    _write_safetensors(tmp_path / "components" / "c2" / "weights" / "m.safetensors", {"norm.weight": big})
    execs = {"c1": _FakeExecutor("cpu", ["norm.weight"]), "c2": _FakeExecutor("cpu", ["norm.weight"])}
    ctx = StrategyContext(
        strategy_name="lazy_sequential",
        allocations={"c1": ("cpu", {}), "c2": ("cpu", {})},
        component_executors=execs,
        runtime_package=SimpleNamespace(root_path=str(tmp_path)),
        cpu_ram_mb=1,  # 1 MiB < 2 MiB
    )
    strat = LazySequentialStrategy(ctx, "lazy_sequential")
    assert strat._prefetch_next_component("c1") is False

    # Unified Metal/MPS: ring is inert -> prefetch returns False
    ctx_mps = StrategyContext(
        strategy_name="lazy_sequential",
        allocations={"c1": ("mps:0", {}), "c2": ("mps:0", {})},
        component_executors={"c1": _FakeExecutor("mps:0", ["norm.weight"]), "c2": _FakeExecutor("mps:0", ["norm.weight"])},
        runtime_package=SimpleNamespace(root_path=str(tmp_path)),
        cpu_ram_mb=512,
    )
    strat_mps = LazySequentialStrategy(ctx_mps, "lazy_sequential")
    assert strat_mps._prefetch_next_component("c1") is False
    ring_m = getattr(strat_mps, '_cascade_ssd_ring', None)
    if ring_m is not None:
        ring_m.close()


# =========================================================================
# 3. disk_tensor_stream.stream_linear_chunks: SSDReadaheadRing double-buffer
# =========================================================================


@pytest.mark.skipif(not _HAS_NBX, reason="nbxtensor not installed")
@pytest.mark.parametrize("site", ["piece", "component"])
def test_a_triton_slot_read_ahead_hands_its_weights_over_under_the_librarys_own_dtype(site, tmp_path):
    """The weights of a prefetched slot reach the loader as (bytes, shape, dtype), the dtype being an
    `nbxtensor.DType`: it is what `stored_dtype_in_compute` compares and what the library reads the bytes by. The
    dtype a tensor shows (`Tensor.dtype`) is Triton's, equal to none of them, and fp32 bytes were then read as fp64."""
    from nbxtensor import DType
    from neurobrix.triton.strategies.base import StrategyContext
    from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy
    from neurobrix.triton.strategies.single_gpu import SingleGPUStrategy
    from neurobrix.triton.strategies.ssd_readahead import scan_shard_spans
    from neurobrix.triton.weight_loader import stored_dtype_in_compute

    shard = tmp_path / "components" / "text" / "weights" / "model-00001-of-00001.safetensors"
    arrays = {"full": np.arange(4, dtype=np.float32).reshape(2, 2), "half": np.arange(6, dtype=np.float16),
              "brain": np.arange(16000, 16008, dtype=np.uint16).reshape(2, 4)}
    _write_safetensors(shard, arrays)
    ctx = StrategyContext(strategy_name="layer_streaming", allocations={"text": ("cpu", {})}, cpu_ram_mb=256,
                          runtime_package=SimpleNamespace(root_path=str(tmp_path)))
    strat = LayerStreamingStrategy(ctx, "layer_streaming")
    handed: Dict[str, tuple] = {}

    class _Reads(_FakePiece):
        def load_weights(self, nbx_path, component, host_held=None):
            handed.update({k: (bytes(raw), shape, dtype) for k, (raw, shape, dtype) in host_held.host.items()})

    piece = _Reads(0, "cpu", list(arrays))
    ring = strat._ssd_ring_for("text", "cpu")
    slot = ("text", 0) if site == "piece" else "text"
    assert ring.prefetch(slot, tuple(scan_shard_spans([str(shard)]).values()))
    if site == "piece":
        assert strat._load_from_ssd_ring(ring, slot, "text", piece, str(tmp_path))
    else:
        whole = SingleGPUStrategy(ctx, "single_gpu")
        whole.resolve_artifact_path = lambda name: str(tmp_path)
        assert whole._apply_ring_host_load(ring, piece, "text", ring.acquire(slot), "cpu")

    assert {k: v[2] for k, v in handed.items()} == {
        "full": DType.float32, "half": DType.float16, "brain": DType.bfloat16}
    assert {k: stored_dtype_in_compute(v[2], DType.float16) for k, v in handed.items()} == dict.fromkeys(
        arrays, DType.float16)
    assert {k: v[:2] for k, v in handed.items()} == {k: (a.tobytes(), a.shape) for k, a in arrays.items()}


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_stream_linear_chunks_ssd_readahead_ring_bit_identical_and_bounded(branch, tmp_path, monkeypatch):
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("torch not installed")
    if branch == "triton" and not _HAS_NBX:
        pytest.skip("nbxtensor not installed")

    shard = tmp_path / "head.safetensors"
    rng = np.random.default_rng(42)
    w_np = rng.standard_normal((12, 8)).astype(np.float32)
    h_np = rng.standard_normal((2, 8)).astype(np.float32)
    _write_safetensors(shard, {"lm_head.weight": w_np})
    off = _payload_offsets(shard)["lm_head.weight"]

    if branch == "pytorch":
        import torch
        from neurobrix.pytorch.mapped_pages import ShardMaps
        import neurobrix.pytorch.strategies.disk_tensor_stream as dts
        from neurobrix.pytorch.strategies.ssd_readahead import SSDReadaheadRing

        maps = ShardMaps(no_cache=True)
        h = torch.from_numpy(h_np)
        ref = dts.stream_linear_chunks(maps, str(shard), off, h, 12, 8, "F32", chunk_bytes=96)

        # Exercise bounded 2-slot SSDReadaheadRing path on a discrete-device stream
        prefetched_rows: List[int] = []
        max_slots_seen = 0
        final_len: List[int] = []

        class _SpyRing(SSDReadaheadRing):
            def prefetch(self, gk, spans):
                nonlocal max_slots_seen
                prefetched_rows.append(int(gk))
                res = super().prefetch(gk, spans)
                max_slots_seen = max(max_slots_seen, len(self))
                return res

            def close(self):
                final_len.append(len(self))
                super().close()

        class _FakeCudaHidden:
            def __init__(self, t):
                self._t = t
                self.shape = t.shape
                self.dtype = t.dtype
                self.device = "cuda:0"

            def to(self, dtype):
                return self._t.to(dtype)

        orig_empty = torch.empty
        orig_matmul = torch.matmul
        monkeypatch.setattr(dts, "SSDReadaheadRing", _SpyRing)
        monkeypatch.setattr(dts, "_acquire_chunk_weight", lambda ring, sm, span, sr, dev: (
            (ring.acquire(sr, [span])["w"], ring.release(sr))[0] if (ring is not None and ring.active)
            else dts.read_mapped_tensor(sm, span.shard_path, span.offset, span.shape, span.sf_dtype, device="cpu")
        ))
        monkeypatch.setattr(dts.torch, "empty", lambda shape, dtype=None, device=None: orig_empty(shape, dtype=dtype, device="cpu"))
        monkeypatch.setattr(dts.torch, "matmul", lambda a, b: orig_matmul(a._t if isinstance(a, _FakeCudaHidden) else a, b))

        got = dts.stream_linear_chunks(maps, str(shard), off, _FakeCudaHidden(h), 12, 8, "F32", chunk_bytes=96)
        assert torch.equal(got, ref), "output bytes must be strictly identical"
        assert prefetched_rows == [3, 6, 9], f"expected sequential next-chunk prefetch, got {prefetched_rows}"
        assert max_slots_seen <= 2
        assert final_len and all(n == 0 for n in final_len), f"all chunk slots must be released before close: {final_len}"
    else:
        import nbxtensor
        from neurobrix.triton.mapped_pages import ShardMaps
        import neurobrix.triton.strategies.disk_tensor_stream as dts
        from neurobrix.triton.strategies.ssd_readahead import SSDReadaheadRing

        monkeypatch.setattr(nbxtensor, "transpose", lambda t, d0, d1: nbxtensor.from_numpy(np.swapaxes(t.numpy(), d0, d1), device="cpu"))
        monkeypatch.setattr(nbxtensor, "matmul", lambda a, b, contract_half=None: nbxtensor.from_numpy(
            (a._t.numpy() if hasattr(a, "_t") else a.numpy()) @ b.numpy(), device="cpu"
        ))
        monkeypatch.setattr(nbxtensor, "empty", lambda shape, dtype=None, device=None: nbxtensor.from_numpy(np.empty(shape, dtype=np.float32), device="cpu"))

        maps = ShardMaps(no_cache=True)
        h = nbxtensor.from_numpy(h_np, device="cpu")
        ref = dts.stream_linear_chunks(maps, str(shard), off, h, 12, 8, "F32", chunk_bytes=96)

        prefetched_rows = []
        max_slots_seen = 0
        final_len = []

        class _SpyRing(SSDReadaheadRing):
            def prefetch(self, gk, spans):
                nonlocal max_slots_seen
                prefetched_rows.append(int(gk))
                res = super().prefetch(gk, spans)
                max_slots_seen = max(max_slots_seen, len(self))
                return res

            def close(self):
                final_len.append(len(self))
                super().close()

        class _FakeCudaNBX:
            def __init__(self, t):
                self._t = t
                self.shape = t.shape
                self.dtype = t.dtype
                self.device = "cuda:0"

            def to(self, dtype):
                return self._t.to(dtype)

        monkeypatch.setattr(dts, "SSDReadaheadRing", _SpyRing)
        monkeypatch.setattr(dts, "_move_host_chunk", lambda t, dev: t)
        got = dts.stream_linear_chunks(maps, str(shard), off, _FakeCudaNBX(h), 12, 8, "F32", chunk_bytes=96)
        assert np.array_equal(got.numpy(), ref.numpy()), "output bytes must be strictly identical"
        assert prefetched_rows == [3, 6, 9], f"expected sequential next-chunk prefetch, got {prefetched_rows}"
        assert max_slots_seen <= 2
        assert final_len and all(n == 0 for n in final_len), f"all chunk slots must be released before close: {final_len}"


# =========================================================================
# 4. QA R1 regression guards (Fix 1..4)
# =========================================================================


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_single_gpu_eager_with_iterative_topology_keeps_everything(branch):
    """Plain single_gpu eager must NEVER demote components even when topology is iterative_process (MOTEUR.md 17)."""
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("torch not installed")
    if branch == "triton" and not _HAS_NBX:
        pytest.skip("nbxtensor not installed")

    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.single_gpu import SingleGPUStrategy
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.single_gpu import SingleGPUStrategy

    topo = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": ["transformer"]}, "post_loop": ["vae"]},
        "components": {"text_encoder": {"role": "text_encoder"}, "transformer": {"role": "transformer"}, "vae": {"role": "vae"}},
    }
    execs = {c: _FakeExecutor("cuda:0", ["norm.weight"]) for c in ("text_encoder", "transformer", "vae")}
    for e in execs.values():
        e._weights = {"norm.weight": object()}
        e._weights_loaded = True
    ctx = StrategyContext(
        strategy_name="single_gpu",
        allocations={c: ("cuda:0", {}) for c in execs},
        component_executors=execs,
        loading_mode="eager",
        transient_components=frozenset(),
        topology=topo,
    )
    s = SingleGPUStrategy(ctx, "single_gpu")
    for c in execs:
        assert s._keeps(c), f"plain single_gpu eager must keep {c} even with iterative topology"
        s.unload_weights(c)
        assert execs[c].unload_calls == 0


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")
def test_pytorch_ssd_ring_aligns_bf16_to_placement_dtype(tmp_path):
    """BF16 weights loaded from SSDReadaheadRing must align to placement torch dtype (F32 CPU / F16 V100), keeping I64."""
    import torch
    from neurobrix.pytorch.strategies.base import StrategyContext
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    from neurobrix.pytorch.strategies.lazy_sequential import LazySequentialStrategy

    bf16_raw = torch.tensor([[1.5, -2.0], [0.25, 4.0]], dtype=torch.bfloat16).view(torch.uint16).numpy()
    idx_raw = np.array([0, 1, 2], dtype=np.int32)
    _write_safetensors(
        tmp_path / "components" / "model" / "weights" / "model.safetensors",
        {"block.0.attn.weight": bf16_raw, "block.0.pos_idx": idx_raw},
    )

    class _DtypePiece(_FakePiece):
        def __init__(self, target_dt):
            super().__init__(0, "cpu", ["block.0.attn.weight", "block.0.pos_idx"])
            self._target_dt = target_dt
            self.seen_dtypes: Dict[str, Any] = {}
            self.host_held = None

        def _placement_torch_dtype(self):
            return self._target_dt

        def load_weights(self, nbx_path: str, component: str, host_held: Any = None) -> None:
            self.host_held = host_held  # mimics GraphExecutor.load_weights
            if host_held is not None and host_held.host is not None:
                self.seen_dtypes = {k: v.dtype for k, v in host_held.host.items()}
            self._weights_loaded = True

    for expected_dt in (torch.float32, torch.float16):
        ctx = StrategyContext(
            strategy_name="layer_streaming",
            allocations={"model": ("cpu", {})},
            runtime_package=SimpleNamespace(root_path=str(tmp_path)),
            cpu_ram_mb=256,
        )
        strat = LayerStreamingStrategy(ctx, "layer_streaming")
        piece = _DtypePiece(expected_dt)
        ring = strat._ssd_ring_for("model", "cpu")
        spans = strat._piece_ssd_spans("model", [piece], str(tmp_path))[0]
        ring.prefetch(("model", 0), spans)
        strat._load_piece("model", 0, piece, str(tmp_path))
        assert piece.seen_dtypes["block.0.attn.weight"] == expected_dt
        assert piece.seen_dtypes["block.0.pos_idx"] == torch.int32
        assert piece.host_held is None, "transient host_held must be cleared to avoid RAM leak"
        strat.release_host_tier("model")


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_transient_host_held_cleared_after_load_no_ram_leak(branch, tmp_path):
    """After _apply_ring_host_load, executor.host_held is None and transient.host is None (no host RAM leak)."""
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("torch not installed")
    if branch == "triton" and not _HAS_NBX:
        pytest.skip("nbxtensor not installed")

    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.cpu_execution import CPUExecutionStrategy
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.cpu_execution import CPUExecutionStrategy

    for c in ("c1", "c2"):
        _write_safetensors(
            tmp_path / "components" / c / "weights" / "model.safetensors",
            {"norm.weight": np.ones((2, 2), dtype=np.float32)},
        )

    captured_transient: List[Any] = []

    class _LeakyExec(_FakeExecutor):
        def __init__(self):
            super().__init__("cpu", ["norm.weight"])
            self.host_held = None

        def load_weights(self, nbx_path: str, component: str, shard_map: Any = None, host_held: Any = None) -> None:
            self.host_held = host_held  # mimics GraphExecutor.load_weights saving self.host_held
            if host_held is not None:
                captured_transient.append(host_held)
            super().load_weights(nbx_path, component, shard_map=shard_map, host_held=host_held)

    execs = {"c1": _LeakyExec(), "c2": _LeakyExec()}
    ctx = StrategyContext(
        strategy_name="cpu_execution",
        allocations={"c1": ("cpu", {}), "c2": ("cpu", {})},
        component_executors=execs,
        runtime_package=SimpleNamespace(root_path=str(tmp_path)),
        loading_mode="lazy",
        cpu_ram_mb=256,
    )
    strat = CPUExecutionStrategy(ctx, "cpu_execution")
    try:
        strat.execute_component("c1", "pre_loop", {"x": 1})
        strat.execute_component("c2", "loop", {"x": 2})
        assert captured_transient, "c2 must have loaded via transient host_held"
        assert execs["c2"].host_held is None, "executor.host_held must be cleared in finally"
        assert captured_transient[0].host is None, "transient.host must be cleared in finally"
    finally:
        strat.cleanup()


@pytest.mark.skipif(not _HAS_NBX, reason="nbxtensor not installed")
def test_triton_transfer_stream_chains_default_stream_before_mark(monkeypatch):
    """Triton _TransferStream.load must chain default stream (handle=0) into self._stream before mark()."""
    import nbxtensor.memory as nbx_mem
    from neurobrix.triton.strategies.layer_streaming import _TransferStream

    call_log: List[str] = []

    class _MockStream:
        def __init__(self, dev_idx, handle=None):
            self.dev_idx = dev_idx
            self.handle = handle if handle is not None else 42

        def after(self, other):
            h = getattr(other, "handle", other)
            call_log.append(f"s{self.handle}.after({h})")

        def mark(self):
            call_log.append(f"s{self.handle}.mark")
            return "ev_ready"

        def close(self):
            call_log.append(f"s{self.handle}.close")

    monkeypatch.setattr(nbx_mem, "Stream", _MockStream)
    ts = _TransferStream(0, _MockStream(0, handle=7))
    ev = ts.load(lambda: call_log.append("fn"), after="ev_prev")
    assert ev == "ev_ready"
    assert call_log == ["s7.after(ev_prev)", "fn", "s7.after(0)", "s7.mark"], f"unexpected order: {call_log}"


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_phase_cascade_excludes_zero3_expert_store_layer_streaming_and_expert_files(branch, tmp_path):
    """_PhaseCascadeMixin must not prefetch or host_held-load zero3, expert_store, layer_streaming or _expert_files."""
    if branch == "pytorch" and not _HAS_TORCH:
        pytest.skip("torch not installed")
    if branch == "triton" and not _HAS_NBX:
        pytest.skip("nbxtensor not installed")

    if branch == "pytorch":
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.lazy_sequential import LazySequentialStrategy
    else:
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.lazy_sequential import LazySequentialStrategy

    comps = ("c0", "c_zero3", "c_exp", "c_ls", "c_ef")
    for c in comps:
        _write_safetensors(
            tmp_path / "components" / c / "weights" / "model.safetensors",
            {"norm.weight": np.ones((2, 2), dtype=np.float32)},
        )
    execs = {c: _FakeExecutor("cuda:0", ["norm.weight"]) for c in comps}
    execs["c_ef"]._expert_files = True
    allocs = {
        "c0": {"device": "cuda:0", "strategy": "single_gpu"},
        "c_zero3": {"device": "cuda:0", "strategy": "zero3"},
        "c_exp": {"device": "cuda:0", "strategy": "expert_store"},
        "c_ls": {"device": "cuda:0", "strategy": "single_gpu"},
        "c_ef": {"device": "cuda:0", "strategy": "single_gpu"},
    }
    ctx = StrategyContext(
        strategy_name="lazy_sequential",
        allocations=allocs,
        component_executors=execs,
        runtime_package=SimpleNamespace(root_path=str(tmp_path)),
        layer_segments={"c_ls": [["op0", "op1"]]},
        cpu_ram_mb=256,
    )
    strat = LazySequentialStrategy(ctx, "lazy_sequential")
    assert strat._prefetch_next_component("c0") is False
    for blocked in ("c_zero3", "c_exp", "c_ls", "c_ef"):
        assert strat._cascade_eligible(blocked, execs[blocked]) is False
