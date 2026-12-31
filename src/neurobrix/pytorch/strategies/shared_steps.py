"""Strategy steps the compiled and the Triton strategies ran alike, body for body - written once (Hocine Benkelaya 2026-10-29).

One mixin per strategy, inherited first by its PyTorch class (the Triton classes inherit their twin,
`neurobrix.triton.strategies.shared_steps`); the tensors they move go through the strategy's own transfer methods.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

if TYPE_CHECKING:
    from neurobrix.pytorch.strategies.base import StrategyContext




class _PhaseCascadeMixin:
    """Bounded SSD->RAM readahead and NeuroTax mono-phase demotion shared by phase and resident strategies."""

    def _execution_order(self) -> List[str]:
        """First-execution order of components from `context.topology` flow stages, then remaining allocations."""
        topology = getattr(self.context, "topology", None) or {}
        flow = topology.get("flow") or {} if isinstance(topology, dict) else {}
        ordered: List[str] = []
        seen: Set[str] = set()
        for group in (
            flow.get("pre_loop") or (),
            (flow.get("loop") or {}).get("components") or (),
            flow.get("post_loop") or (),
            flow.get("execution_order") or (),
            getattr(self.context, "allocations", None) or (),
        ):
            for name in group:
                if name not in seen:
                    seen.add(name)
                    ordered.append(name)
        return ordered

    def _should_demote_after_phase(self, component_name: str) -> bool:
        """Ask NeuroTax (`weight_residency_tier`) whether `component_name` is mono-phase (`demote_after_phase`)."""
        transient = getattr(self.context, "transient_components", frozenset()) or frozenset()
        topology = getattr(self.context, "topology", None) or {}
        if not transient and not topology:
            return False
        from neurobrix.core.flow.residency import released_after_run
        from neurobrix.pytorch.neurotax import weight_residency_tier
        single_phase = (component_name in transient) or released_after_run(topology, component_name)
        comp_meta = (topology.get("components") or {}).get(component_name) if isinstance(topology, dict) else None
        comp_role = (comp_meta.get("role") if isinstance(comp_meta, dict) else None) or component_name
        executor = (getattr(self.context, "component_executors", None) or {}).get(component_name)
        sample_key = "norm.weight"
        fn = getattr(executor, "consumed_weight_names", None) if executor is not None else None
        if callable(fn):
            for k in fn() or ():
                bare = k[7:] if k.startswith("param::") else (k[8:] if k.startswith("buffer::") else k)
                try:
                    return bool(weight_residency_tier(bare, component_role=comp_role, single_phase=single_phase).demote_after_phase)
                except ValueError:
                    continue
        return bool(weight_residency_tier(sample_key, component_role=comp_role, single_phase=single_phase).demote_after_phase)

    def _cascade_device_for(self, component_name: str, fallback: Optional[str] = None) -> str:
        """Resolve the target device string for `component_name`."""
        alloc = (getattr(self.context, "allocations", None) or {}).get(component_name)
        if isinstance(alloc, dict) and alloc.get("device"):
            return str(alloc["device"])
        if isinstance(alloc, tuple) and alloc:
            return str(alloc[0])
        return str(fallback or getattr(self, "device", None) or getattr(self, "primary_device", None) or "cpu")

    def _cascade_ring(self, device: str) -> Any:
        """Lazily create the bounded 2-slot `SSDReadaheadRing` within `pinned_cap_mb` (inert on Metal/MPS)."""
        ring = getattr(self, "_cascade_ssd_ring", None)
        if ring is None:
            from neurobrix.pytorch.prism.cpu_config import pinned_cap_mb
            from neurobrix.pytorch.strategies.ssd_readahead import SSDReadaheadRing
            ram = int(getattr(self.context, "cpu_ram_mb", 0) or 0)
            cap_mb = float(pinned_cap_mb(ram)) if ram > 0 else 0.0
            ring = SSDReadaheadRing(max_slots=2, pinned_cap_mb=cap_mb, device=str(device or "cpu"), no_cache=True)
            self._cascade_ssd_ring = ring
        return ring

    def _component_shard_spans(self, component_name: str) -> tuple:
        """Resolve and cache NeuroTax-ordered `ShardSpan`s for `component_name` (empty tuple when unavailable)."""
        cache = getattr(self, "_cascade_spans", None)
        if cache is None:
            cache = self._cascade_spans = {}
        if component_name in cache:
            return cache[component_name]
        shard_paths: List[str] = []
        alloc = (getattr(self.context, "allocations", None) or {}).get(component_name)
        if isinstance(alloc, dict) and alloc.get("shard_paths"):
            shard_paths = [str(p) for p in alloc["shard_paths"]]
        executor = (getattr(self.context, "component_executors", None) or {}).get(component_name)
        if not shard_paths and executor is not None:
            ex_shards = getattr(executor, "_shard_paths", None)
            if ex_shards:
                shard_paths = [str(p) for p in ex_shards]
        if not shard_paths:
            try:
                nbx_path = self.resolve_artifact_path(component_name)
                wdir = Path(str(nbx_path)) / "components" / component_name / "weights"
                if wdir.is_dir():
                    shard_paths = [str(p) for p in sorted(wdir.glob("*.safetensors"))]
            except Exception:
                shard_paths = []
        if not shard_paths:
            cache[component_name] = ()
            return ()
        from neurobrix.pytorch.strategies.ssd_readahead import scan_shard_spans
        keys = None
        fn = getattr(executor, "consumed_weight_names", None) if executor is not None else None
        if callable(fn):
            got = set(fn() or ())
            if got:
                keys = got
        spans = tuple(scan_shard_spans(shard_paths, keys=keys, order_by_neurotax=True).values())
        cache[component_name] = spans
        return spans

    def _fits_host_budget(self, spans: tuple) -> bool:
        """Check whether `spans` fit within the host RAM budget authorized by Prism (`cpu_ram_mb`)."""
        ram_mb = int(getattr(self.context, "cpu_ram_mb", 0) or 0)
        if ram_mb <= 0:
            return True
        return sum(int(sp.nbytes) for sp in spans) <= int(ram_mb * 1024 * 1024)

    def _cascade_eligible(self, component_name: str, executor: Any) -> bool:
        """Return False for components managed by zero3, expert_store, layer_streaming or _expert_files."""
        alloc = (getattr(self.context, "allocations", None) or {}).get(component_name)
        if isinstance(alloc, dict) and alloc.get("strategy") in ("zero3", "expert_store", "layer_streaming"):
            return False
        if component_name in (getattr(self.context, "layer_segments", None) or {}):
            return False
        if executor is not None and bool(getattr(executor, "_expert_files", False)):
            return False
        return True

    def _prefetch_next_component(self, current_component: str, *, device: Optional[str] = None) -> bool:
        """Schedule SSD->RAM readahead for the next unloaded eligible component in execution order."""
        order = self._execution_order()
        if current_component not in order:
            return False
        idx = order.index(current_component)
        loaded_set = getattr(self, "_loaded_components", set()) | getattr(self, "_phase_loaded", set())
        executors = getattr(self.context, "component_executors", None) or {}
        for nxt in order[idx + 1:]:
            if nxt in loaded_set:
                continue
            ex = executors.get(nxt)
            if not self._cascade_eligible(nxt, ex):
                continue
            if ex is not None and bool(getattr(ex, "_weights_loaded", False)):
                continue
            spans = self._component_shard_spans(nxt)
            if not spans or not self._fits_host_budget(spans):
                return False
            ring = self._cascade_ring(self._cascade_device_for(nxt, fallback=device))
            if not ring.active:
                return False
            return ring.prefetch(nxt, spans)
        return False

    @staticmethod
    def _align_ring_dtypes(tensors: Dict[str, Any], executor: Any) -> Dict[str, Any]:
        """Align floating host tensors to `executor`'s placement torch dtype (MOTEUR.md 5: compiled_weight_dtype)."""
        import torch
        fn = getattr(executor, "_placement_torch_dtype", None)
        target_dt = fn() if callable(fn) else getattr(executor, "dtype", None)
        if isinstance(target_dt, str):
            from neurobrix.pytorch.torch_dtypes import canonical_name
            target_dt = getattr(torch, canonical_name(target_dt))
        if not isinstance(target_dt, torch.dtype):
            return tensors
        return {
            k: (t.to(dtype=target_dt) if (getattr(t, "is_floating_point", lambda: False)() and t.dtype != target_dt) else t)
            for k, t in tensors.items()
        }

    def _apply_ring_host_load(self, ring: Any, executor: Any, component_name: str, tensors: Dict[str, Any], device: Optional[str]) -> bool:
        """Upload `tensors` from `ring` into `executor` via `host_held`, syncing pinned DMA and clearing host_held."""
        nbx_path = self.resolve_artifact_path(component_name)
        aligned = self._align_ring_dtypes(tensors, executor)
        is_pinned = any(bool(getattr(t, "is_pinned", lambda: False)()) for t in aligned.values())
        transient = type("_RingHeldPiece", (), {"host": aligned, "pinned": is_pinned})()
        try:
            executor.load_weights(nbx_path, component_name, host_held=transient)
        except TypeError:
            return False
        finally:
            dev = self._cascade_device_for(component_name, fallback=device)
            if is_pinned and dev.split(":", 1)[0] != "cpu":
                self.synchronize_device(dev)
            setattr(executor, "host_held", None)
            transient.host = None
            ring.release(component_name)
        cb = getattr(executor, "user_lora_on_load", None)
        if cb is not None:
            cb()
        setattr(self.context, "_active_component", component_name)
        return True

    def _load_component_via_cascade(self, component_name: str, *, device: Optional[str] = None) -> bool:
        """Load `component_name` from its prefetched `SSDReadaheadRing` RAM buffer when ready and complete."""
        ring = getattr(self, "_cascade_ssd_ring", None)
        if ring is None or component_name not in ring:
            return False
        executor = (getattr(self.context, "component_executors", None) or {}).get(component_name)
        if executor is None or not self._cascade_eligible(component_name, executor):
            ring.release(component_name)
            return False
        if bool(getattr(executor, "_weights_loaded", False)) or bool(getattr(executor, "_weights", None)):
            ring.release(component_name)
            return True
        tensors = ring.acquire(component_name)
        q_mode = str(getattr(executor, "quantize_weights", "none") or "none").strip().lower()
        fn = getattr(executor, "consumed_weight_names", None)
        needed = set(fn() or ()) if callable(fn) else set()
        if not (tensors and q_mode == "none" and needed and needed.issubset(tensors.keys())):
            ring.release(component_name)
            return False
        return self._apply_ring_host_load(ring, executor, component_name, tensors, device)

    def _demote_component_ram(self, component_name: str) -> None:
        """Release any host RAM readahead buffer held for `component_name` (after VRAM is freed)."""
        ring = getattr(self, "_cascade_ssd_ring", None)
        if ring is not None:
            ring.release(component_name)

    def cleanup(self) -> None:
        """Close the component-level `SSDReadaheadRing`, clear cached shard spans, and chain parent cleanup."""
        ring = getattr(self, "_cascade_ssd_ring", None)
        if ring is not None:
            ring.close()
            self._cascade_ssd_ring = None
        spans = getattr(self, "_cascade_spans", None)
        if spans is not None:
            spans.clear()
        parent = getattr(super(), "cleanup", None)
        if callable(parent):
            parent()


def _load_sharded_weights(self, component_name: str) -> None:
    executor = self.context.component_executors.get(component_name)
    if executor is None:
        return

    weights_loaded = bool(getattr(executor, '_weights_loaded', False)) or (hasattr(executor, '_weights') and bool(executor._weights))
    if weights_loaded:
        return

    shard_map = self.get_shard_map(component_name)
    # Was: read `nbx_path` off the package, and if absent skip the
    # load without a word. That name exists on no package this
    # engine builds, so the load never happened and never said so.
    nbx_path = self.resolve_artifact_path(component_name)

    if shard_map:
        executor.load_weights(nbx_path, component_name, shard_map)
    else:
        executor.load_weights(nbx_path, component_name)
    cb = getattr(executor, "user_lora_on_load", None)
    if cb is not None:
        cb()
    if hasattr(self, "_prefetch_next_component"):
        self._prefetch_next_component(component_name)


def unload_sharded_weights(self, component_name: str) -> None:
    """Unload a component spread over several cards (block scatter, pipeline parallel), both branches: each card
    synchronised, then the branch's cache released (`_release_device_cache`)."""
    executor = self.context.component_executors.get(component_name)
    if executor is not None and (bool(getattr(executor, '_weights_loaded', False)) or (hasattr(executor, '_weights') and bool(executor._weights))):
        devices = self.get_component_devices(component_name)
        if hasattr(executor, '_is_fgp_mode'):
            executor._is_fgp_mode = False
        executor.unload_weights()
        self._loaded_components.discard(component_name)
        for device in devices:
            self.synchronize_device(device)
            self._release_device_cache(device)


def _prepare_on_first_device(self, component_name: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
    devices = self.get_component_devices(component_name)
    target_device = devices[0] if devices else self.primary_device
    return self.transfer_dict(inputs, target_device, self.use_async)

class BlockScatterSteps(_PhaseCascadeMixin):
    """What the compiled and the Triton `BlockScatterStrategy` ran alike (pytorch/strategies/block_scatter.py, triton/strategies/block_scatter.py)."""

    def is_fgp_component(self, component_name: str) -> bool:
        return component_name in self.fgp_components

    def get_shard_map(self, component_name: str) -> Dict[str, str]:
        return self.fgp_components.get(component_name, {})

    def get_component_devices(self, component_name: str) -> List[str]:
        return self.component_devices.get(component_name, [self.primary_device])

    def execute_component(
        self,
        component_name: str,
        phase: str,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        executor = self.context.component_executors.get(component_name)
        if executor is None:
            raise RuntimeError(f"ZERO FALLBACK: No executor for '{component_name}'")

        is_fgp = self.is_fgp_component(component_name)

        if component_name not in self._loaded_components:
            self._load_fgp_weights(component_name)
            self._loaded_components.add(component_name)

        if is_fgp and hasattr(executor, '_is_fgp_mode'):
            executor._is_fgp_mode = True

        if inputs:
            inputs = self.prepare_inputs(component_name, inputs)

        return executor.run(inputs or {})

    _load_fgp_weights = _load_sharded_weights       # the same load as pipeline parallel's (one body)
    unload_weights = unload_sharded_weights

    prepare_inputs = _prepare_on_first_device

    def __init__(self, context: StrategyContext, strategy_name: str = "block_scatter"):
        super().__init__(context, strategy_name)

        self.devices: List[str] = context.get_all_devices()
        self.use_async = True

        # Parse FGP allocations from context
        self.fgp_components: Dict[str, Dict[str, str]] = {}
        self.component_devices: Dict[str, List[str]] = {}

        for comp_name, alloc in context.allocations.items():
            if isinstance(alloc, dict):
                device_str = alloc.get('device', '')
                shard_map = alloc.get('shard_map', {})
            elif isinstance(alloc, tuple) and len(alloc) >= 2:
                device_str, shard_map = alloc[0], alloc[1]
            else:
                continue

            if isinstance(device_str, str) and device_str.startswith("fgp:"):
                device_list = device_str[4:].split(",")
                self.fgp_components[comp_name] = shard_map
                self.component_devices[comp_name] = device_list
            else:
                if isinstance(device_str, str):
                    self.component_devices[comp_name] = [device_str]

        if not self.devices:
            raise RuntimeError("ZERO FALLBACK: No devices assigned by Prism for block scatter")
        self.primary_device = self.devices[0]
        self._loaded_components: Set[str] = set()


class ComponentPlacementLazySteps(_PhaseCascadeMixin):
    """What the compiled and the Triton `ComponentPlacementLazyStrategy` ran alike (pytorch/strategies/component_placement.py, triton/strategies/component_placement.py)."""

    def __init__(self, context: StrategyContext, strategy_name: str = "component_placement_lazy"):
        super().__init__(context, strategy_name)
        self._phase_loaded: Set[str] = set()

    def execute_component(
        self,
        component_name: str,
        phase: str,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if component_name not in self._phase_loaded:
            if not self._load_component_via_cascade(component_name):
                self.load_weights(component_name)
            self._phase_loaded.add(component_name)
        return super().execute_component(component_name, phase, inputs)

    def unload_weights(self, component_name: str) -> None:
        """Release VRAM first, then any host RAM readahead slot (mono-phase demotion)."""
        self._phase_loaded.discard(component_name)
        super().unload_weights(component_name)
        self._demote_component_ram(component_name)


def _any_moved(before: Dict[str, Any], after: Dict[str, Any]) -> bool:
    """Whether `transfer_dict` moved a value of `before`, nested dicts included: a value already in place comes back itself."""
    return any(_any_moved(v, after[k]) if isinstance(v, dict) else after[k] is not v for k, v in before.items())


class ComponentPlacementSteps(_PhaseCascadeMixin):
    """What the compiled and the Triton `ComponentPlacementStrategy` ran alike (pytorch/strategies/component_placement.py, triton/strategies/component_placement.py)."""

    def prepare_inputs(self, component_name: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Transfer inputs to component's device (torch.Tensor); inputs already there are handed over as they are, and only a
        move is waited for."""
        target_device = self.component_devices.get(component_name)
        if target_device is None:
            return inputs

        transferred = self.transfer_dict(inputs, target_device, self.use_async)
        if self.use_async and _any_moved(inputs, transferred):
            self.synchronize_device(target_device)
        return transferred

    def execute_component(
        self,
        component_name: str,
        phase: str,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Execute component on its assigned GPU."""
        executor = self.context.component_executors.get(component_name)
        if executor is None:
            raise RuntimeError(f"ZERO FALLBACK: No executor for '{component_name}'")

        target_device = self.component_devices.get(component_name)
        if target_device is None:
            raise RuntimeError(f"ZERO FALLBACK: No device assignment for '{component_name}'")

        if not self._load_component_via_cascade(component_name, device=target_device):
            self.load_weights(component_name)

        if inputs:
            inputs = self.prepare_inputs(component_name, inputs)

        self._prefetch_next_component(component_name, device=target_device)
        return executor.run(inputs or {})

    def __init__(self, context: StrategyContext, strategy_name: str = "component_placement"):
        super().__init__(context, strategy_name)

        self.devices = context.get_all_devices()
        self.use_async = True  # Always use async when available

        # Map components to their devices
        self.component_devices: Dict[str, str] = {}
        for comp_name, alloc_info in context.allocations.items():
            if isinstance(alloc_info, dict):
                device = alloc_info.get('device')
                assert device is not None, f"Allocation dict missing 'device' key for {comp_name}"
            else:
                assert isinstance(alloc_info, tuple), f"Allocation must be dict or tuple, got {type(alloc_info)}"
                device = alloc_info[0]
            self.component_devices[comp_name] = device

        self.state_device: Optional[str] = None


class CPUExecutionSteps(_PhaseCascadeMixin):
    """What the compiled and the Triton `CPUExecutionStrategy` ran alike (pytorch/strategies/cpu_execution.py, triton/strategies/cpu_execution.py)."""

    def unload_weights(self, component_name: str) -> None:
        if self._eager:
            return
        super().unload_weights(component_name)
        self._demote_component_ram(component_name)

    def prepare_inputs(
        self,
        component_name: str,
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self.transfer_dict(inputs, self.device)

    def __init__(self, context: StrategyContext, strategy_name: str = "cpu_execution"):
        super().__init__(context, strategy_name)
        # All components share the same logical "cpu" device.
        self.device = "cpu"
        # Loading mode from Prism plan (DATA-DRIVEN)
        self._eager = context.loading_mode == "eager"
        self._loaded_components: Set[str] = set()


class LazySequentialSteps(_PhaseCascadeMixin):
    """What the compiled and the Triton `LazySequentialStrategy` ran alike (pytorch/strategies/lazy_sequential.py, triton/strategies/lazy_sequential.py)."""

    def _get_component_strategy(self, component_name: str) -> str:
        alloc = self.context.allocations.get(component_name)
        if isinstance(alloc, dict):
            return alloc.get('strategy', 'single_gpu')
        return 'single_gpu'

    def _get_component_device(self, component_name: str) -> str:
        alloc = self.context.allocations.get(component_name)
        if isinstance(alloc, dict):
            return alloc.get('device', 'cpu')
        elif isinstance(alloc, tuple):
            return alloc[0]
        return 'cpu'

    def weights_replaced(self, component_name: str) -> None:
        brick = getattr(self, "_zero3_brick", None)
        if brick is not None:
            brick.weights_replaced(component_name)

    def uninstall_for_executor(self, component_name: str,
                               executor=None) -> None:
        """Lifecycle mirror of install_for_executor (see the compiled
        LazySequential twin for the request-2 stale-install class)."""
        brick = getattr(self, "_zero3_brick", None)
        if brick is not None:
            brick.uninstall_for_executor(component_name, executor)

    def unload_weights(self, component_name: str) -> None:
        self.uninstall_for_executor(component_name)
        super().unload_weights(component_name)
        self._loaded_components.discard(component_name)
        self._pinned_components.discard(component_name)
        self._demote_component_ram(component_name)

    def __init__(self, context: StrategyContext, strategy_name: str = "lazy_sequential"):
        super().__init__(context, strategy_name)
        self._loaded_components: Set[str] = set()
        self._pinned_components: Set[str] = set()


class PipelineParallelSteps(_PhaseCascadeMixin):
    """What the compiled and the Triton `PipelineParallelStrategy` ran alike (pytorch/strategies/pipeline_parallel.py, triton/strategies/pipeline_parallel.py)."""

    def is_pp_component(self, component_name: str) -> bool:
        return component_name in self.pp_components

    def get_shard_map(self, component_name: str) -> Dict[str, str]:
        return self.pp_components.get(component_name, {})

    def get_component_devices(self, component_name: str) -> List[str]:
        return self.component_devices.get(component_name, [self.primary_device])

    _load_pp_weights = _load_sharded_weights        # the same load as block scatter's (one body)
    unload_weights = unload_sharded_weights

    prepare_inputs = _prepare_on_first_device

    def __init__(self, context: StrategyContext, strategy_name: str = "pipeline_parallel"):
        super().__init__(context, strategy_name)

        self.devices: List[str] = context.get_all_devices()
        self.use_async = True

        # Parse PP allocations from context (same format as FGP: fgp: prefix)
        self.pp_components: Dict[str, Dict[str, str]] = {}
        self.component_devices: Dict[str, List[str]] = {}

        for comp_name, alloc in context.allocations.items():
            if isinstance(alloc, dict):
                device_str = alloc.get('device', '')
                shard_map = alloc.get('shard_map', {})
            elif isinstance(alloc, tuple) and len(alloc) >= 2:
                device_str, shard_map = alloc[0], alloc[1]
            else:
                continue

            if isinstance(device_str, str) and device_str.startswith("fgp:"):
                device_list = device_str[4:].split(",")
                self.pp_components[comp_name] = shard_map
                self.component_devices[comp_name] = device_list
            else:
                if isinstance(device_str, str):
                    self.component_devices[comp_name] = [device_str]

        if not self.devices:
            raise RuntimeError("ZERO FALLBACK: No devices assigned by Prism for pipeline parallel")
        self.primary_device = self.devices[0]
        self._loaded_components: Set[str] = set()


class SingleGPUSteps(_PhaseCascadeMixin):
    """What the compiled and the Triton `SingleGPUStrategy` ran alike (pytorch/strategies/single_gpu.py, triton/strategies/single_gpu.py)."""

    def prepare_inputs(
        self,
        component_name: str,
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ensure inputs are on the assigned GPU (torch.Tensor transfer)."""
        return self.transfer_dict(inputs, self.device)


class WeightShardingSteps:
    """What the compiled and the Triton `WeightShardingStrategy` ran alike (pytorch/strategies/weight_sharding.py, triton/strategies/weight_sharding.py)."""

    def execute_component(
        self,
        component_name: str,
        phase: str,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        executor = self.context.component_executors.get(component_name)
        if executor is None:
            raise RuntimeError(f"ZERO FALLBACK: No executor for component '{component_name}'")

        if component_name in self.sharded_components:
            primary_device = self.sharded_components[component_name][0]
        elif component_name in self.regular_components:
            primary_device = self.regular_components[component_name]
        else:
            primary_device = str(executor.device)

        if inputs:
            inputs = self.transfer_dict(inputs, primary_device, async_transfer=False)

        return executor.run(inputs or {})

    def prepare_inputs(self, component_name: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if component_name in self.sharded_components:
            target = self.sharded_components[component_name][0]
        elif component_name in self.regular_components:
            target = self.regular_components[component_name]
        else:
            return inputs
        return self.transfer_dict(inputs, target, async_transfer=False)

    def cleanup(self) -> None:
        self._loaded_components.clear()

    def __init__(self, context: StrategyContext, strategy_name: str = "weight_sharding"):
        super().__init__(context, strategy_name)

        # Parse sharded vs regular component allocations
        self.sharded_components: Dict[str, List[str]] = {}
        self.regular_components: Dict[str, str] = {}

        for comp_name, alloc_info in context.allocations.items():
            if isinstance(alloc_info, dict):
                device_str = alloc_info.get('device', '')
            else:
                device_str = alloc_info[0] if isinstance(alloc_info, tuple) else str(alloc_info)

            if device_str.startswith("tp:"):
                devices = device_str[3:].split(",")
                self.sharded_components[comp_name] = devices
            else:
                self.regular_components[comp_name] = device_str

        self._loaded_components: Set[str] = set()


def execute_whole_component(
    self,
    component_name: str,
    phase: str,
    inputs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Execute component on CPU.

    Identical pattern to SingleGPUStrategy: load weights (lazy or
    eager), prepare inputs (ensure CPU tensors), execute.
    """
    executor = self.context.component_executors.get(component_name)
    if executor is None:
        raise RuntimeError(
            f"ZERO FALLBACK: No executor for '{component_name}'"
        )

    if component_name not in self._loaded_components:
        if not self._load_component_via_cascade(component_name, device=getattr(self, "device", "cpu")):
            self.load_weights(component_name)
        if self._eager:
            self._loaded_components.add(component_name)

    if inputs:
        inputs = self.prepare_inputs(component_name, inputs)

    self._prefetch_next_component(component_name, device=getattr(self, "device", "cpu"))
    outputs = executor.run(inputs or {})
    return outputs
