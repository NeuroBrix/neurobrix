"""End-to-end, inertia, Amendment D, and HostRamLedger tests for Echelon 2 (#4146):
OperationSplitter + zero3 weight streaming on discrete GPUs.

Verifies on BOTH PyTorch and Triton (nbx_notorch-compatible):
1. `_detect_operation_split_pairs` ignores `zero3:<dev>` by default (Echelon 0/1 inertia),
   recognises `zero3:<dev>` when explicitly requested in `include_zero3_components`, skips
   unified memory (Metal), and prices `_c3_resident = resident_weight_mb + zero3_window_mb`
   (bounded by `weight_bytes`, never whole weights).
2. End-to-end `PrismSolver.solve_smart()` on a synthetic 12 GB-weight (30 x 400 MB blocks)
   `upsample -> conv2d` component (~15 GB uncut activations, ~2.1 GB split activations) on
   discrete 8 GB and 16 GB GPUs (32 GB host RAM):
   - Without Echelon 2, PyTorch falls back to CPU and Triton refuses.
   - With Echelon 2, BOTH branches place the component on `zero3:cuda:0` with non-empty
     `plan.operation_split`, cap `resident_weight_mb` to respect `op_budget_bytes`, and
     account for the 12 GB weights in `HostRamLedger` (and refuse when host RAM < 12 GB).
3. Strict inertia: an existing `zero3` component whose uncut activations (~150 MB) already
   fit on an 8 GB card receives NO `plan.operation_split`.
4. Strict inertia on unified memory (`apple_m4_pro`): Echelon 2 never activates.
5. Amendment D: `_cap_zero3_op_split_residency` lowers `resident_weight_mb` when the initial
   grant exceeds `op_budget_bytes`, and raises `Zero3GrantRefused` if even 0 MB overflows.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
from types import SimpleNamespace

import pytest

from neurobrix.triton.prism.loader import load_profile as tr_load_profile
from neurobrix.triton.prism.profiler import InputConfig as TrInputConfig
from neurobrix.triton.prism.solver import PrismSolver as TritonPrismSolver
from neurobrix.triton.prism.zero3_window import Zero3GrantRefused as TrZero3GrantRefused

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

_BRANCHES = ("pytorch", "triton") if _HAS_TORCH else ("triton",)
_MIB = 1024 * 1024


def _branch_mods(branch: str):
    if branch == "pytorch":
        from neurobrix.pytorch import operation_split_sizes as op_sizes
        from neurobrix.pytorch.prism.loader import load_profile
        from neurobrix.pytorch.prism.profiler import InputConfig
        from neurobrix.pytorch.prism.solver import PrismSolver
        from neurobrix.pytorch.prism.zero3_window import Zero3GrantRefused
        return PrismSolver, load_profile, InputConfig, op_sizes, Zero3GrantRefused
    from neurobrix.triton import operation_split_sizes as op_sizes
    return TritonPrismSolver, tr_load_profile, TrInputConfig, op_sizes, TrZero3GrantRefused


def _synth_zero3_upsample_conv_graph(
    *,
    num_blocks: int = 30,
    block_mb: int = 400,
    in_c: int = 1024,
    out_c: int = 256,
    in_hw: int = 256,
    up_hw: int = 2048,
) -> tuple[dict, dict, dict]:
    """Build a realistic tensor_dag consuming `num_blocks` x `block_mb` MB weights (12 GB total)
    plus an `upsample_nearest2d -> aten::convolution` pair whose uncut activation peak is ~15 GB
    (8 GB upsample + 2 GB conv out + workspace) and whose fused split peak is ~2.1 GB.

    Returns (graph, weights_index, blocks_meta).
    """
    block_elems = (block_mb * _MIB) // 2  # float16 = 2 bytes
    w_dim = 1024
    w_rows = block_elems // w_dim
    in_shape = [1, in_c, in_hw, in_hw]
    up_shape = [1, in_c, up_hw, up_hw]
    out_shape = [1, out_c, up_hw, up_hw]
    cw_shape = [out_c, in_c, 3, 3]
    cb_shape = [out_c]
    cw_bytes = out_c * in_c * 9 * 2
    cb_bytes = out_c * 2

    tensors = {
        "input::x": {"input_name": "x", "dtype": "float16", "shape": in_shape},
        "input::tok": {"input_name": "tok", "dtype": "float16", "shape": [1, w_dim]},
        "up::out_0": {"dtype": "float16", "shape": up_shape},
        "param::conv.weight": {"dtype": "float16", "shape": cw_shape, "is_parameter": True},
        "param::conv.bias": {"dtype": "float16", "shape": cb_shape, "is_parameter": True},
        "conv::out_0": {"dtype": "float16", "shape": out_shape},
    }
    ops = {}
    order = []
    weights_index_tensors = {
        "conv.weight": {"dtype": "F16", "shape": cw_shape, "size_bytes": cw_bytes},
        "conv.bias": {"dtype": "F16", "shape": cb_shape, "size_bytes": cb_bytes},
    }
    blocks_map = {}
    key_sizes = {"conv.weight": cw_bytes, "conv.bias": cb_bytes}
    key_dtypes = {"conv.weight": "float16", "conv.bias": "float16"}
    block_sizes = {}

    cur = "input::tok"
    for i in range(num_blocks):
        pkey = f"blocks.{i}.weight"
        ptid = f"param::{pkey}"
        out_tid = f"blk_{i}::out_0"
        tensors[ptid] = {"dtype": "float16", "shape": [w_rows, w_dim], "is_parameter": True}
        tensors[out_tid] = {"dtype": "float16", "shape": [1, w_dim]}
        uid = f"blk_{i}"
        ops[uid] = {
            "op_type": "aten::linear",
            "input_tensor_ids": [cur, ptid],
            "output_tensor_ids": [out_tid],
            "input_shapes": [[1, w_dim], [w_rows, w_dim]],
            "attributes": {},
        }
        order.append(uid)
        cur = out_tid
        weights_index_tensors[pkey] = {"dtype": "F16", "shape": [w_rows, w_dim], "size_bytes": block_mb * _MIB}
        blocks_map[str(i)] = [pkey]
        key_sizes[pkey] = block_mb * _MIB
        key_dtypes[pkey] = "float16"
        block_sizes[str(i)] = float(block_mb)

    ops["up"] = {
        "op_type": "aten::upsample_nearest2d",
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["up::out_0"],
        "input_shapes": [in_shape],
        "attributes": {"output_size": [up_hw, up_hw]},
    }
    ops["conv"] = {
        "op_type": "aten::convolution",
        "input_tensor_ids": ["up::out_0", "param::conv.weight", "param::conv.bias"],
        "output_tensor_ids": ["conv::out_0"],
        "input_shapes": [up_shape, cw_shape, cb_shape],
        "attributes": {
            "stride": [1, 1], "padding": [1, 1], "dilation": [1, 1],
            "transposed": False, "output_padding": [0, 0], "groups": 1,
        },
    }
    order.extend(["up", "conv"])

    graph = {
        "format": "tensor_dag",
        "version": "0.1",
        "input_tensor_ids": ["input::x", "input::tok"],
        "output_tensor_ids": ["conv::out_0", cur],
        "tensors": tensors,
        "ops": ops,
        "execution_order": order,
        "symbolic_context": {"symbols": {}, "expressions": {}},
    }
    blocks_meta = {
        "blocks": blocks_map,
        "non_block_keys": ["conv.weight", "conv.bias"],
        "key_sizes": key_sizes,
        "key_dtypes": key_dtypes,
        "block_sizes": block_sizes,
    }
    return graph, {"tensors": weights_index_tensors}, blocks_meta


def _make_synth_container(
    *,
    name: str = "decoder",
    graph: dict,
    weights_index: dict,
    num_blocks: int = 30,
):
    weight_bytes = sum(t["size_bytes"] for t in weights_index["tensors"].values())
    comp = SimpleNamespace(
        name=name,
        component_type="neural",
        backbone=name,
        graph=graph,
        weight_bytes=weight_bytes,
        num_parameters=weight_bytes // 2,
        shard_files=["shard_0.safetensors"],
        weight_files=["shard_0.safetensors"],
        config={"creator_dtype": "float16", "dtype": "float16"},
        profile={"config": {"creator_dtype": "float16"}},
        weights_index=weights_index,
        runtime={},
        dtype="float16",
    )

    class _SynthContainer:
        def __init__(self):
            self.model_name = "synth_rung2_zero3"
            self.family = "image"
            self.dtype = "float16"
            self.path = None
            self.cache_path = None
            self.manifest = {
                "model_name": self.model_name,
                "family": self.family,
                "dtype": "float16",
                "components": {name: {"type": "neural", "backbone": name, "blocks": num_blocks, "globals": 2}},
            }
            self._comps = {name: comp}

        def get_manifest(self):
            return self.manifest

        def get_neural_components(self):
            return [comp]

        def get_component(self, cname: str):
            return self._comps[cname]

        def get_component_weight_bytes(self, cname: str) -> int:
            return self._comps[cname].weight_bytes

        def get_shard_sizes(self, cname: str = None) -> dict:
            if cname is not None:
                return {"shard_0.safetensors": self._comps[cname].weight_bytes}
            return {n: {"shard_0.safetensors": c.weight_bytes} for n, c in self._comps.items()}

        def get_topology(self) -> dict:
            return {"flow": {"type": "single_pass", "components": [name]}}

        def get_defaults(self) -> dict:
            return {}

        def get_variables(self) -> dict:
            return {}

    return _SynthContainer(), comp


def _discrete_profile(load_profile, *, vram_mb: int = 16384, host_ram_mb: int = 32768):
    prof = copy.deepcopy(load_profile("v100-16g"))
    prof.devices = [copy.deepcopy(prof.devices[0])]
    prof.devices[0].memory_mb = vram_mb
    prof.devices[0].runtime_total_mb = vram_mb
    prof.devices[0].unified_memory = False
    prof.cpu = dataclasses.replace(prof.cpu, ram_mb=host_ram_mb)
    return prof


def _unified_mac_profile(load_profile):
    prof = copy.deepcopy(load_profile("v100-16g"))
    dev = copy.deepcopy(prof.devices[0])
    dev.brand = type(dev.brand)("apple")
    dev.architecture = "apple_m4_pro"
    dev.name = "Apple M4 Pro"
    dev.memory_mb = 24576
    dev.runtime_total_mb = 24576
    dev.unified_memory = True
    dev.device_type = "mps"
    prof.devices = [dev]
    prof.cpu = dataclasses.replace(prof.cpu, ram_mb=24576)
    return prof


def _pin_env(branch: str, monkeypatch, *, vram_mb: int = 16384, host_ram_mb: int = 32768):
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    S = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    LC = importlib.import_module(f"neurobrix.{branch}.prism.load_ceiling")
    HF = importlib.import_module(f"neurobrix.{branch}.prism.host_footprint")
    HM = importlib.import_module("nbxtensor.backend.host_memory" if branch == "triton" else "neurobrix.core.host_memory")
    DR = importlib.import_module(f"neurobrix.{branch}.prism.memory_budget").DeviceReading
    st = HM.MemoryState(total_mb=host_ram_mb, available_mb=host_ram_mb, source="pinned host")
    for mod in (S, LC, HM):
        monkeypatch.setattr(mod, "memory_state", lambda: st)
    monkeypatch.setattr(HF, "process_footprint_now", lambda: 0)
    monkeypatch.setattr(
        S, "read_device_sharing",
        lambda _i: DR(kind="device", capacity_mb=vram_mb, free_mb=vram_mb - 306, own_context_mb=306, measured=True, source="pinned V100"),
    )


def _wire_solver(solver, blocks: dict):
    """Inject deterministic block metadata, key sizes, and host budget from profile."""
    solver._parse_blocks = lambda container, comp_name: copy.deepcopy(blocks)
    solver._weight_sizes_by_component = lambda container: {"decoder": dict(blocks["key_sizes"])}
    solver._stored_dtypes_by_component = lambda container: {"decoder": set(blocks["key_dtypes"].values())}
    solver._host_budget_mb = lambda profile: float(profile.cpu.ram_mb)
    return solver


@pytest.mark.parametrize("branch", _BRANCHES)
def test_detect_operation_split_pairs_zero3_opt_in_and_resident_budget(branch):
    """`_detect_operation_split_pairs` skips `zero3:` by default, recognises it when requested
    in `include_zero3_components`, uses `resident_weight_mb + window_mb`, and ignores unified."""
    PrismSolver, load_profile, InputConfig, _op_sizes, _ = _branch_mods(branch)
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=30, block_mb=400, in_c=1024, out_c=256, in_hw=256, up_hw=2048,
    )
    container, comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=30)
    profile = _discrete_profile(load_profile, vram_mb=16384, host_ram_mb=32768)
    solver = _wire_solver(PrismSolver(), blocks)
    solver._run_dtype = lambda _cn: "float16"
    solver._dtype_choices = {"decoder": SimpleNamespace(dtype="float16", reason="creator")}

    allocs = {"decoder": ("zero3:cuda:0", {})}
    ic = InputConfig(batch_size=1)

    # Default (Echelon 0/1): zero3 component MUST be ignored -> strict inertia
    assert solver._detect_operation_split_pairs(container, [comp], allocs, profile, ic) == {}

    # Echelon 2 opt-in: zero3 component is recognised on cuda:0 and produces fusion plan
    opt_in = solver._detect_operation_split_pairs(
        container, [comp], allocs, profile, ic,
        include_zero3_components=frozenset({"decoder"}),
    )
    assert "decoder" in opt_in
    assert not opt_in["decoder"].is_empty()
    assert len(opt_in["decoder"].fusion_pairs) == 1

    # Unified memory (Metal): zero3 MUST be ignored even if requested
    mac_prof = _unified_mac_profile(load_profile)
    mac_dev = mac_prof.devices[0].get_device_string()
    assert solver._detect_operation_split_pairs(
        container, [comp], {"decoder": (f"zero3:{mac_dev}", {})}, mac_prof, ic,
        include_zero3_components=frozenset({"decoder"}),
    ) == {}


@pytest.mark.parametrize("branch", _BRANCHES)
@pytest.mark.parametrize("vram_mb", [8192, 16384])
def test_rung2_zero3_with_operation_split_end_to_end(branch, vram_mb, monkeypatch):
    """End-to-end `solve_smart()` on 12 GB weights (30 x 400 MB blocks) + ~15 GB uncut
    (~2.1 GB split) upsample->conv2d activations on discrete 8 GB and 16 GB cards (32 GB host RAM):
    - Without Echelon 2: PyTorch drops to CPU, Triton refuses.
    - With Echelon 2: BOTH branches place on `zero3:cuda:0` + `plan.operation_split['decoder']`
      non-empty, cap `resident_weight_mb` under `op_budget_bytes`, and count 12 GB in HostRamLedger.
    """
    PrismSolver, load_profile, InputConfig, op_sizes, _ = _branch_mods(branch)
    # 30 x 400 MB (12000 MB) on 8 GB card, 34 x 400 MB (13600 MB) on 16 GB card
    num_blocks = 30 if vram_mb <= 8192 else 40
    in_c = 1024 if vram_mb <= 8192 else 2048
    host_mb = 32768 if vram_mb <= 8192 else 65536
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=num_blocks, block_mb=400, in_c=in_c, out_c=256, in_hw=256, up_hw=2048,
    )
    container, _comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=num_blocks)
    _pin_env(branch, monkeypatch, vram_mb=vram_mb, host_ram_mb=host_mb)
    profile = _discrete_profile(load_profile, vram_mb=vram_mb, host_ram_mb=host_mb)
    mode = "compiled" if branch == "pytorch" else "triton"
    ic = InputConfig(batch_size=1)

    # (a) Mutant / baseline without Echelon 2 (uncut activations reach admission): must fail to stay on GPU
    s_no_r2 = _wire_solver(PrismSolver(), blocks)
    monkeypatch.setattr(s_no_r2, "_identify_fusion_upsample_uids", lambda *a, **kw: set())
    monkeypatch.setattr(s_no_r2, "_try_zero3_with_operation_split", lambda *a, **kw: None)
    if branch == "pytorch":
        plan_no_r2 = s_no_r2.solve_smart(container, profile, ic, mode=mode)
        assert plan_no_r2.components["decoder"].device == "cpu"
    else:
        with pytest.raises(RuntimeError):
            s_no_r2.solve_smart(container, profile, ic, mode=mode)

    # (b) With Echelon 2: BOTH branches land on zero3:cuda:0 with operation_split
    s_r2 = _wire_solver(PrismSolver(), blocks)
    monkeypatch.setattr(s_r2, "_identify_fusion_upsample_uids", lambda *a, **kw: set())
    plan = s_r2.solve_smart(container, profile, ic, mode=mode)
    alloc = plan.components["decoder"]
    assert alloc.strategy == "zero3"
    assert alloc.device == "cuda:0"
    assert "decoder" in (plan.operation_split or {})
    assert not plan.operation_split["decoder"].is_empty()
    assert len(plan.operation_split["decoder"].fusion_pairs) >= 1

    # Amendment D: final resident_weight_mb + window_mb leaves split_peak within op_budget_bytes
    win_mb = s_r2._zero3_window_mb(container, "decoder", resident_mb=alloc.resident_weight_mb)
    c3_res_bytes = min(int((alloc.resident_weight_mb + win_mb) * _MIB), plan.component_memory["decoder"].weight_bytes)
    op_budget = op_sizes.op_budget_bytes(vram_mb * _MIB, c3_res_bytes)
    assert plan.component_memory["decoder"].activation_bytes <= op_budget

    # HostRamLedger counts the 12 GB weights in host RAM
    ledger = s_r2._host_ram_ledger(
        plan.components, plan.component_memory, s_r2._prepare_devices(profile), profile, container,
        strategy=plan.strategy,
    )
    assert ledger.fits
    assert ledger.total_mb >= num_blocks * 400.0 - 1.0

    # If host RAM is smaller than the 12 GB weights (e.g. 8 GB), HostRamLedger rejects zero3
    _pin_env(branch, monkeypatch, vram_mb=vram_mb, host_ram_mb=8192)
    tiny_host = _discrete_profile(load_profile, vram_mb=vram_mb, host_ram_mb=8192)
    s_tiny = _wire_solver(PrismSolver(), blocks)
    monkeypatch.setattr(s_tiny, "_identify_fusion_upsample_uids", lambda *a, **kw: set())
    with pytest.raises(RuntimeError):
        s_tiny.solve_smart(container, tiny_host, ic, mode=mode)


@pytest.mark.parametrize("branch", _BRANCHES)
def test_rung2_inertia_existing_zero3_component_gets_no_operation_split(branch, monkeypatch):
    """A zero3 component whose uncut activations (~16 MB) already fit on an 8 GB card
    MUST NOT receive any `plan.operation_split` (strict Echelon 0 inertia)."""
    PrismSolver, load_profile, InputConfig, _op_sizes, _ = _branch_mods(branch)
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=30, block_mb=400, in_c=64, out_c=64, in_hw=64, up_hw=256,
    )
    container, _comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=30)
    _pin_env(branch, monkeypatch, vram_mb=8192, host_ram_mb=32768)
    profile = _discrete_profile(load_profile, vram_mb=8192, host_ram_mb=32768)
    mode = "compiled" if branch == "pytorch" else "triton"

    solver = _wire_solver(PrismSolver(), blocks)
    plan = solver.solve_smart(container, profile, InputConfig(batch_size=1), mode=mode)
    assert plan.components["decoder"].strategy == "zero3"
    assert plan.components["decoder"].device == "cuda:0"
    assert "decoder" not in (plan.operation_split or {})


@pytest.mark.parametrize("branch", _BRANCHES)
def test_rung2_never_activates_on_unified_metal_profile(branch):
    """On a unified-memory Metal profile (`apple_m4_pro`), `_try_zero3_with_operation_split`
    returns None immediately and never activates."""
    PrismSolver, load_profile, InputConfig, _op_sizes, _ = _branch_mods(branch)
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=30, block_mb=400, in_c=1024, out_c=256, in_hw=256, up_hw=2048,
    )
    container, comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=30)
    mac_prof = _unified_mac_profile(load_profile)
    solver = _wire_solver(PrismSolver(), blocks)
    devices = solver._prepare_devices(mac_prof)
    res = solver._try_zero3_with_operation_split(
        [], container, [comp], InputConfig(batch_size=1), mac_prof,
        {"decoder": SimpleNamespace(weight_mb=12288.0, weight_bytes=12288 * _MIB, activation_bytes=15360 * _MIB, activation_mb=15360.0, total_bytes=27648 * _MIB)},
        devices, {"decoder": {}}, [("zero3", solver._try_zero3)],
        force_retry=True,
    )
    assert res is None


@pytest.mark.parametrize("branch", _BRANCHES)
def test_amendment_d_resident_cap_and_refusal(branch):
    """Amendment D: `cap_zero3_op_split_residency` lowers `resident_weight_mb` when the grant
    pushes `split_peak_bytes` over `op_budget_bytes`, and raises `Zero3GrantRefused` if even
    `resident_weight_mb == 0` overflows."""
    _PrismSolver, _load_profile, _InputConfig, op_sizes, Zero3GrantRefused = _branch_mods(branch)
    hrl = importlib.import_module(f"neurobrix.{branch}.prism.host_ram_ledger")
    _g, _wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=30, block_mb=400, in_c=64, out_c=64, in_hw=64, up_hw=256,
    )

    dev = SimpleNamespace(device_string="cuda:0", capacity_mb=16384.0)
    alloc = SimpleNamespace(strategy="zero3", device="cuda:0", resident_weight_mb=11200.0)
    plan = SimpleNamespace(component_memory={"decoder": SimpleNamespace(weight_bytes=12288 * _MIB)})
    granted, granted_windows, res = {"decoder": 11200 * _MIB}, {}, {}
    hrl.cap_zero3_op_split_residency(
        "decoder", alloc, plan, dev, 12288.0, blocks, {"decoder": (2560 * _MIB, "conv")},
        granted, granted_windows, res, _MIB,
    )
    assert alloc.resident_weight_mb < 11200.0
    final_c3 = int((alloc.resident_weight_mb + 800.0) * _MIB)
    assert 2560 * _MIB <= op_sizes.op_budget_bytes(16384 * _MIB, final_c3)
    assert granted["decoder"] == int(alloc.resident_weight_mb * _MIB)

    alloc2 = SimpleNamespace(strategy="zero3", device="cuda:0", resident_weight_mb=100.0)
    with pytest.raises(Zero3GrantRefused):
        hrl.cap_zero3_op_split_residency(
            "decoder", alloc2, plan, dev, 12288.0, blocks, {"decoder": (13500 * _MIB, "conv")},
            {}, {}, {}, _MIB,
        )
