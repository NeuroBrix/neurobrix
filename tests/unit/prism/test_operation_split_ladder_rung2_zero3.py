"""End-to-end, inertia, Amendment D, retry, restoration, and HostRamLedger tests
for Echelon 2 (#4146): OperationSplitter + zero3 weight streaming on discrete GPUs.

Verifies on BOTH PyTorch and Triton (nbx_notorch-compatible):
1. `_detect_operation_split_pairs` ignores `zero3:<dev>` by default (Echelon 0/1 inertia),
   recognises `zero3:<dev>` when explicitly requested in `include_zero3_components`, skips
   unified memory (Metal), and prices `_c3_resident = resident_weight_mb + zero3_window_mb`
   (bounded by `weight_bytes`, never whole weights).
2. Real-solver `PrismSolver.solve_smart()` (ZERO monkeypatching of pricing or detection) on
   synthetic 12 GB (30 x 400 MB) and 16 GB (40 x 400 MB) `upsample -> conv2d` components on
   discrete 8 GB and 16 GB GPUs:
   - BOTH branches place the component on `zero3:cuda:0` with non-empty `plan.operation_split`
     (`fusion_pairs >= 1`), cap `resident_weight_mb` to respect `op_budget_bytes`, and account
     for all weights in `HostRamLedger` (refusing when host RAM < weights).
3. Real-solver `conv3d` under `zero3:cuda:0` receives `conv3d_chunks` in `plan.operation_split`.
4. Preserving host fallback with uncut memory: when Echelon 2's `zero3` grant is refused
   (`Zero3GrantRefused`), PyTorch falls back to `cpu` with UNCUT `activation_bytes` (never
   `ZERO FALLBACK`), and Triton refuses cleanly.
5. Post-settlement retry (`settle_rung2_retry`): when an Echelon 0 accelerator candidate is
   rejected at settlement, `settle_rung2_retry` recovers into `zero3:cuda:0` + `operation_split`.
6. Full state restoration on failed `try_zero3_with_operation_split` and failed
   `settle_rung2_retry`: absent `_RUNG_STATE` / `_declined` keys are deleted and mutated
   keys (`_strategies_tried`, `_cuts_of_candidate`, `_declined`) are restored verbatim.
7. Strict inertia: an existing `zero3` component whose uncut activations (~16 MB) already
   fit on an 8 GB card receives NO `plan.operation_split`; unified Metal (`apple_m4_pro`)
   never activates Echelon 2.
8. Amendment D: `cap_zero3_op_split_residency` lowers `resident_weight_mb` when the initial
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
    """Build a realistic tensor_dag consuming `num_blocks` x `block_mb` MB weights
    plus an `upsample_nearest2d -> aten::convolution` pair.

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


def _synth_zero3_conv3d_graph(
    *,
    num_blocks: int = 30,
    block_mb: int = 400,
    ch: int = 128,
    out_c: int = 128,
    t: int = 32,
    hw: int = 512,
) -> tuple[dict, dict, dict]:
    """Build a synthetic tensor_dag with `num_blocks` x `block_mb` MB weights + a 3-D conv."""
    g, wi, b = _synth_zero3_upsample_conv_graph(
        num_blocks=num_blocks, block_mb=block_mb, in_c=64, out_c=64, in_hw=64, up_hw=256,
    )
    for k in ("up", "conv"):
        g["ops"].pop(k)
    ish = [1, ch, t, hw, hw]
    osh = [1, out_c, t, hw, hw]
    w = [out_c, ch, 3, 3, 3]
    wb = out_c * ch * 27 * 2
    ts = g["tensors"]
    ts.pop("up::out_0")
    ts["input::x"]["shape"] = ish
    ts["conv::out_0"]["shape"] = osh
    ts["param::conv.weight"]["shape"] = w
    ts["param::conv.bias"]["shape"] = [out_c]
    g["ops"]["conv"] = {
        "op_type": "aten::convolution",
        "input_tensor_ids": ["input::x", "param::conv.weight", "param::conv.bias"],
        "output_tensor_ids": ["conv::out_0"],
        "input_shapes": [ish, w, [out_c]],
        "attributes": {
            "stride": [1, 1, 1], "padding": [1, 1, 1], "dilation": [1, 1, 1],
            "transposed": False, "output_padding": [0, 0, 0], "groups": 1,
        },
    }
    g["execution_order"] = [u for u in g["execution_order"] if u != "up"]
    wi["tensors"]["conv.weight"].update(shape=w, size_bytes=wb)
    wi["tensors"]["conv.bias"].update(shape=[out_c], size_bytes=out_c * 2)
    b["key_sizes"]["conv.weight"] = wb
    b["key_sizes"]["conv.bias"] = out_c * 2
    return g, wi, b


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


def _wire_solver(solver, blocks_meta: dict):
    """Inject deterministic block metadata, key sizes, and host budget from profile."""
    solver._parse_blocks = lambda container, comp_name: copy.deepcopy(blocks_meta)
    solver._weight_sizes_by_component = lambda container: {"decoder": dict(blocks_meta["key_sizes"])}
    solver._stored_dtypes_by_component = lambda container: {"decoder": set(blocks_meta["key_dtypes"].values())}
    solver._host_budget_mb = lambda profile: float(profile.cpu.ram_mb)
    return solver


@pytest.mark.parametrize("branch", _BRANCHES)
def test_detect_operation_split_pairs_zero3_flag_and_resident_budget(branch):
    """`_detect_operation_split_pairs`:
    - ignores `zero3:<dev>` by default (Echelon 0/1 inertia),
    - recognises `zero3:<dev>` when `comp.name in include_zero3_components`,
    - skips unified-memory (Metal) devices,
    - passes `_c3_resident = resident_weight_mb + window_mb` (bounded by weight_bytes), never whole weights.
    """
    PrismSolver, load_profile, InputConfig, _op_sizes, _ = _branch_mods(branch)
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=30, block_mb=400, in_c=1024, out_c=256, in_hw=256, up_hw=2048,
    )
    container, comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=30)
    profile = _discrete_profile(load_profile, vram_mb=16384, host_ram_mb=32768)
    solver = _wire_solver(PrismSolver(), blocks)
    solver._component_dtypes = {"decoder": "float16"}
    ic = InputConfig(batch_size=1)

    alloc_z3 = {"decoder": SimpleNamespace(device="zero3:cuda:0", strategy="zero3", resident_weight_mb=0.0, memory_mb=12288.0)}
    comp_mem = {"decoder": SimpleNamespace(weight_bytes=comp.weight_bytes)}

    # Default (empty include_zero3_components): zero3 skipped
    assert solver._detect_operation_split_pairs(container, [comp], alloc_z3, profile, ic) == {}

    # Explicit include_zero3_components: detects upsample -> conv2d fusion pair using window_mb, not 12 GB weights
    detected = solver._detect_operation_split_pairs(
        container, [comp], alloc_z3, profile, ic,
        include_zero3_components=frozenset({"decoder"}),
        component_memory=comp_mem,
    )
    assert "decoder" in detected and not detected["decoder"].is_empty()
    assert len(detected["decoder"].fusion_pairs) >= 1

    # Verify _c3_resident computed by resolve_zero3_op_split_target equals resident + window (bounded by weight_bytes)
    hrl = importlib.import_module(f"neurobrix.{branch}.prism.host_ram_ledger")
    caps = {"cuda:0": 16384 * _MIB}
    win_mb = solver._zero3_window_mb(container, "decoder", 0.0)
    assert 0.0 < win_mb < 2000.0
    vram_b, c3_res = hrl.resolve_zero3_op_split_target(
        "decoder", alloc_z3["decoder"], caps, frozenset({"decoder"}),
        profile, lambda _d, _p: False, solver._zero3_window_mb, container, comp_mem,
    )
    assert vram_b == 16384 * _MIB
    assert c3_res == int(win_mb * _MIB)
    assert c3_res < comp.weight_bytes

    # Unified memory (Metal): skipped even when explicitly included
    mac_prof = _unified_mac_profile(load_profile)
    alloc_mac = {"decoder": SimpleNamespace(device="zero3:mps:0", strategy="zero3", resident_weight_mb=0.0, memory_mb=12288.0)}
    assert solver._detect_operation_split_pairs(
        container, [comp], alloc_mac, mac_prof, ic,
        include_zero3_components=frozenset({"decoder"}),
        component_memory=comp_mem,
    ) == {}


@pytest.mark.parametrize("branch", _BRANCHES)
@pytest.mark.parametrize("vram_mb,num_blocks,host_mb,in_c", [
    (8192, 30, 32768, 1024),   # 12 GB weights (30 x 400 MB) on 8 GB discrete GPU
    (8192, 30, 32768, 512),    # 12 GB weights + 4 GB upsample on 8 GB discrete GPU (cut price MUST emit op_split)
    (16384, 40, 65536, 2048),  # 16 GB weights (40 x 400 MB) on 16 GB discrete GPU
])
def test_real_solver_zero3_upsample_conv_receives_operation_split(branch, vram_mb, num_blocks, host_mb, in_c, monkeypatch):
    """Real `solve_smart()` with ZERO monkeypatching of `_identify_fusion_upsample_uids`:
    any `zero3:` component whose price relies on upsample+conv fusion receives the matching
    non-empty `plan.operation_split`, respects `op_budget_bytes`, and counts all weights in `HostRamLedger`."""
    PrismSolver, load_profile, InputConfig, op_sizes, _ = _branch_mods(branch)
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=num_blocks, block_mb=400, in_c=in_c, out_c=256, in_hw=256, up_hw=2048,
    )
    container, _comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=num_blocks)
    profile = _discrete_profile(load_profile, vram_mb=vram_mb, host_ram_mb=host_mb)
    ic = InputConfig(batch_size=1)
    mode = "compiled" if branch == "pytorch" else "triton"

    _pin_env(branch, monkeypatch, vram_mb=vram_mb, host_ram_mb=host_mb)
    solver = _wire_solver(PrismSolver(), blocks)
    plan = solver.solve_smart(container, profile, ic, mode=mode)

    alloc = plan.components["decoder"]
    assert alloc.strategy == "zero3"
    assert alloc.device == "cuda:0"
    assert plan.operation_split and "decoder" in plan.operation_split
    assert not plan.operation_split["decoder"].is_empty()
    assert len(plan.operation_split["decoder"].fusion_pairs) >= 1

    # Amendment D: final resident_weight_mb + window_mb leaves split activation peak within op_budget_bytes
    win_mb = solver._zero3_window_mb(container, "decoder", alloc.resident_weight_mb)
    c3_res = min(int((alloc.resident_weight_mb + win_mb) * _MIB), plan.component_memory["decoder"].weight_bytes)
    op_budget = op_sizes.op_budget_bytes(vram_mb * _MIB, c3_res)
    assert plan.component_memory["decoder"].activation_bytes <= op_budget

    # HostRamLedger counts all num_blocks x 400 MB weights in host RAM
    ledger = solver._host_ram_ledger(
        plan.components, plan.component_memory, solver._prepare_devices(profile), profile, container,
        strategy=plan.strategy,
    )
    assert ledger.fits
    assert ledger.total_mb >= num_blocks * 400.0 - 1.0

    # If host RAM is smaller than the component's weights (8 GB < 12/16 GB), HostRamLedger refuses zero3
    _pin_env(branch, monkeypatch, vram_mb=vram_mb, host_ram_mb=8192)
    tiny_host = _discrete_profile(load_profile, vram_mb=vram_mb, host_ram_mb=8192)
    s_tiny = _wire_solver(PrismSolver(), blocks)
    try:
        tiny_plan = s_tiny.solve_smart(container, tiny_host, ic, mode=mode)
    except RuntimeError:
        tiny_plan = None
    if tiny_plan is not None:
        assert tiny_plan.components["decoder"].strategy != "zero3"


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch branch requires torch")
def test_real_solver_zero3_conv3d_receives_conv3d_chunks(monkeypatch):
    """Real `solve_smart()` on a 12 GB (30 x 400 MB) component with a 3-D convolution whose
    one-shot need exceeds `op_budget_bytes(vram, c3_res)`: placed on `zero3:cuda:0` with
    `plan.operation_split['decoder'].conv3d_chunks == ['conv']` (no pricing mock)."""
    PrismSolver, load_profile, InputConfig, _op_sizes, _ = _branch_mods("pytorch")
    graph, wi, blocks = _synth_zero3_conv3d_graph(num_blocks=30, block_mb=400, ch=128, out_c=128, t=32, hw=512)
    container, _comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=30)
    _pin_env("pytorch", monkeypatch, vram_mb=8192, host_ram_mb=49152)
    profile = _discrete_profile(load_profile, vram_mb=8192, host_ram_mb=49152)

    solver = _wire_solver(PrismSolver(), blocks)
    plan = solver.solve_smart(container, profile, InputConfig(batch_size=1), mode="compiled")
    assert plan.components["decoder"].strategy == "zero3"
    assert plan.components["decoder"].device == "cuda:0"
    assert plan.operation_split and "decoder" in plan.operation_split
    assert list(plan.operation_split["decoder"].conv3d_chunks) == ["conv"]


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch branch requires torch")
def test_real_solver_zero3_8gb_out_c_768_stays_zero3_with_split(monkeypatch):
    """Real `solve_smart()` (no pricing mock) on 8 GB GPU, in_c=1024, out_c=768:
    6144 MB split peak + 800 MB window = 6944 MB <= 0.85 * 8192 (6963 MB), so `decoder`
    MUST stay on `zero3:cuda:0` with non-empty `plan.operation_split` and capped resident weights
    (never demoted to CPU by double-counting the margin via `dev.capacity_mb`)."""
    PrismSolver, load_profile, InputConfig, op_sizes, _ = _branch_mods("pytorch")
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=30, block_mb=400, in_c=1024, out_c=768, in_hw=256, up_hw=2048,
    )
    container, _comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=30)
    _pin_env("pytorch", monkeypatch, vram_mb=8192, host_ram_mb=65536)
    profile = _discrete_profile(load_profile, vram_mb=8192, host_ram_mb=65536)

    solver = _wire_solver(PrismSolver(), blocks)
    plan = solver.solve_smart(container, profile, InputConfig(batch_size=1), mode="compiled")
    alloc = plan.components["decoder"]
    assert alloc.strategy == "zero3"
    assert alloc.device == "cuda:0"
    assert plan.operation_split and "decoder" in plan.operation_split
    assert len(plan.operation_split["decoder"].fusion_pairs) >= 1
    win_mb = solver._zero3_window_mb(container, "decoder", alloc.resident_weight_mb)
    c3_res = min(int((alloc.resident_weight_mb + win_mb) * _MIB), plan.component_memory["decoder"].weight_bytes)
    assert plan.component_memory["decoder"].activation_bytes <= op_sizes.op_budget_bytes(8192 * _MIB, c3_res)


@pytest.mark.parametrize("branch", _BRANCHES)
def test_rung2_preserves_host_fallback_with_uncut_memory_when_grant_refused(branch, monkeypatch):
    """When Echelon 2 produces a `zero3` candidate whose Amendment D grant is refused
    (`out_c = 832` on 8 GB -> 6656 MB split peak + 800 MB window = 7456 MB > 6963 MB op_budget
    even at 0 resident MB), PyTorch MUST keep the host `cpu` candidate with its UNCUT
    `activation_bytes` (never raising `ZERO FALLBACK`), while Triton refuses cleanly."""
    PrismSolver, load_profile, InputConfig, _op_sizes, _ = _branch_mods(branch)
    hrl = importlib.import_module(f"neurobrix.{branch}.prism.host_ram_ledger")
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=30, block_mb=400, in_c=1024, out_c=832, in_hw=256, up_hw=2048,
    )
    container, _comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=30)
    _pin_env(branch, monkeypatch, vram_mb=8192, host_ram_mb=65536)
    profile = _discrete_profile(load_profile, vram_mb=8192, host_ram_mb=65536)
    ic = InputConfig(batch_size=1)
    mode = "compiled" if branch == "pytorch" else "triton"

    # Also verify memory_for_zero3_candidate applies cut memory ONLY to zero3 allocs, not CPU
    uncut_m = SimpleNamespace(activation_bytes=16640 * _MIB, peak_op_uid="up", activation_estimate_bytes=None)
    import dataclasses as _dc
    @_dc.dataclass
    class _Mem:
        activation_bytes: int
        peak_op_uid: str
        activation_estimate_bytes: object = None
    cm = {"decoder": _Mem(16640 * _MIB, "up")}
    z3_p = {"decoder": (6144 * _MIB, "conv")}
    assert hrl.memory_for_zero3_candidate(cm, {"decoder": ("cpu", {})}, z3_p)["decoder"].activation_bytes == 16640 * _MIB
    assert hrl.memory_for_zero3_candidate(cm, {"decoder": ("zero3:cuda:0", {})}, z3_p)["decoder"].activation_bytes == 6144 * _MIB

    # Direct check (both branches): try_zero3_with_operation_split preserves host candidates alongside accel
    host_cand = (100.0, "cpu_execution", {"decoder": ("cpu", {})}, [])
    accel_cand = (401.0, "zero3", {"decoder": ("zero3:cuda:0", {})}, [])
    s_keep = _wire_solver(PrismSolver(), blocks)
    s_keep._component_dtypes = {"decoder": "float16"}
    kept = hrl.try_zero3_with_operation_split(
        {
            "holds_on_accelerator": lambda c: c[1] == "zero3",
            "is_unified": lambda _d, _p: False,
            "usable_mb": lambda _d: 6400.0,
            "comp_dtype": lambda _c, _n: "float16",
            "live_act_mb": lambda m, _d: m.activation_bytes / _MIB,
            "window_mb": s_keep._zero3_window_mb,
            "floor": lambda _n, _w, _m: None,
            "detect": lambda *_a: {"decoder": SimpleNamespace(is_empty=lambda: False)},
            "tiled_peak": lambda *_a: (2048 * _MIB, "conv"),
            "evaluate": lambda *_a: [accel_cand],
            "prepare_devices": s_keep._prepare_devices,
        },
        s_keep.__dict__, s_keep._RUNG_STATE, [host_cand], container, [_comp], ic, profile,
        {"decoder": importlib.import_module(f"neurobrix.{branch}.prism.solver").ComponentMemory(component_name="decoder", weight_bytes=12288 * _MIB, activation_bytes=16640 * _MIB, overhead_bytes=0)},
        s_keep._prepare_devices(profile), {"decoder": {}}, [("zero3", s_keep._try_zero3)],
        force_retry=False,
    )
    assert kept is not None and accel_cand in kept and host_cand in kept

    # Real solver (no pricing mock) + direct Echelon 2 path (with uncut initial pricing)
    solver_real = _wire_solver(PrismSolver(), blocks)
    if branch == "pytorch":
        plan_real = solver_real.solve_smart(container, profile, ic, mode=mode)
        assert plan_real.components["decoder"].device == "cpu"
        assert "decoder" not in (plan_real.operation_split or {})

        # Force Echelon 2 directly (bypassing Echelon 0 fusion pricing) to verify host candidate
        # survival with UNCUT activation_bytes when Echelon 2's zero3 grant is refused
        solver_r2 = _wire_solver(PrismSolver(), blocks)
        monkeypatch.setattr(solver_r2, "_identify_fusion_upsample_uids", lambda *a, **kw: set())
        plan_r2 = solver_r2.solve_smart(container, profile, ic, mode=mode)
        assert plan_r2.components["decoder"].device == "cpu"
        assert plan_r2.component_memory["decoder"].activation_bytes >= 16000 * _MIB
        assert "decoder" not in (plan_r2.operation_split or {})
    else:
        with pytest.raises(RuntimeError):
            solver_real.solve_smart(container, profile, ic, mode=mode)


@pytest.mark.parametrize("branch", _BRANCHES)
def test_settle_rung2_retry_recovers_after_echelon0_settlement_rejection(branch, monkeypatch):
    """Post-settlement Echelon 2 retry (`settle_rung2_retry`): when an Echelon 0 accelerator
    candidate passes initial evaluation (so pre-settlement Echelon 2 is skipped) and is then
    rejected during settlement, `settle_rung2_retry` MUST fire and recover into `zero3:cuda:0`
    with non-empty `plan.operation_split`."""
    PrismSolver, load_profile, InputConfig, _op_sizes, Zero3GrantRefused = _branch_mods(branch)
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=30, block_mb=400, in_c=1024, out_c=256, in_hw=256, up_hw=2048,
    )
    container, _comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=30)
    _pin_env(branch, monkeypatch, vram_mb=8192, host_ram_mb=32768)
    profile = _discrete_profile(load_profile, vram_mb=8192, host_ram_mb=32768)
    ic = InputConfig(batch_size=1)
    mode = "compiled" if branch == "pytorch" else "triton"

    solver = _wire_solver(PrismSolver(), blocks)
    # Force an Echelon 0 accelerator candidate (`single_gpu`) to pass initial evaluation so pre-settlement
    # `_r2` is None, then reject it at settlement (`Zero3GrantRefused`), while initial pricing is uncut
    # so ONLY `settle_rung2_retry` can cut activations and place `decoder` on `zero3:cuda:0`.
    monkeypatch.setattr(solver, "_identify_fusion_upsample_uids", lambda *a, **kw: set())
    orig_eval = solver._evaluate_all_strategies
    def _eval_with_echelon0_accel(strats, sc, cm, devs, ss, prof, cont):
        cands = orig_eval(strats, sc, cm, devs, ss, prof, cont)
        if not solver._zero3_op_split_priced:
            cands = [(500.0, "single_gpu", {"decoder": ("cuda:0", {})}, devs)] + list(cands)
        return cands
    monkeypatch.setattr(solver, "_evaluate_all_strategies", _eval_with_echelon0_accel)
    orig_settle = solver._zero3_resident_budgets
    def _reject_single_gpu_at_settlement(c, plan, devs, prof):
        if plan.strategy == "single_gpu":
            raise Zero3GrantRefused("simulated Echelon 0 settlement rejection")
        return orig_settle(c, plan, devs, prof)
    monkeypatch.setattr(solver, "_zero3_resident_budgets", _reject_single_gpu_at_settlement)

    plan = solver.solve_smart(container, profile, ic, mode=mode)
    assert solver._zero3_op_split_priced, "settle_rung2_retry must have fired"
    assert plan.components["decoder"].strategy == "zero3"
    assert plan.components["decoder"].device == "cuda:0"
    assert plan.operation_split and "decoder" in plan.operation_split
    assert len(plan.operation_split["decoder"].fusion_pairs) >= 1


@pytest.mark.parametrize("branch", _BRANCHES)
def test_rung2_and_retry_restore_full_state_including_absent_keys(branch, monkeypatch):
    """Both `try_zero3_with_operation_split` and `settle_rung2_retry` MUST restore full
    `_RUNG_STATE` + `_declined` on failure, including deleting keys that were ABSENT before."""
    PrismSolver, load_profile, InputConfig, _op_sizes, _ = _branch_mods(branch)
    hrl = importlib.import_module(f"neurobrix.{branch}.prism.host_ram_ledger")
    graph, wi, blocks = _synth_zero3_upsample_conv_graph(
        num_blocks=30, block_mb=400, in_c=1024, out_c=768, in_hw=256, up_hw=2048,
    )
    container, comp = _make_synth_container(graph=graph, weights_index=wi, num_blocks=30)
    _pin_env(branch, monkeypatch, vram_mb=8192, host_ram_mb=65536)
    profile = _discrete_profile(load_profile, vram_mb=8192, host_ram_mb=65536)
    ic = InputConfig(batch_size=1)

    # 1) Failed try_zero3_with_operation_split deletes absent keys and restores mutated keys
    solver = _wire_solver(PrismSolver(), blocks)
    solver._component_dtypes = {"decoder": "float16"}
    solver._strategies_tried = [("orig", 1.0)]
    solver._cuts_of_candidate = {"orig": "keep"}
    sentinel_absent = "_operation_split_from_rung"
    solver.__dict__.pop(sentinel_absent, None)
    solver.__dict__.pop("_declined", None)

    def _mutating_detect(*_a, **_kw):
        solver.__dict__[sentinel_absent] = {"leaked": True}
        solver.__dict__["_declined"] = {"leaked": "yes"}
        solver._strategies_tried.append(("leaked", 0.0))
        solver._cuts_of_candidate["leaked"] = "bad"
        return {}

    res = hrl.try_zero3_with_operation_split(
        {
            "holds_on_accelerator": lambda _c: False,
            "is_unified": lambda _d, _p: False,
            "usable_mb": lambda _d: 6400.0,
            "comp_dtype": lambda _c, _n: "float16",
            "live_act_mb": lambda m, _d: m.activation_bytes / _MIB,
            "window_mb": solver._zero3_window_mb,
            "floor": lambda _n, _w, _m: None,
            "detect": _mutating_detect,
            "tiled_peak": lambda *_a: (0, ""),
            "evaluate": lambda *_a: [],
            "prepare_devices": solver._prepare_devices,
        },
        solver.__dict__, solver._RUNG_STATE, [], container, [comp], ic, profile,
        {"decoder": SimpleNamespace(weight_mb=12288.0, weight_bytes=12288 * _MIB, activation_bytes=16640 * _MIB, activation_mb=16640.0, total_bytes=28928 * _MIB)},
        solver._prepare_devices(profile), {"decoder": {}}, [("zero3", solver._try_zero3)],
        force_retry=True,
    )
    assert res is None
    assert sentinel_absent not in solver.__dict__
    assert "_declined" not in solver.__dict__
    assert solver._strategies_tried == [("orig", 1.0)]
    assert solver._cuts_of_candidate == {"orig": "keep"}

    # 2) Failed settle_rung2_retry deletes absent keys and restores _declined/_strategies_tried/_cuts_of_candidate
    solver2 = _wire_solver(PrismSolver(), blocks)
    solver2._strategies_tried = [("orig", 1.0)]
    solver2._cuts_of_candidate = {"orig": "keep"}
    solver2.__dict__.pop(sentinel_absent, None)
    solver2.__dict__.pop("_declined", None)

    def _mutating_try_rung2(*_a):
        solver2.__dict__[sentinel_absent] = {"leaked_retry": True}
        solver2.__dict__["_declined"] = {"leaked_retry": "yes"}
        solver2._strategies_tried.append(("leaked_retry", 0.0))
        solver2._cuts_of_candidate["leaked_retry"] = "bad"
        solver2._zero3_op_split_plans = {"decoder": "stale"}
        solver2._zero3_op_split_priced = {"decoder": (1, "x")}
        return [(400.0, "zero3", {"decoder": ("zero3:cuda:0", {})}, solver2._prepare_devices(profile))]

    retry_res = hrl.settle_rung2_retry(
        {
            "try_rung2": _mutating_try_rung2,
            "declined_why": lambda _n: None,
            "candidate_cache": lambda *_a: (None, None, None),
            "build_plan": lambda *_a: SimpleNamespace(components={}, component_memory={}, strategy="zero3", kv_cache_plan=None),
            "settle_zero3": lambda *_a: None,
            "host_ledger": lambda *_a, **_kw: SimpleNamespace(fits=False, total_mb=12288.0, budget_mb=8192.0),
            "explain_choice": lambda *_a: "",
        },
        solver2.__dict__, solver2._RUNG_STATE, container, [comp], ic, profile,
        {"decoder": dataclasses.make_dataclass("_M", [("weight_mb", float), ("weight_bytes", int), ("activation_bytes", int), ("activation_mb", float), ("total_bytes", int), ("peak_op_uid", str, ""), ("activation_estimate_bytes", object, None)])(12288.0, 12288 * _MIB, 16640 * _MIB, 16640.0, 28928 * _MIB)},
        {"decoder": "float16"}, solver2._prepare_devices(profile), {"decoder": {}}, [("zero3", solver2._try_zero3)],
        lambda cs, _t: cs, lambda _s, r: r, lambda _b: None,
    )
    assert retry_res is None
    assert sentinel_absent not in solver2.__dict__
    assert "_declined" not in solver2.__dict__
    assert solver2._strategies_tried == [("orig", 1.0)]
    assert solver2._cuts_of_candidate == {"orig": "keep"}
    assert getattr(solver2, "_zero3_op_split_plans", {}) == {}
    assert getattr(solver2, "_zero3_op_split_priced", {}) == {}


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

    # dev.spec.memory_mb (16384) is the card capacity used by op_budget_bytes (distinct from usable capacity_mb)
    dev = SimpleNamespace(device_string="cuda:0", capacity_mb=15500.0, spec=SimpleNamespace(memory_mb=16384.0))
    alloc = SimpleNamespace(strategy="zero3", device="cuda:0", resident_weight_mb=11200.0)
    plan = SimpleNamespace(component_memory={"decoder": SimpleNamespace(weight_bytes=12288 * _MIB, activation_bytes=2560 * _MIB)})
    granted, granted_windows, res = {"decoder": 11200 * _MIB}, {}, {}
    hrl.cap_zero3_op_split_residency(
        "decoder", alloc, plan, dev, 12288.0, blocks, {"decoder": (2560 * _MIB, "conv")},
        granted, granted_windows, res, _MIB,
    )
    assert alloc.resident_weight_mb < 11200.0
    final_c3 = int((alloc.resident_weight_mb + 800.0) * _MIB)
    assert 2560 * _MIB <= op_sizes.op_budget_bytes(16384 * _MIB, final_c3)
    # Must use dev.spec.memory_mb (16384), not dev.capacity_mb (15500)
    assert alloc.resident_weight_mb > (op_sizes.op_budget_bytes(15500 * _MIB, 0) / _MIB) - 2560.0 - 800.0
    assert granted["decoder"] == int(alloc.resident_weight_mb * _MIB)

    # Also verify Echelon 0 `priced_op_split_cuts` path (both PyTorch and Triton!)
    alloc_p = SimpleNamespace(strategy="zero3", device="cuda:0", resident_weight_mb=11200.0)
    granted_p = {"decoder": 11200 * _MIB}
    hrl.cap_zero3_op_split_residency(
        "decoder", alloc_p, plan, dev, 12288.0, blocks, None,
        granted_p, {}, {}, _MIB, priced_op_split_cuts={"decoder": 15360 * _MIB},
    )
    assert alloc_p.resident_weight_mb < 11200.0
    assert granted_p["decoder"] == int(alloc_p.resident_weight_mb * _MIB)

    alloc2 = SimpleNamespace(strategy="zero3", device="cuda:0", resident_weight_mb=100.0)
    with pytest.raises(Zero3GrantRefused):
        hrl.cap_zero3_op_split_residency(
            "decoder", alloc2, plan, dev, 12288.0, blocks, {"decoder": (13500 * _MIB, "conv")},
            {}, {}, {}, _MIB,
        )
