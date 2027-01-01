"""Prism is doubled (owner 23/11/2026, orders row 248; RED_LINES.md lines 16-22): the PyTorch branch's Prism is
`neurobrix.pytorch.prism` (the former core/prism, as it was), the Triton branch's is `neurobrix.triton.prism`, its twin
with every Torch line removed; code common to both branches reaches the one of the branch it runs through the door
(`neurobrix.branch_door`).

What this test does if the code is wrong:
1. a module of one Prism has no twin in the other, or the twin lacks a function or class of its original (the only
   members the Triton twin drops are the compiled engine's own measures, in `facts_probe`);
2. a module of the Triton Prism, imported in a process where torch and the PyTorch directory cannot be imported,
   fails or loads either;
3. the door hands a branch the other branch's Prism, or lets one process choose both branches.

Run: python -m pytest tests/unit/prism/test_the_triton_prism_is_the_pytorch_prism_without_torch.py
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
TORCH_PRISM, TRITON_PRISM = SRC / "pytorch" / "prism", SRC / "triton" / "prism"
#: what the Triton twin drops: the compiled engine's own measures, which the PyTorch Prism keeps
DROPPED = {"facts_probe.py": {"_compiled_loader", "_torch_device", "copies", "host_matmul_gflops", "host_memory_gbps",
                               # what --compiled ops hold beyond their tensors, measured once (design 1815 §5)
                               "compiled_memory_in_a_child", "measure_compiled_memory", "_owed",
                               "_first_card_of_each_model", "_measure_on"},
           # how a value lies: PyTorch's rules are asked of torch and read in its sources, Triton's of the tensor library
           "operand_rules.py": {"TorchRules", "_a_product_copies", "_is_row_major", "_laid", "_row_major", "_term_by_term",
                                "_viewed"},
           # the PyTorch branch reads its hardware facts with torch (red line 34); the probes it owes are its own, and
           # their torch measures, which its probing child runs with this file alone; it resolves with its own twin of
           # the library's rule (`merged`, its refusal and its helpers), where the Triton branch calls the library's
           # `device_files.merged`; a torch that sees no card is refused with the driver, its floor and the torch build
           # the setup plan names
           "hardware_facts.py": {"_platform", "_props_facts", "_torch_facts", "_unseen_refusal", "_driver_facts",
                                 "measurements_owed",
                                 "merged", "_policy_value", "_set", "_value",
                                 "_probe_ops", "_beyond", "_ceil2", "op_workspace_measured",
                                  "conv3d_workspace_measured", "private_reserve_measured", "sequence_graph_driver_measured",
                                  "sequence_graph_driver_fit", "compiled_memory_here"},
            # the compiled loader stages a card's reads through blocks of PyTorch's caching host allocator, priced at
            # their power-of-two class; the Triton loader holds none. A Triton load is priced by the Triton twin alone
            # (`triton_load_transient_bytes`, its direct reader's ring): this one prices the compiled engine only
            "host_footprint.py": {"pinned_class"},
            # where torch has no int8 GEMM for the activation dtype (CUDA fp16 / bf16) the compiled engine casts the
            # whole weight to that dtype at each GEMM (gpt-fast's WeightOnlyInt8Linear), a transient its price counts
            # by the device type the plan runs on; the Triton GEMMs dequantize inside the kernel and hold none
            "quant_price.py": {"gemm_transient_bytes", "planned_device_type"},
            # the compiled engine's streaming window: its pieces after the one computing load ahead on torch's transfer
            # stream, so its partition prices the window and records it on the plan; the Triton strategy loads one
            # piece at a time and its solver records its cut itself
            "layer_partition.py": {"prefetch_depth", "record_partitions", "window_peak"},
            # the compiled engine's conservative fp16 GEMM reads half operands through torch's `.dtype` overload on a
            # device torch runs as `cuda`: its width pass asks the plan's profile; the Triton GEMMs align their operands
            # in the kernel wrapper and ask nothing
            "runtime_widths.py": {"profile_runs_cuda"},
            # torch gives every thread a compute team of the full width: the thread that reads experts ahead takes a
            # narrower one, so that it leaves the engine's its cores; the Triton reader converts through the library,
            # on its own thread alone, and has no team to narrow
            "cpu_config.py": {"side_threads", "compute_beside_the_engine"},
            # the compiled engine alone may run a component on the processor: a plan cut from host memory is weighed
            # against it in seconds; the Triton branch computes on the card in every plan and has nothing to weigh
            "time_estimate.py": {"cpu_first_when_faster"},
            # the compiled engine alone has a host GEMM decode path for expert_store; Triton always executes fused_moe
            # on device slots and does not read host/card roofline facts for decode placement
            "expert_topology.py": {"_read_decode_roofline_facts"}}
#: what the PyTorch twin drops: Triton-only helpers that the PyTorch Prism never runs (R34 PR1)
TRITON_ONLY = {
    "arena_probe.py": {
        "_component_bytes", "_inputs", "factor_on_card", "measure", "scaled_names",
        "serves_nothing_certified", "smallest_container",
    },
    "attention_scratch.py": {"triton_scratch"},
    "operand_rules.py": {"LibraryRules"},
    # the Triton loader's host bytes in flight: its direct reader's staging ring and read buffer (nbxtensor io.direct),
    # the conversions it makes on the host and the keys it places whole (a held piece's, a channels-innermost one's)
    "host_footprint.py": {"triton_load_transient_bytes", "triton_conversions",
                          "_on_host_conversion", "_workspace", "unified_load", "triton_loads_unified",
                          "_triton_transient", "triton_whole_placed_keys", "krsc_weight_keys"},
    "autodetect.py": {"_measure_arena_factor"},
    # the expandable pool's chunk is the Triton engine's fact: a compiled launch reads none (R34 PR7)
    "facts_probe.py": {"_triton_loader", "best_of_unconcluded", "ruled_chunk", "sweep_chunk", "vmm_first_replay"},
    "kept_launch_facts.py": {"_models_to_sweep", "chunk_owed", "set_chunk", "sweep_chunks"},
    # the Triton branch reads its hardware facts through the library (its reader, its backend table, its version, its
    # named refusal); the library half merge exists only on the Triton side
    "hardware_facts.py": {"_library_reader", "_library_version", "_reader_absent", "_refusal", "merge_vendor_file"},
    # a Level Zero refusal is a verdict on the Triton kernels, which torch XPU never builds: the PyTorch side meets
    # none, so it says, records, applies and drops none (R34)
    "intel_refusal.py": {"_versions", "refused_devices", "sentence", "record", "recorded", "stale"},
    # the largest single allocation bounds the Triton engine's arena only (`solver._max_allocation_mb`): the PyTorch
    # loader does not refuse a unified device whose profile lacks it (torch states none for an Intel GPU)
    "loader.py": {"_refuse_unified_without_largest_allocation"},
    # the deferred-free queue is the Triton hot loop's: its policy, its door and the cliff a plan gives a card are priced
    # by the Triton Prism alone; the PyTorch engine frees through torch's allocator and queues nothing
    "memory_budget.py": {"apply_imposed_rung", "deferred_drain_policy", "refused_card", "_log_uncertified_drain_once",
                         "deferred_drain_policy_of", "deferred_drain_retained_bytes", "_drain_door_bytes",
                         "deferred_drain_floor_of", "planned_drain_cliff_bytes", "planned_drain_floor_bytes"},
    # a card's room beside its KV share and the drain cliffs a pipeline's cards leave: what the Triton plan gives each
    # card's deferred-free queue (`memory_budget.planned_drain_cliff_bytes`), which the PyTorch engine never queues
    # (`plan_bounded_cards`: the cards whose residency is granted after the cache, net of that queue at its cliff)
    "per_card_kv.py": {"kv_card_room_map", "compute_fgp_drain_costs_mb", "plan_bounded_cards"},
    # Triton-only per-solve caches (sharing, _compute_memory); both branches share the session memo helpers
    "plan_cache.py": {"init_solve_caches", "clear_solve_caches", "memory_cache_key", "restore_memory_result",
                      "capture_memory_result", "lookup_memory_cache", "store_memory_cache", "cached_device_sharing"},
    "prefill_chunk.py": {"certified_times", "chunk_record"},
    "runtime_widths.py": {"_TritonRules", "_cached_itemsize", "_cached_storage_dtype", "_nbx", "_nbx_name", "_triton_remap", "_wider"},
    "solver.py": {"_held_weight_sizes", "_vendor_arch"},
    # the Triton engine computes on the card in every plan: where none of its plans fits, the PyTorch engine's CPU plan
    # is offered by a typed refusal; the PyTorch Prism plans that CPU plan itself and offers nothing
    "slow_plan.py": {"cpu_plan_refusal"},
}


def _modules(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _members(path: Path):
    tree = ast.parse(path.read_text())
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


# Under owner VISION §8, the Triton and PyTorch Prism branches need not have identical internal helper
# modules; currently every Triton Prism module has its PyTorch twin.
TRITON_ONLY_MODULES = set()
# ... and the PyTorch Prism prices what only the compiled engine holds: the captured decode steps' sequence graphs
# (sequence_graph_reserve.py; the Triton engine captures none), through torch's caching allocator replayed
# (caching_pool_replay.py; the Triton engine allocates through the library, whose pool its Prism replays).
PYTORCH_ONLY_MODULES = {"sequence_graph_reserve.py", "caching_pool_replay.py"}


def test_every_module_has_its_twin_with_the_same_members():
    assert sorted(set(_modules(TORCH_PRISM)) - PYTORCH_ONLY_MODULES) == sorted(set(_modules(TRITON_PRISM)) - TRITON_ONLY_MODULES)
    for rel in sorted(set(_modules(TORCH_PRISM)) - PYTORCH_ONLY_MODULES):
        torch_side, triton_side = _members(TORCH_PRISM / rel), _members(TRITON_PRISM / rel)
        assert torch_side - triton_side == DROPPED.get(rel, set()), rel
        assert triton_side - torch_side == TRITON_ONLY.get(rel, set()), rel


_CHILD = r"""
import importlib, pkgutil, sys
class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch.") or name == "neurobrix.pytorch" or name.startswith("neurobrix.pytorch."):
            raise ImportError("refused: " + name)
sys.meta_path.insert(0, Refuse())
import neurobrix.triton.prism as P
for m in pkgutil.walk_packages(P.__path__, "neurobrix.triton.prism."):
    importlib.import_module(m.name)
loaded = sorted(k for k in sys.modules if k == "torch" or k.startswith("torch.") or k.startswith("neurobrix.pytorch"))
print("LOADED", loaded)
"""


def test_the_triton_prism_imports_with_torch_and_the_pytorch_side_absent():
    r = subprocess.run([sys.executable, "-c", _CHILD], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "LOADED []" in r.stdout, r.stdout[-2000:]


def test_the_door_hands_each_branch_its_own_prism():
    from neurobrix import branch_door
    assert branch_door.side_of("compiled") == branch_door.side_of("sequential") == "pytorch"
    branch_door.choose("compiled")
    assert branch_door.module("prism").__name__ == "neurobrix.pytorch.prism"
    branch_door._CHOSEN[0] = None                       # a new process
    branch_door.choose("triton_sequential")
    assert branch_door.module("prism").__name__ == "neurobrix.triton.prism"
    assert branch_door.side() == "triton"
    solver, = branch_door.names("prism", "solver", "PrismSolver")
    assert solver.__module__ == "neurobrix.triton.prism.solver"
    with pytest.raises(RuntimeError, match="BRANCH ALREADY CHOSEN.*one process runs one branch"):
        branch_door.choose("compiled")


def test_an_unknown_mode_is_refused_not_sent_to_a_side():
    """qa 1278-3: a mode the door does not know is refused by name, never the PyTorch side by default."""
    from neurobrix import branch_door
    with pytest.raises(ValueError, match="unknown engine mode 'tritn'"):
        branch_door.side_of("tritn")
    with pytest.raises(ValueError):
        branch_door.choose("")


def test_a_branch_this_install_does_not_hold_is_refused_by_name(monkeypatch):
    """qa 1278-1: with src/neurobrix/pytorch deleted, a PyTorch mode met a bare ModuleNotFoundError at the door."""
    from neurobrix import branch_door

    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}", name="neurobrix.pytorch")
    branch_door.choose("compiled")
    monkeypatch.setattr(branch_door.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="BRANCH NOT INSTALLED: the pytorch branch is not installed here"):
        branch_door.module("prism", "autodetect")


CAN_DROP_PAGES_TWIN = (
    "neurobrix.pytorch.mapped_pages",
    "nbxtensor.io.mapped_shards",
)


def test_can_drop_pages_twin_pair_matches_without_drift(monkeypatch):
    """PyTorch's stdlib mmap check and Triton's nbxtensor check are a registered twin pair that cannot drift."""
    import importlib
    import mmap
    from neurobrix.pytorch.prism import expert_topology as pt_topo
    from neurobrix.triton.prism import expert_topology as tr_topo

    pt_mod, tr_mod = (importlib.import_module(m) for m in CAN_DROP_PAGES_TWIN)
    assert pt_topo.can_drop_pages is pt_mod.can_drop_pages
    assert tr_topo.can_drop_pages is tr_mod.can_drop_pages
    assert pt_topo.can_drop_pages() is tr_topo.can_drop_pages()
    with monkeypatch.context() as mp:
        mp.setattr(mmap, "MADV_DONTNEED", 4, raising=False)
        mp.setattr(mmap, "mmap", type("_MadviseMmap", (), {"madvise": lambda self, *a: None}))
        assert pt_topo.can_drop_pages() is tr_topo.can_drop_pages() is True
    monkeypatch.delattr(mmap, "MADV_DONTNEED", raising=False)
    assert pt_topo.can_drop_pages() is tr_topo.can_drop_pages() is False
    monkeypatch.undo()
    monkeypatch.setattr(mmap, "mmap", type("_NoMadviseMmap", (), {}))
    assert pt_topo.can_drop_pages() is tr_topo.can_drop_pages() is False
