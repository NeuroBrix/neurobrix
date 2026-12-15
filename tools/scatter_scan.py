#!/usr/bin/env python3
"""Where does tensor semantics live outside the nbxtensor library?

NBXTensor is meant to be ONE library: the dtype table, shapes, strides and
views, broadcasting, type promotion, allocators and memory plans, device
backends, kernels and their cost. The engine (Prism, the DtypeEngine's policy,
the flows, the execution modes) should only IMPORT it. This tool finds the
definitions that still live in the engine, so the migration can be measured and
the list of exceptions can only shrink.

It reads code with `ast`, never with grep: a comment or a string that mentions
"stride" is not a definition. It walks every function and class (nested ones
included) under the engine roots and reports those whose name is tensor
semantics, plus the whole modules the design moves into the library.

    python3 tools/scatter_scan.py               # markdown table
    python3 tools/scatter_scan.py --tsv         # the list format
    python3 tools/scatter_scan.py --write-list  # rewrite tools/scatter_list.tsv (refused if its count rose)

The engine's list (tools/scatter_list.tsv) holds every definition still found, each with its destination in the
library, reviewed by hand; its header counts them. The guard test compares the two: a definition found but not listed
fails (the scatter grew), a definition listed but no longer found fails (it moved: delete its line), and the count
never rises over the header (`tests/unit/nbxtensor_boundary/test_the_scatter_only_shrinks.py`). The scan reads the
engine's source only.

THE TWO BRANCHES (RED_LINES.md lines 16-22): a doubled brick lives at `pytorch/<brick>/` and `triton/<brick>/`. By
PATH and NAME only, never from a list: a definition `f` of `triton/<brick>/<rel>.py` is the twin of `f` in
`pytorch/<brick>/<rel>.py`. A twin is held to its original's entry: where the original is a row (or reviewed in
NOT_SEMANTIC, or a whole module in MODULES_TO_LIBRARY), the twin is that row, never a second one; a twin's definition
its original does not carry is its own row. `scan(twin_aware=False)` is the raw count (twins counted separately); the
markdown header and `--counts` print both.

    python3 tools/scatter_scan.py --counts      # the definitions both ways: raw and twin-aware
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "src" / "neurobrix"
#: the engine's list of what is still scattered, with its destination in the library
LIST = Path(__file__).with_name("scatter_list.tsv")

# The engine roots the Triton branch runs through. The PyTorch branch
# (core/runtime/graph, core/flow, kernels/metadata_ops.py ...) is a separate
# product by design and is NOT a migration target: torch is its tensor
# library. Its files are skipped. The PyTorch side of a doubled brick
# (pytorch/<brick>) is read: it holds the ORIGINALS the twin rule folds the
# Triton twins into (RED_LINES.md lines 16-22); a PyTorch-only torch file of it
# is in PYTORCH_BRANCH_FILES.
ROOTS = ("triton", "kernels", "pytorch/prism", "pytorch/strategies", "pytorch/neurotax", "core/memory", "core/module",
         "core/runtime", "core/state")
SKIP_PARTS = ("triton_kernels_ref", "__pycache__")
PYTORCH_BRANCH_PREFIXES = ("core/runtime/graph/",)
PYTORCH_BRANCH_FILES = {"pytorch/kernels/metadata_ops.py", "pytorch/core/runtime/torch_allocator.py",
                        "core/runtime/graph_executor.py",
                        # the compiled halves split out of the kernel files: they stay with the engine (M1)
                        "pytorch/kernels/ops/residual_chain_torch.py", "pytorch/kernels/ops/fused_upsample_conv_torch.py",
                        # the PyTorch engine's one registered host block (torch's pinned memory): no Triton twin
                        "pytorch/strategies/pinned_block.py"}

# Names the pattern catches that are NOT tensor semantics (reviewed by hand;
# a line here says why, and the list only grows with a reason).
NOT_SEMANTIC = {
    ("pytorch/prism/chunked_region.py", "region_carriers"): "a region's carrier tensors, Prism's tiling plan",
    ("core/module/tiling_engine.py", "_detect_pixel_shuffle_broadcast_chains"): "graph pattern detection",
    ("triton/core/module/tiling_engine.py", "_detect_pixel_shuffle_broadcast_chains"): "graph pattern detection",
    ("core/runtime/graph/promotion.py", "_promote_int"): "symbolic seq_len promotion of build constants (a graph pass)",
    ("core/runtime/graph/promotion.py", "_promote_int_value"): "symbolic seq_len promotion of build constants (a graph pass)",
    ("triton/prism/solver.py", "_arena_over_allocation"): "Prism's decision on a fact of the library (the arena's "
        "bytes, nbxtensor.memory.layout; the device's largest allocation, the profile) - COST.md section 2",
    ("triton/prism/solver.py", "_store_arena_over_allocation"): "Prism's decision on a fact of the library (an expert "
        "store's dense arena, nbxtensor.memory.layout) - COST.md section 2",
    ("triton/prism/autodetect.py", "_measure_arena_factor"): "the engine measuring a profile fact at its first launch "
        "(the arena's hold over Prism's walk, triton/prism/arena_probe): the hold is the library's own peak window",
    ("triton/prism/solver.py", "_arena_door"): "Prism's policy over a plan, reading the two facts above - COST.md "
        "section 2",
    ("triton/prism/solver.py", "_arena_mb_of"): "reads the arena bytes the library laid out (ComponentMemory.arena_bytes) "
        "and refuses where none was",
    ("pytorch/strategies/zero3.py", "_install_block_on_arena"): "the zero3 ratchet handing a block's device copy to "
        "the sequence (`seq.rebind_partial`, `recompute_op_devices_for_slots`): a call of the sequence's binding API, "
        "no arena layout, size or copy computed; its Triton twin calls the TritonSequence's",
    ("core/module/temporal_stream_runner.py", "nbytes"): "a parked stream state answering the library's deferred-free "
        "batch (nbxtensor.memory.deferred_frees.DeferredFrees.add reads t.nbytes()) with the device bytes it holds: "
        "none, it waits in host memory; no size is computed",
    ("pytorch/prism/cpu_config.py", "pinned_cap_mb"): "Prism's ceiling on the host RAM it plans page-locked, a "
        "residency policy over the profile's RAM figure (as _host_pinned_budget_mb below): no tensor, layout or "
        "allocation; its Triton twin is held to this entry",
    ("core/runtime/host_held.py", "pinned_bytes"): "the engine's own tier summing the sizes of the pieces it holds "
        "page-locked (each piece's nbytes as loaded): no allocation, the lock itself is the library's "
        "(nbxtensor.memory.pin_host_buffer) or the PyTorch branch's",
    ("core/runtime/host_held.py", "pinned_in_process"): "the sum of pinned_bytes over the engine's live tiers, read "
        "by Prism's ceiling above: accounting of the engine's own held pieces, no allocation",
    ("core/state/residency_tier.py", "_host_pinned_budget_mb"): "Prism's host-tier budget in MB, a residency policy "
        "over the profile's host facts (host_measured, cpu.ram_mb, runtime_base_mb): no tensor, layout or allocation; "
        "the library exposes no host budget (its backend.host_memory reads the free RAM, a fact, not a policy)",
    ("pytorch/neurotax/tie.py", "_carriers"): "a walk of topology.json's keys (the places under the flow that carry a "
        "logits_source key, by path): no tensor, no shape, no memory; 'carrier' here is a key's carrier",
    ("pytorch/prism/host_footprint.py", "pinned_class"): "the size class torch's own caching host allocator rounds a "
        "pinned block to (ATen CachingHostAllocator roundSize), priced by the PyTorch Prism: torch is that branch's "
        "tensor library and the branch never imports nbxtensor (red line R34)",
    ("pytorch/prism/sequence_graph_reserve.py", "_view_strides"): "the PyTorch Prism predicting, before any tensor "
        "exists, the strides torch gives a view so it can price a captured step's pool: torch is that branch's tensor "
        "library and the branch never imports nbxtensor (red line R34)",
    ("pytorch/prism/sequence_graph_reserve.py", "allocator_settings"): "reads which settings string the operator or "
        "the vendor file gives torch's caching allocator: a configuration lookup, no size, layout or allocation",
    ("pytorch/strategies/disk_tensor_stream.py", "nbytes"): "a streamed torch weight's byte size from its shape and "
        "torch's element size: torch is that branch's tensor library and the branch never imports nbxtensor (red line "
        "R34)",
    ("core/memory/observed_demand.py", "arena_activation_mb"): "Prism's price of a component's activation: the "
        "estimate scaled by the device's arena factor (a profile fact), floored by an observed demand; a planning "
        "decision over facts, no tensor, layout or allocation",
    ("triton/core/runtime/runtime_quant.py", "triton_tensor_nbytes"): "picks which of the library's own byte counts "
        "a loaded weight answers (QuantizedWeight.nbytes_total or Tensor.nbytes): no size is computed here",
    ("triton/prism/runtime_widths.py", "_cached_itemsize"): "the Triton Prism's memo of the library's own answer "
        "(nbxtensor.dtype.itemsize), read once per dtype name over a graph of thousands of tensors: no size computed",
}

# Names that are tensor semantics wherever they are defined.
SEMANTIC = re.compile(
    r"(stride|broadcast|itemsize|dtype_size|bytes_per_elem|result_type"
    r"|promote_(int|types?|dtype|func)|contiguous|numel|nbytes"
    r"|view_strides|can_view|bf16_|float32_to_bf16|carrier"
    r"|malloc|allocator|arena|memory_pool|pinned|host_slab"
    r"|copy_nd|strided_copy|strided_scatter|fill_constant|slice_bounds)",
    re.IGNORECASE,
)

# Whole modules the design moves into the library (the library's design, section 3).
MODULES_TO_LIBRARY = {
    "kernels/nbx_tensor.py": "tensor + memory + backend (split in M2)",
    "kernels/metal_device.py": "memory/metal + backend/metal",
    "kernels/quantized_tensor.py": "quant",
    "kernels/launch_keys.py": "ops: launch decisions as pure functions",
    "kernels/launcher.py": "backend: kernel launcher",
    "kernels/autotune_bucket.py": "ops/autotune",
    "kernels/autotune_certified.py": "ops/autotune",
    "kernels/autotune_refusals.py": "ops/autotune",
    "kernels/screen_oracle.py": "ops/autotune",
    "kernels/oom_advice.py": "memory",
    "kernels/wrappers.py": "ops (split by op family in M2)",
    "kernels/dispatch.py": "ops: the op table (its view rule goes to shape/)",
    "triton/itemsize.py": "dtype: the one table reader",
    "triton/arena.py": "memory",
    "triton/memory_pool.py": "memory",
    "triton/device_transfer.py": "memory/transfer",
    "triton/launcher_contract.py": "backend",
    "triton/triton_ext_driver.py": "backend/metal",
    "triton/metal_backend.py": "backend/metal",
    "triton/cpu_backend.py": "backend/cpu",
    "triton/replay_graph.py": "backend: graph capture primitive (the engine keeps FrozenPlan)",
}


#: the two branches, each a directory of the engine holding its side of every doubled brick
SIDES = ("pytorch", "triton")


def twin_original(rel: str, engine: Path = ENGINE):
    """The path (relative to the engine) of the PyTorch file a `triton/<brick>/<rel>` file twins, when the brick is
    doubled (a directory of that name under both branches) and that file exists; else None."""
    parts = Path(rel).parts
    if len(parts) < 3 or parts[0] != "triton" or not (engine / "pytorch" / parts[1]).is_dir():
        return None
    orig = Path("pytorch", *parts[1:])
    return str(orig) if (engine / orig).is_file() else None


def _files(engine: Path = ENGINE):
    for root in ROOTS:
        base = engine / root
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            if any(s in p.parts for s in SKIP_PARTS):
                continue
            yield p


def scan(engine: Path = ENGINE, twin_aware: bool = True):
    """The scattered definitions of the engine at `engine` (src/neurobrix by default): (path, symbol, where) rows.
    `twin_aware` (the default) folds every twin into its original's row (module docstring); False is the raw scan."""
    rows = _raw_scan(engine)
    if not twin_aware:
        return rows
    keys = {(r[0], r[1]) for r in rows}
    out = []
    for r in rows:
        orig = twin_original(r[0], engine)
        if orig is not None and ((orig, r[1]) in keys or (orig, r[1]) in NOT_SEMANTIC or orig in MODULES_TO_LIBRARY):
            continue                     # the twin is its original's row (or its original's review)
        out.append(r)
    return out


def _raw_scan(engine: Path):
    rows = []
    ops_left = False
    for p in _files(engine):
        rel = str(p.relative_to(engine))
        if rel in PYTORCH_BRANCH_FILES or rel.startswith(PYTORCH_BRANCH_PREFIXES):
            continue
        if rel in MODULES_TO_LIBRARY:
            rows.append((rel, "*", MODULES_TO_LIBRARY[rel]))
            continue
        if rel.startswith("kernels/ops/"):
            if p.name != "__init__.py":
                ops_left = True   # a Triton kernel file still in the engine: the directory is still to move
            continue  # the kernel files move as a directory (ops/)
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        seen = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (SEMANTIC.search(node.name) and node.name not in seen
                        and (rel, node.name) not in NOT_SEMANTIC):
                    seen.add(node.name)
                    rows.append((rel, node.name, f"line {node.lineno}"))
    if ops_left:
        rows.append(("kernels/ops/", "*", "ops: every kernel file"))
    return rows


class ListRefused(RuntimeError):
    """The list would be raised: the scatter only shrinks."""


def read_list(path: Path = LIST):
    """({header name: value}, {(path, symbol): destination in the library}) of the engine's list."""
    head, rows = {}, {}
    for line in path.read_text().splitlines():
        if line.startswith("# ") and ": " in line and " " not in line[2:].split(": ", 1)[0]:
            k, v = line[2:].split(": ", 1)
            head[k] = v
        elif line.strip() and not line.startswith("#") and not line.startswith("path\t"):
            rel, symbol, dest = (line.split("\t") + ["", ""])[:3]
            rows[(rel, symbol)] = dest
    return head, rows


def write_list(path: Path = LIST) -> int:
    """Rewrite the list from a fresh scan, every destination already written kept; refused if the count rose."""
    found = sorted({(r[0], r[1]) for r in scan()})
    head, dest = read_list(path) if path.exists() else ({}, {})
    if "definitions" in head and len(found) > int(head["definitions"]):
        raise ListRefused(f"{path.name}: definitions rose from {head['definitions']} to {len(found)}: write the new "
                          f"tensor semantics in nbxtensor, never raise the list")
    out = ["# Tensor semantics still defined in the engine (tools/scatter_scan.py --write-list), each with its",
           "# destination in nbxtensor. The count only goes down.", f"# definitions: {len(found)}",
           "path\tsymbol\tdestination in nbxtensor"]
    out += ["\t".join((r, sym, dest.get((r, sym), ""))) for r, sym in found]
    path.write_text("\n".join(out) + "\n")
    return len(found)


def counts_line(engine: Path = ENGINE) -> str:
    """The scattered definitions counted both ways, as the list counts them (distinct path and symbol)."""
    raw = {(r[0], r[1]) for r in scan(engine, twin_aware=False)}
    aware = {(r[0], r[1]) for r in scan(engine)}
    return (f"definitions: raw {len(raw)} (twins counted separately); twin-aware {len(aware)} "
            f"(a twin is its original's row); the list's header: {read_list()[0].get('definitions')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", action="store_true")
    ap.add_argument("--write-list", action="store_true")
    ap.add_argument("--counts", action="store_true", help="the definitions both ways: raw and twin-aware")
    a = ap.parse_args()
    if a.write_list:
        print(f"{LIST.name}: {write_list()} definitions")
        return 0
    if a.counts:
        print(counts_line())
        return 0
    rows = scan()
    if a.tsv:
        for r in rows:
            print("\t".join(r))
        return 0
    mods = [r for r in rows if r[1] == "*"]
    defs = [r for r in rows if r[1] != "*"]
    print(f"# Tensor semantics outside nbxtensor: {len(mods)} modules to move, "
          f"{len(defs)} definitions scattered in the engine\n# {counts_line()}\n")
    print("| file | definition | where / destination |\n|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
