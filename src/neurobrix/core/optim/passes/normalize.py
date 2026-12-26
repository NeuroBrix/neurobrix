"""The graph as the branch's sequence will actually run it - for anyone who must plan on it: the branch-neutral half.

Prism partitions the RAW container graph. Each sequence then transforms that graph IN PLACE
before the executor runs it. So a `layer_streaming` segment boundary names an op id that the
fusions have already rewritten away, and the strategy refuses at execution:

    layer_streaming: the plan's segment boundaries are not in 'model's graph
    (2 of 4 op ids absent, e.g. 'aten.silu::843')

Measured 2026-09-22 on this rack, under Apple silicon's own unified profile (the census shadow
reads the PROFILE, not the card, so another machine's plan is reproducible here):
`_fuse_swiglu_ops` alone takes DeepSeek-Coder-V2-Lite from 11 722 ops to 10 745 in the
execution order, folding 977 silu+mul pairs into `custom.swiglu_fused` - and both
`aten.silu::843` and `aten.silu::890`, the two boundary ids Apple silicon measured at two different
rungs, are among what it removes.

Re-partitioning at execution is design-rejected (`solver.py`, the `Plan` dataclass): a
boundary recomputed on a different graph is not the boundary the budget was accepted under.
So the graph is normalized BEFORE the partition instead, and both sides then speak about the
same ops.

WHICH GRAPH THE STRATEGY CUTS (2026-09-24). The header above assumed the executor's graph is
rewritten before `layer_streaming` reads it. A streamed component's base executor holds no
weights and never compiles, so its graph is the one loaded - and Apple silicon's 26 "boundaries not in
the graph" refusals were exactly the boundaries the partition had put ON a fused op
(`custom.swiglu_fused::15` and `::31` of granite-speech at 4 096 MB: 2 of 16, both absent, the
base graph holding no fused op at all). So the strategy now cuts `normalize_for_branch(base
graph)` - each branch half's function below - and each piece's own sequence compiles what it receives.

WHY THREE `normalize.py` (read 2026-12-24, #3977)
-------------------------------------------------
Normalizing a graph is one job with two halves, split by the red line that doubles every brick touching a
branch's machinery:

* this file, `core/optim/passes/normalize.py`: what is pure plain data and identical for both branches, so it
  lives once - `graph_copy`, `graph_fingerprint`, `boundaries_present`, `sequence_rewrites_graph`, and
  `apply_load_fusions` (the MoE and Gated Delta Rule fusions every mode's executor applies at load, formerly
  copied word for word in both branch files). It imports neither torch nor `neurobrix.triton`.
* `pytorch/core/optim/passes/normalize.py`: modes `compiled` and `sequential`. `compiled` adds the rewrites
  `CompiledSequence.compile` performs (dead causal mask, then the RoPE fusion asked through the PyTorch fusion
  store's own rule `apply_sequence_rope_fusion`, which reads the KV cache's intercepted op types); a Triton mode
  is refused by name.
* `triton/core/optim/passes/normalize.py`: modes `triton` and `triton_sequential`. `triton` adds the rewrites
  `TritonSequence.compile` performs (dead causal mask, the Triton fusion store, the RoPE fusion), in its order
  and behind its gates; the census reuses them (`apply_triton_rewrites`).

The two branch halves cannot merge: each imports its own branch's fusion store and plan-time precision contract
(`pytorch.prism.runtime_widths` / `triton.prism.runtime_widths`), and a Triton run must never load the PyTorch
folder. `branch_door.module("core.optim.passes", "normalize", mode=...)` picks the half a mode reads.

Two OPT-IN load-time passes rewrite the execution order and are NOT mirrored by either half:
`NBX_OPTIM_DEAD_CODE` and `NBX_OPTIM_FUSION_HORIZONTAL` (`GraphExecutor`). With either on, the
graph the strategy cuts differs from the one planned and `layer_streaming` refuses at its
fingerprint check - a refusal, not a wrong cut.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional


def sequence_rewrites_graph(mode: str) -> bool:
    """The mode whose sequence performs the rewrites of `_triton_pure_passes` (`TritonSequence.
    compile`). `triton_sequential` runs the loaded graph op by op and performs none of them."""
    return str(mode or "").lower() == "triton"


_PLAIN_SCALARS = (str, int, float, bool, type(None))


def graph_copy(graph: Dict[str, Any]) -> Dict[str, Any]:
    """An exact deep copy of a graph - plain data read from graph.json (dicts, lists, tuples, strings, numbers,
    booleans, None), shared containers kept shared, immutable values returned as they are - copy.deepcopy's result
    without its per-object dispatch: 0.81 s against 1.21 s on DeepSeek-Coder-V2-Lite's 11 722 ops, 7.1 s against
    13.0 s on Qwen3-30B-A3B's 115 419 (2026-10-30, a copy the plan makes once per MoE graph). marshal was faster on
    Qwen3 and twice as slow on DeepSeek. A graph holding anything but plain data is refused by name."""
    memo: Dict[int, Any] = {}

    def cp(o):
        t = type(o)
        if t is dict or t is list or t is tuple:
            hit = memo.get(id(o))
            if hit is not None:
                return hit
            if t is dict:
                out = memo[id(o)] = {}
                for k, v in o.items():
                    out[k] = cp(v)
            elif t is list:
                out = memo[id(o)] = []
                out.extend(cp(v) for v in o)
            else:
                out = memo[id(o)] = tuple(cp(v) for v in o)
            return out
        if t in _PLAIN_SCALARS:
            return o
        raise TypeError(f"graph_copy: the graph holds a {t.__name__}, which is not plain data")
    return cp(graph)


def boundaries_present(graph: Dict[str, Any], bounds) -> list:
    """The boundary op ids in `bounds` that the graph's execution order does NOT contain.

    The invariant a gate should assert. Deliberately NOT a check for one op id: the boundary
    MOVES with the memory rung - Apple silicon measured `aten.silu::890` at its profile budget and
    `aten.silu::843` at 12 288 MB for the same model - so a cell pinned to an id would pass at
    another rung and prove nothing.
    """
    order = set(graph.get("execution_order") or [])
    return [b for pair in (bounds or []) for b in pair if b not in order]


def graph_fingerprint(graph: Dict[str, Any]) -> str:
    """The identity of the graph a plan was cut on: its op count and a sha256 of its execution
    order. Prism records it for every streamed component and `layer_streaming` refuses to cut a
    graph whose fingerprint differs - the door behind which a boundary check cannot pass by the
    luck of where the cut fell (register 106: a MoE fusion the plan did not make left the few
    boundaries of a 2-piece plan on untouched ops, and the presence check passed)."""
    order = list(graph.get("execution_order") or [])
    return f"{len(order)}:" + hashlib.sha256("\n".join(order).encode()).hexdigest()[:16]


def apply_load_fusions(graph: Dict[str, Any], family: str, declared_moe: Optional[bool]) -> None:
    """IN PLACE: the two fusions every mode's executor applies at load (`GraphExecutor`), both pure over the graph.

    FIRST the MoE fusion, when `family` is given: it is not a branch rewrite - the doctrine is that it runs in all
    modes - and it is by far the largest: measured on DeepSeek-Coder-V2-Lite, 11 722 ops -> 2 678, folding the expert
    matmuls into 26 `custom::moe_fused` ops (`aten.mm::2648`, a boundary the executor could not find, is among what it
    removes). `declared_moe` is the declaration a flow makes for a MoE LM packaged under another family
    (`GraphExecutor.set_moe_config`): None when there is none, else the `norm_topk_prob` the fused op carries. A
    failure is refused by name: planning on the un-fused graph would hand the executor boundaries it cannot find.
    THEN the Gated Delta Rule fusion, in every mode, so Prism's cuts and the run see the same fused graph."""
    if family:
        try:
            from neurobrix import branch_door as _branch_door
            from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe
            tokens = _branch_door.names("neurotax", "", "moe_tokens")[0]()
            if declared_moe is None:
                detect_and_fuse_moe(graph, family, tokens=tokens)
            else:
                detect_and_fuse_moe(graph, family, norm_topk_prob=bool(declared_moe), declared=True, tokens=tokens)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"normalize_for_branch: the MoE fusion failed on this graph "
                f"({type(exc).__name__}: {str(exc)[:160]}).\n"
                f"  Planning on the un-fused graph would hand the executor boundaries it "
                f"cannot find - a refusal rather than a silent fallback."
            ) from exc
    from neurobrix.core.runtime.graph.gated_delta_rule_fusion import detect_and_fuse_gated_delta_rule
    detect_and_fuse_gated_delta_rule(graph)
