"""Optimization policy - the doctrine piece of the OptimizationEngine.

Every pass class declares, before any transformation exists:
- its gate class: EXACT passes are byte-preserving by construction and
  may default on; FLOATING passes change floating-point results within
  a drift budget and are opt-in, always behind the drift gate;
- its provenance: the module where the pass lives (an existing file of
  `passes/`, never a future one), so
  every reported finding and every applied transformation traces back
  to one owning file;
- its version: bumped on any behavior change - part of the
  optimization-cache invalidation key (graph fingerprint + pass
  versions), so a stale cached plan can never survive a pass upgrade.

The registry is the single source of truth consumed by the analyzer
(to label findings), the report (to print gate columns), and - from
Phase 2 on - the pass driver (to decide what runs at each level).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GateClass(Enum):
    """How a pass must be proven before it lands or runs."""

    # Byte-preserving by construction; gate = byte-identical full-zoo
    # optimizer-ON vs optimizer-OFF, on both engines. May default on.
    EXACT = "exact"

    # Changes floating-point results (reassociation, cancellation).
    # Gate = the drift-gate policy vs the unoptimized oracle. Opt-in
    # only, never enabled by a default level.
    FLOATING = "floating"


@dataclass(frozen=True)
class PassPolicy:
    name: str
    gate_class: GateClass
    provenance: str  # owning module (relative to neurobrix.core.optim)
    version: int  # bump on ANY behavior change (cache invalidation)
    default_on: bool  # eligible for the default "exact" level
    summary: str


# One entry per pass class; one file per pass class (the architecture
# law): the registry names exactly the pass modules of `passes/`, each
# entry's name being its module's stem, and nothing that does not exist
# (tests/unit/optim/test_pass_registry_matches_files_and_fusions.py).
# A class the analyzer can only REPORT, with no pass file yet, is not a
# pass: it lives in ANALYSIS_ONLY below. `default_on` is read as the real
# default by `core/fusion/registry.py` for the two fusion passes; for the
# others it states eligibility for the "exact" level, their runtime
# switch being the one their own hook reads (`GraphExecutor`).
PASS_REGISTRY: dict[str, PassPolicy] = {
    p.name: p
    for p in (
        PassPolicy(
            name="algebraic",
            gate_class=GateClass.EXACT,
            provenance="passes/algebraic.py",
            version=1,
            default_on=True,
            summary=(
                "Exact identities (x*1, x+0, x-0, x/1, pow 1, "
                "transpose-of-transpose, same-shape view/expand, "
                "full-range slice, same-dtype cast) and exact "
                "cancelling motifs (+c..-c, *v../v) on integer and "
                "shape algebra."
            ),
        ),
        PassPolicy(
            name="const_fold",
            gate_class=GateClass.EXACT,
            provenance="passes/const_fold.py",
            version=1,
            # default_on states ELIGIBILITY for the "exact" level once
            # the full-zoo byte gate passes. Until then the runtime
            # hook is env-opt-in (NBX_OPTIM_CONST_FOLD=1,
            # graph_executor._init_from_dag) - the gate window's single
            # source of truth is the hook, not this flag.
            default_on=True,
            summary=(
                "Values known in advance: ops whose inputs are all "
                "parameters/constants folded once at bind instead of "
                "every forward (transpose class excluded - view-owned "
                "by the per-engine pretranspose passes)."
            ),
        ),
        PassPolicy(
            name="cse",
            gate_class=GateClass.EXACT,
            provenance="passes/cse.py",
            version=1,
            default_on=True,
            summary=(
                "Common-subexpression elimination: identical op + "
                "identical inputs + identical attributes computed more "
                "than once."
            ),
        ),
        PassPolicy(
            name="dead_code",
            gate_class=GateClass.EXACT,
            provenance="passes/dead_code.py",
            version=1,
            default_on=True,
            summary="Ops whose outputs never reach a graph output.",
        ),
        PassPolicy(
            name="fusion_vertical",
            gate_class=GateClass.EXACT,
            provenance="passes/fusion_vertical.py",
            version=1,
            # Proven byte-identical and faster without regression on cardq
            # (2026-12-25, #3977) across text (TinyLlama-1.1B), image
            # (PixArt-Sigma-XL-2-1024-MS) and video (SANA-Video_2B_720p)
            # on both branches (triton and compiled).
            default_on=True,
            summary=(
                "Vertical fusion: matmul-class anchor + single-consumer "
                "elementwise/activation epilogue chain, lowered to fused "
                "Triton templates on the Triton branch."
            ),
        ),
        PassPolicy(
            name="fusion_horizontal",
            # RECLASSIFIED 2026-08-20 by its own byte gate. Declared
            # EXACT and required to earn it; the full-zoo gate refused.
            # omni_audio_compiled changed DETERMINISTICALLY (pass1 ==
            # pass2, both != the OFF baseline) while 61 of 65 artifacts
            # matched - the fused GEMM's wider N made the kernel choose
            # a different accumulation order over K, exactly the risk
            # the module documented before the gate ran. The contract
            # said reclassify rather than widen a tolerance, so it is
            # reclassified: the arithmetic is mathematically identical
            # and numerically reassociated, which is what FLOATING
            # means here.
            gate_class=GateClass.FLOATING,
            provenance="passes/fusion_horizontal.py",
            version=1,
            default_on=False,  # FLOATING: opt-in by name, never a default
            summary=(
                "Horizontal fusion: same-op same-shape siblings sharing "
                "an input (e.g. q/k/v projections) batched into one "
                "launch."
            ),
        ),
        PassPolicy(
            name="dead_causal_mask",
            # FLOATING, honestly: the attention reads a causal flag instead
            # of an additive -inf/0 mask, which can select another attention
            # kernel. Its proof is allclose to 1e-6 on the processor
            # (tests/unit/pytorch/test_the_compiled_prefill_hands_attention_
            # its_causal_flag_not_the_graph_s_mask.py), not byte identity.
            # Applied unconditionally by both compiled sequences (no switch):
            # default_on states that fact, it does not make it doctrine
            # (#3977, raised to ORCH).
            gate_class=GateClass.FLOATING,
            provenance="passes/dead_causal_mask.py",
            version=1,
            default_on=True,
            summary=(
                "A causal mask spelled out in the graph (ones -> tril -> "
                "logical_not -> where(-inf, 0)) becomes the attention's "
                "causal flag; the chain leaves the sequence."
            ),
        ),
        PassPolicy(
            name="invariant",
            # The same ops on the same inputs, evaluated once per request
            # instead of once per run: byte-identical by construction. On
            # whenever the container declares invariant inputs
            # (topology.json `state`); nothing to switch.
            gate_class=GateClass.EXACT,
            provenance="passes/invariant.py",
            version=1,
            default_on=True,
            summary=(
                "The ops a repeated component computes from its invariant "
                "inputs alone are evaluated once per request and kept as "
                "state (state engine step 4)."
            ),
        ),
        PassPolicy(
            name="rope_fusion",
            # Byte proof on the PyTorch branch: test_the_fused_run_equals_the_
            # chain_run_bit_for_bit (each product and sum rounded as the
            # chain rounds it). On by default in both compiled sequences;
            # NBX_DISABLE_ROPE_FUSION=1 keeps the chains.
            gate_class=GateClass.EXACT,
            provenance="passes/rope_fusion.py",
            version=1,
            default_on=True,
            summary=(
                "The rotate_half RoPE chains on a layer's queries and keys "
                "become one custom::rope_fused op (14 ops per layer)."
            ),
        ),
    )
}


# The modules of `passes/` that are not passes. `normalize.py` is the
# plan-time view of the graph a branch's sequence will run (it REPLAYS the
# pure passes for Prism); it transforms nothing at run time.
NON_PASS_MODULES: frozenset[str] = frozenset({"passes/__init__.py", "passes/normalize.py"})


# Finding classes the analyzer reports (gains map, `sweep.py`) that no
# pass implements yet - so no PASS_REGISTRY entry and no file. Each keeps
# the gate class its pass would have to earn, for the report's columns.
ANALYSIS_ONLY: dict[str, GateClass] = {
    # x*1, x/1, x+0 and cancelling motifs on floating values: exact in
    # mathematics, not in IEEE-754 (flush-to-zero, -0.0, promotion) -
    # left alone by `algebraic` (passes/algebraic.py header).
    "cancellation": GateClass.FLOATING,
    # transpose/permute consumed only by elementwise ops: a sink candidate.
    "layout": GateClass.EXACT,
}


def gate_class_of(category: str) -> GateClass:
    """The gate class of a finding category: a pass's, or an analysis-only class's. Unknown: refused by name."""
    if category in PASS_REGISTRY:
        return PASS_REGISTRY[category].gate_class
    if category in ANALYSIS_ONLY:
        return ANALYSIS_ONLY[category]
    raise ValueError(f"unknown pass category: {category}")


# --optim levels (engraved in the Phase 0 scoping doc):
#   off    - the optimizer never touches the load path.
#   report - analysis only, artifact written, zero transformation.
#   exact  - every EXACT pass with default_on=True.
#   full   - "exact" + explicitly opted-in FLOATING passes (each named
#            on the CLI; the level alone never enables them).
OPTIM_LEVELS: dict[str, tuple[str, ...]] = {
    "off": (),
    "report": (),
    "exact": tuple(
        p.name
        for p in PASS_REGISTRY.values()
        if p.gate_class is GateClass.EXACT and p.default_on
    ),
    "full": tuple(
        p.name
        for p in PASS_REGISTRY.values()
        if p.gate_class is GateClass.EXACT and p.default_on
    ),  # FLOATING passes join only by explicit opt-in flags
}
