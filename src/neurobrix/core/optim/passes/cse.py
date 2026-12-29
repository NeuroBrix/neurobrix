"""cse - shared planner for common-subexpression elimination (Phase 3).

EXACT-gate pass (policy.py). Engine-neutral half: pure-dict analysis
over the graph a sequence compiles. It computes a redundancy plan -
"op B recomputes what op A already produced, read A's output instead".
It never computes a value and never imports torch (R33-compatible).
Both sequences plan and lower it at compile, in the one step they share
(`core/runtime/sequence_steps.SequenceSteps._alias_repeated_ops`): the
duplicate ops leave the order and their readers read the kept output.
It is planned there because what makes two ops one computation is only
complete there: the precision contract and the interceptors.

WHY THIS IS WORTH LANDING NOW. It was deferred for a measured reason:
the per-op dispatch tax dominated, so deleting an op removed a
computation already drowned in its own launch toll. Frozen-plan replay
plus per-bucket stream capture crushed that floor, so a removed op
is now removed WORK *and* one fewer node in the captured graph - the
two levers multiply instead of masking each other.

=== THE EQUIVALENCE CONTRACT ===

Identical tensor ids are NOT identical values in a functionalised DAG,
for the same reason tid-reachability is not liveness (R19, 2026-08-19).
Two ops with the same op_type and the same input tids are
interchangeable ONLY if nothing between them could have changed what
those tids hold. Three exclusions, each with its evidence:

1. MUTATION BARRIERS. `aten::copy` is executed as `x.copy_(src)` by all
   three dispatch paths (compiled_ops, sequential_dispatcher,
   kernels/dispatch `_meta_copy`), and `aten::uniform`'s wrapper writes
   into its input. Such an op can rewrite the storage behind a tid
   whose id never changes - and because views (slice/select/…) alias
   their base, deciding *which* tids it reached is an aliasing analysis
   this planner deliberately does not attempt. The sound, cheap rule:
   every mutating op is a FULL BARRIER - all available expressions are
   killed at that point in execution order. Cost is negligible (a few
   hundred such ops zoo-wide); soundness is total.
   Note `_MUTATING_SUFFIX` alone is NOT a sufficient test here: the
   builder strips the trailing underscore, so `aten::copy_` is recorded
   as `aten::copy` and a suffix check matches nothing. The check is a
   named set, audited against the engine's own dispatch tables: in all
   three paths `fill`, `scatter`, `index_put` and `masked_fill` return a
   new tensor, they are not in it.
   The barrier covers what is computed AFTER a write. A value merged
   BEFORE it is wrong too when the write then goes through one of the
   two names (`b = f(x); c = f(x); c[0] = 1`): every tensor that may
   share storage with a written one (`written_storage`) is kept out.

2. RANDOM DRAWS ARE NEVER VALUE-NUMBERED. Two identical `randn` ops
   draw different values by design. Worse, under `NBX_FORCE_RAND_SEED`
   every draw comes from ONE sequential stream (nbxtensor/random/rng_pin.py,
   pytorch/rng_pin.py on the PyTorch branch), so
   merging two draws changes the draw COUNT and shifts every later
   draw - breaking the seeded battery baselines.

3. EQUALITY IS THE WHOLE RECORD. The key hashes op_type, the ORDERED
   input tids, the attributes (args AND kwargs - scalar and shape
   arguments live there), and the output dtype/device. It excludes the
   op's own uid and output tids. Deterministic by R28. Ops are merged
   only within one device. `distinct(uid)` adds what the graph does not
   record: the interceptor bound to the op (two attentions with the same
   inputs write two KV layers) and its place in the precision contract
   (an fp32 island and its half-precision twin round differently). An op
   kept apart keeps apart everything computed from it.

Further exclusions, matching const_fold's evidence:
  - non-`aten::` ops, and every tensor one writes or names as a bare
    string (`outside_the_model`): the renaming would not reach it. A
    tensor such an op only reads by reference may be merged;
  - any op whose output is a graph output (the positional contract is
    frozen; aliasing it away is not this pass's business);
  - ops with no tensor inputs, EXCEPT the deterministic creators of
    `_CREATORS` (`ones`, `full`, `scalar_tensor`, ...). Merging a lone
    creator buys one launch, but a creator is where a repeated chain
    starts: a causal mask the builder recorded once per layer
    (`ones(s, s)` -> `tril` -> `where(mask, 0, -inf)`, 22 times in
    TinyLlama's decoder) only merges if its creators merge first. The
    key holds the creator's whole attribute record (its symbolic shape,
    dtype, value), so only identical creations meet. Never `empty`
    (its contents are not a value) and never a draw.

VALUE NUMBERING. An op's inputs are keyed through the aliases already
planned (a dropped op's output names its kept twin), so a chain merges
link by link: once the 22 `ones` are one, the 22 `tril`s read one input
and merge, then the 22 `where`s. Aliases outlive a mutation barrier
(they are renamings already decided); only the table of available
expressions is cleared.

ONE VALUE, SEVERAL NAMES. Two constants the container recorded with the
same bytes, dtype and shape are one value (TinyLlama records its RoPE
tables once per layer: 44 constants of the same bytes), and a view of
one value under the same attributes is one value too. The planner KEYS
such names as their first twin, so the gathers that read them merge;
it drops no constant, and a view only when the ops it dropped were its
only readers. Both equalities
end at a mutation barrier: a write may have reached a constant through
a view, which this planner does not follow.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, Optional, Set

from neurobrix.core.runtime.symbols import output_symbols

PASS_NAME = "cse"

# Ops the ENGINES execute as a write into an input's storage. Audited
# 2026-08-19 against all three dispatch paths; see the module docstring.
# A mutating op is a full barrier, never a merge candidate.
MUTATING = {
    "aten::copy",
    "aten::uniform",
}

# Ops whose output is not a pure function of their inputs. Never merged
# AND never barriers - they simply cannot be value-numbered.
NONDETERMINISTIC = {
    "aten::rand", "aten::randn", "aten::rand_like", "aten::randn_like",
    "aten::randint", "aten::randint_like", "aten::multinomial",
    "aten::bernoulli", "aten::normal", "aten::uniform",
    "aten::exponential", "aten::randperm",
}

# Nullary ops whose output is a pure function of their attributes: the
# only no-input ops value-numbered (see the module docstring). `empty`
# is absent on purpose: its contents are not a value.
_CREATORS = {
    "aten::ones", "aten::zeros", "aten::full", "aten::scalar_tensor",
    "aten::arange", "aten::eye", "aten::linspace",
}

# VIEW CLASS - never merged for its own sake.
#
# A view op computes nothing: it returns metadata over its base's
# storage. Merging two of them removes a launch but zero work, and both
# engines run dedicated view passes (_eliminate_detach_ops,
# _eliminate_weight_transpose_ops, the pretransposed contract, the
# seq-dependent-constant narrowing that rewrites a weight slot in place)
# that assume each view op is its own node over its own base. const_fold
# leaves this class in the graph for the sibling reason (folding trades a
# free view for a materialized copy).
#
# A view is KEYED as its twin, so what reads the two merges, and it leaves
# the graph in one case: every op that read it was dropped. Kept, it would
# hold its base in memory for no reader.
#
# MEASURED, 2026-08-19: with every view eligible, the full-zoo byte gate
# went RED on sana1024_triton and vibevoice_triton - deterministic
# (pass1 == pass2) but different from the OFF baselines; the first
# divergence was aten.cat::3 in the RoPE neighbourhood, and all the merges
# were views (view 59, slice 21, unsqueeze 19).
VIEW_CLASS = {
    "aten::view", "aten::_unsafe_view", "aten::reshape",
    "aten::slice", "aten::select", "aten::unsqueeze", "aten::squeeze",
    "aten::expand", "aten::expand_as", "aten::permute",
    "aten::transpose", "aten::t", "aten::detach", "aten::alias",
    "aten::narrow", "aten::unfold", "aten::flatten", "aten::unflatten",
    "aten::split", "aten::split_with_sizes", "aten::unbind", "aten::chunk",
    "aten::movedim", "aten::swapaxes", "aten::as_strided",
    "aten::view_as_real", "aten::view_as_complex",
}

# Ops that return their input's storage when there is nothing to do. They
# compute otherwise, so they merge; a write through one may reach the other side.
_MAY_ALIAS = VIEW_CLASS | {
    "aten::_to_copy", "aten::to", "aten::lift_fresh", "aten::contiguous",
    "aten::dropout", "aten::atleast_1d", "aten::atleast_2d", "aten::atleast_3d",
    "aten::broadcast_tensors",
}


# The ops a decode cache may answer in place of the graph (its attentions, a
# count over the mask). It may be bound after a compile, by op uid: each
# keeps its own op, whatever the graph records.
_HELD_BY_A_CACHE = ("scaled_dot_product_attention", "aten::cumsum")


# Ops that compute nothing of their own: one function answers them all alike.
PURE_CLASS = _CREATORS | VIEW_CLASS


def mutates(op_type: str) -> bool:
    """Whether the engines execute `op_type` as a write into its input's storage."""
    return op_type in MUTATING or op_type.endswith("_")


def written_storage(ops: Dict[str, Any], order: Any) -> Set[str]:
    """Every tensor that may share storage with one an op of `order` writes into."""
    if not any(mutates(str(ops[u].get("op_type", ""))) for u in order):
        return set()
    parent: Dict[str, str] = {}

    def root(tid: str) -> str:
        while parent.setdefault(tid, tid) != tid:
            parent[tid] = tid = parent[parent[tid]]
        return tid

    targets = []
    for uid in order:
        op = ops[uid]
        op_type = str(op.get("op_type", ""))
        ins = op.get("input_tensor_ids") or []
        if not ins or not (op_type in _MAY_ALIAS or mutates(op_type)):
            continue
        for tid in op.get("output_tensor_ids") or []:
            parent[root(tid)] = root(ins[0])
        if mutates(op_type):
            targets.append(ins[0])
    written = {root(t) for t in targets}
    return {t for t in list(parent) if root(t) in written}


def rename_tensor_refs(op: dict, rename: dict) -> bool:
    """Re-point every tensor reference in `op` through `rename`.

    Shared by both engines' lowering so they cannot drift. Tensor ids
    live in `input_tensor_ids` AND inside `attributes` - capture.py
    emits {"type": "tensor", "tensor_id": …} and
    {"type": "tensor_tuple", "tensor_ids": [...]} in both `args` and
    `kwargs`. A lowering that renames only the id list leaves an
    attribute pointing at a dropped output, whose slot is never
    written: the op then reads None at run time (measured on
    aten.mul::278, Qwen3-Coder int4 decode, 2026-08-19). Same lesson as
    R19's collect_input_tids.

    Returns True when anything was rewritten.
    """
    touched = False
    ins = op.get("input_tensor_ids")
    if ins and any(t in rename for t in ins):
        op["input_tensor_ids"] = [rename.get(t, t) for t in ins]
        touched = True

    def walk(node):
        nonlocal touched
        if isinstance(node, dict):
            tid = node.get("tensor_id")
            if isinstance(tid, str) and tid in rename:
                node["tensor_id"] = rename[tid]
                touched = True
            tids = node.get("tensor_ids")
            if isinstance(tids, list) and any(
                    isinstance(t, str) and t in rename for t in tids):
                node["tensor_ids"] = [
                    rename.get(t, t) if isinstance(t, str) else t
                    for t in tids]
                touched = True
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(op.get("attributes", {}))
    return touched


def outside_the_model(ops: Dict[str, Any]) -> Set[str]:
    """The tensors no merge may touch: what a non-aten op writes, and what one names in its attributes as a bare
    string (`topk_indices_tid`, an expert's list of weights) that `rename_tensor_refs` does not re-point."""
    found: Set[str] = set()

    def walk(node):
        if isinstance(node, str):
            found.add(node)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, dict):
            for key, v in node.items():
                walk(key)
                if key == "tensor_id" or (key == "tensor_ids" and isinstance(v, list)):
                    continue
                walk(v)

    for op in ops.values():
        if not str(op.get("op_type", "")).startswith("aten::"):
            found.update(op.get("output_tensor_ids") or [])
            walk(op.get("attributes") or {})
    return found


def _tensor_refs(op: dict) -> Set[str]:
    """Every tensor `op` reads: its inputs, and the references in its attributes that `rename_tensor_refs` re-points."""
    found = set(op.get("input_tensor_ids") or [])

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("tensor_id"), str):
                found.add(node["tensor_id"])
            if isinstance(node.get("tensor_ids"), list):
                found.update(t for t in node["tensor_ids"] if isinstance(t, str))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(op.get("attributes") or {})
    return found


def _with_their_views(ops: Dict[str, Any], order: list, merges: list, views: Dict[str, dict]) -> list:
    """`merges`, plus each view of `views` that only dropped ops read, in execution order. It computes nothing, but
    left in the order it holds its source until its own old place: a vision tower's attention mask, built once
    instead of 28 times, stayed in memory to the last layer with the comparison it came from."""
    dropped = {m["drop"]: m for m in merges}
    readers: Dict[str, int] = {}
    for uid in order:
        if uid not in dropped:
            for tid in _tensor_refs(ops[uid]):
                readers[tid] = readers.get(tid, 0) + 1
    for uid in reversed(order):
        view = views.get(uid)
        if view is None or any(readers.get(gone) for gone, _kept in view["alias"]):
            continue
        dropped[uid] = view
        for tid in _tensor_refs(ops[uid]):
            readers[tid] -= 1
    return [dropped[uid] for uid in order if uid in dropped]


def _canon(node) -> object:
    """Canonical, order-stable form of an attribute subtree."""
    if isinstance(node, dict):
        return {k: _canon(node[k]) for k in sorted(node)}
    if isinstance(node, (list, tuple)):
        return [_canon(v) for v in node]
    return node


def _aliased(attributes: dict, alias: dict) -> dict:
    """The op's attributes with every tensor reference read through `alias` (a copy: the dag is not rewritten here)."""
    op = {"attributes": copy.deepcopy(attributes)}
    rename_tensor_refs(op, alias)
    return op["attributes"]


def _identical_constants(tensors: dict) -> dict:
    """{constant tid: the first constant of the same recorded bytes, dtype and shape}, for every later twin."""
    first, same = {}, {}
    for tid in sorted(tensors):
        t = tensors[tid] or {}
        if not t.get("constant"):
            continue
        if isinstance(t.get("constant_key"), str) and t["constant_key"]:     # one key = one content (the container dedups)
            same[tid] = first.setdefault((t.get("dtype"), json.dumps(t.get("shape")), "key", t["constant_key"]), tid)
        elif isinstance(t.get("constant_inline"), str) and t["constant_inline"]:
            same[tid] = first.setdefault((t.get("dtype"), json.dumps(t.get("shape")), "inline", t["constant_inline"]), tid)
        elif isinstance(t.get("constant_data"), str) and t["constant_data"]:
            same[tid] = first.setdefault((t.get("dtype"), json.dumps(t.get("shape")), "data", t["constant_data"]), tid)
    return {tid: twin for tid, twin in same.items() if tid != twin}


def _key(op: dict, op_type: str, outs: list, same: dict, tensors: dict, held: set, opaque: set, apart: Any):
    """The op's equivalence key, its inputs read through `same`, or None when the op is not a candidate. `held`: the
    tensors no merge renames; `apart`: what sets this op apart beyond the graph's record."""
    ins = [same.get(t, t) for t in op.get("input_tensor_ids") or []]
    if (not outs or (not ins and op_type not in _CREATORS) or any(o in held for o in outs)
            or any(t in opaque for t in ins + outs)):
        return None
    meta = [((tensors.get(o) or {}).get("dtype"), (tensors.get(o) or {}).get("device")) for o in outs]
    return json.dumps([op_type, ins, _canon(_aliased(op.get("attributes", {}), same)), meta, apart], sort_keys=True,
                      separators=(",", ":"))


def plan_cse(dag: dict, distinct: Optional[Callable[[str], Any]] = None) -> dict | None:
    """Compute the redundancy plan of `dag`, or None when nothing merges.

    `distinct(uid)`: a JSON value that sets an op apart from its twins of
    another value (its interceptor, its place in the precision contract).

    Returns:
      merges       list of {"keep": uid, "drop": uid, "alias": [[from, to], ...]}
                   in execution order; `drop` recomputes what `keep`
                   already produced, and each of drop's output tids
                   aliases the positionally-matching output of keep.
      n_ops        number of ops the plan removes (== len(merges))
      barriers     count of mutation barriers that reset the table
                   (recorded so the census explains its own yield)
    The dag's ops and execution_order are NOT rewritten here.
    """
    ops: dict = dag.get("ops", {})
    tensors: dict = dag.get("tensors", {})
    order = [u for u in dag.get("execution_order", []) if u in ops]
    held = set(dag.get("output_tensor_ids") or []) | written_storage(ops, order)

    opaque = outside_the_model(ops)

    # an op whose output gives a length is the only one that binds it: it always runs
    makers = {src.op_uid for src in output_symbols(dag).values()}

    available: dict[str, str] = {}     # equivalence key -> keeping uid
    alias: dict[str, str] = {}         # a dropped op's output -> its kept twin
    # the names an op is KEYED by: the aliases, plus constants of the same bytes and views of one value (never dropped)
    same: dict[str, str] = {**_identical_constants(tensors)}
    merges: list[dict] = []
    views: dict[str, dict] = {}        # a view keyed as its twin -> the merge it becomes once nothing else reads it
    n_barriers = 0

    for uid in order:
        op = ops[uid]
        op_type = str(op.get("op_type", ""))

        if mutates(op_type):
            # FULL BARRIER: this op may have rewritten storage behind
            # tids whose ids did not change. Everything computed before
            # it is no longer known to be reproducible.
            available.clear()
            same = dict(alias)         # constants and views of one value: no longer known equal
            n_barriers += 1
            continue

        if (op_type in NONDETERMINISTIC or not op_type.startswith("aten::") or uid in makers
                or any(held_type in op_type for held_type in _HELD_BY_A_CACHE)):
            continue
        outs = list(op.get("output_tensor_ids") or [])
        key = _key(op, op_type, outs, same, tensors, held, opaque, distinct(uid) if distinct else None)
        keep = None if key is None else available.setdefault(key, uid)
        if keep is None or keep == uid:
            continue

        keep_outs = list(ops[keep].get("output_tensor_ids") or [])
        if len(keep_outs) != len(outs):
            # Same key, different arity: refuse rather than guess.
            continue
        same.update(zip(outs, keep_outs))
        merge = {"keep": keep, "drop": uid, "alias": [[o, k] for o, k in zip(outs, keep_outs)]}
        if op_type in VIEW_CLASS:
            views[uid] = merge         # keyed as its twin, still run while a kept op reads it
            continue
        merges.append(merge)
        alias.update(zip(outs, keep_outs))

    if not merges:
        return None
    merges = _with_their_views(ops, order, merges, views)
    return {"pass": PASS_NAME, "merges": merges, "n_ops": len(merges), "barriers": n_barriers}
