#!/usr/bin/env python3
"""The DERIVED census (the owner's ruling, 2026-09-29 01:37): the autotune keys a model's runs form,
computed from its graphs and the hardware profile - never by executing it.

    python tools/derived_census.py compare --model M --hardware PROFILE --rung MB --mode triton \\
        --walked <census logs dir>

For each component the tool reads, and computes nothing a run would compute differently:
  * the PLAN the runtime would receive - `neurobrix run --explain-plan --json` under the census door
    (no card visible, NBX_CENSUS=1) at the rung's budget: the engine's own planning path;
  * the SYMBOLS at the request - bound with the runtime's `SymbolResolver`; an autoregressive
    prefill's length is the prompt's token count through the container's own tokenizer;
  * the RUNTIME DTYPES - `runtime_widths.runtime_dtypes` of the Triton branch (the engine the keys are
    derived for) under the plan-time contract;
  * the KEYS - `kernels.launch_keys`, the functions the wrappers themselves decide with.

`compare` sets the derived (op, key) pairs against a walked census's `.ops` pairs for the same
model, mode and rung: reproduced / missed / extra. This is the acceptance test's unit.

Stage: the matmul family and the attention math route on an autoregressive LM's prefill. Every
op kind or phase not yet derived is COUNTED and named, never skipped in silence.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

# The engine's own answer (NEUROBRIX_CACHE, then the configured home, then the default) - the
# catalogue the run reads is the catalogue the derivation reads (the Mac's NAS catalogue, 03:52).
from neurobrix.core.paths import cache_dir as _cache_dir  # noqa: E402
from one_name import cli_name  # noqa: E402  (the one name a command line passes; tools/one_name.py)

CACHE = _cache_dir(create=False)   # read, never created: a reader of the catalogue makes no directory
MODE_FLAGS = {"triton": "--triton", "triton-sequential": "--triton-sequential"}


def shadow_env(src, rung=None) -> dict:
    """The environment a plan is explained in AT THE PROFILE, never at the room: the census shadow (no
    device visible, `NBX_CENSUS` / `NBX_CENSUS_DEVICES`), the engine tree `src` on PYTHONPATH, one BLAS
    thread, and the rung's budget when one is named. ONE definition: the derivation (`plan_record`) and
    the plan listing (tools/plan_listing.py) explain the same way - a plan explained beside a free
    card reads the room and a 32 GB profile planned as a 16 GB one (2026-10-14 11:1x)."""
    env = dict(os.environ)
    pp = os.environ.get("PYTHONPATH")
    env.update({"CUDA_VISIBLE_DEVICES": "", "NBX_CENSUS": "1", "NBX_CENSUS_DEVICES": "1",
                "PYTHONPATH": f"{src}{os.pathsep}{pp}" if pp else str(src),
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    if rung is not None:
        env["NBX_PRISM_BUDGET_MB"] = str(int(rung))
    return env


def plan_record(model: str, request: list, mode: str, hardware: str, rung: int) -> dict:
    """The plan the runtime would receive, from the engine's own `--explain-plan --json`."""
    env = shadow_env(REPO / "src", rung)
    r = subprocess.run([sys.executable, "-m", "neurobrix", "run", "--model", cli_name(model), *request,
                        MODE_FLAGS[mode], "--hardware", hardware, "--explain-plan", "--json"],
                       env=env, capture_output=True, text=True, timeout=600, cwd=str(REPO))
    if r.returncode != 0:
        if NO_PLAN_FITS in r.stderr:
            # Prism's one refusal (`PrismSolver._fail_error`): the exact ladder is exhausted for this mode on this
            # class - a fact of the catalogue, not a defect of the derivation; the model forms no key here
            raise PlanRefused(f"{model}: {NO_PLAN_FITS} ({mode}, {hardware}, rung {rung})")
        raise SystemExit(f"{model}: the plan could not be read (rc {r.returncode}): {r.stderr[-800:]}")
    return json.loads(r.stdout)


#: The opening words of Prism's single capacity refusal (`PrismSolver._fail_error`), the one place the engine says no
#: plan of it fits the memory (what binds against what is free, and the path that runs it, follow).
NO_PLAN_FITS = "No plan fits"


class PlanRefused(SystemExit):
    """The plan is Prism's bottom-of-ladder refusal: no key, by the engine's own verdict."""


def container_tokenizer(model: str):
    """The container's tokenizer module, where the executor loads it from (`core/runtime/prompt_length`)."""
    from neurobrix.core.runtime.prompt_length import container_tokenizer as _ct
    try:
        return _ct(CACHE / model)
    except FileNotFoundError as e:
        raise SystemExit(str(e))


def prompt_tokens(model: str, prompt: str) -> int:
    """The prefill length: the prompt through the container's own tokenizer by the autoregressive flow's own rule -
    the engine's one function (`core/runtime/prompt_length.prompt_tokens`), which the plan reads too."""
    from neurobrix.core.runtime.prompt_length import prompt_tokens as _pt
    return _pt(CACHE / model, prompt)


def derive_component(model: str, comp: str, cdtype: str, mode: str, symbols: dict,
                     has_native_bf16: bool, sdpa_budget_bytes: int, sdpa_min_rows: int,
                     sdpa_max_chunks: int, unhandled: collections.Counter, tiling=None,
                     tiled_tf=None, decode_kv=None, pins=frozenset(), out_dtypes=None):
    """[(op uid, kernel qual, key tuple)] for one component at one symbol binding (`out_dtypes`, when given, filled
    with every tensor's runtime dtype at that binding). `tiling` is
    the plan's `TilingView` for the component (its op-level tiling, empty when it has none).
    `pins`: ops a sliced pass runs at the accumulator's width (`sliced_bindings`), launched as a
    contract island - their own operands only, the widths downstream unchanged.

    A component holding a VALUE-DERIVED axis (`value_axes`) is derived at every key class of
    that axis over its envelope at this binding: the ops outside the axis's cone once, the
    cone's ops at each extent `census.bisect_extent` asks for - never at the build's value
    alone, which is one draw of the values the run computes."""
    from neurobrix.kernels import census as _census
    g = sequence_graph(model, comp, cdtype, mode)
    args = (model, comp, cdtype, mode, symbols, has_native_bf16, sdpa_budget_bytes, sdpa_min_rows,
            sdpa_max_chunks, unhandled, tiling, tiled_tf, decode_kv, frozenset(pins))
    if decode_kv is not None and decode_kv.get("continued"):
        # a session chunk's attention over the cache: only the attention calls change with the cache's length (every
        # other op of the chunk is the prefill's at the chunk's rows, keyed by the prompt-length site)
        return _derive_at(*args, only=_sdpa_uids(g), out_dtypes=out_dtypes)
    axes = value_axes(model, comp, cdtype, mode)
    if not axes:
        return _derive_at(*args, out_dtypes=out_dtypes)
    groups = []
    try:
        shape0 = _shape_fn(g, comp, symbols, {}, {})
        for grp in axes:
            bounded = []
            for ax in grp:
                lo, hi = ax.extent_range(g, shape0)
                bounded.append((ax, lo, hi))
            groups.append(bounded)
    except (ValueDerivedAxisRefused, AnnotationContradiction) as e:
        # an axis with no derivable envelope: the component is derived at the build's extents
        # and the model refused by name (a partial table would certify a partial model)
        unhandled[f"{comp}: value-derived axis not classed - {e}"] += 1
        return _derive_at(*args, out_dtypes=out_dtypes)
    cone_ops = set().union(*(ax.cone_ops for grp in axes for ax in grp))
    out = set(_derive_at(*args, skip=cone_ops, out_dtypes=out_dtypes))
    for bounded in groups:
        ops_ = set().union(*(ax.cone_ops for ax, _l, _h in bounded))
        found = set()

        def nest(i, vals, bounded=bounded, ops_=ops_, found=found):
            if i == len(bounded):
                got = set(_derive_at(*args, only=ops_, axis_values=vals, axes=[a for a, _l, _h in bounded]))
                found.update(got)
                return got
            ax, lo, hi = bounded[i]
            seen, here = {}, set()

            def at(n):
                if n not in seen:
                    got = nest(i + 1, {**vals, ax.uid: n})     # every class of the inner axes at n
                    here.update(got)
                    seen[n] = frozenset((q_, k) for _u, q_, k in got)
                return seen[n]
            _census.bisect_extent(lo, hi, at)
            if i == 0:
                print(f"[derived] value axis {model}/{comp} {ax.uid} ({ax.kind}) {lo}..{hi}: "
                      f"{len(set(seen.values()))} key class(es) in {len(seen)} derivation(s)", flush=True)
            return here
        nest(0, {})
        out |= found
    return sorted(out, key=lambda t: (t[0] or "", t[1], repr(t[2])))


def _fixed_tensors(g: dict) -> set:
    """Tensors computed from parameters and constants alone: they cannot depend on the request,
    so their shape is the built one, whatever their annotation says (Flex's transposed
    context-embedder weight annotates T5's 4096 width with the image-token symbol - 4096 at the
    build)."""
    key = id(g)
    hit = _FIXED.get(key)
    if hit is not None and hit[0] is g:
        return hit[1]
    T, ops = g["tensors"], g["ops"]
    fixed = set(t for t, m in T.items() if m.get("is_parameter") or m.get("constant")
                or t.startswith(("param::", "buffer::")))
    for uid_ in g["execution_order"]:
        o_ = ops[uid_]
        ins_ = o_.get("input_tensor_ids") or []
        # An op whose ARGUMENTS carry a symbol shapes its output by the request even when every
        # tensor it reads is a parameter: MiniCPM-o's resampler repeats its learned query by the
        # image-slice count (`repeat(1, s0, 1)` then `view(64 * s0, 4096)`), and the derivation
        # keyed its addmm at the build's three slices (192 rows) for a one-slice request (64 rows)
        # - the Mac's miss, 2026-10-14. Such an output is free; its dims resolve at the binding.
        if ins_ and all(t in fixed for t in ins_) and not _args_carry_a_symbol(o_):
            fixed.update(o_.get("output_tensor_ids") or [])
    _FIXED[key] = (g, fixed)
    return fixed


def _args_carry_a_symbol(op: dict) -> bool:
    """True when any argument of the op (its attributes' args or kwargs, at any depth) is a symbol
    or a symbolic expression of the shared vocabulary (core/runtime/symexpr)."""
    from neurobrix.core.runtime.symexpr import is_symbolic

    def walk(node) -> bool:
        if is_symbolic(node):
            return True
        if isinstance(node, dict):
            if node.get("type") == "tensor":
                return False
            return any(walk(v) for v in node.values())
        if isinstance(node, (list, tuple)):
            return any(walk(v) for v in node)
        return False
    at = op.get("attributes") or {}
    return walk(at.get("args")) or walk(at.get("kwargs"))


_FIXED = {}


def _shape_fn(g: dict, comp: str, symbols: dict, carried: dict, axis_values: dict):
    """The `shape(tid)` every key reads at one binding: a parameter's stored shape, a symbolic
    dim resolved by the runtime's `SymbolResolver`, a literal as built - and a dim a
    value-derived axis carries (`carried` {tid: {dim: (axis uid, fn)}}) at fn(the axis's extent)
    when `axis_values` names that axis."""
    from neurobrix.triton.symbols import SymbolResolver
    res = SymbolResolver(g.get("symbolic_context") or {})
    for sid, v in symbols.items():
        res._bind(sid, int(v))
    T = g["tensors"]
    fixed = _fixed_tensors(g)

    def shape(tid):
        ss = T[tid].get("symbolic_shape")
        if tid in fixed:
            # A parameter is its stored shape - no request moves it (an annotation on it that
            # names a symbol is a collision: real-esrgan's [64, 192, 3, 3] weight read H + W).
            return list(T[tid]["shape"])
        if isinstance(ss, dict) and ss.get("dims"):
            conc = ss.get("concrete") or T[tid].get("shape") or []
            for i, d in enumerate(ss["dims"]):
                # An expression whose own recorded build value is not the tensor's extent at the
                # build contradicts itself (a symbol on a broadcast dim, a product chain that
                # multiplied a dim into itself): nothing correct can be derived from it.
                if isinstance(d, dict) and "trace" in d and i < len(conc) and d["trace"] != conc[i]:
                    raise AnnotationContradiction(f"{comp}: {tid} dim {i} ({d.get('type')}) records "
                                                  f"build {d['trace']} for an extent of {conc[i]}")
            out = [res.resolve(d) for d in ss["dims"]]
            if min(out, default=0) < 0:
                # a binding outside the request range the graph's own algebra admits: a key
                # derived from it names a launch that can never happen (chatterbox's vocoder
                # at 1..3 speech tokens, M = -1920) - refused, never recorded
                raise NegativeExtent(f"{comp}: {tid} resolves to {out} at {dict(symbols)}")
        else:
            out = list(T[tid]["shape"])
        for dim, (ax, fn) in (carried.get(tid) or {}).items():
            if ax in axis_values:
                out[dim] = fn(axis_values[ax])
        return out
    return shape


_NORM_KINDS = ("aten::native_layer_norm", "aten::layer_norm", "custom::rms_norm", "aten::rms_norm",
               "aten::native_group_norm", "aten::group_norm")


def _tensor_arg(args, i):
    """The tensor id at argument position `i`, or None when that argument is absent or no tensor."""
    a = args[i] if len(args) > i else None
    return a.get("tensor_id") if isinstance(a, dict) and a.get("type") == "tensor" else None


def _prod(xs) -> int:
    out = 1
    for e in xs:
        out *= int(e)
    return out


def _chain_band_rows(ops, chain, shape) -> list:
    """The rows each band of a band-streamed residual chain hands its rms_norm (`kernels/ops/residual_chain.py`): the
    band's input height (`tiling_sizes.residual_chain_bands`, the loop's own geometry) through the chain's convs in
    graph order, each with its own kernel, stride, padding and dilation as the graph holds them, times the batch and
    the width they leave."""
    from nbxtensor.ops.tiling_sizes import residual_chain_bands
    _, tf, halo, uids = chain
    convs = [u for u in uids if (ops.get(u) or {}).get("op_type") == "aten::convolution"]
    if not convs:
        return []
    x_s = shape(ops[convs[0]]["input_tensor_ids"][0])
    rows = set()
    for b in residual_chain_bands(x_s[2], tf, halo):
        h, w = b[3] - b[2], x_s[3]
        for u in convs:
            at = ops[u].get("attributes") or {}
            k = shape(ops[u]["input_tensor_ids"][1])
            st, pd, dl = at.get("stride", [1, 1]), at.get("padding", [0, 0]), at.get("dilation", [1, 1])
            h = (h + 2 * pd[0] - dl[0] * (k[2] - 1) - 1) // st[0] + 1
            w = (w + 2 * pd[1] - dl[1] * (k[3] - 1) - 1) // st[1] + 1
        rows.add(int(x_s[0]) * h * w)
    return sorted(rows)


def _triton_fp64() -> bool:
    """The Triton branch's fp64 on the hardware profile this census bound
    (the compute settings' `hardware_profile`; refused when none is bound)."""
    from nbxtensor.dtype import compute
    from neurobrix.triton.dtype import profile_triton_stores_fp64
    return profile_triton_stores_fp64(compute().hardware_profile)


#: the width pass's results per derivation process: {pass key: [(the signatures it read, its widths, its casts)]}
_WIDTHS: dict = {}


def _widths_at(key, shape, compute, g=None):
    """`compute(shape_of, casts)` - the width pass at this binding - or the result of an earlier binding that read
    the same facts of every tensor it asked about (`runtime_widths.binding_signature`): the pass reads a binding
    ONLY through `shape_of`, so equal answers give equal widths, exactly. The pass was 76 % of a Qwen3-Coder
    derivation job (py-spy, 2026-10-23), recomputed at each of ~1 200 prompt lengths of one bisection, where it
    reads M <= 4 and an empty extent and nothing more. Returns copies: callers own what they get."""
    from neurobrix.triton.prism.runtime_widths import binding_signature
    # The pass's results belong to ONE graph: a key names the component, not its graph, and two graphs under one
    # name (a test's synthetic graphs, a container derived again after a change) must never share widths - the entry
    # holds its graph and is served only to that very object (as _FIXED does; the reference keeps its id unreused).
    for eg, asked, rt, casts in _WIDTHS.get(key, ()):
        if eg is g and all(binding_signature(shape(t)) == sig for t, sig in asked):
            return dict(rt), {u: list(v) for u, v in casts.items()}
    asked = {}

    def recorded(tid):
        sh = shape(tid)
        asked.setdefault(tid, binding_signature(sh))
        return sh

    casts = {}
    rt = compute(recorded, casts)
    _WIDTHS.setdefault(key, []).append((g, list(asked.items()), dict(rt), {u: list(v) for u, v in casts.items()}))
    return rt, casts


def _tiling_key(tiling):
    return None if tiling is None else (tuple(sorted(tiling.fusion_convs.items())), frozenset(tiling.tiled_ops))


def _reads_key(reads: dict):
    return tuple(sorted((u, tuple(sorted((t, str(d)) for t, d in m.items()))) for u, m in reads.items()))


def built_island_uids(ops: dict, graph_dtype, cdtype) -> frozenset:
    """The ops `TritonDtypeEngine.wrap_op` wraps fp32 for the BUILD's own fp32 island (core/dtype/built_island,
    2026-10-25) - in wrap_op's order: under a half compute dtype, an op that is no self-managed wrapper, in the
    AMP_FP16 class, whose built floating inputs and output are all float32 inside a half graph. The wrap is the one a
    contract island gets (`_wrap_fp32`: every float operand cast to fp32, `_NBX_COMPUTE_DTYPE` fp32 for the call), so
    the launcher forms the same keys for both - the key derivation reads them through one set. Allegro-TI2V's
    conditioning conv and CogVideoX's (aten.convolution, built fp32 in a float16 graph) were keyed half here while
    the launcher formed depthwise_conv2d_kernel fp32 (chain52, 2026-10-25 08:25; the Apple class alike)."""
    if cdtype not in ("float16", "bfloat16"):
        return frozenset()
    from neurobrix.core.dtype.built_island import is_built_fp32_island
    from neurobrix.triton import dtype as _tdt
    out = set()
    for uid, op in ops.items():
        name = op.get("op_type", "").split("::")[-1].split(".")[0]
        if name in _tdt._SELF_MANAGED_OPS or name not in _tdt.AMP_FP16_OPS:
            continue
        if is_built_fp32_island(op, graph_dtype):
            out.add(uid)
    return frozenset(out)


#: {(graph id, compute dtype): (the graph, its built fp32 island)} - served only to that very graph object
_BUILT: dict = {}
#: {graph id: (the graph, its attention op uids)}
_SDPA_UIDS: dict = {}


def _sdpa_uids(g: dict) -> frozenset:
    if _SDPA_UIDS.get(id(g), (None,))[0] is not g:
        _SDPA_UIDS[id(g)] = (g, frozenset(u for u, o in g["ops"].items() if o.get("op_type") in _SDPA_KINDS))
    return _SDPA_UIDS[id(g)][1]


def _derive_at(model, comp, cdtype, mode, symbols, has_native_bf16, sdpa_budget_bytes, sdpa_min_rows,
               sdpa_max_chunks, unhandled, tiling=None, tiled_tf=None, decode_kv=None, pins=frozenset(),
               skip=(), only=None, axis_values=None, axes=(), out_dtypes=None):
    """`derive_component`'s body at one binding - and, when `axis_values` names value-derived
    axes, at those extents (`only`: the ops to derive, `skip`: the ops not to)."""
    from neurobrix.triton.prism import runtime_widths as RW
    from nbxtensor.ops import launch_keys as LK
    from nbxtensor import DType
    g = sequence_graph(model, comp, cdtype, mode)
    ops = g["ops"]
    carried = {}
    for ax in axes:
        for tid, dims in ax.carry.items():
            for d, fn in dims.items():
                carried.setdefault(tid, {})[d] = (ax.uid, fn)
    shape = _shape_fn(g, comp, symbols, carried, axis_values or {})

    contract = _contract(model, comp, cdtype)
    engine = "triton" if mode == "triton" else "triton_sequential"
    try:
        # The census is bound to its target's profile (the active one): its alignment is that profile's.
        from nbxtensor import tuning
        from nbxtensor.dtype.operands import attention_operand_alignment
        reads = _cache_reads(ops, decode_kv)
        align, fp64 = attention_operand_alignment(tuning.hardware_file()), _triton_fp64()
        rt, op_casts = _widths_at(
            (model, comp, str(cdtype), engine, bool(has_native_bf16), str(align), bool(fp64), _tiling_key(tiling),
             _reads_key(reads)), shape,
            lambda shape_of, casts: RW.runtime_dtypes(
                g, cdtype, engine, has_native_bf16=has_native_bf16, attention_operands=align, contract=contract,
                stores_fp64=fp64, tiling=tiling, shape_of=shape_of, casts=casts, operand_reads=reads), g)
    except AnnotationContradiction as e:
        # The width pass reads the shapes too (the matmul store rule reads M): a component whose
        # annotation contradicts itself is not derivable as a whole - named, never guessed.
        unhandled[f"component not derivable, annotation contradicts its build - {e}"] += 1
        return []
    if out_dtypes is not None:
        out_dtypes.update(rt)          # every tensor's runtime dtype at this binding: what a flow reads after it
    # A sliced pass's pins (`GraphExecutor.pin_fp32_ops`) are islands on their own launches only: the
    # stitch stores the contraction's sum back in the op's unpinned dtype, so the widths pass above
    # (every reader of the sum) runs on the component's contract as it is.
    # Pinned only where the partial comes half, as the stitch pins (narrower than its accumulator).
    pins = frozenset(u for u in pins if any(rt.get(t) in ("float16", "bfloat16")
                                           for t in ops[u].get("output_tensor_ids") or ()))
    if pins:
        import dataclasses as _dc
        contract = _dc.replace(contract, fp32_op_uids=frozenset(contract.fp32_op_uids) | pins,
                               narrow_op_uids=frozenset(contract.narrow_op_uids) - pins)
    # The build's own fp32 islands: the same wrap as a contract island, read by the key derivation through the same
    # set (the width pass above already states their widths and casts by the engines' rule; it is not re-run).
    # one answer per graph and compute dtype (the graph's ops are its own): read again at every binding it was a third of
    # a session continuation's derivation (DeepSeek-Coder-V2-Lite, 2026-11-08)
    _tk = (id(g), str(cdtype))
    if _BUILT.get(_tk, (None,))[0] is not g:
        _BUILT[_tk] = (g, built_island_uids(ops, g.get("torch_dtype"), str(cdtype)))
    built_islands = _BUILT[_tk][1]
    if built_islands:
        import dataclasses as _dc
        contract = _dc.replace(contract, fp32_op_uids=frozenset(contract.fp32_op_uids) | built_islands,
                               narrow_op_uids=frozenset(contract.narrow_op_uids) - built_islands)
    def dt0(tid):
        # a runtime dtype name as DType spells it: `bool` is `bool_` (a Python keyword) - read once a keyed op could
        # take a mask (a sum of a bool mask: chatterbox, 2026-10-23); any other name not a DType is refused by name
        n = rt[tid]
        if n in DType.__members__:
            return DType[n]
        if n + "_" in DType.__members__:
            return DType[n + "_"]
        raise KeyError(f"runtime dtype {n!r} of {tid} is no DType")
    from nbxtensor.ops import tiling_sizes as _TS
    conv_band_bytes = _TS.conv2d_band_bytes()
    out = []
    half = cdtype in ("float16", "bfloat16")
    for uid in g["execution_order"]:
        if uid in skip or (only is not None and uid not in only):
            continue
        o = ops[uid]
        kind = o["op_type"]
        ins = [t for t in o["input_tensor_ids"]]
        # A contract island (half compute): `TritonDtypeEngine._wrap_fp32` casts every float
        # operand to fp32 before the wrapper - weights included - whatever the op's class.
        dt = (lambda tid: DType.float32 if dt0(tid).name in ("float16", "bfloat16") else dt0(tid)) \
            if (half and uid in contract.fp32_op_uids) else dt0
        tf_u = (tiled_tf or {}).get(uid)
        if isinstance(tf_u, tuple) and tf_u[0] == "chain" and kind in ("custom::rms_norm", "aten::rms_norm"):
            tf_u = ("chain_rows", _chain_band_rows(ops, tf_u, shape))
        if op_casts.get(uid):
            # an op the dtype engine wraps (an AMP fp32 op: a norm, a softmax...): its half operands cast to fp32 before
            # the wrapper (and the triton-sequential one leaves custom::rms_norm alone) - the operands as the KERNEL
            # receives them, `runtime_widths`' own casts, the rule the engine runs. Read for the norms only, a softmax
            # was keyed at its stored bf16 where the run hands it fp32 (canary-qwen-2.5b on Apple, 2026-10-23)
            _c = dict(op_casts.get(uid, ()))
            dt = (lambda tid, _c=_c, _d=dt: DType[_c[tid]] if tid in _c else _d(tid))
        try:
            launches = _op_launches(kind, uid, o, ins, shape, dt, LK, contract, cdtype, has_native_bf16,
                                    sdpa_budget_bytes, sdpa_min_rows, sdpa_max_chunks, conv_band_bytes,
                                    unhandled, tf_u, decode_kv, loaded_dt=dt0)
        except AnnotationContradiction as e:
            unhandled[f"annotation contradicts its build - {str(e).split(' dim ')[0]}"] += 1
            continue
        except LK.ConvRowOverBand as e:
            unhandled[f"conv row over the band budget - {e}"] += 1
            continue
        if launches is None:
            continue
        if not launches:
            # A kernel-bearing op placed with no key (its launcher key function returned none): the proof
            # that lets a model forming no key replace its rows by none (`census_table.replace_model`).
            unhandled[f"{KEYLESS}{kind}"] += 1
        for q_, key in launches:
            out.append((uid, q_, key))
    out += _elementwise_rows(g, ops, shape, skip, only, LK)
    out += _widening_check_rows(g, ops, shape, dt, skip, only, LK)
    return out


def _widening_check_rows(g, ops, shape, dt, skip, only, LK) -> list:
    """The magnitude check an integer tensor divided by a float runs on a backend with no fp64
    (`wrappers._int_division_widening_dtype`: amax of |x| in fp32 over the whole tensor, one row): keyed at each such
    division (`aten::floor_divide`, `aten::div` with a floor or trunc rounding mode), for its integer operand(s)."""
    if _triton_fp64():
        return []
    from nbxtensor.dtype import kind as dtype_kind
    rows = []
    for uid in g["execution_order"]:
        if uid in skip or (only is not None and uid not in only):
            continue
        o = ops[uid]
        kind = o["op_type"]
        a_ = (o.get("attributes") or {})
        mode = (a_.get("kwargs") or {}).get("rounding_mode")
        mode = mode.get("value") if isinstance(mode, dict) else mode
        if not (kind == "aten::floor_divide" or (kind == "aten::div" and mode in ("floor", "trunc"))):
            continue
        ins = list(o.get("input_tensor_ids") or ())
        ints = [t for t in ins if dtype_kind(dt(t)) != "float"]
        if not ints or len(ints) == len(ins):            # all integer: divided in the integers, no widening
            continue
        for t in ints:
            n = _prod(shape(t))
            if n > 0:
                rows += [(uid, q_, key) for q_, key in LK.row_reduce_launches("amax", 1, n, LK.F32)]
    return rows


def _elementwise_rows(g, ops, shape, skip, only, LK) -> list:
    """The element-wise classes this binding can launch (`launch_keys.elementwise_classes`): every class up to the
    most elements one tensor of the derived ops holds - read on each op's inputs and outputs (activations, weights,
    the values a flow reads after it), attributed to the op holding it."""
    largest, at = 0, None
    for uid in g["execution_order"]:
        if uid in skip or (only is not None and uid not in only):
            continue
        o = ops[uid]
        for tid in list(o.get("input_tensor_ids") or ()) + list(o.get("output_tensor_ids") or ()):
            try:
                n = _prod(shape(tid))
            except (AnnotationContradiction, NegativeExtent):   # refused by name where its op is keyed; sizes none
                continue
            if n > largest:
                largest, at = n, uid
    return [(at, q_, key) for q_, key in LK.elementwise_classes(largest)] if at is not None else []


def _cache_reads(ops: dict, decode_kv) -> dict:
    """{SDPA uid: {its key and value tensors: the KV cache's dtype}} at a decode step: the KV interceptor
    (triton/kv_cache.py `intercept`) hands each self-attention the cache's keys and values, in the cache's dtype -
    the width pass then aligns the attention's operands as the wrapper does (`launch_keys.sdpa_operand_dtypes`) and
    its output, and every op downstream, takes the dtype the run gives it (whisper-large's out-projection reads fp16 at
    decode, fp32 at the prefill: the walk, 2026-10-22). A prefill through the interceptor that names the cache's dtype
    (`intercept`, `_is_prefill`: Q, K and V aligned to the cache's dtype before the attention) reads all three in it; a
    session chunk over whole pages, a prefill naming no dtype, or no decode, reads what the graph wrote."""
    if decode_kv is None or "dtype" not in decode_kv or decode_kv.get("continued"):
        return {}
    kvd = getattr(decode_kv["dtype"], "name", str(decode_kv["dtype"]).replace("torch.", ""))
    first = 0 if decode_kv.get("prefill") else 1
    out = {}
    for uid, o in ops.items():
        if o.get("op_type") not in _SDPA_KINDS or ("uids" in decode_kv and uid not in decode_kv["uids"]):
            continue
        ins = o.get("input_tensor_ids") or []
        if len(ins) >= 3:
            out[uid] = {t: kvd for t in ins[first:3]}
    return out


KEYLESS = "KEYLESS "   # an `unhandled` item that is a placement, not a defect: an op placed with no key


def unplaced(unhandled: collections.Counter) -> collections.Counter:
    """What the derivation could NOT place: `unhandled` without its placements (KEYLESS) and its notes
    (NOTE, an annotation defect named, the key the op's own contract's)."""
    return collections.Counter({w: n for w, n in unhandled.items() if not w.startswith(("NOTE ", KEYLESS))})


def _mask_numel(o: dict, shape):
    """The element count of an SDPA op's attn_mask argument (positional 3 or the kwarg), None
    when it has none - what `_try_decode_vec` tests."""
    a_ = (o.get("attributes") or {})
    args = a_.get("args") or []
    m = args[3] if len(args) > 3 else (a_.get("kwargs") or {}).get("attn_mask")
    if not isinstance(m, dict) or m.get("type") != "tensor":
        return None
    n = 1
    for d in shape(m["tensor_id"]):
        n *= d
    return n


def _contraction(k_act: int, k_weight: int, ins, o, uid, unhandled) -> int:
    """A matmul's contraction length: the activation's last dim must equal the weight's first -
    the op cannot run otherwise. When the two annotations disagree at the request, the weight's
    (a parameter's stored extent, never moved by a request) is the op's contract, and the
    activation's annotation collided with a build value (mochi's 3072 features annotated as a
    spatial expression that gives 3168): derived from the contract, the collision named."""
    if k_act == k_weight:
        return k_act
    unhandled[f"NOTE matmul contraction from the weight ({k_weight}), the activation's annotation "
              f"says {k_act} - an extent collision in the container"] += 1
    return k_weight


_RUNTIME_GRAPHS = {}
_SEQUENCE_GRAPHS = {}
_RAW_GRAPHS = {}
_CONTRACTS = {}


def _contract(model: str, comp: str, cdtype: str):
    """The component's plan-time precision contract, computed once per (model, component, compute
    dtype): it reads the calibration record and the runtime graph (the graph the record is signed on, before the
    sequence's rewrites: `sequence_graph`), never the request's extents, and an extent probe recomputed it over the
    whole graph each time (openaudio's LM, hundreds of probes per extent). The widths that DO read the request (the
    matmul store rule's M) stay per probe."""
    from neurobrix.triton.prism import runtime_widths as RW
    key = (model, comp, str(cdtype))
    if key not in _CONTRACTS:
        _CONTRACTS[key] = RW.plan_time_contract(CACHE / model, component_file(comp)[0], runtime_graph(model, comp),
                                                cdtype)
    return _CONTRACTS[key]


#: A component's chunk graphs (its temporal stream, `triton/prism/temporal_stream.py`) are derived as variants of it:
#: "<component>#stream_first" reads components/<component>/stream_first.json.
VARIANT = "#"


def component_file(comp: str):
    """(the component's directory name, the graph file this name reads)."""
    base, _, variant = comp.partition(VARIANT)
    return base, (f"{variant}.json" if variant else "graph.json")


def raw_graph(model: str, comp: str) -> dict:
    """The component's graph.json as stored, parsed ONCE per derivation process and shared READ-ONLY by
    every probe. Each extent probe re-read and re-parsed it: openaudio's LM graph is 189 MB and its
    decode extents ask hundreds of derivations each, so one model's table ran past an hour (2026-10-04,
    the tts table timed out at 3 600 s after two models) - the red line: a census takes minutes per model.
    Callers never mutate it; `runtime_graph` keeps its own parse, which its load-time passes rewrite."""
    key = (model, comp)
    if key not in _RAW_GRAPHS:
        base, fname = component_file(comp)
        _RAW_GRAPHS[key] = json.loads((CACHE / model / "components" / base / fname).read_text())
    return _RAW_GRAPHS[key]


def runtime_graph(model: str, comp: str) -> dict:
    """The component's graph as the executor RUNS it - its own load-time passes, in its order
    (GraphExecutor.__init__): the SDPA scaling normalised, the K/V layout marked, the MoE experts
    fused then the gated delta rule (`run_moe_and_gdr_fusion`, every mode; the MoE declared for a MoE LM packaged
    under another family, `set_moe_config`). The calibration record is signed on this graph (DeepSeek-Coder's record
    matches it and not the raw one), and a fused expert launches no autotuned matmul."""
    key = (model, comp)
    if key not in _RUNTIME_GRAPHS:
        from neurobrix.core.runtime.graph_executor import GraphExecutor
        from neurobrix.core.runtime.graph.moe_choice_routing import run_moe_and_gdr_fusion
        from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe, unfused_routers
        from neurobrix.triton.neurotax import moe_tokens
        base, fname = component_file(comp)
        g = json.loads((CACHE / model / "components" / base / fname).read_text())
        stub = _Stub(_dag=g, _SDPA_LAYOUT_PASSTHROUGH=GraphExecutor._SDPA_LAYOUT_PASSTHROUGH,
                     _SDPA_OP_TYPES=GraphExecutor._SDPA_OP_TYPES)
        GraphExecutor._normalize_sdpa_scaling(stub)
        GraphExecutor._mark_sdpa_k_layout(stub)
        manifest = json.loads((CACHE / model / "manifest.json").read_text())
        g = run_moe_and_gdr_fusion(stub._dag, manifest.get("family"), True, moe_tokens())
        if comp == declared_moe_lm(model) and unfused_routers(g):
            # the flow's `set_moe_config` on its LM (lm_config.num_experts > 1): the declared pass
            # over every router still unfused, with the registry's norm_topk_prob - as it runs
            dp = CACHE / model / "runtime" / "defaults.json"
            lmc = (json.loads(dp.read_text()) if dp.exists() else {}).get("lm_config") or {}
            if lmc.get("norm_topk_prob") is None:
                raise SystemExit(f"{model}: lm_config declares a MoE without norm_topk_prob - "
                                 "the flows refuse it, so the derivation does")
            g = detect_and_fuse_moe(g, manifest.get("family"),
                                    norm_topk_prob=bool(lmc["norm_topk_prob"]), declared=True,
                                    tokens=moe_tokens())
        _RUNTIME_GRAPHS[key] = g
    return _RUNTIME_GRAPHS[key]


def sequence_graph(model: str, comp: str, cdtype: str, mode: str) -> dict:
    """The component's graph as the mode's SEQUENCE launches it. `triton` compiles the runtime graph through its
    graph-pure rewrites before any launch (`TritonSequence.compile`: the dead causal mask, the fusion store - swiglu,
    adaLN, GeGLU, the norm-cast elision, residual + RMSNorm - and the RoPE fusion): applied here by the same functions
    behind the same gates (`apply_triton_rewrites`), the fusions sparing the islands of the component's own precision
    contract at `cdtype`, as the run's dtype engine hands them. No pass is gated on the hardware. `triton-sequential`
    runs the runtime graph as loaded. A rewrite the run would make and this derivation does not reproduce refuses
    the model by name: its keys would be another graph's."""
    key = (model, comp, str(cdtype), mode)
    if key not in _SEQUENCE_GRAPHS:
        from neurobrix.core.fusion.registry import FUSION_REGISTRY
        on = [p for p in ("fusion_horizontal", "fusion_vertical") if FUSION_REGISTRY.is_enabled(p)]
        if on:
            raise SystemExit(f"{model}/{comp}: the opt-in {', '.join(on)} pass is on in this environment - it "
                             f"rewrites the kernels a run launches and the derivation does not reproduce it")
        g = runtime_graph(model, comp)
        if mode == "triton":
            from neurobrix.triton.core.optim.passes.normalize import (apply_triton_rewrites,
                                                                      skip_fusion_store_for_component)
            from neurobrix.core.optim.passes.normalize import graph_copy
            detached = sum(1 for o in g["ops"].values() if o.get("op_type") == "aten::detach")
            if detached:
                # `_eliminate_detach_ops` runs before the fusions at compile and binds to a built sequence
                raise SystemExit(f"{model}/{comp}: {detached} aten::detach op(s) the sequence removes before its "
                                 f"fusions - their matches are not reproduced here")
            g = graph_copy(g)
            apply_triton_rewrites(g, _contract(model, comp, cdtype).fp32_op_uids,
                                  skip_fusion_store_for_component(component_file(comp)[0]), f"{model}/{comp}")
        _SEQUENCE_GRAPHS[key] = g
    return _SEQUENCE_GRAPHS[key]


def declared_moe_lm(model: str):
    """The component a flow declares a MoE LM (`set_moe_config`, when the package's lm_config
    names num_experts > 1): the vlm flow's `lm_component`, the decode session's LM."""
    root = CACHE / model
    dp = root / "runtime" / "defaults.json"
    lmc = (json.loads(dp.read_text()) if dp.exists() else {}).get("lm_config") or {}
    if not (lmc.get("num_experts") or 0) > 1:
        return None
    topo = json.loads((root / "topology.json").read_text())
    flow = topo.get("flow") or {}
    if flow.get("type") == "vlm":
        return (flow.get("vlm") or {}).get("lm_component")
    if flow.get("type") == "autoregressive_generation":
        from neurobrix.triton.flow.autoregressive import session_lm_name
        return session_lm_name(flow.get("generation") or {}, list(topo.get("components") or {}))
    return None


class AnnotationContradiction(ValueError):
    """A container's symbolic dim contradicts its own build extent (a container builder annotation defect)."""


class NegativeExtent(ValueError):
    """A symbolic dim resolves below zero at a binding: the binding lies outside the range the
    graph admits, so a census site that reaches it starts too low (a tool defect, by name)."""


def first_full_binding(model: str, comp: str, lo: int, hi: int, inputs_of) -> int:
    """The smallest n in lo..hi at which `comp` fed `inputs_of(n)` ({input name: shape}) holds
    every tensor the top of the range holds: the same set of empty tensors as at `hi` (a buffer
    empty at every length stays legitimate) and none negative. Below it a dim of the graph's own
    algebra is empty or negative - a request that produces nothing, never a launch to key."""
    from neurobrix.triton.symbols import SymbolResolver
    g = raw_graph(model, comp)
    T = g.get("tensors") or {}
    fixed = _fixed_tensors(g)

    def empty(n):
        res = SymbolResolver(g.get("symbolic_context") or {})
        feed = {f"input::{k}": _Shape(v) for k, v in inputs_of(n).items()}
        res.bind_from_inputs(feed, list(feed), T)
        out = set()
        for tid, t in T.items():
            ss = t.get("symbolic_shape")
            if tid not in fixed and isinstance(ss, dict) and ss.get("dims"):
                if min((res.resolve(d) for d in ss["dims"]), default=1) < 1:
                    out.add(tid)
        return out
    top = empty(hi)
    for n in range(lo, hi + 1):
        if empty(n) == top:
            return n
    raise NegativeExtent(f"{model}: {comp} holds no binding in {lo}..{hi} as full as its top")


# ── Value-derived axes ─────────────────────────────────────────────────────────────────────────
# An op whose OUTPUT extent is computed from its input's VALUES - `repeat_interleave` over
# predicted repeats (a duration predictor's frames), the row count of `nonzero`, `masked_select`
# or `unique` - leaves every dim downstream of it a literal at the build's draw: no symbol names
# it. The library refuses an expand or a view whose literal disagrees with the actual extent, so
# such a graph runs once its container is rebuilt with the axis named. The derivation classes such
# an axis over its ENVELOPE, read from the graph alone:
#   * the RANGE: `repeat_interleave`'s extent is the sum of its repeats, each repeat bounded by
#     interval arithmetic over the ops that produce it (sigmoid in [0, 1], a sum over n elements
#     n times its operand's range, a scalar division, round, clamp ...) - Kokoro's per-phoneme
#     frames in [1, 50] from its 50-wide duration projection (the vendor's `max_dur`); a row
#     count is in [1, numel(input)]. An unbounded range is refused by name, never guessed.
#   * the CONE: every dim downstream that carries the axis, as a function of the extent - a dim
#     equal to a carried input dim's built extent inherits it; a convolution, a scaled upsample
#     and a concatenation carry it by their own arithmetic, checked against the build. A dim no
#     rule explains in an extent-moving op, or a carried extent that collides with another
#     input dim, is refused by name.
# `derive_component` then derives the cone at every key class of the axis (`census.bisect_extent`).

class ValueDerivedAxisRefused(ValueError):
    """A value-derived axis the derivation cannot class: its envelope or its cone is not derivable
    from the graph - named, and the model is not written."""


_VALUE_SIZED = ("aten::repeat_interleave", "aten::nonzero", "aten::masked_select", "aten::unique",
                "aten::_unique", "aten::_unique2", "aten::unique_dim", "aten::unique_consecutive")
# Ops whose value range is their first operand's (a reshape, a cast, a subset of its elements).
_SAME_VALUES = ("aten::_to_copy", "aten::to", "aten::squeeze", "aten::unsqueeze", "aten::view",
                "aten::reshape", "aten::_unsafe_view", "aten::clone", "aten::expand", "aten::permute",
                "aten::transpose", "aten::t", "aten::contiguous", "aten::alias", "aten::detach",
                "aten::flatten", "aten::slice", "aten::select", "aten::lift_fresh_copy")
# Ops whose output extents may differ from every input extent: a dim of theirs no rule explains
# cannot be told carried or not, so it is refused rather than read as a literal.
_EXTENT_MOVING = ("aten::view", "aten::reshape", "aten::_unsafe_view", "aten::flatten", "aten::slice",
                  "aten::narrow", "aten::constant_pad_nd", "aten::pad", "aten::reflection_pad1d",
                  "aten::reflection_pad2d", "aten::replication_pad1d", "aten::replication_pad2d",
                  "aten::unfold", "aten::stack", "aten::repeat", "aten::split", "aten::split_with_sizes",
                  "aten::chunk", "aten::pixel_shuffle", "aten::pixel_unshuffle", "aten::im2col",
                  "aten::col2im", "aten::max_pool1d", "aten::max_pool2d", "aten::avg_pool1d",
                  "aten::avg_pool2d", "aten::max_pool2d_with_indices", "aten::adaptive_avg_pool1d",
                  "aten::adaptive_avg_pool2d", "aten::arange", "aten::new_zeros", "aten::new_ones")
# upsample kinds: the position of the first per-dim scale argument (after `output_size`, and
# after `align_corners` for the interpolating ones)
_UPSAMPLE_SCALES = {"aten::upsample_nearest1d": 2, "aten::upsample_nearest2d": 2,
                    "aten::upsample_nearest3d": 2, "aten::_upsample_nearest_exact1d": 2,
                    "aten::_upsample_nearest_exact2d": 2, "aten::_upsample_nearest_exact3d": 2,
                    "aten::upsample_linear1d": 3, "aten::upsample_bilinear2d": 3,
                    "aten::upsample_bicubic2d": 3, "aten::upsample_trilinear3d": 3}


def _arg(o: dict, i: int, name: str = None):
    """An op's built argument by position (its value for a scalar or a list), or by its
    recorded attribute name; None when absent."""
    at = o.get("attributes") or {}
    if name is not None and name in at:
        v = at[name]
        return v.get("value") if isinstance(v, dict) else v
    a = at.get("args") or []
    if i < len(a) and isinstance(a[i], dict) and a[i].get("type") != "tensor":
        return a[i].get("value")
    return None


def _producers(g: dict) -> dict:
    hit = _PRODUCERS.get(id(g))
    if hit is not None and hit[0] is g:
        return hit[1]
    prod = {t: u for u, o in g["ops"].items() for t in (o.get("output_tensor_ids") or [])}
    _PRODUCERS[id(g)] = (g, prod)
    return prod


_PRODUCERS = {}


def value_range(g: dict, tid: str, shape) -> tuple:
    """(lo, hi) bounding every element of `tid`'s VALUES, by interval arithmetic over the ops that
    produce it at the binding `shape` reads. Raises ValueDerivedAxisRefused naming the op with no
    rule (a graph input, a parameter, a tensor-tensor arithmetic): an unbounded range is never
    guessed."""
    import math
    ops = g["ops"]
    u = _producers(g).get(tid)
    if u is None:
        raise ValueDerivedAxisRefused(f"{tid} is a graph input or a stored tensor: the graph does not "
                                      f"bound its values")
    o = ops[u]
    k = o["op_type"]
    ins = o.get("input_tensor_ids") or []
    if k in _SAME_VALUES:
        return value_range(g, ins[0], shape)
    if k in ("aten::sigmoid", "aten::softmax", "aten::_softmax"):
        return (0.0, 1.0)
    if k == "aten::tanh":
        return (-1.0, 1.0)
    if k in ("aten::sum", "aten::mean"):
        lo, hi = value_range(g, ins[0], shape)
        if k == "aten::mean":
            return (lo, hi)
        x = shape(ins[0])
        dims = _arg(o, 1, "dim")
        dims = list(range(len(x))) if dims in (None, []) else ([dims] if isinstance(dims, int) else dims)
        n = 1
        for d in dims:
            n *= x[int(d) % len(x)]
        return (n * lo, n * hi)
    if k in ("aten::div", "aten::mul", "aten::add", "aten::sub"):
        if len(ins) != 1:
            raise ValueDerivedAxisRefused(f"{u} ({k}) of two tensors: no interval rule")
        c = _arg(o, 1)
        if not isinstance(c, (int, float)) or isinstance(c, bool):
            raise ValueDerivedAxisRefused(f"{u} ({k}): its scalar operand is not recorded")
        lo, hi = value_range(g, ins[0], shape)
        if k == "aten::div":
            if c == 0:
                raise ValueDerivedAxisRefused(f"{u}: a division by zero")
            a, b = lo / c, hi / c
        elif k == "aten::mul":
            a, b = lo * c, hi * c
        else:
            alpha = _arg(o, 2, "alpha")
            s = c * (1 if alpha is None else alpha) * (1 if k == "aten::add" else -1)
            a, b = lo + s, hi + s
        return (min(a, b), max(a, b))
    if k in ("aten::round", "aten::floor", "aten::ceil", "aten::trunc"):
        lo, hi = value_range(g, ins[0], shape)
        return (math.floor(lo), math.ceil(hi))
    if k in ("aten::clamp", "aten::clamp_min", "aten::clamp_max", "aten::relu"):
        lo, hi = value_range(g, ins[0], shape)
        mn = 0 if k == "aten::relu" else (_arg(o, 1, "min") if k != "aten::clamp_max" else None)
        mx = None if k in ("aten::relu", "aten::clamp_min") else _arg(o, 2 if k == "aten::clamp" else 1, "max")
        if mn is not None:
            lo, hi = max(lo, mn), max(hi, mn)
        if mx is not None:
            lo, hi = min(lo, mx), min(hi, mx)
        return (lo, hi)
    raise ValueDerivedAxisRefused(f"{u} ({k}): no interval rule bounds its values")


class ValueAxis:
    """One value-derived axis: the op that sizes it (`uid`), the dim it sizes, its built extent,
    the dims it carries downstream (`carry` {tid: {dim: fn(extent)}}) and the ops reading them
    (`cone_ops`); `refused` names why it cannot be classed (then nothing else is trusted)."""

    def __init__(self, uid, kind, out_tid, dim, built):
        self.uid, self.kind, self.out_tid, self.dim, self.built = uid, kind, out_tid, dim, built
        self.carry = {out_tid: {dim: (lambda n: n)}}
        self.cone_ops = {uid}
        self.outputs = []          # graph outputs that carry the axis
        self.refused = None
        self.inert = False         # no autotuned kernel downstream: it moves no key

    def extent_range(self, g: dict, shape) -> tuple:
        """(lo, hi) of the axis at the binding `shape` reads - its envelope."""
        import math
        if self.refused:
            raise ValueDerivedAxisRefused(f"{self.uid}: {self.refused}")
        o = g["ops"][self.uid]
        ins = o.get("input_tensor_ids") or []
        numel = lambda t: math.prod(shape(t)) if shape(t) else 1
        if self.kind == "aten::repeat_interleave":
            a = (o.get("attributes") or {}).get("args") or []
            rep = a[1]["tensor_id"] if len(a) > 1 and isinstance(a[1], dict) and a[1].get("type") == "tensor" else ins[0]
            lo, hi = value_range(g, rep, shape)
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueDerivedAxisRefused(f"{self.uid}: repeats unbounded ({lo}, {hi})")
            n = numel(rep)
            if rep != ins[0] and n == 1:     # one repeat for every element along `dim`
                n = shape(ins[0])[int(_arg(o, 2, "dim") or 0)]
            return max(1, n * math.floor(lo)), max(1, n * math.ceil(hi))
        # a row count of `nonzero` / `masked_select` / `unique`: from one row to every element
        return 1, max(1, numel(ins[0]))


def _value_sized(o: dict, fixed: set):
    """(output tid, dim) whose extent `o` computes from its input's VALUES, or None."""
    k = o["op_type"]
    ins = o.get("input_tensor_ids") or []
    outs = o.get("output_tensor_ids") or []
    if k not in _VALUE_SIZED or not ins or not outs or all(t in fixed for t in ins):
        return None                          # a constant's values are the build's: its extent is too
    if k == "aten::repeat_interleave":
        a = (o.get("attributes") or {}).get("args") or []
        osz = ((o.get("attributes") or {}).get("kwargs") or {}).get("output_size")
        osz = osz.get("value") if isinstance(osz, dict) else osz
        if osz is None and len(a) > 3 and isinstance(a[3], dict):
            osz = a[3].get("value")
        if osz is not None:
            return None                      # its output size is given: no value decides it
        tensor_repeats = (len(a) == 1 and isinstance(a[0], dict) and a[0].get("type") == "tensor") or \
                         (len(a) > 1 and isinstance(a[1], dict) and a[1].get("type") == "tensor")
        if not tensor_repeats:
            return None                      # an int repeat: the extent is the shape's multiple
        dim = 0 if len(a) == 1 else int(_arg(o, 2, "dim") or 0)
        return outs[0], dim
    return outs[0], 0


def _carry_op(ax: ValueAxis, g: dict, uid: str):
    """Extend `ax.carry` through one op reading a carried tensor; raises ValueDerivedAxisRefused."""
    T = g["tensors"]
    o = g["ops"][uid]
    k = o["op_type"]
    ins = o.get("input_tensor_ids") or []
    outs = o.get("output_tensor_ids") or []
    probe = (ax.built + 1, 3 * ax.built + 7)          # two extents off the build: tells functions apart
    tshape = lambda t: list(T[t]["shape"])

    def checked(fn, extent, what):
        if fn(ax.built) != extent:
            raise ValueDerivedAxisRefused(f"{uid} ({k}): {what} gives {fn(ax.built)} at the build "
                                          f"where the graph holds {extent}")
        return fn
    for oi, ot in enumerate(outs):
        if ot not in T:
            continue
        oshape = tshape(ot)
        dims = {}
        for i, e in enumerate(oshape):
            fn = None
            if oi == 0 and k == "aten::convolution" and ins[0] in ax.carry and i >= 2 and \
                    any(j >= 1 for j in ax.carry[ins[0]]):
                xf = ax.carry[ins[0]]
                if 1 in xf:
                    raise ValueDerivedAxisRefused(f"{uid}: a convolution over carried channels")
                if i in xf:
                    s = (_arg(o, 3, "stride") or [1])[i - 2]
                    p = (_arg(o, 4, "padding") or [0])[i - 2]
                    dl = (_arg(o, 5, "dilation") or [1])[i - 2]
                    tr = bool(_arg(o, 6, "transposed"))
                    op_ = (_arg(o, 7, "output_padding") or [0] * 3)[i - 2] if tr else 0
                    kk = tshape(ins[1])[i]
                    f = xf[i]
                    if tr:
                        fn = (lambda n, f=f, s=s, p=p, dl=dl, kk=kk, op_=op_:
                              (f(n) - 1) * s - 2 * p + dl * (kk - 1) + op_ + 1)
                    else:
                        fn = (lambda n, f=f, s=s, p=p, dl=dl, kk=kk:
                              (f(n) + 2 * p - dl * (kk - 1) - 1) // s + 1)
                    dims[i] = checked(fn, e, "the convolution's extent")
                continue
            if oi == 0 and k in _UPSAMPLE_SCALES and ins[0] in ax.carry and i >= 2:
                if i in ax.carry[ins[0]]:
                    sc = _arg(o, _UPSAMPLE_SCALES[k] + i - 2)
                    if sc is None:
                        raise ValueDerivedAxisRefused(f"{uid} ({k}): a carried extent upsampled to a "
                                                      f"literal output size, no scale")
                    f = ax.carry[ins[0]][i]
                    fn = lambda n, f=f, sc=float(sc): int(f(n) * sc)
                    dims[i] = checked(fn, e, "the upsample's scale")
                continue
            if oi == 0 and k == "aten::cat":
                cd = int(_arg(o, 1, "dim") or 0) % len(oshape)
                if i == cd and any(cd in ax.carry.get(t, {}) for t in ins):
                    parts = [(ax.carry[t][cd] if cd in ax.carry.get(t, {}) else (lambda n, c=tshape(t)[cd]: c))
                             for t in ins]
                    fn = lambda n, parts=parts: sum(p(n) for p in parts)
                    dims[i] = checked(fn, e, "the concatenation's extent")
                    continue
            if oi == 0 and k == "aten::constant_pad_nd" and i in ax.carry.get(ins[0], {}):
                pad = list(_arg(o, 1, "pad") or [])       # (last-dim lo, hi, next-to-last lo, hi, ...)
                j = len(oshape) - 1 - i
                lo_hi = sum(pad[2 * j:2 * j + 2]) if 2 * j < len(pad) else 0
                f = ax.carry[ins[0]][i]
                dims[i] = checked(lambda n, f=f, d=int(lo_hi): f(n) + d, e, "the padding's extent")
                continue
            if oi == 0 and k == "aten::slice" and i in ax.carry.get(ins[0], {}) and \
                    i == int(_arg(o, 1, "dim") or 0) % len(oshape):
                st, en, sp = _arg(o, 2, "start"), _arg(o, 3, "end"), _arg(o, 4, "step")
                f = ax.carry[ins[0]][i]
                fn = (lambda n, f=f, st=st, en=en, sp=sp:
                      len(range(f(n))[slice(None if st is None else int(st),
                                            None if en is None else int(en), int(sp or 1))]))
                dims[i] = checked(fn, e, "the slice's extent")
                continue
            # the generic rule: an output dim equal to a carried input dim's built extent carries it
            cands = [ax.carry[t][j] for t in ins if t in ax.carry for j in ax.carry[t]
                     if j < len(tshape(t)) and tshape(t)[j] == e]
            free = {tshape(t)[j] for t in ins if t in T for j in range(len(tshape(t)))
                    if j not in ax.carry.get(t, {})}
            if cands:
                if e != 1 and e in free:
                    raise ValueDerivedAxisRefused(f"{uid} ({k}): output dim {i} ({e}) equals both a "
                                                  f"carried extent and another input's dim")
                if len({tuple(c(n) for n in probe) for c in cands}) > 1:
                    raise ValueDerivedAxisRefused(f"{uid} ({k}): output dim {i} ({e}) matches two "
                                                  f"carried extents that differ off the build")
                dims[i] = cands[0]
            elif k in _EXTENT_MOVING and e != 1 and e not in free:
                raise ValueDerivedAxisRefused(f"{uid} ({k}): output dim {i} ({e}) moves a carried "
                                              f"extent by no rule the derivation holds")
        if dims:
            ax.carry[ot] = dims


def value_axes(model: str, comp: str, cdtype: str, mode: str) -> list:
    """The component's value-derived axes, grouped by shared cone ops (a group is classed jointly,
    nested; groups apart are classed apart), each with its cone - binding-free, computed once - on the graph the
    mode's sequence launches (`sequence_graph`), whose op uids the derivation walks."""
    key = (model, comp, str(cdtype), mode)
    if key in _VALUE_AXES:
        return _VALUE_AXES[key]
    g = sequence_graph(model, comp, cdtype, mode)
    T, ops = g["tensors"], g["ops"]
    fixed = _fixed_tensors(g)
    order = g["execution_order"]
    axes = []
    for pos, uid in enumerate(order):
        hit = _value_sized(ops[uid], fixed)
        if hit is None or hit[0] not in T:
            continue
        ot, dim = hit
        ax = ValueAxis(uid, ops[uid]["op_type"], ot, dim, int(T[ot]["shape"][dim]))
        reach = {ot}
        keyed = False
        for u in order[pos + 1:]:
            if any(t in reach for t in (ops[u].get("input_tensor_ids") or [])):
                reach.update(ops[u].get("output_tensor_ids") or [])
                keyed = keyed or ops[u]["op_type"] in _KEYED_KINDS
        if not keyed:
            # nothing downstream launches an autotuned kernel: the axis moves no key (a vision
            # tower's cu_seqlens from its grid, a row count only indexed) - inert, not classed
            ax.inert = True
            ax.outputs = [t for t in (g.get("output_tensor_ids") or []) if t in reach]
        elif ax.built <= 1:
            ax.refused = (f"built at {ax.built}: its carried dims cannot be told from a broadcast's")
        else:
            try:
                for u in order[pos + 1:]:
                    if any(t in ax.carry for t in (ops[u].get("input_tensor_ids") or [])):
                        ax.cone_ops.add(u)
                        _carry_op(ax, g, u)
            except ValueDerivedAxisRefused as e:
                ax.refused = str(e)
            if not ax.refused and not any(ops[u]["op_type"] in _KEYED_KINDS for u in ax.cone_ops):
                # its values reach a keyed op, its extent none: the carried dims move no key
                ax.inert = True
                ax.outputs = [t for t in (g.get("output_tensor_ids") or []) if t in ax.carry]
        if not ax.inert:
            ax.outputs = [t for t in (g.get("output_tensor_ids") or []) if t in ax.carry]
        axes.append(ax)
    # two axes reaching one dim are not two axes: refused jointly
    seen = {}
    for ax in axes:
        for tid, dims in ax.carry.items():
            for d in dims:
                other = seen.setdefault((tid, d), ax)
                if other is not ax and not ax.refused:
                    ax.refused = f"its extent meets {other.uid}'s in {tid} dim {d}"
    _INERT_AXES[key] = [ax for ax in axes if ax.inert]
    groups = []
    for ax in (a for a in axes if not a.inert):
        joined = [gr for gr in groups if any(a.cone_ops & ax.cone_ops for a in gr)]
        merged = [ax] + [a for gr in joined for a in gr]
        groups = [gr for gr in groups if gr not in joined] + [merged]
    _VALUE_AXES[key] = groups
    return groups


_VALUE_AXES = {}
_INERT_AXES = {}         # {(model, comp, cdtype, mode): [the axes no autotuned kernel reads]} - listed, never classed


# The op kinds `_op_launches` keys - the one list: an op of any other kind launches no autotuned
# kernel, and a value-derived axis whose descendants hold none of these moves no key.
#: every SDPA spelling the graphs carry: each reaches `scaled_dot_product_attention_wrapper`
_SDPA_KINDS = frozenset({"aten::scaled_dot_product_attention", "aten::_scaled_dot_product_attention",
                         "aten::_scaled_dot_product_efficient_attention", "aten::_scaled_dot_product_flash_attention",
                         "aten::_scaled_dot_product_flash_attention_for_cpu"})

#: the fusion store's element-wise kernels (`triton/fusion_store.FUSION_KERNEL_STORE`): one launch each, its tile its
#: element count's class (`nbxtensor.fused_swiglu` / `fused_geglu` / `fused_adaln_modulate` through `ew_meta`)
_FUSED_ELEMENTWISE_KINDS = ("custom::swiglu_fused", "custom::geglu_fused", "custom::adaln_modulate_fused")

_KEYED_KINDS = frozenset({
    "aten::native_layer_norm", "aten::layer_norm", "custom::rms_norm", "aten::rms_norm",
    "aten::mm", "aten::bmm", "aten::addmm", "aten::baddbmm", "aten::mv", "aten::addmv", "aten::convolution", "aten::conv1d",
    "aten::conv_transpose1d", "aten::conv_transpose2d",
    "aten::lstm", "aten::_fft_r2c", "aten::_fft_c2r", "aten::linear", "aten::matmul", "aten::stft",
    "aten::istft", "aten::scaled_dot_product_attention", "aten::_scaled_dot_product_attention",
    "aten::_scaled_dot_product_efficient_attention", "aten::_scaled_dot_product_flash_attention",
    "aten::_scaled_dot_product_flash_attention_for_cpu",
    "aten::_softmax", "aten::softmax", "aten::_safe_softmax", "aten::_log_softmax", "aten::log_softmax",
    "aten::native_group_norm", "aten::group_norm", "aten::mean", "aten::sum", "aten::amax",
    "aten::_weight_norm", "aten::norm", "custom::moe_fused"}) | frozenset(_FUSED_ELEMENTWISE_KINDS) | frozenset({
    "custom::residual_rms_norm_fused", "custom::gated_delta_rule"})


def _op_launches(kind, uid, o, ins, shape, dt, LK, contract, cdtype, has_native_bf16,
                 sdpa_budget_bytes, sdpa_min_rows, sdpa_max_chunks, conv_band_bytes, unhandled,
                 tile_factor=None, decode_kv=None, loaded_dt=None):
    """The launches of one op; None when the op launches no autotuned kernel. `loaded_dt(tid)`: a tensor's runtime
    dtype as its producer or loader holds it, before an island's casts - the dtype of what an op reads by name rather
    than receives as an operand (the fused MoE's expert weights)."""
    from nbxtensor import DType
    if kind not in _KEYED_KINDS:
        return None
    if True:  # noqa: SIM108 - the dispatch reads as the wrapper table it mirrors
        if kind in ("aten::mm",):
            (M, K), (Kb, N) = shape(ins[0]), shape(ins[1])
            K = _contraction(K, Kb, ins, o, uid, unhandled)
            launches = LK.mm_launches(M, K, N, dt(ins[0]), dt(ins[1]), has_native_bf16, contract_half=contract.safe)
        elif kind == "aten::bmm":
            (_, M, K), (_, _, N) = shape(ins[0]), shape(ins[1])
            launches = LK.bmm_launches(M, K, N, dt(ins[0]), dt(ins[1]), has_native_bf16, contract_half=contract.safe)
        elif kind == "aten::mv":
            # mv(mat [N, K], vec [K]) -> `mv_wrapper`
            (N, K) = shape(ins[0])
            launches = LK.mv_launches(N, K, dt(ins[0]), dt(ins[1]), has_native_bf16, contract_half=contract.safe)
        elif kind == "aten::addmv":
            # addmv(input [N], mat [N, K], vec [K]) -> `addmv_wrapper`
            (N, K) = shape(ins[1])
            launches = LK.addmv_launches(N, K, dt(ins[1]), dt(ins[2]), dt(ins[0]), has_native_bf16, contract_half=contract.safe)
        elif kind in _SDPA_KINDS:
            # every SDPA spelling reaches `scaled_dot_product_attention_wrapper` with (q, k, v)
            # first (dispatch.py: the fused-backend spellings through `_meta_sdpa_efficient`)
            q, k, v = (shape(t) for t in ins[:3])
            B, H, Tq, D = q
            at_ = o.get("attributes") or {}
            # K's and V's layout is the graph's own answer (`GraphExecutor._mark_sdpa_k_layout`,
            # run on this graph by derive_component), never read from shapes; the head dims are
            # Q's and V's feature axes (a pre-transposed K's head axis may carry a colliding
            # annotation: mochi's K^T annotates its 128 as a spatial expression).
            if at_.get("nbx_k_pre_transposed"):
                k = [k[0], k[1], k[3], k[2]]
            if at_.get("nbx_v_pre_transposed"):
                v = [v[0], v[1], v[3], v[2]]
            Hk, Tk, Dv = k[1], k[2], v[3]
            qd, kd, vd = dt(ins[0]), dt(ins[1]), dt(ins[2])
            mask_n = _mask_numel(o, shape)
            q_round = None
            if decode_kv is not None and "uids" in decode_kv and uid not in decode_kv["uids"]:
                decode_kv = None      # a cross-attention: K/V the encoder's, never the cache
            bias_dt = None
            if decode_kv is not None and decode_kv.get("prefill") and decode_kv.get("continued"):
                # A serving session's prefill chunk over its cache (triton/kv_cache.py `_prefill_over_pages`): the keys
                # gathered as WHOLE PAGES (`continued`: their count, a whole number of pages) in Q's dtype, the graph's
                # head count kept (expanded or not, as it handed them), and the explicit fp32 0/-inf mask [Tq, Tk]
                # (`_chunk_mask`) in place of the graph's - the wrapper's same call with the same mask. The gather
                # itself (`paged_kv_gather_kernel`) is a fixed-launch copy: it forms no autotune key.
                Tk = int(decode_kv["continued"])
                kd = vd = qd
                mask_n = Tq * Tk
                bias_dt = DType.float32
            elif decode_kv is not None and decode_kv.get("prefill"):
                # A prefill through the KV interceptor (`intercept`, `_is_prefill`): the graph's
                # mask is dropped for `is_causal` - the SDPA sees no mask at any length - and Q, K
                # and V are aligned to the cache's dtype first.
                mask_n = None
                if "dtype" in decode_kv:
                    qd = kd = vd = decode_kv["dtype"]
            elif decode_kv is not None:
                # A decode step through the KV interceptor (triton/kv_cache.py `intercept`): K and V
                # are the cache's - `len` positions, its KV heads (GQA un-expanded), its dtype; Q is
                # read in the cache's dtype (`q_dtype_of_kv`); a mask of the prefill length is
                # dropped as stale.
                Tk, kd, vd = int(decode_kv["len"]), decode_kv["dtype"], decode_kv["dtype"]
                Hk = int(decode_kv.get("heads") or Hk)
                q_round = kd if qd != kd else None
                mask_n = mask_n if mask_n == Tk else None
            qd, kd, vd, _qr = LK.sdpa_operand_dtypes(qd, kd, vd, q_round)
            q_vec = qd            # the vector kernel reads Q as it arrives and rounds it on load
            if _qr is not None:
                qd = _qr          # every route but the vector kernel casts Q once to the cache dtype
            if decode_kv is not None and not decode_kv.get("prefill") and Tq == 1:
                # a cached decode step: the interceptor reads the paged cache (`kv_cache.intercept` ->
                # `paged_kv_cache.decode`), its page derived as the session derives it (core/state/price)
                from neurobrix.core.config.loader import get_vendor_config
                from neurobrix.core.state.price import paged_cache_params
                from nbxtensor.dtype.itemsize import itemsize as _nbx_itemsize
                from nbxtensor.device import device_files
                from nbxtensor import tuning as _tuning
                _tiles = _tuning.tiling_sizes().PAGED_DECODE_TILE_CANDIDATES
                _prof = device_files().in_force() or {}
                _vmem = _prof.get("memory") or {}
                if ("state_page_granule_bytes" not in _vmem or "async_release" not in _vmem) and _prof.get("_vendor") and _prof.get("_profile"):
                    _vmem = get_vendor_config(_prof["_vendor"], _prof["_profile"]).get("memory")
                _pt, _ = paged_cache_params(int(Hk), int(D), int(Dv), kd.name, _vmem,
                                            1 << 62, _tiles, _nbx_itemsize)  # the cache's bytes bound only a refusal
                return LK.paged_decode_launches(H, Hk, Tk, D, Dv, q_vec, kd, _pt)
            route, rows = LK.sdpa_route(B, H, Tq, Tk, D, Dv, sdpa_budget_bytes, sdpa_min_rows, sdpa_max_chunks,
                                        unit_flash=LK.unit_flash_takes(D, qd, kd, vd))
            if route == "flash" and LK.flash_headdim_detour(D) != D:
                # The wrapper's zero-pad detour: a power-of-two head dim >= 128 is padded by one
                # (Q, K and V) and the call re-enters the wrapper, routed afresh at the padded dims
                # - on an arch with no scores budget, a non-power-of-two dim takes the math route
                # under its 2 GiB bound (PixArt's VAE attention at 512 -> 513 on Apple, 2026-09-29).
                D, Dv = LK.flash_headdim_detour(D), Dv + (LK.flash_headdim_detour(D) - D)
                route, rows = LK.sdpa_route(B, H, Tq, Tk, D, Dv, sdpa_budget_bytes, sdpa_min_rows,
                                            sdpa_max_chunks, unit_flash=LK.unit_flash_takes(D, qd, kd, vd))
            if route == "flash":
                # on the matrix unit: its certified tile's key; else the tl.dot flash's, where its tile is
                # certified (the profile declares no `sdpa_thresholds`, roadmap C3) - the wrapper's same order
                _bias_dt = bias_dt or (dt(ins[3]) if mask_n is not None and len(ins) > 3 else None)
                launches = (LK.unit_flash_launches(Tq, Tk, D, qd, kd, vd, _bias_dt)
                            or LK.flash_launches(Tq, Tk, D, qd, kd, vd, _bias_dt))
            elif route == "chunked":
                launches = LK.chunked_math_attention_launches(B, H, Hk, Tq, Tk, D, Dv, qd, kd, vd,
                                                             has_native_bf16, rows, contract_half=contract.safe)
            elif Tq == 1 and LK.decode_vec_takes(D, Dv, mask_n, Tk):
                launches = LK.decode_vec_launches(H, Hk, Tk, D, Dv, q_vec, kd, vd,
                                                  bias_dt or (dt(ins[3]) if mask_n is not None and len(ins) > 3
                                                              else None),
                                                  q_round=_qr)
            else:
                launches = LK.math_attention_launches(B, H, Hk, Tq, Tk, D, Dv, qd, kd, vd, has_native_bf16, contract_half=contract.safe)
        elif kind in ("aten::native_layer_norm", "aten::layer_norm"):
            # `wrappers.native_layer_norm` (`layer_norm_wrapper` calls it): the normalized extent is the product of
            # `normalized_shape`, every other element a row; weight and bias by their argument positions (an absent
            # one is no tensor); the output allocated like the input as the kernel receives it
            x_s = shape(ins[0])
            args = (o.get("attributes") or {}).get("args") or []
            ns = args[1] if len(args) > 1 else None
            ns = ns.get("value") if isinstance(ns, dict) else ns
            k = len(ns) if isinstance(ns, (list, tuple)) else 1
            w_t, b_t = _tensor_arg(args, 2), _tensor_arg(args, 3)
            launches = LK.layer_norm_launches(_prod(x_s[:len(x_s) - k]), _prod(x_s[len(x_s) - k:]),
                                              w_t is not None, b_t is not None, dt(ins[0]),
                                              dt(w_t) if w_t else None, dt(b_t) if b_t else None, dt(ins[0]))
        elif kind in ("aten::mean", "aten::sum", "aten::amax", "aten::norm"):
            # `wrappers.mean_wrapper` / `sum_wrapper` / `amax_wrapper`: the reduced elements (one dim, a list flattened
            # by `_reduce_over_dims`, or every element when `dim` is absent) a row, every other element a row's index;
            # the input cast first to the `dtype` keyword (mean, sum) as `_reduction_dtype` reads it. `aten::norm`
            # (`wrappers.norm_wrapper`, p = 2: sqrt(sum(x * x, dim))) is the same sum of its input's dtype, its dim the
            # THIRD argument (self, p, dim, keepdim) - it was placed keyless and s1-mini's codec norm
            # (1 536 rows of 8 192, fp16) missed in the c1restlot2 gate (2026-10-24)
            x_s = shape(ins[0])
            args = (o.get("attributes") or {}).get("args") or []
            kw = (o.get("attributes") or {}).get("kwargs") or {}
            _di = 2 if kind == "aten::norm" else 1
            d_ = args[_di] if len(args) > _di else kw.get("dim")
            d_ = d_.get("value") if isinstance(d_, dict) else d_
            nd = len(x_s)
            dims = list(range(nd)) if d_ is None or d_ == [] else [int(v) % max(1, nd) for v in
                                                                   (d_ if isinstance(d_, (list, tuple)) else [d_])]
            feat = _prod([x_s[i] for i in sorted(set(dims))]) if nd else 1
            rows = _prod(x_s) // max(1, feat) if nd else 1
            xd = dt(ins[0])
            if kind in ("aten::mean", "aten::sum"):
                want = args[3] if len(args) > 3 else kw.get("dtype")
                want = want.get("value") if isinstance(want, dict) else want
                if want is not None:
                    xd = DType[str(want).replace("torch.", "")]
            if kind == "aten::sum" and xd.name.startswith("complex"):
                # a complex sum reduces its real view (`sum_wrapper`: view_as_real, the appended [., 2] axis kept):
                # the real and imaginary parts are rows of their own, in the part's dtype - Wan's rotary grid
                # (aten.sum::4, [1, 30, 1, 21] complex over its last dim) launched 60 rows where the census keyed 30
                # (the c1restlot2 gate, 2026-10-24)
                rows *= 2
                xd = DType.float64 if xd.name == "complex128" else DType.float32
            launches = LK.row_reduce_launches("sum" if kind == "aten::norm" else kind.split("::")[1], rows, feat, xd)
        elif kind == "aten::_weight_norm":
            # the meta-op (`dispatch._meta_weight_norm`): v * g / ||v|| over every dim but `dim`, the norm a sum of
            # v * v reduced one dim at a time (keepdim), in v's dtype - each a row reduction of its own
            v_s = list(shape(ins[0]))
            args = (o.get("attributes") or {}).get("args") or []
            d_ = args[2] if len(args) > 2 else ((o.get("attributes") or {}).get("kwargs") or {}).get("dim", 0)
            d_ = d_.get("value") if isinstance(d_, dict) else d_
            nd = len(v_s)
            d_ = int(d_ or 0) % nd if nd else 0
            launches = []
            for rd in range(nd):
                if rd == d_:
                    continue
                feat = int(v_s[rd])
                launches += LK.row_reduce_launches("sum", _prod(v_s) // max(1, feat), feat, dt(ins[0]))
                v_s[rd] = 1
        elif kind == "custom::moe_fused":
            # the fused MoE layer (`nbxtensor.ops.moe_fused.fused_moe`): its router's top-k weights renormalised by a sum
            # over top_k (fp32, unless the graph hands the weights in - a blend) and the experts' outputs combined by
            # a sum over top_k of [tokens, top_k, hidden] in the EXPERT WEIGHTS' dtype: `fused_moe` casts the
            # hidden states to the weights' dtype before its passes (`_three_passes`, `_store_grouped`),
            # and the weights are read by name, never cast by an island - deepseek-moe-16b-chat's island handed its
            # hidden states in fp32, the combine ran fp16 and the census had keyed it fp32 (the c1restlot gate, 2026-10-23)
            a_ = o.get("attributes") or {}
            h_s = shape(a_["hidden_states_tid"])
            K_ = int(h_s[-1])
            M_ = _prod(h_s) // max(1, K_)
            top_k = int(a_["top_k"])
            launches = []
            if a_.get("norm_topk_prob") and "topk_weights_tid" not in a_:
                launches += LK.row_reduce_launches("sum", M_, top_k, DType.float32)
            w_dt = (loaded_dt or dt)(a_["expert_gate_weight_ids"][0])
            launches += LK.row_reduce_launches("sum", M_ * K_, top_k, w_dt)
            # the grouped GEMMs (`fused_moe_launches`), at every token count: a decode token takes them too where the
            # layer's experts are not one card's half-precision set (the vector band's condition, decided at the run)
            inter = int(shape(a_["expert_gate_weight_ids"][0])[0])
            launches += LK.fused_moe_launches(M_, top_k, len(a_["expert_gate_weight_ids"]), K_, inter, w_dt)
            launches += LK.moe_align_launches(M_, top_k, len(a_["expert_gate_weight_ids"]), w_dt)   # their routing
            if M_ == 1:
                # a decode token on one card's half-precision experts takes the vector band instead
                launches += LK.moe_decode_vec_half_launches(top_k, K_, inter, w_dt)
        elif kind in ("aten::native_group_norm", "aten::group_norm"):
            # `wrappers.group_norm_wrapper` (`native_group_norm_wrapper` forwards to it): N and C the input's first two
            # dims, every other its spatial extent; the groups and the weight and bias by their argument positions
            # (native: input, weight, bias, N, C, HxW, groups, eps; group_norm: input, groups, weight, bias, eps)
            x_s = shape(ins[0])
            args = (o.get("attributes") or {}).get("args") or []
            native = kind == "aten::native_group_norm"
            g_ = args[6 if native else 1] if len(args) > (6 if native else 1) else None
            g_ = g_.get("value") if isinstance(g_, dict) else g_
            w_t, b_t = _tensor_arg(args, 1 if native else 2), _tensor_arg(args, 2 if native else 3)
            if not isinstance(g_, int):
                unhandled[f"group norm with no literal group count - {uid}"] += 1
                return []
            launches = LK.group_norm_launches(x_s[0], x_s[1], _prod(x_s[2:]), g_, w_t is not None, b_t is not None,
                                              dt(ins[0]), dt(w_t) if w_t else None, dt(b_t) if b_t else None)
        elif kind in ("custom::rms_norm", "aten::rms_norm"):
            # `wrappers.rms_norm` over the last dim; the output at the op's stored dtype (the dtype engine passes it
            # as `out_dtype`) - and, inside a band-streamed residual chain, once per band at the band's own rows
            # (`residual_chain`: the chain's convs on the band plus its halo, then rms_norm on their output)
            x_s = shape(ins[0])
            feat = x_s[-1] if x_s else 1
            w_t = _tensor_arg((o.get("attributes") or {}).get("args") or [], 1)
            row_sets = (tile_factor[1] if isinstance(tile_factor, tuple) and tile_factor[0] == "chain_rows"
                        else [int(_prod(x_s[:-1]))])
            launches = []
            for rows in row_sets:
                launches += LK.rms_norm_launches(int(rows), feat, w_t is not None, dt(ins[0]),
                                                 dt(w_t) if w_t else None, dt(ins[0]))
        elif kind == "custom::residual_rms_norm_fused":
            # (x, residual, weight) -> `nbxtensor.fused_residual_rms_norm` (the fusion store's resolver passes no
            # out_dtype: the norm is stored at x's dtype, the sum at the residual's)
            x_s = shape(ins[0])
            w_t = ins[2] if len(ins) > 2 else None
            launches = LK.residual_rms_norm_launches(int(_prod(x_s[:-1])), x_s[-1] if x_s else 1, w_t is not None,
                                                     dt(ins[0]), dt(ins[1]), dt(w_t) if w_t else None, dt(ins[0]))
        elif kind == "custom::gated_delta_rule":
            # (q, k, v, g, beta[, state]) -> `nbxtensor.nn.functional.gated_delta_rule` (the op manages its own
            # dtypes: the operands as they arrive, never an island's casts - the sequences call it unwrapped - and the
            # recurrence in float32): the serial scan or the chunked passes, as `gated_delta_rule_path` answers for
            # the call's dimensions - a call in no census cell refused by name
            B_, L_, Hk_, dk_ = shape(ins[0])
            Hv_, dv_ = shape(ins[2])[2:]
            arrive = loaded_dt or dt
            try:
                launches = LK.gated_delta_rule_op_launches(B_, L_, Hk_, Hv_, dk_, dv_, *(arrive(t) for t in ins[:5]))
            except ValueError as exc:
                unhandled[f"gated delta rule {uid}: {exc}"] += 1
                return []
        elif kind in _FUSED_ELEMENTWISE_KINDS:
            launches = LK.elementwise_launches(int(_prod(shape(o["output_tensor_ids"][0]))))
        elif kind in ("aten::_softmax", "aten::softmax", "aten::_safe_softmax", "aten::_log_softmax", "aten::log_softmax"):
            # `_safe_softmax` runs the same wrapper (`kernels/dispatch.py`: "_safe_softmax": w.softmax): its key too -
            # left out, Ming-Lite's vision softmax missed in the certified-only W1+Apple gate (2026-10-22)
            # `wrappers.softmax` / `log_softmax`: the row is the reduced dim, every other element a row; the output
            # is allocated like the input (`empty_like`), so both dtypes are the input's as the engine executes it
            x_s = shape(ins[0])
            args = (o.get("attributes") or {}).get("args") or []
            d = args[1] if len(args) > 1 else -1
            d = d.get("value", -1) if isinstance(d, dict) else d
            d = int(d) % len(x_s) if x_s else 0
            feat = x_s[d] if x_s else 1
            rows = 1
            for i_, e in enumerate(x_s):
                if i_ != d:
                    rows *= e
            launches = LK.softmax_launches(rows, feat, "log" in kind, dt(ins[0]), dt(ins[0]))
        elif kind == "aten::addmm":
            bias_s, a_s, b_s = shape(ins[0]), shape(ins[1]), shape(ins[2])
            K = _contraction(a_s[-1], b_s[0], ins[1:], o, uid, unhandled)
            M = 1
            for d in a_s[:-1]:
                M *= d
            launches = LK.addmm_launches(M, K, b_s[-1], dt(ins[1]), dt(ins[2]), dt(ins[0]), has_native_bf16,
                                         bias_row=len(bias_s) == 1 or (len(bias_s) == 2 and bias_s[0] == 1),
                                         contract_half=contract.safe)
        elif kind in ("aten::convolution", "aten::conv1d", "aten::conv_transpose1d", "aten::conv_transpose2d"):
            at = o.get("attributes") or {}
            if kind.startswith("aten::conv_transpose"):
                # aten::conv_transpose{1,2}d(input, weight, bias, stride, padding, output_padding, groups, dilation),
                # built positionally: `conv_transpose1d_wrapper` reorders them onto conv_transpose_wrapper
                nd_ = len(shape(ins[1])) - 2
                _v = lambda i, d: (_arg(o, i) if _arg(o, i) is not None else d)     # noqa: E731
                at = {"transposed": True, "stride": _v(3, [1] * nd_), "padding": _v(4, [0] * nd_),
                      "output_padding": _v(5, [0] * nd_), "groups": _v(6, 1), "dilation": _v(7, [1] * nd_)}
            x_s, w_s = shape(ins[0]), shape(ins[1])
            nd = len(w_s) - 2
            groups_ = int(at.get("groups", 1))
            if not bool(at.get("transposed", False)) and x_s[1] != w_s[1] * groups_:
                # The weight fixes a convolution's input channels (the op cannot run otherwise);
                # an annotation that makes them a function of a spatial symbol collides with a
                # build value (real-esrgan-x4: 192 channels annotated as an expression that
                # gives 896 at 448 px). Derived from the contract; the collision is named.
                unhandled[f"NOTE conv input channels from the weight ({w_s[1] * groups_}), the "
                          f"annotation says {x_s[1]} - a channel/extent collision in the container"] += 1
                x_s = [x_s[0], w_s[1] * groups_, *x_s[2:]]
            stride = at.get("stride", [1] * nd)
            padding = at.get("padding", [0] * nd)
            dilation = at.get("dilation", [1] * nd)
            transposed = bool(at.get("transposed", False))
            groups = int(at.get("groups", 1))
            # aten::convolution is a lower-precision op for the dtype engine: its float operands
            # are cast to the compute dtype C, and C is the store dtype (`_NBX_COMPUTE_DTYPE`);
            # an fp32 island runs it all in fp32. A compute dtype that is not half leaves the
            # operands at their producers' dtypes.
            C_ = DType.float16 if cdtype == "float16" else (DType.bfloat16 if cdtype == "bfloat16" else DType.float32)
            if uid in contract.fp32_op_uids:
                xd = wd = comp_d = DType.float32
            elif C_ in (DType.float16, DType.bfloat16):
                xd = wd = comp_d = C_
            else:
                xd, wd, comp_d = dt(ins[0]), dt(ins[1]), C_
            if isinstance(tile_factor, tuple) and tile_factor[0] == "chain" and nd == 2 and not transposed:
                # A conv of a band-streamed residual chain (`band_streamed_chain_nbx`): conv2d_wrapper on each band,
                # the band plus its halo rows - one launch set per distinct band input height.
                from nbxtensor.ops.tiling_sizes import residual_chain_bands
                tf_, halo_ = tile_factor[1], tile_factor[2]
                heights = sorted({b[3] - b[2] for b in residual_chain_bands(x_s[2], tf_, halo_)})
                launches = []
                for h_in in heights:
                    launches += LK.conv_launches([x_s[0], x_s[1], h_in, x_s[3]], w_s, stride, padding, dilation,
                                                 transposed, groups, xd, wd, comp_d, conv_band_bytes)
            elif tile_factor is not None and nd == 2 and not transposed:
                # Prism's op-level tiled conv (`tiled_conv2d_spatial`, self-managed: no AMP cast -
                # its per-band conv2d_wrapper narrows and stores at the compute dtype).
                launches = LK.tiled_conv2d_launches(
                    x_s[0], x_s[1], x_s[2], x_s[3], w_s[0], w_s[2], w_s[3], stride[0], stride[1],
                    padding[0], padding[1], dilation[0], dilation[1], groups, dt(ins[0]), dt(ins[1]),
                    C_ if C_ in (DType.float16, DType.bfloat16) else None, conv_band_bytes,
                    tile_factor)
            else:
                launches = LK.conv_launches(x_s, w_s, stride, padding, dilation, transposed, groups,
                                            xd, wd, comp_d, conv_band_bytes, native_bf16=has_native_bf16,
                                            contract_half=contract.safe, output_padding=at.get("output_padding", 0))
        elif kind == "aten::lstm":
            # aten::lstm(input, (h0, c0), params, has_biases, num_layers, dropout, train,
            # bidirectional, batch_first) - `lstm_wrapper`'s signature, the args as built
            a_ = (o.get("attributes") or {}).get("args") or []
            val = lambda i: a_[i].get("value") if i < len(a_) else None
            x_s = shape(ins[0])
            batch_first = bool(val(8))
            if len(x_s) == 2:
                B_, T_, I_ = 1, x_s[0], x_s[1]
            elif batch_first:
                B_, T_, I_ = x_s
            else:
                T_, B_, I_ = x_s
            H_ = shape(ins[1])[-1]
            launches = LK.lstm_launches(B_, T_, I_, H_, int(val(4)), bool(val(7)), dt(ins[0]),
                                        has_native_bf16)
        elif kind in ("aten::_fft_r2c", "aten::_fft_c2r"):
            # _fft_r2c(x, dim, normalization, onesided); _fft_c2r(x, dim, normalization,
            # last_dim_size) - the transform over one dim, every other dim flattened into M
            a_ = (o.get("attributes") or {}).get("args") or []
            x_s = shape(ins[0])
            dims = a_[1].get("value")
            d = (dims[0] if isinstance(dims, list) else dims) % len(x_s)
            M = 1
            for i, e in enumerate(x_s):
                if i != d:
                    M *= e
            if kind == "aten::_fft_r2c":
                launches = LK.dft_r2c_launches(M, x_s[d], bool(a_[3].get("value")), has_native_bf16)
            else:
                launches = LK.dft_c2r_launches(M, x_s[d], int(a_[3].get("value")), has_native_bf16)
        elif kind in ("aten::linear", "aten::matmul"):
            # AMP_FP16 ops: `_wrap_lower_precision` casts the float operands to the compute dtype
            # when it is half (an island's operands are fp32 - `dt` answers that); then
            # `matmul_wrapper` routes by rank (`linear_wrapper` passes the weight transposed).
            a_s, w_s = shape(ins[0]), shape(ins[1])
            b_s = [w_s[1], w_s[0]] if kind == "aten::linear" and len(w_s) == 2 else w_s
            C_ = {"float16": DType.float16, "bfloat16": DType.bfloat16}.get(cdtype)
            ad, bd = dt(ins[0]), dt(ins[1])
            if C_ is not None and not (ad == bd == DType.float32 and uid in contract.fp32_op_uids):
                ad = C_ if ad.name in ("float16", "bfloat16", "float32") else ad
                bd = C_ if bd.name in ("float16", "bfloat16", "float32") else bd
            launches = LK.matmul_launches(a_s, b_s, ad, bd, has_native_bf16, contract_half=contract.safe)
        elif kind == "aten::baddbmm":
            # baddbmm(input, batch1, batch2): an AMP_FP16 op - `_wrap_lower_precision` casts every
            # float operand (the bias included) to a half compute dtype; an fp32 island's operands
            # are fp32 (`dt` answers that); a non-float bias keeps its dtype.
            (_, M, K), (_, _, N) = shape(ins[1]), shape(ins[2])
            C_ = {"float16": DType.float16, "bfloat16": DType.bfloat16}.get(cdtype)
            fl = ("float16", "bfloat16", "float32")
            bd, ad, cd = dt(ins[0]), dt(ins[1]), dt(ins[2])
            if C_ is not None and uid not in contract.fp32_op_uids:
                bd, ad, cd = (C_ if d.name in fl else d for d in (bd, ad, cd))
            launches = LK.baddbmm_launches(M, K, N, ad, cd, bd)
        elif kind in ("aten::stft", "aten::istft"):
            # stft(x, n_fft, hop_length, win_length, window, normalized, onesided, return_complex);
            # istft(x, n_fft, hop_length, win_length, window, ...) - `stft_wrapper` /
            # `istft_wrapper` with the args as built (a 1-D signal / a 2-D spectrum is one row)
            a_ = (o.get("attributes") or {}).get("args") or []
            val = lambda i: a_[i].get("value") if i < len(a_) and isinstance(a_[i], dict) else None
            n_fft = val(1)
            n_fft = int(n_fft[0] if isinstance(n_fft, (list, tuple)) else n_fft)
            x_s = shape(ins[0])
            if kind == "aten::stft":
                lead = 1
                for e in x_s[:-1]:
                    lead *= e
                launches = LK.stft_launches(lead, x_s[-1], n_fft, val(2), val(3), val(6),
                                            has_native_bf16)
            else:
                batch, bins, frames = ([1, *x_s] if len(x_s) == 2 else x_s)[-3:]
                launches = LK.istft_launches(batch, bins, frames, n_fft, has_native_bf16)
        else:
            return None
        return launches


def walked_pairs(walked: Path, model: str, mode: str, rung):
    """{(op uid or None, kernel, key repr)} from a walked census's `<rec>.ops` + `<rec>` files: the
    rung's `<model>.<mode>.r<rung>[.walk].keys`, or - `rung` None, a census taken at the profile's
    own budget (the Mac's 18 GB walks) - `<model>.<mode>[.walk].keys`. A `.probe.` file holds the
    probe request's keys, not the walk's, and is never read here."""
    pairs = set()
    pats = ([f"{model}.{mode}.r{rung}.keys", f"{model}.{mode}.r{rung}.walk.keys"] if rung is not None
            else [f"{model}.{mode}.keys", f"{model}.{mode}.walk.keys"])
    for rec in sorted(p for pat in pats for p in walked.glob(pat)):
        ops = Path(str(rec) + ".ops")
        with_op = set()
        if ops.exists():
            for line in ops.read_text().splitlines():
                op, _, kl = line.partition("\t")
                q_, _, k = kl.partition("::")
                pairs.add((op, q_, k)); with_op.add(kl)
        for kl in rec.read_text().splitlines():
            if kl not in with_op:
                q_, _, k = kl.partition("::")
                pairs.add((None, q_, k))
    # Logs walked before the conv key's fp16 flag was fixed (aaad1c48) carry False for fp16 inputs:
    # read them as the migration re-keyed the table (tools/migrate_conv_fp16_key.py `migrated`).
    import migrate_conv_fp16_key as _MG
    from nbxtensor.ops import autotune_certified as _C
    fixed = set()
    for op, q_, k in pairs:
        m = _MG.migrated(_C.parse_key(k)) if q_ == _MG.KERNEL else None
        fixed.add((op, q_, _C.key_repr(m) if m else k))
    return fixed


def cut_bindings(model: str, comp: str, g: dict, syms: dict, plan: dict) -> list:
    """[(component name to derive, symbol binding)] the plan runs `comp` at: its temporal stream's chunk graphs at
    each chunk length (`plan.component_stream`), its vendor's tiles at each tile extent the request makes
    (`plan.component_tiling[comp]["vendor"]`, `core/module/vendor_tiling.py`), each tile in its stream when the plan
    streams it; the component a vendor runs on its joined tiles at their shape; an engine tile (`tile_bindings`); else the
    component whole at the request."""
    from neurobrix.triton.prism import temporal_stream as _ts
    table = (g.get("symbolic_context") or {}).get("symbols") or {}
    by_name = {v.get("name"): k for k, v in table.items()}
    tilings = plan.get("component_tiling") or {}
    stream = (plan.get("component_stream") or {}).get(comp)
    for tiled in tilings.values():                  # what a vendor runs once on its joined tiles, at their shape
        tail = tiled.get("tail")
        if tail and tail["component"] == comp:
            return [(comp, dict(syms, **{by_name[name]: n for name, n in tail["extents"].items()}))]
    spec = tilings.get(comp)

    def streamed(b, schedule):
        # Every chunk length a request at this rung can run, not this request's alone: the schedule's next chunks
        # are the longest that fit and its last one is the remainder - any length up to that longest - so a request
        # of other frames (the judging request against the census's) meets every shorter next chunk; its first chunk
        # is the shortest exact one, the same for every request.
        t = by_name.get("time")
        sdecl = _ts.load(CACHE / model, comp)
        vc = sdecl.get("vendor_chunks")
        if vc:                                   # the vendor's batches: n, the remainder in the first (n .. 2n-1)
            n = int(vc["length"])
            firsts, nexts = list(range(n, 2 * n)), [n]
        else:
            longest = max([int(n) for n in schedule[1:]] or [0])
            firsts = [int(schedule[0])]
            nexts = [n for n in range(1, longest + 1) if not _ts.broken(sdecl, [int(schedule[0]), n])]
        out = [(f"{comp}{VARIANT}stream_first", dict(b, **{t: f})) for f in firsts]
        out += [(f"{comp}{VARIANT}stream_next", dict(b, **{t: n})) for n in nexts]
        return out

    if isinstance(spec, dict) and spec.get("vendor"):
        decl = _ts.load_vendor_tiling(CACHE / model, comp)
        tile = _ts.vendor_tile_extent(decl)
        steps = dict(zip(["height", "width"], decl["stride"])) if decl["method"] == "ramp_crop" else {}
        per_axis = {}
        for axis, n in tile.items():
            sid = by_name.get(axis)
            full = int(syms[sid])
            if axis in steps:                       # ramp_crop: every position, the last ones cut short
                per_axis[sid] = sorted({min(int(n), full - i) for i in range(0, full, int(steps[axis]))})
            else:                                   # mask_sum: whole tiles only
                per_axis[sid] = [min(int(n), full)]
        bindings = [dict(syms)]
        for sid, vals in per_axis.items():
            bindings = [dict(b, **{sid: v}) for b in bindings for v in vals]
        if spec.get("tile_stream"):
            return [x for b in bindings for x in streamed(b, spec["tile_stream"])]
        return [(comp, b) for b in bindings]
    if stream is not None:
        return streamed(dict(syms), stream["schedule"])
    if comp in tilings:
        return [(comp, b) for b in tile_bindings(g, syms, tilings[comp])]
    return [(comp, syms)]


def tile_bindings(g: dict, syms: dict, spec: dict) -> list:
    """The symbol bindings a component runs at under the plan's COMPONENT tiling (`plan
    .component_tiling[comp]`, the spec the executor builds its `TilingEngine` from): the
    executor tiles the FIRST 4-D/5-D input (`_find_spatial_input`) when `should_tile` says so;
    every spatial tile is padded to tile_size x tile_size (`_extract_tile`), and a temporal tile
    is t_tile frames (edge tiles snapped by position, `_compute_axis_positions`) or the whole
    extent below it. The tile is fed under that input's name, so the runtime resolver binds the
    input's symbols from the tile's shape - so does this."""
    from neurobrix.triton.symbols import SymbolResolver
    table = (g.get("symbolic_context") or {}).get("symbols") or {}
    res = SymbolResolver(g.get("symbolic_context") or {})
    for sid, v in syms.items():
        res._bind(sid, int(v))
    T = g["tensors"]
    for tid in g.get("input_tensor_ids") or [t for t, m in T.items() if m.get("input_name")]:
        ss = T[tid].get("symbolic_shape")
        full = ([res.resolve(d) for d in ss["dims"]] if isinstance(ss, dict) and ss.get("dims")
                else list(T[tid]["shape"]))
        if len(full) in (4, 5):
            break
    else:
        return [syms]
    ts, t_tile = int(spec["tile_size"]), spec.get("t_tile")
    temporal = t_tile is not None and len(full) == 5
    if not (full[-2] > ts or full[-1] > ts or (temporal and full[2] > t_tile)):
        return [syms]
    tile = list(full)
    tile[-2] = tile[-1] = ts
    if temporal:
        tile[2] = min(int(t_tile), full[2])
    prefix = f"{tid}::dim_"
    out = dict(syms)
    for sid, info in table.items():
        src = info.get("source") or ""
        if src.startswith(prefix):
            out[sid] = tile[int(src[len(prefix):])]
    return [out]


def sliced_bindings(model: str, comp: str, syms: dict, plan: dict, unhandled) -> list:
    """[(op uids, binding)] of the stretches the plan runs in slices of a token axis
    (`plan.layer_stream_chunks[comp]`, run by `triton/strategies/chunked_piece.ChunkedPiece`): the
    ops of the stretch's SLICED passes (`plan_region` on the graph the executor runs), at each
    length a slice READS (`slice_reads` over the slice count - the runtime's own split, widened by the stretch's
    halo). A pass
    that does not touch the axis runs once at the request's binding, already derived. One entry
    per binding, its ops every stretch's at it ({op uid: pinned at the accumulator's width}): the
    component is derived once per length (SANA's 40 stretches take 4)."""
    from neurobrix.triton.prism.chunked_region import (
        TokenAxis, plan_region, region_carriers, slice_reads)
    chunks = (plan.get("layer_stream_chunks") or {}).get(comp) or []
    if not chunks:
        return []
    g = runtime_graph(model, comp)
    out: dict = {}
    axes: dict = {}
    for ch in chunks:
        sym = ch["symbol"]
        if sym not in syms:
            unhandled[f"{comp}: sliced stretch {ch['first_op']}..{ch['last_op']}: {sym} unbound"] += 1
            continue
        # the axis in the unit the plan read it in (a window's rows: `chunk["unit"]`, the partitioner's `_axis`)
        unit = int(ch.get("unit") or 1)
        if (sym, unit) not in axes:
            axes[(sym, unit)] = TokenAxis(g, sym, unit)
        ax = axes[(sym, unit)]
        if ch["first_op"] not in ax.index or ch["last_op"] not in ax.index:
            unhandled[f"{comp}: sliced stretch {ch['first_op']}..{ch['last_op']} is not in the "
                      f"graph the executor runs"] += 1
            continue
        lo, hi = ax.index[ch["first_op"]], ax.index[ch["last_op"]]
        rp, why = plan_region(ax, lo, hi, carriers=region_carriers(g, ax.order[lo:hi + 1]))
        if rp is None or len(rp.passes) != int(ch["passes"]):
            unhandled[f"{comp}: sliced stretch {ch['first_op']}..{ch['last_op']} plans "
                      f"{'no pass: ' + why if rp is None else str(len(rp.passes)) + ' passes'} on "
                      f"the graph the executor runs, the plan {ch['passes']}"] += 1
            continue
        # {op uid: pinned} - a contraction's producer on a sliced pass computes its partial at the
        # accumulator's width (`ChunkedPiece._pins_of`); an fp32 partial is unchanged by the pin
        made = {t: u for u in ax.order[lo:hi + 1] for t in (g["ops"][u].get("output_tensor_ids") or ())}
        producers = {made[t] for t in rp.contractions if t in made}
        ops_ = {u: u in producers for cp in rp.passes if cp.chunked for u in cp.ops}
        # counted in the axis' unit as the executor counts it (`ChunkedPiece.run`: rows // unit), a slice runs at the
        # length it READS - its rows plus the stretch's halo, round the axis when it shifts cyclically (`slice_reads`,
        # the executor's own) - and binds the symbol at that length times the unit
        total = int(syms[sym]) // unit
        for length in sorted({n for *_o, _s, n in slice_reads(total, -(-total // int(ch["slice"])), rp.margin,
                                                               getattr(rp, "cyclic", False))}):
            if length != total:
                out.setdefault((sym, length * unit), {}).update(ops_)
    return [(ops_, {**syms, sym: length}) for (sym, length), ops_ in sorted(out.items())]


def plan_tiling(plan: dict, comp: str):
    """(TilingView, {tiled op uid: tile factor}) of a component - the plan's op-level cut as the
    width pass and the tiled launches read it (empty when the component has none)."""
    from neurobrix.triton.prism import runtime_widths as RW_
    ot = (plan.get("op_level_tiling_ops") or {}).get(comp) or {}
    fus = ot.get("fusion_pairs", [])
    til = ot.get("tiled_ops", [])
    view = RW_.TilingView(fusion_convs={f[1]: f[0] for f in fus},
                          tiled_ops=frozenset(t[0] for t in til))
    # A fused upsample->conv streams the same band cut over the upsampled extent - the conv's own
    # input in the graph - so its conv derives through the same tiled launches.
    tiled_tf = {**{f[1]: int(f[2]) for f in fus}, **{t[0]: int(t[1]) for t in til}}
    # A band-streamed residual chain: each of its convs runs on every band (the band plus its halo rows), so each
    # derives at every band input height (`tiling_sizes.residual_chain_bands`, the loop's own geometry).
    tiled_tf.update({u: ("chain", int(tf), int(halo), tuple(uids)) for uids, tf, halo, _h in ot.get("residual_chains", [])
                     for u in uids})
    return view, tiled_tf


class _Shape:
    """A shape the runtime's binder reads (`SymbolResolver.bind_from_inputs` reads `.shape`);
    an array feed also answers `.numpy()`, where the binder reads a value-sourced symbol."""
    def __init__(self, shape):
        self._value = shape if hasattr(shape, "dtype") else None
        self.shape = tuple(int(d) for d in (shape.shape if self._value is not None else shape))

    def numpy(self):
        if self._value is None:
            raise SystemExit("a value-sourced symbol read from a shape-only feed")
        return self._value


def run_at_inputs(model: str, comp: str, cdtype: str, mode: str, inputs: dict, has_native_bf16: bool,
                  sdpa: tuple, unhandled: collections.Counter, tiling=None, tiled_tf=None,
                  decode_kv=None, out_dtypes=None):
    """(launches, {output tensor id: shape}) of one component fed `inputs` {input name: shape}:
    its symbols bound by the RUNTIME's binder from those shapes (`bind_from_inputs`), its keys
    derived, its outputs' shapes resolved at that binding - what the next stage of a flow reads."""
    from neurobrix.triton.symbols import SymbolResolver
    g = raw_graph(model, comp)
    res = SymbolResolver(g.get("symbolic_context") or {})
    feed = {f"input::{k}": _Shape(v) for k, v in inputs.items()}
    res.bind_from_inputs(feed, list(feed), g.get("tensors") or {})
    syms = dict(res.bindings)
    launches = derive_component(model, comp, cdtype, mode, syms, has_native_bf16, *sdpa, unhandled,
                                tiling=tiling, tiled_tf=tiled_tf, decode_kv=decode_kv, out_dtypes=out_dtypes)
    outs = {}
    for ax in [a for grp in value_axes(model, comp, cdtype, mode) for a in grp] + \
            _INERT_AXES[(model, comp, str(cdtype), mode)]:
        if ax.outputs and not ax.refused:
            # the next stage would be fed this output at the build's extent: a value-derived
            # extent crossing a stage boundary is not derived yet - named, never fed as built
            unhandled[f"{comp}: value-derived axis {ax.uid} reaches its outputs "
                      f"{', '.join(ax.outputs)} - a later stage fed from it is not derived"] += 1
    for i, tid in enumerate(g.get("output_tensor_ids") or []):
        meta = g["tensors"].get(tid) or {}
        ss = meta.get("symbolic_shape")
        shp = ([res.resolve(d) for d in ss["dims"]] if isinstance(ss, dict) and ss.get("dims")
               else list(meta["shape"]))
        # the executor stores an output under its name AND its position (`output_<i>`), and the
        # topology's connections use either
        outs[f"output_{i}"] = shp
        if meta.get("output_name"):
            outs[meta["output_name"]] = shp
    return launches, outs


def extent_sites(model: str, topo: dict, defaults: dict, plan: dict, prompt: str = "",
                 audio_path=None, max_tokens_req=None, image_path=None, has_native_bf16: bool = False,
                 sdpa=(0, 1, 1)):
    """The flows' value-derived extents - each site of `census.walk_extent` in the Triton flows -
    as (name, lo, hi, chain) with chain(n) = [(component, {input: shape} | callable of the
    previous stage's outputs)], built from the flows' own functions and bounds."""
    from neurobrix.core.runtime.decode_bound import decode_bound
    from neurobrix.core.runtime_values import require_max_tokens
    comps = {c["name"] for c in plan["components"]}
    flow = topo.get("flow") or {}
    sites = []
    # dual_ar (triton/flow/dual_ar.py `_decode_codes`): the acoustic code grid [1, codebooks, n]
    # through codec.quantizer, whose features feed every later codec stage; n in 1..max_tokens.
    if flow.get("type") == "dual_ar" and "codec.quantizer" in comps:
        mt = decode_bound(require_max_tokens(defaults))
        gq = raw_graph(model, "codec.quantizer")
        cb = gq["tensors"]["input::indices"]["shape"][1]
        later = [st["component"] for st in ((flow.get("audio") or {}).get("stages") or [])[1:]
                 if st.get("component") in comps]

        def chain(n, cb=cb, later=later):
            return [("codec.quantizer", {"indices": [1, cb, n]})] + [
                (c, lambda outs: {"x": next(iter(outs.values()))}) for c in later]
        sites.append(("codec frames", 1, int(mt), chain))
        # The slow model on its KV cache (core/flow/decoder_cache): the prefill over the prompt grid
        # [1, rows, P] (P the prompt column count, the flows' own `dual_ar_prompt_ids` over
        # `tts_llm_token_ids`), then one column per generated position against the cache.
        if "model" in comps:
            from neurobrix.core.flow.audio_utils import (apply_tts_template, dual_ar_ids, dual_ar_prompt_ids,
                                                         tts_llm_token_ids)
            from neurobrix.core.module.tokenizer.contract import facts_of
            from neurobrix.core.module.tokenizer.sp_tokenizer import load_tokenizer_from_path
            root = CACHE / model
            tok = load_tokenizer_from_path(root / "modules" / "tokenizer", None)
            # the flows' own reads: the modality id the container declares (`dual_ar_ids`), the BOS of the
            # tokenizer's contract facts (contract 2.3), never a token name nor a runtime default
            modality_id = dual_ar_ids(json.loads((root / "topology.json").read_text()), defaults, model)[1]
            tpl = defaults.get("tts_prompt_template")
            text_ids = tts_llm_token_ids(tok, apply_tts_template(prompt, tpl), templated=tpl is not None)
            P = len(dual_ar_prompt_ids(text_ids, facts_of(tok, f"{model} census").bos_token_id, modality_id, tok,
                                       voice=None, defaults=defaults))
            gm = json.loads((root / "components" / "model" / "graph.json").read_text())
            rows = gm["tensors"]["input::inp"]["shape"][1]

            sites.extend(_decoder_sites(model, "model", plan, P, mt,
                                        lambda n, rows=rows: {"inp": [1, rows, n]}))
    # autoregressive SNAC codec (triton/flow/autoregressive.py `_run_snac_codec_decoder`): the
    # n generated tokens redistributed into three codebooks by the flow's own function.
    if defaults.get("audio_output_type") == "snac_tokens" and "codec.decoder" in comps:
        from neurobrix.core.flow.audio_utils import redistribute_snac_codes, audio_token_span
        mt = decode_bound(require_max_tokens(defaults))
        start, vocab = audio_token_span(defaults, topo, comps, model)

        def chain(n, start=start, vocab=vocab):
            codes = redistribute_snac_codes([start] * n, start, vocab)
            if codes is None:
                return []
            return [("codec.decoder", {f"c{i}": [1, len(codes[i])] for i in range(3)})]
        sites.append(("codec.decoder audio tokens", 1, int(mt), chain))
    # autoregressive text (triton/flow/autoregressive.py): after the prefill, each decode step runs
    # the LM at ONE position against the KV cache - its length P + 1 .. P + max_tokens, K/V the
    # cache's (the plan's kv_cache: dtype, KV heads), through the interceptor's attention call.
    # An image-AR generation (the VQ image strategy) runs its fixed token count, the LM on
    # [cond, uncond] under guidance, and per step the head once per branch, the codebook embedding
    # and the aligner on one token; the VQ decoder on the whole code sequence at the end.
    if flow.get("type") == "autoregressive_generation" and plan.get("kv_cache") and prompt:
        from neurobrix.core.runtime.decode_bound import decode_bound as _db
        from neurobrix.triton.flow import autoregressive as AR
        gen = flow.get("generation") or {}
        lm = AR.session_lm_name(gen, [c for c in (topo.get("components") or {}) if c in comps])
        P = prompt_tokens(model, prompt)
        image_ar = gen.get("type") == "autoregressive_image"
        B = 2 if image_ar and AR.guidance_cascade(topo, defaults, {}, CACHE / model)[1] else 1
        mt = _db(AR.image_token_count(defaults) if image_ar else
                 max_tokens_req if max_tokens_req is not None else require_max_tokens(defaults))
        kv = plan["kv_cache"]

        def decode(n, lm=lm, kv=kv, B=B):
            return [(lm, {"__decode__": {"len": n, "dtype": kv.get("dtype"), "batch": B,
                                         "heads": kv.get("num_kv_heads")}})]
        reach = _cache_reach(model, lm, plan, P)
        if not image_ar:
            # every prompt length the planned cache can hold, the LM's inputs at n (the bisection finds every
            # key class - the matmul M buckets of the prefill among them); the request derivation keeps the
            # gate prompt's own binding
            _feed = _lm_prompt_feed(model, lm)
            def prefill(n, lm=lm, feed=_feed, kv=kv):
                return [(lm, dict(feed(n), __kv_prefill__={"dtype": kv.get("dtype")}))]
            prefill.row_axis = True
            # a serving session's turns on this cache (`_session_chunks`): its chunks' graph is this site's at the
            # chunk's rows, their attention over the cache derived after it
            prefill.session = {"lm": lm, "feed": _feed, "reach": reach}
            sites.append((f"{lm} prefill (prompt lengths)", 1, max(1, reach - 1), prefill))
        sites.append(("decode KV length", P + 1, max(P + int(mt), reach), decode))
        if image_ar:
            def one(comp, lead):
                """The component's single input at its build shape, the leading dim `lead`."""
                g = raw_graph(model, comp)
                sp = next(t for t in g["tensors"].values() if t.get("input_name"))
                return {sp["input_name"]: [lead, *sp["shape"][1:]]}
            steps = [(gen["head_component"], one(gen["head_component"], 1)),
                     (gen["embed_component"], one(gen["embed_component"], 1)),
                     (gen["aligner_component"], one(gen["aligner_component"], 1)),
                     (gen["decoder_component"], one(gen["decoder_component"], int(mt)))]
            sites.append(("image-AR step and VQ decode", 1, 1, lambda _n, st=steps: st))
    # next_token_diffusion (triton/flow/next_token_diffusion.py `_generate_kv`): the LM prefills
    # the speaker prompt (the flow's own `speaker_prompt_ids`) and, under CFG, a negative context
    # of one token at each speech start; then every step decodes ONE position of the prompt context against
    # its KV cache, P + 1 .. P + max_steps, and every later diffusion step one of the negative, 2 .. max_steps at most.
    if flow.get("type") == "next_token_diffusion" and prompt:
        from types import SimpleNamespace
        from neurobrix.triton.flow import next_token_diffusion as NTD
        from neurobrix.triton.flow.autoregressive import session_kv_params, session_lm_config
        lm = NTD.TritonNextTokenDiffusionEngine.LM
        root = CACHE / model
        tok = container_tokenizer(model)
        P = len(NTD.speaker_prompt_ids(tok, prompt, defaults))
        mt = int(max_tokens_req if max_tokens_req is not None else require_max_tokens(defaults))
        cfg = float(NTD._require_default(defaults, "guidance_scale"))
        gl = json.loads((root / "components" / lm / "graph.json").read_text())
        dim = gl["tensors"]["input::inputs_embeds"]["shape"][-1]
        # The cache the session builds: the plan's (a plan without one is refused by the session's
        # own function, named here as the census row that should hold its keys).
        lmc = session_lm_config(defaults, lm)
        if not plan.get("kv_cache"):
            raise SystemExit(f"{model}: the plan carries no KV cache for {lm} - the session refuses "
                             f"it; the census cannot key a decode the run would not reach")
        from neurobrix.core.config.container_contract import read_fact
        kvp = session_kv_params(SimpleNamespace(**plan["kv_cache"]),
                                read_fact(lmc, "max_position_embeddings", kind=int,
                                          where=f"{model} runtime/defaults.json lm_config"), decode_bound(mt))

        def prefill(n, lm=lm, dim=dim, kvp=kvp):
            return [(lm, {"inputs_embeds": [1, n, dim], "position_ids": [1, n],
                          "__kv_prefill__": {"dtype": kvp["dtype"].name}})]

        def decode(n, lm=lm, kvp=kvp):
            return [(lm, {"__decode__": {"len": n, "dtype": kvp["dtype"].name,
                                         "heads": kvp["num_kv_heads"]}})]
        # every step projects the last hidden, in fp32, on the embedding rows of the valid next tokens
        # (`_generate_kv`: [1, H] @ [H, n_valid], the flow's own `control_token_ids`)
        n_valid = len(NTD.control_token_ids(tok, defaults)[4])
        prefill.flow_launches = decode.flow_launches = _flow_logits(model, lm, (n_valid, dim, "float32"),
                                                                     has_native_bf16)
        sites.append((f"{lm} prompt prefill", P, P, prefill))
        lo = P + 1
        if cfg != 1.0:
            sites.append((f"{lm} negative prefill", 1, 1, prefill))
            lo = 2
        sites.append((f"{lm} decode KV length", lo, P + mt, decode))
    # tts_llm (triton/flow/tts_llm.py): the speech LM on its KV cache - the prefill over the whole
    # context [cond, text, bos] (L0 = cond + text + 1: the conditioning encoder's output length, the
    # flow's own `tts_llm_text_ids`, the BOS speech token), then one position per speech token;
    # CFG runs its uncond context as a second branch of the same cache, batch 1. Its audio is
    # the speech leg's token2wav (topology.flow.speech), which no site here derives.
    if flow.get("type") == "tts_llm" and prompt:
        sites.extend(_tts_llm_sites(model, topo, defaults, plan, prompt, max_tokens_req))
    # vlm (triton/flow/vlm.py, the splice path): the image through the request's own preprocessing,
    # the vision tower on its patch grid (value-bound symbols from the grid itself), then the LM
    # over the WHOLE context every step - the chat-templated prompt around the modality span
    # (`tokenize_around_span`) with the vision tokens spliced in: L0 .. L0 + max_tokens - 1.
    if flow.get("type") == "vlm" and image_path and prompt:
        _new = _vlm_sites(model, topo, defaults, plan, image_path, prompt, max_tokens_req, has_native_bf16, sdpa)
        # the flow's own logits after every LM step (`vlm._compute_logits`: the head's weight, cast to the hidden's
        # dtype, over the last position) - the head component the topology names; a VLM without one ties the
        # embedding, which no container here does: refused by name rather than guessed
        _v = topo["flow"]["vlm"]
        if not _v.get("head_component"):
            raise SystemExit(f"{model}: a VLM with no head component - the tied-embedding logits are not derived")
        _rows = _head_rows(model, None, _v["head_component"])
        _fl = _flow_logits(model, _v["lm_component"], (_rows[0], _rows[1], None), has_native_bf16)
        for _site in _new:
            _site[3].flow_launches = _fl
        sites.extend(_new)
    # encoder_decoder (triton/flow/encoder_decoder.py `_decode_one_window`): the decoder runs ONE
    # token per step on the encoder's frames - its self-attentions through the KV cache (step 1 a
    # prefill of one token, then the cache's 2 .. max_tokens - 1), its cross-attentions native
    # (`decoder_self_attention_plan`, the flow's own split).
    if flow.get("type") == "encoder_decoder":
        sites.extend(_encoder_decoder_sites(model, topo, defaults, plan, has_native_bf16))
    # audio_llm (triton/flow/audio_llm.py): the recording's features through the forward stages
    # (the frontend's own preprocessing choice and fit), their embeddings between the declared
    # prefix and suffix ids, then the language model over the WHOLE context every step - its
    # length from L0 to L0 + max_tokens - 1.
    if flow.get("type") == "audio_llm" and audio_path:
        sites.extend(_audio_llm_sites(model, topo, defaults, plan, audio_path, max_tokens_req,
                                      has_native_bf16, sdpa))
    return sites


def _tts_llm_sites(model, topo, defaults, plan, prompt, max_tokens_req):
    from neurobrix.core.runtime.decode_bound import decode_bound
    from neurobrix.core.runtime_values import require_max_tokens
    from neurobrix.triton.flow.tts_llm import COND_ENCODER, tts_llm_stages, tts_llm_text_ids
    flow = topo.get("flow") or {}
    stages = (flow.get("audio") or flow).get("stages") or []
    _ve, lm_stage = tts_llm_stages(stages)
    if lm_stage is None:
        raise SystemExit(f"{model}: tts_llm flow with no speech-LM stage")
    lm = lm_stage["component"]
    mt = int(decode_bound(max_tokens_req if max_tokens_req is not None else require_max_tokens(defaults)))
    # the conditioning encoder's output length: its graph's output, which must not be symbolic
    gc = raw_graph(model, COND_ENCODER)
    out = gc["tensors"][gc["output_tensor_ids"][0]]
    ss = out.get("symbolic_shape") or {}
    if isinstance(ss, dict) and ss.get("dims") and not isinstance(ss["dims"][1], int):
        raise SystemExit(f"{model}: {COND_ENCODER}'s output length is symbolic ({ss['dims'][1]!r}) - "
                         f"the census cannot read the speech LM's context start from its graph")
    cond_len = int(out["shape"][1])
    text_len = len(tts_llm_text_ids(container_tokenizer(model), prompt, defaults))
    L0 = cond_len + text_len + 1
    gl = raw_graph(model, lm)
    dim = gl["tensors"]["input::inputs_embeds"]["shape"][-1]

    # the speech LM on its KV cache (core/flow/decoder_cache): the prefill over [cond, text, bos],
    # then one position per speech token; the CFG uncond context is a second branch of the same
    # cache, the same lengths at batch 1 - the same keys
    return _decoder_sites(model, lm, plan, L0, mt,
                          lambda n, dim=dim: {"inputs_embeds": [1, n, dim], "position_ids": [1, n]})


class _Stub:
    """The attributes the frontend helpers read from a flow context - nothing else."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _flow_logits(model, lm, rows, has_native_bf16):
    """What a flow launches itself after its LM, every step: its logits - the LM's last position [1, H] times the
    `rows` [V, H] weight transposed, through `matmul_wrapper` (M = 1: the GEMV), the weight cast to the hidden's dtype
    first (`vlm._compute_logits` / `audio_llm._compute_logits` `_proj`, `next_token_diffusion._generate_kv` in fp32) -
    keyed at the dtypes the LM's step gives its output. `rows`: (V, H, the dtype both operands take, or None for the
    LM output's own). A chain carries it as `flow_launches`; the extent loop asks it after the LM's derivation."""
    from nbxtensor.ops import launch_keys as _LK
    from nbxtensor import DType
    out_tid = raw_graph(model, lm)["output_tensor_ids"][0]
    V, H, fixed = rows

    def launches(comp, dts):
        if comp != lm:
            return []
        dt = DType[fixed] if fixed else DType[dts[out_tid]]
        return [(None, q_, key) for q_, key in _LK.mm_launches(1, int(H), int(V), dt, dt, has_native_bf16)]
    return launches


def _head_rows(model, _unused, head):
    """(V, H) of the weight a flow's logits read from a head component: its first 2-D parameter, the flow's own rule
    (it projects on the head executor's first 2-D weight)."""
    g = raw_graph(model, head)
    for t, m in g["tensors"].items():
        shp = m.get("shape") or []
        if t.startswith("param::") and len(shp) == 2:
            return int(shp[0]), int(shp[1])
    raise SystemExit(f"{model}: {head} holds no 2-D weight - the flow's logits have nothing to read")


def _encoder_decoder_sites(model, topo, defaults, plan, has_native_bf16):
    from neurobrix.core.flow.decoder_kv import decoder_self_attention_plan
    from neurobrix.core.runtime.decode_bound import decode_bound
    stages = (topo.get("flow") or {}).get("stages") or []
    enc = next((st["component"] for st in stages if st.get("execution") == "forward"), None)
    dec = next((st["component"] for st in stages if st.get("execution") == "autoregressive"), None)
    if not enc or not dec:
        return []
    kvp = decoder_self_attention_plan(runtime_graph(model, dec))
    if kvp is None or not (kvp["arange_uids"] or kvp.get("position_slice_uids")):
        return []                 # the flow's recompute path: the whole sequence every step
    ge = raw_graph(model, enc)
    frames = ge["tensors"][ge["output_tensor_ids"][0]]["shape"]      # the window's encoder frames
    gd = raw_graph(model, dec)["tensors"]
    ids_in = next(k[len("input::"):] for k in gd if k.startswith("input::") and "ids" in k)
    enc_in = next(k[len("input::"):] for k in gd if k.startswith("input::") and k != f"input::{ids_in}")
    dtype = {c["name"]: c["dtype"] for c in plan["components"]}[dec]
    mt = decode_bound(defaults.get("max_tokens"))
    self_uids = set(kvp["self_attn_uids"])

    def step(n):
        kv = ({"prefill": True, "uids": self_uids} if n == 1 else
              {"len": n, "dtype": dtype, "heads": kvp["num_heads"], "uids": self_uids})
        return [(dec, {ids_in: [1, 1], enc_in: list(frames), "__kv__": kv})]
    dec_stage = next(st for st in stages if st.get("component") == dec)
    if dec_stage.get("logits_source", "embed_weight_tied") == "embed_weight_tied":
        # the flow's weight-tied logits (triton/flow/encoder_decoder.py `_compute_logits`): the last position's hidden
        # state [1, H] @ the token embedding transposed, through `mm` - at M = 1, the GEMV; the embedding by the flow's
        # own rule (`tied_embedding_name`), both operands at the dtypes the decoder's step gives them
        from nbxtensor.ops import launch_keys as _LK
        from nbxtensor import DType
        from neurobrix.triton.flow.encoder_decoder import tied_embedding_name
        gdec = raw_graph(model, dec)
        params = {t[len("param::"):]: m.get("shape") for t, m in gdec["tensors"].items() if t.startswith("param::")}
        emb = tied_embedding_name(params)
        out_tid = gdec["output_tensor_ids"][0]

        def logits(comp, dts):
            if comp != dec or emb is None:
                return []
            V, H = params[emb]
            return [(None, q_, key) for q_, key in _LK.mm_launches(1, int(H), int(V), DType[dts[out_tid]],
                                                                    DType[dts[f"param::{emb}"]], has_native_bf16)]
        step.flow_launches = logits
    return [(f"{dec} self-attention KV length", 1, int(mt) - 1, step)]


def vlm_contract(model: str, topo: dict):
    """The vlm flow's contract, by the flow's own detection (`TritonVLMEngine.execute`, in its
    order) on the graphs' declared inputs: "staged" when the vision graph declares
    `input::all_pixel_values` (`_execute_staged_splice`), "masked" when the LM graph declares
    `input::image_pos_masks` (`_execute_mrope_masked_splice`), else "splice" (the legacy splice
    path); None when the topology names no vision or LM component."""
    v = (topo.get("flow") or {}).get("vlm") or {}
    vis, lm = v.get("vision_component"), v.get("lm_component")
    g = lambda c: raw_graph(model, c)
    if vis and "input::all_pixel_values" in g(vis)["tensors"]:
        return "staged"
    if lm and "input::image_pos_masks" in g(lm)["tensors"]:
        return "masked"
    return "splice" if vis and lm else None


def vlm_runs(model: str, topo: dict) -> set:
    """The components a vlm image+text request runs, per contract: the vision tower, its
    projection when the contract has one, the LM. The logits are the flow's own projection of
    the last position (`_compute_logits`: one row through `matmul_wrapper`), never the head
    component's graph; the audio and generative legs run only on their own requests."""
    v = topo["flow"]["vlm"]
    c = vlm_contract(model, topo)
    runs = {v["vision_component"], v["lm_component"]}
    if c in ("staged", "masked"):
        runs.add(v["vision_projection_component"])
    return runs


def vlm_legs_not_derived(request: list, args) -> list:
    """The legs of a vlm request the sites do not derive (`TritonVLMEngine.execute`'s branches
    other than image+text): an audio recording, the image-generation / speech leg selected by
    `global.mode`, a request with no image. Each is counted by name by `derive_keys`."""
    legs = []
    if "--audio" in request:
        legs.append("an audio recording")
    if getattr(args, "mode", None) in ("image", "audio"):
        legs.append(f"the '{args.mode}' leg")
    if not getattr(args, "input_image", None):
        legs.append("a request with no image")
    return legs


def _vlm_flow_stub(model: str):
    """The attributes the vlm flow's id builders read (`ctx.modules["tokenizer"]`, the request's
    resolved variables): the container's tokenizer, no request override of the template."""
    return _Stub(ctx=_Stub(modules={"tokenizer": container_tokenizer(model)},
                           variable_resolver=_Stub(resolved={})))


def _vlm_sites(model, topo, defaults, plan, image_path, prompt, max_tokens_req, has_native_bf16=False,
               sdpa=(0, 1, 1)):
    contract = vlm_contract(model, topo)
    if contract == "staged":
        return _vlm_staged_sites(model, topo, defaults, plan, image_path, prompt, max_tokens_req,
                                 has_native_bf16, sdpa)
    if contract == "masked":
        return _vlm_masked_sites(model, topo, defaults, plan, image_path, prompt, max_tokens_req,
                                 has_native_bf16, sdpa)
    if contract != "splice":
        return []
    import numpy as np
    from neurobrix.core.module.vision.input_processor import prepare_image_inputs
    from neurobrix.core.runtime.decode_bound import decode_bound
    from neurobrix.triton.flow.vlm import tokenize_around_span
    v = topo["flow"]["vlm"]
    vis, lm = v["vision_component"], v["lm_component"]
    in_cfg = v.get("input") or {}
    ins = prepare_image_inputs(topo, model, str(image_path), CACHE / model)
    pix = ins[in_cfg.get("image_variable", "global.pixel_values")]
    grid = np.asarray(ins[in_cfg.get("grid_variable", "global.image_grid_thw")])
    dtypes = {c["name"]: c["dtype"] for c in plan["components"]}
    step = (vis, {"hidden_states": list(pix.shape), "grid_thw": grid})
    _l, outs = run_at_inputs(model, vis, dtypes[vis], "triton", step[1], has_native_bf16, sdpa,
                             collections.Counter())
    emb = outs["output_0"]
    n_modal = int(emb[-2]) if len(emb) >= 2 else int(emb[0])
    t, h, w_ = (int(x) for x in grid.reshape(-1)[:3])
    merge = int(v["spatial_merge_size"])
    if n_modal != t * (h // merge) * (w_ // merge):
        raise SystemExit(f"{model}: the vision tower gives {n_modal} tokens, the grid "
                         f"{t}x{h}x{w_} / {merge} names {t * (h // merge) * (w_ // merge)}")
    pre, suf = tokenize_around_span(container_tokenizer(model), prompt, v["image_token_id"], "image")
    L0 = len(pre) + n_modal + len(suf)
    gl = raw_graph(model, lm)["tensors"]
    H = gl["input::inputs_embeds"]["shape"][-1]
    ds = sorted((k[len("input::"):] for k in gl if k.startswith("input::deepstack_visual_embeds.")),
                key=lambda n: int(n.rsplit(".", 1)[1]))
    mask_rank = len((gl.get("input::visual_pos_masks") or {}).get("shape") or [])
    mt = decode_bound(max_tokens_req if max_tokens_req is not None else defaults.get("max_tokens"))

    def feed(n):
        inputs = {"inputs_embeds": [1, n, H], "position_ids": [3, 1, n]}
        if mask_rank:
            inputs["visual_pos_masks"] = [1, n] if mask_rank == 2 else [1, n, H]
        for i, name in enumerate(ds):
            inputs[name] = outs[f"output_{i + 1}"]
        return inputs
    return [("vision tower", 1, 1, lambda _n, st=[step]: st),
            *_decoder_sites(model, lm, plan, L0, mt, feed)]


def _cache_reach(model, lm, plan, L0):
    """The longest context a request can reach on this class: the plan's `session_reach` - what a serving session
    holds in the room this plan sized its cache from, within the decoder's declared window (Prism,
    `_compute_kv_cache_plan`) - and, for a decoder whose state declares no window, the planned run cache
    (`max_cache_len`), said. The census keys every prompt length up to it: a request's prompt is any length, not
    the gate's (the Mac, 2026-10-19: TinyLlama at 31 tokens missed M_BUCKET=31; the Dell, 2026-11-08: at ~530 and
    ~900 tokens it missed M_BUCKET=672 / 1152 - the reach was the gate request's 640-position cache, not the
    2 048 a session holds). Never below the gate request's own context `L0`."""
    kv = plan.get("kv_cache") or {}
    reach = int(kv.get("session_reach") or 0) or int(kv.get("max_cache_len") or 0)
    if reach <= 0:
        raise SystemExit(f"{model}: the plan's KV cache for {lm} names neither a session reach nor a max_cache_len - "
                         f"the census cannot bound the prompt lengths it keys")
    if not kv.get("session_reach"):
        print(f"[census] {model}: {lm}'s KV state declares no window (no session reach): prompt lengths keyed up to "
              f"the planned run cache {reach}", file=sys.stderr)
    return max(int(L0), reach)


def _decoder_sites(model, lm, plan, L0, mt, feed, batch=1):
    """The two sites of a decoder on its KV cache (core/flow/decoder_cache, step 3): the PREFILL over the
    context - every length from the gate request's own `L0` up to what the planned cache holds
    (`_cache_reach`; the flow's own inputs through `feed`, the attention through the interceptor's prefill,
    `__kv_prefill__`; the bisection finds every key class, the matmul M buckets among them) - then every
    DECODE step at ONE position against the cache, its length L0 + 1 up to the cache's reach, K/V the
    cache's (the plan's dtype and KV heads). A plan without the cache is refused by name: the flow's opener
    refuses it too (`lm_facts.decoder_cache_from_plan`), and a census cannot key a decode the run would not
    reach."""
    kv = plan.get("kv_cache")
    if not kv:
        raise SystemExit(f"{model}: the plan carries no KV cache for {lm} - the flow refuses it "
                         f"(lm_facts.decoder_cache_from_plan); the census cannot key its decode")
    reach = _cache_reach(model, lm, plan, L0)
    def prefill(n, lm=lm, feed=feed, kv=kv):
        return [(lm, dict(feed(n), __kv_prefill__={"dtype": kv.get("dtype")}))]
    prefill.row_axis = True        # n is a row count of the LM's GEMMs: the launcher's row breakpoints band it
    def decode(n, lm=lm, kv=kv, batch=batch):
        return [(lm, {"__decode__": {"len": n, "dtype": kv.get("dtype"), "batch": batch,
                                     "heads": kv.get("num_kv_heads")}})]
    # from ONE token: a prompt shorter than the gate's is a request too (a chat template's shortest turn)
    sites = [(f"{lm} prefill (prompt lengths)", 1, max(L0, reach - 1), prefill)]
    if reach > L0:
        sites.append((f"{lm} decode KV length", L0 + 1, reach, decode))
    return sites


def _lm_prompt_feed(model, lm):
    """{input name: shape at n prompt tokens} of a text LM: every declared graph input at the request's batch
    of one - a 2-D input [1, n] (ids, positions), a 3-D one [1, n, hidden]. Read from the graph, no name."""
    tensors = raw_graph(model, lm).get("tensors") or {}
    spec = {k[len("input::"):]: list((v or {}).get("shape") or []) for k, v in tensors.items() if k.startswith("input::")}
    def feed(n):
        out = {}
        for name, shape in spec.items():
            if len(shape) == 2:
                out[name] = [1, n]
            elif len(shape) == 3:
                out[name] = [1, n, int(shape[2])]
            else:
                out[name] = shape
        return out
    return feed


def _vlm_context_site(model, lm, plan, L0, mt, feed):
    """The LM's sites of a vlm decode on its KV cache: the prefill over the templated prompt (`L0`
    positions) and one decode position per generated token (`_decoder_sites`)."""
    return _decoder_sites(model, lm, plan, L0, mt, feed)


def _vlm_masked_sites(model, topo, defaults, plan, image_path, prompt, max_tokens_req, has_native_bf16=False,
                      sdpa=(0, 1, 1)):
    """The M-RoPE masked-splice contract (`TritonVLMEngine._execute_mrope_masked_splice`), image
    request: the vision tower on the processor's patch grid, the projection on the tower's rows
    (`vis_out.reshape(-1, D)`), the ids by the flow's own `_build_masked_splice_ids`, then the LM
    over the whole context every step with the six splice inputs as the flow builds them -
    rank-3 M-RoPE positions (`_build_mrope_positions_np`), the two [1, S, H] masks, the projected
    image rows and the audio's one-row zero stub."""
    import numpy as np
    from neurobrix.core.module.vision.input_processor import prepare_image_inputs
    from neurobrix.core.runtime.decode_bound import decode_bound
    from neurobrix.triton.flow.vlm import TritonVLMEngine as E
    v = topo["flow"]["vlm"]
    vis, vproj, lm = v["vision_component"], v["vision_projection_component"], v["lm_component"]
    merge = int(v["spatial_merge_size"])
    in_cfg = v.get("input") or {}
    ins = prepare_image_inputs(topo, model, str(image_path), CACHE / model)
    pix = ins[in_cfg.get("image_variable", "global.pixel_values")]
    grid = np.asarray(ins[in_cfg.get("grid_variable", "global.image_grid_thw")])
    dtypes = {c["name"]: c["dtype"] for c in plan["components"]}
    vstep = (vis, {"hidden_states": list(pix.shape), "grid_thw": grid})
    _l, vouts = run_at_inputs(model, vis, dtypes[vis], "triton", vstep[1], has_native_bf16, sdpa,
                              collections.Counter())
    vo = vouts["output_0"]
    rows = 1
    for d in vo[:-1]:
        rows *= int(d)
    pstep = (vproj, {"image_embeds": [rows, int(vo[-1])]})
    _l, pouts = run_at_inputs(model, vproj, dtypes[vproj], "triton", pstep[1], has_native_bf16, sdpa,
                              collections.Counter())
    po = pouts["output_0"]
    n_img = 1
    for d in po[:-1]:
        n_img *= int(d)
    t, h, w_ = (int(x) for x in grid.reshape(-1)[:3])
    if n_img != t * (h // merge) * (w_ // merge):
        raise SystemExit(f"{model}: the visual chain gives {n_img} tokens, the grid "
                         f"{t}x{h}x{w_} / {merge} names {t * (h // merge) * (w_ // merge)}")
    ids, img_span, aud_span = E._build_masked_splice_ids(
        _vlm_flow_stub(model), str(prompt), v, v.get("preprocessing") or {},
        v.get("audio_preprocessing") or {}, n_img, 0, False)
    L0 = len(ids)
    base, _next = E._build_mrope_positions_np(
        E._mrope_segments(L0, img_span, aud_span, (t, h // merge, w_ // merge)))
    gl = raw_graph(model, lm)["tensors"]
    H = gl["input::inputs_embeds"]["shape"][-1]
    mt = decode_bound(max_tokens_req if max_tokens_req is not None else defaults.get("max_tokens"))

    def feed(n):
        return {"inputs_embeds": [1, n, H], "position_ids": [*base.shape[:-1], n],
                "image_pos_masks": [1, n, H], "audio_pos_masks": [1, n, H],
                "image_embeds": [n_img, int(po[-1])], "audio_embeds": [1, H]}
    return [("vision tower and projection", 1, 1, lambda _n, st=[vstep, pstep]: st),
            *_vlm_context_site(model, lm, plan, L0, mt, feed)]


def _vlm_staged_sites(model, topo, defaults, plan, image_path, prompt, max_tokens_req, has_native_bf16=False,
                      sdpa=(0, 1, 1)):
    """The staged-splice contract (`TritonVLMEngine._execute_staged_splice`), image request: the
    vision tower on the processor's three outputs, the projection on the tower's hidden states
    with the same `tgt_sizes`, the ids by the flow's own `_tokenize_with_placeholder_run`, then
    the LM over the whole context every step - plain [1, S] positions, the two [1, S, H] masks,
    the projected rows and the audio's one-row zero stub."""
    import numpy as np
    from neurobrix.core.module.vision.input_processor import prepare_image_inputs
    from neurobrix.core.runtime.decode_bound import decode_bound
    from neurobrix.triton.flow.vlm import TritonVLMEngine as E
    v = topo["flow"]["vlm"]
    vis, proj, lm = v["vision_component"], v["vision_projection_component"], v["lm_component"]
    pre = v.get("preprocessing") or {}
    ins = prepare_image_inputs(topo, model, str(image_path), CACHE / model)
    names = ("all_pixel_values", "patch_attention_mask", "tgt_sizes")     # the flow's own feeds
    missing = [n for n in names if f"global.{n}" not in ins]
    if missing:
        raise SystemExit(f"{model}: the image processor produced no {missing} - the staged "
                         f"flow refuses the request")
    tgt = np.asarray(ins["global.tgt_sizes"])
    dtypes = {c["name"]: c["dtype"] for c in plan["components"]}
    vstep = (vis, {n: np.asarray(ins[f"global.{n}"]) for n in names})
    _l, vouts = run_at_inputs(model, vis, dtypes[vis], "triton", vstep[1], has_native_bf16, sdpa,
                              collections.Counter())
    pstep = (proj, {"x": vouts["output_0"], "tgt_sizes": tgt})
    _l, pouts = run_at_inputs(model, proj, dtypes[proj], "triton", pstep[1], has_native_bf16, sdpa,
                              collections.Counter())
    po = pouts["output_0"]
    n_modal = 1
    for d in po[:-1]:
        n_modal *= int(d)
    ids, _lo, _hi = E._tokenize_with_placeholder_run(
        _vlm_flow_stub(model), str(prompt), "image",
        (pre.get("image_start_token_id"), pre.get("image_end_token_id")), pre.get("unk_token_id"),
        n_modal)
    L0 = len(ids)
    gl = raw_graph(model, lm)["tensors"]
    H = gl["input::inputs_embeds"]["shape"][-1]
    mt = decode_bound(max_tokens_req if max_tokens_req is not None else defaults.get("max_tokens"))

    def feed(n):
        return {"inputs_embeds": [1, n, H], "position_ids": [1, n],
                "visual_pos_masks": [1, n, H], "audio_pos_masks": [1, n, H],
                "vision_hidden_states": [n_modal, int(po[-1])], "audio_hidden_states": [1, H]}
    return [("vision tower and projection", 1, 1, lambda _n, st=[vstep, pstep]: st),
            *_vlm_context_site(model, lm, plan, L0, mt, feed)]


def _audio_llm_sites(model, topo, defaults, plan, audio_path, max_tokens_req, has_native_bf16=False,
                     sdpa=(0, 1, 1)):
    from neurobrix.core.flow.audio_utils import get_component_input_shape
    from neurobrix.core.module.audio.mel_dsp import extract_features_np, fixed_window_mels
    from neurobrix.core.runtime.decode_bound import decode_bound
    from neurobrix.triton import audio_frontend as AF
    root = CACHE / model
    flow = topo.get("flow") or {}
    audio = flow.get("audio") or {}
    stages = audio.get("stages") or []
    fwd = [st["component"] for st in stages if st.get("execution", "forward") != "autoregressive"]
    lm = next(st["component"] for st in stages if st.get("execution") == "autoregressive")
    graph = lambda c: json.loads((root / "components" / c / "graph.json").read_text())
    ctx = _Stub(executors={fwd[0]: _Stub(_dag=graph(fwd[0]))}, nbx_path_str=str(root))
    input_shape = get_component_input_shape(ctx, fwd[0])   # the one reader both branches import
    prep = AF.resolve_preprocessing((audio.get("input") or {}).get("preprocessing"), input_shape)
    cfg = AF._model_config_path(ctx)
    wins = None
    if prep == "mel_spectrogram" and os.environ.get("NBX_DISABLE_STT_CHUNKING") != "1":
        wins = fixed_window_mels(str(audio_path), Path(cfg), input_shape)
    feats = (AF.fit_features(wins[0][None], input_shape, prep) if wins is not None
             else AF.fit_features(extract_features_np(prep, str(audio_path), Path(cfg), input_shape),
                                  input_shape, prep))
    n_win = len(wins) if wins is not None else 1
    variable = (audio.get("input") or {}).get("variable", "global.input_features")
    conns = topo.get("connections") or []

    def feeds(comp, produced):
        """{input name: shape} of `comp` from the topology's connections: the features variable,
        a previous stage's named output, a length scalar."""
        out = {}
        for c in conns:
            src, dst = c.get("from", ""), c.get("to", "")
            if not dst.startswith(comp + "."):
                continue
            inp = dst[len(comp) + 1:]
            if src in (variable, variable.split(".")[-1], "global." + variable.split(".")[-1]):
                out[inp] = list(feats.shape)
            elif src in produced:
                # the flow's frame pooling to the target's feature width (`pooled_frames_shape`)
                from neurobrix.triton.flow.audio_llm import pooled_frames_shape
                tg = graph(comp)
                tfeat = next((sp["shape"][-1] for sp in tg["tensors"].values()
                              if sp.get("input_name") == inp and len(sp.get("shape", [])) >= 3), None)
                out[inp] = (pooled_frames_shape(produced[src], tfeat) if tfeat else None) or produced[src]
            elif src.endswith("length") or "length" in inp:
                out[inp] = [1]
        return out

    # The forward stages once (every window has the same fitted shape), fed through the topology's
    # connections; their last output gives the embeddings count per window.
    sites = []
    produced = {}
    fwd_steps = []
    for comp in fwd:
        fwd_steps.append((comp, feeds(comp, produced)))
        _l, outs = run_at_inputs(model, comp, {c["name"]: c["dtype"] for c in plan["components"]}[comp],
                                 "triton", fwd_steps[-1][1], has_native_bf16, sdpa, collections.Counter())
        for name, shp in outs.items():
            produced[f"{comp}.{name}"] = shp
    last_out = next(iter(v for k, v in produced.items() if k.startswith(fwd[-1] + ".")))
    A = int(last_out[1]) * n_win
    dim = int(last_out[-1])
    L0 = len(defaults.get("stt_prefix_ids", [1])) + A + len(defaults.get("stt_suffix_ids", []))
    mt = decode_bound(max_tokens_req if max_tokens_req is not None else defaults.get("max_tokens"))
    sites.append(("audio forward stages", 1, 1, lambda _n, st=list(fwd_steps): st))
    # the LM on its KV cache (core/flow/decoder_cache): the prefill over the context, then one
    # position per generated token
    sites.extend(_decoder_sites(model, lm, plan, L0, mt,
                                lambda n, dim=dim: {"inputs_embeds": [1, n, dim], "position_ids": [1, n]}))
    return sites


def derive_extents(model, mode, topo, defaults, plan, has_native_bf16, sdpa, unhandled, prompt="",
                   audio_path=None, max_tokens_req=None, image_path=None):
    """Every key class of every value-derived extent, by the census's own bisection
    (`census.bisect_extent`) over the derived keys - nothing runs."""
    from neurobrix.kernels import census as _census
    dtypes = {c["name"]: c["dtype"] for c in plan["components"]}
    found = set()
    for name, lo, hi, chain in extent_sites(model, topo, defaults, plan, prompt, audio_path,
                                            max_tokens_req, image_path, has_native_bf16, sdpa):
        seen = {}

        def at(n):
            if n not in seen:
                keys = set()
                outs = None
                for comp, feed in chain(n):
                    view, tiled_tf = plan_tiling(plan, comp)
                    if isinstance(feed, dict) and "__decode__" in feed:
                        # one position: every batch / sequence symbol at 1, the cache's K and V
                        from nbxtensor import DType
                        g = raw_graph(model, comp)
                        d = dict(feed["__decode__"])
                        syms = {sid: (int(d.get("batch") or 1) if i.get("name") == "batch" else 1)
                                for sid, i in ((g.get("symbolic_context") or {})
                                               .get("symbols") or {}).items()}
                        d["dtype"] = DType[str(d["dtype"]).replace("torch.", "")]
                        _dts = {}
                        launches = derive_component(model, comp, dtypes[comp], mode, syms,
                                                    has_native_bf16, *sdpa, unhandled, tiling=view,
                                                    tiled_tf=tiled_tf, decode_kv=d, out_dtypes=_dts)
                        keys |= set(launches)
                        _fl = getattr(chain, "flow_launches", None)
                        if _fl is not None:
                            keys |= set(_fl(comp, _dts))
                        continue
                    inputs = dict(feed(outs) if callable(feed) else feed)
                    kv = inputs.pop("__kv__", None)
                    pre = inputs.pop("__kv_prefill__", None)
                    if pre:
                        # the session's prefill through the KV interceptor, the cache's dtype when the plan names it
                        kv = {"prefill": True, **({"dtype": pre["dtype"]} if pre.get("dtype") else {})}
                    if kv is not None and "dtype" in kv:
                        from nbxtensor import DType
                        kv = dict(kv, dtype=DType[str(kv["dtype"]).replace("torch.", "")])
                    _dts = {}
                    launches, outs = run_at_inputs(model, comp, dtypes[comp], mode, inputs,
                                                   has_native_bf16, sdpa, unhandled, tiling=view,
                                                   tiled_tf=tiled_tf, decode_kv=kv, out_dtypes=_dts)
                    keys |= set(launches)
                    # what the FLOW launches itself after this component, at this step (`flow_launches`: the
                    # weight-tied logits of an encoder-decoder), read from the component's runtime dtypes
                    _fl = getattr(chain, "flow_launches", None)
                    if _fl is not None:
                        keys |= set(_fl(comp, _dts))
                found.update(keys)
                seen[n] = frozenset((q_, k) for _u, q_, k in keys)
            return seen[n]
        # The launcher's own row breakpoints (kernels/launch_keys.row_breakpoints: the GEMV bound, every M bucket, the
        # matrix unit's take-over) split the extent into bands where the key set is a step function; the bisection
        # runs band by band. Over the whole extent alone it took the empty set at both ends for one class and missed
        # the keyed prompt lengths in between (TinyLlama, 2026-10-19).
        from nbxtensor.ops import launch_keys as _LK
        bps = _LK.row_breakpoints(lo, hi) if getattr(chain, "row_axis", False) else []
        points = sorted({int(lo), int(hi)} | {p for p in bps if lo < p < hi} | {p - 1 for p in bps if lo < p - 1 < hi})
        for a_, b_ in zip(points, points[1:]):
            _census.bisect_extent(a_, b_, at)
        if len(points) == 1:
            at(points[0])
        print(f"[derived] extent {name} {lo}..{hi}: {len(set(seen.values()))} key class(es) "
              f"in {len(seen)} derivation(s)")
        if getattr(chain, "session", None):
            keys, record = _session_chunks(model, mode, plan, defaults, chain.session, dtypes[chain.session["lm"]],
                                           has_native_bf16, sdpa, unhandled)
            found.update(keys)
            SESSION_CHUNKS[mode] = record
    return found


#: the session-chunk record of the derivation that just ran, per mode (`_session_chunks`), read by `_derive_job`
SESSION_CHUNKS: dict = {}


def _chunk_at(model, mode, lm, cdtype, feed, n, has_native_bf16, sdpa, unhandled):
    """The launches of a session chunk's whole graph at `n` rows. A chunk attends over whole pages
    (`kv_cache._prefill_over_pages`): its Q, K and V are not aligned to the cache's dtype as a one-pass prefill's are,
    and the attention answers in Q's dtype, so the ops downstream read what the graph wrote - derived with no cache
    dtype named (`_cache_reads`), never the one-pass prefill's keys at the same rows."""
    # no op-level tiling and no flow launches, as the one-pass site passes them: a session's language model has no
    # tiled op (convolutions) and no launch of its flow after it (an encoder-decoder's tied logits)
    launches, _ = run_at_inputs(model, lm, cdtype, mode, dict(feed(n)), has_native_bf16, sdpa, unhandled,
                                decode_kv={"prefill": True})
    return frozenset(launches)


def _continued_at(model, mode, lm, cdtype, feed, n, keys_len, has_native_bf16, sdpa, unhandled):
    """The launches of a session chunk of `n` rows attending over `keys_len` cached keys gathered as whole pages
    (`_op_launches`, decode_kv `continued`): the attention calls only, at the chunk's own input shapes."""
    launches, _ = run_at_inputs(model, lm, cdtype, mode, dict(feed(n)), has_native_bf16, sdpa, unhandled,
                                decode_kv={"prefill": True, "continued": int(keys_len)})
    return frozenset(launches)


def _session_chunks(model, mode, plan, defaults, session, cdtype, has_native_bf16, sdpa, unhandled):
    """A serving session's prefill chunks on the plan's cache (docs/design/prism_kv.md §5bis): (the keys its turns
    form, the record Prism prices its chunk candidates from - `kernels/census_table.chunks_path`).

    The page is the session cache's (`core/state/price.paged_cache_params`, the plan's cache geometry and dtype); the
    keys past a turn's cached prefix are gathered as whole pages, Tk = pages x page, one page up to the session's reach.
    - The plan's chunk C (`KVCachePlan.prefill_chunk`): every chunk has C rows - its graph derived at C as a chunk
      runs it (`_chunk_at`), its attention keyed at every whole-page Tk from C (an empty cache) to the reach.
    - No chunk planned: every candidate's chunk at every whole-page Tk - the keys whose certification lets Prism
      choose C (a turn running its own rows in one chunk crosses every length with every Tk: not derived, said below).
    - The record, for every candidate (`price.prefill_chunk_candidates`): the graph's keys at its rows (attention
      apart) and its attention at every Tk, each with its op count and the certified file dtype it is served from."""
    from neurobrix.core.config.loader import get_vendor_config
    from neurobrix.core.state import price as P
    from neurobrix.kernels import census as _census
    from neurobrix.triton.kernels.autotune_certify import census_tuners
    from nbxtensor.device import device_files
    from nbxtensor.dtype.itemsize import itemsize as _nbx_itemsize
    from nbxtensor import tuning as _tuning
    AC = _tuning.certified()
    _tiles = _tuning.tiling_sizes().PAGED_DECODE_TILE_CANDIDATES
    _prof = device_files().in_force() or {}
    _vmem = _prof.get("memory") or {}
    if ("state_page_granule_bytes" not in _vmem or "async_release" not in _vmem) and _prof.get("_vendor") and _prof.get("_profile"):
        _vmem = get_vendor_config(_prof["_vendor"], _prof["_profile"]).get("memory")
    kv = plan["kv_cache"]
    lm, feed, reach = session["lm"], session["feed"], int(session["reach"])
    page, _ = P.paged_cache_params(int(kv["num_kv_heads"]), int(kv["k_head_dim"]), int(kv["v_head_dim"]),
                                   str(kv["dtype"]).replace("torch.", ""), _vmem,
                                   int(kv["memory_bytes"]), _tiles, _nbx_itemsize)
    pages = -(-reach // page)
    cont = {}
    whole = {}

    sdpa_uids = {u for u, o in runtime_graph(model, lm)["ops"].items() if o.get("op_type") in _SDPA_KINDS}

    def graph_at(n):
        """A chunk's launches at `n` rows but its attention (derived over the cache's pages, `over_pages`)."""
        if n not in whole:
            whole[n] = frozenset(t for t in _chunk_at(model, mode, lm, cdtype, feed, n, has_native_bf16, sdpa,
                                                      unhandled) if t[0] not in sdpa_uids)
        return whole[n]

    def cont_at(n, j):
        if (n, j) not in cont:
            cont[(n, j)] = _continued_at(model, mode, lm, cdtype, feed, n, j * page, has_native_bf16, sdpa,
                                         unhandled)
        return cont[(n, j)]

    def over_pages(n, j_lo):
        """{j: launches} of a chunk of n rows at every whole-page key length j x page, j_lo .. pages, by the census's
        bisection (an unevaluated j between two equal evaluated ones has their keys)."""
        seen = {}

        def at_j(j):
            if j not in seen:
                seen[j] = frozenset((q_, k) for _u, q_, k in cont_at(n, j))
            return seen[j]
        _census.bisect_extent(j_lo, pages, at_j)
        done = sorted(seen)
        return {j: cont_at(n, max(d for d in done if d <= j)) for j in range(j_lo, pages + 1)}

    keys = set()
    C = kv.get("prefill_chunk")
    cands_rows = [c for c in P.prefill_chunk_candidates(page, P.session_prefill_rows(defaults)) if c <= reach]
    # The chunk sizes a session's turns can run: the plan's C, or - none chosen yet - every candidate, the keys whose
    # certification lets Prism choose one (triton/prism/prefill_chunk.py). A turn with no chunk planned runs its own rows
    # in one chunk: those keys cross every turn length with every whole-page key length (measured 2026-11-08: +841
    # keys on TinyLlama, +1 169 on deepseek-moe-16b-chat; Qwen3-30B-A3B's ~442 pages x ~400 row classes on each of the
    # class's rungs did not finish in 50 minutes) - not derived, so such a turn under certified-only names its key.
    for c in ([int(C)] if C else cands_rows):
        keys |= graph_at(c)
        for launches in over_pages(c, c // page).values():
            keys |= set(launches)
    what = (f"C={C}" if C else f"no chunk planned, the candidates {cands_rows}") + \
        f": {pages} page(s) of key length"
    # the record Prism prices the candidates from
    tuners = {}

    def file_dtype(q_, key):
        if q_ not in tuners:
            tuners.update(census_tuners([q_]))
        return AC.output_dtype(tuners.get(q_), key)

    def grouped(launches):
        by = collections.Counter((q_, AC.key_repr(k)) for _u, q_, k in launches)
        keyof = {(q_, AC.key_repr(k)): k for _u, q_, k in launches}
        return [[q_, kt, file_dtype(q_, keyof[(q_, kt)]), n] for (q_, kt), n in sorted(by.items())]

    cands = []
    for c in cands_rows:
        graph = sorted(graph_at(c), key=repr)
        attn = []
        for j, launches in over_pages(c, c // page).items():
            attn += [[j * page, *row] for row in grouped(launches)]
        cands.append({"rows": c, "graph": grouped(graph), "attention": attn})
    print(f"[derived] session chunks {lm}: page {page}, reach {reach}, {what}; {len(cont)} attention derivation(s), "
          f"{len(cands)} candidate(s) recorded", flush=True)
    from neurobrix.kernels.census_table import container_sha
    record = {"model": model, "container": container_sha(CACHE / model), "mode": mode, "page_tokens": page,
              "reach": reach, "prefill_chunk": C, "candidates": cands}
    return keys, record


def derive_keys(model: str, hardware: str, mode: str, rung, request: list):
    """The (op uid, kernel, key) triples one request forms at one rung and mode - DERIVED from the
    plan record and the graphs, never executed - with the plan, the prompt's token count and the
    items the derivation cannot place yet (`unhandled`, a Counter: a model with any is not derived)."""
    from neurobrix.triton.prism.loader import load_profile
    from nbxtensor.ops import autotune_certified as C
    from neurobrix.triton import census as _triton_census
    from types import SimpleNamespace
    a = SimpleNamespace(model=model, hardware=hardware, mode=mode)
    plan = plan_record(a.model, request, a.mode, a.hardware, rung)
    prof = load_profile(a.hardware)
    _triton_census._bind_target(a.hardware, None)     # the vendor ladders the keys are bucketed with
    P = None
    unhandled: collections.Counter = collections.Counter()
    derived = set()
    from nbxtensor import tuning
    from neurobrix.triton.dtype import declare_hardware_profile
    declare_hardware_profile(prof)
    _budget = tuning.sdpa_math_budget(0)
    budget = _budget.scores_budget_bytes or 0
    min_rows, max_chunks = _budget.min_chunk_rows, _budget.max_chunks
    topo = json.loads((CACHE / a.model / "topology.json").read_text())
    flow = topo.get("flow") or {}
    gen = flow.get("generation") or {}
    # The autoregressive text flow (triton/flow/autoregressive.py): the LM component runs the
    # prefill over the prompt's tokens; the HEAD component runs on the last position only -
    # `TritonTextStrategy.get_logits` selects hidden[:, T-1] before `_head.run` - so its sequence
    # symbol is 1. Both names are the topology's own (`lm_component`, `head_component`).
    autoregressive_text = flow.get("type") == "autoregressive_generation"
    head = gen.get("head_component", "lm_head") if autoregressive_text else None
    lm_batch, runs = 1, None
    if autoregressive_text:
        P = prompt_tokens(a.model, request[request.index("--prompt") + 1])
        if gen.get("type") == "autoregressive_image":
            # the image strategy runs the LM on [cond, uncond] under guidance, and only the
            # components its generation names (the understanding tower never runs)
            from neurobrix.triton.flow import autoregressive as AR_
            _d = json.loads((CACHE / a.model / "runtime" / "defaults.json").read_text())
            lm_batch = 2 if AR_.guidance_cascade(json.loads((CACHE / a.model / "topology.json").read_text()), _d, {},
                                                 CACHE / a.model)[1] else 1
            runs = {gen[k] for k in ("lm_component", "head_component", "embed_component",
                                     "aligner_component", "decoder_component") if gen.get(k)}
    # Every other flow: the component's symbols as Prism binds them for THIS request - the run's own
    # InputConfig (`run.request_input_config`, from the request parsed by the CLI's own parser)
    # through `ActivationProfiler.build_symbol_map` at the request (no placement floor).
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    from neurobrix.triton.prism.profiler import ActivationProfiler
    if "op_level_tiling_ops" not in plan:
        raise SystemExit("the plan record names no per-op tiling (`op_level_tiling_ops`): this "
                         "tree's --explain-plan predates it, and the widths need the plan's cut")
    manifest = json.loads((CACHE / a.model / "manifest.json").read_text())
    args = create_parser().parse_args(["run", "--model", a.model, *request, MODE_FLAGS[a.mode],
                                       "--hardware", a.hardware])
    ic = request_input_config(args, manifest, manifest.get("family"), CACHE / a.model)
    if plan.get("cfg_split_components"):
        # The plan runs these components' guidance branches one pass each (`ExecutionPlan.
        # cfg_split_components`): their launches are at one branch's batch, as the plan priced them.
        import dataclasses as _dc
        ic = _dc.replace(ic, flow=ic.flow.split_guidance(plan["cfg_split_components"]))
    if flow.get("type") == "rnnt":
        # the rnnt flow executes its forward stages' graphs; the greedy decoder and the joint run from their
        # weights one step at a time, outside their graphs - their launches are derived below (`derive_keys`)
        runs = {st["component"] for st in ((flow.get("audio") or {}).get("stages") or [])
                if st.get("execution", "forward") == "forward"}
    if flow.get("type") == "vlm" and vlm_contract(a.model, topo) is not None:
        runs = vlm_runs(a.model, topo)
        # The sites derive the image+text request; every other leg the flow takes is counted by
        # name, never derived as if it were that request (`execute`: an audio recording, the
        # image-generation and speech legs on `global.mode`, a request with no image).
        for leg in vlm_legs_not_derived(request, args):
            unhandled[f"vlm {vlm_contract(a.model, topo)} contract: {leg} (not yet derived)"] += 1
    _prompt = args.prompt or ""                              # the parser's answer: the LAST --prompt
    _defaults = json.loads((CACHE / a.model / "runtime" / "defaults.json").read_text()) \
        if (CACHE / a.model / "runtime" / "defaults.json").exists() else {}
    # A component an extent site drives is derived at every class of that extent, not at the
    # plan's one binding (which binds a value-derived axis to its build).
    _audio = (REPO / request[request.index("--audio") + 1]) if "--audio" in request else None
    _mt_req = args.max_tokens if getattr(args, "max_tokens", None) is not None else None
    _image = getattr(args, "input_image", None)
    covered = {comp for _n, lo, _h, chain in extent_sites(a.model, topo, _defaults, plan, _prompt,
                                                           _audio, _mt_req, _image, prof.has_native_bf16,
                                                           (budget, min_rows, max_chunks))
               for comp, _f in chain(lo)
               if not (isinstance(_f, dict) and "__decode__" in _f)}   # decode ADDS to the prefill
    for c in plan["components"]:
        comp = c["name"]
        if comp in covered or (runs is not None and comp not in runs):
            continue
        g = json.loads((CACHE / a.model / "components" / comp / "graph.json").read_text())
        table = (g.get("symbolic_context") or {}).get("symbols") or {}
        syms = {}
        if autoregressive_text:
            for sid, info in table.items():
                name = info.get("name")
                if name == "batch":
                    syms[sid] = 1 if comp == head else lm_batch
                elif name in ("seq_len", "sequence_length"):
                    syms[sid] = 1 if comp == head else P
                else:
                    unhandled[f"{comp}: symbol {sid} '{name}' has no binding yet"] += 1
        else:
            bound = ActivationProfiler(g).build_symbol_map(ic, placement_floor=False)
            for sid, info in table.items():
                if bound.get(sid) is not None:
                    syms[sid] = int(bound[sid])
                else:
                    unhandled[f"{comp}: symbol {sid} '{info.get('name')}' unbound by the plan's map"] += 1
            # The flow's per-component bindings (CFG batch, the encoders' tokenized length, the
            # denoiser's text axis, a FLUX denoiser's packed inputs) are IN this map: the request's
            # InputConfig carries `triton.prism.flow_bindings.FlowBindings`, the plan's own rules.
        if len(syms) < len(((g.get("symbolic_context") or {}).get("symbols") or {})):
            continue
        for comp_v, b in cut_bindings(a.model, comp, g, syms, plan):
            # A temporal stream's chunks run on piece executors that carry no op-level tiling (the plan's op-level
            # cut was sized on the clip's whole extent; the chunk is priced and run untiled): derived untiled too.
            view, tiled_tf = plan_tiling({} if VARIANT in comp_v else plan, comp)
            for uid, q_, key in derive_component(a.model, comp_v, c["dtype"], a.mode, b,
                                                prof.has_native_bf16, budget, min_rows, max_chunks,
                                                unhandled, tiling=view, tiled_tf=tiled_tf):
                derived.add((uid, q_, C.key_repr(key)))
            # A stretch the plan runs in slices of a token axis (`layer_stream_chunks`): its sliced
            # passes' ops launch at each slice's length, not the request's.
            for ops_, b_ in sliced_bindings(a.model, comp, b, plan, unhandled):
                for uid, q_, key in derive_component(a.model, comp, c["dtype"], a.mode, b_,
                                                    prof.has_native_bf16, budget, min_rows,
                                                    max_chunks, unhandled, tiling=view,
                                                    tiled_tf=tiled_tf,
                                                    pins=frozenset(u for u, p in ops_.items() if p)):
                    if uid in ops_:
                        derived.add((uid, q_, C.key_repr(key)))
    defaults = json.loads((CACHE / a.model / "runtime" / "defaults.json").read_text()) \
        if (CACHE / a.model / "runtime" / "defaults.json").exists() else {}
    for uid, q_, key in derive_extents(a.model, a.mode, topo, defaults, plan, prof.has_native_bf16,
                                       (budget, min_rows, max_chunks), unhandled, prompt=_prompt,
                                       audio_path=_audio, max_tokens_req=_mt_req,
                                       image_path=_image):
        derived.add((uid, q_, C.key_repr(key)))
    if flow.get("type") == "rnnt":
        # the greedy decoder's LSTM runs through `lstm_wrapper` directly, one step at a time in
        # float32 (`TritonRNNTEngine._run_lstm_np`: [T=1, B=1, I], the weights cast once) - its
        # launches outside any op, its geometry the component's own built lstm
        from nbxtensor.ops import launch_keys as LK_
        from nbxtensor import DType as _Dt
        for st in (flow.get("audio") or {}).get("stages") or []:
            if st.get("execution") != "rnnt_greedy":
                continue
            g = runtime_graph(a.model, st["component"])
            for o in (g.get("ops") or {}).values():
                if o.get("op_type") != "aten::lstm":
                    continue
                ins_ = o.get("input_tensor_ids") or []
                args_ = (o.get("attributes") or {}).get("args") or []
                I_ = g["tensors"][ins_[0]]["shape"][-1]
                H_ = g["tensors"][ins_[1]]["shape"][-1]
                for q_, key in LK_.lstm_launches(1, 1, I_, H_, int(args_[4].get("value")),
                                                 bool(args_[7].get("value")), _Dt.float32,
                                                 prof.has_native_bf16):
                    derived.add((None, q_, C.key_repr(key)))
        # the joint network runs one encoder frame beside one predictor frame on the device through `linear_wrapper`
        # (`TritonRNNTEngine._run_joint`: float32, one row): a launch per projection, the [N, K] weights its graph
        # transposes (`aten::t`), each a [1, K] x [K, N] product
        for st in (flow.get("audio") or {}).get("stages") or []:
            if st.get("execution") != "rnnt_joint":
                continue
            g = runtime_graph(a.model, st["component"])
            for o in (g.get("ops") or {}).values():
                w_ = g["tensors"][(o.get("input_tensor_ids") or [None])[0]]["shape"] \
                    if o.get("op_type") == "aten::t" else None
                if not w_ or len(w_) != 2:
                    continue
                for q_, key in LK_.matmul_launches([1, w_[1]], [w_[1], w_[0]], _Dt.float32, _Dt.float32,
                                                   prof.has_native_bf16):
                    derived.add((None, q_, C.key_repr(key)))
    return derived, plan, P, unhandled


def compare(a) -> int:
    from container_request import derived_request
    request = derived_request(a.model)
    rung = None if a.rung == "profile" else int(a.rung)
    derived, plan, P, unhandled = derive_keys(a.model, a.hardware, a.mode, rung, request)
    walked = walked_pairs(Path(a.walked), a.model, a.mode, rung)
    w_keys = {(q_, k) for _, q_, k in walked}
    d_keys = {(q_, k) for _, q_, k in derived}
    w_op = {p for p in walked if p[0] is not None}
    print(f"[derived] {a.model} {a.mode} r{a.rung}: prompt {P} tokens; plan {plan['strategy']}, "
          f"components {[(c['name'], c['dtype']) for c in plan['components']]}")
    print(f"[derived] KEYS  walked {len(w_keys)} derived {len(d_keys)}: reproduced {len(w_keys & d_keys)}, "
          f"missed {len(w_keys - d_keys)}, extra {len(d_keys - w_keys)}")
    print(f"[derived] PAIRS walked-with-op {len(w_op)}: reproduced {len(w_op & derived)}, "
          f"missed {len(w_op - derived)}")
    for q_, k in sorted(w_keys - d_keys)[:20]:
        print(f"   MISSED {q_.split('.')[-1]} {k}")
    for q_, k in sorted(d_keys - w_keys)[:20]:
        print(f"   EXTRA  {q_.split('.')[-1]} {k}")
    for why, n in unhandled.most_common():
        print(f"   {'PLACED' if why.startswith(KEYLESS) else 'NOT YET'}: {n:4d} x {why}")
    return 0


#: where this run's tiling probes land (`table --logs`): a path the record never carries (`_norm_logs`)
_LOGS: list = []


def _norm_logs(obj):
    """`obj` with this run's logs directory written `<logs>`: a plan or a request that names a probe's input names
    it under whichever --logs the census was given, and the scope compares what was derived, not where."""
    import json as _j
    text = _j.dumps(obj, sort_keys=True, default=str)
    for d in _LOGS:
        text = text.replace(d, "<logs>")
    return _j.loads(text)


#: The plan record's fields priced FROM THE EXPLAINING PROCESS ITSELF: `host_footprint` holds its `resident` term,
#: what the planning process holds when Prism prices, "passed in measured" (triton/prism/host_footprint.py) - it
#: moves from one explanation to the next (TinyLlama, 2026-10-22: 171 057 152 then 171 933 696 bytes). The
#: derivation reads none of them (tests/unit/census/test_the_census_scope_is_what_the_rows_are_derived_from.py
#: derives with them removed), so the digest leaves them out; any other field of the record is hashed.
ROOM_FIELDS = ("host_footprint",)


def _plan_digest(plan=None, refused: str = "") -> str:
    """The hash of one derivation's plan record - or of the refusal that stood in its place."""
    import census_inputs as CI
    if refused:
        return "refused:" + CI.digest(_norm_logs(refused))
    return CI.digest(_norm_logs({k: v for k, v in plan.items() if k not in ROOM_FIELDS}))


def _job_id(mode, ri, req, rung) -> str:
    import census_inputs as CI
    return f"{mode}|{ri}|r{rung}|{CI.digest(_norm_logs(list(req)))}"


def _derive_job(args):
    """One (mode, request, rung) derivation in a worker: ("ok", (derived, unhandled), inputs), or the refusal by
    name with its inputs - `inputs` what the derivation was derived FROM (census_inputs: the plan's hash, the
    code it executed, the files it read)."""
    import census_inputs as CI
    model, hw, mode, rung, req = args
    CI.reset()
    SESSION_CHUNKS.clear()
    try:
        derived, plan, _P, unhandled = derive_keys(model, hw, mode, rung, req)
    except PlanRefused as e:
        return ("plan_refused", str(e), {"plan": _plan_digest(refused=str(e)), **CI.take()})
    except SystemExit as e:
        return ("system_exit", str(e), {"plan": _plan_digest(refused=str(e)), **CI.take()})
    return ("ok", (list(derived), collections.Counter(unhandled), SESSION_CHUNKS.get(mode)),
            {"plan": _plan_digest(plan), **CI.take()})


def _plan_job(args) -> str:
    """One derivation's plan digest, explained again in the current tree (the scope's plan check)."""
    model, hw, mode, rung, req = args
    try:
        return _plan_digest(plan_record(model, req, mode, hw, rung))
    except PlanRefused as e:
        return _plan_digest(refused=str(e))
    except SystemExit as e:
        return _plan_digest(refused=str(e))


def _plan_digests(model, hw, jobs) -> list:
    """The plan digest of every (mode, request, rung) job, in order: the first explained alone and priced (the
    explaining subprocess's peak resident size, `RUSAGE_CHILDREN`), the rest as many at a time as the cores and the
    free memory hold (`_workers_memory_holds`)."""
    import resource
    from concurrent.futures import ThreadPoolExecutor
    args = [(model, hw, mode, rung, req) for mode, _ri, req, rung in jobs]
    if not args:
        return []
    first = _plan_job(args[0])
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak = int(peak) if sys.platform == "darwin" else int(peak) * 1024
    workers = _workers_memory_holds(len(args) - 1, peak, hw)
    with _host_hold(HOLDS, max(1, workers) * peak), ThreadPoolExecutor(max(1, workers)) as ex:
        return [first] + list(ex.map(_plan_job, args[1:]))


def _moved(model, hw, rec, container, jobs) -> str:
    """Why `model`'s rows must be derived again - '' when its record says they are what this tree would derive:
    the same container, the same jobs, no executed unit of code and no read file moved, the same plan per job."""
    import census_inputs as CI
    if rec is None:
        return "no input record"
    if rec.get("roots") != CI.recorded_roots():
        return f"recorded under the roots {rec.get('roots')}, this tree records {CI.recorded_roots()}"
    if rec.get("container") != container:
        return f"container {rec.get('container')} -> {container}"
    ids = [_job_id(*j) for j in jobs]
    if sorted(ids) != sorted(rec.get("jobs") or {}):
        return "its (mode, request, rung) jobs changed"
    why = CI.static_move(rec)
    if why:
        return why
    for jid, dig in zip(ids, _plan_digests(model, hw, jobs)):
        if rec["jobs"][jid] != dig:
            return f"plan {jid.rsplit('|', 1)[0]} moved"
    return ""


def _derive_job_priced(args):
    """`_derive_job` in a fresh worker, with that worker's own peak resident size: what one worker of this model costs
    (the interpreter, the imports and one derivation), measured where it is spent."""
    return _derive_job(args), _peak_rss_bytes()


def _peak_rss_bytes() -> int:
    """This process's peak resident size (`getrusage`: bytes on darwin, KiB on Linux)."""
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


#: how often, at most, a model's running derivation workers wait before the room is asked again
ROOM_EVERY_S = 30

HOLDS = None   # the holds ledger the gate schedulers share (`table --holds`); None: the census holds the machine alone


def _held_by_others(holds) -> int:
    """Host bytes the gate cells of the shared ledger reserve: each `hold_c<card>` "<pid> <bytes>" names its cell's
    need (`gate_sched.pick_gate`); a hold naming no bytes (a card held by a certifier) reserves none. A reservation
    is counted whole even where its cell already resides in the free memory read beside it: the census errs on
    fewer workers. Another census's `hold_host_<pid>` is NOT subtracted: its workers already sit in the free memory
    read beside it, and counting both made eight census writers starve each other to one worker apiece (the cband
    census, 2026-10-23 05:28: Qwen3-Coder's 14 derivations one at a time, where 13 ran at once the evening before).
    The gates count it (`gate_sched.others_reserved`) - a cell admitted beside a census is what the hold protects."""
    if holds is None:
        return 0
    total = 0
    for f in Path(holds).glob("hold_c*"):
        try:
            parts = f.read_text().split()
        except FileNotFoundError:
            continue
        if (len(parts) >= 2 and parts[0].isdigit() and parts[0] != str(os.getpid()) and parts[1].isdigit()
                and _alive(int(parts[0]))):
            total += int(parts[1])
    return total


def _alive(pid: int) -> bool:
    """Whether the process a hold names still runs: a holder killed before it removed its hold (a census writer
    stopped by signal, 2026-10-23 07:46) reserves nothing."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _host_hold:
    """The census's own reservation in the ledger while its workers run (`hold_host_<pid>`: "<pid> <bytes>"), so a
    gate scheduler admitting a cell counts it (`gate_sched.others_reserved`); removed on every exit."""

    def __init__(self, holds, nbytes: int):
        self.f = None if holds is None else Path(holds) / f"hold_host_{os.getpid()}"
        self.nbytes = int(nbytes)

    def __enter__(self):
        if self.f is not None:
            self.f.write_text(f"{os.getpid()} {self.nbytes}\n")
        return self

    def set(self, nbytes: int) -> None:
        """The reservation moved with the workers running."""
        if int(nbytes) != self.nbytes:
            self.nbytes = int(nbytes)
            self.__enter__()

    def __exit__(self, *exc):
        if self.f is not None:
            self.f.unlink(missing_ok=True)
        return False


def _machine_cores(hw: str) -> int:
    """The compute threads of the machine the workers run on, as the census's hardware profile `hw` declares them
    (`cpu.compute_threads`: the performance cores of a hybrid CPU, else the physical cores - rule 1, the profile is the
    machine's identity card): never `os.cpu_count()`, which counts the hyper-threads (80 on the rack's 40 cores).
    A profile without its CPU is refused by name. Read from the profile the census was GIVEN, never detected: the
    detection behind `load_default_profile` opens a driver context on every visible card, and a derivation, cardless
    by construction, held 306 MiB on each of the rack's four cards for over an hour (2026-11-08 16:37, two Qwen3-30B
    tables: the device suite refused every card as busy)."""
    from neurobrix.triton.prism.loader import load_profile
    cpu = getattr(load_profile(hw), "cpu", None)
    if cpu is None:
        raise RuntimeError("derived census: this machine's hardware profile declares no cpu: section, so the workers "
                           "have no core count - regenerate the profile (rule 1: no count read from the machine)")
    return int(cpu.compute_threads)


def _workers_memory_holds(n_jobs: int, worker_bytes: int, hw: str, running: int = 0) -> int:
    """How many derivation workers the machine holds at once: the cores (`_machine_cores`, the profile's), and the free host
    memory read as Prism reads it (`nbxtensor.backend.host_memory`, rounded DOWN to the memory ladder's rung,
    `memory_budget.rung_down_mb`) over what one worker measured it takes (`worker_bytes`). A derivation holds a whole
    graph: on 24 GB of unified memory the cores were no memory bound, and the census started a worker per core until
    the Mac panicked three times (2026-10-20 00:27, 00:42, 00:54, WindowServer watchdog, 21 swap files). Unread
    memory runs one derivation at a time.
    The cores are those the machine is not already running on (`os.getloadavg`, the last minute): eight census
    processes each starting a worker per core held ~300 derivations on 48 cores, and mochi's plans outran their
    explanation's timeout (2026-10-22 17:3x, the c1norms census).
    The free memory is what the gate cells sharing the ledger have not reserved (`_held_by_others`): a census
    started beside a gate saw the memory a just-admitted Qwen3-30B had reserved but not yet taken, and the kernel
    killed the cell (2026-10-23 00:10:30, 247 GiB held).
    `running`: workers of this model already started - the answer is then how many MORE to start (none is a valid
    answer), their memory counted as not yet taken whatever its age (a young worker has not grown to its peak in
    the free figure; a grown one is counted twice: the error is fewer workers). Asked again as the room moves: a
    pool sized once at the start of Qwen3-Coder, while a gate held 207 GiB, ran its 13 derivations one at a time
    for hours after the gate had ended (2026-10-23 21:34 -> 23:10)."""
    from nbxtensor.backend.host_memory import memory_state
    from neurobrix.triton.prism.memory_budget import rung_down_mb
    cores = max(0 if running else 1, _machine_cores(hw) - int(os.getloadavg()[0]))
    state = memory_state()
    free = state.available_mb
    if free is None or worker_bytes <= 0:
        return 0 if running else 1
    # the gate cells' reservations are claims on the machine's WHOLE memory, part of which they already hold inside
    # the free figure read here: the room is the free memory, bounded by what the reservations leave of the total -
    # subtracting them from the free memory too counted every running cell twice, and a census beside a gate ran
    # Qwen3-30B's 20 derivations one at a time into its 3 h timeout (2026-10-23 09:50 -> 12:25, 47 of 98 tables)
    room = rung_down_mb(free) << 20
    if getattr(state, "total_mb", None):              # unread on a host that does not report it: the free alone
        # within the share of the host the gate scheduler lets its cells hold (`regression_matrix.HOST_SHARE`: the
        # rest is the kernel's, the page cache's and the cells' own over-run), less the reservations: a census that
        # used the whole of total - reservations left Qwen3-Coder's admitted 133 GiB cell no margin and the kernel
        # killed it (2026-10-23 20:46, 242 GiB held)
        from regression_matrix import HOST_SHARE
        total = int(state.total_mb) << 20
        room = min(room, int(total * HOST_SHARE) - _held_by_others(HOLDS))
    held = max(0, room - running * worker_bytes) // worker_bytes
    more = min(n_jobs, cores, held)
    return max(1, more) if running == 0 else max(0, more)


_PROGRESS = {"file": None, "label": "", "last": 0.0}
#: how often, at most, a running census writes its progress to its record (the red line of work 2: every 10 min)
PROGRESS_EVERY_S = 600


def _note(msg: str, force: bool = False) -> None:
    """One line of progress, end or failure in the census's record (`table --record`, the campaign journal): forced
    for a model written, the end or a failure; otherwise at most every PROGRESS_EVERY_S seconds."""
    import time
    f = _PROGRESS["file"]
    if f is None:
        return
    now = time.time()
    if not force and now - _PROGRESS["last"] < PROGRESS_EVERY_S:
        return
    _PROGRESS["last"] = now
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    with open(f, "a") as fh:
        fh.write(f"census {_PROGRESS['label']} {msg} {stamp}\n")


def _run_fresh(ctx, fn, arg):
    """`fn(arg)` in a fresh process of `ctx`, its result through a pipe - no pool, so no pool thread holds a lock while
    a worker is forked (a `Pool(1, maxtasksperchild=1)` replaced its worker from its handler thread and a forked
    child hung on the queue's lock: the census's own test froze in two suites, 2026-10-23)."""
    parent, child = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_fresh_child, args=(child, fn, arg))
    p.start()
    child.close()
    try:
        ok, value = parent.recv()
    finally:
        p.join()
    if not ok:
        raise value
    return value


def _fresh_child(conn, fn, arg):
    try:
        conn.send((True, fn(arg)))
    except BaseException as e:          # carried to the parent and raised there, by name
        conn.send((False, e))
    finally:
        conn.close()


def _derive_jobs(model, hw, jobs, start_method=None):
    """The results of `jobs` in their order. Jobs run ONE at a time, each in a fresh worker that reports its own peak
    resident size, until one DERIVES (a refusal measures nothing: Qwen3-30B's first job, refused, priced a worker at
    67 MB, the Mac, 2026-10-20 01:50); the largest peak seen prices one worker of THIS model. The rest run in workers,
    as many as the cores AND the free memory hold (`_workers_memory_holds`), asked again before every start and
    at least every ROOM_EVERY_S while they run, so a room that frees mid-model is used. The workers start the PLATFORM's way
    (multiprocessing's default: fork on Linux, spawn on macOS, where a fork after the Objective-C runtime started
    crashes the child): `derive_keys` binds the hardware profile itself on every call."""
    args = [(model, hw, mode, rung, req) for mode, _ri, req, rung in jobs]
    import multiprocessing as _mp
    ctx = _mp.get_context(start_method)
    results, worker_bytes, i = [], 0, 0
    while i < len(args):                                    # a fresh process per job: its peak is that job's
        res, peak = _run_fresh(ctx, _derive_job_priced, args[i])
        results.append(res)
        worker_bytes = max(worker_bytes, peak)
        i += 1
        _note(f"{model}: {i}/{len(args)} derivation(s)")
        if res[0] == "ok":
            break
    rest = args[i:]
    if not rest:
        return results
    from multiprocessing.connection import wait as _wait
    running, done, nxt = {}, {}, 0                    # pipe -> (job index, process); index -> result
    try:
        with _host_hold(HOLDS, 0) as hold:
            while nxt < len(rest) or running:
                # the room asked again before every start, and at least every ROOM_EVERY_S while workers run
                more = _workers_memory_holds(len(rest) - nxt, worker_bytes, hw, running=len(running)) if nxt < len(rest) else 0
                for _ in range(more):
                    parent, child = ctx.Pipe(duplex=False)
                    proc = ctx.Process(target=_fresh_child, args=(child, _derive_job, rest[nxt]))
                    proc.start()
                    child.close()
                    running[parent] = (nxt, proc)
                    nxt += 1
                hold.set(len(running) * worker_bytes)
                if more:                                # said when workers start, not as each ends
                    shown = len(running)
                    print(f"[derive] {model}: {len(args)} derivation(s), {i} measured alone, {shown} running now, "
                          f"{len(rest) - nxt} waiting (cores, free memory at its rung, one worker measured at "
                          f"{worker_bytes >> 20} MB; the room asked again as it moves)", flush=True)
                for conn in _wait(list(running), timeout=ROOM_EVERY_S):
                    j, proc = running.pop(conn)
                    ok, value = conn.recv()
                    proc.join()
                    conn.close()
                    if not ok:
                        raise value
                    done[j] = value
                    _note(f"{model}: {i + len(done)}/{len(args)} derivation(s)")
    finally:
        for conn, (_j, proc) in running.items():      # a job that failed stops the model: its siblings with it
            proc.kill()
            proc.join()
            conn.close()
    results.extend(done[j] for j in range(len(rest)))
    return results


def table(a) -> int:
    """THE census table of the profile's memory class, DERIVED (the owner's red line: the census is a
    derivation from graph.json + the profile through the launcher's key functions, never an execution).
    Per model: the census's own requests (its derived request and the family's tiling probe,
    `certified_census.census_requests` / `_tiling_probe`), every served Triton mode, every rung of the
    class's ladder (`rungs_for`); its rows replace the model's rows (`census_table.replace_model`), each
    row the census's own form, its `tool` column naming the derivation. A model the derivation cannot
    place completely (any `unhandled` item) writes NOTHING and is said by name with its items: a partial
    table would certify a partial model. A plan the solver refuses at a rung below the class's top, or
    for the probe, is no key there (the census's own rule); at the top rung it refuses the model."""
    import certified_census as CC
    from neurobrix.kernels import census_table as T
    global HOLDS
    HOLDS = a.holds
    print(f"[derived holds] host memory shared through the holds ledger {a.holds}" if a.holds else
          "[derived holds] no holds ledger (--holds): the census reserves no host memory and counts no one's", flush=True)
    hw = a.hardware
    cls = CC.census_memory_class(hw)
    rungs = CC.rungs_for(hw) if a.rungs == "ladder" else [int(x) for x in a.rungs.split(",") if x.strip()]
    modes = [m for m in a.modes.split(",") if m]
    models = [m.strip() for m in a.models.split(",")]
    # Every input refused BY NAME before anything is derived (the tools audit, 2026-09-29): an empty
    # --modes or --rungs derived no row and wrote each named model's rows as none.
    for what, got in (("--modes", modes), ("--rungs", rungs)):
        if not got:
            raise SystemExit(f"{what} {getattr(a, what[2:])!r}: nothing - a derivation over no {what[2:]} "
                             f"forms no key")
    if not a.models.strip() or any(not m for m in models):
        raise SystemExit(f"--models {a.models!r}: an empty name")
    absent = [m for m in models if not (CACHE / m / "manifest.json").exists()]
    if absent:
        raise SystemExit(f"--models: not in the cache {CACHE}: {', '.join(absent)}")
    vendor, profile = a.table.split("/", 1)
    path = T.table_path(vendor, profile, cls)
    # A census without its hardware profile is a setup error, never Prism's verdict on a model: every model would
    # read as "does not run on this class" and the run would end 0 with no row (the Mac, a fresh worktree, 2026-10-20).
    try:
        from neurobrix.triton.prism.loader import load_profile
        load_profile(hw)
    except Exception as e:
        raise SystemExit(f"--hardware {hw!r}: the hardware profile cannot be loaded ({e}) - a fresh worktree carries "
                         f"none (config/hardware/ is machine-generated); nothing derived")
    rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True).stdout.strip() or "unknown"
    worst = 0
    Path(a.logs).mkdir(parents=True, exist_ok=True)     # a tiling probe's resized input lands here
    import census_inputs as CI
    _LOGS[:] = sorted({str(Path(a.logs)), str(Path(a.logs).resolve())}, key=len, reverse=True)
    CI.OUTPUTS[:] = [str(path), str(T.inputs_path(path)), str(Path(a.logs))]
    CI.install()                       # what every model's rows are derived FROM, measured from here on
    recs = T.read_inputs(path) if a.only_moved else {}
    for model in models:
        fam = CC._family(model)
        reqs = CC.census_requests(model, fam, [], None)
        probe = CC._tiling_probe(model, reqs[0], Path(a.logs))
        if probe is not None:
            reqs.append(probe)
        container = CC._graph_sha(model)
        rows, refused, notes, keyless = [], [], collections.Counter(), 0
        chunk_recs = {}                    # mode -> the session-chunk record (`_session_chunks`)
        unrunnable = []                    # (mode, rung): Prism's own refusal - the model does not run there
        # The (mode, request, rung) derivations are independent: each runs in a forked worker (the
        # bound profile and every module state inherited), the results consumed in the loop's own order -
        # the same rows as one process, in a fraction of the wall (the census is CPU-bound, one core each).
        jobs = [(mode, ri, req, rung) for mode in modes for ri, req in enumerate(reqs) for rung in rungs]
        if a.only_moved:
            why = _moved(model, hw, recs.get(model), container, jobs)
            if not why:
                r_ = recs[model]
                print(f"[derived table] {model}: unchanged, its rows kept - the {len(r_['jobs'])} plan(s), "
                      f"{len(r_['units'])} unit(s) of code executed and {len(r_['files'])} file(s) read that they "
                      f"were derived from are this tree's", flush=True)
                continue
            print(f"[derived scope] {model}: derived again - {why}", flush=True)
        measured, plans = [], {}
        for (mode, ri, req, rung), res in zip(jobs, _derive_jobs(model, hw, jobs)):
                    kind_, payload, inp = res
                    measured.append(inp)
                    plans[_job_id(mode, ri, req, rung)] = inp["plan"]
                    if kind_ == "plan_refused":
                        if rung == rungs[-1] and not ri:
                            unrunnable.append(f"{mode} r{rung}: {payload}")
                        continue
                    if kind_ == "system_exit":
                        if rung != rungs[-1] or ri:
                            continue          # refused below the top rung, or the probe: no key there
                        refused.append(f"{mode} r{rung} request {ri}: {payload}")
                        continue
                    derived, unhandled, chunk_rec = payload
                    if chunk_rec is not None and rung == rungs[-1] and not ri:
                        chunk_recs[mode] = chunk_rec     # the class's top rung, the census's own request
                    # A NOTE is a key derived from the op's own contract (the weight fixes a matmul's
                    # contraction or a convolution's input channels: the op cannot run otherwise) where
                    # the container's annotation disagrees - the key is the run's, the annotation
                    # defect is named; it passes and is reported. Anything else refuses the model.
                    for why, n in unhandled.items():
                        if why.startswith("NOTE "):
                            notes[why] += n
                        elif why.startswith(KEYLESS):
                            keyless += n
                    hard = unplaced(unhandled).most_common()
                    if hard:
                        refused.extend(f"{mode} r{rung} request {ri}: {n} x {why}" for why, n in hard)
                        continue
                    for uid, q_, key in sorted(derived, key=lambda t: (t[1], t[2], t[0] or "")):
                        rows.append({"model": model, "container": container, "mode": mode,
                                     "rungs_mb": [int(rung)] if rung is not None else None, "ops": [uid], "kernel": q_, "key": key,
                                     "dtype": T.dtypes_of(key), "tool": f"derived_census {rev}"})
        if not rows and not refused and not keyless and not unrunnable:
            refused.append("every request, mode and rung derived no key and placed no keyless op - not the "
                           "knowledge that the model forms none")
        if refused:
            worst = 1
            kept = sorted({r.get("tool") for r in (T.read(path) if path.exists() else []) if r["model"] == model} - {None})
            print(f"[derived table] {model}: NOT written - the derivation cannot place it completely; the "
                  f"table KEEPS its existing rows for this model (tool {', '.join(kept) or 'none: no rows'}):")
            for line in refused[:30]:
                print(f"   {line}")
            continue
        from container_renames import RENAMED
        removed, _ = T.replace_model(path, model, rows, keyless_ops=0 if rows else max(keyless, len(unrunnable)),
                                     former=[old for old, now in RENAMED.items() if now == model])
        units, files = CI.units_and_files(CI.merge(measured + [CI.take()]))
        import census_table as CT
        CT.replace_chunks(path, model, [dict(r, tool=f"derived_census {rev}") for r in chunk_recs.values()])
        T.replace_inputs(path, model, {"model": model, "container": container, "jobs": plans, "units": units,
                                       "files": files, "roots": CI.recorded_roots(),
                                       "tool": f"derived_census {rev}"})
        written = len({(r["mode"], r["kernel"], r["key"]) for r in rows})
        print(f"[derived table] {model}: {written} row(s) written ({removed} replaced; {keyless} keyless op(s) "
              f"placed) into {path.name} "
              f"({len(reqs)} request(s) x {len(modes)} mode(s) x {len(rungs)} rung(s))", flush=True)
        _note(f"{model}: {written} row(s) written ({models.index(model) + 1}/{len(models)} model(s))", force=True)
        for line in unrunnable:
            print(f"   does not run on this class, by Prism's own refusal - no key: {line}")
        for why, n in notes.most_common():
            print(f"   derived from the op's contract, the annotation named: {n} x {why}")
    _note(f"DONE {len(models)} model(s), worst rc {worst}", force=True)
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--model", required=True)
    c.add_argument("--hardware", required=True)
    c.add_argument("--rung", required=True, help="the rung in MB, or 'profile' for a census at the profile's own budget")
    c.add_argument("--mode", choices=sorted(MODE_FLAGS), required=True)
    c.add_argument("--walked", required=True, help="a census logs directory (<model>.<mode>.r<rung>*.keys + .ops)")
    t = sub.add_parser("table", help="write the class's census table from the derivation (no execution)")
    t.add_argument("--models", required=True, help="comma-separated")
    t.add_argument("--hardware", required=True)
    t.add_argument("--table", required=True, help="<vendor>/<profile> of THE census table written")
    t.add_argument("--modes", default="triton,triton-sequential")
    t.add_argument("--rungs", default="ladder", help="'ladder' (the class's rungs) or a comma-separated list of MB")
    t.add_argument("--logs", required=True, help="where a tiling probe's resized input lands")
    t.add_argument("--record", default=None,
                   help="the campaign journal (RUN.md) the census writes its progress to (every 10 min at most, each "
                        "model written, its end and a failure)")
    t.add_argument("--holds", default=None,
                   help="the holds ledger the gate schedulers share (gate_sched --holds): the census reads their "
                        "reserved host bytes before sizing its workers and writes its own (hold_host_<pid>)")
    t.add_argument("--only-moved", action="store_true",
                   help="derive only the models whose input record (the table's <cls>g.inputs.jsonl) moved: their "
                        "container, a plan, a unit of code the derivation executed or a file it read; the others' "
                        "rows are kept and said unchanged")
    a = ap.parse_args(argv)
    from neurobrix import branch_door
    branch_door.choose("triton")     # the census derives the Triton launches: their vendor files read whole
    if a.cmd != "table":
        return compare(a)
    _PROGRESS["file"] = a.record
    _PROGRESS["label"] = f"{a.table} {a.hardware}"
    try:
        return table(a)
    except BaseException as e:
        _note(f"FAILED: {type(e).__name__}: {str(e)[:200]}", force=True)
        raise


if __name__ == "__main__":
    sys.exit(main())
