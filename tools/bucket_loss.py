#!/usr/bin/env python
"""Measure what a bucketed autotune key costs against the per-size optimum.

The owner's decision (2026-09-21): request-dependent dimensions are bucketed in the
launcher's key - the bucket selects the configuration, the kernel runs the true size with
its masks. The ladder is chosen by measurement, the way the tile unit was: for one kernel
and one fixed shape, sweep the request-dependent dimension over the sizes a request can
produce; at every size the autotuner benches EVERY viable configuration (the sweep the
engine already runs on a miss, with its consensus screen), so one sweep per size yields
the per-size optimum AND the time of any other configuration at that size. A ladder is
then evaluated offline: each size is served the configuration certified for its bucket's
representative (the bucket's TOP - proven at a size at least as large as any it serves),
and the loss is time(bucket config at size) / time(optimum at size) - 1.

    CUDA_VISIBLE_DEVICES=0 NBX_AUTOTUNE_CERTIFIED=off NEUROBRIX_REPLAY_CACHE=/tmp/x \\
      python tools/bucket_loss.py --kernel matmul --dim M --fixed N=2048,K=2048 \\
      --sizes 1-64,65,80,96,112,128,129,160,192,224,256,257,320,384,448,512,513,640,768,896,1024,1025,1280,1536,1792,2048,2049,3072,4096 \\
      --out nbx/campaigns/2026_09_21_bucketed_keys/matmul_M_2048x2048_card0.json
    python tools/bucket_loss.py --evaluate nbx/campaigns/.../matmul_M_2048x2048_card0.json \\
      --ladder L16 --ladder Lpow2 --ladder Lmix

Kernels: matmul (mm, dim M), baddbmm (bmm scores, dims M or N), conv2d (dims H/W, B), sum (a row reduction,
dim batch: the rows, the row length fixed as feat=).
The directory is OFF and the replay cache is private so every size sweeps. A sweep is
the autotuner's own bench (triton do_bench on this card, warm); the figures are this
card's and go to owed-proofs with the memory class named.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def parse_sizes(spec: str):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


# --------------------------------------------------------------------------- ladders
def ladder_L16(v):
    if v <= 256:
        return -(-v // 16) * 16
    if v <= 1024:
        return -(-v // 32) * 32
    if v <= 8192:
        return -(-v // 128) * 128
    return -(-v // 512) * 512


def ladder_Lpow2(v):
    if v <= 64:
        p = 1
        while p < v:
            p *= 2
        return p
    if v <= 512:
        return -(-v // 64) * 64
    p = 512
    while p < v:
        p *= 2
    return p


def ladder_Lmix(v):
    return v if v <= 64 else ladder_L16(v)


def _fine(v):
    """The profile's default ladder below 8 192: exact to 64, 16 to 256, 32 to 1 024, 128 on."""
    return ladder_Lmix(v)


def ladder_Wq(v):
    """The candidate ladder for the WIDTH of a one-row convolution (branch
    `one-row-conv-width-bucket`, `config/vendors/nvidia/volta.yml` rows `autotune.buckets.W`):
    the default ladder to 8 192, then a quarter-octave step. A vocoder's width is the
    request's and reaches 444 721, where a 512-step ladder would demand 869 buckets."""
    if v <= 8192:
        return _fine(v)
    for bound, step in ((16384, 2048), (32768, 4096), (65536, 8192), (131072, 16384),
                        (262144, 32768), (524288, 65536)):
        if v <= bound:
            return -(-v // step) * step
    return -(-v // 131072) * 131072


def ladder_Woct(v):
    """The same, one octave a bucket above 8 192 - the coarsest ladder that still has a top."""
    if v <= 8192:
        return _fine(v)
    p = 8192
    while p < v:
        p *= 2
    return p


def ladder_Wq1k(v):
    """The one-row convolution width ladder quarter-octave from 1 024 (1 280, 1 536, 1 792, 2 048,
    2 560, ... 8 192, then Wq's rows): the candidate for 1 024-8 192, where Wq and Woct keep the fine
    step and an audio codec's widths spend ~95 % of their classes (chatterbox's census walk,
    2026-09-28: 95 of its largest conv family's 101 widths below 8 192). Never measured before
    2026-09-28 - Wq and Woct both equal the fine ladder there."""
    if v <= 1024:
        return _fine(v)
    if v <= 8192:
        p = 1024
        while p * 2 < v:
            p *= 2
        step = p // 4
        return -(-v // step) * step
    return ladder_Wq(v)


def ladder_W8(v):
    """The one-row convolution width ladder EIGHTH-octave from 1 024 (1 152, 1 280, ... 2 048, 2 304,
    ... 8 192, then Wq's rows): 24 buckets over 1 024-8 192 against the fine ladder's 56 and Wq1k's 12.
    Its tops are all in the 2026-09-28 sweep's size list, so it is evaluated from that sweep."""
    if v <= 1024:
        return _fine(v)
    if v <= 8192:
        p = 1024
        while p * 2 < v:
            p *= 2
        step = p // 8
        return -(-v // step) * step
    return ladder_Wq(v)


def ladder_profile(v, _dim="M"):
    """The ladder the PROFILE actually ships, read through the engine's own `bucket_of`.

    The named ladders above are hand copies for comparing candidates; this one is the thing
    that will run, so a candidate is only adopted once it has been evaluated under this name
    too. Two spellings of one ladder is how a tool comes to measure something the engine does
    not do."""
    from nbxtensor.ops.autotune_bucket import bucket_of
    return int(bucket_of(_dim, int(v)))


LADDERS = {"L16": ladder_L16, "Lpow2": ladder_Lpow2, "Lmix": ladder_Lmix, "exact": lambda v: v,
           "Wq": ladder_Wq, "Woct": ladder_Woct, "Wq1k": ladder_Wq1k, "W8": ladder_W8,
           "profile": ladder_profile, "profileW": lambda v: ladder_profile(v, "W")}


def ladder_named(name: str):
    """A ladder by name: one of LADDERS, or `sat:<N>` - the profile's ladder up to N, then ONE open class above it (the
    saturating top class a row reduction's batch would take if past N the winner stops moving; whether it does is what
    this evaluation measures, card 3702)."""
    if name.startswith("sat:"):
        bound = int(name.split(":", 1)[1])
        return lambda v: ladder_profile(v) if v <= bound else 2 ** 62
    if name not in LADDERS:
        raise SystemExit(f"ladder {name!r}: not one of {sorted(LADDERS)} nor sat:<N>")
    return LADDERS[name]


# --------------------------------------------------------------------------- one sweep
def _synth(rng, shape, dtype):
    """A synthetic operand in `dtype`, including the one numpy cannot express.

    numpy has no bfloat16. The engine carries bf16 as its BITS in a uint16 container
    (`Tensor.from_numpy(arr, dtype=DType.bfloat16)` declares what the bits ARE and
    never converts), so a bf16 sweep builds fp32 values and rounds them to bf16 the way the
    hardware does - round-to-nearest-even on the top 16 bits. Before this, every bf16 sweep
    died on `.astype('bfloat16')` with "data type 'bfloat16' not understood", on a profile
    whose `preferred_dtype` IS bfloat16 and whose certified directory holds 285 bf16 entries
    of 1 205 (Apple M4 Pro, 2026-09-22).
    """
    import numpy as np
    from nbxtensor import DType, Tensor
    x = np.ascontiguousarray((rng.standard_normal(shape) * 0.1).astype(np.float32))
    if str(dtype) in ("bfloat16", "bf16"):
        u = x.view(np.uint32)
        bits = ((u + (((u >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)))
                >> np.uint32(16)).astype(np.uint16)
        return Tensor.from_numpy(bits, dtype=DType.bfloat16)
    return Tensor.from_numpy(x.astype(dtype))


def _key_text(key) -> str:
    """A launch key as a certificate file writes it (the library's `tuning.launch_key`); no key, its repr."""
    from nbxtensor import tuning
    return tuning.launch_key(key) if key is not None else repr(key)


def _cfg_repr(cfg) -> str:
    return json.dumps({"kwargs": dict(cfg.kwargs), "num_warps": cfg.num_warps,
                       "num_stages": cfg.num_stages}, sort_keys=True)


def _tuner(name: str):
    """The autotuner under its DECLARED name (`kernel_names`, the names certificates are filed under). The tool looked
    tuners up by the end of their old module path (".matmul_kernel"); the library files them by declared name since
    2026-12-08, so every sweep stopped at that lookup with a bare StopIteration (card 3702)."""
    from nbxtensor import kernel_names, tuning
    kernel_names.declared()
    tuners = tuning.autotuners()
    if name not in tuners:
        raise SystemExit(f"no autotuner declared as {name!r} in this library: {sorted(tuners)}")
    return tuners[name]


def sweep_matmul(M, N, K, dtype, dev):
    import numpy as np
    import nbxtensor
    matmul_kernel = _tuner("matmul")
    from nbxtensor.ops import autotune_cache as atc
    rng = np.random.default_rng(M)
    a = _synth(rng, (M, K), dtype)   # lands on the visible card
    b = _synth(rng, (K, N), dtype)
    seen = {}
    saved = matmul_kernel.run

    def spy(*args, **kwargs):
        seen["key"] = atc.key_of(matmul_kernel, args, kwargs)
        return saved(*args, **kwargs)
    matmul_kernel.run = spy
    try:
        matmul_kernel.cache.clear()
        nbxtensor.mm(a, b)
    finally:
        matmul_kernel.run = saved
    key = seen.get("key")
    best = matmul_kernel.cache.get(key)
    timings = getattr(matmul_kernel, "configs_timings", None) or {}
    row = {"size": M, "key": _key_text(key),
           "best": _cfg_repr(best) if best else None,
           "timings_ms": {_cfg_repr(c): (float(t[0]) if isinstance(t, (list, tuple)) else float(t))
                          for c, t in timings.items() if t is not None}}
    return row


def sweep_bmm(B, M, N, K, dtype):
    """The batched GEMM of the SDPA math path: scores = Q @ K^T at [B, M, K] x [B, K, N]. The
    replay census (302 baddbmm keys on this machine) has M > 1 in 301 of them - the prefill
    scores at the request's length - with N the key length and K the head dim."""
    import numpy as np
    import nbxtensor
    baddbmm_kernel = _tuner("baddbmm")
    from nbxtensor.ops import autotune_cache as atc
    rng = np.random.default_rng(M * 1000 + N)
    a = _synth(rng, (B, M, K), dtype)
    b = _synth(rng, (B, K, N), dtype)
    seen = {}
    saved = baddbmm_kernel.run

    def spy(*args, **kwargs):
        seen["key"] = atc.key_of(baddbmm_kernel, args, kwargs)
        return saved(*args, **kwargs)
    baddbmm_kernel.run = spy
    try:
        baddbmm_kernel.cache.clear()
        nbxtensor.bmm(a, b)
    finally:
        baddbmm_kernel.run = saved
    key = seen.get("key")
    best = baddbmm_kernel.cache.get(key)
    timings = getattr(baddbmm_kernel, "configs_timings", None) or {}
    return {"size": M if N is None else (M, N), "key": _key_text(key),
            "best": _cfg_repr(best) if best else None,
            "timings_ms": {_cfg_repr(c): (float(t[0]) if isinstance(t, (list, tuple)) else float(t))
                           for c, t in timings.items() if t is not None}}


def sweep_conv(B, C_in, C_out, H, W, k, dtype, kh=None, kw=None):
    """conv2d_forward_kernel: [B, C_in, H, W] x [C_out, C_in, kh, kw], stride 1, padding
    (kh//2, kw//2) - the VAE decoder's 3x3 convolutions at a tile's extents, and with
    `kh=1` the 1-D convolutions a vocoder runs over a sequence, whose width is the request's.
    Request-dependent: B (frames as batch), H, W (resolution, tile extent, sequence length)."""
    import numpy as np
    import nbxtensor
    conv2d_forward_kernel = _tuner("conv2d.forward")
    from nbxtensor.ops import autotune_cache as atc
    kh = int(kh or k); kw = int(kw or k)
    rng = np.random.default_rng(H * 7919 + W)
    x = _synth(rng, (B, C_in, H, W), dtype)
    w = _synth(rng, (C_out, C_in, kh, kw), dtype)
    seen = {}
    saved = conv2d_forward_kernel.run

    def spy(*args, **kwargs):
        seen["key"] = atc.key_of(conv2d_forward_kernel, args, kwargs)
        return saved(*args, **kwargs)
    conv2d_forward_kernel.run = spy
    try:
        conv2d_forward_kernel.cache.clear()
        nbxtensor.conv2d(x, w, None, stride=1, padding=(kh // 2, kw // 2))
    finally:
        conv2d_forward_kernel.run = saved
    key = seen.get("key")
    best = conv2d_forward_kernel.cache.get(key)
    timings = getattr(conv2d_forward_kernel, "configs_timings", None) or {}
    return {"key": _key_text(key),
            "best": _cfg_repr(best) if best else None,
            "timings_ms": {_cfg_repr(c): (float(t[0]) if isinstance(t, (list, tuple)) else float(t))
                           for c, t in timings.items() if t is not None}}


def sweep_sum(rows, feat, dtype):
    """sum_forward_kernel over x [rows, feat], reduced along the row: the kernel keys on BATCH_BUCKET, the rows on the
    profile's `M` ladder (`reduction_wrappers.sum_wrapper`). The MoE combine is this launch at feat = top_k (8) with
    rows = tokens x hidden, 2.6 to 537 million in the Volta census (certification r5, 2026-12-21, card 3702)."""
    import numpy as np
    import nbxtensor
    sum_forward_kernel = _tuner("sum.forward")
    from nbxtensor.ops import autotune_cache as atc
    rng = np.random.default_rng(rows * 31 + feat)
    x = _synth(rng, (rows, feat), dtype)
    seen = {}
    saved = sum_forward_kernel.run

    def spy(*args, **kwargs):
        seen["key"] = atc.key_of(sum_forward_kernel, args, kwargs)
        return saved(*args, **kwargs)
    sum_forward_kernel.run = spy
    try:
        sum_forward_kernel.cache.clear()
        nbxtensor.sum(x, -1)
    finally:
        sum_forward_kernel.run = saved
    key = seen.get("key")
    best = sum_forward_kernel.cache.get(key)
    timings = getattr(sum_forward_kernel, "configs_timings", None) or {}
    return {"key": _key_text(key),
            "best": _cfg_repr(best) if best else None,
            "timings_ms": {_cfg_repr(c): (float(t[0]) if isinstance(t, (list, tuple)) else float(t))
                           for c, t in timings.items() if t is not None}}


def measure(a):
    # The wrappers' dtype policy exactly as before a request (IEEE precision, operand
    # promotion, the store dtype): without it the tool sweeps a kernel variant no model
    # meets - the first run keyed (M, N, K, False, False, fp16, fp16, fp16) where
    # TinyLlama's live keys read (M, N, K, True, True, fp16, fp16, fp32).
    from neurobrix.triton.kernels.autotune_certify import _bind_hardware_profile
    print(f"[bucket_loss] hardware profile bound: {_bind_hardware_profile()}", flush=True)
    fixed = dict(kv.split("=") for kv in a.fixed.split(",")) if a.fixed else {}
    fixed = {k: int(v) for k, v in fixed.items()}
    sizes = parse_sizes(a.sizes)
    dev = int(a.device)
    rows = []
    t0 = time.time()
    for s in sizes:
        t1 = time.time()
        if a.kernel == "matmul":
            row = sweep_matmul(s if a.dim == "M" else fixed["M"], fixed.get("N", s), fixed["K"], a.dtype, dev)
        elif a.kernel == "bmm":
            B = fixed.get("B", 32)
            if a.dim == "M":            # prefill scores: M = N = the request's length, K = head dim
                row = sweep_bmm(B, s, fixed.get("N", s) if "N" in fixed else s, fixed["K"], a.dtype)
            elif a.dim == "K":          # probs @ V: the CONTRACTION is the key length (openaudio's
                row = sweep_bmm(B, fixed["M"], fixed["N"], s, a.dtype)   # 2 049 distinct K, 2026-09-21)
            else:                       # the key length grows, the query length fixed
                row = sweep_bmm(B, fixed["M"], s, fixed["K"], a.dtype)
            row["size"] = s
        elif a.kernel == "conv2d":
            B, C_in, C_out, k = fixed.get("B", 1), fixed.get("C_in", 128), fixed.get("C_out", 128), fixed.get("k", 3)
            H = s if a.dim == "H" else fixed["H"]
            W = s if a.dim == "W" else fixed["W"]
            row = sweep_conv(B, C_in, C_out, H, W, k, a.dtype, fixed.get("kh"), fixed.get("kw"))
            row["size"] = s
        elif a.kernel == "sum":
            if a.dim != "batch":
                raise SystemExit(f"kernel sum: the request-dependent dimension is its rows (--dim batch), not {a.dim!r}")
            row = sweep_sum(s, fixed["feat"], a.dtype)
            row["size"] = s
        else:
            raise SystemExit(f"kernel {a.kernel!r}: not wired (matmul, bmm, conv2d, sum)")
        row["wall_s"] = round(time.time() - t1, 2)
        rows.append(row)
        n_cfg = len(row["timings_ms"])
        best_ms = min(row["timings_ms"].values()) if row["timings_ms"] else None
        print(f"[bucket_loss] {a.kernel} {a.dim}={s:5d} configs={n_cfg:3d} best={best_ms} ms  ({row['wall_s']} s)", flush=True)
    doc = {"kernel": a.kernel, "dim": a.dim, "fixed": fixed, "dtype": a.dtype, "device": dev,
           "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "rows": rows,
           "wall_s": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1))
    print(f"[bucket_loss] written {a.out} ({len(rows)} sizes, {doc['wall_s']} s)")


def _loss_tolerance():
    """[(up_to_ms, pct)] below which a bucket loss is not distinguishable from this chip's
    own run-to-run noise, read from the PROFILE - never a constant here.

    A ladder verdict is only as good as the band it was taken in. On Apple the measured p95
    of the run-to-run spread is 51 % below 1 ms and 5.08 % in 2-5 ms, so the same 20 % reading
    is meaningless in one band and decisive in the other. A profile that declares no tolerance
    gets no verdict column rather than a made-up one.
    """
    try:
        from nbxtensor import tuning
        spec = ((tuning.hardware_file() or {}).get("autotune") or {}).get("loss_tolerance")
        rows = (spec or {}).get("bands")
        if not rows:
            return None
        return [(float("inf") if r.get("up_to_ms") is None else float(r["up_to_ms"]),
                 float(r["pct"])) for r in rows]
    except Exception:  # noqa: BLE001
        return None


def evaluate(a):
    # The `profile` ladder reads the engine's own `bucket_of`, which answers EXACT when no
    # vendor profile is bound - an evaluation run behind a door would then report every
    # ladder as costless and mean nothing. Bind first and say which profile the numbers
    # belong to (`feedback_a_shadow_behind_a_door_must_be_told_who_it_is`).
    from neurobrix.triton.kernels.autotune_certify import _bind_hardware_profile
    print(f"[bucket_loss] evaluating under hardware profile: {_bind_hardware_profile()}")
    doc = json.loads(Path(a.evaluate).read_text())
    rows = {r["size"]: r for r in doc["rows"] if r.get("timings_ms")}
    sizes = sorted(rows)
    print(f"{doc['kernel']} dim {doc['dim']} fixed {doc['fixed']} on device {doc['device']}: {len(sizes)} sizes")
    for name in a.ladder:
        fn = ladder_named(name)
        losses = []
        per_bucket = {}
        per_bucket_ms = {}
        missing = 0
        tol = _loss_tolerance()
        for s in sizes:
            top = fn(s)
            # the representative measured for this bucket: the largest measured size <= top
            reps = [x for x in sizes if x <= top and fn(x) == top]
            rep = max(reps) if reps else None
            if rep is None:
                missing += 1
                continue
            cfg = rows[rep]["best"]
            t_opt = min(rows[s]["timings_ms"].values())
            t_bucket = rows[s]["timings_ms"].get(cfg)
            if t_bucket is None:
                missing += 1
                continue
            loss = t_bucket / t_opt - 1.0
            losses.append(loss)
            per_bucket.setdefault(top, []).append(loss)
            per_bucket_ms.setdefault(top, []).append(t_opt)
        if not losses:
            print(f"  {name}: no size evaluable"); continue
        losses_sorted = sorted(losses)
        med = losses_sorted[len(losses_sorted) // 2]
        worst = max(losses)
        n_buckets = len(per_bucket)
        print(f"  {name:6s}: buckets={n_buckets:3d} sizes={len(losses):3d} median loss={med * 100:5.1f} %  "
              f"max loss={worst * 100:5.1f} %  unevaluable={missing}")
        if a.verbose:
            if tol:
                print("      (profile noise p95 by band: "
                      + ", ".join(f"<{'inf' if up == float('inf') else f'{up:g}'} ms {p:.1f} %"
                                  for up, p in tol) + ")")
            for top in sorted(per_bucket):
                ls = per_bucket[top]
                med = sorted(ls)[len(ls) // 2]
                ms = sorted(per_bucket_ms[top])[len(per_bucket_ms[top]) // 2]
                verdict = ""
                if tol:
                    pct = next(p for up, p in tol if ms < up)
                    verdict = (f"  [{ms:.2f} ms, noise p95 {pct:.1f} %: "
                               f"{'ABOVE it' if med * 100 > pct else 'within it'}]")
                print(f"      bucket top {top:5d}: n={len(ls):2d} median={med * 100:5.1f} % "
                      f"max={max(ls) * 100:5.1f} %{verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="matmul")
    ap.add_argument("--dim", default="M")
    ap.add_argument("--fixed", default="N=2048,K=2048")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--sizes", default="1-64")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--evaluate", default=None)
    ap.add_argument("--ladder", action="append", default=[])
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    from neurobrix import branch_door
    branch_door.choose("triton")     # the bucket sweep measures the Triton kernels: their vendor files read whole
    if a.evaluate:
        return evaluate(a)
    if not a.out:
        raise SystemExit("--out is required for a measurement")
    if os.environ.get("NBX_AUTOTUNE_CERTIFIED") != "off":
        raise SystemExit("refused: run with NBX_AUTOTUNE_CERTIFIED=off so every size sweeps")
    if not os.environ.get("NEUROBRIX_REPLAY_CACHE"):
        raise SystemExit("refused: run with a private NEUROBRIX_REPLAY_CACHE so the machine's cache is untouched")
    measure(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
