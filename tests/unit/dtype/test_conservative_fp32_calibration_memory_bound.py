"""Conservative FP32 calibration memory bound and OOM replanning proofs (#3947).

Covers:
1. Precision calibration `magnitude()` never materialises zero-stride broadcast views
   (e.g. expanded [2, 24, 44776, 44776] attention masks from [2, 1, 1, 44776]) for both
   finite and non-finite (-inf) masks, and never eagerly runs `_finite_max_masked()` on
   finite tensors (eliminating the +2.2 GiB + 560 MiB copy spike at Wan2.1-VACE's gelu).
2. Triton `range_census.observe()` narrows zero-stride broadcast dims before `nt.abs()`.
3. `DtypeEngine` FP32/floor wrappers preserve zero-stride broadcast views without
   materialising [B, H, N, N].
4. `device_utils.oom_figures()` parses PyTorch's reported allocated bytes so unwound
   stack temporaries are never lost from `demand_mb`.
5. `RuntimeExecutor._replanned_plan` treats an unchanged failing component as `same`,
   and `PrismSolver._split_guidance_batch` (both branches) tries 1-branch-per-pass before
   CPU while keeping `cfg_split` / single-op-over-capacity observations so `layer_streaming`
   and `zero3` are not chained pointlessly.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from neurobrix.pytorch.core.dtype import calibration as pt_cal
from neurobrix.pytorch.core.dtype.engine import DtypeEngine
from neurobrix.pytorch.core.device_utils import oom_figures, oom_total_capacity_bytes


def test_calibration_magnitude_never_materialises_expanded_mask_finite_or_inf(monkeypatch):
    """A [2, 24, 44776, 44776] expanded view (358.50 GiB if materialised!) over a
    [2, 1, 1, 44776] base (358 KiB) must measure exact finite max and nonfinite flag
    without allocating or scanning more than O(B * N) elements."""
    orig_norm = torch.linalg.vector_norm
    seen_shapes = []

    def _spy_norm(x, *a, **kw):
        seen_shapes.append(tuple(x.shape))
        return orig_norm(x, *a, **kw)

    monkeypatch.setattr(torch.linalg, "vector_norm", _spy_norm)
    base = torch.zeros((2, 1, 1, 44776), dtype=torch.float32)
    base[0, 0, 0, 10] = -3.5
    base[1, 0, 0, 20] = 7.25
    expanded = base.expand(2, 24, 44776, 44776)

    mx, nf = pt_cal.magnitude(expanded)
    assert seen_shapes == [(2, 1, 1, 44776)]
    assert not bool(nf.item())
    assert mx.item() == pytest.approx(7.25)

    # Attention mask with -inf on padded keys (the non-finite path): still collapsed!
    base_inf = base.clone()
    base_inf[0, 0, 0, 40000:] = float("-inf")
    expanded_inf = base_inf.expand(2, 24, 44776, 44776)
    mx2, nf2 = pt_cal.magnitude(expanded_inf)
    assert bool(nf2.item())
    assert mx2.item() == pytest.approx(7.25)


def test_calibration_magnitude_is_truly_lazy_on_finite_tensors(monkeypatch):
    """Regression for Wan2.1-VACE aten.gelu::15 OOM: `_finite_max_masked` must NEVER
    be invoked when the tensor is finite (previously `torch.where` evaluated it eagerly
    on every single op, allocating x.abs() + ~torch.isfinite(a))."""
    def _boom(_x):
        raise AssertionError("_finite_max_masked must not run on a finite tensor")

    monkeypatch.setattr(pt_cal, "_finite_max_masked", _boom)
    t = torch.linspace(-12.5, 42.25, 1024, dtype=torch.float32).reshape(2, 16, 32)
    mx, nf = pt_cal.magnitude(t)
    assert not bool(nf.item())
    assert mx.item() == pytest.approx(42.25)


def test_calibration_masked_fallback_chunks_large_nonfinite_contiguous_and_strided(monkeypatch):
    """When a tensor genuinely contains NaN/Inf, `_finite_max_masked` processes it in
    bounded zero-copy views (never allocating a full-tensor abs/mask copy)."""
    seen_numels = []
    orig_iter = pt_cal._iter_bounded_views

    def _spy_iter(x, limit):
        for v in orig_iter(x, limit):
            seen_numels.append(v.numel())
            yield v

    monkeypatch.setattr(pt_cal, "_MASKED_CHUNK_ELEMS", 64)
    monkeypatch.setattr(pt_cal, "_iter_bounded_views", _spy_iter)

    # Contiguous non-finite tensor
    x = torch.arange(200, dtype=torch.float32).reshape(10, 20)
    x[3, 5] = float("inf")
    x[7, 2] = float("nan")
    mx, nf = pt_cal.magnitude(x)
    assert bool(nf.item())
    assert mx.item() == pytest.approx(199.0)
    assert seen_numels and max(seen_numels) <= 64

    # Non-contiguous (transposed) non-finite tensor
    seen_numels.clear()
    xt = x.t()
    assert not xt.is_contiguous()
    mx_t, nf_t = pt_cal.magnitude(xt)
    assert bool(nf_t.item())
    assert mx_t.item() == pytest.approx(199.0)
    assert seen_numels and max(seen_numels) <= 64


def test_dtype_engine_fp32_wrapper_preserves_expanded_broadcast_view():
    """Upcasting an expanded [2, 24, 44776, 44776] mask in `_make_fp32_wrapper` or
    `_make_floor_wrapper` must cast the collapsed base and re-expand without materialising."""
    de = DtypeEngine(compute_dtype=torch.float16, amp_enabled=True, activations_fp16_safe=False)
    captured = {}

    def _sink(x):
        captured["tensor"] = x
        return x

    base_fp16 = torch.zeros((2, 1, 1, 44776), dtype=torch.float16)
    base_fp16[1, 0, 0, 5] = -4.0
    exp_fp16 = base_fp16.expand(2, 24, 44776, 44776)

    for wrapped in (de._make_fp32_wrapper(_sink), de._make_floor_wrapper(_sink)):
        out = wrapped(exp_fp16)
        assert out.dtype == torch.float32
        assert tuple(out.shape) == (2, 24, 44776, 44776)
        assert out.stride()[1] == 0 and out.stride()[2] == 0
        assert out.untyped_storage().nbytes() == 2 * 44776 * 4
        assert out[1, 17, 1234, 5].item() == pytest.approx(-4.0)


def test_triton_range_census_collapses_expanded_views(monkeypatch):
    """Triton's `range_census.observe()` must narrow zero-stride axes before calling
    `nt.abs()` so an expanded [B, H, N, N] mask is never materialised."""
    import numpy as np
    from neurobrix.triton import range_census as rc

    class _FakeExpandedTensor:
        def __init__(self, arr, shape, strides):
            self._arr = arr
            self.shape = shape
            self._strides = strides
            self.nbx_dtype = rc.DType.float32
            self.is_cpu = True
            self.device = "cpu"
            self.is_expanded = any(st == 0 and sz > 1 for sz, st in zip(shape, strides))

        def numel(self):
            p = 1
            for s in self.shape:
                p *= s
            return p

        def stride(self):
            return self._strides

        def narrow(self, dim, start, length):
            new_shape = list(self.shape)
            new_shape[dim] = length
            return _FakeExpandedTensor(self._arr, tuple(new_shape), self._strides)

        def to(self, _dt):
            return self

        def numpy(self):
            # Must only be called once zero-stride axes were narrowed to 1!
            assert self.shape == (2, 1, 1, 44776), f"expanded view not narrowed: {self.shape}"
            return self._arr

    arr = np.zeros((2, 1, 1, 44776), dtype=np.float32)
    arr[0, 0, 0, 7] = -9.5
    fake = _FakeExpandedTensor(arr, (2, 24, 44776, 44776), (44776, 0, 0, 1))
    monkeypatch.setattr(rc.nt, "Tensor", _FakeExpandedTensor)

    recorded = []
    census = SimpleNamespace(observe_host=lambda uid, m, nf: recorded.append((uid, m, nf)))
    rc.observe(census, "aten.expand::4", fake)
    assert recorded == [("aten.expand::4", pytest.approx(9.5), False)]


def test_oom_figures_preserves_torch_reported_allocated_and_capacity(monkeypatch):
    """Unwinding stack frames frees local temporaries before `allocator_figures` runs;
    `oom_figures` must take max(live_now, reported_allocated) from torch's OOM message."""
    from neurobrix.pytorch.core import device_utils as du

    monkeypatch.setattr(du, "allocator_figures", lambda _dev, _kind: {"allocated_mb": 11900.0})
    monkeypatch.setattr(du, "graph_pool_bytes", lambda _dev, **_kw: 0)

    msg = (
        "CUDA out of memory. Tried to allocate 560.00 MiB. GPU 0 has a total capacity of "
        "15.77 GiB of which 419.62 MiB is free. Including non-PyTorch memory, this process "
        "has 15.36 GiB memory in use. Of the allocated memory 14.91 GiB is allocated by "
        "PyTorch, and 82.90 MiB is reserved by PyTorch but unallocated."
    )
    exc = RuntimeError(msg)
    dev, live, req = oom_figures(exc, "cuda:0")
    assert dev == "cuda:0"
    assert live == int(14.91 * (1024 ** 3) + 82.90 * (1024 ** 2))
    assert req == int(560.0 * (1024 ** 2))
    assert oom_total_capacity_bytes(exc) == int(15.77 * (1024 ** 3))


def test_replanned_plan_treats_unchanged_failing_component_as_same_and_tracks_cfg_split():
    """If `transformer` OOMs and a re-plan only changes `vae` while leaving `transformer`
    unchanged, `_replanned_plan` must treat it as `same` and descend instead of re-running
    the exact failing `transformer` plan."""
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
    from neurobrix.core.runtime.replan import Replan

    def _mk_plan(strat, vae_dev="cuda:0", cfg_split=()):
        return SimpleNamespace(
            strategy=strat,
            loading_mode="lazy",
            kv_cache_plan=None,
            components={
                "transformer": SimpleNamespace(devices=["cuda:0"], dtype="float16", strategy=strat),
                "vae": SimpleNamespace(devices=[vae_dev], dtype="float16", strategy=strat),
            },
            cfg_split_components=list(cfg_split),
        )

    calls = []
    p0 = _mk_plan("lazy_sequential", vae_dev="cuda:0")
    p_same_tf = _mk_plan("lazy_sequential", vae_dev="cpu")  # vae changed, transformer unchanged!
    p_split = _mk_plan("lazy_sequential", vae_dev="cuda:0", cfg_split=("transformer",))

    def _solve(**kw):
        calls.append(kw)
        return p_same_tf if "declined" not in kw else p_split

    ex = object.__new__(RuntimeExecutor)
    ex.plan = p0
    ex.executors = {"transformer": object(), "vae": object()}
    ex._completed = set()
    ex._oom_strategies = set()
    ex._oom_observed = {"transformer": 15800.0}
    ex.replan = Replan(
        is_device_oom=lambda _e: True,
        record_growth=lambda: 72.0,
        solve=_solve,
        consented=lambda: True,
    )

    new_plan, changed = ex._replanned_plan("transformer", "oom", held={}, again=False)
    assert len(calls) == 2
    assert calls[0].get("declined") is None
    assert calls[1].get("declined") == ("lazy_sequential",)
    assert new_plan is p_split
    assert "transformer" in changed

    # Now if transformer OOMs AGAIN under cfg_split, `:cfg_split` is added to declined!
    ex.plan = p_split
    p_cpu = _mk_plan("cpu_execution", vae_dev="cpu", cfg_split=("transformer",))
    ex.replan = Replan(
        is_device_oom=lambda _e: True,
        record_growth=lambda: 72.0,
        solve=lambda **kw: (calls.append(kw), p_cpu)[1],
        consented=lambda: True,
    )
    new_plan2, _ = ex._replanned_plan("transformer", "oom2", held={}, again=True)
    assert new_plan2 is p_cpu
    assert "lazy_sequential:cfg_split" in calls[-1]["declined"]


@pytest.mark.parametrize("side", ["pytorch", "triton"])
def test_solver_declined_why_allows_cfg_split_rung_after_batched_oom(side):
    """Declining `lazy_sequential` at full guidance batch must NOT decline `lazy_sequential`
    under `cfg_split` (1 branch per pass), unless `lazy_sequential:cfg_split` was also declined."""
    if side == "pytorch":
        from neurobrix.pytorch.prism.solver import PrismSolver
    else:
        from neurobrix.triton.prism.solver import PrismSolver

    s = object.__new__(PrismSolver)
    s._host_declined = {}
    s._oom_declined = frozenset({"lazy_sequential"})
    s._cfg_split = []
    assert s._declined_why("lazy_sequential") is not None

    # Under cfg_split, lazy_sequential is allowed again!
    s._cfg_split = ["transformer"]
    assert s._declined_why("lazy_sequential") is None

    # Once lazy_sequential:cfg_split is also declined, it is declined under cfg_split too.
    s._oom_declined = frozenset({"lazy_sequential", "lazy_sequential:cfg_split"})
    assert s._declined_why("lazy_sequential") is not None


@pytest.mark.parametrize("side", ["pytorch", "triton"])
def test_split_guidance_batch_uses_cfg_split_before_cpu_and_keeps_cfg_split_observed(side):
    """End-to-end `_split_guidance_batch` check on both PrismSolver twins:
    1. When `lazy_sequential` is declined at full guidance batch, `_split_guidance_batch`
       evaluates `lazy_sequential` at 1 branch per pass and returns it (class 2 > class 0).
    2. When an observation already has `cfg_split=True` (or `tried_mb / passes > max_usable`),
       `_split_guidance_batch` preserves that observation for loop components instead of
       dropping it and retrying `layer_streaming`/`zero3`."""
    if side == "pytorch":
        from neurobrix.pytorch.prism.solver import PrismSolver, ComponentMemory
    else:
        from neurobrix.triton.prism.solver import PrismSolver, ComponentMemory

    class _FakeFlow:
        def split_guidance(self, loop):
            return self

    class _FakeDev:
        def __init__(self, mb):
            self.capacity_mb = mb
            self.device_string = "cuda:0"

    seen_obs_act = []

    def _mk_solver(oom_declined, oom_observed):
        s = object.__new__(PrismSolver)
        s._host_declined = {}
        s._oom_declined = frozenset(oom_declined)
        s._oom_observed = dict(oom_observed)
        s._cfg_split = []
        s._cfg_split_reason = ""
        s._usable_mb = lambda d: d.capacity_mb
        s._guidance_loop = lambda _ic, _c, _nc: ["transformer"]
        s._declared_streams = lambda _c, _m, _p: None
        s._prepare_devices = lambda _p: [_FakeDev(16000.0)]
        s._compute_memory = lambda *_a, **_kw: {
            "transformer": ComponentMemory(
                component_name="transformer",
                weight_bytes=4000 * 1024 * 1024,
                activation_bytes=5000 * 1024 * 1024, overhead_bytes=0,
            )
        }

        def _eval(strategies, ranked, memory, devs, *_a, **_kw):
            act_mb = memory["transformer"].activation_bytes / (1024 * 1024)
            seen_obs_act.append(act_mb)
            out = []
            if act_mb + 4000.0 <= 16000.0:
                out.append((414, "lazy_sequential", {"transformer": ("cuda:0", {})}, devs))
            out.append((100, "cpu_execution", {"transformer": ("cpu", {})}, devs))
            return out

        s._evaluate_all_strategies = _eval
        return s

    from dataclasses import dataclass
    @dataclass
    class _FakeIC:
        guidance_passes: int
        flow: object
    ic = _FakeIC(guidance_passes=2, flow=_FakeFlow())
    devs = [_FakeDev(16000.0)]
    cpu_cands = [(100, "cpu_execution", {"transformer": ("cpu", {})}, devs)]

    # Case 1: batched lazy_sequential declined -> split recovers lazy_sequential (class 2) over cpu (class 0)
    s1 = _mk_solver({"lazy_sequential"}, {"transformer": 15800.0})
    batch_cands = [(414, "lazy_sequential", {"transformer": ("cuda:0", {})}, devs),
                   (100, "cpu_execution", {"transformer": ("cpu", {})}, devs)]
    res1 = s1._split_guidance_batch(batch_cands, None, [], ic, None, {}, [], devs, {})
    assert res1 is not None
    assert s1._cfg_split == ["transformer"]
    assert s1._plan_class(res1[0]) == 2  # resident on GPU at 1 branch per pass!

    # Case 2: observation already taken under cfg_split=True with 180 GiB activations -> kept, so GPU rejected!
    seen_obs_act.clear()
    s2 = _mk_solver({"lazy_sequential", "lazy_sequential:cfg_split"},
                    {"transformer": {"split_activation_mb": 180000.0}})
    res2 = s2._split_guidance_batch(cpu_cands, None, [], ic, None, {}, [], devs, {})
    assert res2 is None
    assert seen_obs_act == [pytest.approx(180000.0)]

    # Case 3: single-op tried_mb (360 GiB at batch 2 -> 180 GiB/branch > 16 GiB) -> observation kept!
    seen_obs_act.clear()
    s3 = _mk_solver({"lazy_sequential"},
                    {"transformer": {"activation_mb": 360000.0, "tried_mb": 360000.0}})
    res3 = s3._split_guidance_batch(cpu_cands, None, [], ic, None, {}, [], devs, {})
    assert res3 is None
    assert seen_obs_act == [pytest.approx(180000.0)]


def test_device_attention_collapses_expanded_mask_before_sdpa(monkeypatch):
    """`_plain` in `device_attention.py` must collapse zero-stride broadcast axes on
    `attn_mask` before calling `F.scaled_dot_product_attention`, preventing PyTorch's
    `pad_bias` from materialising [B, H, Sq, aligned(Sk)] (358.57 GiB on mochi fp32)."""
    from neurobrix.pytorch.core.runtime.graph import device_attention as da

    seen = {}

    def _fake_sdpa(q, k, v, attn_mask=None, **kw):
        seen["mask_shape"] = None if attn_mask is None else tuple(attn_mask.shape)
        seen["mask_storage"] = None if attn_mask is None else attn_mask.untyped_storage().nbytes()
        return torch.zeros_like(q)

    monkeypatch.setattr(da.F, "scaled_dot_product_attention", _fake_sdpa)
    B, H, N, D = 2, 24, 44776, 128
    q = torch.empty((B, H, 4, D), dtype=torch.float32)
    k = torch.empty((B, H, 4, D), dtype=torch.float32)
    v = torch.empty((B, H, 4, D), dtype=torch.float32)
    # Simulate mochi's padded+sliced+expanded mask: stride (44784, 0, 0, 1)
    buf = torch.zeros((B, 1, 1, 44784), dtype=torch.float32)
    expanded = buf[..., :N].expand(B, H, N, N)
    da._plain(q, k, v, expanded, 0.0, False, None)
    assert seen["mask_shape"] == (B, 1, 1, N)
    assert seen["mask_storage"] == B * 44784 * 4


def test_single_op_exceeds_budget_declines_layer_streaming():
    """A single-op OOM allocation larger than device usable memory must immediately
    decline weight-streaming strategies without wasting time partitioning."""
    from neurobrix.core.memory.observed_demand import single_op_exceeds_budget

    assert single_op_exceeds_budget({"transformer": {"tried_mb": 367176.0}}, 32000.0) is not None
    assert single_op_exceeds_budget({"transformer": {"tried_mb": 560.0}}, 15800.0) is None


def test_cast_preserving_broadcast_keeps_aligned_stride_for_fp32_and_fp16():
    """Regression for constant_pad_nd([2,1,1,15] -> 16) -> slice(:15) -> expand([2,4,15,15]):
    `_cast_preserving_broadcast` must keep stride[0] == 16 (multiple of 8) in both fp32
    and fp16 -> fp32 without materialising [2, 4, 15, 15]."""
    from neurobrix.pytorch.core.dtype.engine import _cast_preserving_broadcast

    for src_dt, to_fp32 in ((torch.float32, False), (torch.float16, True)):
        raw = torch.zeros((2, 1, 1, 15), dtype=src_dt)
        raw[1, 0, 0, 3] = -5.0
        padded = torch.nn.functional.pad(raw, (0, 1))  # [2, 1, 1, 16]
        sliced = padded[..., :15]                       # [2, 1, 1, 15], stride (16, 16, 16, 1)
        expanded = sliced.expand(2, 4, 15, 15)          # stride (16, 0, 0, 1)

        out = _cast_preserving_broadcast(expanded, to_fp32)
        assert out.dtype == torch.float32
        assert tuple(out.shape) == (2, 4, 15, 15)
        assert out.stride()[0] == 16 and out.stride()[0] % 8 == 0
        assert out.stride()[1] == 0 and out.stride()[2] == 0
        assert out.untyped_storage().nbytes() <= 2 * 16 * 4
        assert out[1, 3, 10, 3].item() == pytest.approx(-5.0)


@pytest.mark.parametrize("route", ("compiled", "arguments"))
def test_a_transposed_half_operand_is_cast_to_fp32_in_one_copy(route):
    """A transposed fp16 weight read by an op pinned to fp32: one fp32 allocation, row-major, the same values. Two
    copies held together was 160 MB over the price on Allegro's text encoder."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine

    engine = DtypeEngine(torch.float16, fp32_op_uids=frozenset({"aten.mm::0"}))
    weight = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    x = torch.ones((2, 4), dtype=torch.float32)
    made = []

    class Allocations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            held = {a.untyped_storage().data_ptr() for a in args if isinstance(a, torch.Tensor)}
            if isinstance(out, torch.Tensor) and out.shape == (4, 3) and out.untyped_storage().data_ptr() not in held:
                made.append(str(func))
            return out

    seen = []

    def mm(a, b):
        seen.append(b)
        return torch.mm(a, b)

    with Allocations():
        if route == "compiled":
            engine.compile_op("aten::mm", mm, {}, op_uid="aten.mm::0")(x, weight.t())
        else:
            mm(*engine.amp_cast_inputs("aten::mm", [x, weight.t()], op_uid="aten.mm::0"))
    assert len(made) == 1, made
    assert seen[0].dtype == torch.float32 and seen[0].is_contiguous()
    assert torch.equal(seen[0], weight.t().float())


def test_single_op_exceeds_budget_divides_batched_tried_mb_under_cfg_split():
    """Under cfg_split with 2 guidance passes, a batched-CFG tried_mb of 20 000 MB is
    10 000 MB per branch and must NOT decline layer_streaming on a 15 845 MB usable card;
    a cfg_split=True tried_mb of 20 000 MB is NOT divided and DOES decline."""
    from neurobrix.core.memory.observed_demand import single_op_exceeds_budget

    batched_obs = {"transformer": {"tried_mb": 20000.0}}
    assert single_op_exceeds_budget(batched_obs, 15845.0) is not None
    assert single_op_exceeds_budget(batched_obs, 15845.0, cfg_split=("transformer",), passes=2) is None

    split_obs = {"transformer": {"split_tried_mb": 20000.0}}
    assert single_op_exceeds_budget(split_obs, 15845.0, cfg_split=("transformer",), passes=2) is not None


def test_triton_observed_oom_figures_reads_driver_total(monkeypatch):
    """Triton's `_observed_oom_figures_mb` must read `oom.driver_total` (nbxtensor's
    OutOfDeviceMemory attribute) so `exceeds_card` triggers on the first batched OOM."""
    from nbxtensor import memory as nbx_memory
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    class _FakeNbxOOM(RuntimeError):
        live = 10 * (1024 ** 3)
        requested = 180 * (1024 ** 3)
        driver_total = 32 * (1024 ** 3)
        device_idx = 0

    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: 0)
    ex = object.__new__(RuntimeExecutor)
    ex.executors = {"transformer": SimpleNamespace(_held_window=(0, 1), _weights_loaded=True, _weights={})}
    demand_mb, tried_mb, cap_mb = ex._observed_oom_figures_mb("transformer", _FakeNbxOOM("oom"))
    assert demand_mb == pytest.approx(190 * 1024.0)
    assert tried_mb == pytest.approx(180 * 1024.0)
    assert cap_mb == pytest.approx(32 * 1024.0)


@pytest.mark.usefixtures("branch_side")
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("branch_demand", [12500.0, 14000.0, 15500.0])
def test_two_ooms_batched_then_split_keeps_branch_demand_and_stays_on_gpu(branch, branch_demand, monkeypatch):
    """QA regression (1): OOM of the full guidance batch (21 060 MB) followed by OOM of a
    single branch (12 500 / 14 000 / 15 500 MB) must NOT mix the batched demand into the
    cfg_split entry; both branches stay on GPU (cuda:0) instead of falling to CPU or refusing."""
    import dataclasses
    import importlib
    import tests.unit.prism.test_a_consented_busy_card_ends_on_the_cpu_never_refused as T

    MB = 1 << 20
    act_batch = {"pytorch": 9000.0, "triton": 5000.0}[branch]

    class _Flow:
        def __init__(self, split=()):
            self.cfg_split_components = frozenset(split)

        def split_guidance(self, loop):
            return _Flow(loop)

        def __getattr__(self, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return lambda *a, **kw: None

    solver, cont, prof, ic, mode, mod = T._solver(branch, monkeypatch, free_mb=T.DECLARED_MB)

    def _mem(c, n, ic_, *a, **kw):
        sp = bool(getattr(getattr(ic_, "flow", None), "cfg_split_components", None))
        acts = {"text_encoder": 166.0, "transformer": act_batch / (2 if sp else 1), "vae": 2048.0}
        return {
            k: mod.ComponentMemory(
                component_name=k,
                weight_bytes=int(T.COMPONENTS[k][0] * MB),
                activation_bytes=int(acts[k] * MB),
                overhead_bytes=0,
            )
            for k in T.COMPONENTS
        }

    monkeypatch.setattr(solver, "_compute_memory", _mem)
    monkeypatch.setattr(solver, "_guidance_loop", lambda *a, **kw: ["transformer"])
    ic = dataclasses.replace(ic, batch_size=2, guidance_passes=2, flow=_Flow())

    E = importlib.import_module(f"neurobrix.{branch}.core.runtime.executor").RuntimeExecutor
    R = importlib.import_module("neurobrix.core.runtime.replan").Replan
    ex = object.__new__(E)
    ex.executors = {n: SimpleNamespace(_weights_loaded=False, _weights={}) for n in T.COMPONENTS}
    ex._completed = set()
    ex._oom_strategies = set()
    ex._oom_observed = {}
    ex._replanned = set()
    ex.strategy = None
    ex._persistent_mode = False
    ex._flow_ctx = None
    ex._release_for_a_new_plan = lambda: False
    ex._take_plan = lambda p, changed, persistent: setattr(ex, "plan", p)
    ex.hold_components = lambda *a: None
    ex._held_beside_after_replan = lambda *a: []
    ex.replan = R(
        is_device_oom=lambda e: True,
        record_growth=lambda: 0.0,
        solve=lambda **kw: solver.solve_smart(cont, prof, ic, mode=mode, **kw),
        consented=lambda: True,
    )
    ex.plan = solver.solve_smart(cont, prof, ic, mode=mode)

    # OOM #1: batched CFG at 21 060 MB -> replans to cfg_split on GPU
    ex._last_oom_extra = ("transformer", 6000.0, 16151.0)
    ex._replan_after_oom("transformer", "OOM", 21060.0)
    assert "transformer" in ex.plan.cfg_split_components

    # OOM #2: single branch at branch_demand -> must record branch_demand (NOT 21 060 MB!) and stay on GPU!
    ex._last_oom_extra = ("transformer", 3000.0, 16151.0)
    ex._replan_after_oom("transformer", "OOM", branch_demand)
    assert ex._oom_observed["transformer"]["split_demand_mb"] == pytest.approx(branch_demand)
    assert ex._oom_observed["transformer"]["demand_mb"] == pytest.approx(21060.0)
    assert ex.plan.strategy != "cpu_execution"
    assert all(a.device == "cuda:0" for a in ex.plan.components.values())


@pytest.mark.usefixtures("branch_side")
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_other_component_oom_under_cfg_split_plan_declines_failed_plan(branch, monkeypatch):
    """QA regression (2): when transformer runs under a cfg_split plan and ANOTHER component
    (vae) OOMs, the failed cfg_split strategy must be declined so Prism moves to a tighter
    GPU plan instead of refusing with 'same plan'."""
    import dataclasses
    import importlib
    import tests.unit.prism.test_a_consented_busy_card_ends_on_the_cpu_never_refused as T

    MB = 1 << 20
    act_batch = {"pytorch": 9000.0, "triton": 5000.0}[branch]

    class _Flow:
        def __init__(self, split=()):
            self.cfg_split_components = frozenset(split)

        def split_guidance(self, loop):
            return _Flow(loop)

        def __getattr__(self, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return lambda *a, **kw: None

    solver, cont, prof, ic, mode, mod = T._solver(branch, monkeypatch, free_mb=T.DECLARED_MB)

    def _mem(c, n, ic_, *a, **kw):
        sp = bool(getattr(getattr(ic_, "flow", None), "cfg_split_components", None))
        acts = {"text_encoder": 166.0, "transformer": act_batch / (2 if sp else 1), "vae": 2048.0}
        return {
            k: mod.ComponentMemory(
                component_name=k,
                weight_bytes=int(T.COMPONENTS[k][0] * MB),
                activation_bytes=int(acts[k] * MB),
                overhead_bytes=0,
            )
            for k in T.COMPONENTS
        }

    monkeypatch.setattr(solver, "_compute_memory", _mem)
    monkeypatch.setattr(solver, "_guidance_loop", lambda *a, **kw: ["transformer"])
    ic = dataclasses.replace(ic, batch_size=2, guidance_passes=2, flow=_Flow())

    E = importlib.import_module(f"neurobrix.{branch}.core.runtime.executor").RuntimeExecutor
    R = importlib.import_module("neurobrix.core.runtime.replan").Replan
    ex = object.__new__(E)
    ex.executors = {n: SimpleNamespace(_weights_loaded=False, _weights={}) for n in T.COMPONENTS}
    ex._completed = set()
    ex._oom_strategies = set()
    ex._oom_observed = {}
    ex._replanned = set()
    ex.strategy = None
    ex._persistent_mode = False
    ex._flow_ctx = None
    ex._release_for_a_new_plan = lambda: False
    ex._take_plan = lambda p, changed, persistent: setattr(ex, "plan", p)
    ex.hold_components = lambda *a: None
    ex._held_beside_after_replan = lambda *a: []
    ex.replan = R(
        is_device_oom=lambda e: True,
        record_growth=lambda: 0.0,
        solve=lambda **kw: solver.solve_smart(cont, prof, ic, mode=mode, **kw),
        consented=lambda: True,
    )
    ex.plan = solver.solve_smart(cont, prof, ic, mode=mode)

    ex._last_oom_extra = ("transformer", 6000.0, 16151.0)
    ex._replan_after_oom("transformer", "OOM", 21060.0)
    assert "transformer" in ex.plan.cfg_split_components

    ex._completed = {"text_encoder", "transformer"}
    ex._last_oom_extra = ("vae", 1500.0, 16151.0)
    ex._replan_after_oom("vae", "OOM", 5000.0)
    assert ex.plan.strategy != "cpu_execution"
    assert all(a.device == "cuda:0" for a in ex.plan.components.values())


def test_exceeds_card_floors_activation_mb_at_tried_mb():
    """When a single allocation (`tried_mb`) exceeds card capacity (`cap_mb`),
    `_replan_after_oom` must floor `activation_mb` at `tried_mb` even if
    `demand_mb - weight_mb` was smaller."""
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
    from neurobrix.core.runtime.replan import Replan

    p0 = SimpleNamespace(
        strategy="lazy_sequential",
        loading_mode="lazy",
        kv_cache_plan=None,
        components={"transformer": SimpleNamespace(devices=["cuda:0"], dtype="float16", strategy="lazy_sequential")},
        component_memory={"transformer": SimpleNamespace(weight_mb=20000.0, overhead_bytes=0)},
        cfg_split_components=[],
    )
    p1 = SimpleNamespace(
        strategy="cpu_execution",
        loading_mode="lazy",
        kv_cache_plan=None,
        components={"transformer": SimpleNamespace(devices=["cpu"], dtype="float32", strategy="cpu_execution")},
        component_memory={"transformer": SimpleNamespace(weight_mb=20000.0, overhead_bytes=0)},
        cfg_split_components=[],
    )
    ex = object.__new__(RuntimeExecutor)
    ex.plan = p0
    ex.executors = {"transformer": SimpleNamespace(_weights_loaded=False, _weights={})}
    ex._completed = set()
    ex._oom_strategies = set()
    ex._oom_observed = {}
    ex._replanned = set()
    ex.strategy = None
    ex._persistent_mode = False
    ex._flow_ctx = None
    ex._release_for_a_new_plan = lambda: False
    ex._take_plan = lambda p, changed, persistent: setattr(ex, "plan", p)
    ex.hold_components = lambda *a: None
    ex._held_beside_after_replan = lambda *a: []
    ex.replan = Replan(is_device_oom=lambda _e: True, record_growth=lambda: 0.0, solve=lambda **_kw: p1, consented=lambda: True)
    # demand_mb=50000 - weight_mb=20000 = 30000 < tried_mb=40000 > cap_mb=32000
    ex._last_oom_extra = ("transformer", 40000.0, 32000.0)
    ex._replan_after_oom("transformer", "OOM", 50000.0)
    assert ex._oom_observed["transformer"]["activation_mb"] == pytest.approx(40000.0)
    assert ex._oom_observed["transformer"]["tried_mb"] == pytest.approx(40000.0)


@pytest.mark.usefixtures("branch_side")
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("branch_demand", [12500.0, 14000.0, 15500.0])
def test_persisted_batched_record_never_overrides_cfg_split_branch_demand(branch, branch_demand, monkeypatch, tmp_path):
    """QA regression (round 2): with CLI `record_observed` persisting the batched OOM to
    `observed_demand.json` and `solve_smart` loading it back via `merge_observed`, a
    subsequent OOM under `cfg_split` must stay priced at `branch_demand` (GPU) instead of
    inheriting the persisted batched activation floor (CPU/refusal)."""
    import dataclasses
    import importlib
    from neurobrix.core.memory import observed_demand as od
    import neurobrix.core.runtime.precision_contract as pc
    import tests.unit.prism.test_a_consented_busy_card_ends_on_the_cpu_never_refused as T

    MB = 1 << 20
    act_batch = {"pytorch": 9000.0, "triton": 5000.0}[branch]

    class _Flow:
        def __init__(self, split=()):
            self.cfg_split_components = frozenset(split)

        def split_guidance(self, loop):
            return _Flow(loop)

        def __getattr__(self, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return lambda *a, **kw: None

    monkeypatch.setattr(od, "path", lambda model, engine: tmp_path / "observed_demand.json")
    monkeypatch.setattr(pc, "registry_model_name", lambda p: "m")

    solver, cont, prof, ic, mode, mod = T._solver(branch, monkeypatch, free_mb=T.DECLARED_MB)
    (tmp_path / "m.nbx").write_bytes(b"")
    cont.cache_path = str(tmp_path / "m.nbx")

    def _mem(c, n, ic_, *a, **kw):
        sp = bool(getattr(getattr(ic_, "flow", None), "cfg_split_components", None))
        acts = {"text_encoder": 166.0, "transformer": act_batch / (2 if sp else 1), "vae": 2048.0}
        return {
            k: mod.ComponentMemory(
                component_name=k,
                weight_bytes=int(T.COMPONENTS[k][0] * MB),
                activation_bytes=int(acts[k] * MB),
                overhead_bytes=0,
            )
            for k in T.COMPONENTS
        }

    monkeypatch.setattr(solver, "_compute_memory", _mem)
    monkeypatch.setattr(solver, "_guidance_loop", lambda *a, **kw: ["transformer"])
    ic = dataclasses.replace(ic, batch_size=2, guidance_passes=2, flow=_Flow())

    eng = importlib.import_module(f"neurobrix.{branch}.prism.host_footprint").engine_of(mode)
    arch = str(prof.devices[0].architecture)

    E = importlib.import_module(f"neurobrix.{branch}.core.runtime.executor").RuntimeExecutor
    R = importlib.import_module("neurobrix.core.runtime.replan").Replan
    ex = object.__new__(E)
    ex.executors = {n: SimpleNamespace(_weights_loaded=False, _weights={}) for n in T.COMPONENTS}
    ex._completed = set()
    ex._oom_strategies = set()
    ex._oom_observed = {}
    ex._replanned = set()
    ex.strategy = None
    ex._persistent_mode = False
    ex._flow_ctx = None
    ex._release_for_a_new_plan = lambda: False
    ex._take_plan = lambda p, changed, persistent: setattr(ex, "plan", p)
    ex.hold_components = lambda *a: None
    ex._held_beside_after_replan = lambda *a: []
    ex.replan = R(
        is_device_oom=lambda e: True,
        record_growth=lambda: 0.0,
        solve=lambda **kw: solver.solve_smart(cont, prof, ic, mode=mode, **kw),
        consented=lambda: True,
        record_observed=lambda c, mb, split=False: od.record_persisted("m", eng, arch, c, mb, split=split),
    )
    ex.plan = solver.solve_smart(cont, prof, ic, mode=mode)

    # OOM #1: batched CFG (21 060 MB) -> persists 18 000 MB to observed_demand.json, replans to cfg_split
    ex._last_oom_extra = ("transformer", 6000.0, 16151.0)
    ex._replan_after_oom("transformer", "OOM", 21060.0)
    assert (tmp_path / "observed_demand.json").is_file()
    assert "transformer" in ex.plan.cfg_split_components

    # OOM #2: single branch at branch_demand -> solve_smart loads observed_demand.json, merge_observed must NOT mix!
    ex._last_oom_extra = ("transformer", 3000.0, 16151.0)
    ex._replan_after_oom("transformer", "OOM", branch_demand)
    assert ex.plan.strategy != "cpu_execution"
    assert all(a.device == "cuda:0" for a in ex.plan.components.values())


@pytest.mark.usefixtures("branch_side")
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("case", ["batch_only", "split_only", "both"])
def test_next_run_from_persisted_v2_record_keeps_origins_separate_and_ignores_v1(branch, case, monkeypatch, tmp_path):
    """Joint arbitration requirement (4): a fresh process starting ONLY from
    `observed_demand.json` (v2) with (a) batched floor only, (b) split floor only, or
    (c) both present must price batched vs split passes from their own origins, and
    v1 records without origin must be ignored."""
    import dataclasses
    import importlib
    import json
    from neurobrix.core.memory import observed_demand as od
    import neurobrix.core.runtime.precision_contract as pc
    import tests.unit.prism.test_a_consented_busy_card_ends_on_the_cpu_never_refused as T

    MB = 1 << 20
    act_batch = {"pytorch": 9000.0, "triton": 5000.0}[branch]

    class _Flow:
        def __init__(self, split=()):
            self.cfg_split_components = frozenset(split)

        def split_guidance(self, loop):
            return _Flow(loop)

        def __getattr__(self, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return lambda *a, **kw: None

    rec_path = tmp_path / "observed_demand.json"
    monkeypatch.setattr(od, "path", lambda model, engine: rec_path)
    monkeypatch.setattr(pc, "registry_model_name", lambda p: "m")

    solver, cont, prof, ic, mode, mod = T._solver(branch, monkeypatch, free_mb=T.DECLARED_MB)
    (tmp_path / "m.nbx").write_bytes(b"")
    cont.cache_path = str(tmp_path / "m.nbx")
    eng = importlib.import_module(f"neurobrix.{branch}.prism.host_footprint").engine_of(mode)
    arch = str(prof.devices[0].architecture)

    # First verify legacy v1 files without origin are ignored!
    rec_path.write_text(json.dumps({arch: {"transformer": {"activation_mb": 18000.0, "method": "oom-component-activation-floor-v1"}}}), encoding="utf-8")
    assert od.load_persisted("m", eng, arch) == {}
    rec_path.unlink()

    if case in ("batch_only", "both"):
        od.record_persisted("m", eng, arch, "transformer", 18000.0, split=False)
    if case in ("split_only", "both"):
        od.record_persisted("m", eng, arch, "transformer", 12440.0, split=True)
    loaded = od.load_persisted("m", eng, arch)
    if case == "batch_only":
        assert loaded == {"transformer": 18000.0}
    elif case == "split_only":
        assert loaded == {"transformer": {"split_activation_mb": 12440.0}}
    else:
        assert loaded == {"transformer": {"activation_mb": 18000.0, "split_activation_mb": 12440.0}}

    def _mem(c, n, ic_, *a, **kw):
        sp = bool(getattr(getattr(ic_, "flow", None), "cfg_split_components", None))
        acts = {"text_encoder": 166.0, "transformer": act_batch / (2 if sp else 1), "vae": 2048.0}
        return {
            k: mod.ComponentMemory(
                component_name=k,
                weight_bytes=int(T.COMPONENTS[k][0] * MB),
                activation_bytes=int(acts[k] * MB),
                overhead_bytes=0,
            )
            for k in T.COMPONENTS
        }

    monkeypatch.setattr(solver, "_compute_memory", _mem)
    monkeypatch.setattr(solver, "_guidance_loop", lambda *a, **kw: ["transformer"])
    ic = dataclasses.replace(ic, batch_size=2, guidance_passes=2, flow=_Flow())

    plan = solver.solve_smart(cont, prof, ic, mode=mode)
    assert all(a.device == "cuda:0" for a in plan.components.values())
    if case == "both":
        assert plan.strategy == "lazy_sequential"
        assert "transformer" in plan.cfg_split_components
    elif case == "batch_only":
        assert plan.strategy != "cpu_execution"
        assert "transformer" in plan.cfg_split_components
    else:
        assert plan.strategy == "lazy_sequential"
        assert "transformer" not in plan.cfg_split_components


def test_record_runtime_observed_preserves_prior_activation_and_tried_on_non_streamed_oom():
    """A non-streamed batched OOM after a prior structured batched entry carrying
    `activation_mb` and `tried_mb` must keep those fields instead of downgrading
    the entry to a plain float."""
    from neurobrix.core.memory.observed_demand import record_runtime_observed

    obs = {"transformer": {"activation_mb": 12000.0, "tried_mb": 4000.0}}
    record_runtime_observed(
        obs, "transformer", obs_act_mb=10000.0, demand_mb=15000.0,
        is_streamed=False, in_cfg_split=False, tried_mb=2000.0, cap_mb=16151.0,
    )
    assert isinstance(obs["transformer"], dict)
    assert obs["transformer"]["activation_mb"] == pytest.approx(12000.0)
    assert obs["transformer"]["tried_mb"] == pytest.approx(4000.0)
    assert obs["transformer"]["demand_mb"] == pytest.approx(15000.0)
