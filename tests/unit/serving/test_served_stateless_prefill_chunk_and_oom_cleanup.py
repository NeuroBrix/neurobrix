"""Served stateless prefill chunking, error/OOM memory cleanup, and 3D SNAC codec slicing (both branches).

Covers card #3946:
1. KVCachePlan.served is set from PrismSolver._serve_requested and recorded by plan_record in both branches.
   - Served stateless request (kv_session is None, kv_cache_plan.served=True) chunks prefill using prefill_chunk.
   - One-shot `run` (kv_session is None, kv_cache_plan.served=False) keeps chunk=None (single pass).
   - `run --turns` session (kv_session set, kv_cache_plan.served=False) keeps its prefill_chunk (including Triton
     certified chunk).
2. Abnormal exit from execute_steps (OOM/error mid-prefill, mid-decode, or generator close) calls
   session.cleanup(keep_cache=False), clears handler session/private-KV refs without unloading persistent weights,
   and lets the next served request succeed. Non-persistent mode unloads LM weights as well.
3. `_codec_sound` on a 3D `[1, 1, 47104]` output extracts `[1, 1, hi - lo]` cleanly in PyTorch and Triton.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch

from neurobrix.core.runtime.steps import drain
from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
from neurobrix.pytorch.prism.solver import (ExecutionPlan as PtExecutionPlan, KVCachePlan as PtKVCachePlan,
                                            plan_record as pt_plan_record)
from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
from neurobrix.triton.prism.solver import (ExecutionPlan as TrExecutionPlan, KVCachePlan as TrKVCachePlan,
                                           plan_record as tr_plan_record)


def _dummy_kv_plan(cls, *, served: bool = False, prefill_chunk: Optional[int] = 256):
    return cls(
        max_cache_len=4096,
        num_layers=2,
        num_kv_heads=4,
        k_head_dim=64,
        v_head_dim=64,
        dtype="float16",
        memory_bytes=1 << 20,
        per_token_bytes=256,
        session_reach=4096,
        prefill_chunk=prefill_chunk,
        prefill_chunk_reason="test",
        served=served,
    )


def _dummy_plan(kv_plan):
    return SimpleNamespace(
        strategy="single_gpu",
        primary_device="cpu",
        loading_mode="eager",
        target_dtype="float16",
        components={},
        component_memory={},
        component_dtypes={},
        kv_cache_plan=kv_plan,
        cfg_split_components=[],
        host_footprint={},
        unified_rungs_tried=[],
        tiling_plans={},
        operation_split_plans={},
        conv3d_chunks={},
    )


@pytest.mark.parametrize("plan_cls, kv_cls, record_fn", [
    (PtExecutionPlan, PtKVCachePlan, pt_plan_record),
    (TrExecutionPlan, TrKVCachePlan, tr_plan_record),
])
def test_kv_cache_plan_served_default_and_plan_record(plan_cls, kv_cls, record_fn):
    default_kv = kv_cls(
        max_cache_len=1024, num_layers=2, num_kv_heads=4, k_head_dim=64, v_head_dim=64,
        dtype="float16", memory_bytes=1 << 20, per_token_bytes=256,
    )
    assert default_kv.served is False
    for flag in (False, True):
        kv = _dummy_kv_plan(kv_cls, served=flag)
        assert kv.served is flag
        plan = plan_cls(components={}, target_dtype="float16", total_memory_mb=0.0, strategy="single_gpu",
                        component_memory={}, loading_mode="eager", kv_cache_plan=kv)
        rec = record_fn(plan)
        assert rec["kv_cache"]["served"] is flag


def test_triton_run_turns_keeps_certified_prefill_chunk(monkeypatch):
    """`neurobrix run --turns` runs a session on a non-served plan (_serve_requested=False):
    Triton Prism must still choose a certified prefill_chunk (untimed guard unchanged)."""
    from neurobrix.triton.prism import PrismSolver, prefill_chunk as PC

    solver = PrismSolver.__new__(PrismSolver)
    solver._mode = "triton"
    solver._serve_requested = False
    solver._kv_sequences = lambda _c: 1

    kv = _dummy_kv_plan(TrKVCachePlan, served=False, prefill_chunk=None)
    from neurobrix.core.config import loader as _cfg_loader
    monkeypatch.setattr(_cfg_loader, "get_vendor_config", lambda _v, _a: {"memory": {"state_page_granule_bytes": 65536, "async_release": False}})
    monkeypatch.setattr(PC, "card_tables", lambda _spec: ("nvidia", "volta", "16g"))
    monkeypatch.setattr(PC, "chunk_record", lambda _c, _v, _a, _cl, _mode: {"candidates": [128, 256]})
    monkeypatch.setattr(PC, "certified_times", lambda _v, _a, _cl: {"k": 1.0})
    monkeypatch.setattr(PC, "choose", lambda rec, cands, rows, times: (128, "C=128: certified"))

    container = SimpleNamespace(cache_path="/tmp/fake_container")
    profile = SimpleNamespace(devices=[SimpleNamespace(index=0, has_unified_memory=False)])
    chunk, reason = solver._prefill_chunk(
        container, kv, {"lm_config": {"page_tokens": 16, "max_context": 4096}, "prompt_margin": 128}, profile, ["cuda:0"],
    )
    assert chunk == 128 and "certified" in reason


class _FakeKvCache:
    def __init__(self):
        self.paged = True
        self.pages = 4
        self.cleared = 0

    def clear(self):
        self.pages = 0
        self.cleared += 1


class _FakeKvWrapper:
    def __init__(self):
        self.cache = _FakeKvCache()
        self.reset_calls = 0
        self.end_request_calls = 0

    def reset_for_new_sequence(self):
        self.cache.clear()
        self.reset_calls += 1

    def reset(self):
        self.cache.clear()
        self.reset_calls += 1

    def end_request(self):
        self.end_request_calls += 1

    def get_cache_len(self):
        return 4


class _FakeExecutor:
    def __init__(self, persistent: bool = True):
        self._persistent = persistent
        self.device = "cpu"
        self.arena_slots = ["tensor_a", "tensor_b"]
        self.cleanup_calls = 0

    def cleanup(self):
        self.cleanup_calls += 1
        self.arena_slots.clear()


class _FakeSession:
    def __init__(self, *, persistent: bool = True, fail_in_prefill: Optional[BaseException] = None,
                 fail_in_decode: Optional[BaseException] = None):
        self.executor = _FakeExecutor(persistent=persistent)
        self.kv_wrapper = _FakeKvWrapper()
        self.recurrent_state = SimpleNamespace(reset=lambda: setattr(self, "_recurrent_reset", True))
        self._recurrent_reset = False
        self.fail_in_prefill = fail_in_prefill
        self.fail_in_decode = fail_in_decode
        self.seen_chunks: List[Optional[int]] = []
        self.cleanup_calls: List[bool] = []
        self.prefilled_rows = 4
        self.padded_rows = 0

    def prefill_steps(self, input_ids, batch_size, start=0, chunk=None, ids=None):
        self.seen_chunks.append(chunk)
        self.kv_wrapper.cache.pages = 8
        self.executor.arena_slots = ["prefill_act_1", "prefill_act_2"]
        yield 0
        if self.fail_in_prefill is not None:
            raise self.fail_in_prefill
        return "hidden"

    def decode_step(self, decode_ids, inputs_embeds=None):
        if self.fail_in_decode is not None:
            raise self.fail_in_decode
        return "hidden_next"

    def get_cache_len(self):
        return 4

    def cleanup(self, keep_cache: bool = False):
        self.cleanup_calls.append(keep_cache)
        if keep_cache:
            self.kv_wrapper.end_request()
        else:
            self.kv_wrapper.reset_for_new_sequence()
        self.executor.cleanup()


class _FakeGenerator:
    def __init__(self, *, steps_before_done: int = 1):
        self.constraint = None
        self.temperature = 0.0
        self.steps_before_done = steps_before_done
        self._calls = 0

    def set_generation_params(self, **kwargs):
        pass

    def set_prompt_ids(self, ids):
        pass

    def get_generated_tokens(self):
        return [42]


class _FakeStrategy:
    def __init__(self, generator):
        self._gen = generator

    def create_generator(self, defaults, resolver, tokenizer):
        return self._gen

    def process_output(self, generated_tokens, ctx):
        pass


class _FakeKvSession:
    def __init__(self):
        self.forgotten = 0
        self.recorded = 0

    def forget(self):
        self.forgotten += 1

    def record(self, *args, **kwargs):
        self.recorded += 1


def _build_handler(branch: str, *, served: bool, prefill_chunk: Optional[int], kv_session: Any,
                   persistent_mode: bool, session_factory):
    kv_cls = PtKVCachePlan if branch == "pytorch" else TrKVCachePlan
    kv_plan = _dummy_kv_plan(kv_cls, served=served, prefill_chunk=prefill_chunk)
    resolver = SimpleNamespace(resolved={}, resolve_all=lambda: {"status": "ok"})
    pkg = SimpleNamespace(
        topology={
            "components": {"model": {}, "lm_head": {}},
            "flow": {"type": "autoregressive_generation",
                     "generation": {"type": "autoregressive_text", "lm_component": "model", "head_component": "lm_head"}},
        },
        defaults={},
    )
    ctx = SimpleNamespace(
        pkg=pkg,
        plan=_dummy_plan(kv_plan),
        kv_session=kv_session,
        kv_tier=None,
        variable_resolver=resolver,
        modules={},
        constraint=None,
        scope=None,
        primary_device="cpu",
        persistent_mode=persistent_mode,
        speculative="none",
        executors={},
    )
    handler_cls = AutoregressiveHandler if branch == "pytorch" else TritonAutoregressiveHandler
    h = handler_cls.__new__(handler_cls)
    h.ctx = ctx
    h._active_session = None
    h._unloaded_lm = 0
    h._unloaded_non_lm = 0

    if branch == "pytorch":
        h._parse_device = lambda: "cpu"
        h._tokenize = lambda gen_info, device: torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        h._unload_non_lm_weights = lambda gen_info: setattr(h, "_unloaded_non_lm", h._unloaded_non_lm + 1)
        h._can_speculate_ngram = lambda *a, **k: False
        h._measuring_prefix = lambda *a, **k: iter(())

        def _pt_decode_steps(session, strategy, generator, hidden, batch_size):
            if session.fail_in_decode is not None:
                raise session.fail_in_decode
            yield 0
        h.decode_steps = _pt_decode_steps
    else:
        import nbxtensor as nt
        h._private_kv = None
        h._primary_kv_cache = None
        h._tokenize = lambda gen_info, device_idx: nt.Tensor.from_numpy(np.array([[1, 2, 3, 4]], dtype=np.int64), device="cpu")
        h._read_ids_to_list = lambda t: [1, 2, 3, 4]
        h._refuse_oversized_reservation = lambda n: None
        h._park_prefix_after_prefill = lambda *a, **k: None

        def _tr_decode_steps(session, strategy, generator, hidden, batch_size, prompt_ids):
            if session.fail_in_decode is not None:
                raise session.fail_in_decode
            yield 0
        h._decode_steps = _tr_decode_steps

    h._create_session = session_factory
    h._create_strategy = lambda gen_info, session: _FakeStrategy(_FakeGenerator())
    h._restore_prefix = lambda *a, **k: 0
    h._speaking = lambda steps, gen: (yield from steps)
    h._decode_audio_tokens = lambda tokens: None
    h._unload_component_weights = lambda name: setattr(h, "_unloaded_lm", h._unloaded_lm + 1)
    h._resolved_with_the_prefilled_ids = lambda input_ids: {"status": "ok"}
    return h


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("served, has_session, expected_chunk", [
    (True, False, 256),    # served stateless request -> uses prefill_chunk
    (False, False, None),  # one-shot `run` -> single pass (chunk=None)
    (False, True, 256),    # `run --turns` session -> keeps prefill_chunk
    (True, True, 256),     # served session turn -> uses prefill_chunk
])
def test_prefill_chunk_selection_both_branches(branch, served, has_session, expected_chunk):
    sessions: List[_FakeSession] = []
    kv_session = _FakeKvSession() if has_session else None

    def make_sess():
        s = _FakeSession(persistent=True)
        sessions.append(s)
        return s

    h = _build_handler(
        branch, served=served, prefill_chunk=256, kv_session=kv_session,
        persistent_mode=True, session_factory=make_sess,
    )
    out = drain(h.execute_steps())
    assert out["status"] == "ok"
    assert len(sessions) == 1
    assert sessions[0].seen_chunks == [expected_chunk]
    assert sessions[0].cleanup_calls == [has_session]
    assert h._active_session is None


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("where", ["prefill", "decode"])
def test_oom_in_served_request_cleans_up_and_next_request_succeeds(branch, where):
    oom = RuntimeError("CUDA out of memory")
    s1 = _FakeSession(
        persistent=True,
        fail_in_prefill=oom if where == "prefill" else None,
        fail_in_decode=oom if where == "decode" else None,
    )
    s2 = _FakeSession(persistent=True)
    it = iter([s1, s2])

    def make_sess():
        s = next(it)
        if branch == "triton":
            h._private_kv = s.kv_wrapper.cache
            h._primary_kv_cache = s.kv_wrapper.cache
        return s

    h = _build_handler(
        branch, served=True, prefill_chunk=256, kv_session=None,
        persistent_mode=True, session_factory=make_sess,
    )
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        drain(h.execute_steps())

    # OOM request released KV pages and executor arena without unloading persistent weights
    assert s1.cleanup_calls == [False]
    assert s1.kv_wrapper.cache.pages == 0
    assert s1.executor.arena_slots == []
    assert h._unloaded_lm == 0
    assert h._active_session is None
    if branch == "triton":
        assert h._private_kv is None
        assert h._primary_kv_cache is None

    # Next served request on the same persistent handler succeeds cleanly
    out = drain(h.execute_steps())
    assert out["status"] == "ok"
    assert s2.seen_chunks == [256]
    assert s2.cleanup_calls == [False]


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_cancelled_session_request_cleans_up_and_forgets_session(branch):
    s = _FakeSession(persistent=True)
    kv_session = _FakeKvSession()
    h = _build_handler(
        branch, served=True, prefill_chunk=256, kv_session=kv_session,
        persistent_mode=True, session_factory=lambda: s,
    )
    gen = h.execute_steps()
    next(gen)   # yields mid-prefill
    gen.close()  # simulates client disconnect / cancellation
    assert s.cleanup_calls == [False]
    assert s.kv_wrapper.cache.pages == 0
    assert s.executor.arena_slots == []
    assert kv_session.forgotten == 1
    assert h._active_session is None


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_non_persistent_error_unloads_lm_weights_and_cleans_up(branch):
    s = _FakeSession(persistent=False, fail_in_prefill=RuntimeError("boom"))
    h = _build_handler(
        branch, served=False, prefill_chunk=None, kv_session=None,
        persistent_mode=False, session_factory=lambda: s,
    )
    with pytest.raises(RuntimeError, match="boom"):
        drain(h.execute_steps())
    assert h._unloaded_lm == 1
    assert s.cleanup_calls == [False]
    assert s.kv_wrapper.cache.pages == 0


def test_codec_sound_3d_window_slice_both_branches(monkeypatch):
    """`_codec_sound` on a 3D `[1, 1, 47104]` SNAC output returns `[1, 1, 2048]` in PyTorch and Triton."""
    import nbxtensor as nt

    lo, hi = 2048, 4096
    codec = SimpleNamespace(component="codec.decoder", keep_samples=(lo, hi))
    arr = np.arange(47104, dtype=np.float32).reshape(1, 1, 47104)

    # PyTorch branch
    pt_h = AutoregressiveHandler.__new__(AutoregressiveHandler)
    pt_rv: Dict[str, Any] = {"codec.decoder.output_0": torch.from_numpy(arr.copy())}
    pt_h.ctx = SimpleNamespace(variable_resolver=SimpleNamespace(resolved=pt_rv))
    pt_h._parse_device = lambda: "cpu"
    pt_h._execute_component = lambda comp, mode, extra: None
    pt_out = pt_h._codec_sound(codec, {"codes": [1, 2, 3]})
    assert tuple(pt_out.shape) == (1, 1, hi - lo)
    assert np.array_equal(pt_out.numpy(), arr[:, :, lo:hi])

    # Triton branch (zero-torch nbxtensor Tensor: narrow(-1, lo, hi - lo))
    _orig_clone = nt.Tensor.clone
    def _cpu_safe_clone(self):
        if str(getattr(self, "device", "")).startswith("cpu"):
            return nt.Tensor.from_numpy(self.numpy().copy(), device="cpu")
        return _orig_clone(self)
    monkeypatch.setattr(nt.Tensor, "clone", _cpu_safe_clone)

    tr_h = TritonAutoregressiveHandler.__new__(TritonAutoregressiveHandler)
    tr_rv: Dict[str, Any] = {"codec.decoder.output_0": nt.Tensor.from_numpy(arr.copy(), device="cpu")}
    tr_h.ctx = SimpleNamespace(variable_resolver=SimpleNamespace(resolved=tr_rv))
    tr_h._execute_component = lambda comp, mode, extra: None
    tr_out = tr_h._codec_sound(codec, {})
    assert tuple(tr_out.shape) == (1, 1, hi - lo)
    assert np.array_equal(tr_out.numpy(), arr[:, :, lo:hi])


def _real_solver_plan(branch: str, tmp_path, serve: bool, monkeypatch, *, topo=None, defaults=None):
    from tests.unit.prism.test_the_plan_prices_every_cache_its_decoder_opens import (
        _Container,
        JANUS_TOPO,
        JANUS_KV,
    )
    from neurobrix.core.config import loader as _cfg_loader

    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.prism import solver as M
    else:
        from neurobrix.triton.prism import solver as M
        monkeypatch.setattr(M.PC, "chunk_record", lambda *a: {"candidates": []})
        monkeypatch.setattr(M.PC, "certified_times", lambda *a: None)
        monkeypatch.setattr(M.PC, "choose", lambda r, c, n, t: (c[-1], "certified"))

    monkeypatch.setattr(
        _cfg_loader,
        "get_vendor_config",
        lambda _v, _a: {"memory": {"state_page_granule_bytes": 65536, "async_release": False}},
    )
    monkeypatch.setattr(M.PC, "card_tables", lambda _s: ("nvidia", "volta", 32))
    s = M.PrismSolver()
    s._mode = "compiled" if branch == "pytorch" else "triton"
    s._serve_requested = serve
    s._serve_mode = serve
    s._component_dtypes = {"language_model": "float16", "gen_head": "float16"}
    t_spec = topo if topo is not None else JANUS_TOPO
    d_spec = defaults if defaults is not None else {"guidance_scale": 5.0, "max_tokens": 576}
    c = _Container(tmp_path, {**t_spec, "state": {"language_model": [JANUS_KV]}}, d_spec)
    c.cache_path = tmp_path
    return s._compute_kv_cache_plan(
        c, 16 * 2**30, SimpleNamespace(devices=[SimpleNamespace(index=0, has_unified_memory=False)]), ["cuda:0"]
    )


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("serve", [False, True])
def test_real_solver_states_served_flag(branch, serve, tmp_path, monkeypatch):
    """Both real PrismSolvers propagate `_serve_requested` onto `KVCachePlan.served`."""
    plan = _real_solver_plan(branch, tmp_path, serve, monkeypatch)
    assert plan is not None
    assert plan.served is serve


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_real_solver_disables_prefill_chunk_for_multi_sequence_plan(branch, tmp_path, monkeypatch):
    """A multi-sequence plan (e.g. guided autoregressive_image with CFG batch 2) gets no prefill_chunk
    in either PrismSolver, with an explicit reason."""
    plan = _real_solver_plan(branch, tmp_path, True, monkeypatch)
    assert plan is not None
    assert plan.served is True
    assert plan.prefill_chunk is None
    assert "one sequence" in plan.prefill_chunk_reason
    assert "2" in plan.prefill_chunk_reason


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("served", [False, True])
def test_guided_image_served_request_uses_one_pass(branch, served):
    """A guided autoregressive_image request (batch_size=2) prefills in one pass even on a served plan."""
    seen = []

    def _real_session():
        kw = SimpleNamespace(
            cache=SimpleNamespace(page_tokens=16, host_spill=None, card_pages=0, clear=lambda: None, truncate=lambda n: None),
            reset_for_new_sequence=lambda: None,
            reset=lambda: None,
            end_request=lambda: None,
            get_cache_len=lambda: 4,
        )
        ex = SimpleNamespace(device="cpu", _persistent=True, cleanup=lambda: None, enable_hidden_states_capture=lambda: None)
        if branch == "pytorch":
            pytest.importorskip("torch")
            from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession
            s = GraphLMSession(ex, kw, 8, ["input_ids"], False)
        else:
            from neurobrix.triton.session import TritonLMSession
            s = TritonLMSession(ex, kw, 8, ["input_ids"], False)
        s._prefill_one_pass = lambda ids, b, embeds=None: seen.append(("one_pass", b)) or "hidden"
        s.fail_in_decode = None
        return s

    h = _build_handler(
        branch, served=served, prefill_chunk=256, kv_session=None, persistent_mode=True, session_factory=_real_session
    )
    h.ctx.pkg.topology["flow"]["generation"]["type"] = "autoregressive_image"
    arr = np.array([[1, 2, 3, 4], [1, 0, 0, 4]], dtype=np.int64)
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        h._tokenize = lambda g, d: torch.tensor(arr)
    else:
        import nbxtensor as nt
        h._tokenize = lambda g, d: nt.Tensor.from_numpy(arr, device="cpu")
    h._finalize_execute = lambda *x, **k: {"status": "ok"}
    drain(h.execute_steps())
    assert seen == [("one_pass", 2)]

