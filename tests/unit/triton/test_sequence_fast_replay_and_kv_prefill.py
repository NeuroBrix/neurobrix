"""Card-less unit tests for Sequence.run() FrozenPlan fast-path and GQA prefill view."""
from __future__ import annotations

from types import SimpleNamespace

from neurobrix.triton import kv_cache as kv_mod
from neurobrix.triton import replay as replay_mod
from neurobrix.triton import sequence as seq_mod


def test_sequence_run_fast_replay_skips_dtype_and_reset_run_caches(monkeypatch) -> None:
    """Already-captured FrozenPlan replay skips set_compute_dtype / reset_run_caches housekeeping."""
    import nbxtensor.dtype as dt_mod
    import nbxtensor.tuning as tuning_mod

    events = []

    monkeypatch.setattr(seq_mod, "invalidate_device_cache", lambda: events.append("invalidate"))
    monkeypatch.setattr(seq_mod._nbx_device, "select_for_launch", lambda d: events.append(("select", d)))
    monkeypatch.setattr(dt_mod, "get_compute_dtype", lambda: "float16")
    monkeypatch.setattr(dt_mod, "get_activations_fp16_safe", lambda: True)
    monkeypatch.setattr(dt_mod, "set_compute_dtype", lambda v: events.append(("set_dt", v)))
    monkeypatch.setattr(dt_mod, "set_activations_fp16_safe", lambda v: events.append(("set_safe", v)))
    monkeypatch.setattr(tuning_mod, "reset_run_caches", lambda: events.append("reset_caches"))

    monkeypatch.setattr(replay_mod, "ENABLED", True)
    monkeypatch.setattr(replay_mod, "signature", lambda _s: ("sig",))

    class _FakePlan(replay_mod.FrozenPlan):
        launches = 1

        def replay(self, _arena):
            events.append("plan_replay")

    plan = _FakePlan.__new__(_FakePlan)

    seq = seq_mod.TritonSequence.__new__(seq_mod.TritonSequence)
    seq.device_idx = 0
    seq.dag = {"component_name": "lm"}
    seq._is_multi_device = False
    seq._compute_dtype = "float16"
    seq._activations_fp16_safe = True
    seq._arena = []
    seq._replay_plans = {("sig",): plan}
    seq._deferred_weight_bind = {"w": 1}
    seq._the_replayed_weights_are_the_bound_ones = lambda: {"out": 42}

    out = seq.run()
    assert out == {"out": 42}
    assert events == ["invalidate", ("select", 0), "plan_replay"]
    assert "_deferred_weight_bind" not in seq.__dict__

    # Non-FrozenPlan run still enters full housekeeping + maybe_run
    events.clear()
    seq._replay_plans = {}
    monkeypatch.setattr(replay_mod, "maybe_run", lambda *_a, **_kw: events.append("maybe_run") or True)
    seq.run()
    assert ("set_dt", "float16") in events
    assert "reset_caches" in events
    assert "maybe_run" in events


def test_gqa_prefill_passes_view_without_contiguous(monkeypatch) -> None:
    """TritonAttentionInterceptor GQA prefill passes one_head_per_group view directly to cache.prefill."""
    import nbxtensor.memory as mem_mod

    class _FakeTensor:
        def __init__(self, tag: str, dtype: str = "float16") -> None:
            self.tag = tag
            self.dtype = dtype
            self.shape = (1, 4, 8, 64)

        def contiguous(self):
            raise AssertionError("GQA prefill should not call .contiguous() on k_for_cache / v_for_cache")

        def to(self, dt):
            return self

    monkeypatch.setattr(mem_mod, "keys_seq_major", lambda q, k, _pt: k)
    monkeypatch.setattr(mem_mod, "one_head_per_group", lambda t, _h, _g: _FakeTensor(f"view({t.tag})"))
    import nbxtensor.nn.functional as nbx_fn
    monkeypatch.setattr(nbx_fn, "scaled_dot_product_attention", lambda q, k, v, **_kw: "attn_out")

    prefilled = []
    fake_cache = SimpleNamespace(
        num_kv_heads=2,
        dtype="float16",
        prefill=lambda layer_idx, k, v: prefilled.append((layer_idx, k.tag, v.tag)),
    )
    it = kv_mod.TritonAttentionInterceptor(fake_cache, num_heads=4)
    it._gqa_group_size = 2

    q, k, v = _FakeTensor("q"), _FakeTensor("k"), _FakeTensor("v")
    out = it.intercept_flash(q, k, v, layer_idx=0)
    assert out == "attn_out"
    assert prefilled == [(0, "view(k)", "view(v)")]
