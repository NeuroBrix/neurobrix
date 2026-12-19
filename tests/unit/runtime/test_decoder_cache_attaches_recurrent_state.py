"""open_decoder_cache attaches and resets hybrid recurrent state (GDR + causal conv1d) on both branches (#3636)."""
from __future__ import annotations

from types import SimpleNamespace
import pytest


def _hybrid_dag():
    return {
        "input_tensor_ids": ["input::inputs_embeds", "input::position_ids"],
        "execution_order": ["aten.scaled_dot_product_attention::0", "aten.custom::gated_delta_rule::0"],
        "tensors": {
            "input::inputs_embeds": {"shape": [1, 4, 64]},
            "input::position_ids": {"shape": [1, 4]},
            "q": {"shape": [1, 4, 4, 16]},
            "k": {"shape": [1, 2, 4, 16]},
            "v": {"shape": [1, 2, 4, 16]},
            "g_q": {"shape": [1, 4, 4, 16]},
            "g_k": {"shape": [1, 4, 4, 16]},
            "g_v": {"shape": [1, 4, 4, 16]},
            "g_g": {"shape": [1, 4, 4]},
            "g_b": {"shape": [1, 4, 4]},
            "g_out": {"shape": [1, 4, 4, 16]},
        },
        "ops": {
            "aten.scaled_dot_product_attention::0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["q", "k", "v"],
                "output_tensor_ids": ["attn_out"],
                "attributes": {},
            },
            "aten.custom::gated_delta_rule::0": {
                "op_type": "custom::gated_delta_rule",
                "input_tensor_ids": ["g_q", "g_k", "g_v", "g_g", "g_b"],
                "output_tensor_ids": ["g_out"],
                "attributes": {"qk_l2norm": True, "eps": 1e-6, "scale": 0.25},
            },
        },
    }


class _FakeExecutor:
    def __init__(self, dag):
        self._dag = dag
        self.dtype = "float16"
        self.vendor = None
        self.arch = None
        self._op_uid_interceptors = {}

    def register_op_uid_interceptors(self, mapping):
        self._op_uid_interceptors.update(mapping)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_open_decoder_cache_attaches_and_resets_recurrent_state(branch, monkeypatch):
    dag = _hybrid_dag()
    monkeypatch.setattr("neurobrix.core.flow.decoder_kv.decoder_self_attention_plan", lambda d: {
        "self_attn_uids": ["aten.scaled_dot_product_attention::0"],
        "cross_attn_uids": [], "arange_uids": [], "position_slice_uids": [], "position_cumsum_uids": [],
        "positions_input": "input::position_ids", "num_layers": 1, "num_heads": 4, "head_dim": 16,
    })
    ex = _FakeExecutor(dag)
    ctx = SimpleNamespace(executors={"model.language_model": ex}, scope=None, plan=SimpleNamespace(kv_cache_plan=None), kv_quant="none")

    if branch == "pytorch":
        from neurobrix.core.flow import decoder_cache as dc
        resets = []
        fake_wrapper = SimpleNamespace(
            get_interceptors=lambda: {"aten::scaled_dot_product_attention": lambda *a, **k: None},
            intercept_arange=lambda *a, **k: None,
            intercept_position_slice=lambda *a, **k: None,
            intercept_position_cumsum=lambda *a, **k: None,
            reset_for_new_sequence=lambda: resets.append("kv"),
        )
        ex._decoder_kv_wrapper = fake_wrapper
        w = dc.open_decoder_cache(ctx, "model.language_model", max_tokens=16)
        assert w is fake_wrapper
    else:
        from neurobrix.triton.flow import decoder_cache as dc
        resets = []
        fake_inter = SimpleNamespace(reset=lambda: resets.append("kv"))
        ex._decoder_kv_interceptor = fake_inter
        w = dc.open_decoder_cache(ctx, "model.language_model", max_tokens=16)
        assert w is fake_inter

    rec = getattr(ex, "_decoder_recurrent_state", None)
    assert rec is not None
    assert "aten.custom::gated_delta_rule::0" in ex._op_uid_interceptors
    # Populate state, then open again -> must reset cleanly without rebuilding
    rec.gdr_states["aten.custom::gated_delta_rule::0"] = "stale"
    dc.open_decoder_cache(ctx, "model.language_model", max_tokens=16)
    assert getattr(ex, "_decoder_recurrent_state") is rec
    assert rec.gdr_states == {}
