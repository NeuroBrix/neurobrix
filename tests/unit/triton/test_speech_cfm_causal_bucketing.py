"""Unit tests for universal causal AR sequence bucketing in speech_cfm (zero torch)."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow.speech_cfm import (
    CAUSAL_AR_MIN_BUCKET,
    causal_ar_bucket,
    is_causal_backbone_dag,
)


def _causal_softmax_dag(extra_ops=None):
    ops = {
        "aten.full::0": {"op_type": "aten::full", "input_tensor_ids": [], "output_tensor_ids": ["t_full"]},
        "aten.triu::0": {"op_type": "aten::triu", "input_tensor_ids": ["t_full"], "output_tensor_ids": ["t_mask"]},
        "aten.bmm::0": {"op_type": "aten::bmm", "input_tensor_ids": ["q", "k"], "output_tensor_ids": ["t_scores"]},
        "aten.add::0": {"op_type": "aten::add", "input_tensor_ids": ["t_scores", "t_mask"], "output_tensor_ids": ["t_masked"]},
        "aten._softmax::0": {"op_type": "aten::_softmax", "input_tensor_ids": ["t_masked"], "output_tensor_ids": ["t_attn"]},
        "custom.rms_norm::0": {"op_type": "custom::rms_norm", "input_tensor_ids": ["x"], "output_tensor_ids": ["t_norm"]},
    }
    if extra_ops:
        ops.update(extra_ops)
    return {"ops": ops}


def test_is_causal_backbone_dag_topological_proof_and_allow_list():
    # Causal explicit softmax fed by triu mask
    assert is_causal_backbone_dag(_causal_softmax_dag()) is True

    # Causal SDPA with is_causal=True
    sdpa_causal = {
        "ops": {
            "sdpa::0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["q", "k", "v"],
                "output_tensor_ids": ["o"],
                "attributes": {"kwargs": {"is_causal": True}},
            }
        }
    }
    assert is_causal_backbone_dag(sdpa_causal) is True

    # Bidirectional SDPA with an unrelated aten::triu elsewhere MUST be refused
    bidir_with_stray_triu = {
        "ops": {
            "triu::0": {"op_type": "aten::triu", "input_tensor_ids": ["a"], "output_tensor_ids": ["stray"]},
            "sdpa::0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["q", "k", "v"],
                "output_tensor_ids": ["o"],
                "attributes": {"kwargs": {"is_causal": False}},
            },
        }
    }
    assert is_causal_backbone_dag(bidir_with_stray_triu) is False

    # Non-causal ops outside strict position-wise allow-list MUST be refused
    for bad_op in ("aten::conv1d", "aten::cumsum", "aten::amax", "aten::flip", "aten::mean", "aten::batch_norm"):
        dag = _causal_softmax_dag({"bad::0": {"op_type": bad_op, "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]}})
        assert is_causal_backbone_dag(dag) is False, f"{bad_op} should disable causal bucketing"

    assert is_causal_backbone_dag(None) is False
    assert is_causal_backbone_dag({"ops": {}}) is False


def test_causal_ar_bucket_power_of_two_and_max_pos_bound():
    assert causal_ar_bucket(1, CAUSAL_AR_MIN_BUCKET) == 32
    assert causal_ar_bucket(32, CAUSAL_AR_MIN_BUCKET) == 32
    assert causal_ar_bucket(33, CAUSAL_AR_MIN_BUCKET) == 64
    assert causal_ar_bucket(64, CAUSAL_AR_MIN_BUCKET) == 64
    assert causal_ar_bucket(65, CAUSAL_AR_MIN_BUCKET) == 128
    # Cap at max_pos, never pad past backbone position range
    assert causal_ar_bucket(150, CAUSAL_AR_MIN_BUCKET, max_pos=200) == 200
    assert causal_ar_bucket(200, CAUSAL_AR_MIN_BUCKET, max_pos=200) == 200
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        causal_ar_bucket(201, CAUSAL_AR_MIN_BUCKET, max_pos=200)


def test_triton_speech_cfm_buckets_and_caches_position_ids_by_identity(monkeypatch):
    import neurobrix.triton.flow.speech_cfm as mod

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype

        def __getitem__(self, item):
            return _FakeTensor(self._arr[item])

        def contiguous(self):
            return self

        def to(self, dtype=None):
            return self

        def numpy(self):
            return self._arr

    from_numpy_calls = []

    def _fake_from_numpy(arr, device=None):
        t = _FakeTensor(arr)
        from_numpy_calls.append(t)
        return t

    monkeypatch.setattr(mod.Tensor, "from_numpy", staticmethod(_fake_from_numpy))
    monkeypatch.setattr(mod.nbxtensor, "zeros", lambda shape, dtype=None, device=None: _FakeTensor(np.zeros(shape, dtype=np.float32)))
    monkeypatch.setattr(mod.nbxtensor, "cat", lambda ts, dim=0: _FakeTensor(np.concatenate([t._arr for t in ts], axis=dim)))

    seen_shapes = []
    seen_pos_objs = []
    seen_last_values = []

    class _FakeLeg(mod.SpeechCFMLeg):
        def _run(self, comp, **inputs):
            if comp == "bb":
                feed = inputs["inputs_embeds"]
                pos = inputs["position_ids"]
                seen_shapes.append(feed.shape)
                seen_pos_objs.append(pos)
                # Return hidden where each position holds its own index value
                return _FakeTensor(feed._arr.copy())
            if comp == "head":
                seen_last_values.append(float(inputs["input"]._arr[0, 0, 0]))
                logits = np.full((1, 1, 8), -10.0, dtype=np.float32)
                logits[0, 0, 3 if len(seen_last_values) < 4 else 7] = 10.0
                return _FakeTensor(logits)
            if comp == "cemb":
                val = float(len(seen_last_values)) + 10.0
                return _FakeTensor(np.full((1, 1, 4), val, dtype=np.float32))
            raise AssertionError(f"unexpected comp {comp}")

    fake_bb = SimpleNamespace(_dag=_causal_softmax_dag())
    ctx = SimpleNamespace(executors={"bb": fake_bb}, variable_resolver=SimpleNamespace(resolved={}))
    engine = SimpleNamespace(ctx=ctx, _ensure_weights_loaded=lambda name: None)
    leg = _FakeLeg(engine)
    leg._dev = 0

    sp = {
        "codec_eos_token_id": 7,
        "min_new_token": 0,
        "max_new_token": 10,
        "talker_sampling": {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "top_min_tokens_to_keep": 1,
            "repetition_penalty": 1.0,
            "repetition_window": 16,
        },
    }
    comps = {"backbone": "bb", "codec_head": "head", "codec_embedding": "cemb"}
    prefix = _FakeTensor(np.arange(1, 31, dtype=np.float32).reshape(1, 30, 1).repeat(4, axis=2))

    codes = leg._generate_codec_codes(sp, comps, prefix, seed=42, dtype=mod.DType.float32)
    assert codes == [3, 3, 3]
    # Steps S=30, 31, 32 all use bucket 32; S=33 uses bucket 64 (capped at max_pos=40 -> 40)
    assert seen_shapes == [(1, 32, 4), (1, 32, 4), (1, 32, 4), (1, 40, 4)]
    # Identity check kills M5 mutant (cached position_ids reused across steps in same bucket)
    assert seen_pos_objs[0] is seen_pos_objs[1]
    assert seen_pos_objs[1] is seen_pos_objs[2]
    assert seen_pos_objs[3] is not seen_pos_objs[0]
    # Real last token read from hidden[:, S-1:S], never the zero-padded tail
    assert seen_last_values == [30.0, 11.0, 12.0, 13.0]
