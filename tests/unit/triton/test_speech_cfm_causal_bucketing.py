"""Unit tests for universal causal AR sequence bucketing in speech_cfm (zero torch)."""
from types import SimpleNamespace

import numpy as np

from neurobrix.core.flow.speech_cfm import (
    CAUSAL_AR_MIN_BUCKET,
    causal_ar_bucket,
    is_causal_backbone_dag,
)


def _causal_softmax_dag(extra_ops=None, *, diag=1, fill_val=-3.3895313892515355e38):
    """Realistic Llama-style causal mask chain: full(-inf) -> triu(diag) -> mul -> unsqueeze -> slice -> expand -> add -> _to_copy -> _softmax."""
    ops = {
        "aten.full::0": {
            "op_type": "aten::full",
            "input_tensor_ids": [],
            "output_tensor_ids": ["t_full"],
            "attributes": {"args": [{"type": "list", "value": [16, 16]}, {"type": "scalar", "value": fill_val}]},
        },
        "aten.triu::0": {
            "op_type": "aten::triu",
            "input_tensor_ids": ["t_full"],
            "output_tensor_ids": ["t_triu"],
            "attributes": {"args": [{"type": "tensor", "tensor_id": "t_full"}, {"type": "scalar", "value": diag}]},
        },
        "aten.mul::0": {"op_type": "aten::mul", "input_tensor_ids": ["t_triu", "t_gt"], "output_tensor_ids": ["t_mul"]},
        "aten.unsqueeze::0": {"op_type": "aten::unsqueeze", "input_tensor_ids": ["t_mul"], "output_tensor_ids": ["t_unsq"]},
        "aten.slice::0": {"op_type": "aten::slice", "input_tensor_ids": ["t_unsq"], "output_tensor_ids": ["t_sl"], "attributes": {"dim": 2, "start": 0}},
        "aten.expand::0": {"op_type": "aten::expand", "input_tensor_ids": ["t_sl"], "output_tensor_ids": ["t_mask"]},
        "aten.bmm::0": {"op_type": "aten::bmm", "input_tensor_ids": ["q", "k"], "output_tensor_ids": ["t_scores"]},
        "aten.add::0": {"op_type": "aten::add", "input_tensor_ids": ["t_scores", "t_mask"], "output_tensor_ids": ["t_masked"]},
        "aten._to_copy::0": {"op_type": "aten::_to_copy", "input_tensor_ids": ["t_masked"], "output_tensor_ids": ["t_fp32"]},
        "aten._softmax::0": {"op_type": "aten::_softmax", "input_tensor_ids": ["t_fp32"], "output_tensor_ids": ["t_attn"]},
        "custom.rms_norm::0": {"op_type": "custom::rms_norm", "input_tensor_ids": ["x"], "output_tensor_ids": ["t_norm"]},
    }
    if extra_ops:
        ops.update(extra_ops)
    return {"ops": ops}


def test_is_causal_backbone_dag_kills_direction_axis_and_mutant_probes():
    # Kills N5: causal mask propagated through mul -> unsqueeze -> slice -> expand -> add -> _to_copy -> _softmax
    assert is_causal_backbone_dag(_causal_softmax_dag()) is True

    # Kills N4: graph with NO attention op must return False
    no_attn = {"ops": {"norm::0": {"op_type": "custom::rms_norm", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]}}}
    assert is_causal_backbone_dag(no_attn) is False

    # Kills N3: bidirectional softmax alongside a causal softmax must return False
    bidir_plus_causal = _causal_softmax_dag({
        "aten._softmax::1": {"op_type": "aten::_softmax", "input_tensor_ids": ["raw_scores"], "output_tensor_ids": ["t_bidir"]},
    })
    assert is_causal_backbone_dag(bidir_plus_causal) is False

    # Wrong triu diagonals (0, 2, -1) or non-neg-inf fill MUST be refused
    for bad_diag in (0, 2, -1):
        assert is_causal_backbone_dag(_causal_softmax_dag(diag=bad_diag)) is False
    assert is_causal_backbone_dag(_causal_softmax_dag(fill_val=1.0)) is False

    # Anti-causal tril(-inf, diagonal=-1) MUST be refused
    anti_causal_tril = {
        "ops": {
            "aten.full::0": {"op_type": "aten::full", "input_tensor_ids": [], "output_tensor_ids": ["f"], "attributes": {"args": [[], {"type": "scalar", "value": float("-inf")}]}},
            "aten.tril::0": {"op_type": "aten::tril", "input_tensor_ids": ["f"], "output_tensor_ids": ["m"], "attributes": {"args": [{"type": "tensor", "tensor_id": "f"}, {"type": "scalar", "value": -1}]}},
            "aten.add::0": {"op_type": "aten::add", "input_tensor_ids": ["s", "m"], "output_tensor_ids": ["sm"]},
            "aten._softmax::0": {"op_type": "aten::_softmax", "input_tensor_ids": ["sm"], "output_tensor_ids": ["a"]},
        }
    }
    assert is_causal_backbone_dag(anti_causal_tril) is False

    # dead_causal_mask chain: tril(0) -> logical_not -> where(-inf, 0.0) -> SDPA MUST be accepted
    tril_where_sdpa = {
        "ops": {
            "ones::0": {"op_type": "aten::ones", "input_tensor_ids": [], "output_tensor_ids": ["o"]},
            "tril::0": {"op_type": "aten::tril", "input_tensor_ids": ["o"], "output_tensor_ids": ["tr"], "attributes": {"args": [{"type": "tensor", "tensor_id": "o"}, {"type": "scalar", "value": 0}]}},
            "lnot::0": {"op_type": "aten::logical_not", "input_tensor_ids": ["tr"], "output_tensor_ids": ["ln"]},
            "ninf::0": {"op_type": "aten::scalar_tensor", "input_tensor_ids": [], "output_tensor_ids": ["sn"], "attributes": {"args": [{"type": "scalar", "value": float("-inf")}]}},
            "zero::0": {"op_type": "aten::scalar_tensor", "input_tensor_ids": [], "output_tensor_ids": ["sz"], "attributes": {"args": [{"type": "scalar", "value": 0.0}]}},
            "where::0": {"op_type": "aten::where", "input_tensor_ids": ["ln", "sn", "sz"], "output_tensor_ids": ["mask"]},
            "sdpa::0": {"op_type": "aten::scaled_dot_product_attention", "input_tensor_ids": ["q", "k", "v", "mask"], "output_tensor_ids": ["out"]},
        }
    }
    assert is_causal_backbone_dag(tril_where_sdpa) is True

    # Sequence-axis slice+cat look-ahead shift MUST be refused
    seq_cat = _causal_softmax_dag({
        "aten.cat::0": {"op_type": "aten::cat", "input_tensor_ids": ["x1", "x2"], "output_tensor_ids": ["xc"], "attributes": {"dim": 1}},
    })
    assert is_causal_backbone_dag(seq_cat) is False
    seq_slice_shift = _causal_softmax_dag({
        "aten.slice::9": {"op_type": "aten::slice", "input_tensor_ids": ["x"], "output_tensor_ids": ["xs"], "input_shapes": [[1, 32, 64]], "attributes": {"dim": 1, "start": 1}},
    })
    assert is_causal_backbone_dag(seq_slice_shift) is False

    # Bidirectional SDPA with stray triu and non-causal ops outside allow-list MUST be refused
    bidir_stray = {
        "ops": {
            "full::0": {"op_type": "aten::full", "input_tensor_ids": [], "output_tensor_ids": ["f"], "attributes": {"args": [[], {"type": "scalar", "value": float("-inf")}]}},
            "triu::0": {"op_type": "aten::triu", "input_tensor_ids": ["f"], "output_tensor_ids": ["stray"], "attributes": {"args": [{"type": "tensor", "tensor_id": "f"}, {"type": "scalar", "value": 1}]}},
            "sdpa::0": {"op_type": "aten::scaled_dot_product_attention", "input_tensor_ids": ["q", "k", "v"], "output_tensor_ids": ["o"], "attributes": {"kwargs": {"is_causal": False}}},
        }
    }
    assert is_causal_backbone_dag(bidir_stray) is False
    for bad_op in ("aten::conv1d", "aten::cumsum", "aten::amax", "aten::flip", "aten::mean", "aten::batch_norm"):
        assert is_causal_backbone_dag(_causal_softmax_dag({"bad::0": {"op_type": bad_op, "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]}})) is False


def test_causal_ar_bucket_power_of_two():
    assert causal_ar_bucket(1, CAUSAL_AR_MIN_BUCKET) == 32
    assert causal_ar_bucket(32, CAUSAL_AR_MIN_BUCKET) == 32
    assert causal_ar_bucket(33, CAUSAL_AR_MIN_BUCKET) == 64
    assert causal_ar_bucket(64, CAUSAL_AR_MIN_BUCKET) == 64
    assert causal_ar_bucket(65, CAUSAL_AR_MIN_BUCKET) == 128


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

    monkeypatch.setattr(mod.Tensor, "from_numpy", staticmethod(lambda arr, device=None: _FakeTensor(arr)))
    monkeypatch.setattr(mod.nbxtensor, "zeros", lambda shape, dtype=None, device=None: _FakeTensor(np.zeros(shape, dtype=np.float32)))
    monkeypatch.setattr(mod.nbxtensor, "cat", lambda ts, dim=0: _FakeTensor(np.concatenate([t._arr for t in ts], axis=dim)))

    seen_shapes, seen_pos_objs, seen_last_values = [], [], []

    class _FakeLeg(mod.SpeechCFMLeg):
        def _run(self, comp, **inputs):
            if comp == "bb":
                seen_shapes.append(inputs["inputs_embeds"].shape)
                seen_pos_objs.append(inputs["position_ids"])
                return _FakeTensor(inputs["inputs_embeds"]._arr.copy())
            if comp == "head":
                seen_last_values.append(float(inputs["input"]._arr[0, 0, 0]))
                logits = np.full((1, 1, 8), -10.0, dtype=np.float32)
                logits[0, 0, 3 if len(seen_last_values) < 4 else 7] = 10.0
                return _FakeTensor(logits)
            if comp == "cemb":
                return _FakeTensor(np.full((1, 1, 4), float(len(seen_last_values)) + 10.0, dtype=np.float32))
            raise AssertionError(comp)

    fake_bb = SimpleNamespace(_dag=_causal_softmax_dag())
    ctx = SimpleNamespace(executors={"bb": fake_bb}, variable_resolver=SimpleNamespace(resolved={}))
    leg = _FakeLeg(SimpleNamespace(ctx=ctx, _ensure_weights_loaded=lambda name: None))
    leg._dev = 0

    sp = {
        "codec_eos_token_id": 7, "min_new_token": 0, "max_new_token": 10,
        "talker_sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "top_min_tokens_to_keep": 1, "repetition_penalty": 1.0, "repetition_window": 16},
    }
    prefix = _FakeTensor(np.arange(1, 31, dtype=np.float32).reshape(1, 30, 1).repeat(4, axis=2))
    codes = leg._generate_codec_codes(sp, {"backbone": "bb", "codec_head": "head", "codec_embedding": "cemb"}, prefix, seed=42, dtype=mod.DType.float32)
    assert codes == [3, 3, 3]
    assert seen_shapes == [(1, 32, 4), (1, 32, 4), (1, 32, 4), (1, 64, 4)]
    assert seen_pos_objs[0] is seen_pos_objs[1] is seen_pos_objs[2]
    assert seen_pos_objs[3] is not seen_pos_objs[0]
    assert seen_last_values == [30.0, 11.0, 12.0, 13.0]
