"""Card-less unit tests for causal AR sequence bucketing in Triton SpeechCFMLeg (zero Torch)."""
from types import SimpleNamespace

import numpy as np

from neurobrix.core.flow.speech_cfm import causal_ar_bucket, is_causal_backbone_dag
from neurobrix.triton.flow import speech_cfm as triton_speech_cfm
from neurobrix.triton.flow.speech_cfm import SpeechCFMLeg


class _FakeTensor:
    """Minimal numpy-backed tensor stub for card-less Triton flow unit tests."""

    def __init__(self, arr: np.ndarray, dtype=None):
        self._arr = np.asarray(arr)
        self.dtype = dtype or self._arr.dtype

    @property
    def shape(self):
        return self._arr.shape

    def __getitem__(self, item):
        return _FakeTensor(self._arr[item], dtype=self.dtype)

    def contiguous(self):
        return _FakeTensor(np.ascontiguousarray(self._arr), dtype=self.dtype)

    def to(self, dtype):
        return _FakeTensor(self._arr, dtype=dtype)

    def numpy(self):
        return self._arr


def test_is_causal_backbone_dag_accepts_triu_and_rejects_non_causal():
    causal_dag = {
        "ops": {
            "op0": {"op_type": "aten::triu"},
            "op1": {"op_type": "aten::bmm"},
            "op2": {"op_type": "aten::_softmax"},
            "op3": {"op_type": "custom::rms_norm"},
        }
    }
    assert is_causal_backbone_dag(causal_dag) is True
    assert is_causal_backbone_dag(None) is False
    assert is_causal_backbone_dag({}) is False
    assert is_causal_backbone_dag({"ops": {"op0": {"op_type": "aten::bmm"}}}) is False
    for bad in ("aten::mean", "aten::sum", "aten::var", "aten::std", "aten::batch_norm"):
        bad_dag = {
            "ops": {
                "op0": {"op_type": "aten::triu"},
                "op1": {"op_type": bad},
            }
        }
        assert is_causal_backbone_dag(bad_dag) is False


def test_causal_ar_bucket_powers_of_two():
    assert causal_ar_bucket(1) == 32
    assert causal_ar_bucket(12) == 32
    assert causal_ar_bucket(32) == 32
    assert causal_ar_bucket(33) == 64
    assert causal_ar_bucket(64) == 64
    assert causal_ar_bucket(65) == 128
    assert causal_ar_bucket(128) == 128
    assert causal_ar_bucket(129) == 256


def _make_leg(monkeypatch, backbone_dag, eos_at_step=3):
    monkeypatch.setattr(
        triton_speech_cfm.Tensor,
        "from_numpy",
        staticmethod(lambda arr, device=None: _FakeTensor(arr)),
    )
    monkeypatch.setattr(
        triton_speech_cfm.nbxtensor,
        "zeros",
        lambda shape, dtype=None, device=None: _FakeTensor(np.zeros(shape, dtype=np.float32), dtype=dtype),
    )
    monkeypatch.setattr(
        triton_speech_cfm.nbxtensor,
        "cat",
        lambda tensors, dim=0: _FakeTensor(
            np.concatenate([t._arr for t in tensors], axis=dim), dtype=tensors[0].dtype
        ),
    )

    sp = {
        "codec_eos_token_id": 9,
        "min_new_token": 0,
        "max_new_token": 5,
        "talker_sampling": {
            "temperature": 1e-6,
            "top_p": 1.0,
            "top_k": 1,
            "top_min_tokens_to_keep": 1,
            "repetition_penalty": 1.0,
            "repetition_window": 4,
        },
    }
    comps = {
        "backbone": "tts.model",
        "codec_head": "tts.head",
        "codec_embedding": "tts.cemb",
    }
    bb_exec = SimpleNamespace(_dag=backbone_dag)
    ctx = SimpleNamespace(
        executors={"tts.model": bb_exec},
        variable_resolver=SimpleNamespace(resolved={}),
    )
    engine = SimpleNamespace(ctx=ctx, _ensure_weights_loaded=lambda comp: None)
    leg = SpeechCFMLeg(engine)

    recorded = []
    step_counter = {"n": 0}

    def _fake_run(comp, **inputs):
        if comp == "tts.model":
            embeds = inputs["inputs_embeds"]
            pos = inputs["position_ids"]
            recorded.append((tuple(embeds.shape), tuple(pos.shape), id(pos)))
            B = int(embeds.shape[1])
            H = int(embeds.shape[2])
            # Distinct marker per sequence position: reading hidden[:, -1:] instead of
            # hidden[:, S - 1 : S] fails the assertion in tts.head below.
            arr = np.zeros((1, B, H), dtype=np.float32)
            for p in range(B):
                arr[0, p, 0] = float(p + 1)
            return _FakeTensor(arr)
        if comp == "tts.head":
            last_val = int(round(float(inputs["input"].numpy()[0, 0, 0])))
            step_counter["n"] += 1
            logits = np.full((1, 1, 10), -10.0, dtype=np.float32)
            expected_S = 2 + step_counter["n"]
            assert last_val == expected_S, f"expected row S-1 (marker {expected_S}), got {last_val}"
            tok = 9 if step_counter["n"] > eos_at_step else (step_counter["n"] + 1)
            logits[0, 0, tok] = 10.0
            return _FakeTensor(logits)
        if comp == "tts.cemb":
            return _FakeTensor(np.ones((1, 1, 4), dtype=np.float32))
        raise AssertionError(f"unexpected comp {comp}")

    leg._run = _fake_run
    return leg, sp, comps, recorded


def test_triton_speech_cfm_buckets_causal_backbone_and_reads_true_last_position(monkeypatch):
    causal_dag = {"ops": {"op0": {"op_type": "aten::triu"}, "op1": {"op_type": "aten::bmm"}}}
    leg, sp, comps, recorded = _make_leg(monkeypatch, causal_dag, eos_at_step=3)
    prefix = _FakeTensor(np.ones((1, 3, 4), dtype=np.float32))
    codes = leg._generate_codec_codes(sp, comps, prefix, seed=42, dtype=np.float32)
    assert codes == [2, 3, 4]
    # All 4 calls (S=3,4,5,6) must share constant bucket shape (1, 32, 4) and cached position_ids
    assert [r[0] for r in recorded] == [(1, 32, 4)] * 4
    assert [r[1] for r in recorded] == [(1, 32)] * 4
    assert len({r[2] for r in recorded}) == 1


def test_triton_speech_cfm_does_not_bucket_non_causal_backbone(monkeypatch):
    non_causal_dag = {"ops": {"op0": {"op_type": "aten::bmm"}}}
    leg, sp, comps, recorded = _make_leg(monkeypatch, non_causal_dag, eos_at_step=2)
    prefix = _FakeTensor(np.ones((1, 3, 4), dtype=np.float32))
    codes = leg._generate_codec_codes(sp, comps, prefix, seed=42, dtype=np.float32)
    assert codes == [2, 3]
    assert [r[0] for r in recorded] == [(1, 3, 4), (1, 4, 4), (1, 5, 4)]
