"""Unit tests for universal causal AR sequence bucketing in speech_cfm (zero torch)."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow.speech_cfm import (
    CAUSAL_AR_MIN_BUCKET,
    backbone_extent,
    backbone_rows,
    causal_ar_bucket,
    causal_backbone_facts,
    causal_backbone_max_positions,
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
        "aten.add::0": {"op_type": "aten::add", "input_tensor_ids": ["t_scores", "t_mask"], "output_tensor_ids": ["t_masked"], "attributes": {"kwargs": {"alpha": 1}}},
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
            "aten.add::0": {"op_type": "aten::add", "input_tensor_ids": ["s", "m"], "output_tensor_ids": ["sm"], "attributes": {"kwargs": {"alpha": 1}}},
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
            "sdpa::0": {"op_type": "aten::scaled_dot_product_attention", "input_tensor_ids": ["q", "k", "v", "mask"], "output_tensor_ids": ["out"], "attributes": {"kwargs": {"is_causal": False}}},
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
    ctx = SimpleNamespace(executors={"bb": fake_bb}, compute_dtype={"bb": mod.DType.float32}.__getitem__,
                          variable_resolver=SimpleNamespace(resolved={}))
    leg = _FakeLeg(SimpleNamespace(ctx=ctx, _ensure_weights_loaded=lambda name: None))
    leg._dev = 0

    sp = {
        "codec_eos_token_id": 7, "min_new_token": 0, "max_new_token": 10,
        "talker_sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "top_min_tokens_to_keep": 1, "repetition_penalty": 1.0, "repetition_window": 16},
    }
    prefix = _FakeTensor(np.arange(1, 31, dtype=np.float32).reshape(1, 30, 1).repeat(4, axis=2))
    codes = leg._generate_codec_codes(sp, {"backbone": "bb", "codec_head": "head", "codec_embedding": "cemb"}, prefix, seed=42)
    assert codes == [3, 3, 3]
    assert seen_shapes == [(1, 32, 4), (1, 32, 4), (1, 32, 4), (1, 64, 4)]
    assert seen_pos_objs[0] is seen_pos_objs[1] is seen_pos_objs[2]
    assert seen_pos_objs[3] is not seen_pos_objs[0]
    assert seen_last_values == [30.0, 11.0, 12.0, 13.0]


def test_is_causal_backbone_dag_refuses_sequence_mixing_contraction_transpose_and_index():
    # 1. token_mixing_matmul_over_seq: aten::matmul not feeding causal softmax and not K=1 outer product
    token_mix_matmul = _causal_softmax_dag({
        "mm_seq::0": {
            "op_type": "aten::matmul",
            "input_tensor_ids": ["param::mix_s", "input::inputs_embeds"],
            "output_tensor_ids": ["mixed"],
            "attributes": {},
        },
    })
    assert is_causal_backbone_dag(token_mix_matmul) is False

    # 2. transpose_seq_to_last_plus_linear (both with explicit 3D shapes and with omitted shapes)
    for tensors in ({"input::inputs_embeds": {"shape": [1, 16, 64]}}, {}):
        trans_linear = _causal_softmax_dag({
            "tr::0": {
                "op_type": "aten::transpose",
                "input_tensor_ids": ["input::inputs_embeds"],
                "output_tensor_ids": ["x_t"],
                "attributes": {"dim0": 1, "dim1": 2},
            },
            "lin::0": {
                "op_type": "aten::linear",
                "input_tensor_ids": ["x_t", "param::w_seq"],
                "output_tensor_ids": ["y_t"],
                "attributes": {},
            },
        })
        if tensors:
            trans_linear["tensors"] = tensors
        assert is_causal_backbone_dag(trans_linear) is False

    # 3. index_select_on_seq_axis (dim=1)
    idx_select = _causal_softmax_dag({
        "idx::0": {
            "op_type": "aten::index_select",
            "input_tensor_ids": ["input::inputs_embeds", "idx_t"],
            "output_tensor_ids": ["gathered"],
            "attributes": {"dim": 1},
        },
    })
    assert is_causal_backbone_dag(idx_select) is False

    # 4. permute moving seq axis to last and aten::t on an activation
    perm_seq = _causal_softmax_dag({
        "perm::0": {
            "op_type": "aten::permute",
            "input_tensor_ids": ["input::inputs_embeds"],
            "output_tensor_ids": ["x_p"],
            "attributes": {"dims": [0, 2, 1]},
        },
    })
    perm_seq["tensors"] = {"input::inputs_embeds": {"shape": [1, 16, 64]}}
    assert is_causal_backbone_dag(perm_seq) is False

    t_act = _causal_softmax_dag({
        "t::0": {
            "op_type": "aten::t",
            "input_tensor_ids": ["input::inputs_embeds"],
            "output_tensor_ids": ["x_t"],
            "attributes": {},
        },
    })
    assert is_causal_backbone_dag(t_act) is False


def test_is_causal_backbone_dag_kills_triu_source_tril_diag_and_where_fill_mutants():
    # M13: triu(diagonal=1) fed by non-full op (even if attrs carry -inf) MUST be refused
    non_full_triu = {
        "ops": {
            "zeros::0": {
                "op_type": "aten::zeros",
                "input_tensor_ids": [],
                "output_tensor_ids": ["z"],
                "attributes": {"args": [[4, 4], {"type": "scalar", "value": float("-inf")}]},
            },
            "triu::0": {
                "op_type": "aten::triu",
                "input_tensor_ids": ["z"],
                "output_tensor_ids": ["m"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "z"}, {"type": "scalar", "value": 1}]},
            },
            "add::0": {"op_type": "aten::add", "input_tensor_ids": ["scores", "m"], "output_tensor_ids": ["masked"], "attributes": {"kwargs": {"alpha": 1}}},
            "sm::0": {"op_type": "aten::_softmax", "input_tensor_ids": ["masked"], "output_tensor_ids": ["probs"], "attributes": {}},
        }
    }
    assert is_causal_backbone_dag(non_full_triu) is False

    # M14: tril(diagonal != 0) -> logical_not -> where(-inf, 0.0) MUST be refused
    for bad_diag in (1, -1):
        bad_tril = {
            "ops": {
                "tril::0": {"op_type": "aten::tril", "input_tensor_ids": ["ones"], "output_tensor_ids": ["lo"], "attributes": {"diagonal": bad_diag}},
                "not::0": {"op_type": "aten::logical_not", "input_tensor_ids": ["lo"], "output_tensor_ids": ["hi"], "attributes": {}},
                "f_neg::0": {"op_type": "aten::full", "input_tensor_ids": [], "output_tensor_ids": ["neg"], "attributes": {"args": [[], float("-inf")]}},
                "f_zero::0": {"op_type": "aten::full", "input_tensor_ids": [], "output_tensor_ids": ["zero"], "attributes": {"args": [[], 0.0]}},
                "where::0": {"op_type": "aten::where", "input_tensor_ids": ["hi", "neg", "zero"], "output_tensor_ids": ["m"], "attributes": {}},
                "add::0": {"op_type": "aten::add", "input_tensor_ids": ["scores", "m"], "output_tensor_ids": ["masked"], "attributes": {"kwargs": {"alpha": 1}}},
                "sm::0": {"op_type": "aten::_softmax", "input_tensor_ids": ["masked"], "output_tensor_ids": ["probs"], "attributes": {}},
            }
        }
        assert is_causal_backbone_dag(bad_tril) is False

    # M15: tril(0) -> logical_not -> where with wrong fills (0.0, 0.0) or inverted (0.0, -inf) MUST be refused
    for t_fill, f_fill in ((0.0, 0.0), (0.0, float("-inf")), (-10.0, 0.0)):
        bad_where = {
            "ops": {
                "tril::0": {"op_type": "aten::tril", "input_tensor_ids": ["ones"], "output_tensor_ids": ["lo"], "attributes": {"diagonal": 0}},
                "not::0": {"op_type": "aten::logical_not", "input_tensor_ids": ["lo"], "output_tensor_ids": ["hi"], "attributes": {}},
                "f_t::0": {"op_type": "aten::full", "input_tensor_ids": [], "output_tensor_ids": ["tv"], "attributes": {"args": [[], t_fill]}},
                "f_f::0": {"op_type": "aten::full", "input_tensor_ids": [], "output_tensor_ids": ["fv"], "attributes": {"args": [[], f_fill]}},
                "where::0": {"op_type": "aten::where", "input_tensor_ids": ["hi", "tv", "fv"], "output_tensor_ids": ["m"], "attributes": {}},
                "add::0": {"op_type": "aten::add", "input_tensor_ids": ["scores", "m"], "output_tensor_ids": ["masked"], "attributes": {"kwargs": {"alpha": 1}}},
                "sm::0": {"op_type": "aten::_softmax", "input_tensor_ids": ["masked"], "output_tensor_ids": ["probs"], "attributes": {}},
            }
        }
        assert is_causal_backbone_dag(bad_where) is False


def test_causal_backbone_max_positions_bounds_learned_position_embedding():
    # RoPE / no position_ids embedding -> None
    assert causal_backbone_max_positions(_causal_softmax_dag()) is None

    # Learned position_ids embedding table of size 40 -> returns 40
    dag_learned = _causal_softmax_dag({
        "pos_emb::0": {
            "op_type": "aten::embedding",
            "input_tensor_ids": ["param::pos.weight", "input::position_ids"],
            "output_tensor_ids": ["pos_h"],
            "attributes": {},
        },
    })
    dag_learned["tensors"] = {"param::pos.weight": {"shape": [40, 64]}}
    assert causal_backbone_max_positions(dag_learned) == 40

    # Unknown table shape -> 0 (disables bucketing safely)
    dag_unknown = _causal_softmax_dag({
        "pos_emb::0": {
            "op_type": "aten::embedding",
            "input_tensor_ids": ["param::pos.weight", "input::position_ids"],
            "output_tensor_ids": ["pos_h"],
            "attributes": {},
        },
    })
    assert causal_backbone_max_positions(dag_unknown) == 0


def _fused_backbone_dag() -> dict:
    return _causal_softmax_dag({
        "swiglu::0": {"op_type": "custom::swiglu_fused", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["c"]},
        "rope::0": {"op_type": "custom::rope_fused", "input_tensor_ids": ["q", "k"], "output_tensor_ids": ["qr"]},
        "mm::0": {"op_type": "custom::matmul_bias_epilogue", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["y"]},
    })


def _non_causal_sdpa_dag() -> dict:
    return {
        "ops": {
            "sdpa::0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["q", "k", "v"],
                "output_tensor_ids": ["out"],
                "attributes": {"kwargs": {"is_causal": False}},
            }
        }
    }


def test_causal_backbone_facts_reads_source_graph_once_and_invalidates_on_reload():
    fused = _fused_backbone_dag()
    assert is_causal_backbone_dag(fused) is False

    src_causal = _causal_softmax_dag()
    src_learned = _causal_softmax_dag({
        "pos_emb::0": {
            "op_type": "aten::embedding",
            "input_tensor_ids": ["param::pos.weight", "input::position_ids"],
            "output_tensor_ids": ["pos_h"],
            "attributes": {},
        },
    })
    src_learned["tensors"] = {"param::pos.weight": {"shape": [40, 64]}}

    calls = []
    current_source = [src_causal]

    class _FakeExec:
        def __init__(self, dag):
            self._dag = dag

        def source_graph(self):
            calls.append(1)
            return current_source[0]

    assert causal_backbone_facts(None) == (False, None)

    ex = _FakeExec(fused)
    assert causal_backbone_facts(ex) == (True, None)
    assert causal_backbone_facts(ex) == (True, None)
    assert causal_backbone_facts(ex) == (True, None)
    assert len(calls) == 1

    # Reload with a new _dag dict invalidates the cached facts and re-reads source_graph()
    current_source[0] = src_learned
    ex._dag = dict(fused)
    assert causal_backbone_facts(ex) == (True, 40)
    assert causal_backbone_facts(ex) == (True, 40)
    assert len(calls) == 2

    # Non-causal source_graph is refused even if _dag itself looks causal
    current_source[0] = _non_causal_sdpa_dag()
    ex._dag = dict(src_causal)
    assert causal_backbone_facts(ex) == (False, None)
    assert len(calls) == 3

    # Plan count (backbone_rows) and runtime facts agree on the same source graph
    for src in (src_causal, src_learned, _non_causal_sdpa_dag()):
        ex_pair = _FakeExec(fused)
        current_source[0] = src
        facts = causal_backbone_facts(ex_pair)
        for n in (10, 32, 33, 40, 65):
            assert backbone_rows(src, n) == backbone_extent(n, facts[0], facts[1])


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_fused_dag_with_causal_source_graph_buckets_100_lengths_both_branches(branch, monkeypatch):
    fused = _fused_backbone_dag()
    src_causal = _causal_softmax_dag()
    src_non_causal = _non_causal_sdpa_dag()
    assert is_causal_backbone_dag(fused) is False

    class _FakeExec:
        def __init__(self, dag, src):
            self._dag = dag
            self._src = src
            self.source_calls = 0

        def source_graph(self):
            self.source_calls += 1
            return self._src

    def _run_100(exec_obj, n_steps):
        seen_lens = []
        if branch == "triton":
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

            class _Leg(mod.SpeechCFMLeg):
                def _run(self, comp, **inputs):
                    if comp == "bb":
                        seen_lens.append(int(inputs["inputs_embeds"].shape[1]))
                        return _FakeTensor(inputs["inputs_embeds"]._arr.copy())
                    if comp == "head":
                        logits = np.full((1, 1, 8), -10.0, dtype=np.float32)
                        logits[0, 0, 3] = 10.0
                        return _FakeTensor(logits)
                    if comp == "cemb":
                        return _FakeTensor(np.ones((1, 1, 4), dtype=np.float32))
                    raise AssertionError(comp)

            ctx = SimpleNamespace(executors={"bb": exec_obj}, compute_dtype={"bb": mod.DType.float32}.__getitem__,
                                  variable_resolver=SimpleNamespace(resolved={}))
            leg = _Leg(SimpleNamespace(ctx=ctx, _ensure_weights_loaded=lambda name: None))
            leg._dev = 0
            prefix = _FakeTensor(np.ones((1, 10, 4), dtype=np.float32))
            leg._drawn_tokens({"backbone": "bb", "codec_head": "head", "codec_embedding": "cemb"}, prefix, lambda z, c: 3, end=7, max_new=n_steps)
        else:
            torch = pytest.importorskip("torch")
            from neurobrix.pytorch.core.flow.speech_cfm import SpeechCFMLeg

            class _Leg(SpeechCFMLeg):
                def _run(self, comp, **inputs):
                    if comp == "bb":
                        seen_lens.append(int(inputs["inputs_embeds"].shape[1]))
                        return inputs["inputs_embeds"].clone()
                    if comp == "head":
                        logits = torch.full((1, 1, 8), -10.0, dtype=torch.float32)
                        logits[0, 0, 3] = 10.0
                        return logits
                    if comp == "cemb":
                        return torch.ones((1, 1, 4), dtype=torch.float32)
                    raise AssertionError(comp)

            leg = object.__new__(_Leg)
            leg.ctx = SimpleNamespace(executors={"bb": exec_obj}, compute_dtype={"bb": torch.float32}.__getitem__)
            prefix = torch.ones((1, 10, 4), dtype=torch.float32)
            leg._drawn_tokens({"backbone": "bb", "codec_head": "head", "codec_embedding": "cemb"}, prefix, lambda z, c: 3, end=7, max_new=n_steps, device=torch.device("cpu"))
        return seen_lens

    # 1. Fused _dag + causal source_graph: 100 steps (lengths 10..109) -> only power-of-two buckets {32, 64, 128}
    ex_causal = _FakeExec(fused, src_causal)
    seen_causal = _run_100(ex_causal, 100)
    assert len(seen_causal) == 100
    assert set(seen_causal) == {32, 64, 128}
    assert ex_causal.source_calls == 1

    # Second sentence on the same executor reuses cached facts without re-reading source_graph()
    seen_again = _run_100(ex_causal, 5)
    assert set(seen_again) == {32}
    assert ex_causal.source_calls == 1

    # 2. Non-causal source_graph (even with causal _dag): never buckets
    ex_non_causal = _FakeExec(src_causal, src_non_causal)
    seen_nc = _run_100(ex_non_causal, 4)
    assert seen_nc == [10, 11, 12, 13]
    assert ex_non_causal.source_calls == 1
