"""Unit tests for PyTorch speech_cfm causal AR sequence bucketing twin."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from neurobrix.pytorch.core.flow.speech_cfm import SpeechCFMLeg


def _causal_sdpa_dag():
    return {
        "ops": {
            "sdpa::0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["q", "k", "v"],
                "output_tensor_ids": ["out"],
                "attributes": {"kwargs": {"is_causal": True}},
            }
        }
    }


def _non_causal_dag():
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


def test_pytorch_run_codec_backbone_step_buckets_pads_caches_pos_and_slices_last():
    seen = []
    leg = object.__new__(SpeechCFMLeg)

    def _fake_run(comp, *, inputs_embeds, position_ids):
        seen.append((comp, tuple(inputs_embeds.shape), tuple(position_ids.shape), position_ids))
        return inputs_embeds.clone()

    leg._run = _fake_run
    pos_cache = {}
    ctx1 = torch.arange(1 * 10 * 4, dtype=torch.float32).reshape(1, 10, 4)
    ctx2 = torch.arange(1 * 11 * 4, dtype=torch.float32).reshape(1, 11, 4)

    out1 = leg._run_codec_backbone_step("tts.model", ctx1, True, pos_cache, torch.device("cpu"), torch.float32)
    out2 = leg._run_codec_backbone_step("tts.model", ctx2, True, pos_cache, torch.device("cpu"), torch.float32)

    assert seen[0][1] == (1, 32, 4)
    assert seen[1][1] == (1, 32, 4)
    assert seen[0][3] is seen[1][3]
    assert torch.equal(out1, ctx1[:, 9:10])
    assert torch.equal(out2, ctx2[:, 10:11])


def test_pytorch_run_codec_backbone_step_respects_use_buckets_false_and_max_pos():
    seen = []
    leg = object.__new__(SpeechCFMLeg)

    def _fake_run(comp, *, inputs_embeds, position_ids):
        seen.append(tuple(inputs_embeds.shape))
        return inputs_embeds.clone()

    leg._run = _fake_run
    ctx = torch.ones((1, 20, 4), dtype=torch.float32)

    pos_cache = {}
    out_nc = leg._run_codec_backbone_step("tts.model", ctx, False, pos_cache, torch.device("cpu"), torch.float32)
    assert seen[-1] == (1, 20, 4)
    assert pos_cache == {}
    assert tuple(out_nc.shape) == (1, 1, 4)

    out_cap = leg._run_codec_backbone_step("tts.model", ctx, True, pos_cache, torch.device("cpu"), torch.float32, max_pos=24)
    assert seen[-1] == (1, 20, 4)
    assert tuple(out_cap.shape) == (1, 1, 4)


def test_pytorch_generate_codec_codes_dispatches_causal_vs_non_causal_from_dag():
    for dag, expected_len in ((_causal_sdpa_dag(), 32), (_non_causal_dag(), 10)):
        seen_shapes = []
        leg = object.__new__(SpeechCFMLeg)
        leg.ctx = SimpleNamespace(executors={"tts.model": SimpleNamespace(_dag=dag)})

        def _fake_run(comp, **kw):
            if comp == "tts.model":
                seen_shapes.append(tuple(kw["inputs_embeds"].shape))
                return kw["inputs_embeds"].clone()
            if comp == "tts.head":
                logits = torch.full((1, 1, 8), -100.0, dtype=torch.float32)
                logits[0, 0, 7 if len(seen_shapes) >= 2 else 3] = 10.0
                return logits
            if comp == "tts.emb":
                return torch.ones((1, 1, 4), dtype=torch.float32)
            raise AssertionError(comp)

        leg._run = _fake_run
        prefix = torch.ones((1, 10, 4), dtype=torch.float32)
        codes = leg._generate_codec_codes(
            codec_eos=7,
            min_new=1,
            max_new=4,
            samp_vals=(0.0, 1.0, 0, 1, 1.0, 16),
            slots={"backbone": "tts.model", "codec_head": "tts.head", "codec_embedding": "tts.emb"},
            prefix=prefix,
            seed=42,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        assert codes == [3]
        assert seen_shapes[0] == (1, expected_len, 4)
