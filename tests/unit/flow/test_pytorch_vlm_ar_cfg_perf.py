"""Unit tests for PyTorch VLM prealloc, batched CFG gen_head, and sampler context_ids skip."""
from __future__ import annotations

import pytest
import torch

from neurobrix.core.flow.base import FLOW_REGISTRY
from neurobrix.pytorch.core.cfg.engine import CFGEngine
from neurobrix.pytorch.core.flow.autoregressive import ImageStrategy
from neurobrix.pytorch.core.flow.vlm import VLMEngine, _alloc_embed_buffer, _write_embed_step
from neurobrix.pytorch.core.module.autoregressive.generator import AutoregressiveGenerator
from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler, sample_next_id


def test_vlm_flow_registry_is_vlm_engine():
    assert FLOW_REGISTRY["vlm"] is VLMEngine


def test_vlm_embed_buffer_prealloc_and_write():
    prefix = torch.randn((1, 4, 8), dtype=torch.float16)
    buf, cur_len = _alloc_embed_buffer(prefix, max_tokens=6)
    assert cur_len == 4
    assert buf.shape == (1, 10, 8)
    assert torch.equal(buf[:, :4], prefix)

    tok_emb = torch.randn((1, 1, 8), dtype=torch.float16)
    cur_len = _write_embed_step(buf, cur_len, lambda ids: tok_emb, 42)
    assert cur_len == 5
    assert torch.equal(buf[:, 4:5], tok_emb)


def test_image_strategy_batched_cfg_gen_head_and_zero_fallback():
    class _FakeHead:
        def __init__(self, batch_dim):
            self._dag = {
                "input_tensor_ids": ["gen_head::x"],
                "tensors": {"gen_head::x": {"is_input": True, "input_name": "x", "shape": [batch_dim, 1, 4]}},
            }
            self.calls = []

        def run(self, inputs):
            x = inputs["x"]
            self.calls.append(tuple(x.shape))
            w = torch.arange(24, dtype=x.dtype).reshape(4, 6) * 0.1
            return {"logits": x @ w}

    class _FakeExtractor:
        def extract_logits(self, out):
            return out["logits"]

    hidden = torch.randn((2, 1, 4), dtype=torch.float32)

    head_b2 = _FakeHead(batch_dim=2)
    strat_b2 = ImageStrategy(head_b2, None, None, None, _FakeExtractor(), lambda c: None, 5.0, 0, {})
    out_b2 = strat_b2.get_logits(hidden, step_idx=0)
    assert head_b2.calls == [(2, 1, 4)]

    head_b1 = _FakeHead(batch_dim=1)
    strat_b1 = ImageStrategy(head_b1, None, None, None, _FakeExtractor(), lambda c: None, 5.0, 0, {})
    out_b1 = strat_b1.get_logits(hidden, step_idx=0)
    assert head_b1.calls == [(1, 1, 4), (1, 1, 4)]

    expected = CFGEngine.apply_guidance(
        head_b1.run({"x": hidden[0:1]})["logits"],
        head_b1.run({"x": hidden[1:2]})["logits"],
        5.0,
    )
    assert torch.allclose(out_b2, out_b1, atol=1e-6)
    assert torch.allclose(out_b2, expected, atol=1e-6)

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        ImageStrategy(object(), None, None, None, _FakeExtractor(), lambda c: None, 5.0, 0, {})


def test_generator_and_sampler_skip_context_ids_when_no_rep_penalty():
    seen = []

    class _StubSampler:
        def __init__(self, rep_pen):
            self.repetition_penalty = rep_pen

        def __call__(self, logits, input_ids=None, **kwargs):
            seen.append(input_ids)
            return torch.tensor([[3]])

    cfg = {"max_tokens": 4, "eos_token_id": 2, "temperature": 0.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}
    gen_no_pen = AutoregressiveGenerator(cfg)
    gen_no_pen._sampler = _StubSampler(1.0)
    gen_no_pen._prompt_ids = [10, 11]
    gen_no_pen.step(torch.randn(1, 8), step_idx=0)
    assert seen[-1] is None

    gen_with_pen = AutoregressiveGenerator(cfg)
    gen_with_pen._sampler = _StubSampler(1.2)
    gen_with_pen._prompt_ids = [10, 11]
    gen_with_pen.step(torch.randn(1, 8), step_idx=0)
    assert seen[-1] is not None and seen[-1].tolist() == [[10, 11]]

    s_no_pen = CombinedSampler({"temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0})
    assert sample_next_id(s_no_pen, torch.tensor([[1.0, 5.0, 2.0]]), [1]) == 1
