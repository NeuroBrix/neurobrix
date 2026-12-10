"""Unit tests for PyTorch sub-engine optimizations (audio eager residency, VLM prealloc, batched CFG gen_head, sampler context_ids)."""
from __future__ import annotations

from types import SimpleNamespace
import torch

from neurobrix.pytorch.core.cfg.engine import CFGEngine
from neurobrix.pytorch.core.flow import audio as pt_audio
from neurobrix.pytorch.core.flow.autoregressive import ImageStrategy
from neurobrix.pytorch.core.flow.vlm import _alloc_embed_buffer
from neurobrix.pytorch.core.module.autoregressive.generator import AutoregressiveGenerator
from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler, sample_next_id


def _make_pt_audio_flow(loading_mode: str, persistent_mode: bool = False):
    unloads = []
    ctx = SimpleNamespace(
        persistent_mode=persistent_mode,
        primary_device="cuda:0",
        plan=SimpleNamespace(loading_mode=loading_mode),
        connections_index={"decoder": {"x": ["x"]}},
        variable_resolver=SimpleNamespace(resolved={"x": torch.zeros(1)}),
        pkg=SimpleNamespace(topology={"components": {"decoder": {"inputs": [{"name": "x"}]}}}),
        executors={"decoder": SimpleNamespace()},
    )
    flow = pt_audio.AudioEngine.__new__(pt_audio.AudioEngine)
    flow.ctx = ctx
    flow._ensure_weights_loaded = lambda c: None
    flow._execute_component = lambda c, m, s: None
    flow._store_stage_output = lambda c: None
    flow._reshape_output_for_connections = lambda c: None
    flow._unload_component_weights = lambda c: unloads.append(c)
    flow._try_chunked_forward = lambda c: False
    return flow, unloads


def test_pytorch_audio_residency_modes():
    assert not hasattr(pt_audio, "release_flow_memory")

    flow_eager, unloads_eager = _make_pt_audio_flow("eager")
    flow_eager._execute_forward_stage({"component": "decoder"})
    assert unloads_eager == []

    flow_lazy, unloads_lazy = _make_pt_audio_flow("lazy")
    flow_lazy._execute_forward_stage({"component": "decoder"})
    assert unloads_lazy == ["decoder"]

    flow_persist, unloads_persist = _make_pt_audio_flow("lazy", persistent_mode=True)
    flow_persist._execute_forward_stage({"component": "decoder"})
    assert unloads_persist == []


def test_vlm_alloc_embed_buffer_preserves_prefix():
    prefix = torch.randn((1, 4, 8), dtype=torch.float16)
    buf, cur_len = _alloc_embed_buffer(prefix, max_tokens=6)
    assert cur_len == 4
    assert buf.shape == (1, 10, 8)
    assert buf.dtype == torch.float16
    assert torch.equal(buf[:, :4], prefix)


def test_image_strategy_batched_cfg_gen_head():
    class _FakeHead:
        def __init__(self, batch_dim):
            self._dag = {"input_tensor_ids": ["gen_head::x"], "input_shapes": {"gen_head::x": [batch_dim, 1, 4]}}
            self.calls = []

        def run(self, inputs):
            x = inputs["x"]
            self.calls.append(tuple(x.shape))
            # Linear projection mock: [B, 1, 6]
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


def test_generator_and_sampler_skip_context_ids_when_no_rep_penalty():
    seen = []

    class _StubSampler:
        def __init__(self, rep_pen):
            self.repetition_penalty = rep_pen

        def __call__(self, logits, input_ids=None, **kwargs):
            seen.append(input_ids)
            return torch.tensor([[3]])

    gen_no_pen = AutoregressiveGenerator({"max_tokens": 4, "eos_token_id": 2, "temperature": 0.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0})
    gen_no_pen._sampler = _StubSampler(1.0)
    gen_no_pen._prompt_ids = [10, 11]
    gen_no_pen.step(torch.randn(1, 8), step_idx=0)
    assert seen[-1] is None

    gen_with_pen = AutoregressiveGenerator({"max_tokens": 4, "eos_token_id": 2, "temperature": 0.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0})
    gen_with_pen._sampler = _StubSampler(1.2)
    gen_with_pen._prompt_ids = [10, 11]
    gen_with_pen.step(torch.randn(1, 8), step_idx=0)
    assert seen[-1] is not None and seen[-1].tolist() == [[10, 11]]

    # sample_next_id also respects repetition_penalty == 1.0
    s_no_pen = CombinedSampler({"temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0})
    tok = sample_next_id(s_no_pen, torch.tensor([[1.0, 5.0, 2.0]]), [1])
    assert tok == 1
