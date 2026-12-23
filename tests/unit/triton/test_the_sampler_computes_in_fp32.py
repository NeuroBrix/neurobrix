"""The Triton sampler computes in fp32 from end to end (the owner, 2026-10-26 19:21, as vLLM): the generator widens the
logits once, whatever the head stored. What this test would do if the code were wrong: a half logits row reaches the
sampler in half - RED."""
import os
import numpy as np
import pytest
from nbxtensor import Tensor
from nbxtensor import DType
from neurobrix.triton import generator as G

pytestmark = pytest.mark.skipif(not os.environ.get("CUDA_VISIBLE_DEVICES"), reason="needs a card")


@pytest.mark.parametrize("dt", [DType.float16, DType.bfloat16])
def test_the_sampler_receives_fp32_logits(dt):
    seen = []
    gen = G.TritonGenerator.__new__(G.TritonGenerator) if hasattr(G, "TritonGenerator") else None
    if gen is None:
        pytest.skip("the generator class is not named TritonGenerator")
    gen._sampler = lambda logits, **kw: (seen.append(logits._dtype), logits.select(1, 0))[1]
    gen._prompt_ids, gen._state = [1], type("S", (), {"generated_tokens": [], "device_idx": 0})()
    gen.temperature, gen.repetition_penalty, gen._seen = 0.7, 1.0, None   # a sampling step: greedy reads the half width
    logits = Tensor.from_numpy(np.arange(8, dtype=np.float32).reshape(1, 8)).to("cuda").to(dt)
    try:
        gen.step(logits, 0)
    except Exception:
        pass                                  # what follows the draw is not this test's business
    assert seen and seen[0] == DType.float32, seen


@pytest.mark.parametrize("dt", [DType.float16, DType.bfloat16])
@pytest.mark.parametrize("helper", ["combined_sampler", "encoder_decoder"])
def test_the_flow_samplers_draw_in_fp32(dt, helper):
    """The flows' samplers (the decode sampler every text, vlm and audio_llm decode draws with, and the
    encoder-decoder's own): a half row whose largest logit divided by the temperature is past the half range
    (70 / 1e-3 = 70 000 > 65 504) - in half it becomes inf, the softmax NaN and the draw garbage; in fp32 the draw is
    the argmax, token 7."""
    import importlib
    logits = Tensor.from_numpy((np.arange(8, dtype=np.float32) * 10).reshape(1, 8)).to("cuda").to(dt)
    if helper == "combined_sampler":
        from neurobrix.triton import samplers as S
        sampler = S.CombinedSampler({"temperature": 1e-3, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0})
        draws = [S.sample_next_id(sampler, logits, []) for _ in range(4)]
    else:
        mod = importlib.import_module(f"neurobrix.triton.flow.{helper}")
        flow = object.__new__(mod.TritonEncoderDecoderEngine)
        draws = [flow.draw(flow._row(logits.unsqueeze(0)), 1e-3) for _ in range(4)]
    assert draws == [7, 7, 7, 7]
