"""Each guidance branch reads its own text mask, in the single pass and when the plan splits the guidance.

Reading of 2026-12-21 (ORCH order on #3701: "a batch-1 attention mask entering the batch-2 pass, and `by_branch`
chunking it"). What the code did:

  * `by_branch` halves only what the CFG engine staged itself at batch 2 (state, [neg, pos] hidden states, the
    [neg, pos] mask when built, the repeated shared inputs and the timestep); the mask ports are never in the
    shared-input loop, so no batch-1 tensor reaches `chunk(2)`. That crash was not reachable.
  * But the [neg, pos] mask was built only when the conditional mask happened to match its embedding's length, and
    the conditional mask fell back on another encoder's (`global.attention_mask`) when its own was absent. Otherwise
    nothing was built and nothing was said: the denoiser read the conditional mask the previous step restored
    (batch 1, broadcast over both rows in the single pass, and handed whole to each branch when split), so the
    unconditional branch attended under the prompt's mask. And a missing negative mask became a row of ones.

Now (`negative_text_mask.takes_encoder_mask` / `guidance_masks`, one brick for both engines): a denoiser wired to
`global.encoder_attention_mask` always gets [neg, pos], each its own embedding's, in the single pass and halved per
branch; a missing or mismatched row is refused by name; a denoiser without that port gets no mask staged. No card.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.resolution.negative_text_mask import (
    ENCODER_MASK_VAR, guidance_masks, takes_encoder_mask)
from tests.unit.cfg_profile import profiled_cache   # the denoiser's declared cfg_formula

torch = pytest.importorskip("torch")

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
TOPO = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder"],
                 "loop": {"components": ["transformer"], "state_variable": "global.latents"}},
        "connections": [{"from": "text_encoder.hidden_state", "to": "transformer.encoder_hidden_states"},
                        {"from": ENCODER_MASK_VAR, "to": "transformer.encoder_attention_mask"}]}


class _Resolver:
    def __init__(self, values):
        self.resolved = dict(values)
        self.loop_state = {}

    def get(self, key, default=None):
        return self.resolved.get(key, default)

    def set(self, key, value):
        self.resolved[key] = value


def _run(split, values, topo=TOPO):
    from neurobrix.pytorch.core.cfg.engine import CFGEngine
    res = _Resolver(values)
    ctx = SimpleNamespace(variable_resolver=res, pkg=SimpleNamespace(topology=topo, cache_path=profiled_cache("transformer")), loop_id="loop",
                          compute_dtype={"transformer": torch.float32}.__getitem__,
                          plan=SimpleNamespace(cfg_split_components=["transformer"] if split else []))
    seen = []

    def execute(comp, label, still=None):
        mask = res.get(ENCODER_MASK_VAR)
        seen.append((label, None if mask is None else mask.tolist()))
        x, txt = res.get("global.latents"), res.get("text_encoder.hidden_state")
        w = txt * (mask.unsqueeze(-1) if mask is not None else 1)       # a masked cross-read, per sample
        return {"out": x + w.sum(1, keepdim=True)}

    eng = CFGEngine(ctx, execute, lambda comp, out: out["out"], guidance_scale=3.0)
    out = eng.execute_component_with_cfg("transformer", values["global.latents"], torch.tensor(0.5), 3.0)
    return out["output_0"], seen, res


def _values(**over):
    g = torch.Generator().manual_seed(0)
    v = {"global.latents": torch.randn(1, 1, 4, generator=g),
         "text_encoder.hidden_state": torch.randn(1, 3, 4, generator=g),
         "text_encoder.negative_hidden_state": torch.randn(1, 3, 4, generator=g),
         "global.attention_mask": torch.tensor([[1, 1, 0]]),
         "text_encoder.negative_attention_mask": torch.tensor([[1, 0, 0]])}
    v.update(over)
    return {k: x for k, x in v.items() if x is not None}


def test_the_single_pass_reads_neg_then_pos():
    _, seen, res = _run(False, _values())
    assert seen == [("loop_cfg_batched", [[1, 0, 0], [1, 1, 0]])]
    assert res.get(ENCODER_MASK_VAR).tolist() == [[1, 1, 0]]          # the conditional mask, restored


def test_a_split_guidance_gives_each_branch_its_own_row_and_the_single_pass_values():
    whole, _, _ = _run(False, _values())
    split, seen, _ = _run(True, _values())
    assert seen == [("cfg_uncond", [[1, 0, 0]]), ("cfg_cond", [[1, 1, 0]])]
    assert torch.allclose(split, whole, rtol=0, atol=1e-6)


@pytest.mark.parametrize("split", [False, True])
def test_a_conditional_mask_of_another_length_is_refused_not_skipped(split):
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: 'global.attention_mask' has 5 positions"):
        _run(split, _values(**{"global.attention_mask": torch.ones(1, 5, dtype=torch.long)}))


@pytest.mark.parametrize("split", [False, True])
def test_a_missing_negative_mask_is_refused_not_ones(split):
    with pytest.raises(RuntimeError, match="text_encoder.negative_attention_mask' was not recorded"):
        _run(split, _values(**{"text_encoder.negative_attention_mask": None}))


def test_a_second_encoder_never_borrows_the_first_encoders_mask():
    topo = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder_2"],
                     "loop": {"components": ["transformer"], "state_variable": "global.latents"}},
            "connections": [{"from": "text_encoder_2.hidden_state", "to": "transformer.encoder_hidden_states"},
                            {"from": ENCODER_MASK_VAR, "to": "transformer.encoder_attention_mask"}]}
    v = _values()
    v = {"global.latents": v["global.latents"], "global.attention_mask": v["global.attention_mask"],
         "text_encoder_2.hidden_state": v["text_encoder.hidden_state"],
         "text_encoder_2.negative_hidden_state": v["text_encoder.negative_hidden_state"],
         "text_encoder_2.negative_attention_mask": v["text_encoder.negative_attention_mask"]}
    with pytest.raises(RuntimeError, match="'global.attention_mask_2' \\(the mask of 'text_encoder_2'\\) is not set"):
        _run(False, v, topo)


def test_a_denoiser_without_the_mask_port_gets_no_mask_staged():
    topo = {**TOPO, "connections": TOPO["connections"][:1]}
    _, seen, res = _run(False, _values(**{"global.attention_mask": torch.ones(1, 5, dtype=torch.long)}), topo)
    assert seen == [("loop_cfg_batched", None)] and ENCODER_MASK_VAR not in res.resolved


def test_takes_encoder_mask_reads_the_declared_connection_only():
    assert takes_encoder_mask(TOPO, "transformer")
    assert not takes_encoder_mask(TOPO, "transformer_2")
    assert not takes_encoder_mask({"connections": []}, "transformer")


def test_guidance_masks_returns_each_row_untouched():
    neg, pos = torch.tensor([[1, 0]]), torch.tensor([[1, 1]])
    hidden = torch.zeros(1, 2, 4)
    assert guidance_masks(pos, hidden, neg, hidden, "text_encoder", "global.attention_mask") == (neg, pos)


def test_the_triton_engine_takes_the_same_rule():
    """The Triton twin stages its mask through the same two functions (its tensors need a card to run here)."""
    text = (SRC / "triton/cfg/engine.py").read_text(encoding="utf-8")
    assert "_takes_encoder_mask(self._ctx.pkg.topology, comp_name)" in text and "_guidance_masks(" in text
    assert 'variable_resolver.get("global.attention_mask")' not in text and "nt.ones(" not in text
