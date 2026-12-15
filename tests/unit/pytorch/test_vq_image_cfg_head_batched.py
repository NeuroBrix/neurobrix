"""The PyTorch VQ image strategy runs its CFG head once on the batched cond/uncond slice, as its Triton twin does.

Port of triton/flow/autoregressive.py get_logits: one head call on the [2, 1, D] slice, the cond and uncond
logit rows narrowed from it, then CFGEngine.apply_guidance. The vendor runs gen_head over the whole CFG batch.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from neurobrix.pytorch.core.flow import autoregressive as ar_mod
from neurobrix.pytorch.core.cfg.engine import CFGEngine


class _RowHead:
    """A head that maps each row on its own (row-wise matmul in float64), counting its calls and batch sizes."""

    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight
        self.batches = []
        self.graph = {"tensors": {"input::x": {"shape": [2, 1, weight.shape[0]]}}}

    def run(self, inputs):
        (x,) = inputs.values()
        self.batches.append(int(x.shape[0]))
        rows = [x[i:i + 1] @ self.weight for i in range(x.shape[0])]
        return {"logits": torch.cat(rows, dim=0)}


def _strategy(head, cfg_weight):
    strat = ar_mod.ImageStrategy.__new__(ar_mod.ImageStrategy)
    strat._head = head
    strat._output_extractor = SimpleNamespace(extract_logits=lambda out: out["logits"])
    strat._cfg_weight = cfg_weight
    strat._use_cfg = cfg_weight > 1.0
    return strat


@pytest.mark.parametrize("batch", [2, 4])
def test_the_cfg_head_runs_once_on_the_cond_uncond_slice(monkeypatch, batch) -> None:
    monkeypatch.setattr(ar_mod, "get_graph_input_name", lambda _ex, default: default)
    gen = torch.Generator().manual_seed(3)
    weight = torch.randn(16, 32, generator=gen, dtype=torch.float64)
    hidden = torch.randn(batch, 1, 16, generator=gen, dtype=torch.float64)
    head = _RowHead(weight)

    out = _strategy(head, 5.0).get_logits(hidden, 0)

    assert head.batches == [2]
    want = CFGEngine.apply_guidance(hidden[0:1] @ weight, hidden[1:2] @ weight, 5.0)
    assert torch.equal(out, want)


def test_without_cfg_the_head_runs_once_on_the_whole_batch(monkeypatch) -> None:
    monkeypatch.setattr(ar_mod, "get_graph_input_name", lambda _ex, default: default)
    weight = torch.eye(8, dtype=torch.float64)
    hidden = torch.arange(16, dtype=torch.float64).view(2, 1, 8)
    head = _RowHead(weight)
    out = _strategy(head, 1.0).get_logits(hidden, 0)
    assert head.batches == [2]
    assert torch.equal(out, hidden)
