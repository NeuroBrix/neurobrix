"""The PyTorch sampler does what its Triton twin does: greedy is the argmax of the logits, and a flow step uploads penalty ids only when a penalty reads them.

Port of triton/samplers.py CombinedSampler.__call__: with temperature <= 0 the sampler applies the repetition
penalty and returns the argmax of the logits; no top-k mask, no sort, no softmax over the vocabulary, no draw.
"""
from __future__ import annotations

import os

import pytest
import torch

from neurobrix.pytorch.core.module.autoregressive import samplers as s_mod


def _sampler(**over):
    cfg = {"temperature": 0.0, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.0}
    cfg.update(over)
    return s_mod.CombinedSampler(cfg)


def test_greedy_runs_no_softmax_no_sort_no_topk(monkeypatch) -> None:
    def _forbid(*_a, **_kw):
        raise AssertionError("greedy must not reach the vocabulary-wide filters")

    for name in ("softmax", "sort", "topk", "cumsum"):
        monkeypatch.setattr(s_mod.torch, name, _forbid)
    monkeypatch.setattr(s_mod, "device_multinomial", _forbid)
    logits = torch.tensor([[0.1, 3.0, -2.0, 2.9]])
    assert _sampler()(logits).tolist() == [[1]]


@pytest.mark.parametrize("penalty", [1.0, 1.3])
def test_greedy_picks_the_old_path_token_on_random_rows(penalty) -> None:
    gen = torch.Generator().manual_seed(11)
    for _ in range(200):
        row = torch.randn(1, 4096, generator=gen) * 4
        ids = torch.randint(0, 4096, (1, 32), generator=gen)
        old = _sampler(repetition_penalty=penalty).process_logits(row.clone(), input_ids=ids)
        want = torch.softmax(old, dim=-1).argmax(dim=-1, keepdim=True)
        got = _sampler(repetition_penalty=penalty)(row.clone(), input_ids=ids)
        assert torch.equal(got, want)


def test_greedy_applies_the_repetition_penalty_first() -> None:
    logits = torch.tensor([[4.0, 3.5, 0.0]])
    got = _sampler(repetition_penalty=2.0)(logits, input_ids=torch.tensor([[0]]))
    assert got.tolist() == [[1]]   # 4.0 / 2.0 = 2.0 < 3.5


def test_a_token_a_step_refuses_is_never_drawn_and_the_logits_stay_the_model_s() -> None:
    logits = torch.tensor([[[0.1, 3.0, -2.0, 2.9]]])
    kept = logits.clone()
    assert s_mod.sample_next_id(_sampler(), logits, [], [1]) == 3
    assert s_mod.sample_next_id(_sampler(temperature=1.0), logits, [], [1, 3, 0]) == 2
    assert torch.equal(logits, kept)


@pytest.mark.parametrize("branch", ["pytorch", pytest.param("triton", marks=pytest.mark.skipif(
    not os.environ.get("CUDA_VISIBLE_DEVICES"), reason="needs a card"))])
def test_a_token_its_creator_suppresses_is_never_drawn_beside_the_ones_a_step_refuses(branch) -> None:
    row = [[[0.1, 3.0, -2.0, 2.9]]]
    cfg = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0}
    if branch == "pytorch":
        module, logits = s_mod, torch.tensor(row)
    else:
        np, nbxtensor = pytest.importorskip("numpy"), pytest.importorskip("nbxtensor")
        from neurobrix.triton import samplers as module
        logits = nbxtensor.Tensor.from_numpy(np.asarray(row, np.float32)).to("cuda")
    assert module.sample_next_id(module.CombinedSampler(cfg), logits, []) == 1
    never = module.CombinedSampler({**cfg, "suppress_tokens": (1,)})
    assert [module.sample_next_id(never, logits, [], refused) for refused in ((), (3,), (3, 0))] == [3, 0, 2]


def test_a_flow_step_uploads_no_ids_when_no_penalty_reads_them(monkeypatch) -> None:
    logits = torch.tensor([[[0.1, 3.0, -2.0, 2.9]]])
    calls = []
    real = s_mod.torch.tensor

    def _count(*a, **kw):
        calls.append(a)
        return real(*a, **kw)

    monkeypatch.setattr(s_mod.torch, "tensor", _count)
    assert s_mod.sample_next_id(_sampler(), logits, [1, 1, 3, 2]) == 1
    assert calls == []


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_a_flow_step_penalizes_each_distinct_id_once_as_the_whole_list_did(temperature) -> None:
    gen = torch.Generator().manual_seed(5)
    for _ in range(50):
        row = torch.randn(1, 1, 512, generator=gen) * 3
        ids = torch.randint(0, 512, (64,), generator=gen).tolist()
        old_row = row[:, -1, :].clone()
        s_mod._apply_repetition_penalty(old_row, torch.tensor([ids]), 1.3)
        new_row = row[:, -1, :].clone()
        s_mod._apply_repetition_penalty(new_row, torch.tensor([sorted(set(ids))]), 1.3)
        assert torch.equal(old_row, new_row)
    torch.manual_seed(0)
    a = s_mod.sample_next_id(_sampler(temperature=temperature, repetition_penalty=1.3), row, ids)
    torch.manual_seed(0)
    b = int(_sampler(temperature=temperature, repetition_penalty=1.3)(
        row[:, -1, :].clone(), input_ids=torch.tensor([ids])).reshape(-1)[0])
    assert a == b


@pytest.mark.parametrize("context", [[7, 7, 3, 9, 3], [9, 3, 3, 7, 9, 7], [3, 9, 7]])
def test_a_flow_step_penalizes_every_distinct_context_id(context, monkeypatch) -> None:
    """Every distinct context id is penalised, not one of them: the three top logits are context ids, so the token is
    the best id outside the context only when all three are scaled down; the penalised row equals the whole list's."""
    row = torch.zeros(1, 1, 16)
    row[0, 0, 7], row[0, 0, 3], row[0, 0, 9], row[0, 0, 1] = 5.0, 4.9, 4.8, 4.0
    seen = []
    real = s_mod._apply_repetition_penalty

    def _keep(logits, input_ids, penalty):
        real(logits, input_ids, penalty)
        seen.append(logits.clone())

    monkeypatch.setattr(s_mod, "_apply_repetition_penalty", _keep)
    assert s_mod.sample_next_id(_sampler(repetition_penalty=2.0), row, context) == 1
    want = row[:, -1, :].clone()
    real(want, torch.tensor([context]), 2.0)
    assert torch.equal(seen[-1], want)
