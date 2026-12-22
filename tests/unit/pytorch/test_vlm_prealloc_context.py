"""The pytorch vlm flow keeps its decode context in a pre-allocated buffer, as its triton twin does.

Port of the triton flow's `_ContextEmbedsBuffer` (tests/unit/triton/test_vlm_prealloc_context.py): the
context is written once into a `[B, init_len + max_tokens, D]` buffer and each new token embed lands in its
slice, so a decode step no longer copies the whole context with `torch.cat`. The bytes the LM reads are the
bytes the cat built, step by step.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from neurobrix.pytorch.core.flow import vlm as vlm_mod


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_the_buffer_reads_the_bytes_a_cat_of_the_whole_context_builds(dtype) -> None:
    gen = torch.Generator().manual_seed(7)
    initial = torch.randn(1, 5, 8, generator=gen).to(dtype)
    tokens = [torch.randn(1, 1, 8, generator=gen).to(dtype) for _ in range(6)]

    buf = vlm_mod._ContextEmbedsBuffer(initial.clone(), max_tokens=6)
    ref = initial.clone()
    for tok in tokens:
        assert buf.seq_len == ref.shape[1]
        assert buf.view().dtype == dtype
        assert torch.equal(buf.view(), ref)
        assert torch.equal(buf.last(), ref[:, -1:, :])
        buf.append(tok.clone())
        ref = torch.cat([ref, tok], dim=1)

    assert buf.seq_len == 11
    assert torch.equal(buf.view(), ref)


def test_the_buffer_refuses_a_token_past_its_decode_bound_and_a_negative_bound() -> None:
    buf = vlm_mod._ContextEmbedsBuffer(torch.zeros(1, 3, 4), max_tokens=1)
    buf.append(torch.ones(1, 1, 4))
    with pytest.raises(ValueError, match="capacity 4 exceeded"):
        buf.append(torch.ones(1, 1, 4))
    with pytest.raises(ValueError, match="non-negative"):
        vlm_mod._ContextEmbedsBuffer(torch.zeros(1, 3, 4), max_tokens=-1)


def _decode_loops(tree: ast.AST):
    """Every `for ... in range(max_tokens)` loop of the module."""
    for node in ast.walk(tree):
        if (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
                and getattr(node.iter.func, "id", None) == "range"
                and any(getattr(a, "id", None) == "max_tokens" for a in node.iter.args)):
            yield node


@pytest.mark.parametrize("flow", ["pytorch/core/flow/vlm.py", "triton/flow/vlm.py"])
def test_no_decode_loop_of_the_flow_cats_the_whole_context_per_token(flow) -> None:
    tree = ast.parse((Path(__file__).resolve().parents[3] / "src" / "neurobrix" / flow).read_text(encoding="utf-8"))
    loops = list(_decode_loops(tree))
    assert len(loops) == 4, "the four decode loops (vlm, staged splice, mrope masked splice, placed senses)"
    for loop in loops:
        rebuilt = [n for n in ast.walk(loop)
                   if isinstance(n, ast.Name) and n.id == "context_embeds" and isinstance(n.ctx, ast.Store)]
        assert not rebuilt, f"decode loop at line {loop.lineno} rebuilds context_embeds per token"
        cats = [n for n in ast.walk(loop)
                if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "cat"
                and any(isinstance(m, ast.Name) and m.id in ("context_embeds", "_ctx_buf")
                        for a in n.args for m in ast.walk(a))]
        assert not cats, f"decode loop at line {loop.lineno} cats the whole context per token"
        appends = [n for n in ast.walk(loop)
                   if isinstance(n, ast.Attribute) and n.attr == "append"
                   and getattr(n.value, "id", None) == "_ctx_buf"]
        assert len(appends) == 1, f"decode loop at line {loop.lineno} appends each token once"
