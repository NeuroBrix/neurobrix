"""The PyTorch branch's embedding pooling (red line R34): an embedding model's last hidden state [B, T, H] reduced to
one vector per sequence, as the model's own pooling declares it (runtime/defaults.json `embedding`, read from the
container; the engine never chooses it). Torch on the host: the pooled output is [B, H], read once per request.

Kinds, bounded to what embedding models ship (sentence-transformers' 1_Pooling modes):
  mean — the average over the positions the attention mask keeps (padding excluded);
  cls  — position 0;
  last — each sequence's last kept position (left or right padding alike).
A kind outside these, a mask that keeps no position of a sequence, or shapes that disagree: refused by name.

The rules and the refusals are the Triton branch's; `tests/unit/runtime/test_the_pytorch_embedding_pool_pools_as_
the_triton_branch.py` holds both equal (cls and last bit for bit, mean and the normalisation within the rounding of
their float32 sums).
"""
from __future__ import annotations

import torch

POOLING_KINDS = ("mean", "cls", "last")


def pool_hidden(hidden: torch.Tensor, mask: torch.Tensor, kind: str) -> torch.Tensor:
    """[B, T, H] hidden states and [B, T] attention mask (1 kept, 0 padding) -> [B, H] in float32."""
    if kind not in POOLING_KINDS:
        raise ValueError(f"pool_hidden: pooling {kind!r} is not one of {POOLING_KINDS}")
    if hidden.dim() != 3 or tuple(mask.shape) != tuple(hidden.shape[:2]):
        raise ValueError(f"pool_hidden: hidden {tuple(hidden.shape)} and mask {tuple(mask.shape)} are not [B, T, H] "
                         f"and [B, T]")
    keep = mask.to(torch.bool)
    counts = keep.sum(dim=1)
    if bool((counts == 0).any()):
        raise ValueError(f"pool_hidden: sequence(s) {torch.nonzero(counts == 0).flatten().tolist()} keep no position")
    h = hidden.to(torch.float32)
    if kind == "cls":
        return h[:, 0, :].clone()
    if kind == "last":
        last = hidden.shape[1] - 1 - torch.argmax(keep.flip(1).to(torch.uint8), dim=1)   # the last kept position
        return h[torch.arange(h.shape[0]), last, :]
    return torch.einsum("bth,bt->bh", h, keep.to(torch.float32)) / counts[:, None].to(torch.float32)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """Each row scaled to unit L2 norm; a zero row is refused by name (its direction does not exist)."""
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    if bool((norms == 0).any()):
        raise ValueError("l2_normalize: a zero vector has no direction to normalise")
    return x / norms
