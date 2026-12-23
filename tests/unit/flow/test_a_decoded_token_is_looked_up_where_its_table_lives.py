"""The audio-LLM flow runs every token-table op where the table lives and joins
the result where the context lives.

Under a host placement of the language model (granite-speech-3.3-8b compiled on
a 16 GB card) the embedding table is on the CPU while the context is on the GPU.
The prompt's lookup was fixed on 2026-09-05 and its join on 2026-09-21, but the
decode step still built its index on the GPU and torch refused the lookup
("index is on cuda:0, different from other tensors on cpu", 2026-10-04): the
first generated token killed the run. The lookups of the prompt and of the decode
step go through the shared `table_gather.gather_rows`.
"""
import pytest
pytest.importorskip("torch")
import torch

from neurobrix.pytorch.core.flow.table_gather import gather_rows


def embed_ids(ids, table, like, dtype):
    # The flow's `_embed`: every lookup goes through the shared brick.
    return gather_rows(table, [list(ids)], device=like.device, dtype=dtype)


def _old_decode_lookup(token, table, like, dtype):
    # The decode step before the fix: the index on the context's device.
    index = torch.tensor([[token]], dtype=torch.long, device=like.device)
    return torch.nn.functional.embedding(index, table).to(dtype=dtype)


def test_the_lookup_returns_the_tables_rows_in_the_requested_dtype():
    table = torch.randn(11, 6)
    like = torch.zeros(1, 3, 6)
    out = embed_ids([4, 0, 10], table, like, torch.float16)
    assert out.shape == (1, 3, 6) and out.dtype == torch.float16
    assert torch.equal(out, table[[4, 0, 10]].unsqueeze(0).to(torch.float16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU beside the host table")
def test_a_host_table_feeds_a_gpu_context_at_every_step():
    table = torch.randn(13, 8)                       # the host placement
    context = torch.randn(1, 2, 8, device="cuda")    # the context on the card
    with pytest.raises(RuntimeError, match="same device"):
        _old_decode_lookup(5, table, context, torch.float32)   # the defect, reproduced
    step = embed_ids([5], table, context, torch.float32)
    assert step.device == context.device
    joined = torch.cat([context, step], dim=1)                 # the join torch refused on mps
    assert torch.equal(joined[0, 2].cpu(), table[5])
