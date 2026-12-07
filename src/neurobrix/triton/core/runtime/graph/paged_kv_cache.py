"""The compiled engine's paged KV cache (state engine step 2, docs/design/state-engine.md §4.3.1).

Mirror of nbxtensor/memory/paged_kv.py with the compiled engine's raw allocation: per layer a K pool and a V pool
`[num_pages, kv_heads, page_tokens, D]` (torch tensors on the device that layer's attention runs on — a model split
across cards keeps each layer's state on its card), one PagePool and one PageTable per sequence (the PyTorch branch's
own page bookkeeping, neurobrix/pytorch/kv_pages.py: the library's rules, never the library, red line R34).
The append writes the step's positions into their slots; the attention reads the sequence's pages GATHERED through the
table into the K / V it already takes (the design's compiled branch: one gather per layer per step, the attention code
unchanged). The pool starts at the plan's size and grows by pages toward the ceiling (the model's window when the
factory raised it): never allocated at max_len up front.

The interface the wrapper (kv_cache_wrapper.py) and both compiled flows call: update, get_seq_len, get_cache, clear.
"""
from __future__ import annotations
