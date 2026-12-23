"""A served prefill chunk that runs over positions spilled to host memory keeps, on the card, the mask of the card's keys
and one mask per host block it reads; the plan priced one mask per read pattern, at the plan's own chunk. The chunk's
rows are cut so what it holds fits that price. It used to run the plan's whole chunk: three times the reserve."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.kv_mask_facts import CAUSAL, LayerMask
from neurobrix.core.state.price import session_chunk_attention_bytes, spilled_chunk_rows

PAGE, CARD = 64, 64 * 16


def _held(rows, card, window):
    """The bytes of the masks a chunk of `rows` keeps for one pattern over a card part of `card` keys, whatever the
    positions spilled: the library's rule (`memory.chunk_attention`) counted block by block."""
    worst = 0
    for spilled in range(PAGE, 6 * card, PAGE):
        start, first, keys = spilled + card - rows, 0, {("card", card): card}
        while first < spilled:
            n = min(card, spilled - first)
            if window is None or first + n > start - window + 1:
                keys[(n, first if window else 0)] = n
            first += n
        worst = max(worst, sum(keys.values()))
    return rows * worst * 4


@pytest.mark.parametrize("windows", [[None], [700], [None, 700], [None, 4096]], ids=str)
@pytest.mark.parametrize("chunk", [1024, 512, 192])
def test_what_the_chunk_holds_fits_the_price(chunk, windows):
    rows = spilled_chunk_rows(chunk, PAGE, CARD, windows)
    reserve = session_chunk_attention_bytes(chunk, CARD, "float16", "triton", lambda _dtype: 4, masks=len(windows))
    assert rows % PAGE == 0 and rows >= PAGE
    assert sum(_held(rows, CARD, w) for w in windows) <= reserve or rows == PAGE
    if None in windows:                 # what the whole chunk held; a window the card's part holds reads no host block
        assert sum(_held(chunk, CARD, w) for w in windows) > reserve
    assert spilled_chunk_rows(chunk, PAGE, CARD, [None]) == max(chunk // 3 // PAGE, 1) * PAGE


@pytest.mark.parametrize("masks, cut", [((), 320), ((CAUSAL, CAUSAL), 320), ((CAUSAL, LayerMask(700, True)), 256)])
def test_the_triton_session_cuts_the_chunks_that_run_over_a_spill(masks, cut, monkeypatch):
    import neurobrix.triton.session as module
    ran = []

    class Cache:
        page_tokens, card_pages, host_spill, spilled, length = PAGE, CARD // PAGE, object(), 0, 0

        def truncate(self, length):
            self.length = length
    cache = Cache()
    session = module.TritonLMSession.__new__(module.TritonLMSession)
    session.kv_wrapper = SimpleNamespace(cache=cache, masks=masks, set_decode_mode=lambda: None)
    session.executor, session.graph_inputs, session.device_idx = object(), (), 0
    session.position_ids_rank = 2
    session.uses_embeds, session.uses_absolute_position, session.recurrent_state = False, False, None
    session.reset_for_new_sequence = lambda: None
    session._add_visual_stubs = lambda inputs: None
    session._last_chunk_rows = lambda outputs, rows, real: "rows"

    def run(inputs, start, real):
        ran.append(inputs["input_ids"].shape[1])
        cache.spilled = max(0, start + ran[-1] - CARD)
        cache.spilled += -cache.spilled % PAGE
    session._run_prefill_chunk = run
    monkeypatch.setattr(module._nbx_device, "select", lambda index: None)
    monkeypatch.setattr(module.Tensor, "from_numpy", staticmethod(lambda array: np.asarray(array)))
    assert session._prefill_chunks(list(range(3 * CARD)), 1, 0, CARD) == "rows"
    assert ran[0] == CARD, "the card holds the first chunk whole: the plan's rows"
    assert max(ran[1:]) == cut and sum(ran) >= 3 * CARD
    ran.clear()
    cache.host_spill, cache.spilled = None, 0
    session._prefill_chunks(list(range(3 * CARD)), 1, 0, CARD)
    assert ran == [CARD] * 3, "a cache with no host spill runs the plan's chunk"
