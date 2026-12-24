"""A run whose package names no `max_tokens` (`defaults.max_tokens: null`, red line 23: the vendor publishes none) is
bounded by its own request when the plan counted its prompt (`prompt_rows` > 0: `floor_max_tokens` = prompt +
--max-tokens), + margin, never the whole window; a conversation (no counted prompt), a run without a request and serving
keep the window; a package's max_tokens is unchanged (`core/state/price.kv_cache_size`, state engine)."""
from neurobrix.core.state.price import DEFAULT_PROMPT_MARGIN, kv_cache_size, kv_min_tokens

WINDOW = 2048            # TinyLlama's max_position_embeddings
TOKEN_BYTES = 1024
ROOM = WINDOW * TOKEN_BYTES * 4   # memory is never what bounds these cases
PROMPT = 22
ASKED = 32
ENTRY = {"window": WINDOW}


def _size(serve, max_tokens, floor, prompt_rows):
    return kv_cache_size(ENTRY, TOKEN_BYTES, max_tokens, DEFAULT_PROMPT_MARGIN, serve, ROOM,
                         floor_max_tokens=floor, prompt_rows=prompt_rows)["max_cache_len"]


def test_serving_keeps_the_whole_window():
    assert _size(True, 0, PROMPT + ASKED, PROMPT) == WINDOW


def test_a_run_with_a_counted_prompt_holds_its_request_and_margin():
    expected = kv_min_tokens(PROMPT + ASKED, DEFAULT_PROMPT_MARGIN, False)
    assert expected == PROMPT + ASKED + DEFAULT_PROMPT_MARGIN < WINDOW
    assert _size(False, 0, PROMPT + ASKED, PROMPT) == expected


def test_a_run_whose_turns_come_later_keeps_the_window():
    # request_decode_bound gives the request alone when seq_len is None: 32 + margin would cut a conversation
    assert _size(False, 0, ASKED, 0) == WINDOW


def test_a_package_max_tokens_is_unchanged():
    assert _size(False, 128, PROMPT + ASKED, PROMPT) == 128 + DEFAULT_PROMPT_MARGIN


def test_a_run_without_a_request_keeps_the_window():
    assert _size(False, 0, 0, PROMPT) == WINDOW


def test_a_request_past_the_window_is_cut_at_the_window():
    assert _size(False, 0, WINDOW, PROMPT) == WINDOW
