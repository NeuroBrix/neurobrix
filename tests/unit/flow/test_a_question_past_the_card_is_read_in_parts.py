"""A question longer than the card's share of the decoder cache, in the multimodal flows of both branches: the language
model reads it in parts, each with its own vectors, positions and places of the images, and all of it once.

The oracle is the same request read in one pass (`_vlm_walk`): its text, its positions, its further levels, its per-layer
rows, and the rows its speech leg receives. `PagedCache` refuses a run past the card's pages."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.kv_mask_facts import LayerMask
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.flow._vlm_walk import AUDIO, TAP, PagedCache, Walk, clip_at
from tests.unit.flow.test_a_vlm_decode_feeds_each_token_once_and_its_speech_leg_every_row import (
    CFM, DECODES, END, SPEAKS, A, B, _host, _speech, _walk)

SHARES = pytest.mark.parametrize("page,pages", [(1, 1), (2, 2), (3, 1)])
BOTH_WAYS = (LayerMask(two_way_images=True),)


def _both(side, tmp_path, monkeypatch, make, cache):
    """The request of `make` read in one pass, then over `cache`."""
    walks = []
    for name, held in (("whole", True), ("parts", cache)):
        root = tmp_path / name
        root.mkdir()
        walks.append(make(root).decode(monkeypatch, [A, B, END], held))
    return walks


def _joined(walk, count):
    """The first `count` runs of the language model as one: its text, and each plane of its positions."""
    runs = walk.steps[:count]
    return "".join(text for text, _ in runs), [sum(planes, []) for planes in zip(*(at for _, at in runs))]


def _levels(walk, count):
    """The further levels of the first `count` runs, their places counted from the start of the question."""
    levels = [([], []), ([], [])]
    for (start, _), run in zip(walk.cache.chunks or [(0, 0)], walk.levels_read[:count]):
        for (places, values), (at, given) in zip(levels, run):
            places += [start + place for place in at]
            values += given
    return levels


@SIDES
@SHARES
@pytest.mark.parametrize("creator,sense", DECODES)
def test_the_parts_are_the_question_of_one_pass(creator, sense, page, pages, side, tmp_path, monkeypatch):
    side, cache = Side(side, monkeypatch), PagedCache(page, pages)
    whole, parts = _both(side, tmp_path, monkeypatch,
                         lambda root: _walk(side, root, monkeypatch, creator, sense, max_tokens=5), cache)
    count = len(cache.chunks)
    assert count > 1 and all(rows <= page * pages for _, rows in cache.chunks)
    assert _joined(parts, count) == _joined(whole, 1)
    assert parts.steps[count:] == whole.steps[1:]
    assert parts.resolved["global.generated_token_ids"] == [A, B, END]
    if whole.levels_read:
        assert _levels(parts, count) == _levels(whole, 1)
        assert parts.levels_read[count:] == whole.levels_read[1:]
    if whole.layers_read:
        assert "".join(parts.layers_read[:count]) == whole.layers_read[0]
        assert parts.layers_read[count:] == whole.layers_read[1:]


@SIDES
@SHARES
@pytest.mark.parametrize("creator", ["qwen3_vl", "qwen3_omni", "minicpm", "ming"])
def test_each_part_reads_the_rows_of_its_own_images(creator, page, pages, side, tmp_path, monkeypatch):
    """Two images: a part is handed the vectors, and the further levels, of its places, whichever image they are in."""
    side, cache = Side(side, monkeypatch), PagedCache(page, pages)
    whole, parts = _both(side, tmp_path, monkeypatch, lambda root: Walk(
        side, root, monkeypatch, creator, [("image", [4]), ("image", [8])], max_tokens=5), cache)
    count = len(cache.chunks)
    assert "v11" in whole.steps[0][0] and _joined(parts, count) == _joined(whole, 1)
    if whole.levels_read:
        assert _levels(parts, count) == _levels(whole, 1) and len(_levels(whole, 1)[0][0]) == 12


@SIDES
@pytest.mark.parametrize("creator,sense", DECODES)
def test_a_question_that_fits_on_the_card_keeps_its_one_pass(creator, sense, side, tmp_path, monkeypatch):
    side, cache = Side(side, monkeypatch), PagedCache(64, 2)
    whole, parts = _both(side, tmp_path, monkeypatch,
                         lambda root: _walk(side, root, monkeypatch, creator, sense, max_tokens=5), cache)
    assert parts.steps == whole.steps and len(parts.steps) == 3 and cache.chunks == [] and cache.decoding


@SIDES
@pytest.mark.parametrize("page,pages", [(1, 6), (2, 3), (3, 2)])
def test_a_part_holds_the_whole_of_an_image_read_both_ways(page, pages, side, tmp_path, monkeypatch):
    side, cache = Side(side, monkeypatch), PagedCache(page, pages, BOTH_WAYS)
    whole, parts = _both(side, tmp_path, monkeypatch, lambda root: Walk(
        side, root, monkeypatch, "gemma", [("image", [4]), ("image", [4])], max_tokens=5), cache)
    count, spans = len(cache.chunks), parts.spans[0]
    assert count > 1 and len(spans) == 2 and _joined(parts, count) == _joined(whole, 1)
    for first, past in spans:
        assert any(start <= first and past <= start + rows for start, rows in cache.chunks), "an image is cut"


@SIDES
def test_an_image_read_both_ways_past_the_card_is_refused_by_name(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    walk = _walk(side, tmp_path, monkeypatch, "gemma", "image")
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: the image at positions \d+ to \d+ \(4 rows\).* holds 3 positions"):
        walk.decode(monkeypatch, [A, END], PagedCache(1, 3, BOTH_WAYS))
    ((first, _),) = walk.spans[0]
    assert sum(rows for _, rows in walk.cache.chunks) == first, "no row of the image was run"


# -- the rows kept for the voice ---------------------------------------------------------------------------------------

@SIDES
@SHARES
@pytest.mark.parametrize("sense", ["text", "image", "audio"])
def test_a_leg_that_merges_the_hidden_rows_receives_those_of_every_part(sense, page, pages, side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    received = _speech(side, monkeypatch, "speech_cfm", "SpeechCFMLeg")
    walk = _walk(side, tmp_path, monkeypatch, "minicpm", sense, topology=CFM, max_tokens=5,
                 resolved={**SPEAKS, "global.reference_audio": clip_at(tmp_path)})
    walk.counts[AUDIO] *= 2                                         # the voice is a sound too
    walk.decode(monkeypatch, [A, B, END], PagedCache(page, pages))
    (given,), count = received, walk.host("global.input_ids").shape[1]
    assert len(walk.cache.chunks) > 1 and _host(given["lm_hidden"]) == list(range(count + 2))


@SIDES
@SHARES
def test_a_leg_that_reads_the_tap_receives_the_row_of_every_part(page, pages, side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    received = _speech(side, monkeypatch, "speech", "SpeechLeg")
    walk = _walk(side, tmp_path, monkeypatch, "qwen3_omni", "audio", topology={"speech": {"condition_type": "hidden_tap"}},
                 resolved=SPEAKS, max_tokens=5)
    walk.decode(monkeypatch, [A, B, END], PagedCache(page, pages))
    (given,), count = received, walk.host("global.input_ids").shape[1]
    assert len(walk.cache.chunks) > 1 and _host(given["hidden_tap"]) == [TAP + p for p in range(count + 2)]


@SIDES
@pytest.mark.parametrize("parts", [False, True], ids=["whole", "parts"])
def test_a_talker_receives_the_row_of_every_position_of_the_question(parts, side, tmp_path, monkeypatch):
    walk = _walk(Side(side, monkeypatch), tmp_path, monkeypatch, "ming", "text", max_tokens=5)
    received, cache = [], PagedCache(3, 1) if parts else True
    monkeypatch.setattr(walk.flow, "_talks", lambda: True)
    monkeypatch.setattr(walk.flow, "_say_the_answer", lambda *given: received.append(given))
    walk.decode(monkeypatch, [A, B, END], cache)
    (_posed, rows, said), = received
    assert _host(rows) == list(range(walk.host("global.input_ids").shape[1])) and said == [A, B, END]


# -- the rule of the cut, and the steps --------------------------------------------------------------------------------

def _steps(wrapper, engine):
    if engine == "core":
        from neurobrix.core.flow.decoder_cache import DecodeSteps
    else:
        from neurobrix.triton.flow.decoder_cache import DecodeSteps
    return DecodeSteps(wrapper)


ENGINES = pytest.mark.parametrize("engine", ["core", "triton"])


@ENGINES
def test_rows_that_are_not_one_a_position_are_refused_on_a_cut(engine):
    import numpy as np
    steps, rows = _steps(PagedCache(2, 1), engine), np.arange(5)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: 5 source rows for 4 positions"):
        for _ in steps.passes(8):
            with steps:
                steps.rows_here(rows, [(2, 6)])


@ENGINES
def test_the_recurrent_state_is_told_the_rows_of_each_part_and_its_end(engine):
    told, wrapper = [], PagedCache(2, 2)
    state = SimpleNamespace(begin_chunk=lambda real: told.append(real))
    wrapper.decode_executor = executor = SimpleNamespace(_decoder_recurrent_state=state, decode_step=False)
    steps = _steps(wrapper, engine)
    for _ in steps.passes(10):
        with steps:
            assert executor.decode_step is False
    assert told == [4, None, 4, None, 2, None] and steps.one_token and wrapper.decoding


@ENGINES
def test_an_interrupted_part_leaves_no_part_open(engine):
    told, wrapper = [], PagedCache(2, 2)
    wrapper.decode_executor = SimpleNamespace(
        _decoder_recurrent_state=SimpleNamespace(begin_chunk=lambda real: told.append(real)), decode_step=False)
    steps = _steps(wrapper, engine)
    with pytest.raises(ValueError):
        for _ in steps.passes(10):
            with steps:
                raise ValueError
    assert told == [4, None] and not steps.one_token and not wrapper.decoding


@ENGINES
def test_the_parts_follow_the_chunk_the_plan_priced(engine):
    wrapper = PagedCache(2, 4)
    wrapper.planned_chunk = 3
    steps = _steps(wrapper, engine)
    for _ in steps.passes(20):
        with steps:
            pass
    assert max(rows for _, rows in wrapper.chunks) <= 3 and sum(rows for _, rows in wrapper.chunks) == 20


def test_a_branch_that_holds_its_masks_cuts_to_the_reserve_priced_for_them():
    """The rule of the text sessions (`price.spilled_chunk_rows`), over a spill only."""
    from neurobrix.core.flow.decoder_cache import card_cut
    from neurobrix.core.state.price import spilled_chunk_rows
    cache = PagedCache(64, 40).cache
    priced = spilled_chunk_rows(1024, 64, 2560, [None])
    assert card_cut(cache, 0, 1024, 1024, [None]) == 1024
    cache.spilled = 1024
    assert card_cut(cache, 1024, 1024, 1024, [None]) == min(1024, priced)
    assert card_cut(cache, 1024, 1024, 1024) == 1024


def test_a_part_that_begins_inside_a_page_leaves_room_for_the_rows_that_page_holds():
    from neurobrix.core.flow.decoder_cache import card_cut
    cache = PagedCache(4, 2).cache
    assert [card_cut(cache, start, 20) for start in (0, 3, 4, 6)] == [8, 5, 8, 6]


@ENGINES
def test_a_question_the_card_just_holds_keeps_its_one_pass(engine):
    wrapper = PagedCache(2, 2)
    steps = _steps(wrapper, engine)
    for seen in steps.passes(4):
        with steps:
            assert seen == (0, 4) and steps.chunk is None
    assert wrapper.chunks == [] and wrapper.decoding


@ENGINES
def test_no_part_stays_open_after_the_question_or_a_loop_left_early(engine):
    steps = _steps(PagedCache(2, 2), engine)
    for _ in steps.passes(10):
        with steps:
            pass
    assert steps.chunk is None and steps.one_token
    steps = _steps(PagedCache(2, 2), engine)
    left = steps.passes(10)
    next(left)
    left.close()
    assert steps.chunk is None and steps.feed("whole", "last") == "whole"


@ENGINES
def test_the_cut_is_reckoned_on_the_sequence_the_steps_read(engine):
    """Another sequence was read last: the first part is cut once the cache holds this one."""
    from tests.unit.flow._vlm_walk import BranchedCache
    wrapper = BranchedCache(2, 2)
    steps = _steps(wrapper, engine)
    steps.branch, other = wrapper.new_branch(), wrapper.used
    next(steps.passes(10))
    assert wrapper.used is steps.branch and other is not steps.branch


def test_the_triton_steps_cut_a_part_to_the_reserve_priced_for_its_masks():
    """The masks of a whole pass are held there: the parts over a spill are those of the text session's rule."""
    from neurobrix.core.runtime.kv_mask_facts import LayerMask
    from neurobrix.core.state.price import spilled_chunk_rows
    for masks, windows in (((), [None]), ((LayerMask(window=512),), [512])):
        priced = spilled_chunk_rows(1024, 64, 1024, windows)
        assert priced < 1024
        wrapper = PagedCache(64, 16, masks)
        wrapper.planned_chunk = 1024
        steps = _steps(wrapper, "triton")
        for _ in steps.passes(4096):
            with steps:
                pass
        assert [rows for _, rows in wrapper.chunks][1] == priced
