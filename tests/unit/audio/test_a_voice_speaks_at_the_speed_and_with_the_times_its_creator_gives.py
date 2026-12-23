"""The speed of a segment, the frames a plan holds for it, and when each word is said: each value read from the creator's
own functions executed on the processor (hexgrad/kokoro@dfb907a0 `kokoro/pipeline.py` `join_timestamps`,
`kokoro/model.py` lines 108 to 110)."""
import pytest

from neurobrix.core.components.speaking_rate import frames_per_token, rate_asked, rate_of
from neurobrix.core.components.word_times import WordClock, clock_of, word_times

BLOCK = {"method": "predicted_durations", "samples_per_frame": 600, "lead_frames": 3, "languages": ["a", "b"]}


@pytest.mark.parametrize("words, frames, times", [
    # the four cells of the contract
    ([(2, True), (0, False)], [5, 10, 8, 2, 3], [(4, 42), None]),
    ([(2, True), (0, True)], [5, 10, 8, 2, 4, 3], [(4, 42), None]),
    ([(2, True), (0, True), (1, False)], [5, 10, 8, 2, 4, 6, 7, 3], [(4, 42), None, (50, 70)]),
    ([(2, True), (0, False), (1, False)], [5, 10, 8, 2, 7, 3], [(4, 42), None, (42, 58)]),
    # drawn at random, among twenty thousand compared with the creator's
    ([(1, False), (1, False), (0, True), (0, True), (5, True)], [9, 3, 5, 2, 8, 12, 4, 1, 5, 3, 9, 12],
     [(12, 18), (18, 28), None, None, None]),
    ([(0, True), (2, False)], [7, 10, 11, 6, 12], [None, None]), ([(1, False)], [11, 11, 6], [(16, 38)]),
    ([(1, False)], [3, 4], [None]), ([], [9], [])])
def test_a_word_is_said_when_the_creator_s_own_count_says(words, frames, times):
    assert word_times(words, frames, 3) == times


def test_a_time_is_read_from_the_container_s_clock():
    clock = clock_of({"word_timestamps": BLOCK})
    assert clock == WordClock(600, 3, ("a", "b")) and clock.seconds(42, 24000) == 0.525
    for key in BLOCK:
        with pytest.raises(RuntimeError, match=key):
            clock_of({"word_timestamps": {k: v for k, v in BLOCK.items() if k != key}})
    for changed in ({"method": "cross_attention_dtw"}, {"lead_frames": -1}, {"samples_per_frame": 0}, {"languages": [1]}):
        with pytest.raises(RuntimeError, match=next(iter(changed))):
            clock_of({"word_timestamps": {**BLOCK, **changed}})


def test_a_speed_is_a_number_or_a_table_by_length():
    assert [rate_asked(asked).at(80) for asked in (1.5, "1.5", 2, "0:1.0,80:1.2", "0:1.0, 81:1.2")] == [1.5, 1.5, 2.0, 1.2, 1.0]
    table = rate_asked("0:1.0,80:1.2,100:3")
    assert [table.at(n) for n in (0, 79, 80, 99, 100, 510)] == [1.0, 1.0, 1.2, 1.2, 3.0, 3.0]
    assert rate_of(None, {"speed": 0.75}).at(9) == 0.75 and rate_of("2", {}).at(9) == 2.0


@pytest.mark.parametrize("asked", [0, -1, "0", "fast", "", True, "nan", "inf", "1e-50", "1e400", None, "0:1,80", "1:1.0", "0:1,0:2",
                                   "0:1,9:1,5:1", "0:1,9:0", ":1", "0:1,-3:2", "0:1,"])
def test_a_speed_that_is_none_is_refused_with_what_was_asked(asked):
    with pytest.raises(RuntimeError) as refused:
        rate_asked(asked)
    assert "--speed" in str(refused.value) and repr(asked) in str(refused.value)


def test_a_container_that_states_no_speed_is_refused():
    for defaults in ({}, {"speed": None}, {"speed": 0}, {"speed": -1.0}, {"speed": "1"}):
        with pytest.raises(RuntimeError, match="'speed'"):
            rate_of(None, defaults)
    for defaults in ({}, {"max_frames_per_token": 0}):
        with pytest.raises(RuntimeError, match="max_frames_per_token"):
            frames_per_token(defaults)
    assert frames_per_token({"max_frames_per_token": 50}) == 50


@pytest.mark.parametrize("speed, frames", [(1, 50), (2.5, 20), (4, 12), (100, 1), (1000, 1), (0.5, 100), (20, 2), (3.0, 17),
                                           (100 / 3, 2)])
def test_the_longest_token_lasts_what_the_creator_s_rounding_gives(speed, frames):
    """Half a frame goes to the even side (50 / 4 = 12.5 is 12, 50 / 20 is 2), one frame at least."""
    assert rate_asked(speed).most_frames(510, 2, 50) == 512 * frames


def test_a_table_is_priced_at_its_longest_segment_whatever_its_length():
    assert rate_asked("0:0.25,10:1").most_frames(510, 2, 50) == 512 * 50
    assert rate_asked("0:0.25,300:1").most_frames(510, 2, 50) == (299 + 2) * 200
    assert rate_asked("0:1,511:0.1").most_frames(510, 2, 50) == 512 * 50                   # a length no segment reaches
    assert rate_asked("0:1,510:0.1").most_frames(510, 2, 50) == 512 * 500
    assert rate_asked("0:0.1,600:1").most_frames(510, 2, 50) == 512 * 500, "a segment stops at 510 where its step does not"
