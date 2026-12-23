"""How a recording is written down (core/module/audio/stt_longform.py), rule by rule against the creator's own program
(openai/whisper transcribe.py, decoding.py), on a decoder that says what it is told. No card."""
import math

import numpy as np
import pytest

from neurobrix import decode_stop
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.audio import stt_longform as L
from tests.unit.transcription_facts import (
    EN, ENCODED, EOS, FR, NO_STAMPS, PREVIOUS, SOT, STAMP, TRANSCRIBE, TRANSLATE, VOCAB, Words, declared, row, sound)

START = [SOT, EN, TRANSCRIBE]


class Told:
    """The decoder of a branch: attempt k says `attempts[k]`, a token or a (token, sureness) at a time, then the end."""

    def __init__(self, *attempts, silence=0.0, spoken=None):
        self.attempts, self.silence, self.spoken = [list(a) for a in attempts], silence, spoken
        self.heard, self.asked, self.draws, self.k = [], [], [], -1

    def encode(self, mel):
        self.heard.append(mel)
        return ENCODED

    def begin(self, n_beams=1):
        if self.spoken is None:
            self.k += 1
        self.asked.append(None)

    def logits(self, ids, at, beam=0):
        if self.spoken is not None:                     # the language is asked first
            out, self.spoken = np.stack([row(self.spoken, 9.0, silence=20.0)]), None      # a louder id is no language
            assert (list(ids), list(at)) == ([SOT], [0])
            return out
        if self.asked[-1] is None:
            self.asked[-1], self.places = list(ids), list(at)
        said = self.attempts[self.k]
        step = len(ids) - len(self.asked[-1])
        token = said[step] if step < len(said) else EOS
        rows = [row(*token) if isinstance(token, tuple) else row(token)]
        return np.stack([row(0, 0.0, self.silence)] * (len(at) - 1) + rows)

    def draw(self, values, temperature):
        self.draws.append(temperature)
        return int(values.argmax())


def run(decoder, content=2000, defaults=None, asked=None, **more):
    rules = L.rules_of(defaults or declared(), asked or {}, Words())
    return L.transcribe(decoder, sound(content), rules, Words(), **more)


# ---- what the container declares -------------------------------------------------------------------------------

@pytest.mark.parametrize("key", [
    "retry_temperatures", "compression_ratio_threshold", "logprob_threshold", "no_speech_threshold",
    "no_speech_token_id", "condition_on_previous_text", "previous_text_token_id", "previous_text_max_tokens",
    "previous_text_max_temperature", "transcription", "temperature", "max_tokens", "decoder_start_token_id",
    "no_timestamps_token_id", "forced_decoder_ids", "suppress_tokens", "begin_suppress_tokens",
    "max_initial_timestamp_index", "repetition_penalty"])
def test_a_rule_the_container_leaves_out_is_refused_by_name(key):
    with pytest.raises(ContractRefusal, match=key):
        L.rules_of(declared(drop=key), {}, Words())


def test_the_start_is_the_containers_and_the_requests():
    assert L.rules_of(declared(), {}, Words()).start == tuple(START)          # <|notimestamps|> is never written
    asked = {"global.language": "fr", "global.task": "translate"}
    assert L.rules_of(declared(), asked, Words()).start == (SOT, FR, TRANSLATE)
    with pytest.raises(RuntimeError, match="summarize"):
        L.rules_of(declared(), {"global.task": "summarize"}, Words())
    with pytest.raises(RuntimeError, match="forced_decoder_ids"):
        L.rules_of(declared(forced_decoder_ids=[[2, TRANSCRIBE]]), {}, Words())


def test_a_temperature_the_user_chose_is_alone():
    assert L.rules_of(declared(), {}, Words()).temperatures == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert L.rules_of(declared(), {"global.temperature": 0.0}, Words()).temperatures == (0.0,)


def test_the_cache_holds_the_text_before_the_start_and_the_window():
    assert L.rules_of(declared(), {}, Words()).cache_positions == 448
    short = declared(transcription={"previous_text_max_tokens": 10}, max_tokens=20)
    assert L.rules_of(short, {}, Words()).cache_positions == 1 + 10 + 3 + 20
    assert L.prompt_margin(declared()) == 1 + 223 + 1 + 3
    assert L.prompt_margin({"max_tokens": 5}) == 0


# ---- the logit rules -------------------------------------------------------------------------------------------

def _ruled(sampled, values=None):
    values = np.random.default_rng(0).standard_normal(VOCAB).astype(np.float32) if values is None else values
    return L.apply_logit_rules(values, sampled, L.rules_of(declared(), {}, Words()))


def test_a_window_starts_with_a_bounded_stamp():
    out = _ruled([])
    assert np.isneginf(out[:STAMP]).all() and np.isfinite(out[STAMP:STAMP + 51]).all()
    assert np.isneginf(out[STAMP + 51:]).all()


def test_the_suppressed_tokens_are_never_drawn():
    quiet = np.zeros(VOCAB, dtype=np.float32)
    quiet[10] = 20.0                                                          # text likelier than every stamp together
    out = _ruled([STAMP, 10], quiet)
    assert np.isneginf(out[[3, SOT, NO_STAMPS]]).all() and np.isfinite(out[40])   # the space: at the start alone


def test_stamps_come_in_pairs_and_never_decrease():
    assert np.isneginf(_ruled([STAMP, 10])[:STAMP + 1]).any() and np.isneginf(_ruled([STAMP, 10])[STAMP])
    closing = _ruled([STAMP, 10, STAMP + 50])
    assert np.isneginf(closing[:EOS]).all() and np.isneginf(closing[STAMP:STAMP + 50]).all()
    assert np.isfinite(closing[STAMP + 50])
    assert np.isneginf(_ruled([STAMP, 10, STAMP + 50, STAMP + 50])[STAMP:]).all()


def test_a_stamp_is_written_when_the_stamps_together_are_likelier_than_any_text():
    level = np.zeros(VOCAB, dtype=np.float32)
    level[10] = 3.0                                                           # e^3 = 20 against 1500 stamps
    assert np.isneginf(_ruled([STAMP, 10], level)[:STAMP]).all()


# ---- one attempt -----------------------------------------------------------------------------------------------

def _attempt(decoder, before=(), temperature=0.0, defaults=None):
    rules = L.rules_of(defaults or declared(), {}, Words())
    return L.decode_once(decoder, rules, rules.start, list(before), temperature, Words())


def test_the_text_before_comes_first_cut_to_its_length_behind_its_marker():
    told = Told([STAMP])
    _attempt(told, before=range(300))
    assert told.asked == [[PREVIOUS, *range(77, 300), *START]] and told.places == [224, 226]
    told = Told([STAMP])
    _attempt(told)
    assert told.asked == [START] and told.places == [0, 2]


def test_the_likelihood_is_the_undivided_rows_and_counts_the_end():
    told = Told([(STAMP, 5.0), (10, 9.0)])
    got = _attempt(told, temperature=0.7)
    assert got.tokens == [STAMP, 10] and told.draws == [0.7] * 3
    first = 5.0 - math.log(math.exp(5.0) + 50)                                # 51 stamps are left at the first place
    assert got.avg_logprob == pytest.approx((first + _likely(10, 9.0, [STAMP]) + _likely(EOS, 30.0, [STAMP, 10])) / 3)


def _likely(token, sure, sampled):
    ruled = _ruled(sampled, row(token, sure)).astype(np.float64)
    return float(ruled[token] - np.log(np.exp(ruled).sum()))


def test_silence_is_read_where_the_text_starts_before_any_rule():
    got = _attempt(Told([STAMP], silence=12.0))
    assert got.no_speech_prob == pytest.approx(math.exp(12) / (math.exp(12) + VOCAB - 1), rel=1e-6)


def test_the_compression_is_the_bytes_of_the_text_over_zlibs():
    import zlib
    got = _attempt(Told([STAMP, *[1] * 60]))
    assert got.compression_ratio == 60 / len(zlib.compress(b"b" * 60))


def test_a_window_samples_its_bound_and_the_decoders_context():
    told = Told([STAMP, *[(i % 20, 40.0) for i in range(500)]])
    assert len(_attempt(told).tokens) == 224
    told = Told([STAMP, *[(i % 20, 40.0) for i in range(500)]])
    assert len(_attempt(told, before=range(40), defaults=declared(max_tokens=600)).tokens) == 449 - 41 - 3


# ---- retries ---------------------------------------------------------------------------------------------------

LOOP = [STAMP, *[1] * 80]
GOOD = [STAMP, 7, 4, 11, STAMP + 60]
UNSURE = [(t, 0.5) for t in GOOD]


def test_a_repetitive_window_is_decoded_again_at_the_next_temperature():
    told = Told(LOOP, LOOP, GOOD)
    tokens, text = run(told)
    assert (tokens, text, set(told.draws)) == (GOOD, "hel", {0.2, 0.4})


def test_an_unlikely_window_is_decoded_again_unless_nobody_speaks():
    told = Told(UNSURE, GOOD)
    assert run(told)[0] == GOOD and told.k == 1
    told = Told(UNSURE, GOOD, silence=12.0)
    assert run(told) == ([], "") and told.k == 0


def test_a_repetitive_window_where_nobody_speaks_is_decoded_again_only_when_it_is_likely():
    """The creator's own order (whisper `transcribe.py`, decode_with_fallback): a silence is an unlikely window the model
    hears nobody in; a likely one is judged on its repetition, whoever the model hears."""
    told = Told(LOOP, GOOD, silence=12.0)
    assert run(told)[0] == GOOD and told.k == 1
    told = Told([(token, 0.5) for token in LOOP], GOOD, silence=12.0)
    assert run(told) == ([], "") and told.k == 0


def test_the_last_attempt_is_kept_even_when_it_missed():
    told = Told(*[LOOP] * 6)
    assert run(told)[0] == LOOP and told.k == 5


def test_a_sure_text_is_kept_where_the_model_hears_nobody():
    assert run(Told(GOOD, silence=12.0))[0] == GOOD


# ---- windows ---------------------------------------------------------------------------------------------------

def test_the_segments_of_a_window():
    s = STAMP
    assert L.segments_of([s, 1, 2], s) == ([(s, 1, 2)], None)
    assert L.segments_of([s, 1, s + 40], s) == ([(s, 1, s + 40)], None)
    assert L.segments_of([s, 1, s + 40, s + 40, 2], s) == ([(s, 1, s + 40)], 40)
    assert L.segments_of([s, 1, s + 40, s + 40, 2, s + 90], s) == ([(s, 1, s + 40), (s + 40, 2, s + 90)], None)
    assert L.segments_of([s, 1, s + 40, s + 41, 2, s + 90, s + 90], s) == ([(s, 1, s + 40), (s + 41, 2, s + 90)], 90)


def test_the_next_window_starts_at_the_last_complete_segment():
    told = Told([STAMP, 7, STAMP + 600, STAMP + 600, 9], [STAMP, 9, STAMP + 80])
    tokens, text = run(told, content=2500)
    assert tokens == [STAMP, 7, STAMP + 600, STAMP, 9, STAMP + 80] and text == "hj"
    whole = sound(2500)["mel"]
    assert np.array_equal(told.heard[1][:, :1300], whole[:, 1200:2500]) and not told.heard[1][:, 1300:].any()


def test_a_segment_without_length_or_text_is_dropped():
    s = STAMP
    tokens, _ = run(Told([s, 1, s + 10, s + 10, 40, s + 20, s + 20, 5, s + 60]))
    assert tokens == [s, 1, s + 10, s + 20, 5, s + 60]
    rules = L.rules_of(declared(), {}, Words())
    assert not L._says_something([s + 10, 2, s + 10], True, rules, Words())
    assert L._says_something([s, 2, s], False, rules, Words())


def test_the_text_is_carried_until_a_hot_window_or_never():
    first = [STAMP, 7, STAMP + 60]
    told = Told(first, first, first)
    run(told, content=7000)
    assert told.asked == [START, [PREVIOUS, *first, *START], [PREVIOUS, *first, *first, *START]]
    told = Told(LOOP, LOOP, LOOP, first, first)                               # kept at 0.6, above 0.5
    run(told, content=5000)
    assert told.draws[-1] == 0.6 and told.asked[-1] == START
    told = Told(first, first)
    run(told, content=5000, defaults=declared(transcription={"condition_on_previous_text": False}))
    assert told.asked == [START, START]


def test_the_text_is_still_carried_at_exactly_the_hottest_temperature():
    """The creator drops it above 0.5, never at 0.5 (`if not condition_on_previous_text or result.temperature > 0.5`)."""
    first = [STAMP, 7, STAMP + 60]
    for hot, before in ((0.5, [PREVIOUS, *first, *START]), (0.51, START)):
        told = Told(first, first)
        run(told, content=5000, asked={"global.temperature": hot})
        assert set(told.draws) == {hot} and told.asked == [START, before]


def test_a_text_given_is_read_and_never_written():
    told = Told(GOOD)
    tokens, text = run(told, prompt=" ab ")
    assert told.asked == [[PREVIOUS, 40, 0, 1, *START]] and (tokens, text) == (GOOD, "hel")


@pytest.mark.parametrize("asked, forced", [({}, None), ({"global.language": "auto"}, EN)])
def test_an_unnamed_language_is_heard_once_for_the_recording(asked, forced):
    told = Told([STAMP, 7, STAMP + 60], GOOD, spoken=FR)
    ids = [[1, forced], [2, TRANSCRIBE], [3, NO_STAMPS]]
    run(told, content=4000, defaults=declared(forced_decoder_ids=ids), asked=asked)
    assert told.asked[1] == [SOT, FR, TRANSCRIBE] and told.asked[2][-3:] == [SOT, FR, TRANSCRIBE]
    assert len(told.heard) == 2                                               # the first window is what was listened to


def test_the_language_of_a_short_recording_is_heard_with_its_silence():
    told = Told(GOOD, spoken=FR)
    run(told, content=1000, asked={"global.language": "auto"})
    assert np.array_equal(told.heard[0], sound(1000)["mel"][:, :3000]) and not told.heard[1][:, 1000:].any()


def test_a_stop_ends_the_recording_without_a_retry():
    import threading
    stop = threading.Event()
    stop.set()
    decode_stop.bind(stop)
    try:
        told = Told([(STAMP, 0.5)], [(STAMP, 0.5)])                            # a missed window
        run(told, content=5000)
        assert told.k == 0 and decode_stop.honoured_at() == 1
    finally:
        decode_stop.unbind()


def test_an_encoder_of_another_stride_is_refused():
    told = Told(GOOD)
    told.encode = lambda mel: 1400
    with pytest.raises(RuntimeError, match="whole multiple"):
        run(told)


def test_a_recording_is_read_with_one_window_of_silence_after_it(monkeypatch):
    from neurobrix.core.module.audio import mel_dsp
    p = {"sample_rate": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 80, "n_samples": 480000}
    clip = np.random.default_rng(0).standard_normal(16000 + 37).astype(np.float32) * 0.1
    monkeypatch.setattr(mel_dsp, "_heard", lambda path, front: clip)
    got = mel_dsp.whisper_sound("a.wav", p)
    assert (got["mel"].shape, got["content"], got["frames"]) == ((80, 3100), 100, 3000)
    window, size = mel_dsp.whisper_window(got, 40)
    assert size == 60 and np.array_equal(window[:, :60], got["mel"][:, 40:100]) and not window[:, 60:].any()
    assert got["mel"][:, 200].any()                                           # silence has a log-mel: it is not zeros
