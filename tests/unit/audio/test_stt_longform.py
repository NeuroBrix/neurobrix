"""Long-form STT rules (core/module/audio/stt_longform.py) - no GPU.

The whisper cases are the vendor rule set replayed on hand-built token
sequences (transformers `_retrieve_segment` /
`WhisperTimeStampLogitsProcessor`, read 2026-09-02).
"""
import numpy as np
import pytest

from neurobrix.core.module.audio import stt_longform as L

NO_TS = 50364
TS = NO_TS + 1
EOS = 50257
DEFAULTS = {"no_timestamps_token_id": NO_TS,
            "forced_decoder_ids": [[1, 50259], [2, 50360]],
            "max_initial_timestamp_index": 50,
            "suppress_tokens": [1, 2, 7], "begin_suppress_tokens": [220, EOS]}
PROMPT = [50258, 50259, 50360]
IDS = (NO_TS, TS)
BEGIN = 3


def test_ids_and_begin_index_come_from_defaults():
    assert L.whisper_timestamp_ids(DEFAULTS) == IDS
    assert L.whisper_timestamp_ids({}) is None
    fm = L.whisper_forced_map(DEFAULTS, IDS, timestamps=True)
    assert fm == {1: 50259, 2: 50360}
    assert L.whisper_begin_index(fm) == 3
    assert L.whisper_begin_index({}) == 1
    # long-form without a prompt is refused (the vendor always has lang/task)
    with pytest.raises(RuntimeError, match="forced_decoder_ids"):
        L.whisper_forced_map({"no_timestamps_token_id": NO_TS}, IDS, timestamps=True)
    assert L.whisper_forced_map({}, IDS, timestamps=False) == {}


def test_forced_notimestamps_is_dropped_only_in_long_form():
    d = dict(DEFAULTS, forced_decoder_ids=[[1, 50259], [2, 50360], [3, NO_TS]])
    assert L.whisper_forced_map(d, IDS, timestamps=False) == {1: 50259, 2: 50360, 3: NO_TS}
    fm = L.whisper_forced_map(d, IDS, timestamps=True)
    assert fm == {1: 50259, 2: 50360} and L.whisper_begin_index(fm) == 3
    # a None position is the vendor's "model chooses"
    d = dict(DEFAULTS, forced_decoder_ids=[[1, None], [2, 50360]])
    assert L.whisper_forced_map(d, IDS, timestamps=True) == {2: 50360}


def _row(vocab=TS + 1501):
    rng = np.random.default_rng(0)
    return rng.standard_normal(vocab).astype(np.float32)


def test_begin_position_forces_a_bounded_initial_timestamp():
    lo = L.apply_whisper_logit_rules(_row(), PROMPT, DEFAULTS, IDS, BEGIN, timestamps=True, eos_token_id=EOS)
    assert np.isneginf(lo[:TS]).all()                 # no text at the first free slot
    assert np.isneginf(lo[NO_TS])
    assert np.isfinite(lo[TS:TS + 51]).all()          # <|0.00|> .. <|1.00|> allowed
    assert np.isneginf(lo[TS + 51:]).all()            # max_initial_timestamp_index = 50


def test_suppression_lists_apply_without_long_form():
    lo = L.apply_whisper_logit_rules(_row(), PROMPT + [100], DEFAULTS, None, BEGIN, timestamps=False, eos_token_id=EOS)
    assert np.isneginf(lo[[1, 2, 7]]).all()
    assert np.isfinite(lo[220])                       # begin_suppress only at begin
    lo = L.apply_whisper_logit_rules(_row(), PROMPT, DEFAULTS, None, BEGIN, timestamps=False, eos_token_id=EOS)
    assert np.isneginf(lo[[220, EOS]]).all()


def test_timestamps_come_in_pairs_and_never_decrease():
    # after "<|0.00|> text": the next stamp must be >= the last one
    lo = L.apply_whisper_logit_rules(_row(), PROMPT + [TS, 100], DEFAULTS, IDS, BEGIN, timestamps=True, eos_token_id=EOS)
    assert np.isneginf(lo[TS:TS + 1]).all()           # <|0.00|> again is forbidden
    # after "<|0.00|> text <|1.00|>": a segment end -> no plain text next
    lo = L.apply_whisper_logit_rules(_row(), PROMPT + [TS, 100, TS + 50], DEFAULTS, IDS, BEGIN, timestamps=True, eos_token_id=EOS)
    assert np.isneginf(lo[:EOS]).all()
    assert np.isfinite(lo[TS + 50])                   # the pair may repeat the stamp
    # after "<|1.00|><|1.00|>": a segment start -> text must follow
    lo = L.apply_whisper_logit_rules(_row(), PROMPT + [TS, 100, TS + 50, TS + 50], DEFAULTS, IDS, BEGIN, timestamps=True, eos_token_id=EOS)
    assert np.isneginf(lo[TS:]).all()


def test_seek_rules_match_the_vendor():
    b = BEGIN
    # consecutive pair then an unfinished segment: seek to the pair, drop the tail
    seq = PROMPT + [TS, 10, 11, TS + 120, TS + 120, 12, 13, EOS]
    adv, keep = L.whisper_seek(seq, b, TS, EOS)
    assert adv == 120 and seq[:keep] == PROMPT + [TS, 10, 11, TS + 120, TS + 120]
    # single stamp at the very end: no speech after it -> whole window
    seq = PROMPT + [TS, 10, TS + 120, TS + 120, 12, TS + 900, EOS]
    assert L.whisper_seek(seq, b, TS, EOS) == (None, len(seq))
    # no pair at all -> whole window
    seq = PROMPT + [TS, 10, 11, 12, EOS]
    assert L.whisper_seek(seq, b, TS, EOS) == (None, len(seq))
    # two pairs: the LAST pair decides
    seq = PROMPT + [TS, 1, TS + 40, TS + 40, 2, TS + 300, TS + 300, 3]
    adv, keep = L.whisper_seek(seq, b, TS, EOS)
    assert adv == 300 and keep == len(seq) - 1
    # empty / prompt-only sequences are safe
    assert L.whisper_seek(PROMPT, b, TS, EOS) == (None, len(PROMPT))


def test_advance_in_samples_is_measured_not_assumed():
    # 3000 mel frames -> 1500 encoder frames, hop 160: one index = 2 frames = 320 samples
    assert L.whisper_advance_samples(120, 3000, 1500, 160) == 120 * 320
    # a hypothetical 4x stride: one index = 4 mel frames
    assert L.whisper_advance_samples(10, 3000, 750, 160) == 10 * 640
    with pytest.raises(RuntimeError, match="whole multiple"):
        L.whisper_advance_samples(10, 3000, 700, 160)
