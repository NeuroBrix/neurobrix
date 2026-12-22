"""A census key whose tensors cannot FIT the memory class is not a certification failure: it
is a census defect arriving late. Wan2.1-T2V's video VAE projects 81 frames of 722x1282x96 to
RGB, and its input alone is 26.8 GiB - the 16 GB census recorded it because the shadow planned
the op at its graph shape, while a real 16 GB run never forms that key because Prism tiles the
decode long before it. Reported beside genuine failures it buries both: the run says
"failed: 1" and nobody learns that the one is impossible by arithmetic.

Whether a model forms the key is READ in the census table, never presumed: the line said "a run of this class never
forms this key" of the 16 777 216 x 128 RMS norm Sana 4K forms on an 18 GB Mac (2026-12-22), and its missing
certificate went unseen.

What this test would do if the code were wrong: a malloc failure asking LESS than the card
holds - the ordinary out-of-memory of a key that is merely tight - would be swallowed as
"too large for this class" and never counted as a failure; the second case pins that it is
not. A poisoned-context failure must still stop the run, which the third case pins.

Shapes: 28 789 986 816 bytes against a 16 151 MB card are the real figures the certifier
printed; 8 GiB against the same card is the contrasting case, an allocation that could have
succeeded on an emptier card and is therefore a real failure.
"""
from __future__ import annotations

from neurobrix.kernels import census_table as T
from neurobrix.triton.kernels.autotune_certify import after_key_failure, models_forming, oversize_for_class

REAL = ("GPU malloc failed (error 2) for 28789986816 bytes [device cuda:0 live_tracked=0MB "
        "pool_cached=0MB (0 blocks) driver_free=15842MB / driver_total=16151MB]")
TIGHT = ("GPU malloc failed (error 2) for 8589934592 bytes [device cuda:0 live_tracked=9000MB "
         "pool_cached=0MB (0 blocks) driver_free=5842MB / driver_total=16151MB]")
POISONED = "GPU malloc failed (error 700) for 256 bytes [device cuda:0]"


def test_a_key_that_cannot_fit_the_card_is_named_with_its_arithmetic():
    got = oversize_for_class(RuntimeError(REAL))
    assert got is not None
    asked, card = got
    assert asked == 28789986816 and card == 16151 * 1024 * 1024


def test_a_merely_tight_allocation_is_not_called_too_large():
    assert oversize_for_class(RuntimeError(TIGHT)) is None


def test_the_run_counts_them_apart_and_keeps_going(capsys):
    said = []
    summary = {}
    assert after_key_failure(RuntimeError(REAL), summary, "conv::wan", said.append) is False
    assert summary.get("oversize") == 1 and "failed" not in summary, summary
    assert "TOO LARGE FOR THIS CLASS" in said[0] and "26.8" in said[0], said

    summary2 = {}
    assert after_key_failure(RuntimeError(TIGHT), summary2, "conv::tight", said.append) is False
    assert summary2["failed"] == 1 and "oversize" not in summary2, summary2


def test_a_poisoned_context_still_stops_the_run():
    summary = {}
    assert after_key_failure(RuntimeError(POISONED), summary, "mm::x", lambda _m: None) is True
    assert summary["failed"] == 1 and summary["aborted"]["key"] == "mm::x"


def _said(formed_by):
    said, summary = [], {}
    assert after_key_failure(RuntimeError(REAL), summary, "k", said.append, formed_by) is False
    return said[0], summary


def test_the_models_that_form_the_key_are_named_and_the_key_stays_owed():
    line, summary = _said(["Sana_1600M_4Kpx_BF16"])
    assert "Sana_1600M_4Kpx_BF16 form it" in line and "WITHOUT a certified setting" in line, line
    assert summary["owed_oversize"] == [{"key": "k", "models": ["Sana_1600M_4Kpx_BF16"]}]


def test_a_key_no_model_forms_is_owed_nothing_and_a_missing_table_is_said():
    line, summary = _said([])
    assert "No model of this class's census table forms it" in line and "owed_oversize" not in summary, line
    line, summary = _said(None)
    assert "no census table" in line and "owed_oversize" not in summary, line


def test_the_models_are_read_in_the_class_s_own_table():
    key = "(16777216, 128, True, False, 'fp32', 'fp32', 'fp32')"
    assert models_forming("rmsnorm.forward", key, "apple", "apple_m4_pro", 18) == ["Sana_1600M_4Kpx_BF16"]
    assert models_forming("rmsnorm.forward", "(3, 5)", "apple", "apple_m4_pro", 18) == []
    assert not T.table_path("apple", "apple_m4_pro", 999).exists()
    assert models_forming("rmsnorm.forward", key, "apple", "apple_m4_pro", 999) is None
