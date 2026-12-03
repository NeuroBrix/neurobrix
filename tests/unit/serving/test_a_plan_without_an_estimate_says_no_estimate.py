"""A slow plan without an estimate says "no estimate", and its estimate is absent (null) on the wire.

The engine used to word its consent message "(estimated: unknown)" and send the string "unknown" as the estimate, so a
client had to recognise a placeholder string to know there was none. What would this file do if the code were wrong?
A placeholder written by the producer -> the assessment case fails; written by the message, the 409 body or the daemon
record (the round trip through it included) -> the matching case fails.
"""
import json

from neurobrix.core.slow_consent import SlowPlanConsentRequired, SlowPlanSummary, build_slow_consent_message

NO_ESTIMATE = SlowPlanSummary(strategy="cpu_offload", strategy_label="CPU offload", estimate_s=None,
                              estimate_rate=None, estimate_display=None)


def test_the_message_says_no_estimate():
    for for_http in (False, True):
        said = build_slow_consent_message("m", "CPU offload", None, for_http=for_http)
        assert "(no estimate)" in said and "unknown" not in said and "None" not in said


def test_the_409_body_and_the_daemon_record_carry_null():
    error = SlowPlanConsentRequired("m", NO_ESTIMATE)
    body, record = error.payload(), error.to_record()
    assert body["estimate_display"] is None and record["estimate_display"] is None
    assert '"estimate_display": null' in json.dumps(body)
    again = SlowPlanConsentRequired.from_record(json.loads(json.dumps(record)))
    assert again.payload()["estimate_display"] is None and "(no estimate)" in str(again)


def test_an_estimate_is_still_said():
    said = build_slow_consent_message("m", "CPU offload", "~2m", for_http=False)
    assert "(estimated: ~2m)" in said
