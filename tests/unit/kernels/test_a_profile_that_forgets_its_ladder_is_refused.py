"""A bound hardware profile that declares no autotune ladder is REFUSED, not keyed exact.

Answering "step 1" for a profile that simply forgot the key is a silent degradation dressed
as a default. It produced no error and no log line, and it is how the bucket ladder came to
exist on `nvidia/volta.yml` alone while all twenty-six other vendor profiles carried none -
found on 2026-09-22 by the schema gate, never by a run. Every one of those profiles would
have keyed EXACTLY: a key explosion, silently, on every architecture but Volta.

The distinction the door draws, and why it is not simply "always refuse":

* **bound but ladderless** - a real profile matched and it lacks the key. That is a defect in
  the profile and it is refused by name.
* **unbound** (`{}`) - no target matched at all: the census behind `CUDA_VISIBLE_DEVICES=`
  before `install()` binds it, or a machine with no profile. That is a different condition,
  answered by binding the shadow to its profile, and keying exact there is unchanged. A
  refusal here would break the census's own door.

Shapes: 240 is a bucket top on the reference ladder and 226 a raw extent under it - the exact
pair from the census incident where a shadow that did not know its profile recorded 226 where
the launcher keys 240. `step: 1` is written as a real one-row ladder to prove that "exact" is
legitimate when DECLARED, and only refused when absent.
"""
from __future__ import annotations

import pytest

from nbxtensor.ops.autotune_bucket import bucket_of, ladder_for
from neurobrix.core.config.loader import vendor_file  # the device whole: engine file + library half
from tests.unit.accelerator_vendor_files import accelerator_vendor_files  # the cpu/ files hold only the CPU path's keys

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

_LADDER = {"autotune": {"buckets": {"default": [{"up_to": 64, "step": 1},
                                                {"up_to": 256, "step": 16}]}}}
_EXACT = {"autotune": {"buckets": {"default": [{"up_to": None, "step": 1}]}}}


def test_a_bound_profile_with_no_ladder_is_refused_by_name():
    with pytest.raises(RuntimeError) as e:
        ladder_for("M", {"architecture": "ampere"})
    msg = str(e.value)
    assert "ZERO FALLBACK" in msg
    assert "ampere" in msg, msg            # it names WHICH profile, not just that one failed
    assert "autotune.buckets" in msg       # and the key to add
    assert "'M'" in msg                    # and the dimension that had no bucket


def test_the_refusal_does_not_depend_on_the_profile_carrying_a_name():
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        ladder_for("N", {"block_sizes": {"gemm": 64}})


@pytest.mark.parametrize("value, top", [(226, 240), (64, 64), (65, 80), (1, 1)])
def test_a_declared_ladder_still_buckets(value, top):
    assert bucket_of("M", value, _LADDER) == top


def test_an_unbound_profile_still_keys_exact_because_that_is_a_different_condition():
    # The census door: no driver answers, so no profile matched. Refusing here would refuse
    # the census itself.
    assert ladder_for("M", {}) == ((None, 1),)
    assert bucket_of("M", 226, {}) == 226


def test_exact_is_legitimate_when_it_is_WRITTEN_DOWN():
    # A one-row step-1 ladder is a decision. Its absence is not.
    assert bucket_of("M", 226, _EXACT) == 226
    assert ladder_for("M", _EXACT) == [(None, 1)]


def test_every_shipped_profile_answers_without_refusing():
    """The door's own reachability check: after 2026-09-22 no shipped profile can hit it. The device's ladder is the
    library's half of the device (nbxtensor/backend/devices/<vendor>/<name>.yml): since nbxtensor 0.1.17 the
    documentation-sourced profiles (ada, turing, blackwell, blackwell_consumer, pascal, maxwell) carry one too, cited
    from the vendor's tile documentation, so every shipped profile, as the engine reads it whole, answers."""
    import math
    profiles = accelerator_vendor_files()
    assert profiles, "no vendor profiles found - the check would be vacuous"
    rounded = 0
    for p in profiles:
        profile = vendor_file(p) or {}
        for dim in ("M", "N", "K", "W"):
            ladder = ladder_for(dim, profile)
            # the bucket the profile's own ladder gives 226: the step of the first rung that reaches it, rounded up; a
            # rung that cuts its octaves (`per_octave: n`) steps by 1/n of the octave from the rung below that holds 226
            rung = next(i for i, (upper, _) in enumerate(ladder) if upper is None or 226 <= upper)
            step = ladder[rung][1]
            if not isinstance(step, int):
                octave = next(o for o in (ladder[rung - 1][0] * 2 ** j for j in range(9)) if o < 226 <= 2 * o)
                step = octave // step.n
            expected = math.ceil(226 / step) * step
            assert bucket_of(dim, 226, profile) == expected, f"{p} {dim}: ladder {ladder}"
            rounded += expected != 226
    # a bucket_of that returned its size would pass every exact rung: at least one shipped rung must round 226
    assert rounded, "no shipped ladder rounds 226: the check cannot tell bucketing from identity"
