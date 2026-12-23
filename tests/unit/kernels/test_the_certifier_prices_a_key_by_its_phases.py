"""The certifier prices a key by what it will allocate, phase by phase, and the price is checked
against measured peaks - never a constant per element.

Measured 2026-09-28 on the Mac (Apple M4 Pro, unified memory, engine d1996830 / 3af26e8d, one key per
process, `--out` scratch, `/usr/bin/time -l` peak memory footprint in MiB; the runs, their logs and
the malloc/phase traces are under nbx-atelier/campagnes/2026_09_22_apple/results/certifier_price):
the old price (10 bytes per element of every operand, `_unified_bytes_per_element`) was 12 % under a
small depthwise key and 40 % over a large one, refused a depthwise key whose neighbour certified,
and 2x over on a 1x1 convolution whose bulk is its output. `price_key` computes the phases the
trace showed: the host draws, the device copies, the fp64 oracle whole or windowed, the readback.

What this file does if the code is wrong: (1) the table test fails on any point outside
[0.85, 1.65] x measured - with the conv windows shrunk to 1x1 (the injection recorded below) the
depthwise points predict 0.48 x, 0.66 x and 0.82 x their measured peaks: red, seen;
(2) the refusal test fails if a key priced over the budget is drawn or is refused without its
phases and the budget in the message.

Points: (kernel, key, measured peak MiB). The floor is the process before the key: 457 MiB,
the peak of a 0-element key on this machine (p_baddbmm_0).

RE-MEASURED 2026-10-09 00:38-01:34 (supervisor 00:38), same method and census files, on ec8a54bc and,
for the 3x3 convs and p_matmul_0 (refused or witness-drifted there), on 111699f6, the fix that lets a
KRSC conv weight be certified: `results/certifier_price/remeasure_2026_10_09/{,round2/}summary.log`.
The 2026-09-28 table had gone stale with 0fee9a2d (a key held at the kernel's width): the matmul
peaks fell 1139 -> 640 and 2414 -> 1734 MiB, and the 3x3/1x1 per-element ratio 1.63 -> 1.35, so the
ratio test now reads the measured ratio instead of a constant 1.5.
"""
from __future__ import annotations

import pytest

from neurobrix.triton.kernels import autotune_certify as AC
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops import autotune_cache as atc

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

FLOOR_MIB = 457
MM = "matmul"
ADDMM = "matmul.addmm"
BADD = "baddbmm"
CONV = "conv2d.forward"
DW = "depthwise_conv2d"
MEASURED = [
    (DW, (4096, 256, 320, 256, 320, 3, 3, 1, 1, 1, 1, False, 'bf16', 'bf16', 'bf16'), 6193),
    (DW, (4096, 384, 512, 384, 512, 3, 3, 1, 1, 1, 1, False, 'bf16', 'bf16', 'bf16'), 8886),
    (DW, (3072, 64, 80, 64, 80, 5, 5, 1, 1, 2, 2, False, 'bf16', 'bf16', 'bf16'), 964),
    (DW, (3072, 192, 256, 192, 256, 5, 5, 1, 1, 2, 2, False, 'bf16', 'bf16', 'bf16'), 2800),
    (CONV, (1, 256, 770, 2048, 256, 770, 2048, 3, 3, 1, 1, 1, 1, 1, 1, 1, False, 'bf16', 'bf16', 'bf16'), 2806),
    (CONV, (1, 32, 64, 80, 1024, 64, 80, 3, 3, 1, 1, 1, 1, 1, 1, 1, False, 'bf16', 'bf16', 'bf16'), 565),
    (CONV, (1, 128, 1027, 2562, 3, 1025, 2560, 3, 3, 1, 1, 0, 0, 1, 1, 1, False, 'bf16', 'bf16', 'bf16'), 2240),
    (CONV, (1, 512, 512, 512, 4096, 512, 512, 1, 1, 1, 1, 0, 0, 1, 1, 1, False, 'bf16', 'bf16', 'bf16'), 3057),
    (ADDMM, (608, 2240, 2240, False, False, 'bf16', 'bf16', 'bf16', 'bf16'), 548),
    (ADDMM, (10240, 2240, 2240, False, False, 'fp32', 'fp32', 'bf16', 'fp32'), 759),
    (ADDMM, (32768, 2240, 2240, False, False, 'fp32', 'fp32', 'bf16', 'fp32'), 1336),
    (BADD, (5120, 320, 112, False, False, False, 'fp32', 'fp32', 'fp32', 'fp32'), 565),
    (BADD, (33, 32, 262144, False, False, False, 'fp32', 'fp32', 'fp32', 'fp32'), 960),
    (MM, (512, 1024, 2304, False, False, 'bf16', 'bf16', 'bf16'), 491),
    (MM, (16384, 1024, 2048, False, False, 'bf16', 'bf16', 'bf16'), 640),
    (MM, (262144, 512, 1024, False, False, 'bf16', 'bf16', 'bf16'), 1734),
]


@pytest.fixture(scope="module")
def tuners():
    return {q: t for q, t in atc._autotuners()}


def _check(tuners, lo=0.85, hi=1.65):
    off = []
    for qual, key, measured in MEASURED:
        pr = AC.price_key(qual, tuners[qual], key)
        assert pr is not None, qual
        ratio = (FLOOR_MIB + pr["peak"] / 2 ** 20) / measured
        if not lo <= ratio <= hi:
            off.append(f"{qual} {key[:4]}: predicted {FLOOR_MIB + pr['peak'] / 2**20:.0f} MiB "
                       f"vs measured {measured} ({ratio:.2f}x)")
    return off


def test_the_price_is_within_the_measured_peaks(tuners, as_the_m4_pro, monkeypatch):
    # the points were measured on the M4 Pro: priced under ITS profile (its ladder, no matrix unit), not under the one
    # where the cell runs (on a V100 the volta ladder and unit refused its keys as census defects - red on the rack
    # until 2026-10-29). Two of the points are products of 608 and 10 240 rows, tops of the `default` ladder they were
    # measured under and of no class of `gemm_rows`: what they check is the price of that many rows, so the ladder of
    # that day is bound
    monkeypatch.delitem(as_the_m4_pro["autotune"]["buckets"], "gemm_rows")
    off = _check(tuners)
    assert not off, "the price left the measured band on:\n  " + "\n  ".join(off)


def test_the_price_is_the_phases_not_a_constant(tuners):
    """Two keys of the same kernel and dtype with different operand balance price differently per
    element (the 1x1 conv whose bulk is its output vs the 3x3 whose bulk is its input), and the
    windowed conv oracle is what makes the large depthwise key expensive."""
    conv_in = AC.price_key(CONV, tuners[CONV], MEASURED[4][1])
    conv_out = AC.price_key(CONV, tuners[CONV], MEASURED[7][1])
    e_in = 2 * 256 * 770 * 2048; e_out = 512 * 512 * 512 + 4096 * 512 * 512
    priced = (conv_in["peak"] / e_in) / (conv_out["peak"] / e_out)
    measured = ((MEASURED[4][2] - FLOOR_MIB) / e_in) / ((MEASURED[7][2] - FLOOR_MIB) / e_out)
    assert priced > 1.2, f"the two balances price alike per element ({priced:.2f}x): a constant"
    assert abs(priced / measured - 1) < 0.15, f"priced {priced:.2f}x per element vs measured {measured:.2f}x"
    dw = AC.price_key(DW, tuners[DW], MEASURED[0][1])
    assert dw["oracle"] > dw["draws"], "the windowed conv oracle is the depthwise key's cost, not its draws"


def test_a_key_priced_over_the_budget_is_refused_by_name_before_any_draw(tuners, monkeypatch):
    class _NoDraw:
        def __getattr__(self, name):
            raise AssertionError(f"a value was drawn ({name}) for a key refused by its price")
    key = MEASURED[1][1]                                       # 8 886 MiB measured
    with pytest.raises(H.KeyTooLargeForClass) as e:
        AC.synthesize(DW, tuners[DW], key, _NoDraw(), budget_bytes=8000 * 2 ** 20, floor_bytes=FLOOR_MIB * 2 ** 20)
    msg = str(e.value)
    for word in ("oracle", "draws", "budget", "8000"):
        assert word in msg, f"the refusal does not name {word!r}: {msg}"
    # and the same key under a budget it fits passes the door to the library's synthesis (stopped there: drawing it
    # would hold its 8 886 MiB here)
    reached = []
    monkeypatch.setattr(AC.H, "synthesize", lambda qual, tuner, k, rng, **kw: reached.append(k) or ("call", None, "out"))
    made = AC.synthesize(DW, tuners[DW], key, _NoDraw(), budget_bytes=16000 * 2 ** 20, floor_bytes=FLOOR_MIB * 2 ** 20)
    assert made is not None and reached == [key]
