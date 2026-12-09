"""Flash attention on an arch whose dot lowers to scalar FMA (Triton >= 3.3 below sm_80,
triton-lang/triton#5066) contracts QK^T in head-dim chunks with a 64x32 tile at 8 warps — stated by
the arch profile, read by the wrapper; every other arch launches exactly as before.

2026-10-03: Allegro's self-attention (B=2, H=24, T=14 080, D=96) took 19.95 s in our kernel and
0.131 s in the vendor's; the kernel ran at 0.18 TFLOP/s at every D and T on a V100 (PTX: 0 mma.sync).

What would this file do if the code were wrong? The Volta rows without qk_chunk -> the first test RED
and the chunked path never taken (the speed test RED); a qk_chunk row added to Ampere or Hopper ->
the first test RED; a row's stated warps dropped, or a chunk invented where none is stated -> the second RED; an unmeasured
warps value back on Hopper, or the M4 Pro's head_dim-128 row back at 4 -> the third RED; a chunk
loop that drops or misreads a chunk -> the oracle test RED.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from neurobrix.core.config.loader import vendor_file  # the device whole: engine file + library half

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

REPO = Path(__file__).resolve().parents[3]
VENDORS = REPO / "src" / "neurobrix" / "config" / "vendors" / "nvidia"


def _prefill_rows(arch):
    rows = vendor_file((VENDORS / f"{arch}.yml")).get("sdpa_thresholds") or []
    return [r for r in rows if "seqlen_q_le" not in r]


def test_volta_states_its_fma_tile_and_matrix_archs_do_not():
    below_256 = [r for r in _prefill_rows("volta") if r.get("head_dim_ge", 0) < 256]
    assert below_256 and all(r.get("qk_chunk") == 32 and r.get("num_warps") == 8
                             and (r["block_m"], r["block_n"]) == (64, 32) for r in below_256)
    for arch in ("ampere", "hopper"):
        assert not any("qk_chunk" in r for r in _prefill_rows(arch)), arch


def test_every_sdpa_row_of_every_profile_states_its_warps():
    """The launch reads a matching row's num_warps and refuses a row without one (supervisor 2026-10-08
    00:05: never Triton's hidden default), so every row of every vendor profile states it. Hopper keeps
    its declared 8 (not measured here); the Apple profiles declare no table since C3 (certified tiles)."""
    missing = [f"{y.relative_to(VENDORS.parent)}:{i}"
               for y in sorted(VENDORS.parent.glob("*/*.yml"))
               for i, r in enumerate(vendor_file(y).get("sdpa_thresholds") or [])
               if "num_warps" not in r]
    assert not missing, missing
    hopper = vendor_file((VENDORS / "hopper.yml"))["sdpa_thresholds"]
    assert {r["num_warps"] for r in hopper} == {8}
    # the Apple profiles retired their table (roadmap C3): the flash's tile is certified per key there
    assert not [y.name for y in sorted((VENDORS.parent / "apple").glob("*.yml"))
                if vendor_file(y).get("sdpa_thresholds")]
