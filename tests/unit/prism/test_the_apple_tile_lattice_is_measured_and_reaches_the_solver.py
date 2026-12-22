"""apple_m4_pro declares a measured tile-extent lattice, and the solver reads it.

Before this the Apple profile carried no `tiling.extent_lattice`, so
`_tile_extent_lattice()` returned 0 and a tiled spatial extent reached the
conv kernels unaligned - running masked at every scale, ~3x slower (measured
synthetic conv 64->64 3x3 bf16, fixed config: odd 457 -> 20.9 ms, aligned
448 -> 7.9 ms; and 201 -> 4.6 ms, 208 -> 2.08 ms). The unit is 16, measured
on Metal the way volta.yml measured it for the V100 - Metal's 32-wide SIMD
notwithstanding, ÷32 buys nothing per unit area over ÷16.

The value is data in the profile, read through the one door the solver uses.
"""
from __future__ import annotations

import pytest
from neurobrix.core.config.loader import vendor_file  # the device whole: engine file + library half

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)


def test_the_profile_declares_the_measured_unit():
    from neurobrix.triton.prism import load_profile
    from neurobrix.triton.prism.autodetect import get_or_create_default_profile
    prof = load_profile(get_or_create_default_profile())      # the tiling is the engine's half of the vendor file
    if not any(d.architecture == "apple_silicon" for d in prof.devices):
        pytest.skip("this cell reads this machine's profile; not on Apple")
    lattice = prof.tile_extent_lattice
    assert lattice == 16, (
        f"apple_m4_pro.tiling.extent_lattice is {lattice!r}, not the measured "
        f"16 - a change here moves how every tiled upscaler aligns; re-measure "
        f"before editing (the two-band sweep is in the profile comment)")


def test_the_yaml_carries_the_value_off_apple_too():
    """The file is data, checkable on any machine - the CI that is not a Mac
    must still catch a lattice silently dropped from the profile."""
    import pathlib

    p = (pathlib.Path(__file__).resolve().parents[3]
         / "src/neurobrix/config/vendors/apple/apple_m4_pro.yml")
    doc = vendor_file(p)
    assert (doc.get("tiling") or {}).get("extent_lattice") == 16
