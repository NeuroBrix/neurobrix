"""The m8n8k4 convolution reads a filter as one contiguous (C, R, S) run, so a profile that declares the matrix
unit AND relays 3x3 weights channels-innermost (conv.weight_layout: KRSC) is refused by name."""
from pathlib import Path

import pytest

from nbxtensor import tuning
from neurobrix.core.config.loader import vendor_file  # the device whole: engine file + library half

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

VOLTA = Path(__file__).resolve().parents[3] / "src/neurobrix/config/vendors/nvidia/volta.yml"


def _bound(layout):
    prof = vendor_file(VOLTA)
    assert prof.get("matrix_unit"), "volta.yml declares the matrix unit this cell speaks of"
    prof["conv"] = {"weight_layout": layout}
    return tuning.bind_hardware_file(prof, exact=False)


def test_the_unit_with_kcrs_weights_is_served():
    with _bound("KCRS"):
        assert tuning.matrix_unit().get("mm")


def test_the_unit_with_krsc_weights_is_refused_by_name():
    with _bound("KRSC"):
        with pytest.raises(ValueError, match="conv.weight_layout 'KRSC'.*reads KCRS weights only"):
            tuning.matrix_unit()
