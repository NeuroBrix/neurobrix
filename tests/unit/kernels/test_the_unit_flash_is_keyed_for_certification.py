"""Workstream 1: the flash on the matrix unit is keyed for certification (launch_keys.unit_flash_launches)."""
import pytest

from tests.unit.prism._pinned_machine import V100_16GB, profile
from tests.unit.kernels._vendor_file import bind_vendor_file


@pytest.fixture
def volta():
    with bind_vendor_file("7.0", profile(V100_16GB)):
        yield


@pytest.mark.needs_gpu_runtime
def test_a_half_attention_on_the_unit_forms_its_key(volta):
    from nbxtensor import DType as D, tuning
    LK = tuning.launch_keys()
    (kern, key), = LK.unit_flash_launches(32760, 32760, 128, D.float16, D.float16, D.float16)
    assert kern == LK.UNIT_FLASH
    assert key == (LK.bucket_of("M", 32760), LK.bucket_of("N", 32760), 128, False,
                   "fp16", "fp16", "fp16", "fp16", "fp16", "fp32")


@pytest.mark.needs_gpu_runtime
def test_an_attention_the_unit_does_not_take_forms_none(volta):
    from nbxtensor import DType as D, tuning
    LK = tuning.launch_keys()
    assert not LK.unit_flash_takes(512, D.float16, D.float16, D.float16)
    assert LK.unit_flash_launches(4096, 4096, 512, D.float16, D.float16, D.float16) == []
