"""Roadmap C3: the tl.dot flash on an arch whose profile MEASURED it at every head dim (`flash.any_head_dim_correct`)
takes a head dim that is not a power of two like a power of two — on the device's scores budget — instead of routing it
on `sdpa.non_pow2_head_scores_bytes` to the math attention, which writes the scores (Allegro's 96: 28 min of its
transformer on Apple); and its tile is certified per key where the profile declares no hand table (`sdpa_thresholds`).
What this test would do if the code were wrong: a measured arch routing 96 to math, an unmeasured one (every NVIDIA
profile) routing it to the flash, a key where the hand table chooses the tile or none where it is certified -> red."""
import pytest
from neurobrix.core.config.loader import vendor_file  # the device whole: engine file + library half

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)


@pytest.fixture
def prof():
    from nbxtensor import tuning
    with tuning.bind_hardware_file({"_test": True}, exact=False) as state:
        yield state


def _route(D, Tq=4096, Tk=4096):
    from nbxtensor import tuning
    # an arch with no scores budget (every Apple and Ampere+ profile: memory.sdpa_math_max_scores_bytes 0)
    return tuning.sdpa_route(2, 24, Tq, Tk, D, D, 0, 128, 64)[0]


def test_an_unmeasured_arch_keeps_a_non_pow2_head_on_the_math_route(prof):
    assert _route(96) == "chunked"       # 2 x 24 x 4096 x 4096 x 4 = 3.2 GB over 2 GiB: chunked, never flash
    assert _route(96, 1024, 1024) == "math"
    assert _route(64) == "flash"


def test_a_measured_arch_takes_the_flash_at_every_head_dim():
    from nbxtensor import tuning
    with tuning.bind_hardware_file({"flash": {"any_head_dim_correct": True}}, exact=False):
        assert _route(96) == "flash" and _route(96, 1024, 1024) == "flash" and _route(72, 77, 77) == "flash"
        assert _route(64) == "flash"


def test_the_measurement_must_be_stated_true():
    from nbxtensor import tuning
    with tuning.bind_hardware_file({"flash": {"any_head_dim_correct": "yes"}}, exact=False):
        assert _route(96, 1024, 1024) == "math"


def test_the_flash_is_keyed_where_no_hand_table_chooses_its_tile():
    from nbxtensor import tuning
    LK = tuning.launch_keys()
    from nbxtensor import DType as D
    with tuning.bind_hardware_file({"autotune": {"buckets": {"default": [{"up_to": 100000, "step": 64}]}}}, exact=False):
        (kern, key), = LK.flash_launches(4680, 4680, 96, D.bfloat16, D.bfloat16, D.bfloat16)
        assert kern == LK.FLASH
        assert key == (LK.bucket_of("M", 4680), LK.bucket_of("N", 4680), 96,
                       "bf16", "bf16", "bf16", "bf16", "bf16", "fp32", "fp32")
        (_k, masked), = LK.flash_launches(77, 300, 64, D.float16, D.float16, D.float16, D.float32)
        assert masked[3:] == ("fp16", "fp16", "fp16", "fp32", "fp16", "fp32", "fp32")


def test_a_hand_table_keeps_its_tiles_unkeyed():
    from nbxtensor import tuning
    LK = tuning.launch_keys()
    from nbxtensor import DType as D
    with tuning.bind_hardware_file({"sdpa_thresholds": [{"head_dim_lt": 128, "block_m": 64, "block_n": 64, "num_warps": 4}]}, exact=False):
        assert LK.flash_launches(4096, 4096, 64, D.float16, D.float16, D.float16) == []


def test_every_apple_profile_retired_its_hand_table():
    from pathlib import Path
    apple = Path(__file__).resolve().parents[3] / "src/neurobrix/config/vendors/apple"
    assert not [y.name for y in sorted(apple.glob("*.yml")) if vendor_file(y).get("sdpa_thresholds")]
