"""The certifier's memory price of a softmax key (`price_key`, read before every key on unified memory) is the softmax
oracle's own - the fp64 arrays it holds for one row window at a time - not the conv geometry the
function fell through to: every Apple softmax certification failed on 'geometry' before its first launch (2026-10-21)."""
from neurobrix.triton.kernels import autotune_certify as C
from nbxtensor.ops.oracles import fp64 as F

Q = "softmax.forward"


def test_a_softmax_key_is_priced():
    p = C.price_key(Q, None, (1310720, 64, False, "fp32", "fp32"))
    e = 1310720 * 64
    assert p is not None and p["peak"] >= p["draws"] + p["device"]
    rows = F.row_windows(1310720, 64, F.ROW_F64_ARRAYS * 8)[0][1]
    assert p["oracle"] == rows * 64 * 8 * (2 + F.ROW_F64_ARRAYS)      # one window: its cast, its arrays, its result


def test_a_small_softmax_is_priced_whole():
    p = C.price_key(Q, None, (128, 64, False, "fp32", "fp32"))
    e = 128 * 64
    assert p["oracle"] == 8 * e + e * 8 * (1 + F.ROW_F64_ARRAYS)


def test_the_largest_apple_softmax_key_fits_the_card_on_windows():
    # (131072, 4096): run whole its fp64 oracle was 17 GB; on byte windows it fits an 18 GB card (2026-10-21)
    p = C.price_key(Q, None, (131072, 4096, False, "fp32", "fp32"))
    assert p["peak"] < 18 * 2**30


def test_the_4096_square_image_s_rms_norm_fits_an_18_gb_mac():
    # Sana 4K's decoder: 361 MiB over the card while the three windows' references were held together (2026-12-22)
    p = C.price_key("rmsnorm.forward", None, (16777216, 128, True, False, "fp32", "fp32", "fp32"))
    assert p["peak"] < 18186 * 2**20, p["peak"] / 2**20
