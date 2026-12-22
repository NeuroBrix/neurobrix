"""A picture is resized by the function its creator calls, named in the container (contract 2.5 `resample`), and turned
upright when its creator does so.

The values below are torchvision 0.29's own for the same picture: `transforms.v2.functional.resize` (integers on 8-bit
pixels), `transforms.functional.resize` (float32, rounded back) and the first one on float32 pixels, all bicubic and
antialiased; each differs from the others and from PIL's bicubic. No card, no model."""
import numpy as np
import pytest
from PIL import Image

from neurobrix import branch_door
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision import visual as brick
from tests.unit.vlm_container import FRONT_ENDS, front_end

PICTURE = (np.arange(3 * 9 * 11) * 25 % 256).astype(np.uint8).reshape(3, 9, 11)
V2 = [[29, 82, 138, 200, 168], [70, 122, 189, 175, 35], [114, 170, 200, 75, 68], [155, 216, 92, 50, 118]]
V1 = [[29, 82, 138, 200, 168], [70, 122, 189, 175, 35], [115, 170, 201, 75, 68], [155, 217, 92, 50, 117]]
PIL = [[29, 82, 138, 200, 168], [70, 122, 189, 175, 35], [114, 170, 200, 75, 68], [155, 216, 93, 50, 118]]
FLOAT = [[29.19, 81.84, 137.78, 200.02, 167.72], [70.02, 122.38, 189.39, 174.99, 34.83],
         [114.56, 170.17, 200.57, 75.27, 67.95], [155.39, 216.59, 92.31, 50.08, 117.25]]
#: each branch behind the door the shared code opens
BRANCHES = pytest.mark.parametrize("branch_side", [
    pytest.param(side, marks=pytest.mark.branch_side(side)) for side in ("pytorch", "triton")], indirect=True)


@BRANCHES
@pytest.mark.parametrize("in_float32,expected", [(False, V2), (True, V1)])
def test_8_bit_pixels_are_resized_as_each_function_does(branch_side, in_float32, expected):
    assert branch_door.side() == branch_side
    out = branch_door.names("vision_resize", "", "bicubic")[0](PICTURE, 4, 5, in_float32=in_float32)
    assert out.dtype == np.uint8 and out.shape == (3, 4, 5) and out[0].tolist() == expected


@BRANCHES
@pytest.mark.parametrize("in_float32", [False, True])
def test_float32_pixels_stay_float32_and_are_not_rounded(branch_side, in_float32):
    out = branch_door.names("vision_resize", "", "bicubic")[0](PICTURE.astype(np.float32), 4, 5, in_float32=in_float32)
    assert out.dtype == np.float32 and np.allclose(out[0], FLOAT, atol=0.006)


@pytest.fixture
def asked(monkeypatch):
    """What the branch's function was asked, one entry a picture; it answers pixels of zero of the type it was given."""
    calls = []

    def bicubic(pixels, height, width, *, in_float32):
        calls.append((pixels.dtype.name, pixels.shape, (height, width), in_float32))
        kept = pixels.dtype if not in_float32 or pixels.dtype == np.uint8 else np.float32
        return np.zeros((3, height, width), kept)
    monkeypatch.setattr(branch_door, "names", lambda brick, sub, name: {("vision_resize", "", "bicubic"): (bicubic,)}[brick, sub, name])
    return calls


def _picture(root, height, width):
    path = root / "picture.png"
    Image.fromarray(np.full((height, width, 3), 200, np.uint8)).save(path)
    return str(path)


@pytest.mark.parametrize("word,in_float32", [("torchvision_v2_bicubic", False), ("torchvision_v1_bicubic", True)])
@pytest.mark.parametrize("creator,size", [("glm", (308, 392)), ("gemma", (672, 912)), ("janus", (288, 384))])
def test_the_word_of_the_container_picks_the_function(creator, size, word, in_float32, tmp_path, asked):
    front_end(tmp_path, creator, resample=word)
    brick.read_visual(tmp_path, "image", _picture(tmp_path, 300, 400))
    ((dtype, shape, asked_for, flag),) = asked
    assert (dtype, shape, flag) == ("uint8", (3, 300, 400), in_float32)
    assert asked_for == size


def test_a_picture_of_the_right_size_is_not_resized(tmp_path, asked):
    front_end(tmp_path, "glm", resample="torchvision_v2_bicubic")
    seen = brick.read_visual(tmp_path, "image", _picture(tmp_path, 336, 448))
    assert not asked and seen.count == 192


def _first(word):
    return {**FRONT_ENDS["qwen3_omni"]["pre_resize"], "resample": word}


@pytest.mark.parametrize("word,after", [("torchvision_v1_bicubic", "float32"), ("torchvision_v2_bicubic", "uint8"), (3, "uint8")])
def test_a_second_resize_reads_what_the_first_one_leaves(word, after, tmp_path, asked):
    """The creators who resize a video with the first function go on in float32: the second resize rounds nothing."""
    front_end(tmp_path, "qwen3_omni", pre_resize=_first(word), resample="torchvision_v2_bicubic")
    brick.read_visual(tmp_path, "image", _picture(tmp_path, 300, 400))
    assert [call[0] for call in asked] == ["uint8", after][-len(asked):] and len(asked) == (1 if word == 3 else 2)
    assert asked[-1][1] == (3, 308, 392) and asked[-1][3] is False


def test_a_second_resize_by_pil_goes_back_to_8_bits(tmp_path, asked, monkeypatch):
    """The creator who resizes a video by torchvision, then hands its frames to PIL: PIL reads 8-bit pixels."""
    seen, was = [], Image.Image.resize
    monkeypatch.setattr(Image.Image, "resize", lambda img, size, how: seen.append((img.mode, size, how)) or was(img, size, how))
    front_end(tmp_path, "ming", pre_resize=_first("torchvision_v1_bicubic"), resample=3, max_pixels=90000)
    path = _picture(tmp_path, 300, 400)
    seen.clear()
    brick.read_visual(tmp_path, "image", path)
    (first,), ((mode, (width, height), how),) = asked, seen
    assert first[0] == "uint8" and (mode, how) == ("RGB", 3) and not width % 28 and not height % 28


def test_float32_pixels_reach_the_values_unrounded(tmp_path, monkeypatch):
    monkeypatch.setattr(branch_door, "names", lambda *_a: (
        lambda pixels, height, width, *, in_float32: np.full((3, height, width), 100.5 if pixels.dtype == np.float32 else 100,
                                                             pixels.dtype),))
    front_end(tmp_path, "qwen3_omni", pre_resize=_first("torchvision_v1_bicubic"), resample="torchvision_v2_bicubic")
    (one,) = brick.read_visual(tmp_path, "image", _picture(tmp_path, 300, 400)).passes
    assert np.allclose(one.pixels, (100.5 / 255 - 0.5) / 0.5, atol=1e-6)


@pytest.mark.parametrize("word", ["bicubic", 9, "torchvision_v3_bicubic", None])
@pytest.mark.parametrize("place", ["root", "pre_resize"])
def test_an_unknown_function_is_refused_by_name(word, place, tmp_path):
    front_end(tmp_path, "qwen3_omni", **({"resample": word} if place == "root" else {"pre_resize": _first(word)}))
    with pytest.raises(ContractRefusal, match="'resample'"):
        brick.read_visual(tmp_path, "image", _picture(tmp_path, 300, 400))


# -- a photo a camera wrote on its side ------------------------------------------------------------------------------

def _on_its_side(root):
    """A picture of 280 x 560 whose left half is red, with the mark that says: turn it by a quarter to read it."""
    pixels = np.zeros((280, 560, 3), np.uint8)
    pixels[:, :280, 0] = 255
    path, exif = root / "photo.png", Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(pixels).save(path, exif=exif)
    return str(path)


@pytest.mark.parametrize("creator", ["glm", "gemma", "gemma_12b", "janus", "devstral", "qwen3_omni", "minicpm"])
@pytest.mark.parametrize("upright", [True, False])
def test_a_photo_is_turned_upright_when_its_creator_turns_it(creator, upright, tmp_path, monkeypatch):
    seen = []
    kind = FRONT_ENDS[creator]["type"]
    monkeypatch.setitem(brick._PREPARED, kind, lambda sense, frames, seconds, facts: seen.append(np.asarray(frames[0])))
    front_end(tmp_path, creator, exif_transpose=upright)
    brick.read_visual(tmp_path, "image", _on_its_side(tmp_path))
    assert seen[0].shape == ((560, 280, 3) if upright else (280, 560, 3))
    red = seen[0][..., 0] == 255
    assert (red[:280].all() and not red[280:].any()) if upright else (red[:, :280].all() and not red[:, 280:].any())


@pytest.mark.parametrize("value", [..., None, 1, "true"])
def test_a_creator_who_does_not_say_is_refused_by_name(value, tmp_path):
    front_end(tmp_path, "glm", exif_transpose=value)
    with pytest.raises(ContractRefusal, match="exif_transpose"):
        brick.read_visual(tmp_path, "image", _on_its_side(tmp_path))
