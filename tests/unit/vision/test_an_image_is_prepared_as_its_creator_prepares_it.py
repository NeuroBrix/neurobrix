"""The picture a model answers about is prepared as its creator prepares it (core/module/vision/visual.py).

The sizes, grids and counts below are those each creator's own processor gives for the same pictures (transformers
`Glm4vImageProcessor`, `Qwen2VLImageProcessor`, `Gemma4ImageProcessor`, the creators' files of Janus-Pro,
MiniCPM-o 4.5, Ming-Lite-Omni 1.5 and gemma-4-12B, `mistral_common`'s `ImageEncoder`). The function each resizes
with is held in `test_a_picture_is_resized_by_its_creators_own_function.py`. The pixels are held to the
creators' own layout, written here one patch at a time. No card, no model."""
import json

import numpy as np
import pytest
from PIL import Image

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision import visual as brick
from neurobrix.core.module.vision.visual_facts import image_places
from tests.unit.vlm_container import FRONT_ENDS, block_of, front_end, graph_of

SIZES = [(480, 640), (97, 61), (1080, 1920), (33, 900)]


def _picture(root, height, width, mode="RGB"):
    rng = np.random.default_rng(height * width)
    small = rng.integers(0, 256, (max(2, height // 9), max(2, width // 9), len(mode)), dtype=np.uint8)
    path = root / "picture.png"
    Image.fromarray(small, mode).resize((width, height), Image.BILINEAR).save(path)
    return str(path)


def _read(root, creator, height, width, **settings):
    front_end(root, creator, **settings)
    return brick.read_visual(root, "image", _picture(root, height, width))


GRIDS = {"glm": [(34, 46), (8, 6), (78, 138), (2, 64)], "qwen3_vl": [(30, 40), (22, 14), (68, 120), (4, 84)],
         "qwen3_omni": [(30, 40), (6, 4), (68, 120), (2, 56)], "ming": [(34, 46), (26, 18), (48, 84), (4, 114)]}


@pytest.mark.parametrize("creator,size,grid", [(c, s, g) for c, grids in GRIDS.items() for s, g in zip(SIZES, grids)])
def test_a_grid_of_patches_has_the_creators_size(creator, size, grid, tmp_path):
    seen = _read(tmp_path, creator, *size)
    (one,), (group,) = seen.passes, seen.groups
    h, w = grid
    assert one.places.tolist() == [[1, h, w]] and one.places.dtype == np.int64 and one.mask is None
    assert group.runs == (h * w // 4,) and group.cells == (1, h // 2, w // 2) and seen.count == h * w // 4


def _prepared(path, height, width, creator, first=None):
    """The picture resized by PIL (to `first` before, by a creator who resizes twice), in [3, H, W] float32."""
    img = Image.open(path)
    for h, w in ([first] if first else []) + [(height, width)]:
        img = img.resize((w, h), Image.BICUBIC)
    facts = FRONT_ENDS[creator]
    a = (np.asarray(img).astype(np.float64) * (1 / 255)).astype(np.float32)
    if facts["do_normalize"]:
        a = (a - np.float32(facts["image_mean"])) / np.float32(facts["image_std"])
    return a.transpose(2, 0, 1)


@pytest.mark.parametrize("creator,patch,grid,first", [("glm", 14, (34, 46), None), ("qwen3_vl", 16, (30, 40), None),
                                                      ("qwen3_omni", 16, (30, 40), (476, 644)), ("ming", 14, (34, 46), (476, 644))])
def test_the_patches_of_a_grid_are_laid_square_by_square(creator, patch, grid, first, tmp_path):
    """Four patches of a merged square follow one another; a patch holds its three planes, each repeated in time."""
    ((rows, _, _),), (h, w) = _read(tmp_path, creator, 480, 640).passes, grid
    whole, row = _prepared(tmp_path / "picture.png", h * patch, w * patch, creator, first), 0
    assert rows.dtype == np.float32 and rows.shape == (h * w, 6 * patch * patch)
    for y, x in ((a + b, c + d) for a in range(0, h, 2) for c in range(0, w, 2) for b in (0, 1) for d in (0, 1)):
        one = whole[:, y * patch:(y + 1) * patch, x * patch:(x + 1) * patch]
        assert (rows[row] == np.repeat(one[:, None], 2, 1).ravel()).all()
        row += 1


POOLED = {"gemma": [(42, 57, 266), (63, 39, 273), (36, 66, 264), (9, 261, 261)],
          "gemma_12b": [(14, 19, 266), (21, 13, 273), (12, 22, 264), (3, 87, 261)]}


@pytest.mark.parametrize("creator,size,shape", [(c, s, g) for c, grids in POOLED.items() for s, g in zip(SIZES, grids)])
def test_patches_at_stated_positions_have_the_creators_size_and_values(creator, size, shape, tmp_path):
    """Values last in a patch, (column, row) of each beside it; one creator merges the patches of a pooled square."""
    seen, (h, w, count) = _read(tmp_path, creator, *size), shape
    ((rows, places, _),), patch = seen.passes, 16 if creator == "gemma" else 48
    whole = _prepared(tmp_path / "picture.png", h * patch, w * patch, creator)
    assert places.tolist() == [[[x, y] for y in range(h) for x in range(w)]]
    assert seen.groups == (brick.VisualGroup((count,)),) and seen.count == count
    for at in (0, w + 1, h * w - 1):
        x, y = places[0, at]
        assert (rows[0, at] == whole[:, y * patch:(y + 1) * patch, x * patch:(x + 1) * patch].transpose(1, 2, 0).ravel()).all()


@pytest.mark.parametrize("size,shape", list(zip(SIZES, [(504, 644), (112, 84), (868, 1540), (56, 924)])))
def test_a_picture_under_its_longest_edge_takes_a_run_of_places_a_row(size, shape, tmp_path):
    cv2 = pytest.importorskip("cv2")
    seen, (h, w) = _read(tmp_path, "devstral", *size), shape
    ((pixels, places, mask),) = seen.passes
    assert places.tolist() == [[h, w]] and mask is None and seen.groups[0].runs == (w // 28,) * (h // 28)
    raw = cv2.resize(np.asarray(Image.open(tmp_path / "picture.png"), np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    a = (raw.astype(np.float64) * (1 / 255)).astype(np.float32)
    a = (a - np.float32(FRONT_ENDS["devstral"]["image_mean"])) / np.float32(FRONT_ENDS["devstral"]["image_std"])
    assert (pixels == a.transpose(2, 0, 1)[None]).all()


@pytest.mark.parametrize("word,width", [("nearest_even", 1540), ("floor", 1540)])
def test_the_longest_edge_is_rounded_as_the_container_says(word, width, tmp_path):
    """2219 x 3388 is brought to 1008.6 x 1540: 1008 is 36 squares of 28, 1009 asks for a 37th."""
    seen = _read(tmp_path, "devstral", 2219, 3388, longest_edge_rounding=word)
    assert seen.passes[0].places.tolist() == [[1036 if word == "nearest_even" else 1008, width]]


@pytest.mark.parametrize("size,box", list(zip([*SIZES, (10, 900)], [
    (48, 0, 288, 384), (0, 71, 384, 241), (84, 0, 216, 384), (185, 0, 14, 384), (185, 0, 14, 384)])))
def test_a_square_picture_is_padded_with_the_creators_colour(size, box, tmp_path):
    seen, (top, left, h, w) = _read(tmp_path, "janus", *size), box
    ((pixels, places, mask),) = seen.passes
    whole = np.full((3, 384, 384), (np.float32(127 * (1 / 255)) - np.float32(0.5)) / np.float32(0.5), np.float32)
    whole[:, top:top + h, left:left + w] = _prepared(tmp_path / "picture.png", h, w, "janus")
    assert pixels.shape == (1, 3, 384, 384) and (pixels[0] == whole).all() and places is None and mask is None
    assert seen.groups == (brick.VisualGroup((576,)),)


SLICED = [([(28, 37), (39, 26), (39, 26)], (2, 1)), ([(40, 25)], None), ([(24, 43)] + [(34, 30)] * 8, (4, 2)), ([(6, 166)], None)]


@pytest.mark.parametrize("size,sliced", list(zip(SIZES, SLICED)))
def test_a_large_picture_is_read_whole_then_in_slices(size, sliced, tmp_path):
    seen, (sizes, grid) = _read(tmp_path, "minicpm", *size), sliced
    assert [one.places.tolist() for one in seen.passes] == [[list(s)] for s in sizes]
    assert seen.groups == (brick.VisualGroup((64,) * len(sizes), None, None, grid),)
    for one, (h, w) in zip(seen.passes, sizes):
        assert one.pixels.shape == (1, h * w, 588) and one.mask.shape == (1, 1, h * w) and one.mask.all()
    parts = [(_prepared(tmp_path / "picture.png", *(14 * n for n in sizes[0]), "minicpm"), seen.passes[0])]
    if grid:
        columns, rows = grid
        h, w = (14 * n for n in sizes[1])
        whole = _prepared(tmp_path / "picture.png", rows * h, columns * w, "minicpm")
        parts += [(whole[:, r * h:(r + 1) * h, c * w:(c + 1) * w], seen.passes[1 + r * columns + c])
                  for r in range(rows) for c in range(columns)]
    for whole, one in parts:
        wide = whole.shape[2] // 14
        for at in (0, wide + 1, one.pixels.shape[1] - 1):
            y, x = at // wide * 14, at % wide * 14
            assert (one.pixels[0, at] == whole[:, y:y + 14, x:x + 14].ravel()).all()


def test_the_slices_are_never_more_than_the_container_s_most():
    """Ten slices of 5 x 2 have the very shape of this picture; the model reads nine at most."""
    facts = block_of("minicpm")
    assert facts["max_slice_nums"] == 9 and brick.slice_grid(2500, 1000, facts) == (4, 2)
    assert brick.slice_grid(2500, 1000, {**facts, "max_slice_nums": 10}) == (5, 2)


def test_a_film_over_its_budget_is_shrunk_by_the_frames_taken():
    """transformers `glm4v` smart_resize: seven frames budgeted as the eight of whole groups, and an image as one group."""
    assert brick.fitted_size(1080, 1920, 28, 12544, 9633792, 7, 8) == (868, 1540)
    assert brick.fitted_size(1080, 1920, 28, 12544, 1000000, 2, 2) == (504, 924)


def test_a_side_the_first_resize_rounds_to_nothing_is_one_square():
    """qwen-vl-utils' smart_resize raises a side to its factor before it looks at the budget."""
    assert brick.fitted_size(10, 1900, 28, 1000, 602112, smallest=28) == (28, 1904)


@pytest.mark.parametrize("creator,settings,value", [
    ("devstral", {}, 1.0), ("janus", {}, 0.0), ("qwen3_vl", {"background_color": [255, 255, 255]}, 1.0), ("qwen3_vl", {}, 0.0)])
def test_a_transparent_picture_is_laid_on_the_creators_colour(creator, settings, value, tmp_path):
    """A transparent black picture: white, grey where the creator lays a sheet; black for one who only drops the alpha."""
    front_end(tmp_path, creator, do_normalize=False, **settings)
    Image.new("RGBA", (384, 384), (0, 0, 0, 0)).save(tmp_path / "clear.png")
    pixels = brick.read_visual(tmp_path, "image", str(tmp_path / "clear.png")).passes[0].pixels
    assert np.allclose(pixels, 127 / 255 if creator == "janus" else value, atol=1e-6)


@pytest.mark.parametrize("creator,settings,size", [
    ("glm", {}, (10, 3000)), ("ming", {}, (3000, 10)), ("glm", {"do_resize": False}, (30, 28)),
    ("devstral", {"do_resize": False}, (28, 30)), ("gemma", {"do_resize": False}, (48, 50)),
    ("janus", {"do_resize": False}, (100, 200)), ("glm", {}, (20, 300))])
def test_a_picture_the_creator_refuses_is_refused(creator, settings, size, tmp_path):
    with pytest.raises(RuntimeError, match="its creator refuses it too"):
        _read(tmp_path, creator, *size, **settings)


@pytest.mark.parametrize("size,shape", [((2, 1000), [280, 1]), ((1000, 2), [1, 280])])
def test_a_line_of_a_picture_is_one_token_high(size, shape, tmp_path):
    places = _read(tmp_path, "gemma_12b", *size).passes[0].places
    assert (places[0].max(0) + 1).tolist() == shape


@pytest.mark.parametrize("creator,size,shape", [("glm", (56, 84), (4, 6)), ("devstral", (28, 56), (28, 56))])
def test_a_picture_its_creator_does_not_resize_keeps_its_size(creator, size, shape, tmp_path):
    seen = _read(tmp_path, creator, *size, do_resize=False)
    assert seen.passes[0].places[0, -2:].tolist() == list(shape)


def test_a_model_that_does_not_scale_reads_the_bytes(tmp_path):
    pixels = _read(tmp_path, "janus", 384, 384, do_rescale=False, do_normalize=False).passes[0].pixels
    assert (pixels[0] == np.asarray(Image.open(tmp_path / "picture.png")).transpose(2, 0, 1)).all()


# -- the facts -------------------------------------------------------------------------------------------------------

COMMON = ("type", "resample", "do_rescale", "do_normalize", "rescale_factor", "image_mean", "image_std")
NEEDS = {
    "glm": ("patch_size", "temporal_patch_size", "merge_size", "min_pixels", "max_pixels", "do_resize",
            "pixel_budget_counts_frames", "pre_resize"),
    "devstral": ("patch_size", "merge_size", "size", "longest_edge_rounding", "background_color", "do_resize"),
    "janus": ("image_size", "min_size", "image_seq_length", "background_color", "do_resize"),
    "minicpm": ("patch_size", "scale_resolution", "max_slice_nums", "image_seq_length", "use_image_id"),
}


@pytest.mark.parametrize("creator,key", [(c, k) for c, keys in NEEDS.items() for k in (*COMMON, *keys)] +
                         [("gemma", k) for k in ("patch_size", "pooling_kernel_size", "max_soft_tokens",
                                                 "merge_pooled_patches", "do_resize")])
def test_a_setting_the_container_does_not_give_is_refused_by_its_name(creator, key, tmp_path):
    with pytest.raises(ContractRefusal, match=f"'{key}'"):
        _read(tmp_path, creator, 60, 60, **{key: ...})


@pytest.mark.parametrize("creator,settings,named", [
    ("glm", {"type": "qwen2_vl"}, "type"), ("glm", {"type": "native_patch_grid_video"}, "type"),
    ("glm", {"patch_size": 0}, "patch_size"), ("glm", {"patch_size": 14.0}, "patch_size"),
    ("glm", {"do_resize": 1}, "do_resize"), ("glm", {"resample": 6}, "resample"), ("glm", {"resample": "cubic"}, "resample"),
    ("glm", {"image_mean": [0.5]}, "image_mean"), ("glm", {"image_std": 0.5}, "image_std"),
    ("glm", {"image_std": [0.0, 1.0, 1.0]}, "image_std"),
    ("devstral", {"longest_edge_rounding": "ceil"}, "longest_edge_rounding"), ("devstral", {"size": {}}, "longest_edge"),
    ("ming", {"pre_resize": {"factor": 28}}, "min_pixels"), ("ming", {"text_after": None}, "text_after"),
    ("qwen3_omni", {"background_color": None}, "background_color")])
def test_a_setting_that_says_nothing_this_engine_does_is_refused(creator, settings, named, tmp_path):
    with pytest.raises(ContractRefusal, match=f"'{named}'"):
        _read(tmp_path, creator, 60, 60, **settings)


@pytest.mark.parametrize("creator,places", [("glm", 0), ("devstral", 0), ("gemma", 280), ("janus", 576), ("minicpm", 640)])
def test_the_places_of_an_image_are_told_before_it_is_read(creator, places, tmp_path):
    front_end(tmp_path, creator)
    assert image_places(tmp_path) == places


# -- the inputs of the component that reads it -----------------------------------------------------------------------

ANY = [1, "N", 4]


@pytest.mark.parametrize("declared,want", [
    ({"hidden_states": ("float32", ANY), "grid_thw": ("int64", [1, 3])}, {"hidden_states": "V", "grid_thw": "int64"}),
    ({"tgt": ("int32", [1, 2]), "keep": ("bool", [1]), "px": ("bfloat16", ANY)}, {"tgt": "int32", "keep": "M", "px": "V"}),
    ({"images": ("float16", ANY)}, {"images": "V"})])
def test_a_component_is_handed_its_inputs_by_the_types_its_graph_declares(declared, want):
    given = brick.named_inputs(graph_of(declared), "tower", "V", np.array([[1, 2]], np.int64), "M")
    assert {k: str(v.dtype) if isinstance(v, np.ndarray) else v for k, v in given.items()} == want


@pytest.mark.parametrize("declared,why", [
    ({"a": ("float32", ANY), "b": ("float32", ANY)}, "two inputs of vectors, 'a' and 'b'"),
    ({"grid": ("int64", ANY)}, "no floating input"), ({"px": ("float32", ANY), "keep": ("bool", [1])}, "asks for 'keep'")])
def test_a_graph_that_asks_for_something_else_is_refused(declared, why):
    with pytest.raises(ContractRefusal, match=why):
        brick.named_inputs(graph_of(declared), "tower", "V", np.array([[1, 2]], np.int64), None)


def test_the_block_of_each_creator_is_whole(tmp_path):
    """The blocks these tests stand on hold nothing the reader does not know, and say it in JSON."""
    for creator in FRONT_ENDS:
        assert json.loads(json.dumps(block_of(creator))) == FRONT_ENDS[creator]
        assert _read(tmp_path, creator, 300, 200).count > 0


@pytest.mark.parametrize("creator, unit, kept", [("glm", 28, (56, 84)), ("gemma", 48, (96, 144))])
def test_a_creator_who_does_not_resize_takes_whole_squares_alone(creator, unit, kept, tmp_path):
    """One patch more on a side is a whole patch and no whole square of the places it is merged in."""
    assert _read(tmp_path, creator, *kept, do_resize=False).count == kept[0] * kept[1] // unit ** 2
    patch = FRONT_ENDS[creator]["patch_size"]
    with pytest.raises(RuntimeError, match=f"is not made of whole squares of {unit}, and this model does not resize"):
        _read(tmp_path, creator, kept[0] + patch, kept[1], do_resize=False)


def test_an_image_read_alone_is_read_beside_no_video(tmp_path, monkeypatch):
    from neurobrix.core.module.vision import visual
    asked = []
    monkeypatch.setattr(visual, "visual_facts", lambda root, sense, beside: asked.append((sense, beside)) or {"type": "none", "exif_transpose": False})
    monkeypatch.setitem(visual._PREPARED, "none", lambda *made: made)
    path = _picture(tmp_path, 30, 40)
    visual.read_visual(tmp_path, "image", path)
    visual.read_visuals(tmp_path, [("image", path)])
    assert asked == [("image", False)] * 2
