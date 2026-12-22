"""The photo a request hands a model, read from its file as the model's creator reads it: one reader for every model.

A camera may store a photo lying on its side and write how to turn it (EXIF orientation). Some creators turn it before
anything else, others take the pixels as they lie: the container says which (`exif_transpose`, contract 2.5 and the
`condition_image_fit` of 2.6), and the photo's height and width follow."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

#: EXIF orientations that lay a photo on its side (its stored width is its height)
_ORIENTATION, _ON_ITS_SIDE = 0x0112, (5, 6, 7, 8)


def read_photo(path, exif_transpose: bool, background: Optional[Sequence[int]] = None):
    """The photo at `path` as a PIL image in RGB, turned upright when `exif_transpose`; `background`: the colour a
    creator lays under its transparent parts (None: it lays none)."""
    from PIL import Image, ImageOps
    img = Image.open(path)
    if exif_transpose:
        img = ImageOps.exif_transpose(img)
    if background is None or img.mode == "RGB":
        return img.convert("RGB")
    img = img.convert("RGBA")
    sheet = Image.new("RGB", img.size, tuple(background))
    sheet.paste(img, mask=img.getchannel("A"))
    return sheet


def photo_size(path, exif_transpose: bool) -> Tuple[int, int]:
    """The (height, width) of `read_photo(path, exif_transpose)`, from the file's header alone."""
    from PIL import Image
    with Image.open(path) as img:
        width, height = img.size
        turned = exif_transpose and img.getexif().get(_ORIENTATION) in _ON_ITS_SIDE
    return (width, height) if turned else (height, width)
