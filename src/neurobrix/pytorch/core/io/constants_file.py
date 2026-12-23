"""The PyTorch branch's read of a component's constants file (`core/runtime/stored_constants`): the keys a load needs,
in ONE positioned read of the byte range that covers them (`os.preadv` / `os.pread`, a seek of its own descriptor where
neither exists; no mapping kept), each handed back as a view into that one buffer with its stored dtype and shape. The twin of the
library's `nbxtensor.io.read_stored_constants` (the Triton branch's), on this branch's own stack: the standard
library, and torch's dtype table for the width of an element (`constant_itemsize`).
"""
from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch

from neurobrix.core.runtime.stored_constants import StoredConstant
from neurobrix.pytorch.torch_dtypes import from_safetensors

__all__ = ["constant_itemsize", "read_pickled_tensors", "read_stored_constants"]

# macOS/BSD pread(2) and preadv(2) refuse a count above INT_MAX; Linux caps it silently. Each read stays below.
_MAX_PREAD_BYTES = 0x7FFF0000


def constant_itemsize(dtype: str) -> int:
    """Bytes of one element of `dtype` (`float32`, `bfloat16`, ...), from torch's own dtype; a name torch does not
    know is refused by name."""
    dt = getattr(torch, str(dtype).replace("torch.", ""), None)
    if isinstance(dt, torch.dtype):
        return dt.itemsize
    raise ValueError(f"ZERO FALLBACK: constant dtype {dtype!r} is not a torch dtype")


def _read_at(fd: int, view: memoryview, offset: int) -> int:
    """One read of up to the cap into `view` from `offset`: `os.preadv`, else `os.pread`, else (a platform with
    neither, Windows) a seek of this reader's own descriptor and a read."""
    chunk = view[:_MAX_PREAD_BYTES]
    if hasattr(os, "preadv"):
        return os.preadv(fd, [chunk], offset)
    if hasattr(os, "pread"):
        data = os.pread(fd, len(chunk), offset)
    else:
        os.lseek(fd, offset, os.SEEK_SET)
        data = os.read(fd, len(chunk))
    chunk[:len(data)] = data
    return len(data)


def read_stored_constants(path, keys: Optional[Iterable[str]] = None) -> Dict[str, StoredConstant]:
    """{key: StoredConstant} for `keys` of the safetensors file at `path` (every tensor of it when None), read in ONE
    positioned read of the range covering them. A key the file lacks, a dtype code the format table does not know
    (`torch_dtypes.from_safetensors`), a byte span that is not its dtype and shape's from inside the data, or a file
    shorter than its header says, is refused by name."""
    path = Path(path)
    with open(path, "rb") as f:
        (hsize,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hsize))
    data_start = 8 + hsize
    wanted = sorted({k for k in header if k != "__metadata__"} if keys is None else set(keys))
    missing = [k for k in wanted if k == "__metadata__" or k not in header]
    if missing:
        raise KeyError(f"read_stored_constants: {path} holds no constant {missing[0]!r} ({len(missing)} missing)")
    if not wanted:
        return {}
    dtypes = {}
    for k in wanted:
        try:
            dtypes[k] = from_safetensors(header[k].get("dtype"))
        except ValueError:
            raise ValueError(f"read_stored_constants: {path} stores {k!r} as {header[k].get('dtype')!r}, a dtype "
                             f"code the safetensors table does not know") from None
        a, b = header[k]["data_offsets"]
        n = math.prod(int(d) for d in header[k]["shape"]) * constant_itemsize(dtypes[k])
        if not 0 <= a <= b or b - a != n:
            raise ValueError(f"read_stored_constants: {path} places {k!r} at bytes [{a}, {b}) of its data, not the "
                             f"{n} bytes its dtype and shape take from an offset at or after the data's start")
    lo = min(header[k]["data_offsets"][0] for k in wanted)
    hi = max(header[k]["data_offsets"][1] for k in wanted)
    buf = bytearray(hi - lo)
    view = memoryview(buf)
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        done = 0
        while done < len(buf):
            got = _read_at(fd, view[done:], data_start + lo + done)
            if got <= 0:
                raise RuntimeError(f"read_stored_constants: {path} ended {len(buf) - done} bytes short of its header "
                                   f"(file truncated?)")
            done += got
    finally:
        os.close(fd)
    return {k: StoredConstant(view[header[k]["data_offsets"][0] - lo:header[k]["data_offsets"][1] - lo],
                              dtypes[k], tuple(int(d) for d in header[k]["shape"]))
            for k in wanted}


def read_pickled_tensors(path) -> Dict[str, StoredConstant]:
    """{name: StoredConstant} of the file `torch.save` wrote at `path`, one tensor alone under the name "": read by torch's
    own reader of weights, which runs nothing the file says. The twin of `nbxtensor.io.read_pickled_tensors`."""
    held = torch.load(path, map_location="cpu", weights_only=True)
    named = {"": held} if isinstance(held, torch.Tensor) else held
    if not isinstance(named, dict) or not all(isinstance(k, str) and isinstance(t, torch.Tensor) for k, t in named.items()):
        raise ValueError(f"read_pickled_tensors: {path} holds something else than tensors by their names")
    return {name: StoredConstant(memoryview(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()),
                                 str(t.dtype).replace("torch.", ""), tuple(t.shape)) for name, t in named.items()}
