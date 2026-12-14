"""The PyTorch branch's read of a component's constants file (`core/runtime/stored_constants`): the keys a load needs,
in ONE positioned read of the byte range that covers them (`os.preadv` / `os.pread`, never the file position and no
mapping kept), each handed back as a view into that one buffer with its stored dtype and shape. The twin of the
library's `nbxtensor.io.read_stored_constants` (the Triton branch's), on this branch's own stack: the standard
library, and torch's dtype table for the width of an element (`constant_itemsize`).
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch

from neurobrix.core.runtime.stored_constants import StoredConstant

__all__ = ["constant_itemsize", "read_stored_constants"]

#: the safetensors format's dtype codes, as the dtype names a graph record and torch use
SF_DTYPES = {"F16": "float16", "BF16": "bfloat16", "F32": "float32", "F64": "float64", "I8": "int8", "I16": "int16",
             "I32": "int32", "I64": "int64", "U8": "uint8", "BOOL": "bool"}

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
    chunk = view[:_MAX_PREAD_BYTES]
    if hasattr(os, "preadv"):
        return os.preadv(fd, [chunk], offset)
    data = os.pread(fd, len(chunk), offset)
    chunk[:len(data)] = data
    return len(data)


def read_stored_constants(path, keys: Optional[Iterable[str]] = None) -> Dict[str, StoredConstant]:
    """{key: StoredConstant} for `keys` of the safetensors file at `path` (every tensor of it when None), read in ONE
    positioned read of the range covering them. A key the file lacks, a dtype code the format table does not know, or
    a file shorter than its header says, is refused by name."""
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
    for k in wanted:
        if header[k].get("dtype") not in SF_DTYPES:
            raise ValueError(f"read_stored_constants: {path} stores {k!r} as {header[k].get('dtype')!r}, a dtype "
                             f"code the safetensors table does not know")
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
                              SF_DTYPES[header[k]["dtype"]], tuple(int(d) for d in header[k]["shape"]))
            for k in wanted}
