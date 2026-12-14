"""The PyTorch branch's direct reader of safetensors weight files: the tensors a load asks for, read by the process's
weight reader (`core.workspace.weight_reader`: positioned reads split across its width, which grows by the load's own
measure), never a mapping of the file.

A mapped shard faults its pages in one by one, and on Windows a copy-on-write mapping is charged to the commit limit
whole for as long as a view of it lives. Here each shard's header is parsed once (the container layer's
`read_safetensors_header`); the requested tensors are sorted by their offset in the file and grouped into RUNS of
adjacent byte ranges (`coalesce`), each run starting at its first tensor and never larger than the bound of the load
(the configured read size `io.direct_read_chunk_bytes`, and never more than the largest tensor read), unless one
tensor alone is larger. Then:

* a CPU target (or MPS, XPU: read on the host, then moved) reads each run in ONE read of the weight reader; a tensor
  held in its stored dtype is a view of that read's buffer (the runs of such tensors hold nothing else but the gaps
  between them), a tensor held in another dtype (`hold_as`) is converted on the host (`convert`) into a tensor of its
  own, the raw read dropped;
* a CUDA / HIP target streams each run, one bound-sized chunk at a time, through a ring of pinned staging slots
  (`_Ring`, `io.pinned_uploads_in_flight` slots of the bound's size) with `non_blocking=True` copies, and a slot is
  reused only once the event recorded after its copies has completed, so the read of chunk k+1 overlaps the upload of
  chunk k. A tensor held in its stored dtype is uploaded into bytes of its own; a tensor held in another dtype is
  uploaded AS STORED into one reused device buffer of the bound's size and converted ON THE DEVICE by the same
  `convert` (a cast rounds the same on the host and on the device): no host conversion pass, and the device holds the
  converted tensor plus one chunk of raw bytes at a time. A tensor larger than the bound is cut at multiples of the
  bound from its own start, so every chunk holds whole elements. Nothing points into the ring.

Every dtype code of the PyTorch branch's table (`torch_dtypes.from_safetensors`) is read with its torch dtype; any
other code, a byte range that does not match its shape, or a file shorter than its header says, is refused by name.
GPUDirect Storage / `fastsafetensors` are not used: the reader needs neither.
"""
from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch

from neurobrix.core.workspace import direct_read_chunk_bytes, weight_reader
from neurobrix.nbx.weight_presence import read_safetensors_header
from neurobrix.pytorch import torch_dtypes

__all__ = ["Entry", "ShardLayout", "Run", "coalesce", "read_safetensors"]

#: the bound of a load is a multiple of this (the page size of every OS the engine runs on divides it), so a chunk cut
#: at a multiple of the bound from a tensor's start holds whole elements of every dtype
_ALIGN = 4096
#: two requested tensors this close in the file are read in one call; the bytes between them are read and dropped
_MERGE_GAP = 1 << 16


@dataclass(frozen=True)
class Entry:
    """One tensor of a shard: its torch dtype, its shape and its absolute byte range in the file."""
    dtype: torch.dtype
    shape: Tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


def _entry(path: str, key: str, meta: dict, data_start: int, size: int) -> Entry:
    """The `Entry` of header record `meta`; an unknown dtype code, a range that is not its shape's size, or a range
    past the file's end, refused by name."""
    try:
        dtype = getattr(torch, torch_dtypes.from_safetensors(meta.get("dtype")))
    except ValueError as e:
        raise ValueError(f"ZERO FALLBACK: {path} stores {key!r} as {meta.get('dtype')!r}, which this reader cannot "
                         f"hold as a torch dtype ({e})") from e
    shape = tuple(int(d) for d in meta["shape"])
    begin, end = (data_start + int(o) for o in meta["data_offsets"])
    if end - begin != math.prod(shape) * dtype.itemsize or end > size:
        raise ValueError(f"ZERO FALLBACK: {path} places {key!r} ({meta.get('dtype')} {list(shape)}) at bytes "
                         f"[{begin}, {end}) of a {size}-byte file: not its size, or past the end (file truncated?)")
    return Entry(dtype, shape, begin, end)


class ShardLayout:
    """A safetensors file's tensors (`entries`: key -> `Entry`), from its header alone, read once."""

    def __init__(self, path: str):
        header, data_start = read_safetensors_header(path)
        size = os.path.getsize(path)
        self.path = path
        self.entries: Dict[str, Entry] = {k: _entry(path, k, v, data_start, size)
                                          for k, v in header.items() if k != "__metadata__"}


@dataclass
class Run:
    """A contiguous byte range of the file [begin, end) read together, and the tensors in it, in file order."""
    begin: int
    end: int
    keys: List[str] = field(default_factory=list)


def coalesce(layout: ShardLayout, keys: Iterable[str], max_run: int, gap: int = _MERGE_GAP) -> List[Run]:
    """The runs that read the non-empty tensors `keys` of `layout`: in file order, a tensor joins the run before it
    when it starts at most `gap` bytes after that run's end and the run stays within `max_run` bytes (a tensor larger
    than `max_run` is a run of its own). Each run starts at its first tensor. Overlapping tensors are refused."""
    runs: List[Run] = []
    for k in sorted(keys, key=lambda k: layout.entries[k].begin):
        e = layout.entries[k]
        if e.nbytes == 0:
            continue
        if runs and e.begin < runs[-1].end:
            raise ValueError(f"ZERO FALLBACK: {layout.path}: {k!r} overlaps {runs[-1].keys[-1]!r}")
        if runs and e.begin - runs[-1].end <= gap and e.end - runs[-1].begin <= max_run:
            runs[-1].end = e.end
            runs[-1].keys.append(k)
        else:
            runs.append(Run(e.begin, e.end, [k]))
    return runs


def _typed(flat: torch.Tensor, e: Entry) -> torch.Tensor:
    """The tensor `e` over its bytes `flat` (a uint8 tensor; copied first when its offset is not a multiple of the
    dtype's width, which a reinterpreting view refuses)."""
    if flat.storage_offset() % e.dtype.itemsize:
        flat = flat.clone()
    return flat.view(e.dtype).reshape(e.shape)


def _record(cuda: bool):
    """An event recorded on the current stream after a slot's copies (None off CUDA: the copies were synchronous)."""
    if not cuda:
        return None
    ev = torch.cuda.Event()
    ev.record()
    return ev


class _Ring:
    """`slots` host staging buffers of `size` bytes, pinned on a CUDA / HIP target, taken in turn; a slot is handed
    out again only once the event recorded after its last copies has completed."""

    def __init__(self, slots: int, size: int, cuda: bool):
        self.size, self.cuda = size, cuda
        self.slots = [torch.empty(size, dtype=torch.uint8, pin_memory=cuda) for _ in range(max(1, slots))]
        self.done: List[Optional[object]] = [None] * len(self.slots)
        self._next = 0

    def take(self) -> int:
        i, self._next = self._next, (self._next + 1) % len(self.slots)
        if self.done[i] is not None:
            self.done[i].synchronize()
            self.done[i] = None
        return i

    def release(self, i: int) -> None:
        self.done[i] = _record(self.cuda)


@dataclass
class _Load:
    """One file's load: its open descriptor and layout, the target, the dtype rule, the read bound and the process's
    weight reader."""
    fd: int
    layout: ShardLayout
    device: str
    hold_as: Optional[Callable[[torch.dtype], torch.dtype]]
    convert: Optional[Callable[[torch.Tensor, torch.dtype], torch.Tensor]]
    bound: int
    reader: object

    def held(self, k: str) -> torch.dtype:
        stored = self.layout.entries[k].dtype
        return stored if self.hold_as is None else self.hold_as(stored)

    def read(self, begin: int, end: int) -> torch.Tensor:
        """The file's bytes [begin, end) in a host buffer of their own, read across the weight reader's width."""
        return torch.from_numpy(self.reader.read_bytes(self.fd, begin, end - begin))


def _load_host(ld: _Load, direct: List[str], converts: List[str]) -> Dict[str, torch.Tensor]:
    """CPU target: tensors held as stored are views of their run's read, the others converted on the host; another
    host-read target (MPS, XPU): each tensor moved as it is made."""
    on_host = torch.device(ld.device).type == "cpu"
    out: Dict[str, torch.Tensor] = {}
    for keys in (direct, converts):           # apart: a converted tensor's raw bytes are never kept by a view
        for run in coalesce(ld.layout, keys, ld.bound):
            buf = ld.read(run.begin, run.end)
            for k in run.keys:
                e = ld.layout.entries[k]
                t = _typed(buf[e.begin - run.begin:e.end - run.begin], e)
                t = t if ld.held(k) == e.dtype else ld.convert(t, ld.held(k))
                out[k] = t if on_host else t.to(ld.device)
    return out


def _upload(ld: _Load, k: str, piece: torch.Tensor, at: int, out: Dict[str, torch.Tensor],
            raw: Optional[torch.Tensor]) -> None:
    """Upload `piece` (pinned bytes of tensor `k`, from its byte `at`) into `out[k]`: as stored into the tensor's own
    device bytes, or, for a tensor held in another dtype, into the device buffer `raw` and converted there."""
    e, held = ld.layout.entries[k], ld.held(k)
    n = piece.numel()
    if held == e.dtype:
        if k not in out:
            out[k] = torch.empty(e.nbytes, dtype=torch.uint8, device=ld.device)
        out[k][at:at + n].copy_(piece, non_blocking=True)
        return
    raw[:n].copy_(piece, non_blocking=True)
    made = ld.convert(raw[:n].view(e.dtype), held)
    if n == e.nbytes:
        out[k] = made.reshape(e.shape)
        return
    if k not in out:
        out[k] = torch.empty(e.shape, dtype=held, device=ld.device)
    w = e.dtype.itemsize
    out[k].view(-1)[at // w:(at + n) // w].copy_(made)


def _load_staged(ld: _Load, keys: List[str], slots: int, cuda: bool) -> Dict[str, torch.Tensor]:
    """CUDA / HIP target: every run through the pinned ring into device tensors that own their bytes; a tensor held in
    another dtype uploaded as stored into one reused device buffer of the bound's size and converted there."""
    ring = _Ring(slots, ld.bound, cuda)
    out: Dict[str, torch.Tensor] = {}
    with (torch.cuda.device(ld.device) if cuda else contextlib.nullcontext()):   # the slots, copies, events: its card
        converts = any(ld.held(k) != ld.layout.entries[k].dtype for k in keys)
        raw = torch.empty(ld.bound, dtype=torch.uint8, device=ld.device) if converts else None
        for run in coalesce(ld.layout, keys, ld.bound):
            for lo in range(run.begin, run.end, ld.bound):       # one chunk, or a lone tensor cut at the bound
                hi = min(lo + ld.bound, run.end)
                host = ld.read(lo, hi)
                i = ring.take()
                slot = ring.slots[i][:hi - lo]
                slot.copy_(host)
                for k in run.keys:
                    e = ld.layout.entries[k]
                    a, b = max(e.begin, lo), min(e.end, hi)
                    if a < b:
                        _upload(ld, k, slot[a - lo:b - lo], a - e.begin, out, raw)
                ring.release(i)
    for k in keys:
        e = ld.layout.entries[k]
        if k in out and ld.held(k) == e.dtype:
            out[k] = _typed(out[k], e)
    return out


def read_safetensors(path, keys: Optional[Iterable[str]] = None, device: str = "cpu", *,
                     hold_as: Optional[Callable[[torch.dtype], torch.dtype]] = None,
                     convert: Optional[Callable[[torch.Tensor, torch.dtype], torch.Tensor]] = None,
                     staged: Optional[bool] = None, chunk_bytes: Optional[int] = None,
                     slots: int = 2) -> Dict[str, torch.Tensor]:
    """{key: tensor on `device`} for the tensors of the safetensors file `path` named in `keys` (every tensor when
    None; a key the file lacks is not returned), in sorted key order, read without mapping the file.

    `hold_as(stored dtype)` names the dtype a tensor is held in and `convert(tensor, dtype)` makes it (on the host, or
    on the device of a staged load); `staged` (default: a CUDA / HIP `device`) streams through a ring of `slots` pinned
    buffers; `chunk_bytes` (default `io.direct_read_chunk_bytes`) caps a run, a ring slot and the device buffer of the
    stored bytes, never above the largest tensor read."""
    path = os.fspath(path)
    layout = ShardLayout(path)
    want = set(layout.entries) if keys is None else set(keys)
    wanted = sorted(k for k in layout.entries if k in want)
    cuda = str(device).split(":", 1)[0] in ("cuda", "hip")
    if hold_as is not None and convert is None:
        raise ValueError("ZERO FALLBACK: read_safetensors was given `hold_as` without the `convert` that makes it")
    largest = max((layout.entries[k].nbytes for k in wanted), default=1)
    bound = -(-max(1, min(chunk_bytes or direct_read_chunk_bytes(), largest)) // _ALIGN) * _ALIGN
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        ld = _Load(fd, layout, str(device), hold_as, convert, bound, weight_reader(path))
        if cuda if staged is None else staged:
            out = _load_staged(ld, wanted, slots, cuda)
        else:
            converts = [k for k in wanted if ld.held(k) != layout.entries[k].dtype]
            out = _load_host(ld, sorted(set(wanted) - set(converts)), converts)
    finally:
        os.close(fd)
    for k in wanted:                                       # an empty tensor has no bytes to read
        if k not in out:
            e = layout.entries[k]
            t = torch.empty(e.shape, dtype=e.dtype)
            out[k] = (t if ld.held(k) == e.dtype else convert(t, ld.held(k))).to(device)
    return {k: out[k] for k in wanted}
