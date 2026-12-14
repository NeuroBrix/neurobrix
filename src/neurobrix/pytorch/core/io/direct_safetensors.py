"""The PyTorch branch's direct reader of safetensors weight files: the tensors a load asks for, read by the process's
weight reader (`core.workspace.weight_reader`: positioned reads split across its width, which grows by the load's own
measure), never a mapping of the file.

A mapped shard faults its pages in one by one, and on Windows a copy-on-write mapping is charged to the commit limit
whole for as long as a view of it lives. Here each shard's header is parsed once (the container layer's
`read_safetensors_header`); the requested tensors are sorted by their offset in the file and grouped into RUNS of
adjacent byte ranges (`coalesce`: at most `_MERGE_GAP` bytes apart), each run starting at its first tensor and never
larger than the bound of the load (`core.workspace.direct_read_bound`: the configured read size
`io.direct_read_chunk_bytes`, never above the largest tensor read, a multiple of `DIRECT_READ_ALIGN`), unless one
tensor alone is larger. Then:

* a CPU target (or MPS, XPU: read on the host, then moved) reads each run in ONE read of the weight reader; a tensor
  held in its stored dtype is a view of that read's buffer, a tensor held in another dtype (`hold_as`) is converted on
  the host (`convert`) into a tensor of its own. The two are read in runs apart: a converted tensor's raw bytes are
  kept by a view only as a gap of at most `_MERGE_GAP` bytes between two kept tensors;
* a CUDA / HIP target streams each run, one chunk at a time, through a ring of pinned staging slots (`_Ring`,
  `io.pinned_uploads_in_flight` slots of the bound's size) with `non_blocking=True` copies, and a slot is reused only
  once the event recorded after its copies has completed, so the read of chunk k+1 overlaps the upload of chunk k.
  Every tensor lands in device bytes of its own, the device holding nothing else: a tensor held as stored, or in a
  dtype of the same width (bf16 held as fp16 on a V100), is uploaded as stored and, for the latter, converted ON THE
  DEVICE in those very bytes (`convert(..., out=)`: each element read before it is written, no temporary); a tensor
  held in a dtype of another width (fp32 held as fp16) is converted on the host from the read's buffer straight into
  the slot (`convert(..., out=)`), the chunk cut so its held bytes fit the slot, and uploaded as held. A tensor larger
  than the bound is cut at multiples of the bound (over the widening's ratio) from its own start, so every chunk holds
  whole elements. Nothing points into the ring.

Every dtype code of the PyTorch branch's table (`torch_dtypes.from_safetensors`) is read with its torch dtype; any
other code, a byte range that does not match its shape, a range past the file's end, or two tensors that overlap, is
refused by name. GPUDirect Storage / `fastsafetensors` are not used: the reader needs neither.
"""
from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch

from neurobrix.core.workspace import direct_read_bound, pinned_uploads_in_flight, weight_reader
from neurobrix.nbx.weight_presence import read_safetensors_header
from neurobrix.pytorch import torch_dtypes

__all__ = ["Entry", "ShardLayout", "Run", "coalesce", "read_safetensors"]

#: two tensors of one read group this close in the file are read in one call; the bytes between them (unrequested
#: tensors, or tensors of the other group: kept as stored vs converted) are read too, and on a host target a kept
#: tensor's view holds its whole run, those bytes included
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
    outside the file's payload (before its first byte, reversed, or past the file's end), refused by name."""
    try:
        dtype = getattr(torch, torch_dtypes.from_safetensors(meta.get("dtype")))
    except ValueError as e:
        raise ValueError(f"ZERO FALLBACK: {path} stores {key!r} as {meta.get('dtype')!r}, which this reader cannot "
                         f"hold as a torch dtype ({e})") from e
    shape = tuple(int(d) for d in meta["shape"])
    begin, end = (data_start + int(o) for o in meta["data_offsets"])
    if not data_start <= begin <= end <= size or end - begin != math.prod(shape) * dtype.itemsize:
        raise ValueError(f"ZERO FALLBACK: {path} places {key!r} ({meta.get('dtype')} {list(shape)}) at bytes "
                         f"[{begin}, {end}) of a {size}-byte file whose payload starts at {data_start}: not its size, "
                         f"outside the payload, or past the end (file truncated?)")
    return Entry(dtype, shape, begin, end)


class ShardLayout:
    """A safetensors file's tensors (`entries`: key -> `Entry`), from its header alone, read once."""

    def __init__(self, path: str):
        header, data_start = read_safetensors_header(path)
        size = os.path.getsize(path)
        self.path = path
        self.entries: Dict[str, Entry] = {k: _entry(path, k, v, data_start, size)
                                          for k, v in header.items() if k != "__metadata__"}
        # overlapping tensors refused once over the whole file: a load reads its tensors in groups (held as stored,
        # converted), and a check inside one group never sees a tensor of another. In offset order the first overlap
        # raises, so every tensor passed ends past the one before it: the last one passed holds the furthest end
        # (a tensor nested in a larger one is refused against it).
        last = None
        for k in sorted((k for k, e in self.entries.items() if e.nbytes), key=lambda k: self.entries[k].begin):
            if last is not None and self.entries[k].begin < self.entries[last].end:
                raise ValueError(f"ZERO FALLBACK: {path}: {k!r} overlaps {last!r}")
            last = k


@dataclass
class Run:
    """A contiguous byte range of the file [begin, end) read together, and the tensors in it, in file order."""
    begin: int
    end: int
    keys: List[str] = field(default_factory=list)


def coalesce(layout: ShardLayout, keys: Iterable[str], max_run: int, gap: int = _MERGE_GAP) -> List[Run]:
    """The runs that read the non-empty tensors `keys` of `layout`: in file order, a tensor joins the run before it
    when it starts at most `gap` bytes after that run's end and the run stays within `max_run` bytes (a tensor larger
    than `max_run` is a run of its own). Each run starts at its first tensor (`ShardLayout` refused overlaps)."""
    runs: List[Run] = []
    for k in sorted(keys, key=lambda k: layout.entries[k].begin):
        e = layout.entries[k]
        if e.nbytes == 0:
            continue
        if runs and e.begin - runs[-1].end <= gap and e.end - runs[-1].begin <= max_run:
            runs[-1].end = e.end
            runs[-1].keys.append(k)
        else:
            runs.append(Run(e.begin, e.end, [k]))
    return runs


def _typed(flat: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The elements of `dtype` over the bytes `flat` (a 1-D uint8 tensor; copied first when its offset is not a
    multiple of the dtype's width, which a reinterpreting view refuses), 1-D."""
    if flat.storage_offset() % dtype.itemsize:
        flat = flat.clone()
    return flat.view(dtype)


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
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            raise ValueError(f"ZERO FALLBACK: a pinned staging ring of {slots!r} slots (an integer >= 1)")
        self.size, self.cuda = size, cuda
        self.slots = [torch.empty(size, dtype=torch.uint8, pin_memory=cuda) for _ in range(slots)]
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
    convert: Optional[Callable[..., torch.Tensor]]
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
    for keys in (direct, converts):           # apart: a converted tensor's raw bytes are kept by a view only as a gap
        for run in coalesce(ld.layout, keys, ld.bound):
            buf = ld.read(run.begin, run.end)
            for k in run.keys:
                e = ld.layout.entries[k]
                t = _typed(buf[e.begin - run.begin:e.end - run.begin], e.dtype).reshape(e.shape)
                t = t if ld.held(k) == e.dtype else ld.convert(t, ld.held(k))
                out[k] = t if on_host else t.to(ld.device)
            del buf, t                    # the next run's read never overlaps this one's (a kept view keeps its run)
    return out


class _Staged:
    """A staged load's tensors (`out`: key -> the device bytes it owns, as held) and its ring of pinned slots."""

    def __init__(self, ld: _Load, slots: int, cuda: bool):
        self.ld, self.ring, self.out = ld, _Ring(slots, ld.bound, cuda), {}

    def own(self, k: str, a: int, b: int) -> torch.Tensor:
        """The device bytes of tensor `k` that hold its stored bytes [a, b) (absolute in the file), as held."""
        e, w = self.ld.layout.entries[k], self.ld.held(k).itemsize
        if k not in self.out:
            self.out[k] = torch.empty(e.nbytes // e.dtype.itemsize * w, dtype=torch.uint8, device=self.ld.device)
        return self.out[k][(a - e.begin) // e.dtype.itemsize * w:(b - e.begin) // e.dtype.itemsize * w]

    def same_width(self, keys: List[str], lo: int, host: torch.Tensor) -> None:
        """The chunk `host` (the file's bytes from `lo`) through one slot, each tensor's part uploaded as stored into
        its own bytes and, held in another dtype of that width, converted there."""
        i = self.ring.take()
        slot = self.ring.slots[i][:host.numel()]
        slot.copy_(host)
        for k in keys:
            e, held = self.ld.layout.entries[k], self.ld.held(k)
            a, b = max(e.begin, lo), min(e.end, lo + host.numel())
            if a < b:
                dst = self.own(k, a, b)
                dst.copy_(slot[a - lo:b - lo], non_blocking=True)
                if held != e.dtype:
                    self.ld.convert(dst.view(e.dtype), held, out=dst.view(held))
        self.ring.release(i)

    def other_width(self, keys: List[str], lo: int, host: torch.Tensor) -> None:
        """Each tensor's part of the chunk `host` converted on the host into a slot of its own (each lands at the
        slot's start) and uploaded as held."""
        for k in keys:
            e, held = self.ld.layout.entries[k], self.ld.held(k)
            a, b = max(e.begin, lo), min(e.end, lo + host.numel())
            if a < b:
                dst = self.own(k, a, b)
                i = self.ring.take()
                slot = self.ring.slots[i][:dst.numel()]
                self.ld.convert(_typed(host[a - lo:b - lo], e.dtype), held, out=slot.view(held))
                dst.copy_(slot, non_blocking=True)
                self.ring.release(i)


def _load_staged(ld: _Load, keys: List[str], slots: int, cuda: bool) -> Dict[str, torch.Tensor]:
    """CUDA / HIP target: every run through the pinned ring into device bytes each tensor owns: a tensor of the stored
    width uploaded as stored and converted where it landed, a tensor of another width converted on the host into
    the slot and uploaded as held."""
    same = [k for k in keys if ld.held(k).itemsize == ld.layout.entries[k].dtype.itemsize]
    other = [k for k in keys if ld.held(k).itemsize != ld.layout.entries[k].dtype.itemsize]
    # a chunk of the other width's tensors is cut so its held bytes fit one slot
    widen = max((max(1, ld.held(k).itemsize // ld.layout.entries[k].dtype.itemsize) for k in other), default=1)
    with (torch.cuda.device(ld.device) if cuda else contextlib.nullcontext()):   # the slots, copies, events: its card
        st = _Staged(ld, slots, cuda)
        for group, step, stage in ((same, ld.bound, st.same_width), (other, ld.bound // widen, st.other_width)):
            for run in coalesce(ld.layout, group, step):
                for lo in range(run.begin, run.end, step):          # one chunk, or a lone tensor cut at the step
                    host = ld.read(lo, min(lo + step, run.end))
                    stage(run.keys, lo, host)
                    del host                                        # one read buffer at a time
    return {k: t.view(ld.held(k)).reshape(ld.layout.entries[k].shape) for k, t in st.out.items()}


def read_safetensors(path, keys: Optional[Iterable[str]] = None, device: str = "cpu", *,
                     hold_as: Optional[Callable[[torch.dtype], torch.dtype]] = None,
                     convert: Optional[Callable[..., torch.Tensor]] = None,
                     staged: Optional[bool] = None, chunk_bytes: Optional[int] = None,
                     slots: Optional[int] = None) -> Dict[str, torch.Tensor]:
    """{key: tensor on `device`} for the tensors of the safetensors file `path` named in `keys` (every tensor when
    None; a key the file lacks is not returned), in sorted key order, read without mapping the file.

    `hold_as(stored dtype)` names the dtype a tensor is held in and `convert(tensor, dtype, out=None)` makes it (into
    `out` when given, `tensor` then being the loader's own buffer: `safe_dtype_convert`); `staged` (default: a CUDA /
    HIP `device`) streams through a ring of `slots` pinned buffers (default `io.pinned_uploads_in_flight`); `chunk_bytes` (default
    `io.direct_read_chunk_bytes`) caps a run and a ring slot, never above the largest tensor read
    (`core.workspace.direct_read_bound`)."""
    path = os.fspath(path)
    layout = ShardLayout(path)
    want = set(layout.entries) if keys is None else set(keys)
    wanted = sorted(k for k in layout.entries if k in want)
    cuda = str(device).split(":", 1)[0] in ("cuda", "hip")
    if hold_as is not None and convert is None:
        raise ValueError("ZERO FALLBACK: read_safetensors was given `hold_as` without the `convert` that makes it")
    bound = direct_read_bound(max((layout.entries[k].nbytes for k in wanted), default=1), chunk_bytes)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        ld = _Load(fd, layout, str(device), hold_as, convert, bound, weight_reader(path))
        if cuda if staged is None else staged:
            out = _load_staged(ld, wanted, pinned_uploads_in_flight() if slots is None else slots, cuda)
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
