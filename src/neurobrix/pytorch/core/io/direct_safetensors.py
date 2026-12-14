"""The PyTorch branch's direct reader of safetensors weight files: the tensors a load asks for, read with positioned
reads of the file (`os.preadv`, `os.pread`, or a seek-and-read loop where the OS has neither), never a mapping of it.

A mapped shard faults its pages in one by one, and on Windows a copy-on-write mapping is charged to the commit limit
whole for as long as a view of it lives. Here each shard's header is parsed once (the container layer's
`read_safetensors_header`); the requested tensors are sorted by their offset in the file and grouped into RUNS of
adjacent byte ranges (`coalesce`), each run starting on a page boundary of the file and never larger than the bound of
the load (the configured read size `io.direct_read_chunk_bytes`, and never more than the largest tensor read). Then:

* a CPU target (or MPS, XPU: read on the host, then moved) reads each run in ONE vectored call straight into the
  tensors' own buffers, the bytes between two tensors into a scratch buffer: no staging, no copy;
* a CUDA / HIP target streams each run through a ring of pinned staging slots (`_Ring`, `io.pinned_uploads_in_flight`
  slots of the bound's size): a chunk is read into a slot and copied to the device tensors it covers with
  `non_blocking=True`, and the slot is reused only once the event recorded after its copies has completed, so the read
  of chunk k+1 overlaps the upload of chunk k. The device tensors own their bytes; nothing points into the ring.

A tensor the load holds in another dtype (`hold_as`) is read the same way on the host, converted there (`convert`),
and uploaded through the same ring. Every dtype code of the PyTorch branch's table (`torch_dtypes.from_safetensors`)
is read with its torch dtype; any other code, a byte range that does not match its shape, or a file shorter than its
header says, is refused by name. GPUDirect Storage / `fastsafetensors` are not used: the reader needs neither.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch

from neurobrix.core.workspace import direct_read_chunk_bytes
from neurobrix.nbx.weight_presence import read_safetensors_header
from neurobrix.pytorch import torch_dtypes

__all__ = ["Entry", "ShardLayout", "Run", "coalesce", "read_safetensors"]

#: macOS/BSD pread(2) and preadv(2) refuse a count above INT_MAX; Linux caps it silently. Each call stays below.
_MAX_PREAD_BYTES = 0x7FFF0000
#: a run's first read starts on this boundary of the file (the page size of every OS the engine runs on divides it)
_ALIGN = 4096
#: two requested tensors this close in the file are read in one call; the bytes between them are read and dropped
_MERGE_GAP = 1 << 16


def _iov_max() -> int:
    """The most buffers one `preadv` call takes (IOV_MAX), 1 where the OS does not say."""
    try:
        return max(1, int(os.sysconf("SC_IOV_MAX")))
    except (AttributeError, ValueError, OSError):
        return 1


_IOV_MAX = _iov_max()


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
    than `max_run` is a run of its own). Each run starts on an `_ALIGN` boundary. Overlapping tensors are refused."""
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
            runs.append(Run(e.begin - e.begin % _ALIGN, e.end, [k]))
    return runs


def _read_at(fd: int, batch: List[memoryview], offset: int) -> int:
    """One positioned read into `batch` at `offset`: the bytes read (vectored where the OS has `preadv`, the first
    buffer only otherwise)."""
    if hasattr(os, "preadv"):
        return os.preadv(fd, batch, offset)
    if hasattr(os, "pread"):
        data = os.pread(fd, len(batch[0]), offset)
        batch[0][:len(data)] = data
        return len(data)
    os.lseek(fd, offset, os.SEEK_SET)                      # Windows: no positioned read in `os`
    return io.FileIO(fd, closefd=False).readinto(batch[0]) or 0


def _read_exact(fd: int, views: List[memoryview], offset: int, path: str) -> None:
    """Fill `views`, in order, with the file's bytes from `offset` on; a file that ends first is refused by name."""
    views = [v for v in views if len(v)]
    i = 0
    while i < len(views):
        batch, total = [], 0
        for v in views[i:i + _IOV_MAX]:
            batch.append(v[:_MAX_PREAD_BYTES - total])
            total += len(batch[-1])
            if total >= _MAX_PREAD_BYTES:
                break
        got = _read_at(fd, batch, offset)
        if got <= 0:
            raise RuntimeError(f"ZERO FALLBACK: {path} ended at byte {offset}, before the bytes its header "
                               f"places there (file truncated?)")
        offset += got
        while got and i < len(views):
            n = min(got, len(views[i]))
            views[i], got = views[i][n:], got - n
            i += 0 if len(views[i]) else 1


def _writable(flat: torch.Tensor) -> memoryview:
    """The bytes of the CPU uint8 tensor `flat` (pageable or pinned) as a writable buffer, shared with it."""
    return memoryview(flat.numpy())


def _typed(flat: torch.Tensor, e: Entry) -> torch.Tensor:
    """The tensor `e` over its bytes `flat` (a uint8 tensor; copied first when its offset is not a multiple of the
    dtype's width, which a reinterpreting view refuses)."""
    if flat.storage_offset() % e.dtype.itemsize:
        flat = flat.clone()
    return flat.view(e.dtype).reshape(e.shape)


def _read_run_host(fd: int, layout: ShardLayout, run: Run) -> Dict[str, torch.Tensor]:
    """The tensors of `run`, each in a host buffer of its own, filled by one vectored read of the run."""
    flats = {k: torch.empty(layout.entries[k].nbytes, dtype=torch.uint8) for k in run.keys}
    scratch = memoryview(bytearray(_MERGE_GAP + _ALIGN))
    views, pos = [], run.begin
    for k in run.keys:
        e = layout.entries[k]
        if e.begin > pos:
            views.append(scratch[:e.begin - pos])
        views.append(_writable(flats[k]))
        pos = e.end
    _read_exact(fd, views, run.begin, layout.path)
    return {k: _typed(flats[k], layout.entries[k]) for k in run.keys}


def _read_run_scratch(fd: int, layout: ShardLayout, run: Run, scratch: torch.Tensor) -> Dict[str, torch.Tensor]:
    """The tensors of `run` as views of the reused host buffer `scratch`, filled by one read of the run: valid until
    the next run is read into it, so only for tensors converted (into tensors of their own) before then."""
    _read_exact(fd, [_writable(scratch)[:run.end - run.begin]], run.begin, layout.path)
    return {k: _typed(scratch[layout.entries[k].begin - run.begin:layout.entries[k].end - run.begin],
                      layout.entries[k]) for k in run.keys}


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
        self.views = [_writable(s) for s in self.slots]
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


def _stage_run(fd: int, layout: ShardLayout, run: Run, dst: Dict[str, torch.Tensor], ring: _Ring) -> None:
    """Stream `run` through `ring` into the device byte tensors `dst`, one slot-sized chunk at a time."""
    first = 0
    for lo in range(run.begin, run.end, ring.size):
        hi = min(lo + ring.size, run.end)
        i = ring.take()
        _read_exact(fd, [ring.views[i][:hi - lo]], lo, layout.path)
        for k in run.keys[first:]:
            e = layout.entries[k]
            if e.begin >= hi:
                break
            a, b = max(e.begin, lo), min(e.end, hi)
            if a < b:
                dst[k][a - e.begin:b - e.begin].copy_(ring.slots[i][a - lo:b - lo], non_blocking=True)
            first += 1 if e.end <= hi else 0
        ring.release(i)


def _stage_host(src: torch.Tensor, dst: torch.Tensor, ring: _Ring) -> None:
    """Upload the host bytes `src` (a uint8 tensor) to the device bytes `dst` through `ring`."""
    for lo in range(0, src.numel(), ring.size):
        hi = min(lo + ring.size, src.numel())
        i = ring.take()
        ring.slots[i][:hi - lo].copy_(src[lo:hi])
        dst[lo:hi].copy_(ring.slots[i][:hi - lo], non_blocking=True)
        ring.release(i)


@dataclass
class _Load:
    """One file's load: its open descriptor and layout, the target, the dtype rule and the read bound."""
    fd: int
    layout: ShardLayout
    device: str
    hold_as: Optional[Callable[[torch.dtype], torch.dtype]]
    convert: Optional[Callable[[torch.Tensor, torch.dtype], torch.Tensor]]
    bound: int

    @property
    def on_host(self) -> bool:
        return torch.device(self.device).type == "cpu"

    def held(self, k: str) -> torch.dtype:
        stored = self.layout.entries[k].dtype
        return stored if self.hold_as is None else self.hold_as(stored)

    def converted(self, keys: List[str]):
        """(key, host tensor in its held dtype) for `keys`, read run by run into ONE reused host buffer (the read bound,
        or the largest of them when larger), each converted into a tensor of its own (another dtype: never a view of the buffer)."""
        span = max([self.bound] + [self.layout.entries[k].nbytes for k in keys])
        scratch = torch.empty(span + _ALIGN, dtype=torch.uint8) if keys else None     # + a run's aligned head
        for run in coalesce(self.layout, keys, span):
            for k, t in _read_run_scratch(self.fd, self.layout, run, scratch).items():
                yield k, self.convert(t, self.held(k))


def _load_host(ld: _Load, direct: List[str], converts: List[str]) -> Dict[str, torch.Tensor]:
    """CPU target: read in place; another host-read target (MPS, XPU): each run moved as it is read."""
    out: Dict[str, torch.Tensor] = {}
    for run in coalesce(ld.layout, direct, ld.bound):
        out.update({k: t if ld.on_host else t.to(ld.device)
                    for k, t in _read_run_host(ld.fd, ld.layout, run).items()})
    for k, t in ld.converted(converts):
        out[k] = t if ld.on_host else t.to(ld.device)
    return out


def _load_staged(ld: _Load, direct: List[str], converts: List[str], slots: int, cuda: bool) -> Dict[str, torch.Tensor]:
    """CUDA / HIP target: every run through the pinned ring into device tensors that own their bytes."""
    out: Dict[str, torch.Tensor] = {}
    ring = _Ring(slots, ld.bound, cuda)
    with (torch.cuda.device(ld.device) if cuda else contextlib.nullcontext()):   # the slots, copies, events: its card
        for run in coalesce(ld.layout, direct, ld.bound):
            dst = {k: torch.empty(ld.layout.entries[k].nbytes, dtype=torch.uint8, device=ld.device) for k in run.keys}
            _stage_run(ld.fd, ld.layout, run, dst, ring)
            out.update({k: _typed(dst[k], ld.layout.entries[k]) for k in run.keys})
        for k, t in ld.converted(converts):
            flat = t.contiguous().reshape(-1).view(torch.uint8)
            dst = torch.empty(flat.numel(), dtype=torch.uint8, device=ld.device)
            _stage_host(flat, dst, ring)
            out[k] = dst.view(t.dtype).reshape(t.shape)
    return out


def read_safetensors(path, keys: Optional[Iterable[str]] = None, device: str = "cpu", *,
                     hold_as: Optional[Callable[[torch.dtype], torch.dtype]] = None,
                     convert: Optional[Callable[[torch.Tensor, torch.dtype], torch.Tensor]] = None,
                     staged: Optional[bool] = None, chunk_bytes: Optional[int] = None,
                     slots: int = 2) -> Dict[str, torch.Tensor]:
    """{key: tensor on `device`} for the tensors of the safetensors file `path` named in `keys` (every tensor when
    None; a key the file lacks is not returned), in sorted key order, read without mapping the file.

    `hold_as(stored dtype)` names the dtype a tensor is held in and `convert(tensor, dtype)` makes it (on the host);
    `staged` (default: a CUDA / HIP `device`) streams through a ring of `slots` pinned buffers; `chunk_bytes` (default
    `io.direct_read_chunk_bytes`) caps one read, a ring slot and a run, never above the largest tensor read."""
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
        ld = _Load(fd, layout, str(device), hold_as, convert, bound)
        converts = [k for k in wanted if ld.held(k) != layout.entries[k].dtype]
        direct = sorted(set(wanted) - set(converts))
        out = (_load_staged(ld, direct, converts, slots, cuda) if (cuda if staged is None else staged)
               else _load_host(ld, direct, converts))
    finally:
        os.close(fd)
    for k in wanted:                                       # an empty tensor has no bytes to read
        if k not in out:
            e = layout.entries[k]
            t = torch.empty(e.shape, dtype=e.dtype)
            out[k] = (t if ld.held(k) == e.dtype else convert(t, ld.held(k))).to(device)
    return {k: out[k] for k in wanted}
