"""A weight is read and cast by the loader's workers, one tensor at a time - the same bytes.

The triton loader read each tensor with one `f.read` and cast it with one numpy loop: 0.40 GB/s on
Wan2.2-I2V-A14B's fp32 shards over the RDMA cache, 4.7 min of a 2-step gate cell spent loading one
expert (native: 68 s). `read_bytes` splits the read into page-aligned spans and the loader's `held_form` the cast
(`convert_into`) into element spans, across the weight reader's threads (`core.workspace.weight_reader`, whose width grows by its own
measure on the load: the cells below split at a fixed width of 8, the reader's own reads are checked too). What this holds: the bytes are exactly the ones a single
read and a single `astype` give, at every split boundary (an empty tensor, under one page per worker,
an odd tail); a short read is refused by name, never returned shorter; and the split really happens
(more than one span) - a pool of one would pass every equality while sharing nothing.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from concurrent.futures import ThreadPoolExecutor

from nbxtensor.dtype import DType
from nbxtensor.io import safetensors as SF   # the primitives (M2); the split's width is the reader's

_IO = (8, ThreadPoolExecutor(max_workers=8))  # these cells were written against 8 workers


class W:
    @staticmethod
    def _io_pool():
        return _IO


@pytest.fixture
def blob(tmp_path):
    def write(arr, lead=b"hdr"):
        p = tmp_path / "shard.bin"
        p.write_bytes(lead + arr.tobytes())
        fd = os.open(p, os.O_RDONLY)
        return fd, len(lead)
    return write


@pytest.mark.parametrize("n", [0, 1, 7, 1023, 4096 * 8 + 3, 3_000_001])
def test_the_read_and_the_cast_are_the_single_pass_bytes(blob, n):
    a = np.random.default_rng(n).standard_normal(n).astype(np.float32)
    fd, off = blob(a)
    try:
        r = SF.read_bytes(fd, off, a.nbytes, W._io_pool())
    finally:
        os.close(fd)
    assert r.tobytes() == a.tobytes()
    held, dt, np_dt = SF.held_form(r, (n,), DType.float32, np.float32, DType.float16, W._io_pool())
    assert dt == DType.float16 and np_dt is np.float16 and held.tobytes() == a.astype(np.float16).tobytes()


def test_a_widening_cast_and_a_stored_compute_dtype_keep_their_bytes():
    rng = np.random.default_rng(1)
    h = rng.standard_normal((37, 1001)).astype(np.float16)
    held, dt, _ = SF.held_form(h.tobytes(), h.shape, DType.float16, np.float16, DType.float32, W._io_pool())
    assert dt == DType.float32 and held.tobytes() == h.astype(np.float32).tobytes()
    same, dt, _ = SF.held_form(h.tobytes(), h.shape, DType.float16, np.float16, DType.float16, W._io_pool())
    assert dt == DType.float16 and bytes(same) == h.tobytes()


def test_a_short_read_is_refused_by_name(blob):
    fd, off = blob(np.zeros(1000, np.float32))
    try:
        with pytest.raises(RuntimeError, match="short"):
            SF.read_bytes(fd, off, 8_000_000, W._io_pool())
    finally:
        os.close(fd)


def test_a_large_tensor_is_split_across_the_workers():
    workers = W._io_pool()[0]
    if workers < 2:
        pytest.skip("one I/O worker configured: nothing to share")
    spans = SF.spans(10_000_000, 4, 1, workers)
    assert len(spans) == workers
    assert spans[0][0] == 0 and spans[-1][1] == 10_000_000
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    page_spans = SF.spans(10_000_000, 1, SF.PAGE, workers)
    assert all(a % SF.PAGE == 0 for a, _ in page_spans)


def test_the_reader_reads_the_same_bytes_at_every_width(blob, monkeypatch):
    """The loader's own reads (`weight_reader().read_bytes`) give the single-pass bytes while the width grows."""
    from neurobrix.core import workspace
    monkeypatch.setattr(workspace, "_LOAD_CEILING", 8)
    monkeypatch.setattr(workspace, "_READER", None)
    a = np.random.default_rng(5).standard_normal(3_000_001).astype(np.float32)
    fd, off = blob(a)
    try:
        r = workspace.weight_reader()
        for _ in range(6):
            assert r.read_bytes(fd, off, a.nbytes).tobytes() == a.tobytes()
    finally:
        os.close(fd)
    assert r.measured()["bytes"] == 6 * a.nbytes and 1 <= r.measured()["workers"] <= 8
