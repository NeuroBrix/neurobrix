"""Prism prices a Triton load's host bytes as what nbxtensor's direct reader holds (`triton/prism/host_footprint.py`,
`triton_load_transient_bytes`), read from the loader's own sources in `core.workspace`: the bound of a load
(`direct_read_bound`: `io.direct_read_chunk_bytes`, never above the largest tensor) and the ring's depth
(`pinned_uploads_in_flight`: `io.pinned_uploads_in_flight`). Onto a card with memory of its own the ring of that
many page-locked slots of the bound and one read buffer of the bound beside it, (slots + 1) x bound; onto a card that
draws on the host's memory the read buffer alone, the bound; each with the workspace of a chunk converted on the host. A
key placed whole (a held piece's, a channels-innermost one) is read alone past the bound and its held or relaid copy
made beside it: 2 x its bytes for one held as stored. The plan's own cards decide whether the load is unified.

What each test would do if the price were wrong: a price that does not move by one bound per slot of the system file's
ring (red), a bound other than the read size capped at the largest tensor (red), a unified card priced with a ring
(red), a price under the most the real reader holds on a stand-in card (red; the two copies of the largest tensor priced
16 MB where the reader held 24 MB at the shipped ring)."""
from __future__ import annotations

import json
import os
import struct
import weakref
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

from neurobrix.core import workspace
from neurobrix.triton.prism import host_footprint as H

MB = 1 << 20
DT = {"float16": 2, "bfloat16": 2, "float32": 4}


def _system_file(monkeypatch, tmp_path, slots: int, chunk: int) -> None:
    """The system file the loader and the price both read, at this ring depth and read size."""
    y = tmp_path / f"system_{slots}_{chunk}.yml"
    y.write_text(yaml.safe_dump({"io": {"pinned_uploads_in_flight": slots, "direct_read_chunk_bytes": chunk}}))
    monkeypatch.setattr(workspace, "SYSTEM_YML", y)


def _plan():
    return NS(components={"lm": NS(device="cuda:0", dtype="float16", shard_map={})},
              component_memory={"lm": NS(weight_bytes=0, activation_bytes=0, overhead_bytes=0)}, loading_mode="lazy")


def _transient(keys, unified=False) -> int:
    f = H.host_footprint(_plan(), {"lm": keys}, {"lm": {"s0": sum(keys.values())}}, "triton", None, DT,
                         lambda k: False, unified=unified)
    return f["transient_bytes"]


KEYS = {"a": 8 * MB, "b": 8 * MB, "c": 2 * MB}


def test_the_price_moves_by_one_bound_per_slot_of_the_ring(monkeypatch, tmp_path):
    prices = []
    for slots in (1, 2, 3, 4):
        _system_file(monkeypatch, tmp_path, slots, 64 * MB)
        prices.append(_transient(KEYS))
    assert prices == [(slots + 1) * 8 * MB for slots in (1, 2, 3, 4)]
    assert {b - a for a, b in zip(prices, prices[1:])} == {8 * MB}


def test_the_bound_is_the_read_size_never_above_the_largest_tensor(monkeypatch, tmp_path):
    _system_file(monkeypatch, tmp_path, 2, 4 * MB)
    assert _transient(KEYS) == 3 * 4 * MB
    _system_file(monkeypatch, tmp_path, 2, 64 * MB)
    assert _transient(KEYS) == 3 * 8 * MB
    _system_file(monkeypatch, tmp_path, 2, 5 * MB + 1)          # rounded up to the reader's alignment
    assert _transient(KEYS) == 3 * (5 * MB + workspace.DIRECT_READ_ALIGN)


def test_a_unified_card_is_priced_at_its_read_buffer_alone(monkeypatch, tmp_path):
    for slots in (1, 2, 4):
        _system_file(monkeypatch, tmp_path, slots, 64 * MB)
        assert _transient(KEYS, unified=True) == 8 * MB
    _system_file(monkeypatch, tmp_path, 4, 4 * MB)
    assert _transient(KEYS, unified=True) == 4 * MB
    assert H.triton_load_transient_bytes({"lm": KEYS}, unified=True) == 4 * MB


def test_nothing_to_read_holds_nothing(monkeypatch, tmp_path):
    _system_file(monkeypatch, tmp_path, 2, 64 * MB)
    assert H.triton_load_transient_bytes({"lm": {}}, unified=False) == 0
    assert H.triton_load_transient_bytes({}, unified=True) == 0


# ---- the price against the real reader: a stand-in card counting its page-locked bytes, a reader counting its buffers

class _Counted:
    live = peak = 0

    @classmethod
    def add(cls, n: int) -> None:
        cls.live += n
        cls.peak = max(cls.peak, cls.live)


class _CountingCard:
    """The calls the direct reader makes on a card, its page-locked slots counted as host bytes."""

    def __init__(self, unified: bool):
        self._unified, self._bufs = unified, {}

    def unified(self) -> bool:
        return self._unified

    def pinned(self, nbytes: int) -> int:
        buf = np.zeros(nbytes, np.uint8)
        self._bufs[buf.ctypes.data] = buf
        _Counted.add(nbytes)
        return buf.ctypes.data

    def free_pinned(self, ptr: int) -> None:
        _Counted.add(-self._bufs.pop(ptr).nbytes)

    def record(self) -> int:
        return 1

    def wait(self, event: int) -> None:
        pass

    def upload(self, dst: int, src: int, nbytes: int) -> None:
        pass

    def half_in_place(self, ptr: int, count: int) -> None:
        pass


def _read_at(fd: int, offset: int, buf: np.ndarray) -> np.ndarray:
    """Read `buf.nbytes` bytes at `offset` into `buf` itself, through calls every platform has (no pread)."""
    os.lseek(fd, offset, os.SEEK_SET)
    with open(fd, "rb", buffering=0, closefd=False) as fh:
        assert fh.readinto(memoryview(buf).cast("B")) == buf.nbytes
    return buf


class _CountingReader:
    """A positioned reader: a buffer it returns is host bytes for as long as the reader's caller holds it."""
    io = None

    def read_bytes(self, fd: int, offset: int, nbytes: int, out=None):
        if out is not None:
            return _read_at(fd, offset, out)
        buf = _read_at(fd, offset, np.empty(nbytes, np.uint8))
        _Counted.add(nbytes)
        weakref.finalize(buf, _Counted.add, -nbytes)
        return buf


def _shard(path, n: int) -> dict:
    """Three float32 tensors held as float16 (converted on the host) and one float16 one, `n` elements each."""
    hdr, off, blobs = {}, 0, []
    for k, dt, w in (("a", "F32", 4), ("b", "F32", 4), ("c", "F32", 4), ("d", "F16", 2)):
        hdr[k] = {"dtype": dt, "shape": [n], "data_offsets": [off, off + n * w]}
        off += n * w
        blobs.append(np.zeros(n * w, np.uint8).tobytes())
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    return {k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in hdr.items()}


@pytest.mark.parametrize("unified", [False, True], ids=["own_memory", "unified"])
@pytest.mark.parametrize("slots,chunk", [(2, 1 << 20), (4, 1 << 20), (2, 128 << 10)])
def test_the_price_is_the_most_the_direct_reader_holds(monkeypatch, tmp_path, slots, chunk, unified):
    from nbxtensor.dtype import DType
    from nbxtensor.io import direct as D
    _system_file(monkeypatch, tmp_path, slots, chunk)
    n = 64 << 10                                                    # 256 KiB per float32 tensor
    path = tmp_path / "s.safetensors"
    sizes = _shard(path, n)
    layout = D.ShardLayout(str(path))
    held = {k: DType.float16 for k in layout.entries}
    bound = D.read_bound(max(sizes.values()), workspace.direct_read_chunk_bytes())
    _Counted.live = _Counted.peak = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        ld = D._Load(fd, layout, held, bound, _CountingReader(), workspace.direct_read_chunk_bytes())
        device = {k: np.zeros(n * 2, np.uint8) for k in layout.entries}   # the card's bytes (host bytes when unified)
        D._to_card(ld, sorted(layout.entries), _CountingCard(unified), workspace.pinned_uploads_in_flight(),
                   lambda k: device[k].ctypes.data)
    finally:
        os.close(fd)
    assert _Counted.live == 0
    priced = H.triton_load_transient_bytes({"lm": sizes}, unified=unified)
    assert _Counted.peak <= priced
    assert _Counted.peak == (0 if unified else slots * bound)


# ---- a key the loader places whole: read alone in a run of its own past the bound, converted or laid out beside it

class _ReadIntoReader:
    """A positioned reader whose buffer is the host bytes a run holds (read into it, no second copy)."""
    io = None

    def read_bytes(self, fd: int, offset: int, nbytes: int, out=None):
        return _read_at(fd, offset, np.empty(nbytes, np.uint8) if out is None else out)


class _Arena:
    """A card's weight arena whose bytes are allocated before the measure: what lands there is not the host's."""

    def __init__(self, nbytes: int):
        self._buf, self._at = np.zeros(nbytes, np.uint8), 0

    def alloc(self, nbytes: int) -> int:
        ptr, self._at = self._buf.ctypes.data + self._at, self._at + nbytes
        return ptr


#: what the interpreter's own objects of one load hold beside its buffers (the tensors, the runs, the dicts)
_INTERPRETER_SLACK = 64 << 10


@pytest.mark.parametrize("stored", ["F32", "F16"])
@pytest.mark.parametrize("why", ["held_piece", "channels_innermost"])
def test_a_key_placed_whole_past_the_bound_is_priced_with_its_copy_beside_it(monkeypatch, tmp_path, why, stored):
    """A held piece's key (`keep`) or a channels-innermost one (`krsc`) is placed whole (`_place_whole`): larger than
    the bound, it is read alone and converted or laid out into a buffer of its held size beside the read. The ring
    rule alone priced 3 x 128 KiB where the real reader held about 2 x 4.5 MiB (red)."""
    import tracemalloc
    from nbxtensor import device as nbx_device
    from nbxtensor.dtype import DType
    from nbxtensor.io import safetensors as S
    _system_file(monkeypatch, tmp_path, 2, 128 << 10)
    width = 4 if stored == "F32" else 2
    shape = [512, 256, 3, 3]                                       # 4.5 MiB in fp32, 2.25 MiB in fp16
    n = int(np.prod(shape))
    hdr = {"w": {"dtype": stored, "shape": shape, "data_offsets": [0, n * width]}}
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    path = tmp_path / "w.safetensors"
    payload = n * width
    path.write_bytes(struct.pack("<Q", len(h)) + h + np.zeros(payload, np.uint8).tobytes())
    sizes = {k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in hdr.items()}
    monkeypatch.setattr(S, "DeviceAllocator", NS(memcpy=lambda *a, **k: None))
    monkeypatch.setattr(nbx_device, "select", lambda dev: None)
    arenas = NS(host=None, devices={0: _Arena(4 * payload)})
    keep = {} if why == "held_piece" else None
    krsc = {"w"} if why == "channels_innermost" else None
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        S.load_into_arenas(str(path), hdr, 8 + len(h), reader=_ReadIntoReader(), arenas=arenas,
                           held_dtype=lambda s: DType.float16, devices={}, default_device=0,
                           chunk_bytes=workspace.direct_read_chunk_bytes(),
                           slots=workspace.pinned_uploads_in_flight(), krsc=krsc, keep=keep)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    pairs = {"lm": {("float32" if stored == "F32" else "float16", "float16")}}
    ring = H.triton_load_transient_bytes({"lm": sizes}, unified=False, conversions=pairs)
    price = H.triton_load_transient_bytes({"lm": sizes}, unified=False, whole={"lm": {"w"}}, conversions=pairs)
    assert peak > ring                                            # the ring alone does not hold it
    assert peak <= price + _INTERPRETER_SLACK, (peak, price)
    assert price == 2 * sizes["w"]


def test_the_keys_placed_whole_are_a_held_piece_s_and_the_channels_innermost_ones(monkeypatch, tmp_path):
    """A streamed piece Prism holds on the host is loaded with `keep`, every key of it placed whole; a key read
    channels-innermost is placed whole in any load. Neither named, the footprint prices the ring alone (red)."""
    _system_file(monkeypatch, tmp_path, 2, 1 * MB)
    plan = NS(**vars(_plan()), layer_stream_host_held={"lm": {"pieces": [1], "bytes": 6 * MB}})
    segments = {"lm": [{"a"}, {"big"}, {"c"}]}
    assert H.triton_whole_placed_keys(plan, segments, {"vae": {"conv"}}) == {"vae": {"conv"}, "lm": {"big"}}
    keys = {"a": 1 * MB, "big": 6 * MB, "c": 1 * MB}
    f = H.host_footprint(plan, {"lm": keys}, {"lm": {"s0": 8 * MB}}, "triton", None, DT, lambda k: False,
                         streamed_loads=segments)
    assert f["transient_bytes"] == 2 * 6 * MB
    f = H.host_footprint(_plan(), {"lm": keys}, {"lm": {"s0": 8 * MB}}, "triton", None, DT, lambda k: False,
                         krsc_keys={"lm": {"big"}})
    assert f["transient_bytes"] == 2 * 6 * MB
    assert H.triton_load_transient_bytes({"lm": keys}, unified=True, whole={"lm": {"a"}}) == 1 * MB + 1 * MB


def _conv_graph():
    """One 3x3 convolution (read channels-innermost under KRSC) and one 1x1 (the same memory in both orders)."""
    def t(shape, name):
        return {"shape": shape, "weight_name": name, "dtype": "float16"}
    return {"tensors": {"input::x": {"shape": [1, 8, 4, 4]}, "param::c3": t([8, 8, 3, 3], "blk.c3.weight"),
                        "param::c1": t([8, 8, 1, 1], "blk.c1.weight")},
            "ops": {"o1": {"op_type": "aten::convolution", "input_tensor_ids": ["input::x", "param::c3"]},
                    "o2": {"op_type": "aten::convolution", "input_tensor_ids": ["input::x", "param::c1"]}},
            "execution_order": ["o1", "o2"]}


@pytest.mark.usefixtures("branch_side")
def test_the_channels_innermost_keys_are_the_library_s_rule_on_the_planned_devices():
    """The planned device's vendor file states the layout (the M4 Pro: KRSC, a V100: KCRS); the keys are the library's
    `krsc_conv_weights` named by their loader key. A KRSC device read as KCRS, or a 1x1 weight taken, is red."""
    from neurobrix.triton.prism.structure import DeviceBrand
    vae = NS(name="vae", graph=_conv_graph())
    m4 = NS(brand=DeviceBrand("apple"), architecture="apple_silicon", compute_capability="0.0", name="Apple M4 Pro")
    v100 = NS(brand=DeviceBrand("nvidia"), architecture="volta", compute_capability="7.0", name="Tesla V100-SXM2-16GB")
    assert H.krsc_weight_keys([vae], [m4]) == {"vae": {"blk.c3.weight"}}
    assert H.krsc_weight_keys([vae], [v100]) == {}


@pytest.mark.usefixtures("branch_side")
@pytest.mark.parametrize("machine", ["APPLE_M4_PRO", "V100_16GB"])
def test_a_solve_prices_the_unified_pool_at_the_read_buffer_alone(monkeypatch, machine):
    """A Triton solve of TinyLlama (no convolution, nothing held on the host) on the M4 Pro (unified) prices the load
    at its read buffer alone, on a V100 at the ring and one read buffer. The solver's `unified` read as False on the
    M4 Pro, or True on the V100, is red."""
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    from neurobrix.nbx import NBXContainer
    from neurobrix.triton.prism import PrismSolver, loader as triton_loader
    from tests.unit.prism import _pinned_machine as M
    M.pin_no_calibration(monkeypatch)
    M.pin_host(monkeypatch, 262144, 200000, "a quiet host (the test plans; nothing is read)")
    M.pin_dedicated_card(monkeypatch, 16151, 306, "a quiet card (the test plans; no card is read)")
    # the prompt's length, pinned as the card and host are: 16 tokens, what "hi" measured through this container's
    # chat template before its tokenizer_config.json lacked the contract's facts (it awaits its rebuild); the test
    # prices the load, not the prompt
    import neurobrix.core.runtime.prompt_length as _pl
    monkeypatch.setattr(_pl, "run_prompt_tokens", lambda *a, **k: 16)
    model = "TinyLlama-1.1B-Chat-v1.0"
    c = NBXContainer.load(str(M.container_root(model)))
    man = c.get_manifest() or {}
    args = create_parser().parse_args(["run", "--model", model, "--prompt", "hi", "--max-tokens", "32", "--triton"])
    solver = PrismSolver()
    plan = solver.solve(c, M.profile(getattr(M, machine), loader=triton_loader),
                        request_input_config(args, man, man.get("family"), c.cache_path), mode="triton")
    sizes = solver._weight_sizes_by_component(c)
    bound = workspace.direct_read_bound(max(n for ks in sizes.values() for n in ks.values()))
    slots = 0 if machine == "APPLE_M4_PRO" else workspace.pinned_uploads_in_flight()
    assert plan.host_footprint["transient_bytes"] == (slots + 1) * bound


@pytest.mark.parametrize("unified", [False, True], ids=["own_memory", "unified"])
@pytest.mark.parametrize("stored,held", [("BF16", "float16"), ("F16", "bfloat16"), ("F32", "bfloat16")])
def test_a_chunk_converted_on_the_host_is_priced_with_its_workspace(monkeypatch, tmp_path, unified, stored, held):
    """A pair with bfloat16 on one side converts through float32 on the host (on the card for bf16 held as fp16 when
    the card has memory of its own): the read buffer, the ring when there is one, and the workspace beside them,
    measured on the real reader. Without the workspace, bf16 held as fp16 on a unified card priced B where the reader
    held 3 x B (red). The file is read once before the measure: the library builds its bf16 to fp16 table at a process's
    first conversion, in every worker that finds it missing, which is no chunk's workspace (measured only when this
    test was the first of its process to convert: red or green by the order of the files)."""
    import tracemalloc
    from nbxtensor.dtype import DType
    from nbxtensor.io import direct as D
    _system_file(monkeypatch, tmp_path, 2, 4 * MB)
    width = {"BF16": 2, "F16": 2, "F32": 4}[stored]
    n = 4 * MB                                                     # elements: 8 or 16 MiB stored, 2 x the bound or more
    hdr = {"w": {"dtype": stored, "shape": [n], "data_offsets": [0, n * width]}}
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    path = tmp_path / "c.safetensors"
    path.write_bytes(struct.pack("<Q", len(h)) + h + np.zeros(n * width, np.uint8).tobytes())
    layout = D.ShardLayout(str(path))
    target = DType[held]
    bound = D.read_bound(n * width, workspace.direct_read_chunk_bytes())
    device = np.zeros(n * 2, np.uint8)                             # the card's bytes, allocated before the measure
    fd = os.open(path, os.O_RDONLY)

    def load():
        D._to_card(D._Load(fd, layout, {"w": target}, bound, _ReadIntoReader(), workspace.direct_read_chunk_bytes()), ["w"], _CountingCard(unified),
                   workspace.pinned_uploads_in_flight(), lambda k: device.ctypes.data)

    try:
        load()
        tracemalloc.start()
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        load()
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
        os.close(fd)
    pair = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}[stored], held
    price = H.triton_load_transient_bytes({"lm": {"w": n * width}}, unified=unified, conversions={"lm": {pair}})
    assert bound <= peak <= price + _INTERPRETER_SLACK, (bound, peak, price)   # the read happened, and is priced


def test_a_load_is_staged_when_any_card_it_places_on_has_memory_of_its_own():
    """The plan's own cards decide: all unified, the read buffer alone; one discrete card among them, or a unified
    device the plan places nothing on beside a discrete one it does, the ring (red when read from any device of the
    profile)."""
    def plan(dev, shards=None):
        return NS(components={"lm": NS(device=dev, dtype="float16", shard_map=shards or {})})
    mac = NS(device_string="mps:0", spec=NS(has_unified_memory=True))
    card = NS(device_string="cuda:0", spec=NS(has_unified_memory=False))
    assert H.triton_loads_unified(plan("mps:0"), [mac]) is True
    assert H.triton_loads_unified(plan("cuda:0"), [mac, card]) is False
    assert H.triton_loads_unified(plan("mps:0", {"s1": "cuda:0", "s2": "cpu"}), [mac, card]) is False
    assert H.triton_loads_unified(plan("mps:0", {"s2": "cpu"}), [mac, card]) is True
    assert H.triton_loads_unified(plan("cpu"), [mac]) is False


def test_unified_converted_load_uses_convert_read_bound_and_public_workspace(monkeypatch, tmp_path):
    """On a unified card, `_into_host_memory` raises the converted read buffer from `bound` via
    `nbxtensor.io.convert_read_bound(bound, chunk_bytes, converted)` and prices workspace via
    `nbxtensor.io.convert_workspace_bytes(stored, held, read_buf)` (no duplicated library constants).
    Multiple small tensors totaling 16 MiB with a 1 MiB largest tensor and 64 MiB chunk size read into a 16 MiB
    buffer, not a 1 MiB buffer; mutating `convert_read_bound` back to `bound` underprices both the exact formula and
    the real reader peak (red)."""
    import tracemalloc
    from nbxtensor.dtype import DType
    from nbxtensor.io import convert_read_bound, convert_workspace_bytes, direct as D

    _system_file(monkeypatch, tmp_path, 2, 64 * MB)
    # 16 tensors of 1 MiB each (bfloat16 -> float16): bound = 1 MiB, total converted = 16 MiB
    n_elems = 512 << 10                                            # 1 MiB per bf16 tensor
    hdr, off, blobs = {}, 0, []
    for i in range(16):
        k = f"w{i}"
        hdr[k] = {"dtype": "BF16", "shape": [n_elems], "data_offsets": [off, off + n_elems * 2]}
        off += n_elems * 2
        blobs.append(np.zeros(n_elems * 2, np.uint8).tobytes())
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    path = tmp_path / "u_conv.safetensors"
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    sizes = {k: n_elems * 2 for k in hdr}

    bound = workspace.direct_read_bound(n_elems * 2)
    assert bound == 1 * MB
    read_buf = convert_read_bound(bound, workspace.direct_read_chunk_bytes(), sum(sizes.values()))
    assert read_buf == 16 * MB
    expected = read_buf + convert_workspace_bytes("bfloat16", "float16", read_buf)
    price = H.triton_load_transient_bytes({"lm": sizes}, unified=True, conversions={"lm": {("bfloat16", "float16")}})
    assert price == expected

    # Prove against the real unified reader (`_into_host_memory`): peak stays within the priced envelope and exceeds bound
    layout = D.ShardLayout(str(path))
    held = {k: DType.float16 for k in layout.entries}
    device = {k: np.zeros(n_elems * 2, np.uint8) for k in layout.entries}
    fd = os.open(path, os.O_RDONLY)

    def load():
        D._to_card(D._Load(fd, layout, held, bound, _ReadIntoReader(), workspace.direct_read_chunk_bytes()),
                   sorted(layout.entries), _CountingCard(True), workspace.pinned_uploads_in_flight(),
                   lambda k: device[k].ctypes.data)

    try:
        load()
        tracemalloc.start()
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        load()
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
        os.close(fd)
    assert read_buf <= peak <= price + _INTERPRETER_SLACK, (read_buf, peak, price)


def test_staged_and_whole_placed_loads_price_workspace_through_convert_workspace_bytes(monkeypatch, tmp_path):
    """A discrete card (`_staged`) keeps `bound = direct_read_bound(largest)` for its ring `(slots + 1) x bound` and
    adds `convert_workspace_bytes(stored, held, bound)` for pairs converted on the host (0 for bf16 -> fp16, which
    narrows on the card). A key placed whole (`_place_whole`) adds `convert_workspace_bytes(stored, held, placed)`
    beside its held copy."""
    from nbxtensor.io import convert_workspace_bytes

    _system_file(monkeypatch, tmp_path, 2, 64 * MB)
    sizes = {"lm": {f"w{i}": 2 * MB for i in range(8)}}            # largest = 2 MiB, total = 16 MiB
    bound = workspace.direct_read_bound(2 * MB)
    assert bound == 2 * MB

    # Discrete card: bf16 -> fp16 converts on the card, so ring alone (no convert_read_bound inflation)
    p_card = H.triton_load_transient_bytes(sizes, unified=False, conversions={"lm": {("bfloat16", "float16")}})
    assert p_card == 3 * bound

    # Discrete card: f32 -> bf16 converts on the host, priced at (slots + 1) * bound + convert_workspace_bytes(..., bound)
    p_host = H.triton_load_transient_bytes(sizes, unified=False, conversions={"lm": {("float32", "bfloat16")}})
    assert p_host == 3 * bound + convert_workspace_bytes("float32", "bfloat16", bound)

    # Whole-placed key past bound with host conversion (f16 -> bf16): max(bound, W) + W + max(W, ws(W))
    whole_sizes = {"lm": {"big": 8 * MB, "small": 1 * MB}}
    _system_file(monkeypatch, tmp_path, 2, 2 * MB)
    b2 = workspace.direct_read_bound(8 * MB)
    assert b2 == 2 * MB
    ws_whole = convert_workspace_bytes("float16", "bfloat16", 8 * MB)
    p_whole = H.triton_load_transient_bytes(whole_sizes, unified=False, whole={"lm": {"big"}},
                                            conversions={"lm": {("float16", "bfloat16")}})
    assert p_whole == 8 * MB + 8 * MB + max(8 * MB, ws_whole)
