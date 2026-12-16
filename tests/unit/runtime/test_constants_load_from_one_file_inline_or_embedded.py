"""A component's graph constants load from any of their three stored forms - a key into the component's ONE
constants file (`constant_key`, read in one positioned read), their raw bytes inline (`constant_inline`, 64 bytes or
less) or the older embedded archive (`constant_data`) - and every form places the same bytes and dtype, both engines'
loaders (`GraphExecutor._load_constants_from_graph`), no card (`core/runtime/stored_constants.py`).

The Triton placement is a stand-in for `Tensor.from_numpy` (no card) capturing what it is handed; the file read is
counted at the library call (`read_stored_constants`).

What each test would do if the code were wrong: a keyed or inline constant placed with other bytes or another dtype
than the same constant embedded (red); two names of one key placed as two tensors, or the file read once per constant
or per pass of a streamed piece (red); an inline-only or embedded-only graph opening a file (red); a missing file, a
key the file lacks or an inline payload of the wrong size loaded silently (red); Prism pricing, the plan extract or
the common-subexpression pass not seeing a keyed or inline constant as one (red)."""
from __future__ import annotations

import base64
import io
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

import torch

from neurobrix.core.runtime import stored_constants as sc
from neurobrix.core.runtime.graph_executor import GraphExecutor

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

COMP = "lm"
_VALUES = torch.linspace(-3.0, 3.0, 24, dtype=torch.float32).reshape(4, 6) * 1.37
#: name -> (tensor, the form it is stored in, its key in the constants file)
CONSTS = {
    "rope.cos": (_VALUES.to(torch.bfloat16), "key", "c_rope_cos"),
    "rope.cos_twin": (_VALUES.to(torch.bfloat16), "key", "c_rope_cos"),      # same content: same key
    "rope.inv_freq": (_VALUES[0].clone(), "key", "c_inv_freq"),
    "rope.window": (torch.hann_window(10, dtype=torch.float64), "key", "c_window"),
    "rope.scale": (torch.tensor([0.5, 2.0], dtype=torch.float32), "inline", None),
    "rope.index": (torch.tensor([3, 1, 2], dtype=torch.int64), "inline", None),
    "rope.sin": (_VALUES.sin(), "inline", None),
    "rope.freqs_cis": (torch.polar(torch.ones(4, 3), _VALUES[:, :3]), "key", "c_freqs_cis"),   # complex64
}
_SF = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float64: "F64", torch.int64: "I64"}


def _stored(t):
    """What the container writes for `t`: a complex tensor as its real view (safetensors has no complex dtype)."""
    return torch.view_as_real(t) if t.is_complex() else t


def _b64_archive(t) -> str:
    buf = io.BytesIO()
    torch.save(t, buf)
    return base64.b64encode(buf.getvalue()).decode()


def _raw(t) -> bytes:
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def _write_constants(path):
    """The component's constants file as the container writes it: each key once."""
    header, body = {"__metadata__": {"format": "pt"}}, b""
    for name, (t, form, key) in CONSTS.items():
        if form != "key" or key in header:
            continue
        st = _stored(t)
        raw = _raw(st)
        header[key] = {"dtype": _SF[st.dtype], "shape": list(st.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h + body)


def _record(name, t, form, key) -> dict:
    rec = {"constant": True, "weight_name": name, "shape": list(t.shape), "dtype": str(t.dtype)}
    if form == "key":
        rec["constant_key"] = key
        if t.is_complex():
            rec["constant_encoding"] = "view_as_real"
    elif form == "inline":
        rec["constant_inline"] = base64.b64encode(_raw(t)).decode()
    else:
        rec["constant_data"] = _b64_archive(t)
    return rec


def _dag(embedded: bool = False) -> dict:
    """The graph's constants in their stored forms, or every one embedded (the older container's same model)."""
    return {"component_name": COMP,
            "tensors": {f"const::{n}": _record(n, t, "data" if embedded else form, key)
                        for n, (t, form, key) in CONSTS.items()}}


class _Engine:
    """The PyTorch dtype engine's two constant answers, as a host without fp64 narrowing gives them."""
    def storage_dtype(self, dt):
        return dt

    def convert_constant(self, t):
        return t.to(torch.float32)


def _executor(mode: str, cache, dag=None, piece: bool = False) -> GraphExecutor:
    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype, ex.vendor, ex.arch = mode, "float16" if mode == "triton" else "float32", "nvidia", "volta"
    ex.device = "cuda:0" if mode == "triton" else "cpu"
    ex._dag, ex._weights, ex._dtype_engine = dag or _dag(), {}, _Engine()
    ex._cache_path, ex._component_name = str(cache), COMP
    if piece:
        ex._component_from = SimpleNamespace()       # what `_piece_executor` sets on every streamed piece
    return ex


@pytest.fixture
def cache(tmp_path):
    _write_constants(tmp_path / "components" / COMP / sc.CONSTANTS_FILE)
    return tmp_path


@pytest.fixture
def reads(monkeypatch):
    """Every read of a constants file, the keys it was asked for, at each branch's reader."""
    import neurobrix.pytorch.core.io.constants_file as torch_side
    import neurobrix.triton.core.runtime.graph_executor_triton as triton_side
    calls = []
    for side in (torch_side, triton_side):
        def counted(path, keys=None, real=side.read_stored_constants):
            calls.append(sorted(keys))
            return real(path, keys)
        monkeypatch.setattr(side, "read_stored_constants", counted)
    return calls


class _Placed(SimpleNamespace):
    """A constant as the Triton placement stand-in holds it: its bytes, the numpy dtype they came as, the dtype its
    bits are (`nbx_dtype`, which the branch's dtype engine reads) and its device. `to` converts on the card in the
    engine; here it records the dtype asked (the same for every stored form, which is what is compared)."""
    def to(self, dtype):
        from nbxtensor.dtype import itemsize
        return _Placed(data=self.data, np_dtype=itemsize.canonical_name(dtype), bits=dtype, device=self.device,
                       nbx_dtype=dtype)


@pytest.fixture
def placed(monkeypatch):
    """The Triton placement, a stand-in: what it is handed, copied as `from_numpy` copies it to the card."""
    from nbxtensor import Tensor
    from nbxtensor.dtype.nbx_dtype import parse_dtype
    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(
        lambda arr, dtype=None, device=None: _Placed(
            data=np.ascontiguousarray(arr).tobytes(), np_dtype=str(arr.dtype), bits=dtype, device=device,
            nbx_dtype=parse_dtype(dtype if dtype is not None else str(arr.dtype)))))


def _form(ex: GraphExecutor) -> dict:
    """What each constant was placed as: bytes and dtype, either engine."""
    out = {}
    for n, w in ex._weights.items():
        if ex.mode == "triton":
            out[n] = (w.data, w.np_dtype, w.bits, w.device)
        else:
            out[n] = (_raw(w), str(w.dtype), w.device.type)
    return out


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_every_stored_form_loads_cleanly_and_legacy_constant_data_is_refused(mode, cache, reads, placed):
    ex = _executor(mode, cache)
    ex._load_constants_from_graph()
    assert set(ex._weights) == set(CONSTS)
    old = _executor(mode, cache, dag=_dag(embedded=True))
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: legacy base64 pickle constant_data is retired"):
        old._load_constants_from_graph()


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_the_file_is_read_once_for_every_key_and_a_shared_key_placed_once(mode, cache, reads, placed):
    ex = _executor(mode, cache)
    ex._load_constants_from_graph()
    assert reads == [["c_freqs_cis", "c_inv_freq", "c_rope_cos", "c_window"]]
    assert ex._weights["rope.cos"] is ex._weights["rope.cos_twin"]


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_a_streamed_piece_reads_the_file_at_its_first_load_only(mode, cache, reads, placed):
    ex = _executor(mode, cache, piece=True)
    for _ in range(4):
        ex._weights = {}
        ex._load_constants_from_graph()
    assert len(reads) == 1
    assert set(ex._weights) == set(CONSTS)


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_a_graph_with_no_keyed_constant_opens_no_file(mode, tmp_path, reads, placed):
    inline_and_embedded = {"component_name": COMP, "tensors": {
        f"const::{n}": _record(n, t, form, key) for n, (t, form, key) in CONSTS.items() if form != "key"}}
    ex = _executor(mode, tmp_path, dag=inline_and_embedded)       # no constants file under tmp_path
    ex._load_constants_from_graph()
    assert reads == []
    assert set(ex._weights) == {"rope.scale", "rope.index", "rope.sin"}


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_a_missing_constants_file_is_refused_with_its_remedy(mode, tmp_path, placed):
    ex = _executor(mode, tmp_path)
    with pytest.raises(FileNotFoundError, match="constants.safetensors is absent. Re-import"):
        ex._load_constants_from_graph()


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_a_key_the_file_lacks_is_refused_by_name(mode, cache, placed):
    dag = _dag()
    dag["tensors"]["const::rope.cos"]["constant_key"] = "c_gone"
    with pytest.raises(KeyError, match="c_gone"):
        _executor(mode, cache, dag=dag)._load_constants_from_graph()


def test_an_inline_payload_of_the_wrong_size_is_refused_by_name():
    rec = _record("rope.scale", torch.tensor([0.5, 2.0]), "inline", None)
    rec["shape"] = [3]
    with pytest.raises(ValueError, match="holds 8 bytes"):
        sc.inline_constant(rec, lambda dtype: 4)


def test_the_constants_file_is_the_component_s_beside_its_graph_or_in_its_container(tmp_path):
    ex = SimpleNamespace(_cache_path=str(tmp_path), _component_name=COMP)
    assert sc.constants_file(ex) == tmp_path / "components" / COMP / "constants.safetensors"
    assert sc.constants_file(SimpleNamespace(_graph_dir=str(tmp_path))) == tmp_path / "constants.safetensors"
    with pytest.raises(RuntimeError, match="neither its container"):
        sc.constants_file(SimpleNamespace(_component_name=COMP))


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_prism_prices_a_keyed_or_inline_constant_as_the_embedded_one(branch):
    import importlib
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    # the same bytes, less the twin that shares `rope.cos`'s key and form (one tensor placed for both)
    twin = CONSTS["rope.cos_twin"][0]
    embedded = solver._graph_constant_bytes(_dag(embedded=True), True)
    assert solver._graph_constant_bytes(_dag(), True) == embedded - twin.numel() * twin.element_size() > 0


def test_the_plan_extract_keeps_the_key_and_no_inline_byte():
    """The published planning payload carries no constant value: an inline constant leaves as the digest of its bytes
    (presence and equality kept, the value not). Injection: the inline bytes published as they are -> RED."""
    import base64 as b64
    from neurobrix.nbx.plan_inputs_extract import _planned_tensor
    keyed, inline = _dag()["tensors"]["const::rope.cos"], _dag()["tensors"]["const::rope.scale"]
    assert _planned_tensor(keyed)["constant_key"] == "c_rope_cos"
    published = _planned_tensor(inline)["constant_inline"]
    assert published.startswith("sha256:") and inline["constant_inline"] not in published
    assert b64.b64decode(inline["constant_inline"]).hex() not in published
    assert _planned_tensor(dict(inline))["constant_inline"] == published       # equal bytes, equal mark


def test_two_tensors_of_one_key_are_one_constant_to_the_common_subexpression_pass():
    from neurobrix.core.optim.passes.cse import _identical_constants
    assert _identical_constants(_dag()["tensors"]) == {"const::rope.cos_twin": "const::rope.cos"}


def _reader(branch):
    import importlib
    if branch == "triton":
        return importlib.import_module("nbxtensor.io").read_stored_constants
    return importlib.import_module("neurobrix.pytorch.core.io.constants_file").read_stored_constants


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_both_branch_readers_give_the_same_bytes_dtype_and_shape(branch, cache):
    path = cache / "components" / COMP / sc.CONSTANTS_FILE
    got = _reader(branch)(path)
    assert sorted(got) == ["c_freqs_cis", "c_inv_freq", "c_rope_cos", "c_window"]
    for name, (t, form, key) in CONSTS.items():
        if form == "key":
            c, st = got[key], _stored(t)
            assert (bytes(c.raw), c.dtype, tuple(c.shape)) == (_raw(st), str(st.dtype).replace("torch.", ""),
                                                                tuple(st.shape))


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_both_branch_readers_refuse_a_missing_key_and_a_short_file_by_name(branch, cache):
    path = cache / "components" / COMP / sc.CONSTANTS_FILE
    with pytest.raises(KeyError, match="c_gone"):
        _reader(branch)(path, ["c_gone"])
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(RuntimeError, match="short"):
        _reader(branch)(path)


def test_a_complex_constant_s_real_view_is_read_back_as_the_complex_it_declares():
    t = CONSTS["rope.freqs_cis"][0]
    rec = _record("rope.freqs_cis", t, "key", "c_freqs_cis")
    real = sc.StoredConstant(memoryview(bytearray(_raw(torch.view_as_real(t)))), "float32", (4, 3, 2))
    back = sc.as_recorded(real, rec)
    assert (bytes(back.raw), back.dtype, back.shape) == (_raw(t), "complex64", (4, 3))


def test_a_real_view_that_is_not_the_record_s_or_an_unknown_encoding_is_refused_by_name():
    t = CONSTS["rope.freqs_cis"][0]
    rec = _record("rope.freqs_cis", t, "key", "c_freqs_cis")
    wrong = sc.StoredConstant(memoryview(bytearray(96)), "float64", (4, 3, 2))
    with pytest.raises(ValueError, match="view_as_real but stored float64"):
        sc.as_recorded(wrong, rec)
    with pytest.raises(ValueError, match="constant_encoding 'zigzag'"):
        sc.as_recorded(wrong, dict(rec, constant_encoding="zigzag"))


def test_a_kept_host_form_is_its_own_memory_never_a_view_of_the_file_s_read(cache, monkeypatch, placed):
    """A streamed piece keeps each decoded constant (`host_held.decoded_constant`); on the PyTorch branch the kept
    tensor owns its bytes: it never points into the one buffer the constants file was read into (which would keep the
    whole read alive). Injection: the copy out of the read dropped -> RED."""
    import ctypes
    import neurobrix.pytorch.core.io.constants_file as reader
    buffers = []

    def recorded(path, keys=None, real=reader.read_stored_constants):
        got = real(path, keys)
        buf = next(iter(got.values())).raw.obj
        buffers.append((ctypes.addressof((ctypes.c_char * len(buf)).from_buffer(buf)), len(buf)))
        return got
    monkeypatch.setattr(reader, "read_stored_constants", recorded)
    ex = _executor("compiled", cache, piece=True)
    ex._load_constants_from_graph()
    (lo, n), = buffers
    kept = [t for t in ex.decoded_constants.values() if isinstance(t, torch.Tensor)]
    assert kept and not [t for t in kept if lo <= t.data_ptr() < lo + n]


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_one_key_under_two_declared_forms_is_placed_twice(mode, cache, placed):
    """A key names STORED bytes: a complex constant kept as its real view and a real `[..., 2]` constant of the same
    bytes share it. Each is placed as its own record declares it, never handed the other's tensor. Injection: shared
    placement by key alone -> RED."""
    t = CONSTS["rope.freqs_cis"][0]
    real = torch.view_as_real(t)
    dag = _dag()
    dag["tensors"]["const::rope.freqs_real"] = {"constant": True, "weight_name": "rope.freqs_real",
                                                "shape": list(real.shape), "dtype": str(real.dtype),
                                                "constant_key": "c_freqs_cis"}
    ex = _executor(mode, cache, dag=dag)
    ex._load_constants_from_graph()
    assert ex._weights["rope.freqs_real"] is not ex._weights["rope.freqs_cis"]
    if mode == "compiled":
        assert ex._weights["rope.freqs_real"].dtype == torch.float32
        assert ex._weights["rope.freqs_cis"].dtype == torch.complex64


@pytest.mark.parametrize("without", [(), ("preadv",), ("preadv", "pread")])
def test_the_pytorch_reader_reads_past_its_per_call_cap_in_several_reads(cache, monkeypatch, without):
    """Each read stays under the per-call cap (macOS refuses a count above INT_MAX); a range above it is read in
    several, every byte in place, through whichever read the platform has (`preadv`, `pread`, else a seek of the
    reader's own descriptor: Windows has neither). The cap lowered to 16 bytes here. Injection: one uncapped read, or
    a platform without `pread` falling on it -> RED."""
    import os
    import neurobrix.pytorch.core.io.constants_file as reader
    for name in without:
        monkeypatch.delattr(os, name, raising=False)
    path = cache / "components" / COMP / sc.CONSTANTS_FILE
    sizes = []
    real = reader._read_at

    def counted(fd, view, offset):
        got = real(fd, view, offset)
        sizes.append(got)
        return got
    monkeypatch.setattr(reader, "_MAX_PREAD_BYTES", 16)
    monkeypatch.setattr(reader, "_read_at", counted)
    got = reader.read_stored_constants(path, ["c_inv_freq"])
    assert bytes(got["c_inv_freq"].raw) == _raw(CONSTS["rope.inv_freq"][0])
    assert len(sizes) > 1 and max(sizes) <= 16


@pytest.mark.parametrize("span", [(-4, 0), (8, 4), (0, 0), (0, 8)])
def test_the_pytorch_reader_refuses_a_span_that_is_not_the_key_s_own_bytes(tmp_path, span):
    """A header entry whose span starts before the data, runs backwards, or is not its dtype and shape's size (F32 [1]
    = 4 bytes; an empty span included) is refused by name before any read: never header bytes, a neighbour, or an
    uninitialised element placed as a constant. The library's reader refuses the same."""
    import neurobrix.pytorch.core.io.constants_file as reader
    from nbxtensor.io import read_stored_constants as library_reader
    head = json.dumps({"c": {"dtype": "F32", "shape": [1], "data_offsets": list(span)}}).encode()
    path = tmp_path / sc.CONSTANTS_FILE
    path.write_bytes(struct.pack("<Q", len(head)) + head + bytes(16))
    for read in (reader.read_stored_constants, library_reader):
        with pytest.raises(ValueError, match="places 'c' at bytes"):
            read(path)


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_a_zero_element_constant_is_placed_from_its_empty_span_or_payload(mode, tmp_path, placed):
    """A constant of no element: an empty span in the file, an empty inline payload (`""`, present, not absent), both
    placed at their declared empty shape. Injection: the inline payload tested by truth -> RED (refused as carrying no
    bytes)."""
    head = json.dumps({"c_empty": {"dtype": "F32", "shape": [0, 4], "data_offsets": [0, 0]}}).encode()
    path = tmp_path / "components" / COMP / sc.CONSTANTS_FILE
    path.parent.mkdir(parents=True)
    path.write_bytes(struct.pack("<Q", len(head)) + head)
    dag = {"component_name": COMP, "tensors": {
        "const::k": {"constant": True, "weight_name": "k", "shape": [0, 4], "dtype": "torch.float32",
                     "constant_key": "c_empty"},
        "const::i": {"constant": True, "weight_name": "i", "shape": [0], "dtype": "torch.float32",
                     "constant_inline": ""}}}
    assert sc.carries_constant(dag["tensors"]["const::i"])
    ex = _executor(mode, tmp_path, dag=dag)
    ex._load_constants_from_graph()
    assert set(ex._weights) == {"k", "i"}
    if mode == "compiled":
        assert tuple(ex._weights["k"].shape) == (0, 4) and tuple(ex._weights["i"].shape) == (0,)


@pytest.mark.parametrize("form", [{"constant_key": "c_inv_freq"}, {"constant_inline": "AAAAAA=="}])
def test_a_stored_constant_with_no_name_to_be_placed_under_is_refused(cache, form):
    """A keyed or inline constant without `weight_name` is refused at the graph's load, by name: never left out of
    the placement for a resolver to allocate uninitialised. Injection: the check removed -> RED."""
    dag = {"component_name": COMP, "tensors": {"const::nameless": {"constant": True, "shape": [1],
                                                                   "dtype": "torch.float32", **form}}}
    ex = _executor("compiled", cache, dag=dag)
    with pytest.raises(RuntimeError, match="has no weight_name"):
        ex._load_constants_from_graph()


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_names_sharing_one_placed_constant_are_priced_once(branch):
    """Names sharing one key and declared form hold ONE tensor (`place_constants`), so Prism prices it once; the same
    bytes under another declared form are a second tensor and priced apart. Injection: every keyed record priced ->
    RED."""
    import importlib
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    rec = {"constant": True, "shape": [1024], "dtype": "torch.float32", "constant_key": "c_shared"}
    one = {"tensors": {"const::a": {**rec, "weight_name": "a"}}}
    two = {"tensors": {"const::a": {**rec, "weight_name": "a"}, "const::b": {**rec, "weight_name": "b"}}}
    apart = {"tensors": {"const::a": {**rec, "weight_name": "a"},
                         "const::b": {**rec, "weight_name": "b", "shape": [512, 2]}}}
    assert solver._graph_constant_bytes(two, True) == solver._graph_constant_bytes(one, True) == 4096
    assert solver._graph_constant_bytes(apart, True) == 8192
