"""Both block-parse paths state every weight's stored dtype, and a placement with no container behind it has no blocks.

`zero3_window.held_blocks` prices each weight at the dtype its loader HOLDS it in from the parse's `key_dtypes`. The
safetensors-header path (`parse_blocks`) and the pre-download index path (`parse_blocks_from_index`) must both give it,
the same name for the same weight, or the held window differs between `neurobrix plan` before the download and the run
after it. A cell's placement passes no container: `parse_blocks` gives empty blocks, never an AttributeError.

What each test would do if the code were wrong, in both Prism twins: a path that drops `key_dtypes` (red, and
`held_blocks` refuses it); the two paths naming one weight's dtype differently (red); a None container read for its
`cache_path` (red: AttributeError); an unknown dtype given a width (red: it is refused by name). Each twin is read by
its own solver's dtype reader (R34: the PyTorch solver's is torch-backed, `pytorch/torch_dtypes`; the Triton
solver's is nbxtensor's): the two readers naming or sizing one dtype differently (red), a PyTorch solver handing its
parser or its held widths nbxtensor's reader (red)."""
from __future__ import annotations

import importlib
import json
import struct
from types import SimpleNamespace

import pytest
from nbxtensor.dtype import itemsize as NBX_DTYPES

from neurobrix.pytorch import torch_dtypes as TORCH_DTYPES

BRANCHES = ["pytorch", "triton"]
READERS = {"pytorch": TORCH_DTYPES, "triton": NBX_DTYPES}       # the dtype reader each branch's solver hands in
EMPTY = {"blocks": {}, "block_sizes": {}, "non_block_keys": [], "non_block_mb": 0}


def _parser(branch):
    return importlib.import_module(f"neurobrix.{branch}.prism.block_parser")


def _nbx_knows(name):
    try:
        NBX_DTYPES.itemsize(name)
    except ValueError:
        return False
    return True


def _nbx_knows_code(code):
    try:
        NBX_DTYPES.from_safetensors(code)
    except ValueError:
        return False
    return True


def _container(tmp_path, header, index):
    wdir = tmp_path / "components" / "model" / "weights"
    wdir.mkdir(parents=True)
    raw = json.dumps(header).encode()
    (wdir / "shard_000.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    comp = SimpleNamespace(weights_index=index)
    return SimpleNamespace(cache_path=tmp_path, get_component=lambda _n: comp)


HEADER = {
    "__metadata__": {"format": "pt"},
    "layers.0.w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]},
    "layers.1.w": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [64, 96]},
    "embed.weight": {"dtype": "F16", "shape": [8, 4], "data_offsets": [96, 160]},
}
INDEX = {
    "dtype": "float16",
    "tensors": {
        "layers.0.w": {"dtype": "float32", "shape": [4, 4]},
        "layers.1.w": {"dtype": "torch.bfloat16", "shape": [4, 4], "size_bytes": 32},
        "embed.weight": {"shape": [8, 4]},          # the index's own dtype stands for it
    },
}


@pytest.mark.parametrize("branch", BRANCHES)
def test_both_paths_state_the_same_stored_dtype_per_weight(tmp_path, branch):
    DTYPES = READERS[branch]
    bp = _parser(branch)
    c = _container(tmp_path, HEADER, INDEX)
    shards, idx = bp.parse_blocks(c, "model", DTYPES), bp.parse_blocks_from_index(c, "model", DTYPES)
    want = {"layers.0.w": "float32", "layers.1.w": "bfloat16", "embed.weight": "float16"}
    assert shards["key_dtypes"] == want
    assert idx["key_dtypes"] == want
    assert shards["key_sizes"] == idx["key_sizes"] == {"layers.0.w": 64, "layers.1.w": 32, "embed.weight": 64}
    assert shards["blocks"] == idx["blocks"] == {0: ["layers.0.w"], 1: ["layers.1.w"]}
    assert shards["non_block_keys"] == idx["non_block_keys"] == ["embed.weight"]


@pytest.mark.parametrize("branch", BRANCHES)
def test_held_pricing_reads_either_path_alike(tmp_path, branch):
    DTYPES = READERS[branch]
    held_blocks = importlib.import_module(f"neurobrix.{branch}.prism.zero3_window").held_blocks
    bp = _parser(branch)
    c = _container(tmp_path, HEADER, INDEX)
    half_f32 = lambda d: 0.5 if d == "float32" else 1.0        # a float32 weight held in float16
    assert (held_blocks(bp.parse_blocks(c, "model", DTYPES), half_f32)
            == held_blocks(bp.parse_blocks_from_index(c, "model", DTYPES), half_f32))
    assert held_blocks(bp.parse_blocks(c, "model", DTYPES), half_f32)["key_sizes"]["layers.0.w"] == 32


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("container", [None, SimpleNamespace(), SimpleNamespace(cache_path=None)])
def test_a_placement_without_a_cache_path_has_no_blocks(branch, container):
    DTYPES = READERS[branch]
    assert _parser(branch).parse_blocks(container, "model", DTYPES) == EMPTY


@pytest.mark.parametrize("branch", BRANCHES)
def test_an_unknown_or_missing_dtype_is_refused_by_name(tmp_path, branch):
    DTYPES = READERS[branch]
    bp = _parser(branch)
    c = _container(tmp_path, {"layers.0.w": {"dtype": "Q4_K", "shape": [4], "data_offsets": [0, 2]}},
                   {"tensors": {"layers.0.w": {"shape": [4], "size_bytes": 2}}})
    with pytest.raises(ValueError, match="Q4_K"):
        bp.parse_blocks(c, "model", DTYPES)
    with pytest.raises(ValueError, match="layers.0.w"):
        bp.parse_blocks_from_index(c, "model", DTYPES)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_solver_without_a_cache_path_has_no_blocks(branch):
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver()
    assert solver._parse_blocks(None, "model") == EMPTY


def test_both_readers_give_every_shared_dtype_the_same_name_and_width():
    """Every dtype the torch table carries that nbxtensor's table knows: one canonical name, one width."""
    from neurobrix.pytorch.torch_dtypes import _SAFETENSORS_TORCH_DTYPES, _TORCH_DTYPE_NAMES
    names = [n for n in _TORCH_DTYPE_NAMES if _nbx_knows(n)]
    assert {"float32", "bfloat16", "float16", "float8_e4m3fn", "int64", "uint8", "bool", "complex128"} <= set(names)
    for name in names:
        for spelling in (name, f"torch.{name}"):
            assert TORCH_DTYPES.canonical_name(spelling) == NBX_DTYPES.canonical_name(spelling), spelling
            assert TORCH_DTYPES.itemsize(spelling) == NBX_DTYPES.itemsize(spelling), spelling
    codes = [c for c in _SAFETENSORS_TORCH_DTYPES if _nbx_knows_code(c)]
    assert {"F32", "BF16", "F16", "F8_E4M3", "I64", "U8", "BOOL"} <= set(codes)
    for code in codes:
        assert TORCH_DTYPES.from_safetensors(code) == NBX_DTYPES.from_safetensors(code), code
        assert TORCH_DTYPES.itemsize(TORCH_DTYPES.from_safetensors(code)) == NBX_DTYPES.itemsize(
            NBX_DTYPES.from_safetensors(code)), code
    from nbxtensor.dtype.nbx_dtype import NBXDtype      # `held_dtype` hands the held widths an enum member
    for member in NBXDtype:
        assert TORCH_DTYPES.itemsize(member) == NBX_DTYPES.itemsize(member), member
        assert TORCH_DTYPES.canonical_name(member) == NBX_DTYPES.canonical_name(member), member


def test_the_pytorch_solver_hands_its_own_reader_to_the_parse_and_the_held_widths(tmp_path, monkeypatch):
    """R34: the PyTorch solver reads stored and held widths with `torch_dtypes`, never nbxtensor's reader."""
    solver_mod = importlib.import_module("neurobrix.pytorch.prism.solver")
    pt_bp = _parser("pytorch")
    handed = []
    for fn in ("parse_blocks", "parse_blocks_from_index"):
        monkeypatch.setattr(pt_bp, fn, lambda c, n, dtypes, _fn=fn: handed.append((_fn, dtypes)) or EMPTY)
    solver = solver_mod.PrismSolver()
    solver._parse_blocks(SimpleNamespace(has_preloaded_plan_metadata=False), "model")
    solver._parse_blocks(SimpleNamespace(has_preloaded_plan_metadata=True), "model")
    assert handed == [("parse_blocks", TORCH_DTYPES), ("parse_blocks_from_index", TORCH_DTYPES)]
    monkeypatch.undo()

    class Refused:
        def __getattr__(self, name):
            raise AssertionError(f"R34: the PyTorch solver read nbxtensor's dtype reader ({name})")

    c = _container(tmp_path, HEADER, INDEX)
    parsed = pt_bp.parse_blocks(c, "model", TORCH_DTYPES)
    monkeypatch.setattr(solver_mod, "library_widths", Refused)        # any read of the library widths refused
    solver = solver_mod.PrismSolver()
    monkeypatch.setattr(solver, "_parse_blocks", lambda _c, _n: parsed)
    monkeypatch.setattr(solver, "_run_dtype", lambda _n: "float16")
    held = solver._zero3_blocks(c, "model")
    assert held["key_sizes"] == {"layers.0.w": 32, "layers.1.w": 32, "embed.weight": 64}
