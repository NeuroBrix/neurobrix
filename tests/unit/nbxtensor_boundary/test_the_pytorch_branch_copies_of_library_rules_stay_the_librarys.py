"""The PyTorch branch never imports nbxtensor (red line R34), so where it needs a rule the library already holds it
keeps its own copy. A copy is only safe while it stays the library's: each cell here reads one copy and its library
original and fails the day either side changes alone. The slimming scan reads this file as the drift test that holds
each pair (`tools/engine_slim_scan.py`, R34 TWIN).

Two kinds of cell: the rules a caller can feed are run on both sides with the same inputs and compared; the copies a
caller cannot reach alone (a nested helper, a proxy's constructor) are compared by their normalised body, the reading
the scan itself uses to call two definitions the same."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import struct
from pathlib import Path

import numpy as np
import pytest

import nbxtensor.host_ops
import nbxtensor.io.direct
import nbxtensor.nn.functional
import nbxtensor.tuning
import neurobrix.pytorch.core.io.direct_safetensors
import neurobrix.pytorch.core.module.tiling_engine
import neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch
import neurobrix.pytorch.kernels.ops.residual_chain_torch
import neurobrix.pytorch.kernels.ops.tiles_torch
import neurobrix.pytorch.kv_host_tier

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("engine_slim_scan", REPO / "tools" / "engine_slim_scan.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

LIB_F = nbxtensor.nn.functional
LIB_DIRECT = nbxtensor.io.direct
ENG_DIRECT = neurobrix.pytorch.core.io.direct_safetensors

#: (the PyTorch copy: module, dotted path of the definition) -> (the library public object, dotted path)
BODY_PAIRS = [
    ((neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch, "FusionUpsampleProxy.__repr__"),
     (nbxtensor.tuning.FusionUpsampleProxy, "FusionUpsampleProxy.__repr__")),
    ((neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch, "make_upsample_proxy_interceptor"),
     (nbxtensor.tuning.FusionUpsampleProxy, "make_upsample_proxy_interceptor")),
    ((neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch, "make_upsample_proxy_interceptor._proxy"),
     (nbxtensor.tuning.FusionUpsampleProxy, "make_upsample_proxy_interceptor._proxy")),
    ((neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch, "pair"),
     (nbxtensor.tuning.FusionUpsampleProxy, "pair")),
    ((neurobrix.pytorch.kernels.ops.residual_chain_torch, "ChainSentinel.__init__"),
     (nbxtensor.tuning.ChainSentinel, "ChainSentinel.__init__")),
    ((neurobrix.pytorch.kernels.ops.residual_chain_torch, "_arg_ints"),
     (nbxtensor.tuning.ChainSentinel, "*._get_list")),
    ((neurobrix.pytorch.kernels.ops.tiles_torch, "TileBlend.__init__"),
     (nbxtensor.tuning.TileBlend, "TileBlend.__init__")),
    ((neurobrix.pytorch.kv_host_tier, "_host_decode_partial._one"),
     (nbxtensor.host_ops.host_decode_partial, "_walk.one")),
]


def _source_tree(owner, dotted: str):
    """Parse `owner`'s source file; if `owner` is a public thin wrapper whose body delegates to a library module,
    follow that delegation to the file holding `dotted`."""
    path = Path(inspect.getsourcefile(owner))
    tree = ast.parse(path.read_text())
    head = dotted.split(".", 1)[0]
    if head != "*" and not any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == head for n in ast.walk(tree)):
        for n in ast.walk(ast.parse(inspect.getsource(owner))):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("nbxtensor."):
                spec = importlib.util.find_spec(n.module)
                if spec and spec.origin:
                    return ast.parse(Path(spec.origin).read_text())
    return tree


def _definition(owner, dotted: str):
    """The function node at `dotted` in `owner`'s source: `A.b` walks class A then b; `*.b` is the one function
    named b anywhere in the file (a helper nested inside a long method)."""
    tree = _source_tree(owner, dotted)
    head, *rest = dotted.split(".")
    if head == "*":
        found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == rest[0]]
        assert len(found) == 1, f"{owner.__name__}: {len(found)} functions named {rest[0]}"
        return found[0]
    node = tree
    for name in dotted.split("."):
        node = next(n for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    return node


@pytest.mark.parametrize("copy,original", BODY_PAIRS, ids=[c[1] for c, _ in BODY_PAIRS])
def test_each_copy_has_its_library_originals_body(copy, original):
    mine, theirs = _definition(*copy), _definition(*original)
    assert S.fact_body_key(mine) == S.fact_body_key(theirs), (
        f"{copy[0].__name__}.{copy[1]} no longer reads as {original[0].__name__}.{original[1]}: change both, "
        f"or say in the copy why the PyTorch branch differs")


@pytest.mark.parametrize("extent", [1, 7, 64, 65, 100, 513])
@pytest.mark.parametrize("tile,stride", [(8, 8), (16, 12), (64, 48), (128, 96)])
def test_the_tile_starts_are_the_librarys(extent, tile, stride):
    positions = neurobrix.pytorch.core.module.tiling_engine.TilingEngine._compute_axis_positions(extent, tile, stride)
    assert positions == list(LIB_F.tile_starts(extent, tile, stride))


def _shard(path: Path, sizes, skipped=()):
    """A safetensors file holding one uint8 tensor per size, in order and back to back; the keys returned leave out
    the indices in `skipped`, so each skipped tensor is a gap of its size between two wanted ones."""
    hdr, off = {}, 0
    for i, n in enumerate(sizes):
        hdr[f"t{i}"] = {"dtype": "U8", "shape": [n], "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + bytes(off))
    return [f"t{i}" for i in range(len(sizes)) if i not in skipped]


GAP = LIB_DIRECT.MERGE_GAP
#: tensor sizes and the indices left out: gaps of 0, exactly the merge gap, one byte past it, and one byte short
SHARD = ([10, 0, 300, GAP, 4096, GAP + 1, 7, GAP - 1, 5000, 1], {3, 5, 7})


def test_the_pytorch_copy_merges_across_the_librarys_gap():
    assert ENG_DIRECT._MERGE_GAP == LIB_DIRECT.MERGE_GAP


@pytest.mark.parametrize("max_run", [1, 100, 4096, 1 << 20, 1 << 22])
def test_the_runs_a_read_coalesces_are_the_librarys(tmp_path, max_run):
    keys = _shard(tmp_path / "s.safetensors", *SHARD)
    mine = ENG_DIRECT.coalesce(ENG_DIRECT.ShardLayout(str(tmp_path / "s.safetensors")), keys, max_run)
    theirs = LIB_DIRECT.coalesce(LIB_DIRECT.ShardLayout(str(tmp_path / "s.safetensors")), keys, max_run)
    assert [(r.begin, r.end, list(r.keys)) for r in mine] == [(r.begin, r.end, list(r.keys)) for r in theirs]
    if max_run >= 1 << 20:      # the boundary is read: a gap of exactly MERGE_GAP merges, one byte more splits
        assert len(theirs) == 2


@pytest.mark.parametrize("scores_bytes", [None, 4096])
def test_the_host_decode_partial_is_the_librarys(scores_bytes):
    rng = np.random.default_rng(0)
    heads, kv_heads, cap, d = 8, 2, 96, 16
    q = rng.standard_normal((heads, d), dtype=np.float32)
    k = rng.standard_normal((kv_heads, cap, d), dtype=np.float32)
    v = rng.standard_normal((kv_heads, cap, d), dtype=np.float32)
    rest = (80, heads // kv_heads, d ** -0.5, scores_bytes)
    mine = neurobrix.pytorch.kv_host_tier._host_decode_partial(q, lambda a, b: (k[:, a:b], v[:, a:b]), kv_heads, d, *rest)
    theirs = nbxtensor.host_ops.host_decode_partial(q, k, v, *rest)
    assert len(mine) == len(theirs) == 3                 # (acc, m, l), the contract both answer
    for a, b in zip(mine, theirs):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)
