"""The PyTorch branch's tiling sizes and page bookkeeping are the library's, value for value and result for result.

The PyTorch branch never reaches the library (red line R34): its planner and its runtime cut with their own sizes
(`neurobrix/pytorch/tiling_sizes.py`, values in `neurobrix/pytorch/tiling.yml`) and page their KV cache with their own
bookkeeping (`neurobrix/pytorch/kv_pages.py`); the Triton branch reads `nbxtensor.ops.tiling_sizes` and
`nbxtensor.memory.pages`. A test may import both: this one holds them equal.

What each test would do if the twin drifted:
  1. a value of `pytorch/tiling.yml` that differs from the library's `tiling.yml` (or a key the library does not
     state) is named with both values;
  2. a public function of the twin with no grid here, or one the library does not define, is named (a new twin rule
     always comes with its drift grid);
  3. every function is called on its grid on both sides: one differing result names the function and its arguments;
  4. the page pools and tables are driven through one script (grant, grow, reserve past the pool, free, an
     asynchronous release under a fence, a refused grant) and every observable state compared after every step.
"""
from __future__ import annotations

import pytest

from nbxtensor.memory import pages as LIB_PAGES
from nbxtensor.ops import tiling_policy
from nbxtensor.ops import tiling_sizes as LIB

from neurobrix.pytorch import kv_pages as PT_PAGES
from neurobrix.pytorch import tiling_sizes as PT

MB, GiB = 1024 ** 2, 1024 ** 3


# --- 1. every value -------------------------------------------------------------------------------------------------

def _leaves(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _leaves(v, path + (k,))
    else:
        yield path, node


def _library_value(path):
    node = tiling_policy.tiling_table()
    for key in path:
        assert isinstance(node, dict) and key in node, f"the library's tiling.yml states no {'.'.join(path)}"
        node = node[key]
    return node


def test_every_value_of_the_pytorch_table_is_the_librarys():
    leaves = list(_leaves(PT.tiling_table()))
    assert leaves, "the PyTorch branch's tiling table is empty"
    for path, value in leaves:
        if path == ("paged_kv", "page_tile_candidates"):
            assert tuple(value) == tuple(LIB.PAGED_DECODE_TILE_CANDIDATES), (value, LIB.PAGED_DECODE_TILE_CANDIDATES)
            continue
        assert value == _library_value(path), f"{'.'.join(path)}: PyTorch {value!r}, library {_library_value(path)!r}"


def test_the_page_tiles_are_the_librarys():
    assert PT.page_tile_candidates() == tuple(LIB.PAGED_DECODE_TILE_CANDIDATES)


# --- 2./3. every function on its grid --------------------------------------------------------------------------------

_CONV3D = [
    ([1, 128, 5, 64, 64], [128, 128, 3, 3, 3], 1, 1, 1),
    ([1, 256, 13, 240, 360], [256, 256, 3, 3, 3], 1, 1, 1),
    ([1, 128, 17, 480, 720], [512, 128, 3, 3, 3], 1, 1, 1),
    ([2, 64, 9, 1024, 1024], [64, 64, 1, 3, 3], [1, 2, 2], [0, 1, 1], 1),
    ([1, 16, 1, 64, 64], [16, 16, 3, 3, 3], 1, 0, 1),
    ([1, 128, 81, 480, 832], [128, 128, 3, 3, 3], [1, 1, 1], [1, 1, 1], [1, 1, 1]),
    ([1, 512, 21, 90, 160], [512, 512, 3, 3, 3], [2, 1, 1], [2, 1, 1], [1, 2, 2]),
]
_WIDTHS = [(2, 2), (4, 4), (2, 4), (4, 2)]

_CONV2D = [
    ([1, 64, 2048, 2048], [64, 64, 3, 3], 1, 1, 1),
    ([1, 128, 4096, 4096], [128, 128, 3, 3], [1, 1], [1, 1], [1, 1]),
    ([2, 64, 1024, 1536], [32, 64, 3, 3], 2, 1, 1),
    ([1, 3, 512, 512], [64, 3, 7, 7], 2, 3, 1),
    ([1, 256, 640, 480], [256, 256, 1, 1], 1, 0, 1),
    ([1, 64, 300, 301], [64, 64, 5, 5], [1, 1], [4, 4], [2, 2]),
]
_TILES = [1, 2, 3, 4, 8, 16, 64]

_SDPA = [(1, 1, 1, 1), (1, 8, 4096, 4096), (2, 16, 79200, 79200), (1, 32, 1024, 2048), (4, 24, 333, 7777),
         (1, 40, 16384, 16384)]
_BOUNDS = [0, 1, 4096, 64 * MB, 256 * MB, 2 * GiB, 1 << 40]
_ROW_BLOCKS = [0, 1, 16, 32, 128]

_CARDS = [0, 1, 4 * GiB, 16 * GiB, 18186 * MB, 32 * GiB, 80 * GiB]
_BYTES = [0, 1, 256 * MB, 1 * GiB, 1600000000, 3 * GiB, 8 * GiB, 64 * GiB, 1 << 40]


def _grid():
    """{function name: [argument tuples]} — every public function of the PyTorch twin."""
    g = {
        "tiling_table": [()],
        "page_tile_candidates": [()],
        "conv3d_chunk_bytes": [()],
        "conv2d_band_bytes": [()],
        "conv3d_need": [c + w for c in _CONV3D for w in _WIDTHS],
        "conv3d_one_shot_peak": [c + w for c in _CONV3D for w in _WIDTHS],
        "chunk_frames": [(f,) for f in [0, 1, 1000, 10 ** 8, 2 ** 31, 2 ** 40]],
        "tiled_conv2d_bands": [(ih, oh, kh, sh, dh, ph, tf)
                               for ih, oh, kh, sh, dh, ph in [(2048, 2048, 3, 1, 1, 1), (1024, 512, 3, 2, 1, 1),
                                                              (512, 256, 7, 2, 1, 3), (300, 292, 5, 1, 2, 4),
                                                              (17, 17, 3, 1, 1, 1), (640, 640, 1, 1, 1, 0)]
                               for tf in _TILES],
        "tiled_conv2d_band_bytes": [c + (tf,) + w for c in _CONV2D for tf in _TILES for w in _WIDTHS],
        "sdpa_scores_bytes": list(_SDPA),
        "sdpa_chunk_plan": [(bound,) + s + (blk,) for bound in _BOUNDS for s in _SDPA for blk in _ROW_BLOCKS],
        "op_budget_fraction": [()],
        "op_budget_bytes": [(c, r) for c in _CARDS for r in [0, 1, 2 * GiB, 40 * GiB]],
        "conv_band_factor": [(t, k, c) for t in _BYTES for k in [0, 1 * GiB, 6 * GiB] for c in _CARDS if c],
        "upsample_overflows": [(b, c) for b in _BYTES for c in _CARDS],
        "rms_norm_overflows": [(b, c) for b in _BYTES for c in _CARDS],
        "rms_norm_band_factor": [(b, c) for b in _BYTES for c in _CARDS if c],
        "residual_chain_band_factor": [(b,) for b in _BYTES],
        "residual_chain_min_base_bytes_fp32": [()],
        "spatial_halo": [(e,) for e in [0, 1, 7, 8, 31, 32, 64, 128, 1000, 4096]],
        "spatial_overlap": [(e,) for e in [0, 1, 7, 8, 31, 32, 64, 128, 1000, 4096]],
        "temporal_halo": [(t,) for t in [0, 1, 3, 4, 5, 8, 13, 16, 81]],
        "inplace_min_bytes": [()],
    }
    return g


#: the twin's functions whose library name differs, and how the library is asked
_LIBRARY_CALL = {
    "tiling_table": lambda: tiling_policy.tiling_table(),
    "page_tile_candidates": lambda: tuple(LIB.PAGED_DECODE_TILE_CANDIDATES),
}


def _public_functions(module):
    return {n for n, v in vars(module).items()
            if callable(v) and not n.startswith("_") and getattr(v, "__module__", None) == module.__name__}


def test_every_function_of_the_twin_has_its_drift_grid_and_a_library_original():
    twin = _public_functions(PT)
    assert twin == set(_grid()), (f"without a drift grid: {sorted(twin - set(_grid()))}; "
                                  f"a grid for no function: {sorted(set(_grid()) - twin)}")
    library = _public_functions(LIB)
    assert not (twin - library - set(_LIBRARY_CALL)), f"rules the library does not have: {sorted(twin - library)}"


@pytest.mark.parametrize("name", sorted(_grid()))
def test_every_result_is_the_librarys(name):
    ours = getattr(PT, name)
    theirs = _LIBRARY_CALL.get(name) or getattr(LIB, name)
    cases = _grid()[name]
    if name == "tiling_table":
        return          # the values: test_every_value_of_the_pytorch_table_is_the_librarys
    for args in cases:
        a = _outcome(ours, args)
        b = _outcome(theirs, args)
        assert a == b, f"{name}{args}: PyTorch {a!r}, library {b!r}"


def _said(step):
    """A page step's result, or the words of its refusal (the compiled cache's refusal is a RuntimeError; nothing
    catches the library's StateExhausted by its type on that path)."""
    try:
        return ("value", step())
    except RuntimeError as exc:
        return ("raised", str(exc))
    except ValueError as exc:
        return ("refused", str(exc))


def _outcome(fn, args):
    try:
        return ("value", fn(*args))
    except Exception as exc:        # a refusal is a result too: the same refusal on both sides
        return ("raised", type(exc).__name__)


# --- 4. the page bookkeeping -----------------------------------------------------------------------------------------

def _state(pool, tables):
    return (pool.num_pages, pool.tokens_per_page, pool.async_release, pool.free_pages, list(pool._free),
            list(pool._refs), list(pool._pending), pool._completed_fence,
            [(list(t.pages), t.length) for t in tables])


def _script(m, async_release):
    """One run of the compiled cache's calls on module `m`'s pages; the state after every step."""
    out = []
    pool = m.PagePool(3, 16, async_release)
    tables = [m.PageTable(pool), m.PageTable(pool)]
    out.append(_state(pool, tables))
    steps = [
        lambda: tables[0].reserve(17),
        lambda: tables[1].reserve(1),
        lambda: tables[0].reserve(20),                     # within its pages: grants nothing
        lambda: tables[1].reserve(40),                     # past the pool: refused, granting nothing
        lambda: pool.grow(4),
        lambda: tables[1].reserve(40),
        lambda: tables[0].free(7) if async_release else tables[0].free(),
        lambda: pool.fence_completed(3),
        lambda: pool.fence_completed(7),
        lambda: tables[0].reserve(64),
        lambda: tables[1].free(9) if async_release else tables[1].free(),
        lambda: tables[1].free(),                          # nothing held: nothing released
        lambda: pool.grow(0),                              # refused by name
        lambda: m.PagePool(0, 16, async_release),          # refused by name
    ]
    for step in steps:
        out.append(_said(step))
        out.append(_state(pool, tables))
    return out


@pytest.mark.parametrize("async_release", [False, True])
def test_the_compiled_pages_behave_as_the_librarys(async_release):
    ours, theirs = _script(PT_PAGES, async_release), _script(LIB_PAGES, async_release)
    assert len(ours) == len(theirs)
    for i, (a, b) in enumerate(zip(ours, theirs)):
        assert a == b, f"step {i}: PyTorch {a!r}, library {b!r}"


def test_an_exhausted_pool_is_refused_with_the_librarys_words():
    def words(m):
        pool = m.PagePool(1, 8, False)
        m.PageTable(pool).reserve(8)
        with pytest.raises(RuntimeError) as e:
            m.PageTable(pool).reserve(1)
        return str(e.value)
    assert words(PT_PAGES) == words(LIB_PAGES)


def test_an_asynchronous_release_without_a_fence_is_refused_on_both():
    for m in (PT_PAGES, LIB_PAGES):
        pool = m.PagePool(1, 8, True)
        t = m.PageTable(pool)
        t.reserve(1)
        with pytest.raises(RuntimeError, match="without a fence"):
            t.free()


def test_the_grid_is_wide():
    """The grids are not a sample of one: every function is asked on more than a handful of cases where it takes any."""
    for name, cases in _grid().items():
        assert cases, name
        if cases != [()]:
            assert len(cases) >= 6, (name, len(cases))
