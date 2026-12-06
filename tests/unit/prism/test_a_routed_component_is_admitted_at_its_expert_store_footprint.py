"""zero3 admission (`_place_component`'s Strategy 3 and `_try_zero3`, both Prism twins) charges a component's
activations and the device figure its pass needs: the block window — or, for a routed component the grant can serve as
an expert store (`_zero3_resident_budgets`: its dense part resident, the widest `top_k` experts in a cache, no block
streamed) in the room beside its activations (`expert_store_takes`), that store's floor. A routed component whose full window overflows the card
was rejected before the grant could convert it: 3 000 MB usable, 500 MB of activations and five 4 000 MB routed blocks
(an 8 000 MB window) left zero3, while its store (a 500 MB dense part, two 100 MB experts) fits.

What each test would do if the code were wrong: the routed component is charged its full window (red); a component
that is not routed loses its window charge (red)."""
from __future__ import annotations

import importlib
import inspect
from types import SimpleNamespace as NS

import pytest

MB = 1024 * 1024
BRANCHES = ("pytorch", "triton")


def _blocks(n=5, block_mb=4000.0):
    return {"blocks": {i: [f"b.{i}"] for i in range(n)}, "block_sizes": {i: block_mb for i in range(n)},
            "non_block_keys": [], "key_sizes": {f"b.{i}": int(block_mb * MB) for i in range(n)},
            "key_dtypes": {f"b.{i}": "float16" for i in range(n)}}


def _solver(branch, routed: bool):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = mod.PrismSolver()
    s._mode = "triton" if branch == "triton" else "compiled"
    s._component_dtypes = {"moe": "float16"}
    s._parse_blocks = lambda c, n: _blocks()
    layers = [NS(stacked=False, top_k=2, expert_bytes=int(100 * MB), n_experts=40, block=i) for i in range(5)]
    s._expert_topology = {"moe": NS(layers=layers, routed_bytes=int(20000 * MB))} if routed else {}
    return s, mod


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_routed_component_is_charged_its_expert_store_floor(branch):
    s, _ = _solver(branch, routed=True)
    zw = importlib.import_module(f"neurobrix.{branch}.prism.zero3_window")
    charged = zw.zero3_admission_mb(s._zero3_window_mb(None, "moe"), s._expert_store_floor("moe", 20500.0, 1.0),
                                    3000.0 - 500.0, 20500.0)
    assert charged == pytest.approx(500.0 + 200.0)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_component_that_is_not_routed_keeps_its_window(branch):
    s, _ = _solver(branch, routed=False)
    zw = importlib.import_module(f"neurobrix.{branch}.prism.zero3_window")
    charged = zw.zero3_admission_mb(s._zero3_window_mb(None, "moe"), s._expert_store_floor("moe", 20500.0, 1.0),
                                    3000.0 - 500.0, 20500.0)
    assert charged == pytest.approx(8000.0)


@pytest.mark.parametrize("branch", BRANCHES)
def test_both_admissions_read_it(branch):
    _, mod = _solver(branch, routed=False)
    for fn in (mod.PrismSolver._place_component, mod.PrismSolver._try_zero3):
        src = inspect.getsource(fn)
        assert "zero3_admission_mb(self._zero3_window_mb(container, comp_name), self._expert_store_floor(" in src, fn
