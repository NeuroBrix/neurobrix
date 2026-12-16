"""Value-sourced symbol binding (::val_-1 negative index and OOB refusal) on unified SymbolResolver."""

import numpy as np
import pytest

from neurobrix.core.runtime.symbols import ShapeResolutionError, SymbolResolver


def test_binder_parses_negative_val_index():
    ctx = {"symbols": {"s9": {"name": "rope_len", "source": "input::position_ids::val_-1"}}}
    r = SymbolResolver(ctx)
    r.bind_from_inputs({"input::position_ids": np.array([[0, 1, 2, 17]], dtype=np.int64)})
    assert r.resolve("s9") == 17


def test_binder_rejects_out_of_range_negative_index():
    ctx = {"symbols": {"s9": {"name": "rope_len", "source": "input::position_ids::val_-5"}}}
    r = SymbolResolver(ctx)
    with pytest.raises(ShapeResolutionError):
        r.bind_from_inputs({"input::position_ids": np.array([[0, 1, 2]], dtype=np.int64)})
