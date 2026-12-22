"""What the engine's MoE tables stand on under Metal: an address read under a pin whose lifetime is the table's.

The tables themselves are judged through the engine's own entry (`execute_moe_fused` against the fp64 oracle, by
test_the_fused_moe_reads_a_transposed_stacked_slab): built from unpinned addresses they read as silent zeros.
"""
from __future__ import annotations

import numpy as np
import pytest

triton = pytest.importorskip("triton")

from nbxtensor import Tensor  # noqa: E402


def _metal_or_skip():
    try:
        from nbxtensor.backend.runtime import gpu_backend
        if gpu_backend() != "metal":
            pytest.skip("the pinned-table contract is this driver's")
        from nbxtensor.backend import triton_ext_driver as d
        return d
    except Exception:
        pytest.skip("no Metal backend the engine can resolve")


def test_the_capability_answers_from_the_selected_driver():
    _metal_or_skip()
    from nbxtensor.backend.capabilities import backend_loads_pointers_from_memory
    from nbxtensor.backend.metal_backend import selected_metal_backend
    assert selected_metal_backend() == "triton_ext"
    assert backend_loads_pointers_from_memory() is True, (
        "on triton_ext the capability must now say True - the refusal in "
        "execute_moe_fused lifts through this door and no other")


def test_an_address_without_a_pin_is_refused_not_guessed():
    drv = _metal_or_skip()
    t = Tensor.from_numpy(np.zeros(16, dtype=np.float32))
    with pytest.raises(RuntimeError, match="not under any pinned_addresses"):
        drv.pinned_gpu_address(t.data_ptr())


def test_the_pinned_authority_reads_across_command_buffers():
    """The decisive arm the capture design failed: a D2H sync between the
    table build and the read splits them into different command buffers,
    and an address from a transient wrap then reads zeros. The pin's
    kept-wrap authority (a pinned lifetime) must survive exactly this."""
    drv = _metal_or_skip()
    import triton
    import triton.language as tl
    from nbxtensor.backend.launcher import launch

    @triton.jit
    def _read_first(table_ptr, out_ptr, E: tl.constexpr):
        e = tl.arange(0, E)
        a = tl.load(table_ptr + e)
        p = tl.cast(a, tl.pointer_type(tl.float32), bitcast=True)
        tl.store(out_ptr + e, tl.load(p))

    vals = np.zeros((8, 64, 32), dtype=np.float32)
    for e in range(8):
        vals[e, 0, 0] = 100.0 + e
    W = Tensor.from_numpy(vals)
    views = [W.select(0, e) for e in range(8)]
    with drv.pinned_addresses(*views):
        tab = Tensor.from_numpy(np.array(
            [drv.pinned_gpu_address(v.data_ptr()) for v in views],
            dtype=np.int64))
        # force a command-buffer boundary between build and read
        _ = tab.numpy()
        out = Tensor.from_numpy(np.zeros(8, dtype=np.float32))
        launch(_read_first, (1,), tab, out, E=8)
        got = out.numpy()
    assert list(got) == [100.0 + e for e in range(8)], got


def test_the_resolver_slices_stacked_experts_by_the_built_law():
    """gate = rows 0:F of W_in[e], up = rows F:2F, down = W_out[e] - the
    exact halves the built granite block splits at (aten.split at F on
    the mm output's last dim)."""
    from neurobrix.core.runtime.graph.moe_fusion import expert_weight_lists
    E, F, H = 4, 3, 5
    w_in = Tensor.from_numpy(
        np.arange(E * 2 * F * H, dtype=np.float32).reshape(E, 2 * F, H))
    w_out = Tensor.from_numpy(
        np.arange(E * H * F, dtype=np.float32).reshape(E, H, F) * -1.0)
    attrs = {"stacked_experts": {"input_linear_tid": "in", "output_linear_tid": "out",
                                 "ffn_dim": F, "input_linear_in_axis": 1,
                                 "gate_offset": 0, "output_linear_in_axis": 1},
             "num_experts": E,
             "expert_gate_weight_ids": [], "expert_up_weight_ids": [],
             "expert_down_weight_ids": []}
    lut = {"in": w_in, "out": w_out}
    g, u, d = expert_weight_lists(attrs, lut.get)
    for e in range(E):
        base = w_in.numpy()[e]
        assert np.array_equal(g[e].numpy(), base[:F]), f"gate half, expert {e}"
        assert np.array_equal(u[e].numpy(), base[F:]), f"up half, expert {e}"
        assert np.array_equal(d[e].numpy(), w_out.numpy()[e]), f"down, expert {e}"
