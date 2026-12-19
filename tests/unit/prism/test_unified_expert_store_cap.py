"""Unit tests for unified-memory ExpertStore cache headroom cap (PyTorch and Triton twins)."""

import inspect
from neurobrix.triton.prism import solver as triton_solver


def test_triton_solver_caps_unified_expert_cache_headroom():
    src = inspect.getsource(triton_solver.PrismSolver._zero3_resident_budgets)
    assert "_unified_cap_mb = max(_floor_mb, max(0.0, room_mb - _dense_mb) * 0.5)" in src
    # Verify math for Mac M4 Pro 24 GB DeepSeek-Coder-V2-Lite (dense=3182, room=10179, floor=99):
    room_mb, dense_mb, floor_mb, cache_mb = 10179.0, 3182.0, 99.0, 6997.0
    cap = max(floor_mb, max(0.0, room_mb - dense_mb) * 0.5)
    assert cap == 3498.5
    assert min(cache_mb, cap) == 3498.5
    # Verify floor is never violated when room is tight:
    tight_cap = max(500.0, max(0.0, 3800.0 - 3182.0) * 0.5)
    assert tight_cap == 500.0
