"""The compiled engine on Apple's MPS records what its allocator's cache grows to during a model's run - the driver's
allocation less the allocator's live bytes (`torch.mps.driver_allocated_memory() - current_allocated_memory()`), the
"other allocations" of an MPS out-of-memory - as a measured fact per model (core/runtime/runtime_growth.py), under a
method of its own, so Prism prices the measured cache instead of a vendor constant (the Dell + Mac, 2026-11-08 14:50).

Why: mochi-1-preview native on the M4 Pro failed at its VAE's `pad_time` with "MPS allocated 11.97 GiB + other
4.71 GiB > 17.76 GiB" (RUN 78, 2026-11-08) while Prism held `compiled_private_reserve_mb` 3 900 for that cache.

No card: the driver and the allocator are functions here. What each cell would do if the code were wrong: a sampler that
keeps no cache peak, or keeps the last reading instead of the largest (red); a compiled record read under the Triton
method, or a Triton record read for the compiled engine (red); a run that never records it (red)."""
import time

import pytest

from neurobrix.pytorch.core.device_utils import SampledDevicePeak
from neurobrix.core.runtime import runtime_growth as RG


@pytest.fixture
def store(tmp_path, monkeypatch):
    from neurobrix.core.dtype import calibration
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path)
    return tmp_path


def test_the_sampler_keeps_the_largest_cache_and_the_reading_before_the_run():
    driver = iter([500] + [900] * 10_000)
    cache = iter([120, 300, 1800, 700] + [50] * 10_000)     # driver - live, as the run's allocator frees and caches
    s = SampledDevicePeak(lambda: next(driver), period_s=0.0005, cache_read=lambda: next(cache)).start()
    time.sleep(0.05)
    s.stop()
    assert s.cache_start == 120                       # read once at start, before the executor
    assert s.cache_peak == 1800                       # the largest seen over the span, not the last


def test_a_compiled_record_is_read_for_the_compiled_engine_only(store):
    assert RG.record("M", "compiled", "apple_silicon", {0: 120.0}, {0: 9300.0}) == 9180.0
    assert RG.load("M", "compiled", "apple_silicon") == 9180.0
    assert RG.load("M", "triton", "apple_silicon") is None
    RG.record("M", "triton", "volta", {0: 300.0}, {0: 1172.5})
    assert RG.load("M", "triton", "volta") == 872.5 and RG.load("M", "compiled", "volta") is None
    data = __import__("json").loads(RG.path("M", "compiled").read_text())
    assert data["apple_silicon"]["method"] == RG.METHODS["compiled"] != RG.METHODS["triton"]


def test_a_compiled_run_on_mps_records_its_cache_growth():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "cli" / "commands" / "run.py").read_text()
    assert '_record_compiled_growth(' in src
    assert src.count('_record_compiled_growth(') >= 3     # defined, after a run, and after a failed one


def test_unified_memory_freed_pool_buffers_are_not_double_counted_as_growth(store, tmp_path):
    """Multi-component unified-memory run (Wan2.1 scenario): text_encoder allocates 11.3 GB
    (driver=11.5 GB, live=11.3 GB) then frees its tensors before empty_cache() (driver=11.5 GB,
    live=0.2 GB). The freed recyclable pool buffers (11.3 GB) never coexist with the live peak;
    peak_excess must measure max(driver) - max(live) = 200 MB, not 11,300 MB."""
    from types import SimpleNamespace
    from neurobrix.cli.commands.run import _record_compiled_growth

    mb = 2 ** 20
    # Start: driver=100 MB, live=0 -> excess_start=100 MB
    # Peak component: driver=11500 MB, live=11300 MB -> concurrent excess=200 MB
    # After component free (before empty_cache): driver=11500 MB, live=200 MB
    # (old max(driver-live) would record 11300 MB and double-count the model against itself on run 2!)
    driver_seq = iter([100 * mb, 11500 * mb, 11500 * mb, 11500 * mb] + [11500 * mb] * 10_000)
    live_seq = iter([0, 11300 * mb, 200 * mb, 200 * mb] + [200 * mb] * 10_000)
    s = SampledDevicePeak(lambda: next(driver_seq), period_s=0.0005, live_read=lambda: next(live_seq)).start()
    time.sleep(0.05)
    hw = SimpleNamespace(devices=[SimpleNamespace(architecture="apple_m4_pro", has_unified_memory=True)])
    grown = _record_compiled_growth(s, tmp_path / "Wan2.1-T2V-1.3B", hw, stop=True)
    # peak_excess = 11500 - 11300 = 200 MB; start_excess = 100 MB -> growth = 100 MB (NOT 11200 MB!)
    assert grown == 100.0
    assert RG.load("Wan2.1-T2V-1.3B", "compiled", "apple_m4_pro") == 100.0
    # Run 2 unified budget (16149 MB free) minus 100 MB growth = 16049 MB >= 12934 MB text_encoder -> fits!
    assert (16149.0 - grown) >= 12934.0


def test_genuine_concurrent_mps_driver_overhead_is_preserved_and_blocks_oom(store, tmp_path):
    """Mochi-1-preview RUN 78 scenario: live=11970 MB while driver=16680 MB simultaneously at peak
    (4710 MB genuine concurrent driver overhead). peak_excess preserves the full 4710 MB so Run 2
    honestly accounts for it and refuses if the remaining budget is insufficient."""
    from types import SimpleNamespace
    from neurobrix.cli.commands.run import _record_compiled_growth

    mb = 2 ** 20
    driver_seq = iter([100 * mb, 16680 * mb, 16680 * mb] + [16680 * mb] * 10_000)
    live_seq = iter([0, 11970 * mb, 200 * mb] + [200 * mb] * 10_000)
    s = SampledDevicePeak(lambda: next(driver_seq), period_s=0.0005, live_read=lambda: next(live_seq)).start()
    time.sleep(0.05)
    hw = SimpleNamespace(devices=[SimpleNamespace(architecture="apple_m4_pro", has_unified_memory=True)])
    grown = _record_compiled_growth(s, tmp_path / "mochi-1-preview", hw, stop=True)
    # peak_excess = 16680 - 11970 = 4710 MB; start_excess = 100 MB -> growth = 4610 MB
    assert grown == 4610.0
    assert RG.load("mochi-1-preview", "compiled", "apple_m4_pro") == 4610.0
    # Genuine OOM budget check: 16149 - 4610 = 11539 MB < 11970 MB -> refuses honestly
    assert (16149.0 - grown) < 11970.0


def test_legacy_v1_compiled_mps_record_is_ignored_after_v2_method_bump(store):
    """Stale v1 records that double-counted freed MPS pool buffers are ignored by load()."""
    import json
    p_rec = RG.path("Wan2.1-VACE-1.3B", "compiled")
    p_rec.parent.mkdir(parents=True, exist_ok=True)
    p_rec.write_text(json.dumps({
        "apple_m4_pro": {
            "mb": 11329.0,
            "method": "mps-driver-less-current-allocated, largest sampled over the run less before the executor (v1, 2026-11-08)",
        }
    }), encoding="utf-8")
    assert RG.load("Wan2.1-VACE-1.3B", "compiled", "apple_m4_pro") is None


def test_peak_excess_read_is_atomic_while_sampler_thread_runs():
    """CodeRabbit PR #456 review: reading peak_excess during OOM recovery (stop=False) must
    never observe a torn (new peak, old live_peak) pair."""
    mb = 2 ** 20
    step = [0]

    def read_driver():
        step[0] += 1
        return (100 + step[0] * 10) * mb

    def read_live():
        return (step[0] * 10) * mb

    s = SampledDevicePeak(read_driver, period_s=0.0001, live_read=read_live).start()
    try:
        deadline = time.monotonic() + 0.5
        reads = 0
        while step[0] < 10 or reads < 500:
            # driver - live is always exactly 100 MB; a torn read would spike above 100 MB
            assert s.peak_excess == 100 * mb
            reads += 1
            if time.monotonic() > deadline:
                break
        assert step[0] >= 10, f"sampler thread did not advance (step={step[0]})"
    finally:
        s.stop()
