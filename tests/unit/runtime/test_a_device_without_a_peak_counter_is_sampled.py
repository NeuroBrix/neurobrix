"""A device whose runtime keeps no peak counter (Apple's MPS answers only what its driver holds NOW) has its peak read
through the run by a sampler, so the native [Peak] of a Metal run is a figure, never "na" (rule 3; every native Metal
cell of 2026-10-27 wrote none). No card: the driver is a function here."""
import time

from nbxtensor.memory.peak_sampler import PeakSampler
from neurobrix.pytorch.core.device_utils import SampledDevicePeak


def test_the_sampler_keeps_the_largest_reading_of_the_span():
    seq = iter([100, 300, 900, 200] + [50] * 10_000)
    s = SampledDevicePeak(lambda: next(seq), period_s=0.0005).start()
    time.sleep(0.05)
    assert s.stop() == 900


def test_the_pytorch_branch_sampler_reads_as_the_librarys():
    """The PyTorch branch never imports nbxtensor (red line R34), so it keeps its own copy of the library's sampler:
    fed the same readings, both keep the same peak and the same cache figures. A copy that drifts (a reading skipped,
    the cache peak not kept) is red here."""
    def readings():
        it = iter([100, 300, 900, 200] + [50] * 10_000)
        cache = iter([10, 40, 20] + [5] * 10_000)
        return (lambda: next(it)), (lambda: next(cache))
    figures = []
    for cls in (SampledDevicePeak, PeakSampler):
        read, cache_read = readings()
        s = cls(read, period_s=0.0005, cache_read=cache_read).start()
        time.sleep(0.05)
        figures.append((s.stop(), s.cache_start, s.cache_peak))
    assert figures[0] == figures[1] == (900, 10, 40)


def test_the_native_peak_line_reads_the_sampler_where_cuda_is_absent(monkeypatch):
    from types import SimpleNamespace
    from neurobrix import branch_door
    from neurobrix.cli.commands import run
    # Since 0c2bf816f the peak is read by the PyTorch branch's run module, which binds torch at its import. Faking
    # sys.modules["torch"] around that first import left the cached module holding the fake for the rest of the
    # session (a later test's isinstance(x, torch.OutOfMemoryError) then failed), and since 4da205ede the import itself
    # fails under the fake (it reaches torch.nn). The module is imported with the real torch and only its own torch
    # name is faked, which monkeypatch restores.
    for mode in ("compiled", "sequential"):
        torch_run = branch_door.module("cli", "commands.run", mode=mode)
        monkeypatch.setattr(torch_run, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    sampler = SimpleNamespace(stop=lambda: 7 * 2**20)
    for mode in ("compiled", "sequential"):
        assert run.run_device_peak(mode, sampler) == 7 * 2**20
        assert run.run_device_peak(mode, None) is None
