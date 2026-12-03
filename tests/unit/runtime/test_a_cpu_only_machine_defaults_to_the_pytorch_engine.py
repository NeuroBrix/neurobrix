"""A machine with no GPU runs the PyTorch engine by default, setup installs its CPU build, and an explicit Triton request
stops by name: the Triton branch computes on a device (its CPU backend, triton-cpu, is a separate package).

Found by the Linux RC (Studio 0.1.3 on Ubuntu 22.04, CPU only, 2026-12-03): `neurobrix setup` resolved "CPU (cpu) ->
Triton zero-Torch branch ready (no PyTorch install needed)" and installed nothing, the serve defaulted to the Triton
engine, and the first model start ended "ZERO FALLBACK: no hardware profile with a device": no answer at all. A GPU
machine keeps the Triton default. "A GPU in sight" is the library's answer, asked as `neurobrix doctor` asks it."""
import types

import pytest

from neurobrix.core.runtime import engines
from neurobrix.core.runtime.setup_resolver import (
    TRITON_NEEDS_A_DEVICE,
    DetectedDevice,
    HardwareProbe,
    resolve_runtime_plan,
)

#: the cached question itself, kept before any test replaces it (its cache is cleared around each test)
REAL_HAS_ACCELERATOR = engines._has_accelerator
CPU = DetectedDevice(vendor="cpu", name="CPU", arch="cpu")
V100 = DetectedDevice(vendor="nvidia", name="Tesla V100-SXM2-16GB", arch="sm_70", driver_version="570.86", memory_mb=16384)


def _probe(*devices):
    return HardwareProbe(os_name="linux", machine="x86_64", python_version="3.12", devices=tuple(devices))


@pytest.mark.parametrize("requested", [None, "auto"])
def test_setup_on_a_cpu_only_machine_installs_the_pytorch_cpu_build(requested):
    plan = resolve_runtime_plan(_probe(CPU), requested_branch=requested)
    assert plan.target_branch == "pytorch", plan
    assert plan.action == "install_pytorch", plan
    assert plan.build_tag == "cpu" and plan.backend == "cpu", plan
    assert "triton" not in plan.summary_line.lower(), plan.summary_line


def test_an_explicit_triton_setup_on_a_cpu_only_machine_stops_by_name():
    plan = resolve_runtime_plan(_probe(CPU), requested_branch="triton")
    assert plan.action == "refused"
    assert plan.refusal_reason == TRITON_NEEDS_A_DEVICE
    assert "--branch pytorch" in (plan.remedy or "")


def test_an_explicit_pytorch_setup_on_a_cpu_only_machine_is_the_cpu_build():
    plan = resolve_runtime_plan(_probe(CPU), requested_branch="pytorch")
    assert plan.target_branch == "pytorch" and plan.build_tag == "cpu", plan


def test_a_gpu_machine_keeps_the_triton_default():
    plan = resolve_runtime_plan(_probe(V100))
    assert plan.target_branch == "triton" and plan.action == "triton_ready", plan


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(engines.sys, "platform", "linux")
    REAL_HAS_ACCELERATOR.cache_clear()
    yield
    REAL_HAS_ACCELERATOR.cache_clear()


def test_the_default_engine_without_a_gpu_is_the_pytorch_engine_and_says_why(linux, monkeypatch):
    monkeypatch.setattr(engines, "_has_accelerator", lambda: False)
    mode, said = engines.default_mode()
    assert mode == "compiled"
    assert "without a GPU" in said


def test_the_default_engine_with_a_gpu_stays_triton(linux, monkeypatch):
    monkeypatch.setattr(engines, "_has_accelerator", lambda: True)
    assert engines.default_mode()[0] == "triton"


def _library(monkeypatch, *, backend_raises=False, count=None, count_raises=False):
    """The library's answer `_has_accelerator` reads: the devices its GPU runtime counts (no runtime raises too)."""
    import nbxtensor

    def counted():
        if backend_raises:
            raise RuntimeError("No GPU runtime found (tried CUDA, ROCm/HIP, Level Zero and Metal).")
        if count_raises:
            raise RuntimeError("cudaGetDeviceCount failed rc=100 (no CUDA-capable device)")
        return count

    monkeypatch.setattr(nbxtensor, "device", types.SimpleNamespace(count=counted))


def test_no_gpu_runtime_is_no_gpu(linux, monkeypatch):
    _library(monkeypatch, backend_raises=True)
    assert REAL_HAS_ACCELERATOR() is False


def test_a_runtime_that_refuses_to_count_hidden_cards_is_no_gpu(linux, monkeypatch):
    _library(monkeypatch, count_raises=True)
    assert REAL_HAS_ACCELERATOR() is False


def test_a_runtime_that_counts_no_device_is_no_gpu(linux, monkeypatch):
    _library(monkeypatch, count=0)
    assert REAL_HAS_ACCELERATOR() is False


def test_a_counted_device_is_a_gpu(linux, monkeypatch):
    _library(monkeypatch, count=2)
    assert REAL_HAS_ACCELERATOR() is True


def test_serve_with_an_explicit_triton_mode_stops_with_the_backend_refusal(monkeypatch, capsys):
    # the same gate `run` takes (engine_choice.triton_backend_refusal): on a CPU-only machine without triton-cpu, the
    # library's refusal by name, before anything is loaded
    from neurobrix.cli.commands import serve
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal",
                        lambda: "neurobrix run --triton (or --triton-sequential) on a CPU-only device requires ...")
    args = types.SimpleNamespace(triton=True, compiled=False, sequential=False, triton_sequential=False)
    with pytest.raises(SystemExit) as stopped:
        serve._resolve_serve_mode(args)
    assert stopped.value.code == 1
