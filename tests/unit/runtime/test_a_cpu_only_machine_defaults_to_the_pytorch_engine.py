"""A machine with no GPU runs the PyTorch engine by default, setup installs its CPU build, and an explicit Triton request
stops by name: the Triton branch computes on a device (its CPU backend, triton-cpu, is a separate package).

Found by the Linux RC (Studio 0.1.3 on Ubuntu 22.04, CPU only, 2026-12-03): `neurobrix setup` resolved "CPU (cpu) ->
Triton zero-Torch branch ready (no PyTorch install needed)" and installed nothing, the serve defaulted to the Triton
engine, and the first model start ended "ZERO FALLBACK: no hardware profile with a device": no answer at all. A GPU
machine keeps the Triton default. "A GPU in sight" is setup's probe as this process sees it (CUDA_VISIBLE_DEVICES by
the engine's one rule), so setup and the default engine agree, and no GPU runtime is initialised to answer it."""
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


def test_a_gpu_in_sight_is_setups_probe_as_this_process_sees_it(linux, monkeypatch):
    # the same answer `neurobrix setup` installs for, and no GPU runtime initialised in the launcher (it forks the
    # serving daemon, which must be able to drive the GPU)
    import neurobrix.core.runtime.setup_resolver as sr
    monkeypatch.setattr(sr, "detect_hardware_fast", lambda *a, **k: _probe(CPU))
    assert REAL_HAS_ACCELERATOR() is False
    REAL_HAS_ACCELERATOR.cache_clear()
    monkeypatch.setattr(sr, "detect_hardware_fast", lambda *a, **k: _probe(V100))
    assert REAL_HAS_ACCELERATOR() is True


def _probed(monkeypatch, tmp_path, cards, mask, amd=(), idents=None):
    """setup's probe on a Linux machine whose NVML lists `cards` (and its AMD sysfs `amd`), read under
    CUDA_VISIBLE_DEVICES=`mask` (None: unset); `idents` what NVML says of each card's UUIDs, asked only for a UUID."""
    import neurobrix.core.runtime.setup_resolver as sr
    monkeypatch.setattr(sr, "_normalize_os", lambda *a: "linux")
    monkeypatch.setattr(sr.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(sr, "_probe_nvidia_nvml", lambda: list(cards))
    monkeypatch.setattr(sr, "_probe_amd_kfd_sysfs", lambda: list(amd))
    monkeypatch.setattr(sr, "nvidia_identifiers",
                        lambda: dict(idents) if idents is not None else pytest.fail("identifiers read for no UUID"),
                        raising=False)
    monkeypatch.setattr(sr, "_live_hw_stamp", lambda *a: "stamp")
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    return sr.detect_hardware_fast(force=True, cache_path=tmp_path / "probe.json")


@pytest.mark.parametrize("mask", ["", "-1", "5"])
def test_cards_hidden_by_cuda_visible_devices_leave_a_cpu_only_probe(monkeypatch, tmp_path, mask):
    # NVML ignores the variable; the probe applies the engine's one rule (core/runtime/device_visibility.py), so setup
    # plans the PyTorch CPU build where the runtime default is the PyTorch engine: both agree
    probe = _probed(monkeypatch, tmp_path, [V100], mask)
    assert probe.devices == (CPU,)
    plan = resolve_runtime_plan(probe)
    assert plan.target_branch == "pytorch" and plan.build_tag == "cpu", plan


def test_visible_cards_are_kept_in_the_order_the_variable_lists_them(monkeypatch, tmp_path):
    a = DetectedDevice(vendor="nvidia", name="A", arch="sm_70", memory_mb=16384)
    b = DetectedDevice(vendor="nvidia", name="B", arch="sm_70", memory_mb=32768)
    assert _probed(monkeypatch, tmp_path, [a, b], "1").devices == (b,)
    assert _probed(monkeypatch, tmp_path, [a, b], "1,0").devices == (b, a)
    assert _probed(monkeypatch, tmp_path, [a, b], None).devices == (a, b)


def test_the_cache_keeps_the_machine_and_each_read_applies_the_variable(monkeypatch, tmp_path):
    import neurobrix.core.runtime.setup_resolver as sr
    assert _probed(monkeypatch, tmp_path, [V100], "").devices == (CPU,)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert sr.detect_hardware_fast(cache_path=tmp_path / "probe.json").devices == (V100,)    # read from the cache


A = DetectedDevice(vendor="nvidia", name="A", arch="sm_70", memory_mb=16384)
B = DetectedDevice(vendor="nvidia", name="B", arch="sm_70", memory_mb=32768)
IDENTS = {0: ("GPU-aaaa0000-1111-2222-3333-444444444444",),
          1: ("GPU-bbbb0000-1111-2222-3333-444444444444", "MIG-cccc0000-1111-2222-3333-444444444444")}


@pytest.mark.parametrize("mask,seen", [
    ("GPU-bbbb0000-1111-2222-3333-444444444444", (B,)),
    ("GPU-bbbb", (B,)),                                   # a unique prefix, as CUDA accepts
    ("MIG-cccc0000-1111-2222-3333-444444444444", (B,)),   # a MIG instance: the card that holds it
    ("GPU-bbbb,0", (B,)),                                 # mixed forms: CUDA ends the list at the change (measured)
])
def test_a_card_named_by_uuid_is_the_one_setup_sees(monkeypatch, tmp_path, mask, seen):
    # a UUID mask once read as "no restriction": setup installed for every card while the run saw one
    assert _probed(monkeypatch, tmp_path, [A, B], mask, idents=IDENTS).devices == seen


@pytest.mark.parametrize("mask", ["GPU-ffff0000-0000-0000-0000-000000000000", "GPU-", "MIG-ffff"])
def test_a_uuid_naming_no_card_leaves_a_cpu_only_probe(monkeypatch, tmp_path, mask):
    # CUDA resolves nothing for it ("GPU-" alone is a prefix of both: ambiguous), so the PyTorch CPU build, as the run
    probe = _probed(monkeypatch, tmp_path, [A, B], mask, idents=IDENTS)
    assert probe.devices == (CPU,)
    assert resolve_runtime_plan(probe).build_tag == "cpu"


MI = DetectedDevice(vendor="amd", name="MI210", arch="gfx90a", memory_mb=65536)
MJ = DetectedDevice(vendor="amd", name="MI250", arch="gfx90a", memory_mb=65536)


@pytest.mark.parametrize("mask,seen", [("", (CPU,)), ("1", (MJ,)), ("1,0", (MJ, MI)), (None, (MI, MJ))])
def test_the_mask_applies_to_every_vendors_gpus_as_in_the_prism_cascade(monkeypatch, tmp_path, mask, seen):
    # the Prism cascades return no device for an empty mask before any vendor detector, and re-index the list of
    # whichever vendor they keep: setup applies the same rule to an AMD machine
    assert _probed(monkeypatch, tmp_path, [], mask, amd=[MI, MJ]).devices == seen


@pytest.mark.parametrize("twin", ["pytorch", "triton"])
@pytest.mark.parametrize("mask", ["GPU-bbbb", "MIG-cccc", "GPU-ffff", "", "1,0"])
def test_setup_and_each_prism_twin_see_the_same_cards(monkeypatch, tmp_path, twin, mask):
    import importlib
    ad = importlib.import_module(f"neurobrix.{twin}.prism.autodetect")
    monkeypatch.setattr(ad, "_nvidia_identifiers", lambda: dict(IDENTS))      # the one reader (nvidia_nvml), as setup's
    monkeypatch.setattr(ad, "_parse_nvidia_smi", lambda: [{"index": 0, "brand": "nvidia", "model": "A"},
                                                          {"index": 1, "brand": "nvidia", "model": "B"}])
    monkeypatch.setattr(ad, "_parse_listed", lambda: ([], "none"))
    probe = _probed(monkeypatch, tmp_path, [A, B], mask, idents=IDENTS)
    prism = [d["model"] for d in ad._detect_gpus_linux()[0]]
    assert prism == [d.name for d in probe.devices if d.vendor == "nvidia"]


def test_serve_with_an_explicit_triton_mode_stops_with_the_backend_refusal(monkeypatch, capsys):
    # the same gate `run` takes (engine_choice.triton_backend_refusal): on a CPU-only machine without triton-cpu, the
    # library's refusal by name, before anything is loaded
    from neurobrix.cli.commands import serve
    monkeypatch.setattr(engines, "_has_accelerator", lambda: False)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal",
                        lambda: "neurobrix run --triton (or --triton-sequential) on a CPU-only device requires ...")
    args = types.SimpleNamespace(triton=True, compiled=False, sequential=False, triton_sequential=False)
    with pytest.raises(SystemExit) as stopped:
        serve._resolve_serve_mode(args)
    assert stopped.value.code == 1


def test_serve_with_a_gpu_in_sight_touches_no_gpu_runtime_before_the_daemon_fork(monkeypatch):
    # the backend gate (the library's CPU guard) exists for the CPU-only case; with a GPU in sight serve never calls it,
    # so nothing touches a GPU runtime in the launcher before it forks the serving daemon
    from neurobrix.cli.commands import serve
    monkeypatch.setattr(engines, "_has_accelerator", lambda: True)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal",
                        lambda: pytest.fail("the backend gate was called with a GPU in sight"))
    monkeypatch.setattr(engines, "require_engine", lambda mode: None)
    args = types.SimpleNamespace(triton=True, compiled=False, sequential=False, triton_sequential=False)
    assert serve._resolve_serve_mode(args) == "triton"


class _FakeNvml:
    """libnvidia-ml as a probe meets it: `init` and `count` are the statuses its calls return; `bad` a device index whose
    handle cannot be opened."""

    def __init__(self, init=0, count=0, devices=1, bad=None):
        self.init, self.count, self.devices, self.bad, self.shut = init, count, devices, bad, False

    def nvmlInit_v2(self):
        return self.init

    def nvmlShutdown(self):
        self.shut = True

    def nvmlSystemGetDriverVersion(self, buf, n):
        return 1

    def nvmlDeviceGetCount_v2(self, ref):
        ref._obj.value = self.devices
        return self.count

    def nvmlDeviceGetHandleByIndex_v2(self, idx, ref):
        return 3 if idx == self.bad else 0

    def nvmlDeviceGetName(self, handle, buf, n):
        return 1

    def nvmlDeviceGetCudaComputeCapability(self, handle, maj, mn):
        maj._obj.value, mn._obj.value = 7, 0
        return 0


def _nvml(monkeypatch, fake):
    import neurobrix.core.runtime.setup_resolver as sr

    def cdll(name):
        if fake is None:
            raise OSError(name)
        return fake
    monkeypatch.setattr(sr.ctypes, "CDLL", cdll)
    return sr


def test_no_nvml_library_or_no_nvidia_driver_is_no_nvidia_gpu(monkeypatch):
    sr = _nvml(monkeypatch, None)
    assert sr._probe_nvidia_nvml() == []
    sr = _nvml(monkeypatch, _FakeNvml(init=sr.NVML_ERROR_DRIVER_NOT_LOADED))
    assert sr._probe_nvidia_nvml() == []


@pytest.mark.parametrize("fake", [_FakeNvml(init=3), _FakeNvml(count=999), _FakeNvml(devices=2, bad=1)],
                         ids=["init-fails", "count-fails", "a-device-cannot-be-opened"])
def test_a_failed_nvml_probe_is_said_by_name_never_read_as_no_gpu(monkeypatch, fake):
    sr = _nvml(monkeypatch, fake)
    with pytest.raises(sr.NvidiaProbeFailed):
        sr._probe_nvidia_nvml()
    assert fake.shut or fake.init != 0                    # NVML shut down whenever it was started


def test_a_working_nvml_lists_its_gpus(monkeypatch):
    sr = _nvml(monkeypatch, _FakeNvml(devices=2))
    found = sr._probe_nvidia_nvml()
    assert [d.arch for d in found] == ["sm_70", "sm_70"] and all(d.vendor == "nvidia" for d in found)
