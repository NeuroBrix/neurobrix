"""`neurobrix calibrate` records the engine that RAN its census, chosen as `run` chooses it (qa 1274-1: with Triton the
default engine, calibrate with no flag ran Triton and labelled its record "compiled", the PyTorch reference's label,
saved where the reference census goes).

What this test does if the code is wrong:
1. with no engine flag the record is labelled as the PyTorch reference (no ":triton") while the run took Triton;
2. with --compiled the record is not the reference's (a suffix), or with --triton-sequential not its own;
3. the record saved outside the part of the store of the branch that ran (RED_LINES A.3).
No device, no model: the run and the census are stand-ins; the label is read from the record calibrate builds.
Run: python -m pytest tests/unit/cli/test_calibrate_records_the_engine_it_ran.py
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.cli import create_parser
from neurobrix.cli.commands import calibrate as C


@pytest.fixture(autouse=True)
def _a_gpu_machine(monkeypatch):
    """These tests describe a machine with a GPU in sight and its Triton backend installed, whatever runs them: the
    default engine and the backend gate are pinned to that (a CPU-only machine's default and refusal are
    tests/unit/runtime/test_a_cpu_only_machine_defaults_to_the_pytorch_engine.py)."""
    monkeypatch.setattr("neurobrix.core.runtime.engines.gpu_in_sight", lambda: True)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)


@pytest.fixture
def census(tmp_path, monkeypatch):
    from neurobrix.core.dtype import calibration as cal
    ran, built, saved = [], [], []
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", lambda m: m)
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.is_running", staticmethod(lambda: False))
    monkeypatch.setattr(C, "_identity_of", lambda m: ("llm", "a-model"))
    monkeypatch.setattr(C, "_apply_family_stimulus", lambda args, family: {"prompt": "p"})
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path)
    monkeypatch.setattr("neurobrix.core.runtime.output_dispatch.resolve_output_path", lambda *a: str(tmp_path / "o"))
    monkeypatch.setattr("neurobrix.core.runtime.engines.require_engine", lambda mode: None)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)

    def run(args):
        from neurobrix.cli.engine_choice import choose_engine
        ran.append(choose_engine(args, C_log))          # the engine the run itself takes from the same request
        return 0
    C_log = __import__("logging").getLogger("t")
    monkeypatch.setattr("neurobrix.cli.commands.run.cmd_run", run)
    one = SimpleNamespace(dag={}, passes=1, decode_steps=0, signature="s", finalize=lambda: {}, non_finite_ops=lambda: [])
    monkeypatch.setattr(cal, "begin_calibration", lambda: {(None, "lm"): one})
    monkeypatch.setattr(cal, "end_calibration", lambda: None)

    def build(*a, **k):
        built.append(k["reference"])
        return SimpleNamespace(save=lambda p: saved.append(p.relative_to(tmp_path)), max_abs={}, passes=1,
                               non_finite=[])
    monkeypatch.setattr(cal.CalibrationRecord, "build", staticmethod(build))
    return SimpleNamespace(ran=ran, built=built, saved=saved)


def _calibrate(*flags):
    return C.cmd_calibrate(create_parser().parse_args(["calibrate", "--model", "m", *flags]))


@pytest.mark.parametrize("flags, engine", [((), "triton"), (("--compiled",), "compiled"),
                                           (("--triton-sequential",), "triton_sequential")])
def test_the_record_names_the_engine_that_ran(census, flags, engine):
    if engine == "compiled":
        pytest.importorskip("torch", reason="the PyTorch branch needs torch installed", exc_type=ModuleNotFoundError)
    from neurobrix.core.config.loader import get_precision_calibration_policy
    reference = str(get_precision_calibration_policy()["reference"])
    assert _calibrate(*flags) == 0
    assert census.ran == [engine]                      # what the run took
    assert census.built == [reference if engine == "compiled" else f"{reference}:{engine}"]   # what the record says
    branch = "pytorch" if engine == "compiled" else "triton"
    assert census.saved == [Path(branch, "calibration", "a-model", "lm.json")]   # the part of the branch that ran (A.3)


def test_hardware_arch_key_reads_device_spec_brand_and_architecture(monkeypatch):
    from types import SimpleNamespace
    from neurobrix import branch_door
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.triton.prism.structure import DeviceBrand, DeviceSpec

    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    monkeypatch.setattr(cal, "_ARCH_KEY_CACHE", {})
    autodetect = branch_door.module("prism", "autodetect")
    loader = branch_door.module("prism", "loader")

    monkeypatch.setattr(autodetect, "ACTIVE_HARDWARE_ID", None)
    assert cal.hardware_arch_key() is None

    dev_nv = DeviceSpec(index=0, name="V100", memory_mb=16384, compute_capability="7.0",
                        supports_dtypes=["float16", "float32"], architecture="volta", brand=DeviceBrand.NVIDIA)
    monkeypatch.setattr(autodetect, "ACTIVE_HARDWARE_ID", "default-nv")
    monkeypatch.setattr(loader, "load_profile", lambda hw_id: SimpleNamespace(devices=[dev_nv]))
    assert cal.hardware_arch_key() == "nvidia-volta"

    dev_ap = DeviceSpec(index=0, name="M4", memory_mb=16384, compute_capability="0.0",
                        supports_dtypes=["float16", "float32"], architecture="m4", brand=DeviceBrand.APPLE)
    monkeypatch.setattr(autodetect, "ACTIVE_HARDWARE_ID", "default-ap")
    monkeypatch.setattr(loader, "load_profile", lambda hw_id: SimpleNamespace(devices=[dev_ap]))
    assert cal.hardware_arch_key() == "apple-m4"
