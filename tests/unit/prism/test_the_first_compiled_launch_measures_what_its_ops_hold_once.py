"""What the compiled engine's ops hold beyond the tensors a plan prices, MEASURED ONCE at the first --compiled launch on
a device whose vendor file does not state it (design 1815 §5, RL15: once, announced, kept): the op workspace and the
conv3d workspace on CUDA, ROCm and XPU, the MPS private reserve on Apple (`pytorch/prism/facts_probe.
measure_compiled_memory`, its keys and platforms in `pytorch/prism/hardware_facts.MEASURED_ONCE`).

No card: the probing child is a stand-in that answers as the device would, and the measures themselves run on host
tensors against a stand-in allocator (`torch.cuda`'s and `torch.mps`'s counters). The MPS reading is UNVERIFIED on
hardware here (no Mac on this machine): the Mac proves it live.

What each test would do if the code were wrong: a profile without the key launched without measuring it (red), the
value not kept under `measured.memory` or not logged (red), a second launch measuring again (red), a failed measure
writing a default (red), a measured value beating a stated one (red), the measure miscounting the device's bytes (red).

Injection: in the PyTorch twin's `hardware_facts.resolve`, apply the measured values after the policies instead of
before -> the CUDA conv3d test still passes but `test_a_measured_value_resolves_after_the_stated_and_before_the_policy`
is red; drop the `not in kept` guard of `measurements_owed` -> the second-launch test is red."""
from __future__ import annotations

import logging

import pytest
import yaml

from neurobrix.core.config.loader import get_vendor_config, vendor_profile_for_device
from neurobrix.pytorch.prism import hardware_facts as hf
from neurobrix.pytorch.prism import autodetect as A
from neurobrix.pytorch.prism import facts_probe as P
from neurobrix.pytorch.prism import launch_lines
from neurobrix.pytorch.prism.op_workspace import op_workspace_fractions

MI300X = {"brand": "amd", "model": "AMD Instinct MI300X", "architecture": "cdna3", "supports_dtypes": ["float16"],
          "memory_mb": 196608, "index": 0}
M1 = {"brand": "apple", "model": "Apple M1", "architecture": "apple_m1", "supports_dtypes": ["float16"],
      "memory_mb": 16384, "index": 0, "unified_memory": True}
V100 = {"brand": "nvidia", "model": "Tesla V100-SXM2-16GB", "architecture": "volta", "compute_capability": "7.0",
        "supports_dtypes": ["float16"], "memory_mb": 16384, "index": 0}
#: what the stand-in device answers (the child's answer, as `compiled_memory_here` gives it)
ANSWERS = {"op_workspace": {"values": {"compiled_op_workspace": {"aten::linalg_vector_norm": 0.5}}},
           "conv3d_workspace": {"values": {"compiled_conv3d_workspace_input_fraction": 0.25,
                                           "compiled_conv3d_workspace_floor_bytes": 1048576}},
           "private_reserve": {"values": {"compiled_private_reserve_mb": 301}}}
CHILD = []


@pytest.fixture(autouse=True)
def _clean():
    from neurobrix import branch_door
    branch_door._CHOSEN[0] = "pytorch"       # the compiled engine's process (the door's choice, without its probe)
    hf.forget()
    hf._SAID.clear()
    launch_lines.SAID.discard("compiled_memory")
    yield
    hf.forget()


@pytest.fixture
def hw(tmp_path, monkeypatch):
    """A generated profile directory and a launch whose other first-launch measures answer at once."""
    monkeypatch.setattr(A, "HARDWARE_DIR", tmp_path)
    monkeypatch.setattr(P, "matmul_tflops_for_engine", lambda *a, **k: {"best": 10.0})
    monkeypatch.setattr(P, "copies", lambda *a, **k: {"memory_gbps": 500.0, "h2d_gbps": 10.0, "d2h_gbps": 9.0,
                                                      "h2d_pageable_gbps": 5.0})
    monkeypatch.setattr(P, "gemv_gbps", lambda *a, **k: 100.0)
    monkeypatch.setattr(P, "sweep_chunk", lambda *a, **k: (32 << 20, None))
    monkeypatch.setattr(P, "ruled_chunk", lambda *a, **k: None)
    monkeypatch.setattr(P, "vmm_first_replay", lambda *a, **k: None)
    monkeypatch.setattr(P, "card_facts_in_a_child", lambda i: {"runtime_total_mb": 16000, "runtime_context_mb": 300})
    CHILD.clear()
    return tmp_path


def _device_answers(monkeypatch, answers):
    def child(kind, index, probes):
        CHILD.append((kind, index, tuple(probes)))
        return {name: answers[name] for name in probes}
    monkeypatch.setattr(P, "compiled_memory_in_a_child", child)


def _launch(hw, name, device, engine="compiled"):
    (hw / f"{name}.yml").write_text(yaml.safe_dump({"id": name, "devices": [dict(device)]}))
    added = A.ensure_measured_facts(name, engine)
    return added, yaml.safe_load((hw / f"{name}.yml").read_text())


# ---------------------------------------------------------------------------------------------------------------------
# Once, announced, kept
# ---------------------------------------------------------------------------------------------------------------------

def test_an_amd_card_without_the_keys_measures_them_at_its_first_compiled_launch(hw, monkeypatch, caplog):
    assert "compiled_op_workspace" not in get_vendor_config("amd", "cdna3")["memory"]      # the file states none
    _device_answers(monkeypatch, ANSWERS)
    with caplog.at_level(logging.INFO, logger="neurobrix"):    # a quiet terminal set before leaves it at WARNING
        added, profile = _launch(hw, "default-mi300x", MI300X)
    assert CHILD == [("cuda", 0, ("op_workspace", "conv3d_workspace"))]       # ROCm's torch answers on torch.cuda
    memory = profile["devices"][0]["measured"]["memory"]
    assert memory == {"compiled_op_workspace": {"aten::linalg_vector_norm": 0.5},
                      "compiled_conv3d_workspace_input_fraction": 0.25,
                      "compiled_conv3d_workspace_floor_bytes": 1048576}
    assert set(profile["devices"][0]["measured"]["memory_source"]) == set(memory)
    assert sorted(added["compiled_memory"]) == sorted(f"memory.{k}" for k in memory)
    said = caplog.text
    assert "measuring once what its compiled ops hold" in said
    assert "memory.compiled_op_workspace = {'aten::linalg_vector_norm': 0.5}  <- measured once" in said
    # the profile loaded: the vendor file resolves with what was measured, and the reader that refused prices it
    hf.declare(profile["devices"], vendor_profile_for_device)
    resolved = get_vendor_config("amd", "cdna3")["memory"]
    assert op_workspace_fractions(resolved) == {"aten::linalg_vector_norm": 0.5}
    assert resolved["compiled_conv3d_workspace_floor_bytes"] == 1048576


def test_a_second_launch_does_not_measure_again(hw, monkeypatch):
    _device_answers(monkeypatch, ANSWERS)
    _launch(hw, "default-mi300x", MI300X)
    CHILD.clear()
    added = A.ensure_measured_facts("default-mi300x", "compiled")
    assert CHILD == [] and "compiled_memory" not in added


def test_a_failed_measure_is_refused_by_name_and_writes_no_default(hw, monkeypatch, caplog):
    refused = {"refused": "OutOfMemoryError: HIP out of memory"}
    _device_answers(monkeypatch, {"op_workspace": refused, "conv3d_workspace": refused})
    with caplog.at_level(logging.WARNING):
        added, profile = _launch(hw, "default-mi300x", MI300X)
    assert "memory" not in profile["devices"][0]["measured"] and "compiled_memory" not in added
    assert "op_workspace not measured, refused by name: OutOfMemoryError: HIP out of memory" in caplog.text
    hf.declare(profile["devices"], vendor_profile_for_device)
    with pytest.raises(KeyError, match="ZERO FALLBACK: the vendor file states no memory.compiled_op_workspace"):
        op_workspace_fractions(get_vendor_config("amd", "cdna3")["memory"])                 # absent, as before
    CHILD.clear()
    _device_answers(monkeypatch, ANSWERS)
    A.ensure_measured_facts("default-mi300x", "compiled")
    assert CHILD == [("cuda", 0, ("op_workspace", "conv3d_workspace"))]   # never kept: the next launch measures


def test_a_triton_launch_and_a_stated_family_measure_nothing(hw, monkeypatch):
    _device_answers(monkeypatch, ANSWERS)
    _launch(hw, "default-mi300x", MI300X, engine="triton")                  # the Triton branch has no torch
    _launch(hw, "default-v100", V100)                                        # Volta states all three (and the policy)
    assert CHILD == []


def test_an_apple_chip_without_its_private_reserve_measures_it_on_mps(hw, monkeypatch, caplog):
    assert "compiled_private_reserve_mb" not in get_vendor_config("apple", "apple_m1")["memory"]
    _device_answers(monkeypatch, ANSWERS)
    with caplog.at_level(logging.INFO, logger="neurobrix"):    # a quiet terminal set before leaves it at WARNING
        _, profile = _launch(hw, "default-m1", M1)
    assert CHILD == [("mps", 0, ("private_reserve",))]
    assert profile["devices"][0]["measured"]["memory"] == {"compiled_private_reserve_mb": 301}
    assert "memory.compiled_private_reserve_mb = 301  <- measured once" in caplog.text
    hf.declare(profile["devices"], vendor_profile_for_device)
    assert get_vendor_config("apple", "apple_m1")["memory"]["compiled_private_reserve_mb"] == 301


def test_a_measured_value_resolves_after_the_stated_and_before_the_policy():
    hf.declare([dict(V100, measured={"memory": {"compiled_op_workspace": {"aten::_softmax": 0.3},
                                                "compiled_conv3d_workspace_floor_bytes": 7}})],
               vendor_profile_for_device)
    volta = get_vendor_config("nvidia", "volta")["memory"]
    assert volta["compiled_op_workspace"] == {} and volta["compiled_conv3d_workspace_floor_bytes"] == 0   # stated wins
    ada = dict(V100, model="NVIDIA GeForce RTX 4090", architecture="ada", compute_capability="8.9")
    hf.declare([dict(ada, measured={"memory": {"compiled_conv3d_workspace_floor_bytes": 7,
                                               "compiled_conv3d_workspace_input_fraction": 0.5}})],
               vendor_profile_for_device)
    memory = get_vendor_config("nvidia", "ada")["memory"]
    assert memory["compiled_conv3d_workspace_floor_bytes"] == 7                # measured beats the cuDNN policy (0)
    assert memory["compiled_conv3d_workspace_input_fraction"] == 0.5


def test_the_keys_owed_follow_the_file_and_what_is_kept():
    assert P._owed(MI300X, {}) == ["op_workspace", "conv3d_workspace"]
    assert P._owed(MI300X, {"memory": ANSWERS["op_workspace"]["values"]}) == ["conv3d_workspace"]
    assert P._owed(V100, {}) == []
    assert P._owed(M1, {}) == ["private_reserve"]
    assert P._owed(dict(M1, model="Apple M4 Pro", architecture="apple_m4_pro"), {}) == []   # stated


# ---------------------------------------------------------------------------------------------------------------------
# The measures, over a stand-in allocator (host tensors)
# ---------------------------------------------------------------------------------------------------------------------

class _Peaks:
    """A stand-in for `torch.cuda` / `torch.xpu`: nothing held before, each run's peak taken from `peaks` in order."""

    def __init__(self, peaks):
        self.peaks = list(peaks)

    def synchronize(self, device=None):
        pass

    def reset_peak_memory_stats(self, device=None):
        pass

    def memory_allocated(self, device=None):
        return 0

    def max_memory_allocated(self, device=None):
        return self.peaks.pop(0)

    def empty_cache(self):
        pass


def test_the_op_workspace_is_the_peak_beyond_input_and_output_over_the_input():
    import torch
    n, c, h, w = P.COMPILED_MEMORY_PROBE["activation"]
    x_bytes, norm_out = n * c * h * w * 4, n * h * w * 4
    # vector_norm holds half its input beyond its output; softmax, layer_norm and group_norm hold nothing beyond theirs
    peaks = [norm_out + x_bytes // 2, x_bytes, x_bytes + 100, x_bytes]
    assert P.op_workspace_measured(_Peaks(peaks), torch.device("cpu")) == {"aten::linalg_vector_norm": 0.5}


def test_the_conv3d_workspace_is_a_floor_and_a_fraction():
    import torch
    (small, large) = P.COMPILED_MEMORY_PROBE["conv3d_inputs"]
    nbytes = [4 * small[0] * small[1] * small[2] * small[3] * small[4],
              4 * large[0] * large[1] * large[2] * large[3] * large[4]]     # padding 1: the output is the input's size
    got = P.conv3d_workspace_measured(_Peaks([nbytes[0] + 1_000_000, nbytes[1] + nbytes[1] // 4]), torch.device("cpu"))
    assert got == {"compiled_conv3d_workspace_input_fraction": 0.25, "compiled_conv3d_workspace_floor_bytes": 1_000_000}


def test_the_mps_private_reserve_is_the_drivers_bytes_beyond_torchs_at_the_peak():
    """UNVERIFIED on hardware: a stand-in `torch.mps` (no Mac here); the Mac proves the reading live."""
    import torch

    class Mps:
        def __init__(self):
            self.driver = iter([(100 << 20) + 5, (300 << 20) + 1, 120 << 20, 0, 0, 50 << 20])

        def synchronize(self):
            pass

        def driver_allocated_memory(self):
            return next(self.driver) + (1 << 30)

        def current_allocated_memory(self):
            return 1 << 30
    assert P.private_reserve_measured(Mps(), torch.device("cpu")) == 301


def test_a_device_with_no_allocator_counters_is_refused_by_name_in_the_child():
    """The probing child really runs; on the host (no peak counters) every probe is refused by name, nothing guessed."""
    answer = P.compiled_memory_in_a_child("cpu", 0, ["op_workspace", "conv3d_workspace"])
    assert set(answer) == {"op_workspace", "conv3d_workspace"}
    assert all("values" not in a and "AttributeError" in a["refused"] for a in answer.values()), answer
