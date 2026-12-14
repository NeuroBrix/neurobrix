"""What the compiled engine's ops hold beyond the tensors a plan prices, MEASURED ONCE at the first --compiled launch on
a device whose vendor file does not state it (design 1815 §5, RL15: once, announced, kept): the op workspace and the
conv3d workspace on CUDA, ROCm and XPU, the sequence graphs' driver memory on CUDA and ROCm, the MPS private reserve on
Apple (`pytorch/prism/facts_probe.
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
           "private_reserve": {"values": {"compiled_private_reserve_mb": 301}},
           "sequence_graph_driver": {"values": {"compiled_sequence_graph_driver_mb": 22,
                                               "compiled_sequence_graph_driver_kb_per_node": 64}}}
#: the probes a CUDA or ROCm card whose vendor file states none of them owes
CUDA_PROBES = ("op_workspace", "conv3d_workspace", "sequence_graph_driver")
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
    assert CHILD == [("cuda", 0, CUDA_PROBES)]       # ROCm's torch answers on torch.cuda
    memory = profile["devices"][0]["measured"]["memory"]
    assert memory == {"compiled_op_workspace": {"aten::linalg_vector_norm": 0.5},
                      "compiled_conv3d_workspace_input_fraction": 0.25,
                      "compiled_conv3d_workspace_floor_bytes": 1048576,
                      "compiled_sequence_graph_driver_mb": 22, "compiled_sequence_graph_driver_kb_per_node": 64}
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
    assert resolved["compiled_sequence_graph_driver_mb"] == 22
    assert resolved["compiled_sequence_graph_driver_kb_per_node"] == 64


def test_a_second_launch_does_not_measure_again(hw, monkeypatch):
    _device_answers(monkeypatch, ANSWERS)
    _launch(hw, "default-mi300x", MI300X)
    CHILD.clear()
    added = A.ensure_measured_facts("default-mi300x", "compiled")
    assert CHILD == [] and "compiled_memory" not in added


def test_a_failed_measure_is_refused_by_name_and_writes_no_default(hw, monkeypatch, caplog):
    refused = {"refused": "OutOfMemoryError: HIP out of memory"}
    _device_answers(monkeypatch, {name: refused for name in CUDA_PROBES})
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
    assert CHILD == [("cuda", 0, CUDA_PROBES)]   # never kept: the next launch measures


def test_a_triton_launch_and_a_stated_family_measure_nothing(hw, monkeypatch):
    _device_answers(monkeypatch, ANSWERS)
    _launch(hw, "default-mi300x", MI300X, engine="triton")                  # the Triton branch has no torch
    assert CHILD == []
    _, profile = _launch(hw, "default-v100", V100)     # Volta states the workspaces (and the policy), not the driver's
    assert CHILD == [("cuda", 0, ("sequence_graph_driver",))]
    assert profile["devices"][0]["measured"]["memory"] == ANSWERS["sequence_graph_driver"]["values"]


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
    assert P._owed(MI300X, {}) == list(CUDA_PROBES)
    assert P._owed(MI300X, {"memory": ANSWERS["op_workspace"]["values"]}) == ["conv3d_workspace", "sequence_graph_driver"]
    assert P._owed(V100, {}) == ["sequence_graph_driver"]
    assert P._owed(V100, {"memory": ANSWERS["sequence_graph_driver"]["values"]}) == []
    # a profile measured before the driver's memory was a base and a cost per node holds the base alone: it owes the
    # probe again, which measures both
    assert P._owed(V100, {"memory": {"compiled_sequence_graph_driver_mb": 22}}) == ["sequence_graph_driver"]
    assert P._owed(M1, {}) == ["private_reserve"]
    assert P._owed(dict(M1, model="Apple M4 Pro", architecture="apple_m4_pro"), {}) == []   # stated


MI250X = dict(MI300X, model="AMD Instinct MI250X", architecture="cdna2", compute_capability="gfx90a", index=1)
MI210 = dict(MI250X, model="AMD Instinct MI210")


def test_another_card_model_measures_on_its_own_first_card_and_keeps_its_own_values(hw, monkeypatch):
    """CodeRabbit PR126: a machine of two card models, the second's vendor file stating no op workspace either. Each
    model is measured on its own first card, each keeps its own measure, and each vendor file resolves it: the plan on
    the second model is priced, never refused for good."""
    _device_answers(monkeypatch, ANSWERS)
    (hw / "default-mixed.yml").write_text(yaml.safe_dump({"id": "default-mixed",
                                                          "devices": [dict(MI300X), dict(MI250X)]}))
    A.ensure_measured_facts("default-mixed", "compiled")
    assert CHILD == [("cuda", 0, CUDA_PROBES), ("cuda", 1, CUDA_PROBES)]
    devices = yaml.safe_load((hw / "default-mixed.yml").read_text())["devices"]
    both = {k: v for name in CUDA_PROBES for k, v in ANSWERS[name]["values"].items()}
    assert devices[0]["measured"]["memory"] == devices[1]["measured"]["memory"] == both
    hf.declare(devices, vendor_profile_for_device)
    assert op_workspace_fractions(get_vendor_config("amd", "cdna2")["memory"]) == {"aten::linalg_vector_norm": 0.5}
    CHILD.clear()
    A.ensure_measured_facts("default-mixed", "compiled")
    assert CHILD == []                                                     # once per card model


@pytest.mark.parametrize("twin", ["pytorch", "triton"])
def test_one_card_models_measure_is_not_another_models_of_the_same_vendor_file(twin):
    """CodeRabbit PR126: two card models of one vendor file (cdna2), only the first measured: the file takes no
    measured value from it, so the unmeasured card is never priced with the other's measure (both twins)."""
    import importlib
    h = importlib.import_module(f"neurobrix.{twin}.prism.hardware_facts")
    try:
        h.declare([dict(MI250X, index=0, measured={"memory": ANSWERS["op_workspace"]["values"]}), dict(MI210)],
                  vendor_profile_for_device)
        assert h._IN_FORCE[("amd", "cdna2")]["measured"] == {}
        h.declare([dict(MI250X, index=0, measured={"memory": ANSWERS["op_workspace"]["values"]}),
                   dict(MI210, measured={"memory": ANSWERS["op_workspace"]["values"]})], vendor_profile_for_device)
        assert h._IN_FORCE[("amd", "cdna2")]["measured"] == ANSWERS["op_workspace"]["values"]
    finally:
        h.forget()


def test_the_probes_owed_are_those_of_the_profile_launched_not_of_one_loaded_before(hw, monkeypatch):
    """CodeRabbit PR126: a process that loaded a profile whose MI300X measured its workspaces (its facts in force)
    launches another profile's MI300X that measured nothing: that card still owes its probes."""
    _device_answers(monkeypatch, ANSWERS)
    measured = {**ANSWERS["op_workspace"]["values"], **ANSWERS["conv3d_workspace"]["values"]}
    hf.declare([dict(MI300X, measured={"memory": measured})], vendor_profile_for_device)
    _launch(hw, "default-other-mi300x", MI300X)
    assert CHILD == [("cuda", 0, CUDA_PROBES)]


def test_a_policy_refused_by_name_is_not_read_as_nothing_owed(monkeypatch):
    """CodeRabbit PR126: a vendor file that cannot be resolved (here a policy that states no source) is refused by
    name where the probes owed are asked, never answered as no probe owed."""
    from neurobrix.core.config import loader
    monkeypatch.setattr(hf, "policies", lambda: {"memory.x": {"value": 1}})
    loader._resolved_vendor_file.cache_clear()
    try:
        with pytest.raises(ValueError, match="memory.x.*states no source"):
            P._owed(MI300X, {})
    finally:
        loader._resolved_vendor_file.cache_clear()
    assert P._owed(dict(MI300X, compute_capability="gfx000", architecture=None), {}) == []   # no vendor file: refused
                                                                                             # by its own reader


# ---------------------------------------------------------------------------------------------------------------------
# The measures, over a stand-in allocator (host tensors)
# ---------------------------------------------------------------------------------------------------------------------

class _Peaks:
    """A stand-in for `torch.cuda` / `torch.xpu`: `HELD` bytes held before each run (another tensor of the process),
    each run's peak the bytes it took beyond them, from `peaks` in order: a measure that counts what was held before as
    the op's own is red."""
    HELD = 7 << 20

    def __init__(self, peaks):
        self.peaks = list(peaks)

    def synchronize(self, device=None):
        pass

    def reset_peak_memory_stats(self, device=None):
        pass

    def memory_allocated(self, device=None):
        return self.HELD

    def max_memory_allocated(self, device=None):
        return self.HELD + self.peaks.pop(0)

    def empty_cache(self):
        pass


def test_the_op_workspace_is_the_peak_beyond_input_and_output_over_the_input():
    import torch
    n, c, h, w = hf.COMPILED_MEMORY_PROBE["activation"]
    x_bytes, norm_out = n * c * h * w * 4, n * h * w * 4
    # vector_norm holds half its input beyond its output; softmax, layer_norm and group_norm hold nothing beyond theirs
    peaks = [norm_out + x_bytes // 2, x_bytes, x_bytes + 100, x_bytes]
    assert hf.op_workspace_measured(_Peaks(peaks), torch.device("cpu")) == {"aten::linalg_vector_norm": 0.5}


def test_the_conv3d_workspace_is_a_floor_and_a_fraction():
    import torch
    (small, large) = hf.COMPILED_MEMORY_PROBE["conv3d_inputs"]
    nbytes = [4 * small[0] * small[1] * small[2] * small[3] * small[4],
              4 * large[0] * large[1] * large[2] * large[3] * large[4]]     # padding 1: the output is the input's size
    got = hf.conv3d_workspace_measured(_Peaks([nbytes[0] + 1_000_000, nbytes[1] + nbytes[1] // 4]), torch.device("cpu"))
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
    assert hf.private_reserve_measured(Mps(), torch.device("cpu")) == 301


class _Graphs:
    """A stand-in for `torch.cuda`'s sequence-graph calls over host tensors: the device's used memory and torch's
    reserved bytes, each (used, reserved), read before the captures and after each of them (`readings`); the stand-in
    records the captures and replays it is asked for."""

    def __init__(self, *readings):
        self.readings, self.calls = iter(readings), []
        self.reserved = None
        outer = self

        class Graph:
            def capture_begin(self, pool=None):
                outer.calls.append(("capture", pool))

            def capture_end(self):
                pass

            def replay(self):
                outer.calls.append(("replay",))

        class Stream:
            def __init__(self, device=None):
                pass

            def wait_stream(self, other):
                pass
        self.CUDAGraph, self.Stream = Graph, Stream

    def synchronize(self, device=None):
        pass

    def current_stream(self, device=None):
        return self.Stream()

    def stream(self, s):
        import contextlib
        return contextlib.nullcontext()

    def graph_pool_handle(self):
        return "pool"

    def mem_get_info(self, device=None):
        used, self.reserved = next(self.readings)
        return (32 << 30) - used, 32 << 30

    def memory_reserved(self, device=None):
        return self.reserved


def test_the_driver_fit_is_a_base_and_a_cost_per_node_from_two_captures():
    """64 nodes raised the driver by 26 MiB, 64 + 2048 nodes by 154 MiB: a node costs 128 MiB / 2048 = 64 KiB, the base
    is 26 MiB less 64 nodes' 4 MiB = 22 MiB. Rounded up: 1 MiB more on the large chain is 64.5 KiB a node, kept as 65,
    and the base 21.98 MiB is 22. Red: the cost read from the total rise (77), the base left with the small chain's
    nodes (26), a rounding down (64 KiB on 1 MiB more)."""
    assert hf.sequence_graph_driver_fit((64, 2048), (26 << 20, 154 << 20)) == {
        "compiled_sequence_graph_driver_mb": 22, "compiled_sequence_graph_driver_kb_per_node": 64}
    assert hf.sequence_graph_driver_fit((64, 2048), (26 << 20, 155 << 20)) == {
        "compiled_sequence_graph_driver_mb": 22, "compiled_sequence_graph_driver_kb_per_node": 65}
    assert hf.sequence_graph_driver_fit((64, 2048), (30 << 20, 30 << 20)) == {          # the driver held no more
        "compiled_sequence_graph_driver_mb": 30, "compiled_sequence_graph_driver_kb_per_node": 0}


def test_the_sequence_graph_driver_memory_is_the_device_rise_less_torchs_reserved_rise(monkeypatch):
    """Before: 1000 MiB used, 200 reserved. After the 64-node chain: used +28 MiB, reserved +2: the driver rose 26 MiB.
    After the 2048-node chain kept beside it: used +160, reserved +6: the driver rose 154 MiB. Fitted: 22 MiB and
    64 KiB a node. Each chain warmed up, then recorded into ONE pool and replayed (`DeviceGraphBackend`), its nodes
    one elementwise op each. Red: the reserved rise not taken off (a 23 MiB base and 65 KiB), a pool per capture, no
    replay, a chain of other lengths."""
    import torch
    monkeypatch.setitem(hf.COMPILED_MEMORY_PROBE, "graph_numel", 8)
    adds = []
    real_add = torch.Tensor.__add__

    def counted(self, other):
        adds.append(1)
        return real_add(self, other)
    monkeypatch.setattr(torch.Tensor, "__add__", counted)
    api = _Graphs((1000 << 20, 200 << 20), (1028 << 20, 202 << 20), (1160 << 20, 206 << 20))
    assert hf.sequence_graph_driver_measured(api, torch.device("cpu")) == {
        "compiled_sequence_graph_driver_mb": 22, "compiled_sequence_graph_driver_kb_per_node": 64}
    assert api.calls == [("capture", "pool"), ("replay",), ("capture", "pool"), ("replay",)]
    assert len(adds) == 1 + 2 * 64 + 2 * 2048          # the eager step, then each chain warmed up and captured


def test_the_probing_child_loads_neither_the_engine_nor_the_library(monkeypatch):
    """CodeRabbit PR126 (red line 34): the probing child runs torch's measures with no module of the engine or of
    nbxtensor loaded, isolated (`-I`), as the hardware facts' reading child does: its own code, run as it is started,
    then asked what it loaded."""
    import subprocess
    import sys
    started = []
    real = subprocess.run

    def run(argv, **kw):
        started.append(list(argv))
        return real(argv, **kw)
    monkeypatch.setattr(subprocess, "run", run)
    answer = P.compiled_memory_in_a_child("cpu", 0, ["op_workspace"])
    assert set(answer) == {"op_workspace"}
    (argv,) = started
    assert argv[:3] == [sys.executable, "-I", "-c"], argv
    asked = ("\nprint('LOADED ' + json.dumps(sorted(m for m in sys.modules "
             "if m.split('.')[0] in ('nbxtensor', 'neurobrix'))))\n")
    r = real([*argv[:3], argv[3] + asked, *argv[4:]], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "LOADED []" in r.stdout, r.stdout[-2000:]


def test_a_probe_that_fails_is_refused_by_name_with_its_error_and_guesses_nothing(monkeypatch):
    """The conversion of a probe's failure into its named refusal, on a controlled failure: the error is named, no
    value is given, and the other probes still answer."""
    def fails(api, device):
        raise ValueError("a measure that failed")
    monkeypatch.setitem(hf._MEASURES, "conv3d_workspace", fails)
    monkeypatch.setitem(hf._MEASURES, "op_workspace", lambda api, device: {"compiled_op_workspace": {}})
    answer = hf.compiled_memory_here("cpu", 0, ["op_workspace", "conv3d_workspace"])
    assert answer == {"op_workspace": {"values": {"compiled_op_workspace": {}}},
                      "conv3d_workspace": {"refused": "ValueError: a measure that failed"}}


def test_a_device_the_probing_child_cannot_measure_is_refused_by_name_in_the_child():
    """The probing child really runs; on the host every probe is answered by a refusal that names why, never a
    value."""
    answer = P.compiled_memory_in_a_child("cpu", 0, ["op_workspace", "conv3d_workspace"])
    assert set(answer) == {"op_workspace", "conv3d_workspace"}
    assert all(set(a) == {"refused"} and a["refused"] for a in answer.values()), answer
