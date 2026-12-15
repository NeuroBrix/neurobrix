"""THE TRITON BRANCH's hardware facts: read once at first launch through the library's one reader (read, documented
and refused per fact), written into the generated profile, and resolved by the library's `device_files.merged`
(stated > read > measured > launch > documented > policy; triton/prism/hardware_facts.py; the process runs the Triton
branch, so the loader resolves with this twin). Over recorded driver answers (hardware_facts_fixtures.py), no card: the
library's `device_facts.read` is monkeypatched. The PyTorch twin's own test:
test_the_pytorch_hardware_facts_are_read_with_torch_only.py.

Injection: hand `merged` no policies -> the HIP refused-granule test is red; drop the `facts_read` stamp -> the
completion test reads twice; catch every error in `_read_one` -> the unexpected-error test is red."""
from __future__ import annotations

import copy
import logging

import pytest
from nbxtensor.errors import NoGpuRuntime

from neurobrix.core.config.loader import get_vendor_config, vendor_profile_for_device
from neurobrix.triton.prism import hardware_facts as hf

from tests.unit.config import hardware_facts_fixtures as fx


@pytest.fixture(autouse=True)
def _clean():
    from neurobrix import branch_door
    branch_door._CHOSEN[0] = "triton"        # this process runs the Triton branch (the door's choice, without its probe)
    from nbxtensor.backend import device_files
    hf.forget()
    hf._SAID.clear()
    device_files._SAID.clear()            # the library says a stated/read mismatch once per process
    yield
    hf.forget()


def _library_answers(monkeypatch, answers):
    """device_facts.read answers `answers[index]` (an exception instance is raised), in this process and in place of
    the reading child."""
    from nbxtensor.backend import device_facts

    def read(index=0):
        a = answers[index]
        if isinstance(a, Exception):
            raise a
        return copy.deepcopy(a)
    monkeypatch.setattr(device_facts, "read", read, raising=False)
    monkeypatch.setattr(hf, "_read_in_child", hf.read_here)


def test_a_first_launch_writes_each_devices_facts_stamped_and_logs_each_once(monkeypatch, caplog):
    _library_answers(monkeypatch, [fx.V100_SXM2_16GB, fx.V100_SXM2_16GB])
    profile = {"devices": [{"model": "Tesla V100-SXM2-16GB"}, {"model": "Tesla V100-SXM2-16GB"}]}
    with caplog.at_level(logging.INFO, logger=hf.__name__):
        hf.stamp(profile)
    assert profile["facts_read"] == hf._engine_version()
    assert all(d == fx.device({"model": "Tesla V100-SXM2-16GB"}, fx.V100_SXM2_16GB) for d in profile["devices"])
    assert "state_page_granule_bytes" not in profile["devices"][0]["facts"]     # documented, never a read fact
    lines = [r.getMessage() for r in caplog.records if "device 0:" in r.getMessage()]
    assert len(lines) == sum(len(part) for part in fx.V100_SXM2_16GB.values())
    assert any("state_page_granule_bytes = 128" in l and "UNVERIFIED" in l for l in lines)


def test_a_library_without_the_reader_is_said_by_name_and_no_fact_is_written(monkeypatch, caplog):
    from nbxtensor.backend import device_facts
    monkeypatch.delattr(device_facts, "read", raising=False)
    monkeypatch.setattr(hf, "_read_in_child", hf.read_here)
    profile = {"devices": [{"model": "x"}]}
    with caplog.at_level(logging.WARNING, logger=hf.__name__):
        hf.stamp(profile)
    assert profile["devices"] == [{"model": "x"}]            # no fact written; the marker below says why
    assert profile["facts_read"]["read"] is False and profile["facts_read"]["engine"] == hf._engine_version()
    assert profile["facts_read"]["library"] == hf._library_version()
    assert "no device_facts.read" in profile["facts_read"]["reason"]
    assert "facts not read: this nbxtensor has no device_facts.read" in caplog.text


def test_the_reading_child_runs_the_same_reader(monkeypatch):
    """The child really runs and answers what the library's reader answers in this process for one device (no card
    seen by either: a refusal, per fact or whole, named the same); with a library that has no reader it says so by
    name. A child that answered nothing would differ from the reader."""
    from nbxtensor.backend import device_facts
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if hasattr(device_facts, "read"):
        here = hf.read_here(1)
        assert len(here) == 1 and hf._read_in_child(1) == here
    else:
        with pytest.raises(hf.FactsNotRead, match="this nbxtensor has no device_facts.read"):
            hf._read_in_child(1)


def test_a_reading_child_that_crashes_fails_the_launch_and_is_never_a_fact_not_read(monkeypatch):
    """CodeRabbit PR126: an error of the library in the child (its exit is not 0) is not the library's named refusal:
    it propagates out of `stamp`, the launch fails loudly, and nothing is stamped; the named `not_read` answer stays
    the recoverable one."""
    import subprocess

    def crashed(argv, **_):
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="Traceback ...\nKeyError: 'a bug, not a refusal'")
    monkeypatch.setattr(hf.subprocess, "run", crashed)
    profile = {"devices": [{"model": "x"}]}
    with pytest.raises(RuntimeError, match="KeyError: 'a bug, not a refusal'") as exc:
        hf.stamp(profile)
    assert not isinstance(exc.value, hf.FactsNotRead) and "facts_read" not in profile

    def named(argv, **_):
        return subprocess.CompletedProcess(argv, 0, stdout='{"not_read": "facts not read: no reader"}', stderr="")
    monkeypatch.setattr(hf.subprocess, "run", named)
    with pytest.raises(hf.FactsNotRead, match="no reader"):
        hf._read_in_child(1)


def test_a_device_the_library_refuses_gets_no_facts_and_the_refusal_is_said(monkeypatch, caplog):
    from nbxtensor.backend.device_facts import DeviceFactUnreadable
    _library_answers(monkeypatch, [DeviceFactUnreadable("*", "hip", "no HIP runtime loaded")])
    profile = {"devices": [{"model": "AMD Instinct MI300X"}]}
    with caplog.at_level(logging.WARNING, logger=hf.__name__):
        hf.stamp(profile)
    assert not set(hf.ANSWER_BLOCKS.values()) & set(profile["devices"][0])
    assert "DeviceFactUnreadable" in caplog.text and "no HIP runtime loaded" in caplog.text


def test_a_library_that_sees_no_gpu_backend_refuses_the_profile_by_name_and_writes_nothing(monkeypatch):
    """The Triton twin of the PyTorch read's refusal: every device refused whole because no GPU backend is in force
    (backend `none`) wrote a profile stamped as read and without a single fact, which a plan then refused for a fact
    the read never gave. The read now refuses there, in the library's own words, and writes nothing."""
    from nbxtensor.backend.device_facts import DeviceFactUnreadable
    none = DeviceFactUnreadable("*", "none", "no GPU backend in force (RuntimeError: CUDA driver too old)")
    _library_answers(monkeypatch, [none, none])
    profile = {"devices": [{"model": "Tesla V100-SXM2-32GB"}, {"model": "Tesla V100-SXM2-32GB"}]}
    with pytest.raises(NoGpuRuntime) as refused:
        hf.stamp(profile)
    said = str(refused.value)
    assert "sees no GPU backend" in said and "Tesla V100-SXM2-32GB" in said and "CUDA driver too old" in said
    assert profile == {"devices": [{"model": "Tesla V100-SXM2-32GB"}, {"model": "Tesla V100-SXM2-32GB"}]}


def test_an_unexpected_library_error_in_the_read_propagates(monkeypatch):
    """Only the library's named refusal is a refusal (m1): any other error is a bug, never stamped as one."""
    _library_answers(monkeypatch, [KeyError("a bug, not a refusal")])
    with pytest.raises(KeyError):
        hf.read_here(1)


def _hip(cache_line):
    """A HIP card's answer whose HSA cache line reads `cache_line` (an exception: the HSA call refused here)."""
    from nbxtensor.backend.device_facts import facts_from
    return facts_from("hip", fx.Recorded(integrated=0, shared_memory_per_block=65536, multiprocessor_count=304,
                                         cache_line_size=cache_line, total_bytes=206141652992))


def test_a_refused_fact_is_stamped_per_fact_with_its_reason_and_the_others_are_kept(monkeypatch, caplog):
    _library_answers(monkeypatch, [_hip(OSError("libhsa-runtime64.so: cannot open shared object file"))])
    profile = {"devices": [{"model": "AMD Instinct MI300X"}]}
    with caplog.at_level(logging.WARNING, logger=hf.__name__):
        hf.stamp(profile)
    (dev,) = profile["devices"]
    assert profile["facts_read"] == hf._engine_version()
    assert set(dev["facts_refused"]) == {"state_page_granule_bytes"}
    assert "libhsa-runtime64.so" in dev["facts_refused"]["state_page_granule_bytes"]["why"]
    assert dev["facts_refused"]["state_page_granule_bytes"]["source"].startswith("hsa_agent_get_info")
    assert {"shared_memory_per_block_bytes", "compute_units", "device_memory_budget_bytes"} <= set(dev["facts"])
    assert "state_page_granule_bytes refused by the library" in caplog.text


@pytest.mark.parametrize("cache_line,expected", [(64, 64), (OSError("no HSA runtime on this host"), 128)])
def test_hip_takes_the_hsa_read_when_present_and_the_policy_when_it_is_refused(cache_line, expected):
    """The HSA cache line when the card answers it (64 here, apart from the policy's 128 to tell them apart); refused,
    the documented ROCm figure policies.yml states for hip (128 B, the largest line ROCm documents)."""
    vendor, stem, entry, _ = fx.DEVICES["hip cdna3"]
    hf.declare([fx.device(entry, _hip(cache_line))], vendor_profile_for_device)
    assert get_vendor_config(vendor, stem)["memory"]["state_page_granule_bytes"] == expected
    assert hf.policies()["memory.state_page_granule_bytes"]["per_backend"]["hip"] == 128


def test_a_read_fact_beats_the_policy_through_the_librarys_merged(monkeypatch):
    """ONE resolution: the Triton twin resolves through `device_files.merged`, which ranks the read above the policy."""
    from nbxtensor.backend import device_files
    calls = []
    real = device_files.merged
    monkeypatch.setattr(device_files, "merged", lambda *a, **k: calls.append((a, k)) or real(*a, **k))
    vendor, stem, entry, _ = fx.DEVICES["hip cdna3"]
    hf.declare([fx.device(entry, _hip(256))], vendor_profile_for_device)
    out = hf.resolve(vendor, stem, {}, "rocm")
    assert out["memory"]["state_page_granule_bytes"] == 256
    assert calls and calls[-1][1]["backend"] == "hip"
    assert calls[-1][0][1]["facts"]["state_page_granule_bytes"]["value"] == 256
    assert calls[-1][0][3] is hf.policies()


def test_an_answer_outside_the_contract_is_refused(monkeypatch):
    _library_answers(monkeypatch, [{"page_granule": {"value": 128, "source": "x"}}])
    with pytest.raises(hf.FactsNotRead, match="outside the contract"):
        hf.read_here(1)


def test_an_older_profile_is_completed_once(monkeypatch):
    calls = []
    _library_answers(monkeypatch, [fx.MI300X])
    real = hf._read_in_child
    monkeypatch.setattr(hf, "_read_in_child", lambda n: calls.append(n) or real(n))
    profile = {"devices": [{"model": "AMD Instinct MI300X"}]}
    assert hf.complete(profile) is True
    assert hf.complete(profile) is False
    assert calls == [1] and profile["devices"][0] == fx.device({"model": "AMD Instinct MI300X"}, fx.MI300X)


@pytest.mark.parametrize("which", ["hip cdna3", "level zero bmg", "cuda ada"])
def test_a_family_with_no_card_here_takes_the_read_granule_and_the_policies(which):
    from neurobrix.core.config import loader
    vendor, stem, device, answer = fx.DEVICES[which]
    stated = loader._parsed_vendor_file(str(loader.CONFIG_ROOT / "vendors" / vendor / f"{stem}.yml"), "triton")
    assert "state_page_granule_bytes" not in (stated.get("memory") or {})     # neither half states it
    hf.declare([fx.device(device, answer)], vendor_profile_for_device)
    mem = get_vendor_config(vendor, stem)["memory"]
    assert mem["state_page_granule_bytes"] == fx.granule(answer)
    assert mem["async_release"] is False
    budget = answer["facts"]["device_memory_budget_bytes"]["value"]
    assert mem["deferred_drain_cliff_bytes"] == int(hf.policies()["memory.deferred_drain_cliff_bytes"]
                                                    ["fraction_of_device_memory"] * budget)


def test_the_drain_fractions_reproduce_volta_16_gb():
    pol = hf.policies()
    assert int(pol["memory.deferred_drain_cliff_bytes"]["fraction_of_device_memory"] * (16 << 30)) == 2_000_000_000
    assert get_vendor_config("nvidia", "volta")["memory"]["deferred_drain_pressure_reserve_bytes"] == 6 << 30  # stated


@pytest.mark.parametrize("which", ["cuda volta", "metal m4 pro"])
def test_a_measured_family_keeps_what_it_states_when_the_read_agrees(which):
    vendor, stem, device, answer = fx.DEVICES[which]
    before = get_vendor_config(vendor, stem)
    hf.declare([fx.device(device, answer)], vendor_profile_for_device)
    assert hf._IN_FORCE[(vendor, stem)]["facts"] == answer["facts"]       # the agreeing read is in force
    assert get_vendor_config(vendor, stem) == before                       # and what the file states is kept


def test_a_measured_familys_mismatch_is_a_warning_naming_both_and_the_stated_is_kept(caplog):
    vendor, stem, device, answer = fx.DEVICES["cuda volta"]
    odd = dict(answer["facts"], state_page_granule_bytes={"value": 256, "source": "a driver elsewhere"})
    hf.declare([dict(device, facts=odd)], vendor_profile_for_device)
    with caplog.at_level(logging.WARNING):
        mem = get_vendor_config(vendor, stem)["memory"]
    assert mem["state_page_granule_bytes"] == 128
    assert "stated 128 (kept), read 256" in caplog.text
    assert f"{vendor}/{stem}: memory.state_page_granule_bytes stated 128" in caplog.text    # names its vendor file


def test_a_shared_vendor_file_takes_no_fact_its_devices_read_differently():
    """Neither read is taken: the file falls to the documented CUDA figure (the library's, policies.yml's), the one a
    lone answer without a read gives."""
    vendor, stem, device, answer = fx.DEVICES["cuda ada"]
    one = dict(answer["facts"], state_page_granule_bytes={"value": 256, "source": "x"})
    odd = dict(answer["facts"], state_page_granule_bytes={"value": 64, "source": "x"})
    hf.declare([dict(device, facts=one), dict(device, facts=odd)], vendor_profile_for_device)
    documented = hf.policies()["memory.state_page_granule_bytes"]["per_backend"]["cuda"]
    assert get_vendor_config(vendor, stem)["memory"]["state_page_granule_bytes"] == documented == 128


#: The families whose readable facts were measured on a real card here (the V100; the M4 Pro, whose facts the compiled
#: engine reads through apple_silicon.yml as well). A readable fact written from documentation elsewhere is deleted:
#: the machine's read wins there.
MEASURED_FAMILIES = {("nvidia", "volta"), ("apple", "apple_m4_pro"), ("apple", "apple_silicon")}


def test_a_readable_fact_is_stated_only_where_it_was_measured():
    import yaml
    from nbxtensor.backend import backend_constants
    from neurobrix.core.config.loader import CONFIG_ROOT
    stated = []
    for path in sorted((CONFIG_ROOT / "vendors").glob("*/*.yml")):
        if path.parent.name == "cpu":       # the host CPU: no driver reader, its files state what its path reads
            continue
        cfg = yaml.safe_load(path.read_text()) or {}
        for key in backend_constants.DESCRIPTION_KEYS.values():
            *parents, leaf = key.split(".")
            node = cfg
            for part in parents:
                node = node.get(part) if isinstance(node, dict) else None
            if isinstance(node, dict) and leaf in node and (path.parent.name, path.stem) not in MEASURED_FAMILIES:
                stated.append(f"{path.parent.name}/{path.stem}: {key}")
    assert not stated, "a readable fact written from documentation (the read wins there):\n" + "\n".join(stated)


def test_a_device_file_whose_documented_value_is_deleted_still_resolves_through_the_read_fact(monkeypatch):
    """The library's half of a family never run here loses its documented shared memory per block (the library's
    deletion): the engine's vendor file still carries the card's own, read at first launch - the key the library's
    picker needs (nbxtensor ops/_configs._profiles_for skips a file without it)."""
    from nbxtensor.backend import device_files
    from neurobrix.core.config import loader
    real = device_files.read

    def without_doc_smem(vendor, name):
        half = real(vendor, name)
        if (vendor, name) == ("nvidia", "ada"):
            (half.get("memory") or {}).pop("max_shared_memory_per_block", None)
        return half
    monkeypatch.setattr(device_files, "read", without_doc_smem)
    loader._parsed_vendor_file.cache_clear()
    loader._resolved_vendor_file.cache_clear()
    try:
        assert "max_shared_memory_per_block" not in get_vendor_config("nvidia", "ada")["memory"]
        vendor, stem, device, answer = fx.DEVICES["cuda ada"]
        hf.declare([fx.device(device, answer)], vendor_profile_for_device)
        assert get_vendor_config("nvidia", "ada")["memory"]["max_shared_memory_per_block"] == \
            answer["facts"]["shared_memory_per_block_bytes"]["value"]
    finally:
        loader._parsed_vendor_file.cache_clear()
        loader._resolved_vendor_file.cache_clear()


def test_the_page_release_rule_is_the_librarys_launch_fact_where_no_file_states_it():
    from nbxtensor.backend.device_facts import launch_facts
    for vendor, stem, backend in (("amd", "cdna3", "hip"), ("intel", "bmg", "xpu"), ("apple", "apple_m1", "metal")):
        assert get_vendor_config(vendor, stem)["memory"]["async_release"] is launch_facts(backend)["async_release"]["value"]


def _no_reader(monkeypatch):
    from nbxtensor.backend import device_facts
    monkeypatch.delattr(device_facts, "read", raising=False)
    calls = []
    monkeypatch.setattr(hf, "_read_in_child", lambda n: calls.append(n) or hf.read_here(n))
    return calls


def test_a_second_launch_with_no_reader_spawns_no_child(monkeypatch):
    calls = _no_reader(monkeypatch)
    profile = {"devices": [{"model": "x"}]}
    assert hf.complete(profile) is True                      # the marker is written once
    assert hf.complete(profile) is False                     # same engine, still no reader: nothing read
    assert calls == [1]


def test_a_new_engine_version_or_a_library_that_gains_the_reader_reads_again(monkeypatch):
    calls = _no_reader(monkeypatch)
    profile = {"devices": [{"model": "x"}]}
    hf.complete(profile)
    monkeypatch.setattr(hf, "_engine_version", lambda: "next")
    assert hf.complete(profile) is True and calls == [1, 1]  # another engine version: read again
    monkeypatch.setattr(hf, "_library_version", lambda: "9.9.9")
    assert hf.complete(profile) is True and calls == [1, 1, 1]  # another library version: read again
    hf.complete(profile)
    _library_answers(monkeypatch, [fx.V100_SXM2_16GB])       # the library now has the reader
    assert hf.complete(profile) is True
    assert profile["facts_read"] == "next" and profile["devices"][0] == fx.device({"model": "x"}, fx.V100_SXM2_16GB)


@pytest.mark.parametrize("which", ["hip cdna3", "level zero bmg", "cuda ada"])
def test_a_card_that_measured_no_pressure_reserve_gets_a_tenth_of_its_memory_not_voltas_share(which):
    """The 0.375 share is the V100's own measurement (6 GiB of 16); another card's reserve, until it is measured, is the
    vLLM `gpu_memory_utilization` default 0.9, a 10 % reserve (policies.yml)."""
    vendor, stem, device, answer = fx.DEVICES[which]
    hf.declare([fx.device(device, answer)], vendor_profile_for_device)
    budget = answer["facts"]["device_memory_budget_bytes"]["value"]
    mem = get_vendor_config(vendor, stem)["memory"]
    assert mem["deferred_drain_pressure_reserve_bytes"] == int(0.1 * budget)
    assert "vLLM" in open(hf.POLICIES).read()


def test_a_80_gb_card_without_its_own_measure_reserves_a_tenth_and_volta_keeps_its_six_gib():
    """An 80 GiB card its profile declares, with no read and no reserve of its own (an H100: hopper.yml states none),
    resolves a tenth of ITS memory, not Volta's 0.375 share; Volta keeps its own measured 6 GiB."""
    h100 = {"brand": "nvidia", "model": "NVIDIA H100 80GB HBM3", "architecture": "hopper", "compute_capability": "9.0",
            "memory_mb": 80 << 10}
    from neurobrix.core.config import loader
    stated = loader._parsed_vendor_file(str(loader.CONFIG_ROOT / "vendors" / "nvidia" / "hopper.yml"), "triton")
    assert "deferred_drain_pressure_reserve_bytes" not in (stated.get("memory") or {})
    hf.declare([h100], vendor_profile_for_device)
    reserve = get_vendor_config("nvidia", "hopper")["memory"]["deferred_drain_pressure_reserve_bytes"]
    assert reserve == int(0.1 * (80 << 30))
    assert get_vendor_config("nvidia", "volta")["memory"]["deferred_drain_pressure_reserve_bytes"] == 6 << 30
