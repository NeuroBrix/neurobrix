"""A hardware profile the engine generated before each engine kept its own measured figures (`runtime_context_mb: 306`
where it now keeps `{triton: 333}`) is read by each Prism's `load_profile` with no launch, as the launch reads it: the
figures that name no engine dropped (`engine_facts.drop_unkeyed`), the file left as it is for the next launch to measure
and rewrite. Before, a reader with no launch (`autotune certify`, the census tools on `--hardware default-*`, the serving
plan) was refused with `names no engine` and no remedy; a profile shipped with the package or a vendor file stays strict.

What each test does if the code is wrong:
1. a generated profile with unkeyed figures is refused by `load_profile` (red on the code before: ValueError), or is
   read with an unkeyed figure taken for this engine's, or is rewritten on disk by a mere read;
2. a plan that needs the dropped runtime context (the census shadow, which sees no card; a plan on a card seen) is
   refused without its remedy, or by an anonymous error (red before: the profile was refused at its read);
3. a committed profile, or a vendor file, with a figure that names no engine is read (red: it must stay refused).
"""
from __future__ import annotations

import copy
import importlib

import pytest
import yaml

pytestmark = pytest.mark.usefixtures("branch_side")          # reads vendor files on a chosen side (tests/conftest.py)

SIDES = [pytest.param("triton", "triton", marks=pytest.mark.branch_side("triton"), id="triton"),
         pytest.param("pytorch", "compiled", marks=pytest.mark.branch_side("pytorch"), id="pytorch")]
CARD = {"brand": "nvidia", "model": "Card-16", "architecture": "unknownarch", "supports_dtypes": ["float16"],
        "memory_mb": 16384, "index": 0, "runtime_total_mb": 16151}
#: the profile as the engine generated it before the figures were keyed per engine (the shape a launch then converted)
OLD_FORMAT = {"id": "card-16g",
              "cpu": {"model": "x86", "cores": 8, "threads": 16, "ram_mb": 65536, "architecture": "x86_64"},
              "devices": [dict(CARD, runtime_context_mb=306,
                               measured={"memory_gbps": 789, "matmul_tflops": {"float16": 42.3},
                                         "h2d_gbps": {"triton": 8.0, "compiled": 8.5}})],
              "host_measured": {"host_matmul_gflops": 761, "host_memory_gbps": {"triton": 11, "compiled": 12}}}


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A home of the test's own: the generated and the committed profiles' places in it, never the user's."""
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))
    (tmp_path / "home" / "hardware").mkdir(parents=True)
    (tmp_path / "package").mkdir()
    return tmp_path


def _loader(side, sandbox, monkeypatch):
    loader = importlib.import_module(f"neurobrix.{side}.prism.loader")
    monkeypatch.setattr(loader, "GENERATED_DIR", sandbox / "home" / "hardware")
    monkeypatch.setattr(loader, "HARDWARE_DIR", sandbox / "package")
    return loader


def _write(where, name, data):
    path = where / f"{name}.yml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("side, engine", SIDES)
def test_a_generated_profile_from_before_the_keys_loads_without_its_unkeyed_figures(sandbox, monkeypatch, side,
                                                                                    engine):
    loader = _loader(side, sandbox, monkeypatch)
    path = _write(sandbox / "home" / "hardware", "default-old", OLD_FORMAT)
    before = path.read_bytes()
    profile = loader.load_profile("default-old")
    dev = profile.devices[0]
    assert dev.runtime_context_mb is None                      # no engine's: dropped, never read as this engine's
    assert dev.runtime_total_mb == 16151                       # what names no engine by nature is kept
    assert dev.measured["h2d_gbps"] == {"triton": 8.0, "compiled": 8.5}[engine]
    assert "memory_gbps" not in dev.measured and "matmul_tflops" not in dev.measured
    assert "host_matmul_gflops" not in profile.host_measured
    assert profile.host_measured["host_memory_gbps"] == {"triton": 11, "compiled": 12}[engine]
    assert path.read_bytes() == before                         # a read writes nothing: the next launch rewrites it


def test_the_census_shadow_on_it_names_the_command_that_measures_the_context(sandbox, monkeypatch):
    """The census shadow sees no card and measures nothing (`autodetect.generated_profile`): it is refused by name,
    with the one launch that measures the Triton engine's context into the profile."""
    from nbxtensor.backend.host_memory import MemoryState
    from neurobrix.kernels import census
    from neurobrix.triton.prism import solver as S
    loader = _loader("triton", sandbox, monkeypatch)
    _write(sandbox / "home" / "hardware", "default-old", OLD_FORMAT)
    monkeypatch.setattr(S, "_census_shadow_active", lambda: True)
    monkeypatch.setattr(census, "active", lambda: True)
    profile = loader.load_profile("default-old")
    dev = profile.devices[0]
    host = MemoryState(total_mb=65536, available_mb=60000, source="test")
    with pytest.raises(S.ProfileFactMissing) as refused:
        S.PrismSolver()._device_reading(dev, float(dev.memory_mb), host, profile)
    assert 'neurobrix run --model <model> --prompt "Hello" --triton --hardware <that profile>' in str(refused.value)


@pytest.mark.parametrize("side, engine", SIDES)
def test_a_plan_on_a_card_seen_names_the_command_of_its_own_engine(sandbox, monkeypatch, side, engine):
    """A plan reading a card (here a stubbed reading: no card is touched) needs this engine's context on it, which the
    read dropped and only a launch measures: refused by name, with the launch on this engine's flag."""
    S = importlib.import_module(f"neurobrix.{side}.prism.solver")
    MB = importlib.import_module(f"neurobrix.{side}.prism.memory_budget")
    loader = _loader(side, sandbox, monkeypatch)
    _write(sandbox / "home" / "hardware", "default-old", OLD_FORMAT)
    profile = loader.load_profile("default-old")
    dev = profile.devices[0]
    seen = MB.DeviceReading(kind="device", capacity_mb=16151, free_mb=15845, own_context_mb=0, measured=True,
                            source="test: a card seen")
    monkeypatch.setattr(S, "read_device_sharing", lambda _i: seen)
    flag = {"triton": "--triton", "compiled": "--compiled"}[engine]
    with pytest.raises(S.ProfileFactMissing) as refused:
        S.PrismSolver()._device_reading(dev, float(dev.memory_mb), None, profile)
    assert f'neurobrix run --model <model> --prompt "Hello" {flag} --hardware <that profile>' in str(refused.value)


@pytest.mark.parametrize("side, engine", SIDES)
def test_a_committed_profile_with_a_figure_of_no_engine_is_still_refused(sandbox, monkeypatch, side, engine):
    loader = _loader(side, sandbox, monkeypatch)
    _write(sandbox / "package", "card-16g-old", OLD_FORMAT)
    with pytest.raises(ValueError, match=r"`runtime_context_mb: 306` names no engine"):
        loader.load_profile("card-16g-old")


@pytest.mark.parametrize("side, engine", SIDES)
def test_a_vendor_file_with_a_figure_of_no_engine_is_still_refused(sandbox, monkeypatch, side, engine):
    """A generated profile with no `measured` block reads its architecture's vendor file's: never dropped from there."""
    loader = _loader(side, sandbox, monkeypatch)
    data = copy.deepcopy(OLD_FORMAT)
    data["devices"][0] = dict(CARD, runtime_context_mb={"triton": 333, "compiled": 330})
    _write(sandbox / "home" / "hardware", "default-new", data)
    monkeypatch.setattr(loader, "vendor_block",
                        lambda d, block: {"memory_gbps": 789} if block == "measured" else None)
    with pytest.raises(ValueError, match=r"`memory_gbps: 789` names no engine"):
        loader.load_profile("default-new")
