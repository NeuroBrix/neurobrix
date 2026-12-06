"""A hardware profile without a `measured:` block (an auto-generated one, the Mac's) takes the device's and the host's
measured facts from the TRACKED vendor file of its DEVICE (the chip file its compute capability names, else its architecture's, config/vendors/<brand>/*.yml — the kernels' own resolution); a profile
that carries its own keeps them; a vendor file without the block gives None — never an invented figure.

What this test would do if the code were wrong: a loader that reads the profile only leaves `measured` None for the
test profile and the first assertion fails. Injection seen red on 2026-10-25, restored green.
"""
from neurobrix.pytorch.prism import loader as L
import pytest

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

V = {"measured": {"source": "test", "matmul_tflops": {"compiled": {"float16": 1.0, "float32": 0.5},
                                                     "triton": {"float16": 2.0, "float32": 0.7}},
                  "memory_gbps": {"compiled": 10.0, "triton": 11.0}, "h2d_gbps": {"compiled": 1.0, "triton": 1.5}},
     "host_measured": {"source": "test", "host_matmul_gflops": {"compiled": 100.0, "triton": 120.0},
                       "host_memory_gbps": {"compiled": 20.0, "triton": 22.0}}}


def test_the_vendor_file_supplies_the_blocks_a_profile_lacks(monkeypatch):
    import neurobrix.core.config.loader as CL
    monkeypatch.setattr(CL, "vendor_config_for_device", lambda vendor, arch, cc, **kw: dict(V))
    p = L.load_profile("test_profile")                      # the committed test profile carries no measured block
    # each figure as the compiled engine (this loader's) keeps it
    assert p.devices[0].measured == {"source": "test", "matmul_tflops": {"float16": 1.0, "float32": 0.5},
                                     "memory_gbps": 10.0, "h2d_gbps": 1.0}
    assert p.host_measured == {"source": "test", "host_matmul_gflops": 100.0, "host_memory_gbps": 20.0}


def test_a_profile_s_own_block_wins_and_a_vendor_without_one_gives_none(monkeypatch):
    import neurobrix.core.config.loader as CL
    monkeypatch.setattr(CL, "vendor_config_for_device", lambda vendor, arch, cc, **kw: {"measured": {"source": "vendor"}})
    p = L.load_profile("v100-16g")                          # carries its own measured block (the rack's, 2026-10-24)
    assert p.devices[0].measured["source"] != "vendor" and "matmul_tflops" in p.devices[0].measured
    monkeypatch.setattr(CL, "vendor_config_for_device", lambda vendor, arch, cc, **kw: {})
    assert L.load_profile("test_profile").devices[0].measured is None
    assert L.load_profile("test_profile").host_measured is None


def test_the_chip_file_is_read_before_the_family_file(tmp_path, monkeypatch):
    """The Mac, 2026-10-25 17:20: the M4 Pro's facts live in apple/apple_m4_pro.yml (compute_capability apple-m4-pro),
    not in the family file apple_silicon.yml the architecture names — the estimate found none. The loader now resolves
    the device's vendor file by the kernels' own rule (the chip file first)."""
    import yaml
    from neurobrix.core.config import loader as CL
    root = tmp_path / "vendors" / "apple"; root.mkdir(parents=True)
    # The engine's half of each device only (its measured facts); the identification a device is found by —
    # `architecture`, `compute_capability` — is the library's half (nbxtensor/backend/devices/apple), merged in.
    (root / "apple_silicon.yml").write_text(yaml.safe_dump({}))
    (root / "apple_m4_pro.yml").write_text(yaml.safe_dump({
        "measured": {"source": "test", "matmul_tflops": {"float16": 6.0}, "memory_gbps": 224, "h2d_gbps": 58}}))
    monkeypatch.setattr(CL, "CONFIG_ROOT", tmp_path)
    from neurobrix.pytorch.prism.loader import vendor_block
    dev = {"brand": "apple", "architecture": "apple_silicon", "compute_capability": "apple-m4-pro"}
    assert (vendor_block(dev, "measured") or {}).get("memory_gbps") == 224
    family = {"brand": "apple", "architecture": "apple_silicon", "compute_capability": "apple-m9"}
    assert vendor_block(family, "measured") is None                       # the family file carries none: nothing invented
    # The Mac's GENERATED profile (default-9f169c79, 17:37): autodetect writes compute_capability "0.0" for every
    # non-NVIDIA device; the chip file is found by the arch string of the model name ("Apple M4 Pro" -> "apple-m4-pro",
    # the Metal backend's own rule). Seen red 2026-10-25 (None: no estimate on 0 of 98 Metal plans).
    generated = {"brand": "apple", "architecture": "apple_silicon", "compute_capability": "0.0", "model": "Apple M4 Pro"}
    assert (vendor_block(generated, "measured") or {}).get("memory_gbps") == 224
    assert CL.device_arch_string("Apple M4 Pro") == "apple-m4-pro"


def test_the_mac_s_generated_profile_reads_the_m4_pro_s_measured_facts():
    """The pinned Mac profile (`_pinned_machine.APPLE_M4_PRO`, the generated entry as it is: compute_capability "0.0",
    model "Apple M4 Pro") loads with the chip file's `measured:` block (config/vendors/apple/apple_m4_pro.yml, measured
    2026-10-25 05:16 on the M4 Pro) — the time estimate's facts, and the pool's reservation the budget law reads. Seen
    red 2026-10-25 17:37 (measured None, estimated_s None on 98/98, PixArt's single_gpu lost to lifecycle on a budget
    sized by the moment)."""
    from tests.unit.prism._pinned_machine import APPLE_M4_PRO, profile
    p = profile(APPLE_M4_PRO)
    assert p.devices[0].measured and p.devices[0].measured.get("memory_gbps"), p.devices[0].measured
    assert p.host_measured and p.host_measured.get("host_memory_gbps"), p.host_measured
