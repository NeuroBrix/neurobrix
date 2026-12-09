"""A vendor file put in force for one test, restored on context exit."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path


@contextmanager
def bind_vendor_file(arch: str, machine=None):
    from nbxtensor import tuning
    import nbxtensor
    devices_dir = Path(nbxtensor.__file__).resolve().parent / "backend" / "devices"
    arch_map = {"7.0": devices_dir / "nvidia" / "volta.yml", "8.0": devices_dir / "nvidia" / "ampere.yml"}
    yaml_path = arch_map.get(arch)
    if yaml_path is None:
        raise KeyError(f"bind_vendor_file: unsupported arch {arch!r}")
    if machine is not None:
        with tuning.bind_hardware(machine), tuning.bind_hardware_file(yaml_path) as prof:
            yield prof
    else:
        with tuning.bind_hardware_file(yaml_path) as prof:
            yield prof
