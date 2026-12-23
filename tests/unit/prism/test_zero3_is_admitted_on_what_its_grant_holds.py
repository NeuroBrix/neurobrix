"""`_try_zero3` admits a component on the activation figure the grant holds it at (`_live_activation_mb`): the peak as
profiled in the compiled engine, that peak times the arena's measured factor in Triton. Admitted on the bare peak, Sana
4K's decoder was a zero3 candidate at 24 GB (20 480 MB under 21 758 usable), the grant refused it at 27 648 MB, and the
cut in slices, tried only where nothing holds the component, had not been tried: no plan at 24 GB where 16 GB had one."""
from __future__ import annotations

import importlib
from types import SimpleNamespace as NS

import pytest

MB = 1024 * 1024
FACTOR, USABLE, WINDOW = 1.35, 21758.0, 18.0


def _admitted(branch, activation_mb):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = mod.PrismSolver()
    s._mode = "triton" if branch == "triton" else "compiled"
    s._fresh_devices, s._usable_mb = list, lambda d: USABLE
    s._zero3_window_mb = lambda container, name, resident=0.0: WINDOW
    s._expert_store_floor = lambda *a: None
    s._get_component_dtype = lambda container, name: "float16"
    s._host_ram_ledger = lambda *a, **k: NS(fits=True)
    if branch == "triton":
        s._triton_arena_factor = lambda on=None: FACTOR
    card = NS(device_string="cuda:0", capacity_mb=24576.0, get_cost_multiplier=lambda dtype: 1.0)
    vae = mod.ComponentMemory(component_name="vae", weight_bytes=200 * MB, activation_bytes=int(activation_mb * MB), overhead_bytes=0)
    return s._try_zero3([("vae", vae)], {}, [card], {}, NS(devices=[]), None) is not None


@pytest.mark.parametrize("branch,holds,overflows", [
    ("triton", (USABLE - WINDOW) / FACTOR - 1, (USABLE - WINDOW) / FACTOR + 1), ("triton", 1000.0, 20480.0),
    ("pytorch", USABLE - WINDOW - 1, USABLE - WINDOW + 1), ("pytorch", 20480.0, 27648.0)])
def test_a_component_is_admitted_where_its_grant_holds_it(branch, holds, overflows):
    assert _admitted(branch, holds) is True
    assert _admitted(branch, overflows) is False
