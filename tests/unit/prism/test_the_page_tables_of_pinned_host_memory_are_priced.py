"""A card maps the host memory a streamed component pins through page tables held in its own memory, 8 bytes per 4 KiB
page, that no process's figure shows. Both Prisms price them beside a zero3 component or a discrete expert store: a
56.5 GB language model pinned beside a V100-32GB took 110 MB nobody had counted, and its expert store, sized to the last
MB, ran out of memory (2026-12-29). No card."""
import importlib
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.usefixtures("branch_side")      # a vendor file is read by a process that chose its side

MIB = 1024 * 1024
SIDES = ("pytorch", "triton")


def _mem(weight_mb):
    return NS(weight_mb=weight_mb, overhead_bytes=3 * MIB, total_bytes=int(weight_mb * MIB))


def _costs(side, strategy, unified=False, dtype="float16"):
    ledger = importlib.import_module(f"neurobrix.{side}.prism.host_ram_ledger")
    plan = NS(component_memory={"lm": _mem(51200.0), "whole": _mem(100.0)}, kv_cache_plan=None,
              components={"lm": NS(strategy=strategy, device="cuda:0", shard_map=None),
                          "whole": NS(strategy="lazy", device="cuda:0", shard_map=None)})
    dev = NS(device_string="cuda:0", spec=NS(brand="nvidia", architecture="volta"),
             get_cost_multiplier={"bfloat16": 2.0, "float16": 1.0}.__getitem__)
    costs = ledger.zero3_device_costs(
        plan, {"cuda:0": dev}, dev, None, {"lm": 7 * MIB}, None, 0, 0, is_unified=lambda d, p: unified,
        live_act_mb=lambda m, d=None: 11.0, graph_constants_mb=lambda c, n, d: 5.0,
        comp_dtype=lambda c, n: dtype, dealt_mb=None, container=None)
    return {n: c / MIB for n, c in costs.items()}


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("strategy", ("zero3", "expert_store"))
def test_a_streamed_component_costs_its_card_the_tables_of_its_pinned_copy(side, strategy):
    assert _costs(side, strategy) == {"lm": 3 + 7 + 11 + 100, "whole": 100}


@pytest.mark.parametrize("side", SIDES)
def test_a_unified_store_pins_nothing_and_holds_its_graph_constants(side):
    assert _costs(side, "expert_store", unified=True) == {"lm": 3 + 7 + 11 + 5, "whole": 100}


@pytest.mark.parametrize("side", SIDES)
def test_the_tables_are_those_of_the_bytes_the_host_holds(side, monkeypatch):
    """At the width the engine holds them in; a family that states no share is not priced."""
    from neurobrix.core.config import loader
    assert _costs(side, "expert_store", dtype="bfloat16")["lm"] == 3 + 7 + 11 + 200    # a card that widens BF16
    monkeypatch.setattr(loader, "declared_memory_fact", lambda *a, **kw: (None, "stated nowhere"))
    assert _costs(side, "expert_store")["lm"] == 3 + 7 + 11


@pytest.mark.parametrize("arch, cc", (("volta", "7.0"), ("ampere", "8.6"), ("hopper", "9.0")))
def test_every_nvidia_card_reads_its_familys_share(arch, cc):
    from neurobrix.core.config.loader import declared_memory_fact
    share, why = declared_memory_fact("pinned_host_page_table_share", "nvidia", arch, cc)
    assert share == 8 / 4096 and "measured" in why
    assert declared_memory_fact("pinned_host_page_table_share", "amd", "cdna2", None)[0] is None
