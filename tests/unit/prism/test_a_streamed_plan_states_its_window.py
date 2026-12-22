"""A streamed plan states the device bytes it holds at its worst moment - its window - and the
unified-memory reservation takes that, not the components' sum.

The Mac (2026-10-03 21:59): b859a41f reserved `planned_memory_mb` on a unified host, and for a
layer_streaming plan that is every component at full residency (granite-speech 18 085 MB), so
granite, Janus, orpheus and Flex were never admitted on a 24 GB Mac. The window is what stays
resident beside the segments plus the largest segment's weights and the activations alive with it.

What would this file do if the code were wrong? The window not set on a streamed plan -> the first
test RED; the reservation taking total_memory_mb on a streamed plan -> the second RED.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tests.conftest import installed_container
from tests.unit._pre_contract_prompts import child_env

REPO = Path(__file__).resolve().parents[3]
MODEL = "TinyLlama-1.1B-Chat-v1.0"
from one_name import cli_name  # noqa: E402  (the one name a command line passes; tools/one_name.py)
from tests.unit.workshop_configuration import the_workshop_configuration  # noqa: E402


@pytest.mark.usefixtures("branch_side")     # the plan is a Triton one: its vendor file is read on the Triton side
def test_a_streamed_plan_states_a_window_inside_its_rung(tmp_path, monkeypatch):
    # the child, and the one name it takes, read the container this test is served
    monkeypatch.setenv("NEUROBRIX_CACHE", str(installed_container(MODEL).parent))
    # `v100-16g` is the committed profile of the card the scenario was measured on; the rack's
    # generated `default-ff6008b7` is gitignored, absent from a worktree and from every other
    # machine (register 102), where this cell failed on an empty stdout (2026-10-12).
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "NBX_CENSUS": "1", "NBX_CENSUS_DEVICES": "1",
           "NBX_FORCE_STRATEGY": "layer_streaming", "NBX_PRISM_BUDGET_MB": "2048",
           "PYTHONPATH": str(REPO / "src"), "PYTHONNOUSERSITE": "1"}
    env = child_env(env, tmp_path)      # an installed container built before the tokenizer contract
    with the_workshop_configuration():
        r = subprocess.run([sys.executable, "-m", "neurobrix", "run", "--model", cli_name(MODEL), "--prompt", "hi",
                            "--max-tokens", "4", "--triton", "--hardware", "v100-16g",
                            "--explain-plan", "--json"], env=env, capture_output=True, text=True,
                           timeout=600, cwd=str(REPO))
    t = r.stdout
    assert "{" in t, (r.stderr or t)[-1500:]
    plan = json.loads(t[t.index("{"):])
    plan = plan.get("plan", plan)
    assert plan["strategy"] == "layer_streaming", plan["strategy"]
    w = plan["device_window_mb"]
    # a 2 048 MB rung: the volta file's measured Triton runtime growth (911 MB, the envelope for a model this store has
    # not measured) comes off the rung too, and 1 024 left no room for any segment (2026-10-28)
    assert w is not None and 0 < w <= 2048 < plan["planned_memory_mb"], (w, plan["planned_memory_mb"])
    # The 1 024 MB rung less the profile's drain cliff leaves no room for a segment (942 - 1 907 on a
    # V100-16GB): the cut is taken against the rung less the drain floor, and the plan states the
    # cliff its card then drains at - at least the floor, under the profile's (merge-queue-25).
    from neurobrix.core.config.loader import get_vendor_config
    mem = get_vendor_config("nvidia", "volta")["memory"]
    (cliff,) = plan["deferred_drain_cliffs"].values()
    assert mem["deferred_drain_floor_bytes"] <= cliff < mem["deferred_drain_cliff_bytes"], cliff
    assert "drain floor" in plan["why"], plan["why"]


def test_the_unified_reservation_takes_the_window_of_a_streamed_plan():
    from neurobrix.pytorch.prism.solver import unified_device_bytes
    unified = NS(devices=[NS(has_unified_memory=True)])
    assert unified_device_bytes(NS(total_memory_mb=18085.0, device_window_mb=9000.0), unified) == 9000 << 20
    assert unified_device_bytes(NS(total_memory_mb=18085.0, device_window_mb=None), unified) == 18085 << 20
    assert unified_device_bytes(NS(total_memory_mb=18085.0, device_window_mb=9000.0),
                                NS(devices=[NS(has_unified_memory=False)])) == 0
