"""A test that binds the library's process state leaves it as it found it: the cells after it in the same worker read
what a fresh process reads, whatever the order of the files.

A census, a benchmark or a tool binds the library for a one-shot process (the compile target, the device description,
the hardware profile); a pytest worker runs many files one after the other. Until 2026-12-24 the benchmark's
`instances.bind_profile` left the V100 target bound behind it and the vendor-tile convolution cell, green alone, went red
after it (a 16-channel convolution priced lighter in chunks), and the conv-retirement tool's cells left the Volta file
bound (`conv_unit_routed.bind_profile`, never closed: the library's active hardware read `('nvidia', 'volta')` after
them). The restore is `tests/conftest.py::_library_bindings_restored` (autouse) and `conv_unit_routed.release_profile`.
The Apple census-shadow cell binds the Apple description and restores it with its own fixture; it stays a polluter
here so that a cell written after it without that fixture is caught too.

Each polluter is run in a fresh pytest process before the victims and after them. The victims: the tile cell, and a
probe that prints the library's active hardware description (`nbxtensor.tuning.active_hardware`), compared with what
it prints alone. What this file does if a restore is gone: the probe after the polluter names another description, or
the tile cell fails -> RED, for that polluter, in the order polluter-then-victims.

The benchmark's polluter cell plans the installed TinyLlama: where it is not installed it skips before it binds
anything, so the census cell that binds the same target through the same door (`census._bind_target(hardware, None)`)
is run too.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("nbxtensor")

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().relative_to(REPO).as_posix()
PROBE_ENV = "NBX_ORDER_PROBE"
PROBE = f"{HERE}::test_the_probe_prints_the_library_s_active_hardware"
TILE = ("tests/unit/tiling/test_a_vendor_s_tile_runs_its_video_convolutions_in_chunks.py"
        "::test_the_ones_that_hold_as_much_go_with_it_and_a_small_one_stays_whole")
POLLUTERS = {
    "benchmark_bind_profile": ("tests/unit/benchmarks/test_the_nbxtensor_bench_judges_right_before_fast.py"
                               "::test_an_op_the_plan_cuts_at_op_level_is_named_never_instanced_whole"),
    "census_v100_target": ("tests/unit/census/test_a_census_cell_leaves_the_compile_target_unbound.py"
                           "::test_binding_a_v100_target_takes_effect_inside_the_cell"),
    "apple_census_shadow": ("tests/unit/kernels/test_the_census_shadow_reads_the_bucket_ladder_on_apple.py"
                            "::test_the_shadow_binds_the_apple_vendor_profile_from_its_hardware_profile"),
    "conv_tool_volta_file": "tests/unit/tools/test_a_conv_key_is_retired_only_if_no_width_forms_it.py",
}
_LINE = re.compile(r"^ORDER_PROBE (.*)$", re.M)
_OUTCOME = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) (\S+)", re.M)


def test_the_probe_prints_the_library_s_active_hardware():
    """Run only inside the child processes below (`NBX_ORDER_PROBE` set): what the library holds at this point."""
    if not os.environ.get(PROBE_ENV):
        pytest.skip("the order probe runs only in the child processes of this file")
    from nbxtensor import tuning
    try:
        answer = repr(tuning.active_hardware())
    except Exception as e:                           # the answer of a host with no driver, compared as it is
        answer = f"{type(e).__name__}"
    print(f"\nORDER_PROBE {answer}")


def _run(*nodes):
    """({node: outcome}, probe answers, output) of one fresh pytest process running `nodes` in that order. The
    polluter's own verdict is not this file's question (the benchmark cell reads a container this machine may hold in an
    older format): it has bound the library either way before it asserts."""
    from tests.conftest import REAL_ENV
    env = dict(os.environ, **{PROBE_ENV: "1"})
    for k, v in REAL_ENV.items():                    # the caller's own cache, where the benchmark finds its container
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-s", "-rA", "-p", "no:cacheprovider",
                           "-p", "no:randomly", "-p", "no:xdist", *nodes],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=900)
    out = proc.stdout + proc.stderr
    return {node: outcome for outcome, node in _OUTCOME.findall(out)}, _LINE.findall(out), out


@pytest.fixture(scope="module")
def alone():
    """The probe's answer in a process where nothing ran before it."""
    outcomes, answers, out = _run(PROBE)
    assert outcomes.get(PROBE) == "PASSED" and len(answers) == 1, out[-3000:]
    return answers[0]


@pytest.mark.parametrize("order", ["polluter_first", "victims_first"])
@pytest.mark.parametrize("name", sorted(POLLUTERS))
def test_the_cells_after_a_binding_cell_read_what_a_fresh_process_reads(alone, name, order):
    polluter = POLLUTERS[name]
    nodes = (polluter, TILE, PROBE) if order == "polluter_first" else (TILE, PROBE, polluter)
    outcomes, answers, out = _run(*nodes)
    assert outcomes.get(TILE) == "PASSED" and outcomes.get(PROBE) == "PASSED", f"{name} ({order}): {out[-4000:]}"
    assert answers == [alone], f"{name} ({order}): the library holds {answers} after it, {alone!r} alone"
