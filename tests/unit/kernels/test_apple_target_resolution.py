"""The autotune budget must resolve on a real Mac — and NOTHING else may move.

`arch_smem_budget()` asks the Triton driver for the target arch and matches it
against each profile's declared `compute_capability`. That works for NVIDIA
(which reports `7.0`) and AMD (`gfx90a`), and it could never work for Apple:
the Triton Metal target reports the Metal DEVICE NAME, lowercased and
hyphenated — measured on an M4 Pro, 2026-09-05, it says **`apple-m4-pro`**
where `apple/apple_silicon.yml` declares **`apple9`**. No string match, so the
budget resolved to `None`, so `configs_within_smem_budget` returned the space
untouched and the 32 KB filter the profile exists for **silently did not
apply**: all 17 Volta tiles were offered on a device where the largest needs
72 KB.

The fix is a profile-declared prefix list (`compute_capability_matches`), read
by the resolver. It is data, so a new chip family is a YAML line.

**This file is the proof that it costs nothing anywhere else.** The values
below were captured from the resolver BEFORE the change and are asserted
after it. If a future edit moves a single NVIDIA or AMD budget, or a single
config in the Volta or Ampere space, these fail.
"""

from __future__ import annotations

import pytest

from nbxtensor.ops import _configs
from nbxtensor.ops._configs import arch_smem_budget, configs_within_smem_budget
from nbxtensor.ops.matmul import _MATMUL_AUTOTUNE_AMPERE_PLUS, _MATMUL_AUTOTUNE_VOLTA
from neurobrix.core.config.loader import vendor_file  # the device whole: engine file + library half

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)


class _Target:
    def __init__(self, arch):
        self.arch = arch


class _Driver:
    def __init__(self, arch):
        self._target = _Target(arch)

    def get_current_target(self):
        return self._target


def _budget_for(arch):
    """Resolve the budget as if the engine's target reported `arch`.

    It used to fake `triton.runtime.driver._active`, which is what the engine
    asked when this test was written. It does not any more: since the
    launcher converged, the arch comes from `launcher.target()` — the
    hardware profile, never a driver probe, because the probe imports torch
    (R33). Faking the driver therefore controlled nothing and every case
    resolved to whatever the real machine is.

    The cached target and the recorded profile are both cleared, because a
    stale one of either would leak the previous parameter's answer into this
    one.
    """
    from triton.backends.compiler import GPUTarget

    from nbxtensor.backend import launcher
    from nbxtensor.ops import _configs

    saved = launcher._TARGET
    launcher._TARGET = GPUTarget("cuda", arch, 32)
    _configs._ACTIVE_PROFILE.clear()
    try:
        return arch_smem_budget()
    finally:
        launcher._TARGET = saved
        _configs._ACTIVE_PROFILE.clear()


# Captured from the resolver BEFORE `compute_capability_matches` existed.
# Every row here must keep its value for ever; the two Apple rows are the
# only ones the change was allowed to move, and they are asserted separately.
_BUDGETS_THAT_MUST_NOT_MOVE = {
    70: 98304,          # V100, exact match on "7.0"
    # 75 and 89 MOVED on 2026-11-17 (GitHub issue 6), to the per-block budgets NVIDIA documents for them (CUDA
    # Programming Guide, Table 34): their own profiles replaced Volta's and Ampere's larger budgets. Both cards were
    # refused by name before (no turing or ada profile), so no run that worked moves.
    75: 65536,          # T4, exact on "7.5" (nvidia/turing.yml)
    # 80 and 86 MOVED with nbxtensor's documented figures (1188, 2026-11-19; CUDA Programming Guide, Table 34): 8.0 reads
    # the 163 KB NVIDIA documents (the file said 164 KB), and 8.6, still resolved by major to ampere's file, reads the
    # 99 KB that file documents for 8.6 itself, never 8.0's.
    80: 166912,         # A100, exact on "8.0"
    86: 101376,         # 3090 / A10, ampere's file, its 8.6 entry
    89: 101376,         # RTX 4070, exact on "8.9" (nvidia/ada.yml)
    90: 232448,         # H100, exact on "9.0"
    "gfx908": 65536,    # CDNA1
    "gfx90a": 65536,    # CDNA2, exact
    "gfx942": 65536,    # CDNA3: 64 KB per workgroup (Triton v3.8.0 TargetFeatures.cpp; 160 KB was CDNA4's, fixed 2026-11-06)
    "gfx950": 163840,   # CDNA4, exact
    "gfx1101": 65536,   # RDNA3 by its family's prefix
    "apple9": 32768,    # the declared family, still exact-matched
    "unknown": None,    # no profile -> no filtering, untouched
}


@pytest.mark.parametrize("arch,expected",
                         sorted(_BUDGETS_THAT_MUST_NOT_MOVE.items(), key=str))
def test_no_other_architecture_changed_budget(arch, expected):
    assert _budget_for(arch) == expected


def test_a_real_apple_target_now_resolves():
    """The defect this change exists for: before it, both were None."""
    assert _budget_for("apple-m4-pro") == 32768
    assert _budget_for("apple-m1") == 32768


def test_a_non_apple_target_cannot_reach_the_new_branch():
    """The new match only fires for profiles that DECLARE prefixes, and only
    `apple/apple_silicon.yml` does. An arch that happens to share a prefix
    with nothing must still resolve to None rather than borrow a budget."""
    assert _budget_for("apple") is None          # shorter than the prefix
    assert _budget_for("banana-m4") is None
    assert _budget_for("gfx-m4-pro") is None


def test_only_apple_profiles_declare_matches_and_the_family_one_is_the_fallback():
    """Written when one Apple profile existed. Since 2026-09-10 there is one
    profile per reported variant (each claiming its exact name) and the family
    profile keeps the broad `apple-m` prefix as the loud fallback; the merge of
    2026-09-13 put both designs in one tree and the pins above kept passing.
    So the guard is: only Apple profiles declare prefixes, every variant's
    prefix is longer than the family's, and no two profiles claim one prefix."""
    import yaml
    declaring = {}
    for path in sorted(_configs.Path(__file__).resolve().parents[3]
                       .glob("src/neurobrix/config/vendors/*/*.yml")):
        cfg = vendor_file(path) or {}
        if cfg.get("compute_capability_matches"):
            declaring[f"{path.parent.name}/{path.stem}"] = [
                str(m).strip().lower() for m in cfg["compute_capability_matches"]]
    # AMD's RDNA files declare their family's other gfx targets (2026-11-06): gfx prefixes, exact gfx targets first
    amd = {k: ms for k, ms in declaring.items() if k.startswith("amd/")}
    assert all(m.startswith("gfx") for ms in amd.values() for m in ms), amd
    declaring = {k: ms for k, ms in declaring.items() if not k.startswith("amd/")}
    assert declaring and all(k.startswith("apple/") for k in declaring), declaring
    assert declaring["apple/apple_silicon"] == ["apple-m"], "the family profile is the fallback"
    claimed = [m for k, ms in declaring.items() if k != "apple/apple_silicon" for m in ms]
    assert len(claimed) == len(set(claimed)), "two profiles claim one prefix"
    assert all(m.startswith("apple-m") and len(m) > len("apple-m") for m in claimed), claimed


# --- the config spaces themselves, by value ---------------------------------

def _signature(configs):
    return [dict(sorted(c.kwargs.items()),
                 num_stages=c.num_stages, num_warps=c.num_warps)
            for c in configs]


_VOLTA_AT_32K = [
    {"BLOCK_K": 32, "BLOCK_M": 32, "BLOCK_N": 32, "GROUP_M": 8, "num_stages": 4, "num_warps": 2},
    {"BLOCK_K": 64, "BLOCK_M": 32, "BLOCK_N": 32, "GROUP_M": 8, "num_stages": 4, "num_warps": 2},
    {"BLOCK_K": 32, "BLOCK_M": 32, "BLOCK_N": 64, "GROUP_M": 8, "num_stages": 4, "num_warps": 2},
    {"BLOCK_K": 32, "BLOCK_M": 32, "BLOCK_N": 64, "GROUP_M": 8, "num_stages": 5, "num_warps": 2},
    {"BLOCK_K": 32, "BLOCK_M": 32, "BLOCK_N": 128, "GROUP_M": 8, "num_stages": 3, "num_warps": 4},
    {"BLOCK_K": 32, "BLOCK_M": 64, "BLOCK_N": 32, "GROUP_M": 8, "num_stages": 5, "num_warps": 2},
    {"BLOCK_K": 32, "BLOCK_M": 64, "BLOCK_N": 64, "GROUP_M": 8, "num_stages": 2, "num_warps": 4},
    {"BLOCK_K": 32, "BLOCK_M": 64, "BLOCK_N": 64, "GROUP_M": 8, "num_stages": 3, "num_warps": 4},
    {"BLOCK_K": 32, "BLOCK_M": 64, "BLOCK_N": 64, "GROUP_M": 8, "num_stages": 4, "num_warps": 4},
    {"BLOCK_K": 32, "BLOCK_M": 64, "BLOCK_N": 128, "GROUP_M": 8, "num_stages": 2, "num_warps": 4},
]


def test_the_volta_space_is_unchanged_at_its_own_budget():
    """17 of 17 survive 96 KB — the pin `test_smem_budget.py` opens with,
    restated here so this change is covered by its own file too."""
    assert len(_signature(configs_within_smem_budget(
        _MATMUL_AUTOTUNE_VOLTA, 96 * 1024))) == 17


def test_the_volta_space_is_unchanged_with_no_budget():
    assert (_signature(configs_within_smem_budget(_MATMUL_AUTOTUNE_VOLTA, None))
            == _signature(_MATMUL_AUTOTUNE_VOLTA))


def test_the_apple_selection_is_exactly_the_ten_that_fit():
    """The 10 of 17 the Dell workstream computed, now actually reachable on a
    Mac. Pinned by VALUE: a count alone would not catch a swap."""
    got = _signature(configs_within_smem_budget(_MATMUL_AUTOTUNE_VOLTA, 32768))
    assert got == _VOLTA_AT_32K


def test_the_ampere_space_is_unchanged():
    assert len(configs_within_smem_budget(
        _MATMUL_AUTOTUNE_AMPERE_PLUS, 164 * 1024)) == 25
