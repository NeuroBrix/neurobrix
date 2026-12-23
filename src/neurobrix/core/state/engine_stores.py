"""THE ENGINE'S USER-FOLDER STORES: every store the engine keeps under its home (`core.paths.engine_home()`, default
~/.neurobrix, else $NEUROBRIX_HOME), declared once here with where it lives and how it keeps the two branches apart
(RED_LINES A.3: the PyTorch branch never reads a value the Triton branch measured, and the reverse).

The home's layout (`core.paths`, 2026-12-21):
  * config/: what a person chose and what the machine is, common to both branches (paths.json, the license
    acceptances, the generated hardware profiles, the setup probe);
  * cache/: the extracted containers, one copy for both branches (unchanged); store/: the downloaded containers;
  * .cache/: everything the engine writes while it works and can write again. .cache/<branch>/ holds what one branch
    wrote (`paths.branch_cache`): its measured records, its replay cache, its render checkpoints; a neutral work
    file sits directly in .cache/. The quantized weights stay in cache/quant/<branch>/: for a model imported with
    --drop-original-weights they are its only weights. The default daemon's socket, pid and log stay at the home
    itself, where every client looks for them (docs/reference/wire-protocol.md).
Nothing is read where an engine before this layout kept it: what can be measured again is measured again. The files
a person wrote or may have edited (paths.json, the license acceptances, the rig protocols, the generated hardware
profiles) are moved once into config/ by the
configuration's door (`paths.move_user_choices_once`), and a render's checkpoint once into its branch's directory when
the same render starts again: the rows that name an old place declare it beside the new one.

A store is one of:
  * BRANCH_DIR: what one branch's execution measured or produced, kept in that branch's part of the cache
    (.cache/<branch>/, `branch_key`): the other branch never opens it.
  * ONE_BRANCH: written and read by one branch only (`owner`); every module that names it lives in that branch.
  * NEUTRAL: no branch measured it (a machine fact, a setting, a name record, process plumbing, a user's report).

`STORES` is checked against the code by tests/unit/core/test_every_engine_home_store_is_declared_with_its_branch_key.py:
every path the engine builds from its home (and every module that builds one in the calibration store) is one of
these rows, and a row no code builds any more is refused. Pure Python, no torch, no nbxtensor: both branches read it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

#: the engine's two branches, the names of their parts of the work cache (`branch_door.side_of`)
BRANCHES = ("pytorch", "triton")

BRANCH_DIR = "branch_dir"
ONE_BRANCH = "one_branch"
NEUTRAL = "neutral"
KEYINGS = (BRANCH_DIR, ONE_BRANCH, NEUTRAL)


def branch_key(branch: Optional[str] = None) -> str:
    """The directory of `branch`'s part of the work cache (.cache/<branch>/, `paths.branch_cache`); None: the branch this
    process runs (the one door, `branch_door.side()`). Any other name is refused by name."""
    if branch is None:
        from neurobrix import branch_door
        branch = branch_door.side()
    if branch not in BRANCHES:
        raise ValueError(f"ZERO FALLBACK: no engine store part for branch {branch!r}; expected one of {BRANCHES}")
    return branch


@dataclass(frozen=True)
class Store:
    """One store under the engine home. `paths`: each path the code builds from the home, as the test reads it (the
    literal segments joined by "/", a computed one as `{its expression}`; a door of `core.paths` counts as the place it
    names: `config_dir()` config, `work_cache()` .cache, `branch_cache()` .cache/{branch}, `store_dir()` store); `calibration`: a file kept in
    a model's calibration directory of a branch (`core/dtype/calibration.store_dir`) instead. `modules`: the modules
    that build it. `owner`: the branch of a ONE_BRANCH store."""
    name: str
    keying: str
    reason: str
    modules: Tuple[str, ...]
    paths: Tuple[str, ...] = ()
    calibration: bool = False
    owner: Optional[str] = None


STORES: Tuple[Store, ...] = (
    # --- config/: what a person chose and what the machine is, common to both branches ---------------------------
    Store("configuration", NEUTRAL,
          "the home's settings and machine facts, common to both branches; a file a person wrote at the root (a rig "
          "protocol) is moved once into it under its own name",
          ("neurobrix.core.paths",), paths=("config", "config/{old.name}")),
    Store("machine configuration", NEUTRAL,
          "where the home, models and store are, and the settings a person chose: config/paths.json under "
          "~/.neurobrix whatever the home (it says where the home is); moved once from the root by the "
          "configuration's door",
          ("neurobrix.core.paths",), paths=("config/paths.json", "paths.json")),
    Store("license acceptances", NEUTRAL,
          "the licenses the person accepted, a name record; moved once from the root by the configuration's door",
          ("neurobrix.core.paths",), paths=("config/license_acceptances.json", "license_acceptances.json")),
    Store("generated hardware profiles", NEUTRAL,
          "the machine's detected devices, one place per machine whichever branch detected them; a profile at the old "
          "hardware/ is moved once into config/hardware/ by the configuration's door (a person may have edited it)",
          ("neurobrix.pytorch.prism.loader", "neurobrix.triton.prism.loader", "neurobrix.core.paths"),
          paths=("config/hardware", "config/hardware/{old.name}", "hardware")),
    Store("setup probe", NEUTRAL, "the machine's quick hardware probe",
          ("neurobrix.core.runtime.setup_resolver",), paths=("config/setup_probe_cache.json",)),
    Store("rig protocol", ONE_BRANCH,
          "the Triton certification rig's protocol file an operator places in the configuration (read only); one at "
          "the home's root is moved once into config/ by the configuration's door",
          ("neurobrix.triton.kernels.autotune_certify",), paths=("config/{name}", "config/rig_protocol.json"),
          owner="triton"),
    # --- .cache/: what the engine writes while it works and can write again ---------------------------------------
    Store("work cache", NEUTRAL,
          "the home's work cache; the calibration store keeps each branch's directory in it (`calibration.STORE_ROOT`)",
          ("neurobrix.core.paths", "neurobrix.core.dtype.calibration"), paths=(".cache",)),
    Store("model cache", NEUTRAL, "the extracted containers, as built, one copy for both branches (unchanged)",
          ("neurobrix.core.paths",), paths=("cache",)),
    Store("dictionaries", NEUTRAL,
          "the dictionaries of the text brick, as their authors publish them, one copy for both branches",
          ("neurobrix.core.components.dictionaries",), paths=("store/dictionaries/{dictionary}",)),
    Store("programs of other authors", NEUTRAL,
          "the programs a language is read with, as their authors publish them, one copy for both branches",
          ("neurobrix.core.components.outside_programs",), paths=("store/programs/{self.name}",)),
    Store("quantized weight cache", BRANCH_DIR,
          "NBXQ1 weights each branch's quantizer wrote: cache/quant/<branch>/ with the extracted models (unchanged), "
          "never in .cache/: a model imported with --drop-original-weights has no other weights",
          ("neurobrix.core.state.quant_cache_layout",), paths=("cache/quant/{branch}",)),
    Store("calibration store", BRANCH_DIR,
          "each branch's measured facts of a model: .cache/<branch>/calibration/<model>/ (the rows below)",
          ("neurobrix.core.dtype.calibration",), paths=(".cache/{branch}/calibration/{model_name}",)),
    Store("precision calibration records", BRANCH_DIR,
          "a census of one branch's conservative run (its kernels, its fp32 islands): <component>.json",
          ("neurobrix.core.dtype.calibration",), calibration=True),
    Store("routing reuse records", BRANCH_DIR,
          "the routed sets one branch's expert store saw while it decoded: <component>.routing_reuse.json",
          ("neurobrix.core.runtime.routing_reuse",), calibration=True),
    Store("runtime growth", BRANCH_DIR,
          "what one branch's runtime grew to outside its allocator, an entry per architecture: runtime_growth.json",
          ("neurobrix.core.runtime.runtime_growth",), calibration=True),
    Store("observed out-of-memory demand", BRANCH_DIR,
          "the activation floor one branch ran out of memory at, an entry per architecture: observed_demand.json",
          ("neurobrix.core.memory.observed_demand",), calibration=True),
    Store("float16 range scan", BRANCH_DIR,
          "what one branch's scan found of each component's weights against float16's range: float16_range.json",
          ("neurobrix.pytorch.prism.solver", "neurobrix.triton.prism.solver"), calibration=True),
    Store("render checkpoints", BRANCH_DIR,
          "a render's resume point, kept by the branch that rendered it; one left at the old root place is moved once "
          "into it when the same render (same fingerprint, the engine included) starts again",
          ("neurobrix.core.runtime.render_checkpoint",), paths=(".cache/{branch}/checkpoints", "checkpoints/{name}")),
    Store("first pictures", BRANCH_DIR,
          "the picture another model draws for a video that starts from one, for the time of its request",
          ("neurobrix.serving.first_picture",), paths=(".cache/{branch}/first_pictures",)),
    Store("kernel replay cache", ONE_BRANCH,
          "the Triton branch's launch sizes and the library's swept kernel settings beside them (the engine gives the "
          "library this directory)",
          ("neurobrix.triton.replay",), paths=(".cache/triton/replay_cache",), owner="triton"),
    Store("certification owed keys", ONE_BRANCH,
          "the key lists a Triton kernel certification owes another generator",
          ("neurobrix.triton.kernels.certify_generators",), paths=(".cache/triton/certify_owed",), owner="triton"),
    Store("engine Python environments", NEUTRAL, "an interpreter the engine provisions for itself",
          ("neurobrix.core.runtime.python_provision",), paths=(".cache/engine-python-{target}",)),
    Store("update check", NEUTRAL, "the last release the index named",
          ("neurobrix.cli.update_check",), paths=(".cache/update_check.json",)),
    Store("drift reports", NEUTRAL,
          "a user's report comparing the two branches (both arms' dumps, named per arm); no run reads it",
          ("neurobrix.cli.commands.drift",), paths=(".cache/drift/{args.model}",)),
    Store("serving daemon directory", NEUTRAL,
          "the default instance's socket, pid, log and request spool, at the home itself as before this layout: a "
          "client's contract (docs/reference/wire-protocol.md), so it does not move",
          ("neurobrix.serving.protocol",), paths=("",)),
    # --- store/: the downloads (unchanged) ---------------------------------------------------------------------------
    Store("container store", NEUTRAL, "the downloaded containers, as served",
          ("neurobrix.core.paths",), paths=("store",)),
)
