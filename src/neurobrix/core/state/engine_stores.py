"""THE ENGINE'S USER-FOLDER STORES: every store the engine keeps under its home (`core.paths.engine_home()`, default
~/.neurobrix, else $NEUROBRIX_HOME), declared once here with how it keeps the two branches apart (RED_LINES A.3: the
PyTorch branch never reads a value the Triton branch measured, and the reverse).

A store is one of:
  * BRANCH_DIR: a fact one branch's execution measured or produced, kept under a directory named for that branch
    (`branch_key`): the other branch never opens it. Its old unkeyed files are no longer read; the next run measures again.
  * IN_FILE: a fact one branch measured, kept in one file per model whose entries are keyed by the engine that measured
    it (`branch_door.engine_of(mode)`): each branch reads its own entry only.
  * IN_FINGERPRINT: a file whose name hashes the run's identity, the engine included: the other branch's run names
    another file.
  * ONE_BRANCH: written and read by one branch only (`owner`); every module that names it lives in that branch.
  * NEUTRAL: no branch measured it (a machine fact, a setting, a name record, process plumbing, a user's report).

`STORES` is checked against the code by tests/unit/core/test_every_engine_home_store_is_declared_with_its_branch_key.py:
every path the engine builds from its home (and every module that builds one under the calibration store) is one of
these rows, and a row no code builds any more is refused. Pure Python, no torch, no nbxtensor: both branches read it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

#: the engine's two branches, the names each keyed store files its part under (`branch_door.side_of`)
BRANCHES = ("pytorch", "triton")

BRANCH_DIR = "branch_dir"
IN_FILE = "in_file"
IN_FINGERPRINT = "in_fingerprint"
ONE_BRANCH = "one_branch"
NEUTRAL = "neutral"
KEYINGS = (BRANCH_DIR, IN_FILE, IN_FINGERPRINT, ONE_BRANCH, NEUTRAL)


def branch_key(branch: Optional[str] = None) -> str:
    """The directory a BRANCH_DIR store files `branch`'s part under; None: the branch this process runs (the one door,
    `branch_door.side()`). Any other name is refused by name."""
    if branch is None:
        from neurobrix import branch_door
        branch = branch_door.side()
    if branch not in BRANCHES:
        raise ValueError(f"ZERO FALLBACK: no engine store part for branch {branch!r}; expected one of {BRANCHES}")
    return branch


@dataclass(frozen=True)
class Store:
    """One store under the engine home. `paths`: each path the code builds from the home, as the test reads it (the
    literal segments joined by "/", a computed one as `{its expression}`; "" is the home itself); `calibration`: a
    store kept under the calibration store's root (`core/dtype/calibration.STORE_ROOT`) instead. `modules`: the modules
    that build it. `owner`: the branch of a ONE_BRANCH store."""
    name: str
    keying: str
    reason: str
    modules: Tuple[str, ...]
    paths: Tuple[str, ...] = ()
    calibration: bool = False
    owner: Optional[str] = None


STORES: Tuple[Store, ...] = (
    Store("calibration store root", NEUTRAL,
          "the directory of the measured-facts stores below; each of them keys its own branch part",
          ("neurobrix.core.dtype.calibration",), paths=("calibration",)),
    Store("precision calibration records", BRANCH_DIR,
          "a census of one branch's conservative run (its kernels, its fp32 islands): "
          "calibration/<model>/<branch>/<component>.json",
          ("neurobrix.core.dtype.calibration",), calibration=True),
    Store("routing reuse records", BRANCH_DIR,
          "the routed sets one branch's expert store saw while it decoded: "
          "calibration/<model>/<branch>/<component>.routing_reuse.json",
          ("neurobrix.core.runtime.routing_reuse",), calibration=True),
    Store("runtime growth", IN_FILE,
          "what one engine's runtime grew to outside its allocator, an entry per engine and architecture: "
          "calibration/<model>/runtime_growth.json",
          ("neurobrix.core.runtime.runtime_growth",), calibration=True),
    Store("observed out-of-memory demand", IN_FILE,
          "the activation floor one engine ran out of memory at, an entry per engine and architecture: "
          "calibration/<model>/observed_demand.json",
          ("neurobrix.core.memory.observed_demand",), calibration=True),
    Store("quantized weight cache", BRANCH_DIR,
          "NBXQ1 weights each branch's quantizer wrote: cache/quant/<branch>/",
          ("neurobrix.core.state.quant_cache_layout", "neurobrix.pytorch.core.runtime.runtime_quant",
           "neurobrix.triton.core.runtime.runtime_quant"),
          paths=("cache/quant/{branch}", "cache/quant/pytorch", "cache/quant/triton")),
    Store("render checkpoints", IN_FINGERPRINT,
          "a render's resume point; its fingerprint names the engine that rendered it (each flow's `extra['engine']`)",
          ("neurobrix.core.runtime.render_checkpoint",), paths=("checkpoints",)),
    Store("kernel replay cache", ONE_BRANCH,
          "the Triton branch's launch sizes and swept kernel settings (the library's autotune store beside them)",
          ("neurobrix.triton.replay", "neurobrix.triton.kernels.autotune_certify"), paths=("replay_cache",),
          owner="triton"),
    Store("certification owed keys", ONE_BRANCH,
          "the key lists a Triton kernel certification owes another generator",
          ("neurobrix.triton.kernels.certify_generators",), paths=("certify_owed",), owner="triton"),
    Store("rig protocol", ONE_BRANCH,
          "the Triton certification rig's protocol file an operator places in the home (read only)",
          ("neurobrix.triton.kernels.autotune_certify",), paths=("{name}", "rig_protocol.json"), owner="triton"),
    Store("generated hardware profiles", NEUTRAL,
          "the machine's detected devices, one place per machine whichever branch detected them",
          ("neurobrix.pytorch.prism.loader", "neurobrix.triton.prism.loader"), paths=("hardware",)),
    Store("setup probe cache", NEUTRAL, "the machine's quick hardware probe",
          ("neurobrix.core.runtime.setup_resolver",), paths=("setup_probe_cache.json",)),
    Store("engine Python environments", NEUTRAL, "an interpreter the engine provisions for itself",
          ("neurobrix.core.runtime.python_provision",), paths=("engine-python-{target}",)),
    Store("license acceptances", NEUTRAL, "the licenses the user accepted, a name record",
          ("neurobrix.cli.commands.registry",), paths=("license_acceptances.json",)),
    Store("update check", NEUTRAL, "the last release the index named",
          ("neurobrix.cli.update_check",), paths=("update_check.json",)),
    Store("drift reports", NEUTRAL,
          "a user's report comparing the two branches (both arms' dumps, named per arm); no run reads it",
          ("neurobrix.cli.commands.drift",), paths=("drift/{args.model}",)),
    Store("serving daemon directory", NEUTRAL, "the daemon's socket, pid, log and request spool",
          ("neurobrix.serving.protocol",), paths=("",)),
    Store("machine configuration", NEUTRAL, "where the home, cache and store are (paths.json)",
          ("neurobrix.core.paths",), paths=("paths.json",)),
    Store("model cache", NEUTRAL, "the extracted containers, as built",
          ("neurobrix.core.paths",), paths=("cache",)),
    Store("container store", NEUTRAL, "the downloaded containers, as served",
          ("neurobrix.core.paths",), paths=("store",)),
)
