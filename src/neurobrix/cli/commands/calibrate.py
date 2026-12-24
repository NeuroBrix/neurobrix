"""`neurobrix calibrate` - measure a model's precision calibration record.

One request on the conservative reference path (every matmul stored fp32
on fp16 hardware - the engine's default for an uncalibrated component) with
the DtypeEngine's per-op magnitude census installed; at the end, one record
per component (core/dtype/calibration.py) in the engine store, from which
every later run derives its fp32 islands for the compute dtype at hand.
How a record travels with a distributed artifact is the owner's format
decision (DETTE D-PRECISION-CONTRACT-DEPLOYMENT-SPLIT); the store serves.

The stimulus is the request itself: the arguments of `run`, completed for a
family that needs no media input by `calibration:` in
config/families/<family>.yml (prompt, steps, seed…). A family that needs
media (speech, vision) takes it from the command line, as `run` does.
"""
from __future__ import annotations

import contextlib
import copy
import logging
import os
from pathlib import Path
from typing import Any, Dict

from neurobrix import branch_door


@contextlib.contextmanager
def _arm(flag: str):
    """`NBX_ACTIVATIONS_FP16_SAFE` set to `flag` for the run inside, the process environment restored after it - on
    success and on error. The command used to set it and restore nothing on its main path: every later plan of the same
    process (a daemon, a test suite) read a forced conservative contract (2026-10-18)."""
    from neurobrix.core.runtime.precision_contract import FLAG_ENV
    prev = os.environ.get(FLAG_ENV)
    os.environ[FLAG_ENV] = flag
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(FLAG_ENV, None)
        else:
            os.environ[FLAG_ENV] = prev


def _identity_of(model: str):
    """(family, manifest model_name) of a cached model - the record key is the
    manifest's name, never the directory name (hub-slug installs differ)."""
    from neurobrix.cli.commands.run import find_model
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    from neurobrix.nbx import NBXContainer
    manifest = NBXContainer.load(str(find_model(model))).get_manifest()
    if not isinstance(manifest, dict) or not manifest:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): manifest.json is missing or empty for model '{model}'.")
    family = read_fact(manifest, "family", where="manifest.json", kind=str)
    model_name = read_fact(manifest, "model_name", where="manifest.json", kind=str)
    return family, model_name


def _stimulus_of(args) -> Dict[str, Any]:
    """The request fields that describe the stimulus (`calibration.stimulus_of`)."""
    from neurobrix.core.dtype import calibration as cal
    return cal.stimulus_of({k: getattr(args, k, None) for k in cal.STIMULUS_FIELDS})


def _apply_family_stimulus(args, family: str) -> Dict[str, Any]:
    """Fill the request from the family's `calibration:` section where the
    command line left a field unset; returns the stimulus actually used."""
    from neurobrix.core.config.loader import get_family_config
    stim = dict((get_family_config(family) or {}).get("calibration") or {})
    for key, value in stim.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    return _stimulus_of(args)


def _engine_of(args):
    """The engine the census runs on, chosen as `run` chooses it (cli/engine_choice.py: no flag = the default engine,
    Triton), None after a refusal (logged): its record names THAT engine, read from the one choice, never assumed
    (review finding-1: with Triton the default, a label fixed to "compiled" put a Triton census where the PyTorch
    reference's goes). The PyTorch reference census is asked by its flag: --compiled."""
    from neurobrix.cli.commands.run import log as _run_log
    from neurobrix.cli.engine_choice import choose_engine
    return choose_engine(args, _run_log)


def _in_process(args):
    """The reference run's arguments with --ephemeral forced: the census lives in THIS process, and `run` without
    --ephemeral hands the request to a serving daemon (auto-started when none runs), which would spend a whole
    reference run and measure nothing."""
    own = copy.copy(args)
    own.ephemeral = True
    return own


def cmd_calibrate(args) -> int:
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.core.config.loader import get_precision_calibration_policy
    from neurobrix.serving.client import DaemonClient

    if args.model is None:
        print("ERROR: --model is required for calibrate.")
        return 2
    from neurobrix.cli.utils import resolve_model_arg
    model_entry = resolve_model_arg(args.model)     # the one name -> its cache entry (nbx/names.py)
    if DaemonClient.another_is_running():
        print("ERROR: a serving daemon is running - the census must run in this process. "
              "Stop it first (neurobrix stop).")
        return 2
    if (engine := _engine_of(args)) is None:    # the engine the census runs on, and the one its record names
        return 1
    family, model_name = _identity_of(model_entry)
    stimulus = _apply_family_stimulus(args, family)
    policy = get_precision_calibration_policy()

    # The reference path, whatever record exists today (`_arm("0")` around the run below); the run's
    # output is kept beside the records, in the part of the branch the census runs on (R29: an inspectable
    # artefact of the census; RED_LINES A.3: the other branch never reads it).
    branch = branch_door.side_of(engine)
    out_dir = cal.store_dir(model_name, branch)
    out_dir.mkdir(parents=True, exist_ok=True)
    if getattr(args, "output", None) is None:
        args.output = str(out_dir / "calibration_output")
        from neurobrix.core.runtime.output_dispatch import resolve_output_path
        args.output = resolve_output_path(args.output, model_entry, family, getattr(args, "mode", None))

    print("=" * 70)
    print(f"NeuroBrix Calibrate - precision census on the {policy['reference']} path, {engine} engine")
    print(f"   stimulus: {stimulus}")
    print("=" * 70)
    session = cal.begin_calibration()
    try:
        from neurobrix.cli.commands.run import cmd_run
        with _arm("0"):
            try:
                rc = cmd_run(_in_process(args))
            except SystemExit as e:          # the run command ends some families with an exit
                rc = int(e.code or 0)
    finally:
        cal.end_calibration()
    if rc:
        print(f"[calibrate] the reference run failed ({rc}); no record written")
        return int(rc)

    written = _write_records(session, model_name, stimulus, engine, bool(getattr(args, "only_missing", False)))
    if not written:
        print("[calibrate] no component was measured - nothing written")
        return 0
    reps = int(getattr(args, "time_arms", 0) or 0)
    if reps:
        _time_arms(args, model_name, family, written, reps)
    return 0


def _write_records(session, model_name: str, stimulus: Dict[str, Any], engine: str, only_missing: bool) -> list:
    """The record of each component the reference run measured, written to the store; the paths written. `only_missing`:
    a component whose stored record its runs read keeps it."""
    from neurobrix.core.dtype import calibration as cal
    branch = branch_door.side_of(engine)
    written = []
    # The session holds a census per (container, component): the reference run's one container here.
    for (_container, component), census in session.items():
        record = cal.record_of(model_name, component, census, stimulus=stimulus, engine=engine)
        if record is None:
            print(f"[calibrate] {component}: census never bound to a graph - skipped")
            continue
        path = cal.store_path(model_name, component, branch)
        if only_missing and _measured_already(path, census.dag):
            print(f"[calibrate] {component}: its record stays as it is")
            continue
        record.save(path)
        top = max(record.max_abs.values()) if record.max_abs else 0.0
        print(f"[calibrate] {component}: {len(record.max_abs)} op(s) over {record.passes} pass(es), "
              f"largest finite magnitude {top:.4g}, {len(record.non_finite)} op(s) with a "
              f"non-finite value on the reference → {path}")
        written.append(path)
    return written


def _measured_already(path: Path, dag) -> bool:
    """Whether the store holds a record this component's runs read (`precision_contract.load_calibration`'s own tests)."""
    from neurobrix.core.dtype.calibration import CalibrationRecord
    if not path.exists():
        return False
    record = CalibrationRecord.load(path)
    return not record.observed_nothing() and record.matches(dag)


def _time_arms(args, model_name: str, family: str, record_paths: list, reps: int) -> None:
    """`--time-arms N`: the same request under both arms, N times each, the
    least execution time of each kept; the outputs byte-compared. When the
    calibrated arm is byte-identical and not faster, the record says so for
    this hardware profile (`prefer[arch] = "conservative"`) and the resolver
    keeps the conservative path there: a record that changes nothing must
    not cost (D-PRECISION-LEVER-NOOP-COST - real-esrgan x4/x8, parakeet).
    A calibrated arm whose output differs is never demoted here: that is a
    precision question, judged by the family gate, not a timing one."""
    import io
    import re
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.cli.commands.run import cmd_run
    try:
        arch = cal.hardware_arch_key()
    except (ImportError, RuntimeError, OSError):
        arch = None
    if not arch:
        print("[calibrate] --time-arms: no hardware profile fingerprint - arms not timed")
        return
    base_out = Path(args.output)
    results = {}
    for arm, flag in (("conservative", "0"), ("calibrated", "1")):
        best, out_path = None, base_out.with_name(f"{base_out.stem}.{arm}{base_out.suffix}")
        with _arm(flag):
            for _ in range(reps):
                run_args = _in_process(args)       # a daemon's run prints no [Timing] line to read here
                run_args.output = str(out_path)
                # The census run already ran/consented; timing the conservative/calibrated arms
                # must not exit 75 (EXIT_SLOW_PLAN_CONSENT_REQUIRED) on slow-plan models.
                run_args.accept_slow = True
                buf = io.StringIO()
                root_log = logging.getLogger()
                handler = logging.StreamHandler(buf)
                root_log.addHandler(handler)
                try:
                    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                        try:
                            rc = cmd_run(run_args)
                        except SystemExit as e:
                            rc = int(e.code or 0)
                finally:
                    root_log.removeHandler(handler)
                text = buf.getvalue()
                m = re.findall(r"\[Timing\] Total execution: ([0-9.]+)s", text)
                if rc or not m:
                    tail = [ln.strip() for ln in text.splitlines() if ln.strip()]
                    detail = f" ({tail[-1]})" if tail else ""
                    print(f"[calibrate] --time-arms: the {arm} arm failed ({rc}){detail} - arms not timed")
                    return
                t = float(m[-1])
                best = t if best is None else min(best, t)
        results[arm] = {"exec_s": best, "output": out_path}
        print(f"[calibrate] {arm} arm: {best:.3f} s (least of {reps}) → {out_path}")
    a, b = results["conservative"]["output"], results["calibrated"]["output"]
    identical = a.exists() and b.exists() and a.read_bytes() == b.read_bytes()
    cons, calb = results["conservative"]["exec_s"], results["calibrated"]["exec_s"]
    prefer = "conservative" if identical and calb >= cons else "calibrated"
    print(f"[calibrate] arms on {arch}: outputs {'identical' if identical else 'DIFFERENT'}, "
          f"conservative {cons:.3f} s, calibrated {calb:.3f} s → prefer {prefer}")
    for path in record_paths:
        record = cal.CalibrationRecord.load(path)
        record.timing[arch] = {"conservative_s": cons, "calibrated_s": calb, "identical": identical, "reps": reps}
        if prefer == "conservative":
            record.prefer[arch] = "conservative"
        else:
            record.prefer.pop(arch, None)
        record.save(path)
