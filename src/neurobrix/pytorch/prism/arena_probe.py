"""The compiled engine's reload probe, MEASURED on this device: a streamed component's weights loaded again as a
streamed run reloads them (`reloads`), in a child process of its own (`child`), each draw handed to that run's own
writer. `python -m neurobrix.pytorch.prism.arena_probe <dir> <component> <hardware id> compiled` runs one probe and
prints `NBX-ARENA-PROBE {json}`; any other last argument is refused by name. The Triton arena's factor (its hold over a
component's walked activations, measured at a numeric scale) is the Triton branch's: `python -m
neurobrix.triton.prism.arena_probe <dir> <component> <hardware id> [scale]`."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

MARK = "NBX-ARENA-PROBE "
#: the allocators' refusals, word for word: the Triton allocator's ("the message is unchanged to the byte") and
#: torch's (`torch.OutOfMemoryError`), the compiled engine's reload probe loading through torch
_OOM_TEXTS = ("GPU malloc failed", "CUDA out of memory")


class ProbeOutOfMemory(RuntimeError):
    """The probe's request did not fit the device: the measure's own upper bound, not a failure of the measure."""


class ProbeUncertified(ProbeOutOfMemory):
    """The probe's request formed a kernel key the certified directory does not serve: the probe runs certified-only
    and never sweeps (a probe that swept took a fresh Mac's first run to 42 minutes, 2026-11-07), so the largest
    request whose keys are all certified is its bound - the same bound as the device's own refusal."""


def reloads(container_dir: str, component: str, hardware_id: str, engine: str, n: int = 4) -> Dict[str, Any]:
    """The reload a streamed run times (`layer_streaming`: `load_weights` after `unload_weights`), on `component` n times
    after its first load, each handed to that run's own writer (`_note_reload`: three steady reloads, their median)."""
    if engine == "triton":
        raise ValueError("arena_probe: the PyTorch Prism probes compiled reloads only (use triton.prism.arena_probe)")
    from neurobrix import branch_door
    branch_door.choose(engine)
    import time
    from neurobrix.nbx.container import NBXContainer
    from neurobrix.pytorch.prism import autodetect as AD
    from neurobrix.pytorch.prism.loader import load_profile
    from neurobrix.pytorch.prism.solver import PrismSolver, ComponentAllocation
    from neurobrix.pytorch.prism.prefill_chunk import vendor_profile_of
    from neurobrix.core.runtime.factory import ExecutorFactory
    from neurobrix.pytorch.strategies import layer_streaming as LS
    container, profile, AD.ACTIVE_HARDWARE_ID = NBXContainer.load(container_dir), load_profile(hardware_id), hardware_id
    solver, dev = PrismSolver(), profile.devices[0]
    solver._mode = engine
    dtype = solver._resolve_component_dtypes(container.get_neural_components(), profile, container)[component]
    alloc = ComponentAllocation(name=component, devices=[dev.get_device_string()],
                                dtype=dtype, memory_mb=0.0, architecture=dev.architecture,
                                vendor=getattr(dev.brand, "value", dev.brand), vendor_profile=vendor_profile_of(dev))
    dag = json.loads((Path(container_dir) / "components" / component / "graph.json").read_text(encoding="utf-8"))
    executor = ExecutorFactory.create(component, alloc, str(container_dir), dag, mode=engine)
    executor.load_weights(container_dir, component)
    draws = []
    for _ in range(n):
        executor.unload_weights()
        t0 = time.perf_counter()
        executor.load_weights(container_dir, component)
        draws.append((LS._weights_bytes(executor), time.perf_counter() - t0))
        LS._note_reload(executor, container_dir, component, *draws[-1])
    return {"container": Path(container_dir).name, "component": component, "draws": draws}


def child_env(scale) -> Dict[str, str]:
    """The child's environment. The ARENA measure (an integer scale) runs certified-only: it never sweeps, and a key
    the directory does not serve bounds the measure. The RELOAD probe (scale = the engine's mode) is part of a FIRST
    launch: it loads the weights as the run does, so it proves what the load meets once and keeps it, exactly as the
    run would. A certified-only run proves an element-wise variant no table holds at its first launch and keeps it, as
    a first launch does; it still runs no timing sweep."""
    if str(scale) in ("triton", "compiled"):
        return dict(os.environ)
    return dict(os.environ, NBX_AUTOTUNE_CERTIFIED_ONLY="1")


def child(container_dir: str, component: str, hardware_id: str, scale) -> Dict[str, Any]:
    """One probe in its own process (a clean allocator). Its own exception comes back by name: a device that cannot
    hold the request raises `ProbeOutOfMemory`, anything else a RuntimeError carrying the child's error - never the
    tail of its stderr (the interpreter's shutdown noise hid the cause on a fresh Mac home, 2026-11-07). A child that
    died before saying anything is still out of memory when its stderr carries the allocator's refusal (its last 400
    characters lost the refusal's first words on a busy V100, and the busy re-plan was refused)."""
    env = child_env(scale)
    r = subprocess.run([sys.executable, "-m", __name__, container_dir, component, hardware_id, str(scale)],
                       capture_output=True, text=True, env=env)
    line = next((l for l in r.stdout.splitlines() if l.startswith(MARK)), None)
    got = json.loads(line[len(MARK):]) if line is not None else None
    where = f"the arena probe of {Path(container_dir).name}:{component} x{scale}"
    if got is not None and "error" in got:
        kind = ProbeUncertified if got.get("uncertified") else ProbeOutOfMemory if got.get("oom") else RuntimeError
        raise kind(f"{where} failed: {got['error']}")
    if r.returncode != 0 or got is None:
        said = r.stderr or r.stdout or ""
        raise (ProbeOutOfMemory if any(t in said for t in _OOM_TEXTS) else RuntimeError)(f"{where} failed: {said[-400:]}")
    return got


if __name__ == "__main__":
    if sys.argv[4:5] and sys.argv[4] == "compiled":     # the reload probe: `<dir> <component> <hw> compiled`
        try:
            out = reloads(*sys.argv[1:5])
        except Exception as exc:          # said to the parent by name: the cause, and whether the device was too small
            print(MARK + json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:600]}",
                                     "oom": any(t in str(exc) for t in _OOM_TEXTS), "uncertified": False}), flush=True)
            sys.exit(3)
        print(MARK + json.dumps(out), flush=True)
    else:
        print(MARK + json.dumps({"error": "arena_probe: PyTorch Prism supports compiled reloads only (use triton.prism.arena_probe)",
                                 "oom": False, "uncertified": False}), flush=True)
        sys.exit(3)
