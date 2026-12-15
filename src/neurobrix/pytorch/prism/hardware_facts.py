"""THE PYTORCH BRANCH's hardware facts: read with torch's own calls once at first launch, and the PyTorch branch's
resolution of a vendor-file key. The twin of `neurobrix/triton/prism/hardware_facts.py` (red line 8: the same rule once
per branch); this one reads with torch alone, in this process and in its reading child (red line 34).

TORCH'S OWN READS. `torch.cuda.get_device_properties` (shared memory per block, multiprocessor count, total memory,
integrated: CUDA and ROCm), `torch.xpu.get_device_properties` (shared local memory, subslices, total memory,
integrated), `torch.mps.recommended_max_memory` (Metal's recommendedMaxWorkingSetSize), and on Apple silicon the machine's page size
(`os.sysconf("SC_PAGE_SIZE")`, the page of the memory the GPU shares). Each fact keeps the key of the
1815 contract and `{"value", "source"}`, `source` naming the torch call (`TORCH_SOURCES`). A fact torch has no call
for is absent by name (`NOT_IN_TORCH`: the page granule off Apple, the VMM granularity); a vendor file states it, else a policy
(`config/vendors/policies.yml`, engine data), else its reader refuses it by name.

WRITTEN ONCE. At first launch every device of the generated hardware profile gains a `torch_facts:` block, the profile
is stamped `torch_facts_read: <engine version>`, and each fact is logged once (`stamp`). Both branches write the one
generated profile of the machine: these are the PyTorch branch's own block and marker (`FACTS_BLOCK`, `MARK`), never the
Triton twin's `facts:` and `facts_read`, so neither branch takes the other's read for its own. The torch read runs in a child process
that loads this file alone (no engine, no library: `_CHILD`), so the CUDA context it opens stays out of the process that
plans. A torch that sees no accelerator while the profile lists devices writes nothing: the profile is refused by
name (`AcceleratorUnseen`: the torch build's CUDA, the machine's driver, the torch build and wheel index the setup plan
names for this machine), never written without its devices' facts. An older profile is completed once through
autodetect's `_complete_measured_fields` (`complete`).

RESOLVED ONCE. A vendor-file key resolves as
  stated in the device's file  >  read with torch (this block)  >  measured once  >  how torch launches  >  policy
  >  refused by name by its reader,
the Triton twin's rule, kept here as this branch's own, fed by torch's reads; the policies are read in the same forms
(`value`, `fraction_of_device_memory`, `per_backend` keyed cuda, hip, xpu, metal). A stated value that differs from the
read is kept and the mismatch is logged as a WARNING naming both (`resolve`). The loader applies the resolution of the
branch this process runs to every vendor file it hands out (`core/config/loader.py`, through the branch door; in a
process that chose no branch, the twin the facts were declared to), with the facts of the hardware profile loaded
(`declare`, through `core/config/loader.declare_facts`, called by the PyTorch prism loader).

MEASURED ONCE. The torch measures of what the compiled engine's ops hold beyond their tensors (`compiled_memory_here`)
live here too: the first --compiled launch runs them in a probing child that loads this file alone
(`facts_probe.compiled_memory_in_a_child`), so that child loads neither the engine nor the library either.

This module imports nothing of the engine or the library at its top: the standard library only, torch and yaml where
they are used."""
from __future__ import annotations

import copy
import json
import logging
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_log = logging.getLogger(__name__)

#: The facts of the 1815 contract, by their profile key names (the Triton twin's).
FACT_KEYS = ("state_page_granule_bytes", "unified_memory", "shared_memory_per_block_bytes", "compute_units",
             "vmm_granularity_bytes", "device_memory_budget_bytes", "max_buffer_bytes")

#: The vendor-file key each read fact answers. The other facts are kept in the profile's `torch_facts:` block only (the
#: device's memory budget feeds the policies stated as a fraction of it).
VENDOR_KEY = {"state_page_granule_bytes": "memory.state_page_granule_bytes",
              "shared_memory_per_block_bytes": "memory.max_shared_memory_per_block"}

#: The torch call that answers each fact, per platform (the field of the answer after the last dot). The shared memory
#: per block of a CUDA card is its opt-in maximum (cudaDevAttrMaxSharedMemoryPerBlockOptin, the figure the vendor files
#: state: 98304 on a V100, whose default 49152 is `shared_memory_per_block`); ROCm's is hipDeviceAttribute
#: MaxSharedMemoryPerBlock, which torch gives as `shared_memory_per_block`.
TORCH_SOURCES = {
    "cuda": {"unified_memory": "torch.cuda.get_device_properties.is_integrated",
             "shared_memory_per_block_bytes": "torch.cuda.get_device_properties.shared_memory_per_block_optin",
             "compute_units": "torch.cuda.get_device_properties.multi_processor_count",
             "device_memory_budget_bytes": "torch.cuda.get_device_properties.total_memory"},
    "rocm": {"unified_memory": "torch.cuda.get_device_properties.is_integrated",
             "shared_memory_per_block_bytes": "torch.cuda.get_device_properties.shared_memory_per_block",
             "compute_units": "torch.cuda.get_device_properties.multi_processor_count",
             "device_memory_budget_bytes": "torch.cuda.get_device_properties.total_memory"},
    "xpu": {"unified_memory": "torch.xpu.get_device_properties.is_integrated_gpu",
            "shared_memory_per_block_bytes": "torch.xpu.get_device_properties.local_mem_size",
            "compute_units": "torch.xpu.get_device_properties.gpu_subslice_count",
            "device_memory_budget_bytes": "torch.xpu.get_device_properties.total_memory"},
    "mps": {"device_memory_budget_bytes": "torch.mps.recommended_max_memory",
            "state_page_granule_bytes": "os.sysconf.SC_PAGE_SIZE"},
}

#: The facts torch has no call for: absent on the PyTorch branch, said by name. On Apple silicon the page granule is
#: read all the same, from the host: the GPU shares the machine's memory, mapped in its VM pages (os.sysconf
#: SC_PAGE_SIZE, macOS's vm_page_size; `TORCH_SOURCES["mps"]`).
NOT_IN_TORCH = {
    "state_page_granule_bytes": "torch states no memory transaction, cache line or page granule of a device",
    "vmm_granularity_bytes": "torch exposes no cuMemGetAllocationGranularity / hipMemGetAllocationGranularity / "
                             "zeVirtualMemQueryPageSize",
}

#: How torch launches, by vendor-file key: eager PyTorch issues every op on the current stream (CUDA, ROCm), the
#: in-order queue (XPU) or the MPS command queue, in issue order, so a released page is written again only after the
#: reads already issued against it. A fact of torch on that platform, not of a chip (the Triton twin reads the
#: library's).
LAUNCH_KEY = {"async_release": "memory.async_release"}
TORCH_LAUNCH = {platform: {"async_release": {"value": False, "source": f"torch on {platform}: ops run in issue order "
                                                                      "on the current stream or queue"}}
                for platform in ("cuda", "rocm", "xpu", "mps")}

#: The vendor-file keys MEASURED ONCE on the machine (design 1815 §5; RL15: once, announced, kept), by probe: the
#: platforms whose probe exists (`pytorch/prism/facts_probe.measure_compiled_memory`, at the first --compiled launch, in
#: a child) and the keys it measures together. Kept per device in the generated profile: `measured.memory.<leaf>` (the
#: value) and `measured.memory_source.<leaf>`; resolved after the read facts, before the policies. Until measured a key
#: stays absent and its reader does what it does today (refused or uncertified, by name).
MEASURED_ONCE = {
    "op_workspace": {"keys": ("memory.compiled_op_workspace",), "platforms": frozenset({"cuda", "rocm", "xpu"})},
    "conv3d_workspace": {"keys": ("memory.compiled_conv3d_workspace_input_fraction",
                                  "memory.compiled_conv3d_workspace_floor_bytes"),
                         "platforms": frozenset({"cuda", "rocm", "xpu"})},
    "private_reserve": {"keys": ("memory.compiled_private_reserve_mb",), "platforms": frozenset({"mps"})},
    # what the driver holds for the compiled engine's captured decode step outside torch's allocator (instantiated
    # graphs, the capture stream): a base and a cost per captured node, on the platforms whose torch drives sequence
    # graphs (`sequence_graph._graph_module`)
    "sequence_graph_driver": {"keys": ("memory.compiled_sequence_graph_driver_mb",
                                       "memory.compiled_sequence_graph_driver_kb_per_node"),
                              "platforms": frozenset({"cuda", "rocm"})},
}
MEASURED_KEYS = frozenset(k for probe in MEASURED_ONCE.values() for k in probe["keys"])

POLICIES = Path(__file__).resolve().parents[2] / "config" / "vendors" / "policies.yml"     # engine data
#: This branch's own block on each device of the generated profile and its own completion marker on the profile: the
#: Triton twin writes `facts:` and `facts_read` in the same file, from its own reader.
FACTS_BLOCK = "torch_facts"
MARK = "torch_facts_read"
#: The backend a platform's devices run on: the keys of a `per_backend` policy (policies.yml). The host CPU has none.
BACKEND_OF_PLATFORM = {"cuda": "cuda", "rocm": "hip", "xpu": "xpu", "mps": "metal"}


class FactsNotRead(RuntimeError):
    """Torch answered no facts (no accelerator in its sight, or an answer outside the contract): nothing is read,
    nothing is guessed. `lasting` is True when the same torch would answer the same (no accelerator); `cuda` is then
    the CUDA version that torch was built for (None for a build without CUDA)."""


class AcceleratorUnseen(RuntimeError):
    """The machine lists devices its torch does not see (ZERO FALLBACK): no hardware profile is written without their
    facts, and the refusal names why and the torch build that sees them (`_unseen_refusal`)."""


# ---------------------------------------------------------------------------------------------------------------------
# Reading (first launch), with torch only
# ---------------------------------------------------------------------------------------------------------------------

def _platform(torch) -> Optional[str]:
    """The accelerator platform this torch drives (cuda, rocm, xpu, mps), None when it sees none."""
    if torch.cuda.is_available():
        return "rocm" if getattr(torch.version, "hip", None) else "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return None


def _props_facts(platform: str, props: Any) -> Dict[str, Any]:
    """The facts one torch answer gives (`props`: a device-properties object, or for MPS an object whose
    `recommended_max_memory` is torch.mps's answer): `{"facts": {key: {value, source}}, "unread": {key: why}}`. A field
    torch does not carry, or a size it answers as zero, is unread, said by name, never a default."""
    facts, unread = {}, {}
    for key, source in TORCH_SOURCES.get(platform, {}).items():
        value = getattr(props, source.rsplit(".", 1)[1], None)
        if key == "unified_memory" and isinstance(value, (bool, int)):
            facts[key] = {"value": bool(value), "source": source}
        elif isinstance(value, int) and not isinstance(value, bool) and value > 0:
            facts[key] = {"value": int(value), "source": source}
        else:
            unread[key] = f"{source} answered {value!r}"
    return {"facts": facts, "unread": unread}


def _torch_facts(torch, platform: str, index: int) -> Dict[str, Any]:
    """`_props_facts` of device `index` of `platform`, asked of torch in this process."""
    if platform in ("cuda", "rocm"):
        return _props_facts(platform, torch.cuda.get_device_properties(int(index)))
    if platform == "xpu":
        return _props_facts(platform, torch.xpu.get_device_properties(int(index)))
    if platform == "mps":
        import os

        class _Mps:
            recommended_max_memory = int(torch.mps.recommended_max_memory())
            SC_PAGE_SIZE = int(os.sysconf("SC_PAGE_SIZE"))       # the unified memory's page: macOS's vm_page_size
        return _props_facts(platform, _Mps)
    raise FactsNotRead(f"facts not read: no torch reader for platform {platform!r}")


def _checked(index: int, answer: Any) -> Dict[str, Dict[str, Any]]:
    """Torch's answer for one device, held to the contract: known keys, each `{value, source}`."""
    if not isinstance(answer, dict):
        raise FactsNotRead(f"the torch read of device {index} answered {type(answer).__name__}, not a mapping of facts")
    out = {}
    for key, entry in answer.items():
        if key not in FACT_KEYS:
            raise FactsNotRead(f"the torch read of device {index} answered {key!r}, a fact outside the contract "
                               f"{FACT_KEYS}")
        if not isinstance(entry, dict) or "value" not in entry or not entry.get("source"):
            raise FactsNotRead(f"the torch read of device {index} answered {key!r} without its value and source: "
                               f"{entry!r}")
        out[key] = {"value": entry["value"], "source": str(entry["source"])}
    return out


def _read_one(torch, platform: str, index: int) -> Dict[str, Any]:
    try:
        answer = _torch_facts(torch, platform, index)
        return {"facts": _checked(index, answer["facts"]), "unread": answer["unread"]}
    except FactsNotRead:
        raise
    except Exception as exc:  # noqa: BLE001 - torch's own refusal of that device, said as such
        return {"refused": f"{type(exc).__name__}: {exc}"}


def read_here(count: int) -> List[Dict[str, Any]]:
    """For devices 0..count-1 of this torch's platform, in THIS process: `{"facts", "unread"}` per device, or
    `{"refused": why}` for a device torch refused. Raises FactsNotRead (lasting) when torch sees no accelerator."""
    import torch
    platform = _platform(torch)
    if platform is None:
        exc = FactsNotRead(f"facts not read: torch {torch.__version__} sees no accelerator")
        exc.lasting, exc.cuda = True, getattr(torch.version, "cuda", None)
        raise exc
    return [_read_one(torch, platform, index) for index in range(int(count))]


#: The reading child: this file loaded alone, by its path (the engine's package and the library are never imported).
_CHILD = ("import importlib.util, json, sys\n"
          "spec = importlib.util.spec_from_file_location('_nbx_torch_facts', sys.argv[1])\n"
          "h = importlib.util.module_from_spec(spec)\n"
          "spec.loader.exec_module(h)\n"
          "try:\n"
          "    print(json.dumps({'devices': h.read_here(int(sys.argv[2]))}))\n"
          "except h.FactsNotRead as exc:\n"
          "    print(json.dumps({'not_read': str(exc), 'lasting': bool(getattr(exc, 'lasting', False)),\n"
          "                      'cuda': getattr(exc, 'cuda', None)}))\n")


def _read_in_child(count: int) -> List[Dict[str, Any]]:
    """`read_here` in a child process of this interpreter, isolated (`-I`: no engine source path, no user site): the
    driver's context stays there, and nothing but this file and torch is loaded."""
    try:
        r = subprocess.run([sys.executable, "-I", "-c", _CHILD, str(Path(__file__).resolve()), str(int(count))],
                           capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FactsNotRead(f"facts not read: the reading child did not run ({exc})") from exc
    lines = [line for line in r.stdout.strip().splitlines() if line.startswith("{")]
    if r.returncode != 0 or not lines:
        raise FactsNotRead(f"facts not read: the reading child failed (exit {r.returncode}): "
                           f"{(r.stderr or r.stdout).strip()[-400:]}")
    answer = json.loads(lines[-1])
    if "not_read" in answer:
        exc = FactsNotRead(answer["not_read"])
        exc.lasting, exc.cuda = bool(answer.get("lasting")), answer.get("cuda")
        raise exc
    return answer["devices"]


def _engine_version() -> str:
    from neurobrix import __version__
    return str(__version__)


def _log_facts(index: int, facts: Dict[str, Dict[str, Any]]) -> None:
    for key, entry in facts.items():
        _log.info(f"[hardware facts] device {index}: {key} = {entry['value']}  <- {entry['source']}")


def _driver_facts(driver: str, cuda: Optional[str], matrix: Dict[str, Any], os_name: str) -> str:
    """The NVIDIA driver, the CUDA this torch was built for and that CUDA's driver floor in the runtime matrix, said
    whatever the comparison; "too old" added when the driver is under a floor the matrix lists."""
    from neurobrix.pytorch.core.runtime.setup_resolver import cuda_driver_floor_text
    from neurobrix.core.runtime.setup_resolver import parse_ver
    if not cuda:
        return f"The NVIDIA driver is {driver}; this torch build names no CUDA."
    floor = cuda_driver_floor_text(matrix, cuda, os_name)
    if parse_ver(floor) >= parse_ver("999.0"):
        return f"The NVIDIA driver is {driver}; this torch build is for CUDA {cuda}, which the runtime matrix does not list."
    told = f"The NVIDIA driver is {driver}; this torch build is for CUDA {cuda}, which needs a driver >= {floor}"
    return told + (": the driver is too old." if parse_ver(driver) < parse_ver(floor) else ".")


def _unseen_refusal(exc: FactsNotRead, devices: List[Dict[str, Any]]) -> AcceleratorUnseen:
    """The refusal of a profile whose devices torch does not see: torch's words, the devices, and from the setup plan
    of this machine (`core/runtime/setup_resolver`, the runtime matrix's data): the NVIDIA driver, whether it is older
    than the floor of the CUDA this torch was built for, and the torch build and wheel index that run here."""
    from neurobrix.core.runtime import setup_resolver as sr
    models = ", ".join(sorted({str(d.get("model") or d.get("brand") or "a device") for d in devices}))
    said = [f"ZERO FALLBACK: {exc} on this machine's {models}: no hardware profile is written without its devices' "
            f"facts."]
    try:
        probe, matrix = sr.detect_hardware_fast(), sr.load_runtime_matrix()
        plan = sr.resolve_runtime_plan(probe, matrix=matrix, requested_branch="pytorch")
    except Exception as probe_exc:  # noqa: BLE001 - the refusal stands; what the machine's probe said is added
        return AcceleratorUnseen(" ".join(said + [f"The machine's driver could not be read ({probe_exc})."]))
    driver = next((d.driver_version for d in sr.accelerators(probe) if d.vendor == "nvidia" and d.driver_version), None)
    if driver:
        said.append(_driver_facts(driver, exc.cuda and str(exc.cuda), matrix, probe.os_name))
    if plan.action == "install_pytorch":
        said.append(f"The torch build for this machine is {plan.pip_spec} from {plan.index_url}: "
                    f"`neurobrix setup --branch pytorch` installs it.")
    elif plan.refusal_reason:
        said.append(f"{plan.refusal_reason} {plan.remedy or ''}".strip())
    return AcceleratorUnseen(" ".join(said))


def stamp(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Read the facts of every device of a generated `profile` with torch and write them in: a `torch_facts:` block per
    device and the profile's `torch_facts_read: <engine version>`; each fact logged once, each fact torch did not answer
    said. When torch sees no accelerator, raises AcceleratorUnseen and writes nothing. Returns `profile`."""
    devices = [d for d in (profile.get("devices") or []) if isinstance(d, dict)]
    if not devices:
        return profile                      # a host with no device: nothing to read
    try:
        answers = _read_in_child(len(devices))
    except FactsNotRead as exc:
        if getattr(exc, "lasting", False):
            raise _unseen_refusal(exc, devices) from exc
        _log.warning(f"[hardware facts] {exc}")
        return profile
    for index, (device, answer) in enumerate(zip(devices, answers)):
        if "refused" in answer:
            _log.warning(f"[hardware facts] device {index}: torch refused its facts: {answer['refused']}")
            device.pop(FACTS_BLOCK, None)
            continue
        device[FACTS_BLOCK] = answer["facts"]
        _log_facts(index, answer["facts"])
        for key, why in sorted((answer.get("unread") or {}).items()):
            _log.warning(f"[hardware facts] device {index}: {key} not read: {why}")
    profile[MARK] = _engine_version()
    return profile


def _stamped(profile: Dict[str, Any]) -> bool:
    """The profile needs no read: stamped by this engine version (a `read: false` mark an earlier engine wrote is read
    again, and refused by name while torch still sees no accelerator)."""
    return profile.get(MARK) == _engine_version()


def complete(profile: Dict[str, Any]) -> bool:
    """An older generated profile (no `torch_facts_read`, or another engine version's): its devices read once, in
    place. True when the profile changed (the caller writes it atomically)."""
    if _stamped(profile) or not profile.get("devices"):
        return False
    before = profile.get(MARK)
    stamp(profile)
    return profile.get(MARK) != before


def device_memory_budget_bytes(index: int = 0) -> int:
    """The memory device `index` may hold, asked of torch in this process (on Apple silicon torch.mps.
    recommended_max_memory, Metal's recommendedMaxWorkingSetSize). Refused by name (ZERO FALLBACK) when torch sees no
    accelerator, refuses the device or does not answer it: the host's RAM is not that budget."""
    import torch
    platform = _platform(torch)
    answer = _read_one(torch, platform, index) if platform else {"refused": f"torch {torch.__version__} sees no GPU"}
    why = answer.get("refused") or answer["unread"].get("device_memory_budget_bytes")
    entry = None if why else answer["facts"].get("device_memory_budget_bytes")
    if entry is None:
        raise RuntimeError(f"ZERO FALLBACK: the memory the GPU may hold (device {index}: torch.mps.recommended_max_memory "
                           f"on Apple silicon, Metal's recommendedMaxWorkingSetSize) cannot be read ({why or 'no answer'}"
                           f"): the host's RAM is not that budget. Install a PyTorch build that sees the GPU, then run "
                           f"again to generate the hardware profile.")
    return int(entry["value"])


# ---------------------------------------------------------------------------------------------------------------------
# Measured once (the first --compiled launch, design 1815 §5), with torch only: run in the probing child, which loads
# this file alone (`facts_probe.compiled_memory_in_a_child`, red line 34)
# ---------------------------------------------------------------------------------------------------------------------
#: the small fixed graphs: one fp32 activation for the op workspace (N, C, H, W), two conv3d inputs (N, C, T, H, W),
#: small then larger, with a 3x3x3 kernel of C to C channels; MPS's private reserve is read over the same ops; the
#: sequence graphs' driver memory over two chains of `graph_nodes` elementwise additions of a `graph_numel` vector
COMPILED_MEMORY_PROBE = {"activation": (2, 32, 128, 128), "groups": 8, "conv3d_inputs": ((1, 16, 4, 32, 32),
                                                                                         (1, 16, 8, 64, 64)),
                         "graph_numel": 1024, "graph_nodes": (64, 2048)}
#: an op whose bytes beyond its tensors stay under this share of its input holds no workspace (allocator rounding)
WORKSPACE_NOISE = 0.005
#: what the probing child prints before its answer
MEMORY_MARK = "COMPILED_MEMORY "


def _probe_ops():
    """{op type: the call of that op} the op workspace is measured over (the op types a graph names)."""
    import torch
    import torch.nn.functional as F
    g = COMPILED_MEMORY_PROBE["groups"]
    return {"aten::linalg_vector_norm": lambda x: torch.linalg.vector_norm(x, dim=1),
            "aten::_softmax": lambda x: torch.softmax(x, -1),
            "aten::native_layer_norm": lambda x: F.layer_norm(x, x.shape[-1:]),
            "aten::native_group_norm": lambda x: F.group_norm(x, g)}


def _beyond(api, device, run, *tensors) -> int:
    """Bytes the device allocator's peak reached while `run(*tensors)` ran beyond what it held before and the output."""
    api.synchronize(device)
    api.reset_peak_memory_stats(device)
    before = int(api.memory_allocated(device))
    out = run(*tensors)
    api.synchronize(device)
    return int(api.max_memory_allocated(device)) - before - int(out.nbytes)


def _ceil2(x: float) -> float:
    import math
    return math.ceil(x * 100) / 100


def op_workspace_measured(api, device) -> Dict[str, float]:
    """{op type: its workspace as a fraction of its input's bytes}, the ops that hold one (an op not named holds none)."""
    import torch
    out: Dict[str, float] = {}
    for op_type, run in _probe_ops().items():
        x = torch.randn(COMPILED_MEMORY_PROBE["activation"], device=device, dtype=torch.float32)
        xbytes = int(x.nbytes)
        extra = _beyond(api, device, run, x)
        if extra > WORKSPACE_NOISE * xbytes:
            out[op_type] = _ceil2(extra / xbytes)
        del x
        api.empty_cache()
    return out


def conv3d_workspace_measured(api, device) -> Dict[str, float]:
    """{input_fraction, floor_bytes} of a conv3d's workspace (the price reads max(floor, fraction x input)): the floor
    is what the small input took beyond its tensors, the fraction what the larger one took over its input's bytes."""
    import torch
    import torch.nn.functional as F
    taken = []
    for shape in COMPILED_MEMORY_PROBE["conv3d_inputs"]:
        x = torch.randn(shape, device=device, dtype=torch.float32)
        w = torch.randn((shape[1], shape[1], 3, 3, 3), device=device, dtype=torch.float32)
        taken.append((max(0, _beyond(api, device, lambda a, b: F.conv3d(a, b, padding=1), x, w)), int(x.nbytes)))
        del x, w
        api.empty_cache()
    (small, _), (large, large_in) = taken
    return {"compiled_conv3d_workspace_input_fraction": _ceil2(large / large_in),
            "compiled_conv3d_workspace_floor_bytes": int(small)}


def private_reserve_measured(api, device) -> int:
    """MB the MPS driver holds beyond torch's own allocations at the peak of the small fixed graph (the op probe's ops
    and a conv3d): `driver_allocated_memory() - current_allocated_memory()`, its largest reading, rounded up."""
    import math
    import torch
    import torch.nn.functional as F
    x = torch.randn(COMPILED_MEMORY_PROBE["activation"], device=device, dtype=torch.float32)
    v = torch.randn(COMPILED_MEMORY_PROBE["conv3d_inputs"][0], device=device, dtype=torch.float32)
    w = torch.randn((v.shape[1], v.shape[1], 3, 3, 3), device=device, dtype=torch.float32)
    steps = [lambda run=run: run(x) for run in _probe_ops().values()] + [lambda: x @ x.transpose(-1, -2),
                                                                 lambda: F.conv3d(v, w, padding=1)]
    peak = 0
    for step in steps:
        out = step()
        api.synchronize()
        peak = max(peak, int(api.driver_allocated_memory()) - int(api.current_allocated_memory()))
        del out
    return int(math.ceil(peak / (1 << 20)))


def sequence_graph_driver_fit(nodes: Sequence[int], rises: Sequence[int]) -> Dict[str, int]:
    """{base MiB, KiB per node} of the driver's graph memory from two captures kept together: `nodes` (the small
    chain's nodes, the large one's) and `rises` (the driver's bytes once the small chain is captured, once both are).
    The large chain's own rise over its nodes is the cost of a node; the small chain's rise less its nodes' cost, the
    base. Each rounded up (the device maps its memory in 2 MiB pages: the large chain's thousands of nodes keep a page
    under 1 KiB a node)."""
    import math
    (small, large), (first, both) = nodes, rises
    per_node = max(0, int(both) - int(first)) / int(large)
    base = max(0.0, int(first) - int(small) * per_node)
    return {"compiled_sequence_graph_driver_mb": int(math.ceil(base / (1 << 20))),
            "compiled_sequence_graph_driver_kb_per_node": int(math.ceil(per_node / 1024))}


def sequence_graph_driver_measured(api, device) -> Dict[str, int]:
    """What the device's driver holds beyond torch's pool for a captured decode step, as a base and a cost per captured
    node (`sequence_graph_driver_fit`): two chains of elementwise ops (one kernel each) of `graph_nodes` nodes, each
    captured and replayed as the compiled engine captures a segment (pytorch/core/runtime/graph/sequence_graph.py
    `DeviceGraphBackend`: warmed up on a side stream, then recorded into one private pool and replayed), both kept;
    after each, the rise of the device's used memory (`mem_get_info`) less the rise of torch's reserved bytes, the
    eager path's state taken first. The driver's graph memory grows with the nodes a capture holds, not with the
    graphs they are cut into."""
    import torch
    x = torch.ones(COMPILED_MEMORY_PROBE["graph_numel"], device=device)

    def chain(n: int):
        y = x
        for _ in range(n):
            y = y + 1
        return y
    chain(1)
    api.synchronize(device)

    def driver() -> int:
        free, total = api.mem_get_info(device)
        return int(total) - int(free) - int(api.memory_reserved(device))
    start, rises = driver(), []
    side, pool, graphs = api.Stream(device=device), api.graph_pool_handle(), []
    for n in COMPILED_MEMORY_PROBE["graph_nodes"]:
        for record in (False, True):
            side.wait_stream(api.current_stream(device))
            with api.stream(side):
                graph = api.CUDAGraph() if record else None
                if graph is not None:
                    graph.capture_begin(pool=pool)
                out = chain(n)
                if graph is not None:
                    graph.capture_end()
                    graphs.append((graph, out))
            api.current_stream(device).wait_stream(side)
        graphs[-1][0].replay()
        api.synchronize(device)
        rises.append(max(0, driver() - start))
    return sequence_graph_driver_fit(COMPILED_MEMORY_PROBE["graph_nodes"], rises)


#: probe name (`MEASURED_ONCE`) -> {measured key leaf: value} of this device
_MEASURES = {"op_workspace": lambda api, dev: {"compiled_op_workspace": op_workspace_measured(api, dev)},
             "conv3d_workspace": conv3d_workspace_measured,
             "private_reserve": lambda api, dev: {"compiled_private_reserve_mb": private_reserve_measured(api, dev)},
             "sequence_graph_driver": sequence_graph_driver_measured}


def compiled_memory_here(kind: str, index: int, probes: Sequence[str]) -> Dict[str, dict]:
    """In THIS process (the probing child): {probe: {"values": {leaf: value}} | {"refused": why}} on torch device
    `kind`:`index`. A probe that fails is refused by name; nothing is guessed in its place."""
    import torch
    api = getattr(torch, kind)
    device = torch.device(kind) if kind == "mps" else torch.device(kind, int(index))
    answers: Dict[str, dict] = {}
    for name in probes:
        try:
            answers[name] = {"values": _MEASURES[name](api, device)}
        except Exception as exc:  # noqa: BLE001 - said by name, never swallowed: the key stays absent
            answers[name] = {"refused": f"{type(exc).__name__}: {exc}"}
    return answers


# ---------------------------------------------------------------------------------------------------------------------
# The facts in force (the hardware profile loaded) and the resolution of a vendor file
# ---------------------------------------------------------------------------------------------------------------------

_IN_FORCE: Dict[Tuple[str, str], Dict[str, Any]] = {}
_TOKEN = [0]
_SAID: set = set()


def token() -> int:
    """Changes whenever the facts in force change: the loader's resolved files are cached under it."""
    return _TOKEN[0]


def forget() -> None:
    """No facts in force (a test; a process that loads another profile declares again)."""
    _IN_FORCE.clear()
    _TOKEN[0] += 1


def declare(devices: Iterable[Dict[str, Any]], file_of: Callable[..., str]) -> None:
    """The devices of the hardware profile loaded (its YAML `devices:` entries): each one's read facts and memory, by
    the vendor file that describes it (`file_of(vendor, architecture, compute_capability, model=...)`: its stem, the
    loader's `vendor_profile_for_device`; a device it refuses, OSError or ValueError, the loader's
    UnsupportedArchitectureError included, is left out). Devices of one file that read different values of a fact give
    that file none (said). Called by the PyTorch prism loader."""
    by_file: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for d in devices or []:
        if not isinstance(d, dict):
            continue
        vendor = str(getattr(d.get("brand"), "value", d.get("brand")) or "")
        try:
            stem = file_of(vendor, d.get("architecture"), d.get("compute_capability"),
                           model=d.get("model") or d.get("name"))
        except (OSError, ValueError):          # UnsupportedArchitectureError is a FileNotFoundError
            continue
        entry = by_file.setdefault((vendor, stem), {"facts": {}, "memory_bytes": None, "conflict": set()})
        facts = {k: v for k, v in (d.get(FACTS_BLOCK) or {}).items() if isinstance(v, dict) and "value" in v}
        for key, fact in facts.items():
            seen = entry["facts"].get(key)
            if seen is not None and seen["value"] != fact["value"]:
                entry["conflict"].add(key)
            entry["facts"].setdefault(key, fact)
        _take_measured(entry, d.get("measured"))
        budget = facts.get("device_memory_budget_bytes", {}).get("value")
        nbytes = int(budget) if budget else (int(d["memory_mb"]) << 20 if d.get("memory_mb") else None)
        if nbytes:
            entry["memory_bytes"] = nbytes if entry["memory_bytes"] is None else min(entry["memory_bytes"], nbytes)
    for (vendor, stem), entry in by_file.items():
        devices, held = entry.pop("devices"), entry.pop("measured_by")
        for leaf in sorted(leaf for leaf, count in held.items() if count < devices):
            entry["measured"].pop(leaf)
            _say_once(f"{vendor}/{stem}: memory.{leaf} was measured on some of its devices only: not taken for the "
                      f"others")
        for key in entry.pop("conflict"):
            entry["facts"].pop(key, None)
            entry["measured"].pop(key.partition("memory.")[2], None)
            _say_once(f"{vendor}/{stem}: its devices read or measured different {key}: not taken from them")
    _IN_FORCE.clear()
    _IN_FORCE.update(by_file)
    _TOKEN[0] += 1


def _take_measured(entry: Dict[str, Any], measured: Any) -> None:
    """Into a vendor file's facts in force (`entry`): the measured-once keys a device's `measured.memory` holds; two
    devices of one file that measured different values give it none (said by `declare`, as for a read fact), and nor
    does a key some of its devices did not measure (another card model of the file: it is never priced with this
    one's measure; said by `declare`)."""
    kept, held = entry.setdefault("measured", {}), entry.setdefault("measured_by", {})
    entry["devices"] = entry.get("devices", 0) + 1
    for leaf, value in ((measured or {}).get("memory") or {}).items() if isinstance(measured, dict) else ():
        if f"memory.{leaf}" not in MEASURED_KEYS:
            continue
        if leaf in kept and kept[leaf] != value:
            entry["conflict"].add(f"memory.{leaf}")
        kept.setdefault(leaf, value)
        held[leaf] = held.get(leaf, 0) + 1


def _say_once(message: str) -> None:
    if message not in _SAID:
        _SAID.add(message)
        _log.warning(f"[hardware facts] {message}")


@lru_cache(maxsize=1)
def policies() -> Dict[str, Dict[str, Any]]:
    """`config/vendors/policies.yml`, parsed once (a copy is never handed out: read only)."""
    import yaml
    return yaml.safe_load(POLICIES.read_text(encoding="utf-8")) or {}


def _value(cfg: Dict[str, Any], dotted: str) -> Tuple[bool, Any]:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _set(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    node = cfg
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def _policy_value(key: str, policy: Dict[str, Any], backend: Optional[str],
                  memory_bytes: Optional[int]) -> Tuple[bool, Any]:
    """One policy as it applies here, in the forms the Triton twin's resolution (the library's) reads: `value`,
    `fraction_of_device_memory` (of the device's memory; not applied when none is known) or `per_backend` (not applied
    on a backend it does not name). Each states its `source`; a policy of no known form is refused by name."""
    if not isinstance(policy, dict) or not policy.get("source"):
        raise ValueError(f"policies.yml {key}: {policy!r} states no source (each policy says where it comes from)")
    if "value" in policy:
        return True, policy["value"]
    if "fraction_of_device_memory" in policy:
        if not memory_bytes:
            return False, None
        return True, int(float(policy["fraction_of_device_memory"]) * int(memory_bytes))
    if "per_backend" in policy:
        table = policy["per_backend"] or {}
        return (backend in table, table.get(backend))
    raise ValueError(f"policies.yml {key}: {policy!r} is none of value, fraction_of_device_memory, per_backend")


def merged(file: Dict[str, Any], facts: Optional[Dict[str, Any]] = None, measured: Optional[Dict[str, Any]] = None,
           policies: Optional[Dict[str, Any]] = None, *, backend: Optional[str] = None,
           launch: Optional[Dict[str, Any]] = None, where: str = "the device's description") -> Dict[str, Any]:
    """THE PYTORCH BRANCH's resolution (red line 34), the Triton twin's in the SAME order:

        stated in its file  >  read  >  measured once  >  how the branch launches  >  documented  >  policy
        >  absent (its reader refuses it by name).

    `file`: the description (the engine's half: this branch never reads the library's; not edited). `facts`: `{"facts", "documented"}`, each
    `{fact: entry}` (torch reads no documented value today; the rank is kept). `measured`: `{"memory": {leaf: value}}`,
    each measured key taken whole. `launch`: `{fact: {value, source}}`, how this branch launches on the device (torch's
    issue order, `TORCH_LAUNCH`). `backend`: the backend a `per_backend` policy is keyed by. A stated value that differs
    from the read is kept and the difference said once. Held to the library's by
    tests/unit/config/test_the_two_resolutions_resolve_one_table_alike.py. A copy."""
    out = copy.deepcopy(dict(file or {}))
    answer = facts or {}
    read_facts, documented = (answer.get(k) or {} for k in ("facts", "documented"))
    stated = {key for key in VENDOR_KEY.values() if _value(out, key)[0]}
    for fact, key in VENDOR_KEY.items():                            # read
        entry = read_facts.get(fact)
        if entry is None:
            continue
        if key in stated:
            value = _value(out, key)[1]
            if value != entry["value"]:
                _say_once(f"{where}: {key} stated {value!r} (kept), read {entry['value']!r} from {entry['source']}")
            continue
        _set(out, key, copy.deepcopy(entry["value"]))
    for section, leaves in (measured or {}).items():                # measured once
        for leaf, value in (leaves or {}).items():
            if not _value(out, f"{section}.{leaf}")[0]:
                _set(out, f"{section}.{leaf}", copy.deepcopy(value))
    for fact, key in LAUNCH_KEY.items():                            # how the branch launches
        entry = (launch or {}).get(fact)
        if entry is not None and not _value(out, key)[0]:
            _set(out, key, entry["value"])
    for fact, key in VENDOR_KEY.items():                            # documented
        entry = documented.get(fact)
        if entry is not None and not _value(out, key)[0]:
            _set(out, key, copy.deepcopy(entry["value"]))
    budget = (read_facts.get("device_memory_budget_bytes") or {}).get("value")
    for key, policy in (policies or {}).items():                    # policy
        if _value(out, key)[0]:
            continue
        applies, value = _policy_value(key, policy, backend, budget)
        if applies:
            _set(out, key, copy.deepcopy(value))
    return out


def resolve(vendor: str, stem: str, cfg: Dict[str, Any], platform: Optional[str]) -> Dict[str, Any]:
    """Vendor file `vendor/stem` (the engine's half, `cfg`, not edited) of a device of `platform` (cuda, rocm, xpu,
    mps, cpu) resolved by this branch's twin of the rule (`merged`) with the facts in force and the policies: stated >
    read with torch > measured once > how torch launches > documented > policy. A copy.

    The memory a fraction policy applies to is the least of the file's devices' (each one's read
    `device_memory_budget_bytes`, else the memory its profile declares), handed to `merged` as that fact."""
    entry = _IN_FORCE.get((vendor, stem)) or {}
    facts = dict(entry.get("facts") or {})
    if entry.get("memory_bytes"):
        facts["device_memory_budget_bytes"] = {"value": int(entry["memory_bytes"]),
                                               "source": "the least memory of the file's devices: read, else declared "
                                                         "by its hardware profile"}
    measured = {"memory": entry["measured"]} if entry.get("measured") else None
    return merged(cfg, {"facts": facts}, measured, policies(), backend=BACKEND_OF_PLATFORM.get(platform),
                  launch=TORCH_LAUNCH.get(platform), where=f"{vendor}/{stem}")


def measurements_owed(platform: Optional[str], cfg: Dict[str, Any], measured: Optional[Dict[str, Any]]) -> List[str]:
    """The probes of `MEASURED_ONCE` a device of `platform` still owes: its platform has the probe, and one of the
    probe's keys resolves nowhere in its vendor file (`cfg`, as the loader hands it out: stated, read, policy) nor in
    the device's `measured` block. The compiled engine's own (`facts_probe.measure_compiled_memory`)."""
    kept = (measured or {}).get("memory") or {}
    return [name for name, probe in MEASURED_ONCE.items() if platform in probe["platforms"]
            and any(not _value(cfg, k)[0] and k.partition("memory.")[2] not in kept for k in probe["keys"])]
