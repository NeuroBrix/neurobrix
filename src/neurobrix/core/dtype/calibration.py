"""Precision calibration - the DtypeEngine fp32-island detector.

On fp16 hardware the engine keeps a matrix multiply in fp32 by default: the
product accumulates in fp32 inside the library whatever the input dtype, but
the STORED fp16 output overflows at 65504 - a property of the model's
activations, not of the arithmetic. Which ops need that protection is a
MEASUREMENT, never a declaration: this module records, once per artifact,
the largest magnitude every op produced on the conservative reference path
over a whole request (every diffusion step, every decoded token), and the
engine derives its fp32 islands from that record for the compute dtype at
hand. No model name, no module name, no hand-written list takes part.

Three pieces:

  * ``RangeCensus`` - the observer a sequence installs on its op loop while
    a calibration is active: per-op max|out| accumulated ON DEVICE (one
    reduction per op, no host sync until ``finalize``).
  * ``CalibrationRecord`` - the per-component record: ``max_abs`` per op_uid,
    the stimulus it was measured on, the number of passes, and the graph
    signature (execution order + op types) so a rebuilt artifact never
    reads a stale record. Home: the engine store
    ``~/.neurobrix/calibration/<model>/<component>.json``. Where the record
    travels with a distributed artifact (a container field under R18, or a
    hub side channel) is the owner's format decision, tracked in DETTE
    D-PRECISION-CONTRACT-DEPLOYMENT-SPLIT - no container field is read here.
  * ``islands_from_calibration`` - the rule: a compute op is pinned fp32
    when its output, or any input it reads, exceeds the bound
    ``finfo(compute_dtype).max / 2**headroom_bits`` (policy in
    ``config/precision_calibration.yml``). Only FINITE magnitudes count:
    ±inf and NaN are representable in every float dtype (a -inf mask fill,
    log(0) in a position bucket) and are no overflow. View/metadata ops
    carry no kernel and are never pinned; they carry the value onward to
    the reader that is. On bf16 / fp32 compute the bound is astronomically
    high and no island exists - the record is hardware-universal by
    construction.

Lever record: validation_outputs/precision_census_2026_09_05/RECORD.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional

from neurobrix.core.aten_names import is_metadata_op
from neurobrix import branch_door

FORMAT = "nbx-precision-calibration/1"
from neurobrix.core.paths import engine_home as _engine_home
STORE_ROOT = _engine_home() / "calibration"


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

# Largest finite value of each compute dtype (IEEE 754 / bfloat16). Read
# here rather than through torch.finfo so the Triton branch, which applies
# the same islands, never imports torch (R33).
_FINITE_MAX = {
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "float32": 3.4028234663852886e38,
    "float64": 1.7976931348623157e308,
}


def island_bound(compute_dtype, headroom_bits: int) -> float:
    """Magnitude above which a value cannot be stored in ``compute_dtype``
    (a dtype name, or a torch dtype) with ``headroom_bits`` of margin
    (2 bits = a quarter of the range)."""
    name = str(compute_dtype).replace("torch.", "")
    if name not in _FINITE_MAX:
        raise RuntimeError(f"island_bound: no finite range known for compute dtype {compute_dtype!r}")
    return _FINITE_MAX[name] / float(2 ** int(headroom_bits))


def pinnable(op_type: str) -> bool:
    """Compute ops only: in-place ops (the fp32 wrapper would write a copy)
    and view / shape / creation ops (no kernel) are never pinned."""
    name = op_type[6:] if op_type.startswith("aten::") else op_type
    if name.endswith("_"):
        return False
    return not is_metadata_op(name)


def _exceeds(value: Optional[float], bound: float) -> bool:
    """A recorded FINITE magnitude above the bound. A non-finite entry (a
    record written before finite/non-finite were told apart) never pins."""
    return value is not None and math.isfinite(value) and value > bound


def has_floating_output(output_tensor_ids: Any, tensors: Dict[str, Any]) -> bool:
    """Return True unless every output tensor is known to have a non-floating dtype.

    Fail closed (True) when tensor metadata or dtype is absent so unobserved ops
    without metadata remain conservative fp32.
    """
    if not output_tensor_ids or not tensors:
        return True
    for tid in output_tensor_ids:
        meta = tensors.get(tid)
        if not isinstance(meta, dict):
            return True
        dtype = meta.get("dtype")
        if not dtype:
            return True
        norm = str(dtype).lower().replace("torch.", "")
        if "float" in norm or "complex" in norm:
            return True
    return False


def islands_from_calibration(dag: Dict[str, Any], max_abs: Dict[str, float],
                             bound: float) -> FrozenSet[str]:
    """op_uids to compute AND store in fp32 under the contract.

    Walks the graph in execution order. A tensor is over range when its
    producer's recorded magnitude exceeds the bound; a metadata op with an
    over-range input passes that state to its outputs even when it was not
    itself recorded. A compute op is pinned when its own output exceeds the
    bound, when any input it reads is over range (casting that input to
    the compute dtype would overflow before the op even runs), or when a
    floating/unknown-dtype compute op has no observation in max_abs."""
    ops = dag.get("ops") or {}
    tensors = dag.get("tensors") or {}
    order = dag.get("execution_order") or list(ops)
    over: set = set()
    pinned: set = set()
    for uid in order:
        op = ops.get(uid)
        if op is None:
            continue
        op_type = op.get("op_type", "")
        outs = op.get("output_tensor_ids") or []
        ins = op.get("input_tensor_ids") or []
        reads_over = any(t in over for t in ins)
        unobserved = uid not in max_abs and has_floating_output(outs, tensors)
        own = _exceeds(max_abs.get(uid), bound)
        if own or (reads_over and not pinnable(op_type)):
            over.update(outs)
        if pinnable(op_type) and (own or reads_over or unobserved):
            pinned.add(uid)
    return frozenset(pinned)


def graph_signature(dag: Dict[str, Any]) -> str:
    """Identity of the built graph the record was measured on: execution
    order and op types. Values, shapes and weights do not take part - a
    record follows the build, not the request."""
    ops = dag.get("ops") or {}
    h = hashlib.sha256()
    for uid in dag.get("execution_order") or list(ops):
        h.update(uid.encode())
        h.update(b"|")
        h.update(str((ops.get(uid) or {}).get("op_type", "")).encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# The observer
# ---------------------------------------------------------------------------

class RangeCensus:
    """Per-op largest finite |out| accumulated on device while a sequence runs,
    and whether the op ever produced a non-finite value.

    ``observe`` costs a few device kernels per floating output and no host
    synchronisation; ``finalize`` reads the accumulators back once. Integer
    outputs, empty tensors and non-tensor results are not recorded."""

    def __init__(self) -> None:
        self._acc: Dict[str, Any] = {}       # largest finite magnitude
        self._nonfinite: Dict[str, Any] = {}  # any non-finite value seen
        self._acc_host: Dict[str, float] = {}         # outputs measured on the host (`observe_host`)
        self._nonfinite_host: Dict[str, bool] = {}
        self.passes = 0
        self.dag: Optional[Dict[str, Any]] = None
        self.cache_path: Optional[str] = None
        self.signature: Optional[str] = None

    def bind(self, dag: Dict[str, Any], cache_path: Optional[str]) -> None:
        """Bind the census to the graph at the point the precision contract
        is resolved - and freeze the graph signature THERE: the executor
        rewrites its graph afterwards (attention rescale normalisation,
        expert fusion), and the record must carry the identity the next
        load compares against, not the identity of the rewritten graph."""
        self.dag = dag
        self.cache_path = cache_path
        self.signature = graph_signature(dag)

    def observe_host(self, op_uid: str, magnitude: float, nonfinite: bool) -> None:
        """An output measured on the host by the branch that ran it (the Triton branch's census,
        `triton/range_census.observe`): its largest finite |x| and whether it held a non-finite value."""
        prev = self._acc_host.get(op_uid)
        self._acc_host[op_uid] = magnitude if prev is None else max(prev, magnitude)
        self._nonfinite_host[op_uid] = self._nonfinite_host.get(op_uid, False) or nonfinite

    def observe(self, op_uid: str, result: Any) -> None:
        """An output of the PyTorch branch, measured on its device by that branch
        (`neurobrix.pytorch.core.dtype.calibration`): a result that holds no torch
        tensor is not recorded here (the Triton branch reports through `observe_host`)."""
        if branch_door.chosen() == "triton":
            return
        measure = branch_door.module("core", "dtype.calibration", mode="compiled")
        m = measure.magnitude(result)
        if m is None:
            return
        mx, nf = m
        acc = self._acc.get(op_uid)
        if acc is None:
            self._acc[op_uid] = mx.clone()
            self._nonfinite[op_uid] = nf.clone()
        else:
            measure.accumulate(acc, self._nonfinite[op_uid], mx, nf)

    def pass_done(self) -> None:
        self.passes += 1

    def finalize(self) -> Dict[str, float]:
        """Largest finite magnitude per op (one host read per op)."""
        out = {uid: float(acc.item()) for uid, acc in self._acc.items()}
        for uid, m in self._acc_host.items():
            out[uid] = max(out[uid], m) if uid in out else m
        return out

    def non_finite_ops(self) -> list:
        seen = {uid for uid, f in self._nonfinite.items() if bool(f.item())}
        seen |= {uid for uid, f in self._nonfinite_host.items() if f}
        return sorted(seen)


# Process-wide calibration session: {component_name: RangeCensus}. None when
# no calibration runs - the sequences' op loops read it once per run. Two
# ways in: `neurobrix calibrate` measures every component that asks
# (`begin_calibration`, `_EVERY`); a model run measures only the components it
# enrolled because they have no usable record (`enroll`, written at the end of
# the request by `take_enrolled` + `record_of`).
_ACTIVE: Optional[Dict[str, RangeCensus]] = None
_EVERY = False


def begin_calibration() -> Dict[str, RangeCensus]:
    global _ACTIVE, _EVERY
    _ACTIVE, _EVERY = {}, True
    return _ACTIVE


def end_calibration() -> Optional[Dict[str, RangeCensus]]:
    global _ACTIVE, _EVERY
    session, _ACTIVE, _EVERY = _ACTIVE, None, False
    return session


def active_census(component_name: Optional[str]) -> Optional[RangeCensus]:
    """The census of one component while a calibration is active, or while a
    model run measures that component (`enroll`), else None."""
    if _ACTIVE is None or not component_name:
        return None
    census = _ACTIVE.get(component_name)
    if census is None and _EVERY:
        census = _ACTIVE[component_name] = RangeCensus()
    return census


def enroll(component_name: str, dag: Dict[str, Any], cache_path: Optional[str]) -> Optional[RangeCensus]:
    """A model run measures `component_name`'s record on its own conservative run: the census a
    calibration installs, for this component only, bound to `dag`. None when nothing is enrolled:
    a calibration is running (it measures every component and writes them itself), or the
    component is already measured for another container in this process."""
    global _ACTIVE
    if _EVERY:
        return None
    if _ACTIVE is None:
        _ACTIVE = {}
    census = _ACTIVE.get(component_name)
    if census is not None:
        return census if census.cache_path == cache_path else None
    census = _ACTIVE[component_name] = RangeCensus()
    census.bind(dag, cache_path)
    return census


def measuring() -> bool:
    """A model run measures at least one component (`enroll`) and no calibration is running."""
    return _ACTIVE is not None and not _EVERY


def take_enrolled(cache_path: Optional[str]) -> Dict[str, RangeCensus]:
    """The censuses a model run enrolled for the container at `cache_path`, by component,
    removed from the session (their measurement ends here); {} when there is none."""
    global _ACTIVE
    if _EVERY or _ACTIVE is None:
        return {}
    taken = {c: census for c, census in _ACTIVE.items() if census.cache_path == cache_path}
    for c in taken:
        del _ACTIVE[c]
    if not _ACTIVE:
        _ACTIVE = None
    return taken


# The request fields that describe the stimulus in a record; file inputs by
# basename only, so a record never carries a local path.
STIMULUS_FIELDS = ("prompt", "audio", "input_image", "input_video", "reference_audio",
                   "reference_image", "steps", "cfg", "height", "width", "seed",
                   "max_tokens", "num_frames", "fps", "mode", "speaker", "temperature")
FILE_FIELDS = ("audio", "input_image", "input_video", "reference_audio", "reference_image")
# The engine input (`global.<name>`) each request field travels as, where the names differ.
_ENGINE_INPUT_FIELD = {"audio_path": "audio", "num_inference_steps": "steps", "guidance_scale": "cfg"}


def stimulus_of(fields: Dict[str, Any]) -> Dict[str, Any]:
    """The stimulus a record names: the request fields of `fields` that are set."""
    out = {}
    for k in STIMULUS_FIELDS:
        v = fields.get(k)
        if v is None:
            continue
        out[k] = os.path.basename(str(v)) if k in FILE_FIELDS else v
    return out


def stimulus_of_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The stimulus of a request as the engine receives it (`global.<name>` inputs): the same
    fields as `neurobrix calibrate` records, scalar values only (an array input is not named)."""
    fields = {}
    for key, v in (inputs or {}).items():
        if not key.startswith("global.") or not isinstance(v, (str, int, float, bool)):
            continue
        name = key[len("global."):]
        fields[_ENGINE_INPUT_FIELD.get(name, name)] = v
    return stimulus_of(fields)


def record_of(model_name: str, component: str, census: "RangeCensus", *, stimulus: Dict[str, Any],
              engine: str) -> Optional["CalibrationRecord"]:
    """The record a census measured on the `engine` reference path, None when the census never
    bound to a graph. The one builder `neurobrix calibrate` and a measuring model run share."""
    if census.dag is None:
        return None
    from neurobrix.core.config.loader import get_precision_calibration_policy
    reference = str(get_precision_calibration_policy()["reference"]) + ("" if engine == "compiled" else f":{engine}")
    return CalibrationRecord.build(model_name, component, census.dag, census.finalize(),
                                   stimulus=stimulus, passes=census.passes, reference=reference,
                                   non_finite=census.non_finite_ops(), graph_signature=census.signature)


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------

@dataclass
class CalibrationRecord:
    model_name: str
    component: str
    graph_signature: str
    max_abs: Dict[str, float]
    stimulus: Dict[str, Any] = field(default_factory=dict)
    passes: int = 0
    reference: str = "conservative"
    engine_version: str = ""
    created_at: str = ""
    non_finite: list = field(default_factory=list)   # ops that produced ±inf / NaN on the reference
    timing: Dict[str, Any] = field(default_factory=dict)   # per arch: {conservative_s, calibrated_s, identical}
    prefer: Dict[str, str] = field(default_factory=dict)   # per arch: "conservative" when the record only costs

    @classmethod
    def build(cls, model_name: str, component: str, dag: Dict[str, Any],
              max_abs: Dict[str, float], *, stimulus: Dict[str, Any], passes: int,
              reference: str, non_finite: Optional[list] = None,
              graph_signature: Optional[str] = None) -> "CalibrationRecord":
        try:
            from neurobrix import __version__ as engine_version
        except Exception:  # pragma: no cover - version module absent in a bare checkout
            engine_version = ""
        return cls(model_name=model_name, component=component,
                   graph_signature=graph_signature or globals()["graph_signature"](dag),
                   max_abs=dict(max_abs),
                   stimulus=dict(stimulus), passes=int(passes), reference=reference,
                   engine_version=str(engine_version),
                   created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   non_finite=sorted(non_finite or []))

    def matches(self, dag: Dict[str, Any]) -> bool:
        return self.graph_signature == graph_signature(dag)

    def to_dict(self) -> Dict[str, Any]:
        return {"format": FORMAT, "model_name": self.model_name, "component": self.component,
                "graph_signature": self.graph_signature, "stimulus": self.stimulus,
                "passes": self.passes, "reference": self.reference,
                "engine_version": self.engine_version, "created_at": self.created_at,
                "non_finite": list(self.non_finite), "timing": dict(self.timing),
                "prefer": dict(self.prefer), "max_abs": self.max_abs}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CalibrationRecord":
        if d.get("format") != FORMAT:
            raise ValueError(f"precision calibration: unknown record format {d.get('format')!r}")
        return cls(model_name=d["model_name"], component=d["component"],
                   graph_signature=d["graph_signature"],
                   max_abs={k: float(v) for k, v in (d.get("max_abs") or {}).items()},
                   stimulus=dict(d.get("stimulus") or {}), passes=int(d.get("passes") or 0),
                   reference=str(d.get("reference") or ""),
                   engine_version=str(d.get("engine_version") or ""),
                   created_at=str(d.get("created_at") or ""),
                   non_finite=list(d.get("non_finite") or []),
                   timing=dict(d.get("timing") or {}), prefer=dict(d.get("prefer") or {}))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "CalibrationRecord":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def store_path(model_name: str, component: str) -> Path:
    return STORE_ROOT / model_name / f"{component}.json"


EMBED_KEY = "precision_calibration"     # the section of components/<name>/profile.json


def embedded_record_path(cache_path, component: str) -> Optional[Path]:
    """The component's profile.json inside the extracted container, or None."""
    if not cache_path:
        return None
    p = Path(cache_path) / "components" / component / "profile.json"
    return p if p.exists() else None


def load_embedded_record(cache_path, component: str) -> Optional[CalibrationRecord]:
    """The record the ARTIFACT carries (the `precision_calibration` section of
    the component's profile.json - the same file as its memory profile, a
    measured property of the artifact written by the build), or None. The
    project decision of 2026-09-06 on D-PRECISION-CONTRACT-DEPLOYMENT-SPLIT:
    the record travels with the container; the engine store is the local
    measurement that precedes a rebuild."""
    p = embedded_record_path(cache_path, component)
    if p is None:
        return None
    with open(p, encoding="utf-8") as fh:
        profile = json.load(fh)
    section = (profile or {}).get(EMBED_KEY)
    if not section:
        return None
    return CalibrationRecord.from_dict(section)


def load_record(model_name: Optional[str], component: str) -> Optional[CalibrationRecord]:
    """The component's record from the engine store; None when there is
    none. A record that EXISTS but cannot be read raises - a silent None
    would put the component on the conservative path without a word."""
    if not model_name:
        return None
    p = store_path(model_name, component)
    if not p.exists():
        return None
    return CalibrationRecord.load(p)


_ARCH_KEY_CACHE: Dict[str, str] = {}


def hardware_arch_key() -> Optional[str]:
    """Canonical `<vendor>-<architecture>` key from the active Prism hardware profile, cached per process."""
    hw_id = branch_door.module("prism", "autodetect").ACTIVE_HARDWARE_ID
    if not hw_id:
        return None
    cached = _ARCH_KEY_CACHE.get(hw_id)
    if cached is not None:
        return cached
    profile = branch_door.module("prism", "loader").load_profile(hw_id)
    for dev in profile.devices:
        if dev.architecture:
            key = f"{dev.brand.value}-{dev.architecture}"
            _ARCH_KEY_CACHE[hw_id] = key
            return key
    return None
