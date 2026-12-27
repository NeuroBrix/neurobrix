"""Run a component in temporal chunks through the stream the container builder derived from its graph - one brick, both engines (R30).

The plan (`ExecutionPlan.component_stream`, `pytorch/prism/temporal_stream.py`) names the schedule: the first chunk's
input frames, then each next chunk's. The container carries the two graphs: the first chunk's (the clip graph plus the
states it leaves) and every later chunk's (the states in and out), and the declaration (`stream.json`) naming the
input, the output and its time axis, and the states. This brick feeds each chunk with the states the previous one
left and writes each chunk's output into the clip's output at its place on the time axis - the vendor's own loop
(Wan's `feat_cache`, CogVideoX's `conv_cache`), with no vendor code and no knowledge of the model.

Mode-polymorphic: a chunk is a slice of the input (torch or NBXTensor), an output buffer is allocated in the input's
own tensor kind on the chunk output's device, a state is copied out of the run that produced it (an engine's arena may
reuse that memory at the next run). No torch here (R33): a torch tensor is allocated by the PyTorch branch's own module.

ZERO FALLBACK: a chunk whose output does not have the frames its graph's dims give, a state the run did not return, a
schedule that does not cover the input - each raises by name.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

from neurobrix.core.runtime import symexpr as _symexpr
from neurobrix.core.runtime.liveness import STATE_OUT_PREFIX
from neurobrix import branch_door


def is_nbx(t: Any) -> bool:
    return hasattr(t, "to_device") and hasattr(t, "to_host")


def _out_frames(dag: Dict[str, Any], out_tid: str, axis: int, symbol: str, frames: int) -> int:
    """The output's time extent a chunk graph gives at a chunk of `frames` input frames (its dims hold no other
    symbol on that axis)."""
    node = dag["tensors"][out_tid]["symbolic_shape"]["dims"][axis]

    def sym(sid, _n):
        if sid != symbol:
            raise _symexpr.ExpressionError(f"the stream output's time dim reads {sid}, not the chunk's {symbol}")
        return int(frames)
    return int(_symexpr.evaluate(node, sym, _symexpr.SHAPE))


def empty_like_shape(ref: Any, shape: List[int]) -> Any:
    mode = "triton" if is_nbx(ref) else "compiled"
    return branch_door.module("core", "module.temporal_stream_runner", mode=mode).empty_like_shape(ref, shape)


def _copy(t: Any) -> Any:
    buf = empty_like_shape(t, list(t.shape))
    buf.copy_(t)
    return buf


def materialize_state(x: Any, dim: int, start: int, end: int, step: int = 1, *rest, **kwargs) -> Any:
    """A state's suffix slice, COPIED where it is produced. As the slice view an engine makes of `aten::slice`, a
    chunk's state kept its whole source alive to the end of the run - every causal site's input at the chunk's full
    extent (mochi's VAE: 14.5 GB at a chunk Prism priced at 10.2 GB, its 38 sources pinned). Copied, the source dies at
    its last consumer, as the chunk's profile assumes. Registered on each state's op uid (`stream.state_out::<k>`)."""
    rank = len(x.shape)
    d = int(dim) % rank
    n = int(x.shape[d])
    lo = int(start) + n if int(start) < 0 else int(start)
    hi = n if int(end) >= n else (int(end) + n if int(end) < 0 else int(end))
    sl = [slice(None)] * rank
    sl[d] = slice(lo, hi, int(step) if step else 1)
    return x[tuple(sl)].clone()


materialize_state.self_manages_dtype = True        # a copy keeps its source's dtype; no AMP rule applies


class ParkedTensor:
    """A tensor waiting in host memory between two runs (strategy D, Hocine Benkelaya 2026-10-27 11:01): a temporal stream's
    state, copied to pinned host memory by the op that makes it and handed to the next chunk, whose engine binds it
    right before the first op that reads it (`GraphExecutor`, the sequences' `defer_inputs`) - on the card from that
    op only, as the plan prices it (`ActivationProfiler.estimate_peak_memory` parked_outputs / deferred_inputs).
    mochi-1-preview's VAE carries 38 states, 5 GB at 480x848, beside chunks of 6 GB.

    It carries the shape and dtype a symbol binding reads, and comes back to its device ONCE (`upload`): a second
    upload is refused by name, never a stale copy."""

    __slots__ = ("_host", "shape", "dtype", "_device")
    #: the device bytes it holds - none: an engine's arena that retires the slot it sat in (the Triton loops' deferred
    #: frees count `_nbytes`) frees nothing on the card for it
    _nbytes = 0

    def nbytes(self) -> int:
        """What a deferred-free batch reads (`DeferredFrees.add`): no device bytes."""
        return self._nbytes

    def __init__(self, t: Any):
        if is_nbx(t):
            self._host = t.to_host(pinned=t.device.kind == "cuda")
            self._device = t.device if t.device.kind != "cpu" else None
        else:
            # a tensor that is no NBXTensor is a torch tensor, which only the PyTorch branch holds
            self._host = branch_door.module("core", "module.temporal_stream_runner", mode="compiled").host_copy(t)
            self._device = t.device
        self.shape = tuple(t.shape)
        self.dtype = t.nbx_dtype if is_nbx(t) else t.dtype

    def upload(self) -> Any:
        h, self._host = self._host, None
        if h is None:
            raise RuntimeError("ZERO FALLBACK: a parked tensor is uploaded once; this one already was")
        if is_nbx(h):
            return h if self._device is None else h.to_device(self._device)
        return h.to(self._device)


def park_state(x: Any, dim: int, start: int, end: int, step: int = 1, *rest, **kwargs) -> ParkedTensor:
    """A state's suffix slice, copied to the host where it is produced (`materialize_state`, then `ParkedTensor`):
    its device copy lives while this op runs only."""
    return ParkedTensor(materialize_state(x, dim, start, end, step, *rest, **kwargs))


park_state.self_manages_dtype = True


def state_interceptors(decl: Dict[str, Any], park: bool = False) -> Dict[str, Any]:
    """The interceptors a chunk executor runs its state outputs through: {op uid: materialize_state}, or park_state
    when the plan parks the states on the host (`park_states` in its stream spec)."""
    f = park_state if park else materialize_state
    return {f"{STATE_OUT_PREFIX}{k}": f for k in range(len(decl["states"]))}


def _key(t_meta: Dict[str, Any], tid: str) -> str:
    return (t_meta or {}).get("output_name") or tid


def handed_inputs(dag: Dict[str, Any]) -> frozenset:
    """The inputs of a chunk graph the runner HANDS to the run that reads them - every one: the chunk and the states
    (`GraphExecutor._consumed_input_tids`), so each frees at its last use there, as the plan prices them."""
    return frozenset(t for t in dag.get("input_tensor_ids", []) if str(t).startswith("input::"))


def chunk_pieces(decl: Dict[str, Any], park: bool, build: Callable[[Dict[str, Any], frozenset], Any]) -> Dict[str, Any]:
    """The executors of the two chunk graphs, each made by `build(graph, the inputs handed to it)`. A state is copied
    where it is produced, so its source frees at its last consumer; `park` copies it to the host."""
    pieces = {kind: build(decl["dags"][kind], handed_inputs(decl["dags"][kind])) for kind in ("first", "next")}
    for piece in pieces.values():
        piece.register_op_uid_interceptors(state_interceptors(decl, park))
    return pieces


def stream_input(decl: Dict[str, Any]) -> str:
    """The name the chunk graphs give the one input the stream cuts."""
    return decl["dags"]["first"]["tensors"][decl["input"]]["input_name"]


def streamed_input(decl: Dict[str, Any], comp_name: str, comp_inputs: Dict[str, Any]) -> Tuple[str, Any]:
    """(name, value) of the one input `comp_name` streams, given alone by the run; anything else is refused by name."""
    input_name = stream_input(decl)
    if input_name not in comp_inputs:
        raise RuntimeError(f"ZERO FALLBACK: '{comp_name}' streams its input {input_name!r} and the run gave "
                           f"{sorted(comp_inputs)}")
    if extra := sorted(set(comp_inputs) - {input_name}):
        raise RuntimeError(f"ZERO FALLBACK: '{comp_name}' streams one input, {input_name!r}; the run also "
                           f"gives {extra}, which no chunk graph reads")
    return input_name, comp_inputs[input_name]


def pieces_runs(pieces: Dict[str, Any], input_name: str, on_its_device: Callable[[Dict[str, Any]], Dict[str, Any]]):
    """What runs the first chunk and each later one, from the two pieces' executors. Only the chunk moves to the device
    (`on_its_device`): a parked state waits on the host for the op that reads it. The chunk is replaced in the stream's
    own dict, which hands it to the run."""
    def runner(piece):
        def run(inputs):
            inputs.update(on_its_device({input_name: inputs[input_name]}))
            return piece.run(inputs)
        return run
    return runner(pieces["first"]), runner(pieces["next"])


class Stream:
    """One open stream of a component: each chunk is run with the states the chunk before it left, whoever cuts the
    chunks - a whole input's schedule (`run_stream`), or a flow that makes one chunk a step (a speech decoder, one
    latent a step). `run_first` / `run_next` run the two chunk graphs; `release(kind)`, when given, is called once a
    chunk's outputs are copied out: the executor that ran it ("first" or "next") drops what its run left behind."""

    def __init__(self, decl: Dict[str, Any], run_first: Callable[[Dict[str, Any]], Dict[str, Any]],
                 run_next: Callable[[Dict[str, Any]], Dict[str, Any]], input_name: str,
                 release: Callable[[str], None] = None):
        self._decl, self._runs, self._release = decl, {"first": run_first, "next": run_next}, release
        self.input_name = input_name
        self._states: Dict[str, Any] = {}
        self._kind = "first"

    def restart(self) -> None:
        """The next chunk opens a new sequence: the first chunk's graph, no state."""
        self._states, self._kind = {}, "first"

    def width(self, kind: str, frames: int) -> int:
        """The output's extent on its time axis the `kind` graph gives at a chunk of `frames`."""
        decl = self._decl
        return _out_frames(decl["dags"][kind], decl["output"], int(decl["output_axis"]), decl["symbol"], frames)

    def step(self, inputs: Dict[str, Any], keep: Callable[[Any], Any] = _copy) -> Any:
        """The next chunk's output, as `keep` takes it out of the run's memory (a copy; `run_stream` writes it into
        the clip's output, with no second buffer beside the run's). `inputs` is `{input_name: the chunk}`: the chunk and the states are HANDED to the
        run (no other reference here), and an engine that takes them over (`GraphExecutor._consumed_input_tids`)
        frees each at its last use, as the plan prices them."""
        decl, kind = self._decl, self._kind
        frames, axis = int(inputs[self.input_name].shape[2]), int(decl["output_axis"])
        inputs.update(self._states)
        self._states, self._kind = {}, "next"
        result = self._runs[kind](inputs)
        inputs.clear()
        out_key = _key(decl["dags"][kind]["tensors"].get(decl["output"]), decl["output"])
        y = result.get(out_key)
        if y is None:
            raise KeyError(f"temporal stream: a {kind} chunk returned no output {out_key!r} (it returned "
                           f"{sorted(result)})")
        width = self.width(kind, frames)
        if int(y.shape[axis]) != width:
            raise ValueError(f"temporal stream: a {kind} chunk of {frames} frames gave {int(y.shape[axis])} output "
                             f"frames on axis {axis}, its graph's dims give {width}")
        missing = [s["name"] for s in decl["states"] if s["name"] not in result]
        if missing:
            raise KeyError(f"temporal stream: a {kind} chunk returned no state {missing[0]!r}")
        # a parked state is already on the host, out of the run's memory; a state on the card is copied out of it
        self._states = {s["name"]: (result[s["name"]] if isinstance(result[s["name"]], ParkedTensor)
                                    else _copy(result[s["name"]])) for s in decl["states"]}
        kept = keep(y)
        del result, y
        if self._release is not None:
            self._release(kind)
        return kept


def run_stream(decl: Dict[str, Any], schedule: List[int], x: Any, input_name: str,
               run_first: Callable[[Dict[str, Any]], Dict[str, Any]],
               run_next: Callable[[Dict[str, Any]], Dict[str, Any]],
               release: Callable[[str], None] = None) -> Any:
    """The component's output over the whole input `x` ([B, C, T, ...], time on axis 2), computed chunk by chunk
    (`Stream`, whose `release` this is)."""
    total = int(x.shape[2])
    if sum(schedule) != total:
        raise ValueError(f"temporal stream: the schedule {schedule} covers {sum(schedule)} frames of an input of "
                         f"{total}")
    stream = Stream(decl, run_first, run_next, input_name, release)
    axis = int(decl["output_axis"])
    widths = [stream.width("first" if i == 0 else "next", n) for i, n in enumerate(schedule)]
    out = None
    pos = place = 0

    def place_in_the_clip(y):
        nonlocal out
        if out is None:
            shape = list(y.shape)
            shape[axis] = sum(widths)
            out = empty_like_shape(y, shape)
        osl = [slice(None)] * len(y.shape)
        osl[axis] = slice(place, place + width)
        out[tuple(osl)] = y

    for n, width in zip(schedule, widths):
        sl = [slice(None)] * len(x.shape)
        sl[2] = slice(pos, pos + n)
        stream.step({input_name: x[tuple(sl)].contiguous()}, place_in_the_clip)
        pos, place = pos + n, place + width
    return out
