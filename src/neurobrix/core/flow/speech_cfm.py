"""Generative-speech leg, CFM/token2wav class (P-OMNI-GEN model 3/3) -
compiled engine.

Second speech-leg VARIANT, dispatched DATA-DRIVEN on the contract's
condition_type (`hidden_text_merge`) - the tap+chatml class keeps
core/flow/speech.py. Vendor chain (_generate_speech_non_streaming of the
omni class):

  1. tts span over the FULL id sequence (prompt carries the tts-bos
     marker via the template; generation runs until the tts-eos or the
     text eos): span ids + their LAST-layer hidden rows from the final
     decode forward (causal ⇒ identical to the vendor's per-step
     hiddens).
  2. condition: text_embedding(ids) + L2norm(hidden_projection(hidden))
     - additive merge; prefix = [merged, text_eos, audio_bos] embeds
     (repurposed reserved slots, contract data).
  3. AR loop over the backbone component (prefill embeds+positions,
     then codec_embedding(prev) per step); codec head -> ChatTTS-class
     seeded draw (shared frontier draw_chattts: temperature -> window
     penalty -> TopP/TopK min-keep -> multinomial); min_new_token
     masks the codec EOS.
  4. token2wav: speaker constants (runtime/speech_constants.safetensors
     - BUILD-precomputed x-vector + prompt tokens + prompt mel; the
     runtime NEVER runs ONNX, R34) -> flow_encoder component on
     cat(prompt, generated) tokens -> CFM Euler loop (t_scheduler grid,
     CFG (1+r)*cond - r*uncond, initial noise from the SHARED
     seeded_gaussian frontier) over the flow_decoder component ->
     mel slice -> vocoder component -> 24 kHz waveform in
     resolved["global.output_audio"].

Section 4 is the leg's public `token2wav`: the speech-token TTS flow calls
it alone on its speech LM's codes. The encoder's third input / output
(reference mel in, CFM condition out), the step count (the request's
--steps before vocoder.n_timesteps), the time schedule
(vocoder.t_scheduler) and the look-ahead frames (vocoder.finalize) are
read from the container through the pure readers below, which both
branches share.

Every quantity from topology.flow.speech / pkg.defaults - ZERO
FALLBACK on unknown or missing contract keys; no model names anywhere.
"""

import functools
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.flow.shared_steps import require_contract
from neurobrix.core.flow.spoken_prompt import answers_a_whole_prompt, language_of
from neurobrix.core.runtime.op_arguments import op_argument
import logging
log = logging.getLogger(__name__)


VOCODER = "topology.json flow.speech.vocoder"
CONSTANTS = "runtime/speech_constants.safetensors"

require = functools.partial(require_contract, "speech")   # this leg's contract block

# The readers below are pure (numpy, no tensor library): the leg of BOTH branches and the speech-token TTS flow of
# both branches read the token2wav contract through them, once.

#: The encoder graph input that takes the reference mel `[1, T, mel]`: an encoder that declares it builds the CFM
#: condition itself and returns it as its third output `[1, mel, Tm]`.
ENCODER_PROMPT_INPUT = "prompt_feat"

#: The CFM time schedules `vocoder.t_scheduler` names: a point v of the uniform grid on [0, 1] -> the solver's time.
T_SCHEDULES = {"cosine": lambda v: 1.0 - math.cos(v * 0.5 * math.pi)}


def speech_contract(ctx) -> Dict[str, Any]:
    """The container's `topology.flow.speech` block, or a refusal naming it."""
    sp = (ctx.pkg.topology.get("flow") or {}).get("speech")
    if not sp:
        raise RuntimeError("ZERO FALLBACK: the speech leg runs on topology.flow.speech and this build carries none "
                           "- rebuild the container with its speech block.")
    return sp


def cfm_steps(resolved: Dict[str, Any], voc: Dict[str, Any]) -> int:
    """The CFM step count: the request's `--steps` (`global.num_inference_steps`, the key the command line and the
    server write) before the container's `vocoder.n_timesteps`."""
    asked = resolved.get("global.num_inference_steps")
    n = int(asked) if asked is not None else int(require(voc, "n_timesteps", "CFM"))
    if n < 1:
        raise RuntimeError(f"ZERO FALLBACK: the CFM solver needs at least one step, {n} asked.")
    return n


def cfm_time_grid(voc: Dict[str, Any], n_steps: int) -> List[float]:
    """The n_steps + 1 solver times: the uniform grid on [0, 1] through the schedule `vocoder.t_scheduler` names."""
    schedule = T_SCHEDULES[read_fact(voc, "t_scheduler", where=VOCODER, kind=str, allowed=tuple(T_SCHEDULES))]
    return [schedule(v) for v in np.linspace(0.0, 1.0, n_steps + 1)]


def encoder_trim(voc: Dict[str, Any]) -> int:
    """Mel frames cut off the encoder's tail: none when `vocoder.finalize` is true, `pre_lookahead_len * up_rate` when
    it is false."""
    if read_fact(voc, "finalize", where=VOCODER, kind=bool):
        return 0
    return read_fact(voc, "pre_lookahead_len", where=VOCODER, kind=int) * read_fact(voc, "up_rate", where=VOCODER, kind=int)


def speaker_key(sp: Dict[str, Any], resolved: Dict[str, Any], names, text: Optional[str] = None) -> Tuple[str, str]:
    """(`<speaker_constants>.<speaker>`, speaker) of the requested voice (`global.speaker`, else `default_speaker`, else
    the voice `speaker_by_language` gives the language of the `text` to say) among the constant names `names`; a speaker
    the constants do not declare is refused, naming those they do."""
    prefix = str(require(sp, "speaker_constants", "speaker constants"))
    own = read_fact(sp, "default_speaker", where="topology.json flow.speech", kind=str, nullable=True)
    if own is None and text is not None and answers_a_whole_prompt(sp):
        voices = read_fact(sp, "speaker_by_language", where="topology.json flow.speech", kind=dict)
        own = read_fact(voices, language_of(text), where="topology.json flow.speech.speaker_by_language", kind=str)
    asked = resolved.get("global.speaker") or own
    declared = sorted({k.split(".")[1] for k in names if k.startswith(f"{prefix}.")})
    from neurobrix.core.runtime.request_options import MissingInput, RefusedInput
    if asked is None:
        raise MissingInput("--speaker", f"ZERO FALLBACK: this model has no voice of its own: name one with --speaker ({declared}), "
                                        f"give one to copy with --reference-audio, or ask with a sound: it answers in its voice.")
    speaker = next((name for name in declared if name.lower() == str(asked).lower()), None)
    if speaker is None:
        raise RefusedInput("--speaker", f"ZERO FALLBACK: unknown speaker '{asked}' - declared speakers: {declared}.")
    return f"{prefix}.{speaker}", speaker


def speech_constant(cache_path, name: str, dtype: str, rank: int) -> np.ndarray:
    """The tensor `name` of the container's speech constants, read alone; absent, or of another type or rank than the
    contract's, it is refused by its name."""
    from neurobrix.nbx.weight_presence import read_safetensors_header
    path = Path(cache_path) / CONSTANTS
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the container holds no {CONSTANTS}.")
    header, start = read_safetensors_header(str(path))
    if name not in header:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {CONSTANTS} has no '{name}'.")
    entry = header[name]
    if entry["dtype"] != dtype or len(entry["shape"]) != rank:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {CONSTANTS} '{name}' is {entry['dtype']} {entry['shape']}; the "
                              f"contract holds it in {dtype}, of rank {rank}.")
    at, end = entry["data_offsets"]
    with open(path, "rb") as held:
        held.seek(start + at)
        return np.frombuffer(held.read(end - at), {"I16": "<i2", "F32": "<f4"}[dtype]).reshape(entry["shape"])


def constant_shapes(cache_path) -> Dict[str, List[int]]:
    """{name: shape} of the container's speech constants."""
    from neurobrix.nbx.weight_presence import read_safetensors_header
    path = Path(cache_path) / CONSTANTS
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the container holds no {CONSTANTS}.")
    return {name: entry["shape"] for name, entry in read_safetensors_header(str(path))[0].items() if name != "__metadata__"}


def start_noise(ctx, mel_bins: int, frames: int) -> Optional[np.ndarray]:
    """The noise [1, mel_bins, frames] the solver starts from when it is the container's (`flow.speech.start_noise`: its
    creator drew it once, a sound reads its first frames); None: the noise is the request's seed's."""
    sp = speech_contract(ctx)
    if not answers_a_whole_prompt(sp):
        return None
    drawn = speech_constant(ctx.pkg.cache_path, read_fact(sp, "start_noise", where="topology.json flow.speech", kind=str), "F32", 2)
    if drawn.shape[0] != mel_bins or drawn.shape[1] < frames:
        raise RuntimeError(f"ZERO FALLBACK: the solver starts from {mel_bins} x {frames} values of noise and the container "
                           f"holds {drawn.shape[0]} x {drawn.shape[1]}. Say a shorter text.")
    return np.ascontiguousarray(drawn[None, :, :frames])


def graph_input_names(executor) -> List[str]:
    """The input names a component's graph declares (its executor's DAG)."""
    dag = getattr(executor, "_dag", None) or {}
    return [t["input_name"] for t in dag.get("tensors", {}).values() if t.get("input_name")]


def speech_codes(generated_ids: List[int], ctx, token_embed: str) -> List[int]:
    """The speech LM's ids the token2wav encoder can embed: those below the row count of the token table (canonical
    token `token_embed`, the branch's NeuroTax) in the speech leg's flow_encoder graph - the LM's start/stop ids sit
    past it. A graph that holds none is refused."""
    enc = require(require(speech_contract(ctx), "components", "speech components"), "flow_encoder", "speech components")
    dag = getattr(ctx.executors.get(enc), "_dag", None) or {}
    rows = next((t["shape"][0] for t in dag.get("tensors", {}).values()
                 if token_embed in t.get("weight_name", "").split(".") and t.get("shape")), None)
    if rows is None:
        raise RuntimeError(f"ZERO FALLBACK: the speech leg's flow_encoder '{enc}' holds no token table in its graph; the "
                           f"codes it can speak are not known.")
    return [t for t in generated_ids if t < int(rows)]


def watermarked(ctx, wave: np.ndarray, run) -> np.ndarray:
    """The sound a speech-token TTS gives back: `wave`, at the vocoder's rate, carrying its creator's inaudible mark
    (contract 2.6 `flow.speech.watermark`): brought to the mark's rate, through the container's own `watermark`
    component (`run(component, [1, samples])`), and back. No request turns it off; a flow of another kind has none."""
    if ctx.pkg.topology["flow"].get("type") != "tts_llm":
        return wave
    from neurobrix.core.module.audio.sound_loading import resampled, resampler_facts
    speech = speech_contract(ctx)
    block, where = read_fact(speech, "watermark", where="topology.json flow.speech", kind=dict), "topology.json flow.speech.watermark"
    rate, how = read_fact(block, "sample_rate", where=where, kind=int), resampler_facts(block, "resampler", where)
    own = read_fact(speech["vocoder"], "sample_rate", where=VOCODER, kind=int)
    component = read_fact(speech["components"], "watermark", where="topology.json flow.speech.components", kind=str)
    marked = np.asarray(run(component, resampled(wave, own, rate, how, where)[None]), np.float32).reshape(-1)
    return resampled(marked, rate, own, how, where)


def dump_leg(span_ids, codes, mel: np.ndarray, wav: np.ndarray, speaker: str) -> None:
    """`NBX_SPEECH_DUMP=<dir>` (default off): the leg's bisection points (span ids, speech codes, mel, waveform) for
    a vendor-replay adjudication - codes through the vendor's token2wav decide whether a defect is upstream
    (conditioning, AR) or in our token2wav."""
    import os
    dump_dir = os.environ.get("NBX_SPEECH_DUMP")
    if not dump_dir:
        return
    Path(dump_dir).mkdir(parents=True, exist_ok=True)
    np.savez(str(Path(dump_dir) / "speech_leg_dump.npz"), span_ids=np.asarray(span_ids, dtype=np.int64),
             codes=np.asarray(codes, dtype=np.int64), mel=mel, wav=wav, speaker=np.asarray([speaker]))
    log.debug(f"   [speech_cfm] NBX_SPEECH_DUMP -> {dump_dir}/speech_leg_dump.npz")


# Power-of-two bucket floor for causal AR SequenceGraph capture: amortizes graph
# captures across the first 32 tokens without padding tiny steps past a warp tile.
CAUSAL_AR_MIN_BUCKET = 32

# Mask values at or below -1e4 (including -inf and fp16 finfo.min = -65504.0)
# zero out masked positions after exp() in fp16/bf16/fp32 softmax.
CAUSAL_MASK_NEG_FILL_CEILING = -1e4

_CAUSAL_MASK_PROP_OPS = frozenset({
    "aten::slice", "aten::unsqueeze", "aten::squeeze",
    "aten::expand", "aten::view", "aten::_unsafe_view", "aten::reshape",
    "aten::_to_copy", "aten::to", "aten::clone", "aten::contiguous",
    "aten::where", "aten::logical_not", "aten::masked_fill", "aten::mul",
})

_SCORE_PASSTHROUGH_OPS = frozenset({
    "aten::_to_copy", "aten::to", "aten::clone", "aten::contiguous",
    "aten::view", "aten::_unsafe_view", "aten::reshape",
})

_SCORE_CONSUMER_OPS = _SCORE_PASSTHROUGH_OPS | frozenset({
    "aten::mul", "aten::div", "aten::add", "aten::masked_fill", "aten::where",
})

_ATTN_WEIGHT_CONSUMER_OPS = _SCORE_PASSTHROUGH_OPS | frozenset({
    "aten::dropout", "aten::expand",
})

_CAUSAL_BACKBONE_ALLOWED_OPS = frozenset({
    "aten::scaled_dot_product_attention", "aten::_softmax", "aten::softmax",
    "aten::mm", "aten::bmm", "aten::matmul", "aten::linear", "aten::addmm",
    "aten::add", "aten::sub", "aten::mul", "aten::div", "aten::neg",
    "aten::silu", "aten::gelu", "aten::relu", "aten::tanh", "aten::sigmoid",
    "aten::cos", "aten::sin", "aten::rsqrt", "aten::pow", "aten::sqrt",
    "aten::cat", "aten::slice", "aten::embedding",
    "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::transpose", "aten::permute",
    "aten::t", "aten::unsqueeze", "aten::squeeze", "aten::expand", "aten::contiguous",
    "aten::clone", "aten::alias", "aten::detach", "aten::dropout",
    "aten::_to_copy", "aten::to", "aten::arange", "aten::full", "aten::ones", "aten::zeros",
    "aten::scalar_tensor", "aten::gt", "aten::lt", "aten::ge", "aten::le", "aten::eq",
    "aten::triu", "aten::tril", "aten::logical_not", "aten::where", "aten::masked_fill",
    "aten::layer_norm", "aten::native_layer_norm", "aten::rms_norm",
    "custom::rms_norm", "custom::swiglu", "custom::geglu", "custom::residual_rms_norm",
})


def _tensor_shape(tid: str, tensors: Dict[str, Any], op: Dict[str, Any], idx: int) -> Optional[List[Any]]:
    t_info = tensors.get(tid) if isinstance(tensors, dict) else None
    if isinstance(t_info, dict) and isinstance(t_info.get("shape"), list):
        return t_info["shape"]
    shapes = op.get("input_shapes") or []
    if idx < len(shapes) and isinstance(shapes[idx], list):
        return shapes[idx]
    return None


def _is_neg_inf_fill(val: Any) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    return (math.isinf(val) and val < 0) or float(val) <= CAUSAL_MASK_NEG_FILL_CEILING


def _is_causal_triu_source(op: Dict[str, Any], ops: Dict[str, Any], producer: Dict[str, str]) -> bool:
    """True only for `aten::triu(full(-inf/dtype_min), diagonal=1)` (strictly upper-triangular causal mask)."""
    attrs = op.get("attributes") or {}
    diag = op_argument(attrs, "diagonal", 1, op="aten::triu", when_none=0)
    if diag != 1:
        return False
    ins = op.get("input_tensor_ids") or []
    if not ins:
        return False
    src = ops.get(producer.get(ins[0], "")) or {}
    if src.get("op_type") != "aten::full":
        return False
    fill_val = op_argument(src.get("attributes") or {}, "fill_value", 1, op="aten::full", when_none=None)
    return _is_neg_inf_fill(fill_val)


def _causal_tril_where_sources(ops: Dict[str, Any], producer: Dict[str, str]) -> set:
    """Reuse `dead_causal_mask` checks: `tril(diagonal=0) -> logical_not -> where(-inf, 0.0)`."""
    from neurobrix.core.optim.passes.dead_causal_mask import keeps_main_diagonal, scalar_fill
    sources = set()
    for uid, op in ops.items():
        if not isinstance(op, dict) or op.get("op_type") != "aten::where":
            continue
        ins = op.get("input_tensor_ids") or []
        if len(ins) < 3:
            continue
        cond = ops.get(producer.get(ins[0], "")) or {}
        if cond.get("op_type") != "aten::logical_not":
            continue
        c_ins = cond.get("input_tensor_ids") or []
        tril = ops.get(producer.get(c_ins[0], "")) if c_ins else None
        if not isinstance(tril, dict) or tril.get("op_type") != "aten::tril":
            continue
        if not keeps_main_diagonal(tril):
            continue
        t_val = scalar_fill(ops, producer.get(ins[1]))
        f_val = scalar_fill(ops, producer.get(ins[2]))
        if _is_neg_inf_fill(t_val) and f_val == 0.0:
            sources.add(uid)
    return sources


def _propagate_causal_mask_producers(ops: Dict[str, Any], producer: Dict[str, str], consumers: Dict[str, List[str]]) -> set:
    tainted = {
        uid for uid, op in ops.items()
        if isinstance(op, dict) and op.get("op_type") == "aten::triu" and _is_causal_triu_source(op, ops, producer)
    } | _causal_tril_where_sources(ops, producer)
    queue = list(tainted)
    while queue:
        uid = queue.pop(0)
        for tid in (ops[uid].get("output_tensor_ids") or []):
            for cid in consumers.get(tid, ()):
                if cid not in tainted and (ops.get(cid) or {}).get("op_type") in _CAUSAL_MASK_PROP_OPS:
                    tainted.add(cid)
                    queue.append(cid)
    return tainted


def _op_mixes_sequence_axis(uid: str, op: Dict[str, Any], tainted: set, tensors: Dict[str, Any]) -> bool:
    """Refuse `aten::cat` on non-last axis or `aten::slice` with non-zero start on non-last axis (look-ahead shift)."""
    if uid in tainted:
        return False
    ot = op.get("op_type")
    attrs = op.get("attributes") or {}
    if ot == "aten::cat":
        dim = op_argument(attrs, "dim", 1, op="aten::cat", when_none=0)
        if dim != -1:
            return True
    elif ot == "aten::slice":
        dim = op_argument(attrs, "dim", 1, op="aten::slice", when_none=0)
        start = op_argument(attrs, "start", 2, op="aten::slice", when_none=0)
        ins = op.get("input_tensor_ids") or []
        shape = _tensor_shape(ins[0], tensors, op, 0) if ins else None
        ndim = len(shape) if shape is not None else None
        is_last = (dim == -1) or (ndim is not None and isinstance(dim, int) and dim == ndim - 1)
        if not is_last and isinstance(start, int) and start != 0:
            return True
    return False


def _op_is_causal_sdpa(op: Dict[str, Any], producer: Dict[str, str], tainted: set) -> bool:
    attrs = op.get("attributes") or {}
    if attrs.get("nbx_causal_from_mask"):
        return True
    if op_argument(attrs, "is_causal", 5, op="aten::scaled_dot_product_attention", when_none=False) is True:
        return True
    ins = op.get("input_tensor_ids") or []
    return len(ins) > 3 and producer.get(ins[3]) in tainted


def _op_is_causal_softmax(op: Dict[str, Any], ops: Dict[str, Any], producer: Dict[str, str], tainted: set) -> bool:
    ins = op.get("input_tensor_ids") or []
    if not ins:
        return False
    src_uid = producer.get(ins[0])
    for _ in range(4):
        if src_uid is None:
            return False
        if src_uid in tainted:
            return True
        src_op = ops.get(src_uid) or {}
        ot = src_op.get("op_type")
        if ot in ("aten::add", "aten::masked_fill", "aten::where"):
            return any(producer.get(t) in tainted for t in (src_op.get("input_tensor_ids") or []))
        if ot in _SCORE_PASSTHROUGH_OPS and src_op.get("input_tensor_ids"):
            src_uid = producer.get(src_op["input_tensor_ids"][0])
            continue
        return False
    return False


def _all_consumers_reach(
    start_uid: str, ops: Dict[str, Any], consumers: Dict[str, List[str]],
    targets: set, bridge_ops: frozenset,
) -> bool:
    """True when `start_uid` has at least one consumer and every path through `bridge_ops` terminates in `targets`."""
    frontier = [(start_uid, 0)]
    reached_any = False
    while frontier:
        uid, depth = frontier.pop()
        if depth > 6:
            return False
        outs = (ops.get(uid) or {}).get("output_tensor_ids") or []
        cids = [c for tid in outs for c in consumers.get(tid, ())]
        if not cids:
            return False
        for cid in cids:
            if cid in targets:
                reached_any = True
            elif (ops.get(cid) or {}).get("op_type") in bridge_ops:
                frontier.append((cid, depth + 1))
            else:
                return False
    return reached_any


def _originates_from(
    tid: str, ops: Dict[str, Any], producer: Dict[str, str],
    sources: set, bridge_ops: frozenset,
) -> bool:
    """True when `tid` leads back through `bridge_ops` to a producer in `sources`."""
    uid = producer.get(tid)
    for _ in range(5):
        if uid is None:
            return False
        if uid in sources:
            return True
        op = ops.get(uid) or {}
        if op.get("op_type") in bridge_ops and op.get("input_tensor_ids"):
            uid = producer.get(op["input_tensor_ids"][0])
            continue
        return False
    return False


def _classify_contractions(
    ops: Dict[str, Any], tensors: Dict[str, Any],
    producer: Dict[str, str], consumers: Dict[str, List[str]], causal_softmaxes: set,
) -> Optional[Tuple[set, set]]:
    """Verify every `aten::bmm`/`aten::matmul` is either a K=1 outer product (RoPE),
    a QK^T score product feeding only proved causal softmaxes, or an Attn@V product
    whose left operand comes from a proved causal softmax. Returns None on any violation."""
    qkt_ops, outer_ops = set(), set()
    for uid, op in ops.items():
        if op.get("op_type") not in ("aten::bmm", "aten::matmul"):
            continue
        ins = op.get("input_tensor_ids") or []
        if len(ins) < 2:
            return None
        s0 = _tensor_shape(ins[0], tensors, op, 0)
        s1 = _tensor_shape(ins[1], tensors, op, 1)
        if s0 and s1 and len(s0) >= 2 and len(s1) >= 2 and s0[-1] == 1 and s1[-2] == 1:
            outer_ops.add(uid)
            continue
        if _all_consumers_reach(uid, ops, consumers, causal_softmaxes, _SCORE_CONSUMER_OPS):
            qkt_ops.add(uid)
            continue
        if _originates_from(ins[0], ops, producer, causal_softmaxes, _ATTN_WEIGHT_CONSUMER_OPS):
            continue
        return None
    return qkt_ops, outer_ops


def _op_is_safe_axis_move(
    uid: str, op: Dict[str, Any], ops: Dict[str, Any], tensors: Dict[str, Any],
    producer: Dict[str, str], consumers: Dict[str, List[str]],
    qkt_ops: set, outer_ops: set, causal_sdpas: set,
) -> bool:
    """Forbid transposing/permuting the sequence axis into the feature (last) axis unless
    the tensor comes from a K=1 outer product (RoPE) or feeds only causal QK^T / SDPA."""
    ot = op.get("op_type")
    ins = op.get("input_tensor_ids") or []
    if not ins:
        return False
    if ot == "aten::t":
        return (ins[0] not in producer) and (not ins[0].startswith("input::"))
    attrs = op.get("attributes") or {}
    shape = _tensor_shape(ins[0], tensors, op, 0)
    ndim = len(shape) if shape is not None else None
    if ot == "aten::transpose":
        d0 = op_argument(attrs, "dim0", 1, op="aten::transpose", when_none=None)
        d1 = op_argument(attrs, "dim1", 2, op="aten::transpose", when_none=None)
        if ndim is not None and isinstance(d0, int) and isinstance(d1, int):
            if (d0 % ndim) != ndim - 1 and (d1 % ndim) != ndim - 1:
                return True
    elif ot == "aten::permute":
        dims = op_argument(attrs, "dims", 1, op="aten::permute", when_none=None)
        if ndim is not None and isinstance(dims, list) and dims and isinstance(dims[-1], int):
            if (dims[-1] % ndim) == ndim - 1:
                return True
    if _originates_from(ins[0], ops, producer, outer_ops, _SCORE_PASSTHROUGH_OPS):
        return True
    return _all_consumers_reach(uid, ops, consumers, qkt_ops | causal_sdpas, _ATTN_WEIGHT_CONSUMER_OPS)


def is_causal_backbone_dag(dag) -> bool:
    """Return True only when every op in `dag` is in the strict allow-list, no op
    shifts, concatenates, contracts, or transposes the sequence axis into a feature-mixing
    op, and EVERY attention op (SDPA or explicit softmax) is topologically proved causal."""
    if not isinstance(dag, dict):
        return False
    ops = dag.get("ops")
    if not isinstance(ops, dict) or not ops:
        return False
    tensors = dag.get("tensors") or {}
    producer: Dict[str, str] = {}
    consumers: Dict[str, List[str]] = {}
    for uid, op in ops.items():
        if not isinstance(op, dict) or op.get("op_type") not in _CAUSAL_BACKBONE_ALLOWED_OPS:
            return False
        for tid in (op.get("output_tensor_ids") or []):
            producer[tid] = uid
        for tid in (op.get("input_tensor_ids") or []):
            consumers.setdefault(tid, []).append(uid)

    tainted = _propagate_causal_mask_producers(ops, producer, consumers)
    causal_softmaxes, causal_sdpas = set(), set()
    for uid, op in ops.items():
        if _op_mixes_sequence_axis(uid, op, tainted, tensors):
            return False
        ot = op.get("op_type")
        if ot == "aten::scaled_dot_product_attention":
            if not _op_is_causal_sdpa(op, producer, tainted):
                return False
            causal_sdpas.add(uid)
        elif ot in ("aten::_softmax", "aten::softmax"):
            if not _op_is_causal_softmax(op, ops, producer, tainted):
                return False
            causal_softmaxes.add(uid)
    if not (causal_softmaxes or causal_sdpas):
        return False

    classified = _classify_contractions(ops, tensors, producer, consumers, causal_softmaxes)
    if classified is None:
        return False
    qkt_ops, outer_ops = classified
    for uid, op in ops.items():
        if op.get("op_type") in ("aten::transpose", "aten::permute", "aten::t"):
            if not _op_is_safe_axis_move(uid, op, ops, tensors, producer, consumers, qkt_ops, outer_ops, causal_sdpas):
                return False
    return True


def causal_backbone_max_positions(dag) -> Optional[int]:
    """If `dag` feeds `input::position_ids` into a learned `aten::embedding` table,
    return the smallest table row count so bucketing never indexes past it (0 if unknown);
    return None when positions are computed analytically (e.g. RoPE)."""
    if not isinstance(dag, dict):
        return None
    ops = dag.get("ops") or {}
    tensors = dag.get("tensors") or {}
    producer = {tid: uid for uid, op in ops.items() if isinstance(op, dict) for tid in (op.get("output_tensor_ids") or [])}
    pos_bridge = _SCORE_PASSTHROUGH_OPS | frozenset({"aten::slice", "aten::unsqueeze", "aten::squeeze"})
    bound: Optional[int] = None
    for op in ops.values():
        if not isinstance(op, dict) or op.get("op_type") != "aten::embedding":
            continue
        ins = op.get("input_tensor_ids") or []
        if len(ins) < 2:
            continue
        tid = ins[1]
        for _ in range(5):
            if tid == "input::position_ids":
                shape = _tensor_shape(ins[0], tensors, op, 0)
                if not shape or not isinstance(shape[0], int) or shape[0] <= 0:
                    return 0
                bound = shape[0] if bound is None else min(bound, shape[0])
                break
            src = ops.get(producer.get(tid, "")) or {}
            if src.get("op_type") in pos_bridge and src.get("input_tensor_ids"):
                tid = src["input_tensor_ids"][0]
                continue
            break
    return bound


def causal_ar_bucket(seq_len: int, min_bucket: int = CAUSAL_AR_MIN_BUCKET) -> int:
    """Smallest power of two >= max(seq_len, min_bucket) for causal AR SequenceGraph reuse."""
    n = max(1, int(seq_len))
    b = max(1, int(min_bucket))
    while b < n:
        b <<= 1
    return b


def backbone_extent(seq_len: int, use_buckets: bool, max_pos: Optional[int]) -> int:
    """The rows one step of the codec decoder runs at for a context of `seq_len`: a causal one's bucket, the context's own
    where the bucket goes past the `max_pos` positions it knows, or the decoder is not causal."""
    bucket = causal_ar_bucket(seq_len, CAUSAL_AR_MIN_BUCKET) if use_buckets else seq_len
    return seq_len if max_pos is not None and bucket > max_pos else bucket


def backbone_rows(dag, seq_len: int) -> int:
    """`backbone_extent` of the decoder whose graph is `dag`."""
    return backbone_extent(seq_len, is_causal_backbone_dag(dag), causal_backbone_max_positions(dag))


def causal_backbone_facts(executor) -> Tuple[bool, Optional[int]]:
    """Return `(use_buckets, max_pos)` for `executor`, read once per loaded graph from its unrewritten source DAG."""
    if executor is None:
        return False, None
    cur_dag = getattr(executor, "_dag", None)
    cached = getattr(executor, "_causal_backbone_facts", None)
    if cached is not None and cached[0] is cur_dag:
        return cached[1], cached[2]
    source = getattr(executor, "source_graph", None)
    dag = source() if callable(source) else cur_dag
    use_buckets = is_causal_backbone_dag(dag)
    max_pos = causal_backbone_max_positions(dag) if use_buckets else None
    setattr(executor, "_causal_backbone_facts", (cur_dag, use_buckets, max_pos))
    return use_buckets, max_pos
