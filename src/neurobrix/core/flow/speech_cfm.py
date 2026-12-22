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
FALLBACK on unknown or missing contract keys (published v0.2 containers
omitting t_scheduler or finalize keep RL11 cosine/True compatibility);
no model names anywhere.
"""

import functools
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neurobrix.core.flow.shared_steps import require_contract
import logging
log = logging.getLogger(__name__)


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
    """The n_steps + 1 solver times: the uniform grid on [0, 1] through `vocoder.t_scheduler`. Published v0.2
    containers that omit `t_scheduler` keep the RL11 cosine compatibility until rebuilt containers are validated on
    both branches; an unknown schedule name is refused."""
    name = voc.get("t_scheduler")
    if name is None:
        log.debug("[SpeechCFM] RL11 compat: vocoder.t_scheduler absent in v0.2 container; using cosine")
        name = "cosine"
    sched = T_SCHEDULES.get(name)
    if sched is None:
        raise RuntimeError(f"ZERO FALLBACK: vocoder.t_scheduler '{name}' has no schedule in the speech leg "
                           f"(known: {sorted(T_SCHEDULES)}).")
    return [sched(v) for v in np.linspace(0.0, 1.0, n_steps + 1)]


def encoder_trim(voc: Dict[str, Any]) -> int:
    """Mel frames cut off the encoder's tail: none when `vocoder.finalize` is true (or absent in published v0.2
    containers, RL11 compat), `pre_lookahead_len * up_rate` when it is false."""
    finalize = voc.get("finalize")
    if finalize is None:
        log.debug("[SpeechCFM] RL11 compat: vocoder.finalize absent in v0.2 container; keeping frames (True)")
    if finalize is None or finalize:
        return 0
    return int(require(voc, "pre_lookahead_len", "finalize")) * int(require(voc, "up_rate", "finalize"))


def speaker_key(sp: Dict[str, Any], resolved: Dict[str, Any], names) -> Tuple[str, str]:
    """(`<speaker_constants>.<speaker>`, speaker) of the requested voice (`global.speaker`, else `default_speaker`)
    among the constant names `names`; a speaker the constants do not declare is refused, naming those they do."""
    prefix = str(require(sp, "speaker_constants", "speaker constants"))
    speaker = str(resolved.get("global.speaker") or require(sp, "default_speaker", "speaker selection")).lower()
    declared = sorted({k.split(".")[1] for k in names if k.startswith(f"{prefix}.")})
    if speaker not in declared:
        raise RuntimeError(f"ZERO FALLBACK: unknown speaker '{speaker}' - declared speakers: {declared}.")
    return f"{prefix}.{speaker}", speaker


def graph_input_names(executor) -> List[str]:
    """The input names a component's graph declares (its executor's DAG)."""
    dag = getattr(executor, "_dag", None) or {}
    return [t["input_name"] for t in dag.get("tensors", {}).values() if t.get("input_name")]


def speech_codes(generated_ids: List[int], defaults: Dict[str, Any], ctx, token_embed: str) -> List[int]:
    """The speech LM's ids the token2wav encoder can embed: those below `vocoder_vocab_size`, else below the row
    count of the token table (canonical token `token_embed`, the branch's NeuroTax) in the speech leg's flow_encoder
    graph - the LM's start/stop ids sit past it. Neither declared is refused."""
    vocab = defaults.get("vocoder_vocab_size")
    if vocab is None:
        enc = require(require(speech_contract(ctx), "components", "speech components"), "flow_encoder",
                      "speech components")
        dag = getattr(ctx.executors.get(enc), "_dag", None) or {}
        vocab = next((t["shape"][0] for t in dag.get("tensors", {}).values()
                      if token_embed in t.get("weight_name", "").split(".") and t.get("shape")), None)
    if vocab is None:
        raise RuntimeError("ZERO FALLBACK: no speech vocabulary - defaults.vocoder_vocab_size or a token table in "
                           "the speech leg's flow_encoder graph.")
    return [t for t in generated_ids if t < int(vocab)]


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


def reference_audio_encoder_slots(comps: Dict[str, Any], available_components) -> Dict[str, str]:
    """Resolve declared speaker_encoder AND speech_tokenizer slots for runtime `--reference-audio`
    voice cloning in speech_cfm. Refuses by name when either required encoder is absent."""
    avail = set(available_components or ())
    sp_enc = next(
        (str(comps[k]) for k in ("speaker_encoder", "voice_encoder", "ve") if comps.get(k) and comps[k] in avail),
        None,
    )
    if sp_enc is None:
        raise RuntimeError(
            "ZERO FALLBACK: --reference-audio on speech_cfm requires a declared speaker_encoder "
            "in topology.flow.speech.components; this container declares none."
        )
    st_comp = next(
        (str(comps[k]) for k in ("speech_tokenizer", "prompt_encoder", "s3_encoder") if comps.get(k) and comps[k] in avail),
        None,
    )
    if st_comp is None:
        raise RuntimeError(
            "ZERO FALLBACK: --reference-audio on speech_cfm requires a declared speech_tokenizer "
            "in topology.flow.speech.components alongside speaker_encoder; this container declares none."
        )
    return {"speaker_encoder": sp_enc, "speech_tokenizer": st_comp}


def _require_dsp_int(voc: Dict[str, Any], key: str) -> int:
    val = voc.get(key)
    if val is None:
        raise RuntimeError(
            f"ZERO FALLBACK: --reference-audio requires {key!r} declared in topology.flow.speech.vocoder."
        )
    return int(val)


def extract_reference_mel_np(wav_path: str, voc: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Load a reference WAV via core/module/audio/mel_dsp and compute (pcm_1d_f32, log_mel_2d_f32 [T, mel_bins])
    strictly from the container's declared vocoder reference DSP parameters (no hardcoded fallbacks)."""
    from neurobrix.core.module.audio import mel_dsp
    sr = _require_dsp_int(voc, "ref_sample_rate")
    mel_bins = _require_dsp_int(voc, "mel_bins")
    n_fft = _require_dsp_int(voc, "ref_n_fft")
    hop = _require_dsp_int(voc, "ref_hop_length")
    win = int(voc["ref_win_length"]) if voc.get("ref_win_length") is not None else n_fft
    pcm = mel_dsp.load_audio(wav_path, sr).astype(np.float32)
    power = mel_dsp.stft_power(pcm, n_fft, hop, window=mel_dsp.hann_window(win, periodic=True), pad_mode="reflect")
    fmin = float(voc["ref_fmin"]) if voc.get("ref_fmin") is not None else 0.0
    fmax = float(voc["ref_fmax"]) if voc.get("ref_fmax") is not None else None
    fb = mel_dsp.mel_filters(sr, n_fft, mel_bins, htk=False, norm="slaney", fmin=fmin, fmax=fmax)
    mel_spec = np.maximum(fb @ power, 1e-10)
    log_mel = np.log(mel_spec).T.astype(np.float32)
    return pcm, np.ascontiguousarray(log_mel)


def extract_graph_audio_input(
    wav_path: str,
    dag: Dict[str, Any],
    voc: Dict[str, Any],
) -> Tuple[str, np.ndarray, str]:
    """Prepare the audio/mel input declared by a speaker encoder graph using the container's
    declared vocoder DSP contract. Refuses missing input specs or unknown mel layouts by name."""
    from neurobrix.core.module.audio import mel_dsp
    in_spec = next((t for t in (dag or {}).get("tensors", {}).values() if t.get("input_name")), None)
    if in_spec is None:
        raise RuntimeError("ZERO FALLBACK: speaker_encoder graph declares no named input tensor.")
    in_name = str(in_spec["input_name"])
    shape = list(in_spec.get("shape") or [])
    sym_dims = ((in_spec.get("symbolic_shape") or {}).get("dims") or [])
    dtype_str = str(in_spec.get("dtype") or "float32")

    sr = _require_dsp_int(voc, "ref_sample_rate")
    pcm = mel_dsp.load_audio(wav_path, sr).astype(np.float32)
    if any(k in in_name.lower() for k in ("wav", "audio", "pcm")):
        return in_name, np.ascontiguousarray(pcm[None]), dtype_str

    mel_bins = _require_dsp_int(voc, "mel_bins")
    if len(shape) != 3:
        raise RuntimeError(f"ZERO FALLBACK: speaker_encoder mel input {in_name!r} has non-3D shape {shape}.")
    d1, d2 = shape[1], shape[2]
    s1_fixed = len(sym_dims) == 3 and isinstance(sym_dims[1], int)
    s2_fixed = len(sym_dims) == 3 and isinstance(sym_dims[2], int)
    if d2 == mel_bins:
        channels_last = True
        fixed_frames = int(d1) if (isinstance(d1, int) and (s1_fixed or not sym_dims)) else None
    elif d1 == mel_bins:
        channels_last = False
        fixed_frames = int(d2) if (isinstance(d2, int) and (s2_fixed or not sym_dims)) else None
    else:
        raise RuntimeError(
            f"ZERO FALLBACK: speaker_encoder input {in_name!r} shape {shape} does not match "
            f"declared mel_bins={mel_bins} on axis 1 or 2."
        )

    _, log_mel = extract_reference_mel_np(wav_path, voc)
    if fixed_frames is not None and fixed_frames > 0:
        if log_mel.shape[0] >= fixed_frames:
            log_mel = log_mel[:fixed_frames]
        else:
            pad = np.zeros((fixed_frames - log_mel.shape[0], mel_bins), dtype=np.float32)
            log_mel = np.concatenate([log_mel, pad], axis=0)
    arr = log_mel[None, :, :] if channels_last else log_mel.T[None, :, :]
    return in_name, np.ascontiguousarray(arr), dtype_str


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


def _attr_scalar(val: Any) -> Any:
    return val.get("value") if isinstance(val, dict) else val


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
    args = attrs.get("args") or []
    kw = attrs.get("kwargs") or {}
    diag = _attr_scalar(args[1] if len(args) > 1 else kw.get("diagonal", 0))
    if diag != 1:
        return False
    ins = op.get("input_tensor_ids") or []
    if not ins:
        return False
    src = ops.get(producer.get(ins[0], "")) or {}
    if src.get("op_type") != "aten::full":
        return False
    s_args = (src.get("attributes") or {}).get("args") or []
    s_kw = (src.get("attributes") or {}).get("kwargs") or {}
    fill_val = _attr_scalar(s_args[1] if len(s_args) > 1 else s_kw.get("fill_value"))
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
    args = attrs.get("args") or []
    kw = attrs.get("kwargs") or {}
    if ot == "aten::cat":
        dim = _attr_scalar(attrs.get("dim") if "dim" in attrs else (args[1] if len(args) > 1 else kw.get("dim", 0)))
        if dim != -1:
            return True
    elif ot == "aten::slice":
        dim = _attr_scalar(attrs.get("dim") if "dim" in attrs else (args[1] if len(args) > 1 else kw.get("dim", 0)))
        start = _attr_scalar(attrs.get("start") if "start" in attrs else (args[2] if len(args) > 2 else kw.get("start", 0)))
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
    kw = attrs.get("kwargs") or {}
    if kw.get("is_causal") is True:
        return True
    args = attrs.get("args") or []
    if len(args) > 5 and _attr_scalar(args[5]) is True:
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
    targets: set, bridge_ops: frozenset, max_depth: int = 6,
) -> bool:
    """True when `start_uid` has at least one consumer and every path through `bridge_ops` terminates in `targets`."""
    frontier = [(start_uid, 0)]
    reached_any = False
    while frontier:
        uid, depth = frontier.pop()
        if depth > max_depth:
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
    sources: set, bridge_ops: frozenset, max_depth: int = 4,
) -> bool:
    """True when `tid` traces back through `bridge_ops` to a producer in `sources`."""
    uid = producer.get(tid)
    for _ in range(max_depth + 1):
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
    args = attrs.get("args") or []
    kw = attrs.get("kwargs") or {}
    shape = _tensor_shape(ins[0], tensors, op, 0)
    ndim = len(shape) if shape is not None else None
    if ot == "aten::transpose":
        d0 = _attr_scalar(attrs.get("dim0") if "dim0" in attrs else (args[1] if len(args) > 1 else kw.get("dim0")))
        d1 = _attr_scalar(attrs.get("dim1") if "dim1" in attrs else (args[2] if len(args) > 2 else kw.get("dim1")))
        if ndim is not None and isinstance(d0, int) and isinstance(d1, int):
            if (d0 % ndim) != ndim - 1 and (d1 % ndim) != ndim - 1:
                return True
    elif ot == "aten::permute":
        dims = _attr_scalar(attrs.get("dims") if "dims" in attrs else (args[1] if len(args) > 1 else kw.get("dims")))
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
