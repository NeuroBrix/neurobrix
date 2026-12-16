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
FALLBACK on missing contract keys; no model names anywhere.
"""

import functools
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    """The n_steps + 1 solver times: the uniform grid on [0, 1] through `vocoder.t_scheduler`. A block that names
    no schedule, or one the leg has none for, is refused."""
    name = require(voc, "t_scheduler", "CFM time schedule")
    sched = T_SCHEDULES.get(name)
    if sched is None:
        raise RuntimeError(f"ZERO FALLBACK: vocoder.t_scheduler '{name}' has no schedule in the speech leg "
                           f"(known: {sorted(T_SCHEDULES)}).")
    return [sched(v) for v in np.linspace(0.0, 1.0, n_steps + 1)]


def encoder_trim(voc: Dict[str, Any]) -> int:
    """Mel frames cut off the encoder's tail: none when `vocoder.finalize` is true (the encoder keeps its look-ahead
    frames), `pre_lookahead_len * up_rate` when it is false; a block that does not say is refused."""
    if require(voc, "finalize", "encoder look-ahead"):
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


# Power-of-two bucket floor for causal AR SequenceGraph capture: amortizes graph
# captures across the first 32 tokens without padding tiny steps past a warp tile.
CAUSAL_AR_MIN_BUCKET = 32

_CAUSAL_MASK_PROP_OPS = frozenset({
    "aten::triu", "aten::tril", "aten::slice", "aten::unsqueeze", "aten::squeeze",
    "aten::expand", "aten::view", "aten::_unsafe_view", "aten::reshape",
    "aten::_to_copy", "aten::to", "aten::clone", "aten::contiguous",
    "aten::where", "aten::logical_not", "aten::masked_fill", "aten::mul",
})

_CAUSAL_BACKBONE_ALLOWED_OPS = frozenset({
    "aten::scaled_dot_product_attention", "aten::_softmax", "aten::softmax",
    "aten::mm", "aten::bmm", "aten::matmul", "aten::linear", "aten::addmm",
    "aten::add", "aten::sub", "aten::mul", "aten::div", "aten::neg",
    "aten::silu", "aten::gelu", "aten::relu", "aten::tanh", "aten::sigmoid",
    "aten::cos", "aten::sin", "aten::rsqrt", "aten::pow", "aten::sqrt",
    "aten::cat", "aten::slice", "aten::select", "aten::index_select", "aten::embedding",
    "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::transpose", "aten::permute",
    "aten::t", "aten::unsqueeze", "aten::squeeze", "aten::expand", "aten::contiguous",
    "aten::clone", "aten::alias", "aten::detach", "aten::dropout",
    "aten::_to_copy", "aten::to", "aten::arange", "aten::full", "aten::ones", "aten::zeros",
    "aten::scalar_tensor", "aten::gt", "aten::lt", "aten::ge", "aten::le", "aten::eq",
    "aten::triu", "aten::tril", "aten::logical_not", "aten::where", "aten::masked_fill",
    "aten::layer_norm", "aten::native_layer_norm", "aten::rms_norm",
    "custom::rms_norm", "custom::swiglu", "custom::geglu", "custom::residual_rms_norm",
})


def _op_is_causal_sdpa(op: Dict[str, Any], producer: Dict[str, str], tainted: set) -> bool:
    attrs = op.get("attributes") or {}
    if attrs.get("nbx_causal_from_mask"):
        return True
    kw = attrs.get("kwargs") or {}
    if kw.get("is_causal") is True:
        return True
    args = attrs.get("args") or []
    if len(args) > 5:
        c = args[5]
        if (c.get("value") if isinstance(c, dict) else c) is True:
            return True
    ins = op.get("input_tensor_ids") or []
    return len(ins) > 3 and producer.get(ins[3]) in tainted


_SCORE_PASSTHROUGH_OPS = frozenset({
    "aten::_to_copy", "aten::to", "aten::clone", "aten::contiguous",
    "aten::view", "aten::_unsafe_view", "aten::reshape",
})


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


def _propagate_causal_mask_producers(ops: Dict[str, Any], consumers: Dict[str, List[str]]) -> set:
    tainted = {
        uid for uid, op in ops.items()
        if isinstance(op, dict) and op.get("op_type") in ("aten::triu", "aten::tril")
    }
    queue = list(tainted)
    while queue:
        uid = queue.pop(0)
        for tid in (ops[uid].get("output_tensor_ids") or []):
            for cid in consumers.get(tid, ()):
                if cid not in tainted and (ops.get(cid) or {}).get("op_type") in _CAUSAL_MASK_PROP_OPS:
                    tainted.add(cid)
                    queue.append(cid)
    return tainted


def is_causal_backbone_dag(dag) -> bool:
    """Return True only when every op in `dag` is in the strict position-wise /
    causal-attention allow-list and EVERY attention op (SDPA or explicit softmax)
    is topologically proved causal (is_causal=True or fed by a triu/tril mask)."""
    if not isinstance(dag, dict):
        return False
    ops = dag.get("ops")
    if not isinstance(ops, dict) or not ops:
        return False
    producer: Dict[str, str] = {}
    consumers: Dict[str, List[str]] = {}
    for uid, op in ops.items():
        if not isinstance(op, dict):
            return False
        if op.get("op_type") not in _CAUSAL_BACKBONE_ALLOWED_OPS:
            return False
        for tid in (op.get("output_tensor_ids") or []):
            producer[tid] = uid
        for tid in (op.get("input_tensor_ids") or []):
            consumers.setdefault(tid, []).append(uid)

    tainted = _propagate_causal_mask_producers(ops, consumers)
    attn_count = 0
    for op in ops.values():
        ot = op.get("op_type")
        if ot == "aten::scaled_dot_product_attention":
            attn_count += 1
            if not _op_is_causal_sdpa(op, producer, tainted):
                return False
        elif ot in ("aten::_softmax", "aten::softmax"):
            attn_count += 1
            if not _op_is_causal_softmax(op, ops, producer, tainted):
                return False
    return attn_count > 0


def causal_ar_bucket(seq_len: int, min_bucket: int, max_pos: int | None = None) -> int:
    """Smallest power-of-two sequence bucket >= max(seq_len, min_bucket), capped at
    `max_pos` when declared (refusing any seq_len > max_pos by name)."""
    s = int(seq_len)
    if max_pos is not None:
        mp = int(max_pos)
        if s > mp:
            raise RuntimeError(
                f"ZERO FALLBACK: causal AR sequence length {s} exceeds backbone max_pos {mp}."
            )
    n = max(s, int(min_bucket))
    bucket = 1 << (n - 1).bit_length()
    return min(bucket, int(max_pos)) if max_pos is not None else bucket
