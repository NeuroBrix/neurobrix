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


_NON_CAUSAL_REDUCTION_OPS = frozenset({
    "aten::mean",
    "aten::sum",
    "aten::var",
    "aten::std",
    "aten::batch_norm",
    "aten::_native_batch_norm_legit",
})


def is_causal_backbone_dag(dag) -> bool:
    """Return True when a backbone DAG applies a causal upper-triangular mask
    and contains no cross-position reduction or batch-norm op, so zero-padding
    the sequence tail to a power-of-two bucket leaves every prefix position
    strictly unchanged."""
    if not isinstance(dag, dict):
        return False
    ops = dag.get("ops")
    if not isinstance(ops, dict) or not ops:
        return False
    op_types = {op.get("op_type") for op in ops.values() if isinstance(op, dict)}
    return "aten::triu" in op_types and not (op_types & _NON_CAUSAL_REDUCTION_OPS)


def causal_ar_bucket(seq_len: int, min_bucket: int = 32) -> int:
    """Smallest power-of-two sequence bucket >= max(seq_len, min_bucket), so
    full-context causal AR steps share constant input shapes for SequenceGraph
    capture and avoid per-length autotune sweeps."""
    n = max(int(seq_len), int(min_bucket))
    return 1 << (n - 1).bit_length()
