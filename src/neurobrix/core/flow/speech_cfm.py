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


def reference_audio_encoder_slots(comps: Dict[str, Any], available_components) -> Dict[str, str]:
    """Resolve declared speaker/voice encoder (and optional speech tokenizer) slots for runtime
    `--reference-audio` voice cloning in speech_cfm. Refuses by name when the container declares none."""
    avail = set(available_components or ())
    sp_enc = None
    for key in ("speaker_encoder", "voice_encoder", "ve"):
        cand = comps.get(key)
        if cand and cand in avail:
            sp_enc = str(cand)
            break

    if sp_enc is None:
        raise RuntimeError(
            "ZERO FALLBACK: --reference-audio on speech_cfm requires a declared speaker_encoder / ve "
            "component in topology.flow.speech.components; this container ships none."
        )
    out: Dict[str, str] = {"speaker_encoder": sp_enc}
    for key in ("speech_tokenizer", "prompt_encoder", "s3_encoder"):
        cand = comps.get(key)
        if cand and cand in avail:
            out["speech_tokenizer"] = str(cand)
            break
    return out


def extract_reference_mel_np(wav_path: str, voc: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Load a reference WAV via core/module/audio/mel_dsp and compute (pcm_1d_f32, log_mel_2d_f32 [T, mel_bins])
    using the container's declared vocoder/reference DSP parameters."""
    from neurobrix.core.module.audio import mel_dsp
    sr = int(voc.get("ref_sample_rate") or voc.get("sample_rate") or 24000)
    mel_bins = int(voc.get("mel_bins") or 80)
    n_fft = int(voc.get("ref_n_fft") or 1024)
    hop = int(voc.get("ref_hop_length") or 256)
    win = int(voc.get("ref_win_length") or n_fft)
    pcm = mel_dsp._load_audio(wav_path, sr).astype(np.float32)
    power = mel_dsp._stft_power(pcm, n_fft, win, hop)
    fb = mel_dsp._mel_filters(sr, n_fft, mel_bins, htk=False, norm="slaney")
    mel_spec = np.maximum(fb @ power, 1e-10)
    log_mel = np.log(mel_spec).T.astype(np.float32)  # [T_mel, mel_bins]
    return pcm, np.ascontiguousarray(log_mel)


def extract_graph_audio_input(
    wav_path: str,
    executor,
    voc: Optional[Dict[str, Any]] = None,
    default_sr: int = 16000,
) -> Tuple[str, np.ndarray, str]:
    """Prepare the exact audio/mel input declared by a speaker/voice encoder component graph.

    Reads the first input tensor spec from `executor._dag` (`input_name`, `shape`,
    `symbolic_shape`, `dtype`) with zero model hardcoding:
    - PCM inputs (`wav`/`audio`/`pcm` in name): resampled `[1, N]` float32 waveform.
    - Mel inputs (3-D `[B, T, n_mels]` or `[B, n_mels, T]`): computes log-mel via
      `core.module.audio.mel_dsp` matching the graph's declared `n_mels`, layout,
      and fixed frame length (if the time axis is not symbolic).
    """
    from neurobrix.core.module.audio import mel_dsp
    dag = getattr(executor, "_dag", None) or {}
    in_spec = next((t for t in dag.get("tensors", {}).values() if t.get("input_name")), None)
    in_name = str(in_spec["input_name"]) if in_spec else "mels"
    shape = list(in_spec.get("shape") or []) if in_spec else []
    sym_dims = ((in_spec.get("symbolic_shape") or {}).get("dims") or []) if in_spec else []
    dtype_str = str(in_spec.get("dtype") or "float32") if in_spec else "float32"

    v = voc or {}
    sr = int(v.get("ref_sample_rate") or default_sr)
    pcm = mel_dsp._load_audio(wav_path, sr).astype(np.float32)
    if any(k in in_name.lower() for k in ("wav", "audio", "pcm")):
        return in_name, np.ascontiguousarray(pcm[None]), dtype_str

    channels_last = True
    n_mels = int(v.get("mel_bins") or 80)
    fixed_frames: Optional[int] = None
    if len(shape) == 3:
        d1, d2 = shape[1], shape[2]
        s1_fixed = len(sym_dims) == 3 and isinstance(sym_dims[1], int)
        s2_fixed = len(sym_dims) == 3 and isinstance(sym_dims[2], int)
        if isinstance(d2, int) and d2 in (40, 64, 80, 128) and not (isinstance(d1, int) and d1 in (40, 64, 80, 128)):
            channels_last = True
            n_mels = int(d2)
            if isinstance(d1, int) and (s1_fixed or not sym_dims):
                fixed_frames = int(d1)
        elif isinstance(d1, int) and d1 in (40, 64, 80, 128):
            channels_last = False
            n_mels = int(d1)
            if isinstance(d2, int) and (s2_fixed or not sym_dims):
                fixed_frames = int(d2)

    n_fft = int(v.get("ref_n_fft") or (400 if sr <= 16000 else 1024))
    hop = int(v.get("ref_hop_length") or (160 if sr <= 16000 else 256))
    win = int(v.get("ref_win_length") or n_fft)
    power = mel_dsp._stft_power(pcm, n_fft, win, hop)
    fb = mel_dsp._mel_filters(sr, n_fft, n_mels, htk=False, norm="slaney")
    mel_spec = np.maximum(fb @ power, 1e-10)
    log_mel = np.log(mel_spec).T.astype(np.float32)  # [T, n_mels]
    if fixed_frames is not None and fixed_frames > 0:
        if log_mel.shape[0] >= fixed_frames:
            log_mel = log_mel[:fixed_frames]
        else:
            pad = np.zeros((fixed_frames - log_mel.shape[0], n_mels), dtype=np.float32)
            log_mel = np.concatenate([log_mel, pad], axis=0)
    arr = log_mel[None, :, :] if channels_last else log_mel.T[None, :, :]
    return in_name, np.ascontiguousarray(arr), dtype_str
