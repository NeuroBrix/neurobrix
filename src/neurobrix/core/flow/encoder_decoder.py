"""The encoder-decoder flow both branches run: a recording transcribed window by window.

topology.flow.audio:
    stages:
      - component: model.encoder
        execution: forward
      - component: model.decoder
        execution: autoregressive
topology.flow.generation:
    lm_component, head_component (null: the decoder's graph gives the logits)

The rules of the windows, beam search, word alignment, retries and logits are `core/module/audio/stt_longform`; a
branch adds its tensors: the window and the ids placed on their card, the decoder's cache (with per-beam KV branching
and cloning), the logits and alignment scores read back and the draw."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.flow.shared_steps import effective_sampling, maybe_log_topk, stage_execution
from neurobrix.core.runtime.lm_facts import head_component, lm_component

log = logging.getLogger(__name__)


def encoder_component(stages: Sequence[Dict[str, Any]]) -> str:
    """The flow's encoder: its one stage declared `forward`."""
    found = [stage["component"] for stage in stages if stage_execution(stage) == "forward"]
    if len(found) != 1:
        raise RuntimeError(f"ZERO FALLBACK: encoder_decoder flow requires one 'forward' stage, its encoder; it declares {found}.")
    return found[0]


def _decoder_declares_alignment_scores(ctx: Any, decoder: str) -> bool:
    """Whether the decoder graph declares `alignment_scores` as a named output (Amendment 50)."""
    executor = ctx.executors.get(decoder) if hasattr(ctx, "executors") else None
    dag = getattr(executor, "dag", None) or getattr(executor, "_dag", None)
    if not isinstance(dag, dict):
        return False
    tensors = dag.get("tensors") or {}
    for tid in dag.get("output_tensor_ids") or ():
        meta = tensors.get(tid) or {}
        if meta.get("output_name") == "alignment_scores" or tid == "alignment_scores":
            return True
    return False


class WindowedTranscription:
    """The flow, and the `stt_longform.Decoder` its rules drive. A branch gives `_place_window`, `_place_ids`,
    `_open_cache`, `_steps`, `_head`, `_row`, `_rows`, `_to_numpy_f32`, `draw`, `_release`, `_get_component_output`,
    and `_get_named_output`."""

    SIDE: str                       # the branch's name in a diagnostic record

    def execute(self) -> Dict[str, Any]:
        from neurobrix.core.flow.audio_utils import get_component_input_shape, model_config_path
        from neurobrix.core.module.audio import mel_dsp
        from neurobrix.core.module.audio.stt_longform import rules_of, transcribe_detailed
        from neurobrix.core.module.sampling_contract import FLOW_SAMPLING, enforce_sampling_support
        ctx, resolved = self.ctx, self.ctx.variable_resolver.resolved
        audio = read_fact(ctx.pkg.topology["flow"], "audio", where="topology.json flow", kind=dict)
        self._encoder = encoder_component(read_fact(audio, "stages", where="topology.json flow.audio", kind=list))
        self._decoder = lm_component(ctx.pkg.topology)
        self._features = read_fact(read_fact(audio, "input", where="topology.json flow.audio", kind=dict), "variable",
                                   where="topology.json flow.audio.input", kind=str)
        head = head_component(ctx.pkg.topology)
        tokenizer = ctx.modules.get("tokenizer")
        sampling, explicit = effective_sampling(ctx, ctx.pkg.defaults)
        enforce_sampling_support(f"encoder_decoder ({self.SIDE})", FLOW_SAMPLING["encoder_decoder"], sampling, explicit=explicit)
        self._rules = rules_of(ctx.pkg.defaults, resolved, tokenizer)
        if self._rules.word_timestamps and not _decoder_declares_alignment_scores(ctx, self._decoder):
            raise ContractRefusal(
                f"ZERO FALLBACK (red line 23): {self._decoder!r} graph declares no 'alignment_scores' output; "
                f"rebuild the container with Amendment 50 to enable word timestamps."
            )
        path = resolved.get("global.audio_path")
        if path is None:
            raise RuntimeError("ZERO FALLBACK: a speech-to-text model requires global.audio_path (--audio <path>).")
        front = mel_dsp.audio_front_end(model_config_path(ctx.nbx_path_str))
        if front["type"] != "whisper_mel":
            raise RuntimeError(f"ZERO FALLBACK: the encoder_decoder flow hears a log-mel of whole windows; this "
                               f"container's front end is {front['type']!r}.")
        self._frozen = get_component_input_shape(ctx, self._encoder)
        sound = mel_dsp.whisper_sound(str(path), front)
        log.debug(f"   [Audio] {path}: {sound['content']} mel frames, windows of {sound['frames']}")
        self._logits_of = self._head(head)
        result = transcribe_detailed(
            self, sound, self._rules, tokenizer, prompt=resolved.get("global.prompt"),
            log=lambda line: log.debug(f"   [{self._decoder}] {line}"),
        )
        if not ctx.persistent_mode:
            for component in filter(None, (self._encoder, self._decoder, head)):
                self._unload_component_weights(component)
            self._release()
        resolved["global.generated_token_ids"] = result["tokens"]
        resolved["global.transcription"] = result["text"]
        resolved["global.segments"] = result["segments"]
        resolved["global.words"] = result["words"]
        resolved["global.language_detected"] = result["language"]
        resolved["global.duration"] = result["duration"]
        log.debug(f"   [Output] Transcription: {result['text'][:100]}{'...' if len(result['text']) > 100 else ''}")
        return ctx.variable_resolver.resolve_all()

    # ---- the decoder the rules drive ----

    def encode(self, mel: np.ndarray) -> int:
        from neurobrix.core.module.audio.mel_dsp import frozen_dim_padding
        started, window = time.perf_counter(), mel[None]
        pads = frozen_dim_padding(window.shape, self._frozen, "whisper_mel")
        if pads:
            window = np.pad(window, [(0, p) for p in pads])
        self._bind(self._features, self._place_window(np.ascontiguousarray(window, dtype=np.float32)))
        self._run(self._encoder)
        log.debug(f"   [{self._encoder}] Done in {(time.perf_counter() - started) * 1000:.0f}ms")
        output = self._output(self._encoder)
        self.ctx.variable_resolver.resolved[f"{self._encoder}.output_0"] = output      # what the cross-attentions read
        return int(output.shape[1])

    def begin(self, n_beams: int = 1) -> None:
        self._ensure_weights_loaded(self._decoder)
        self._wrapper = self._open_cache(self._decoder, self._rules.cache_positions)
        if self._wrapper is None:
            self._beam_steps = [self._steps(None) for _ in range(n_beams)]
        else:
            branch0 = self._wrapper.branch_state() if hasattr(self._wrapper, "branch_state") else None
            self._beam_steps = [self._steps(self._wrapper, branch0)] + [None] * (n_beams - 1)
        self._cached = self._beam_steps[0]

    def rearrange_kv_cache(self, source_indices: Sequence[int]) -> None:
        """Reorder or clone per-beam KV caches according to `source_indices` (beam search)."""
        if self._wrapper is None:
            self._beam_steps = [self._steps(None) for _ in source_indices]
            self._cached = self._beam_steps[0] if self._beam_steps else None
            return
        if (
            len(source_indices) == len(self._beam_steps)
            and all(self._beam_steps[i] is not None for i in range(len(self._beam_steps)))
            and list(source_indices) == list(range(len(source_indices)))
        ):
            return
        old = self._beam_steps
        new_steps: List[Any] = []
        used: set = set()
        for src_idx in source_indices:
            src_step = old[src_idx]
            if src_idx not in used:
                used.add(src_idx)
                new_steps.append(src_step)
            else:
                cloned_branch = self._wrapper.clone_branch(src_step.branch)
                step_copy = self._steps(self._wrapper, cloned_branch)
                step_copy.runs = src_step.runs
                new_steps.append(step_copy)
        self._beam_steps = new_steps
        self._cached = self._beam_steps[0] if self._beam_steps else None

    def logits(self, ids: Sequence[int], at: Sequence[int], beam: int = 0) -> np.ndarray:
        step = self._beam_steps[beam]
        read: Dict[int, np.ndarray] = {}
        for _, past in step.passes(len(ids)):       # one pass, or the chunks of a prompt past the cache's share of the card
            fed: List[int] = step.feed(list(ids), list(ids[-1:]), axis=0)
            self._bind("global.input_ids", self._place_ids(np.array([fed], dtype=np.int64)))
            with step:
                self._run(self._decoder)
            hidden = self._output(self._decoder)
            first = past - int(hidden.shape[1])
            read.update({i: self._row(self._logits_of(hidden[:, i - first:i - first + 1, :])) for i in at if first <= i < past})
        rows = [read[i] for i in at]
        maybe_log_topk(rows[-1], len(ids), self.SIDE, "raw")
        return np.stack(rows)

    def align(self, ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Uncached single-pass reread of `ids` returning `(logits[T, V], alignment_scores[H, T, S])` (Amendment 50)."""
        self._ensure_weights_loaded(self._decoder)
        wrapper = getattr(self, "_wrapper", None)
        if wrapper is not None:
            (wrapper.reset_for_new_sequence if hasattr(wrapper, "reset_for_new_sequence") else wrapper.reset)()
        self._bind("global.input_ids", self._place_ids(np.array([list(ids)], dtype=np.int64)))
        self._run(self._decoder)
        hidden = self._output(self._decoder)
        raw_scores = self._get_named_output(self._decoder, "alignment_scores")
        if raw_scores is None:
            raise ContractRefusal(
                f"ZERO FALLBACK (red line 23): {self._decoder!r} produced no 'alignment_scores' output; "
                f"rebuild the container with Amendment 50 to enable word timestamps."
            )
        all_logits = self._rows(self._logits_of(hidden))
        scores_np = self._to_numpy_f32(raw_scores)
        if scores_np.ndim == 4:
            scores_np = scores_np[0]
        if wrapper is not None:
            (wrapper.reset_for_new_sequence if hasattr(wrapper, "reset_for_new_sequence") else wrapper.reset)()
        return all_logits, scores_np

    # ---- the executor's plumbing ----

    def _bind(self, variable: str, value: Any) -> None:
        resolved = self.ctx.variable_resolver.resolved
        resolved[variable] = resolved[variable.split(".")[-1]] = value

    def _run(self, component: str) -> None:
        self._ensure_weights_loaded(component)
        self._execute_component(component, "forward", None)

    def _output(self, component: str) -> Any:
        output = self._get_component_output(component)
        if output is None:
            raise RuntimeError(f"ZERO FALLBACK: '{component}' produced no output.")
        return output

    def _get_named_output(self, component: str, name: str) -> Optional[Any]:
        return self.ctx.variable_resolver.resolved.get(f"{component}.{name}")
