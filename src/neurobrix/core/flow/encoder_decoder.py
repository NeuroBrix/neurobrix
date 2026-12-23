"""The encoder-decoder flow both branches run: a recording transcribed window by window.

topology.flow.audio:
    stages:
      - component: model.encoder
        execution: forward
      - component: model.decoder
        execution: autoregressive
topology.flow.generation:
    lm_component, head_component (null: the decoder's graph gives the logits)

The rules of the windows, the retries and the logits are `core/module/audio/stt_longform`; a branch adds its tensors:
the window and the ids placed on their card, the decoder's cache, the logits read back and the draw."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Sequence

import numpy as np

from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.flow.shared_steps import effective_sampling, maybe_log_topk
from neurobrix.core.runtime.lm_facts import head_component, lm_component

log = logging.getLogger(__name__)


def encoder_component(stages: Sequence[Dict[str, Any]]) -> str:
    """The flow's encoder: its one stage declared `forward`."""
    found = [stage["component"] for i, stage in enumerate(stages)
             if read_fact(stage, "execution", where=f"topology.json flow.audio.stages[{i}]", kind=str) == "forward"]
    if len(found) != 1:
        raise RuntimeError(f"ZERO FALLBACK: encoder_decoder flow requires one 'forward' stage, its encoder; it declares {found}.")
    return found[0]


class WindowedTranscription:
    """The flow, and the `stt_longform.Decoder` its rules drive. A branch gives `_place_window`, `_place_ids`,
    `_open_cache`, `_steps`, `_head`, `_row`, `draw`, `_release` and `_get_component_output`."""

    SIDE: str                       # the branch's name in a diagnostic record

    def execute(self) -> Dict[str, Any]:
        from neurobrix.core.flow.audio_utils import get_component_input_shape, model_config_path
        from neurobrix.core.module.audio import mel_dsp
        from neurobrix.core.module.audio.stt_longform import rules_of, transcribe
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
        tokens, text = transcribe(self, sound, self._rules, tokenizer, prompt=resolved.get("global.prompt"),
                                  log=lambda line: log.debug(f"   [{self._decoder}] {line}"))
        if not ctx.persistent_mode:
            for component in filter(None, (self._encoder, self._decoder, head)):
                self._unload_component_weights(component)
            self._release()
        resolved["global.generated_token_ids"], resolved["global.transcription"] = tokens, text
        log.debug(f"   [Output] Transcription: {text[:100]}{'...' if len(text) > 100 else ''}")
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

    def open(self) -> None:
        self._ensure_weights_loaded(self._decoder)
        self._cached = self._steps(self._open_cache(self._decoder, self._rules.cache_positions))

    def logits(self, ids: Sequence[int], at: Sequence[int]) -> np.ndarray:
        fed: List[int] = self._cached.feed(list(ids), list(ids[-1:]))
        self._bind("global.input_ids", self._place_ids(np.array([fed], dtype=np.int64)))
        self._cached.before_run()
        self._run(self._decoder)
        self._cached.after_run()
        hidden = self._output(self._decoder)
        first = len(ids) - int(hidden.shape[1])
        rows = [self._row(self._logits_of(hidden[:, i - first:i - first + 1, :])) for i in at]
        maybe_log_topk(rows[-1], len(ids), self.SIDE, "raw")
        return np.stack(rows)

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
