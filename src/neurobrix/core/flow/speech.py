"""Generative-speech leg (P-OMNI-GEN §1) - compiled engine.

Runs AFTER the vlm text loop when the request asks --mode audio and the
container declares topology.flow.speech (the registry-emitted contract:
R15 hidden tap, codec ids, sampling contracts, vocoder windowing). The
leg mirrors the vendor pipeline op-for-op:

  thinker per-position hiddens (embeds + tap layer, both available from
  the LAST full re-forward - causal attention makes earlier positions
  invariant to appended tokens)
    -> chatml segmentation by im_start (system skipped, user parts mix
       text_projection(word embeds) with hidden_projection(tap hiddens)
       at multimodal positions, assistant part built from tts specials
       + codec specials with the speaker id)
    -> talker outer codec AR (full re-forward tier, dual_ar precedent):
       codec_head logits -> seeded draw (talker_sampling contract)
    -> per frame, the MTP code_predictor inner AR: prefill
       [past_hidden, last_id_embed] -> head[0]; step g embeds via
       codec_embedding[g-1] -> head[g] (15 residual codes, predictor
       sampling contract)
    -> next talker embed = sum of the 16 group embeds
       (+ trailing_text_hidden[step] | tts_pad_embed)
    -> code2wav chunked decode (chunk/left_context from the contract,
       trim left_context * total_upsample per chunk)
    -> resolved["global.output_audio"]  (the CLI writes the WAV; the
       flow never writes files)

Sampling runs on the PyTorch seeded CPU fp64 draw frontier
(pytorch/seeded_draw.py) - mirror of the Triton seeded_draw frontier (R30/R34).

Every quantity is read from topology.flow.speech / pkg.defaults - no
model names, no literals (ZERO FALLBACK on missing contract keys).
"""

import functools
from typing import Any, Dict

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.dtype import calibration
from neurobrix.core.flow.base import FlowLeg
from neurobrix.core.flow.shared_steps import require_contract
import logging
log = logging.getLogger(__name__)


require = functools.partial(require_contract, "speech")   # this leg's contract block


def codec_suppressed_ids(sp: dict, codec_eos: int) -> np.ndarray:
    """Return sorted 1-D int64 codec ids suppressed at talker c0 draws: [start, end) minus codec_eos."""
    bounds = read_fact(sp, "codec_suppress_range", where="topology.json flow.speech", kind=list)
    if (
        len(bounds) != 2
        or any(not isinstance(b, int) or isinstance(b, bool) for b in bounds)
        or not (0 <= bounds[0] <= bounds[1])
    ):
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): topology.json flow.speech.codec_suppress_range = {bounds!r}; "
            f"expected [start, end) with two ints satisfying 0 <= start <= end."
        )
    eos = int(codec_eos)
    return np.array([i for i in range(bounds[0], bounds[1]) if i != eos], dtype=np.int64)


def suppress_codec_logits(z: np.ndarray, suppressed: np.ndarray) -> np.ndarray:
    """Mask suppressed talker c0 logits to -inf without hiding NaN/+inf or truncating out-of-range bounds."""
    if suppressed.size == 0:
        return z
    hi = int(suppressed[-1])
    if hi >= z.shape[0]:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): topology.json flow.speech.codec_suppress_range "
            f"reaches index {hi} outside codec_head vocab size {z.shape[0]}."
        )
    if np.isnan(z).any() or np.isposinf(z).any():
        return z
    out = z.copy()
    out[suppressed] = -np.inf
    return out


def mm_token_ids(defaults: dict) -> set:
    """Multimodal placeholder token ids declared in `defaults.lm_config` via `read_fact`."""
    lm_cfg = (
        read_fact(defaults, "lm_config", where="runtime/defaults.json", kind=dict)
        if "lm_config" in defaults else {}
    )
    return {
        tok for k in ("audio_token_id", "image_token_id", "video_token_id")
        if k in lm_cfg
        for tok in (read_fact(lm_cfg, k, where="runtime/defaults.json lm_config", kind=int, nullable=True),)
        if tok is not None
    }


class MeasuredSpeechLeg(FlowLeg):
    """The runs of a speech leg, both branches: the leg re-forwards its whole context at every step, without a KV cache,
    so no session tells the engine that it decodes. `_run_step` does, and it takes the contract a component's
    calibration ends on as soon as it ends, instead of at the next request."""

    def __init__(self, engine):
        super().__init__(engine)
        self._contract_reloaded: set = set()         # once per component and leg: an unwritten record is not asked again
        self._moe_norm: Dict[str, bool] = {}         # component -> its declared `norm_topk_prob`
        self._moe_declared_on: Dict[str, Any] = {}   # component -> the executor that took the declaration

    def _run_step(self, comp: str, step: int = 0, **inputs):
        """One run of `comp`, `step` its rank in its autoregressive loop (0: the prefill, or a component outside the
        loop). From the second step on the request decodes, and the executor's run is marked as a decode step while the
        component is measured, for that run alone: unmeasured, a sequence without a KV cache has another length at each
        step, and a decode step would be captured as a graph per length."""
        container = getattr(self.ctx.pkg, "cache_path", None)
        # The weights first: loading them is what enrols the component's census.
        executor = self._loaded(comp)
        self._declare_moe(comp)
        measured = calibration.current_census(comp, container) is not None
        if step >= 1:
            calibration.request_decodes(container)
        marked = step >= 1 and measured and executor is not None
        if marked:
            executor.decode_step = True
        try:
            out = self._run(comp, **inputs)
        finally:
            if marked:
                executor.decode_step = False
        if measured and calibration.current_census(comp, container) is None and comp not in self._contract_reloaded:
            self._contract_reloaded.add(comp)
            self._reload_component_contract(comp)
        return out

    def _reload_component_contract(self, comp: str) -> None:
        """`comp` reloaded from its source graph under the contract its calibration has just written."""
        self._moe_declared_on.pop(comp, None)
        if callable(self.ctx.reload_component_contract):
            self.ctx.reload_component_contract(comp)
        else:
            self.ctx.executors[comp].reload_from_source_graph()

    def declare_moe(self, comp: str, norm_topk_prob: bool) -> None:
        """The routing the container declares for `comp`, given to its executor now and to any that replaces it (a
        contract reloaded or a plan made again mid-leg rebuilds executors)."""
        self._moe_norm[comp] = bool(norm_topk_prob)
        self._declare_moe(comp)

    def _declare_moe(self, comp: str) -> None:
        executor = self.ctx.executors.get(comp)
        if comp not in self._moe_norm or executor is None or self._moe_declared_on.get(comp) is executor:
            return
        if hasattr(executor, "set_moe_config"):
            executor.set_moe_config(norm_topk_prob=self._moe_norm[comp])
        self._moe_declared_on[comp] = executor
