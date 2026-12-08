"""Generative-speech leg (P-OMNI-GEN §1) — compiled engine.

Runs AFTER the vlm text loop when the request asks --mode audio and the
container declares topology.flow.speech (the registry-emitted contract:
R15 hidden tap, codec ids, sampling contracts, vocoder windowing). The
leg mirrors the vendor pipeline op-for-op:

  thinker per-position hiddens (embeds + tap layer, both available from
  the LAST full re-forward — causal attention makes earlier positions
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
(pytorch/seeded_draw.py) — mirror of the Triton seeded_draw frontier (R30/R34).

Every quantity is read from topology.flow.speech / pkg.defaults — no
model names, no literals (ZERO FALLBACK on missing contract keys).
"""

import functools

from neurobrix.core.flow.shared_steps import require_contract
import logging
log = logging.getLogger(__name__)


require = functools.partial(require_contract, "speech")   # this leg's contract block


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.flow.speech; the Triton branch's own is neurobrix.triton.flow.speech),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
