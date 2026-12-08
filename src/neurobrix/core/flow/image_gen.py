"""Generative-image leg (P-OMNI-GEN model 2/3) — compiled engine.

Runs INSTEAD of the vlm text decode when the request asks --mode image
and the container declares topology.flow.image_gen (the registry-
emitted contract: condition layout, guidance, scheduler). The leg
mirrors the vendor pipeline op-for-op:

  prompt ids (chat template) + per-scale appended gen spans
  [start, patch x s^2, end] (scales from the contract; gen_mask marks
  patch positions)
    -> words embeds + QUERY-TOKEN CONSTANTS spliced at the gen
       positions (runtime/image_gen_constants.safetensors — static
       learned tensors, an .nbx constant per the conds.pt precedent)
    -> LM ENCODER pass (no AR decode; M-RoPE positions; principal
       hidden out)
    -> LAST scale's gen hiddens -> condition_connector component
       (proj_in -> non-causal qwen2 -> proj_out -> normalize, all
       in-graph) -> prompt_embeds
    -> FlowMatchEuler loop (OUR scheduler factory; shift/steps from
       the contract) with 2-chunk CFG through OUR CFG engine
       (negative = zero embeds, vendor contract) over the
       image_denoiser component (ToClipMLP + pooled IN-GRAPH)
    -> image_vae decode leg -> resolved["global.output_image"]
       (the CLI writes the PNG; the flow never writes files)

Every quantity is read from topology.flow.image_gen / pkg.defaults —
no model names, no literals (ZERO FALLBACK on missing contract keys).
The RNG is the generation.seed chain (CLI global.seed override >
defaults.seed > raise), driving latent init deterministically.
"""

import functools

from neurobrix.core.flow.shared_steps import require_contract
import logging
log = logging.getLogger(__name__)


require = functools.partial(require_contract, "image_gen")   # this leg's contract block


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.flow.image_gen; the Triton image leg is neurobrix.triton.flow.image_gen), read through the
# branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
