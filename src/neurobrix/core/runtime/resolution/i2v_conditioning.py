"""I2V latent channel-concat conditioning (data-driven, R23-gated).

Some image-to-video denoisers condition by channel-concatenating a per-step-
invariant signal onto the noise latents BEFORE the transformer: the denoiser's
`in_channels` exceeds the latent channel count. The signal is built once from
the VAE-encoded first frame plus a deterministic frame mask.

Wan-I2V is the motivating case: hidden_states = cat([noise(16), mask(4),
vae_encoded_image(16)]) = 36ch. Unlike CogVideoX — whose transformer.forward
concatenates a separate `image_latents` input internally, so the runtime only
feeds it via a connection — the Wan transformer takes the pre-concatenated
tensor, so the runtime builds the condition channels here. Allegro-TI2V
(`layout: state_video_mask`) is the third style: hidden_states =
cat([latents(4), masked_video(4), folded_pixel_mask(4)]) = 12ch, with the
pixel-space frame mask temporally folded into vae_temporal_ratio channels.

Driven entirely by the `i2v_latent_conditioning` registry flag on the denoiser
component. Returns None / no-ops for every model without the flag (R23 inert).

The built 20ch condition is stored in `variable_resolver` under
`global.i2v_condition` so both the flow (non-CFG path) and the CFG engine
(batched / sequential) can channel-concat it onto the (possibly batched) state.
"""

from neurobrix.core.runtime.resolution.i2v_spec import condition_channel_dim as condition_channel_dim, conditioning_spec as conditioning_spec
import logging
log = logging.getLogger(__name__)

CONDITION_VAR = "global.i2v_condition"


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.runtime.resolution.i2v_conditioning; the Triton branch's own is neurobrix.triton.i2v_conditioning),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
