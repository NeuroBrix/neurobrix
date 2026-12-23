"""What the runtime asks about one component of a container beside its graph, for both branches: the VAE scale a computed
constant is written at, and the latent a VAE decodes, brought into the space its decoder reads."""
from __future__ import annotations

from typing import Any, Dict

from neurobrix.core.config.container_contract import ContractRefusal


class ComponentHandler:
    """The hooks of the component `component` of the container unpacked at `cache_path`."""

    def __init__(self, cache_path: str, component: str):
        self.cache_path = cache_path
        self.component = component

    def transform_inputs(self, inputs: Dict[str, Any], phase: str) -> Dict[str, Any]:
        """The inputs of the component's run. After the loop, the latent a VAE decodes is divided by its scale and
        shifted (`latent_statistics.decoded_latents`); the statistics of its channels are the flow's step."""
        from neurobrix.core.runtime.resolution.latent_statistics import decoded_latents, is_vae, latent_scale
        from neurobrix.core.runtime.tensor_compat import is_tensor
        if phase != "post_loop" or not is_vae(self.cache_path, self.component):
            return inputs
        scale = latent_scale(self.cache_path, self.component)
        latents = [name for name, value in inputs.items() if is_tensor(value) and value.dim() in (4, 5)]
        if len(latents) != 1:
            raise RuntimeError(f"ZERO FALLBACK: {self.component!r} decodes one latent and is handed {latents or 'none'} "
                               f"among {sorted(inputs)}.")
        return {**inputs, latents[0]: decoded_latents(inputs[latents[0]], scale)}

    def get_latent_scale(self) -> int:
        """The VAE's spatial compression: the VAE components' declared `config.vae_scale_factor` (contract 2.2,
        `resolution.container_size`), refused by name when the container states none."""
        from neurobrix.core.runtime.resolution.container_size import vae_scale_factor
        scale = vae_scale_factor(self.cache_path)
        if scale is None:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): component {self.component} needs the VAE scale and no "
                                  f"VAE component of {self.cache_path} declares config.vae_scale_factor.")
        return scale
