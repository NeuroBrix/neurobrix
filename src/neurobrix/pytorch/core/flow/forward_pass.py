"""
Forward Pass Flow Handler

ZERO SEMANTIC: Executes components in order from topology.flow.order.
ZERO HARDCODE: All configuration from NBX container.

Handles non-iterative models like encoders, decoders, multimodal models.
"""

from neurobrix.core.memory.manager import release_flow_memory
from typing import Any, Dict

from neurobrix.core.flow.iterative_steps import IterativeSteps
from neurobrix.core.flow.shared_steps import ForwardPassSteps   # the step both branches share
from neurobrix.core.flow.base import ComponentFlowHandler, register_flow


@register_flow("forward_pass")
class ForwardPassHandler(ForwardPassSteps, ComponentFlowHandler):
    """
    Flow handler for forward pass execution.

    Executes components in sequence from topology.flow.order.
    Handles preprocessing (tokenization) automatically if needed.

    ZERO SEMANTIC: No domain knowledge - just executes in order.
    ZERO HARDCODE: Component order from topology.
    """

    def execute(self) -> Dict[str, Any]:
        """
        Execute forward_pass flow for non-iterative models.

        1. Preprocess inputs (tokenization if needed)
        2. Execute components in order
        3. Skip components with unavailable inputs

        Returns:
            Dict of resolved variables/outputs
        """
        flow = self.ctx.pkg.topology.get("flow", {})
        component_order = flow.get("order", [])

        if not component_order:
            raise RuntimeError(
                "ZERO FALLBACK: forward_pass requires topology.flow.order.\n"
                "The order array must list components in execution sequence."
            )

        # Preprocess inputs (tokenization)
        self._preprocess_inputs()
        from neurobrix.core.module.vision.upscale_patches import patches_of
        patches = patches_of(self.ctx.pkg.cache_path)     # an upscaler's creator runs patches, never the whole image

        for comp_name in component_order:
            if comp_name not in self.ctx.executors:
                continue

            # Check if inputs are available
            try:
                self._resolve_component_inputs(comp_name)
            except RuntimeError:
                continue

            # Load weights
            self._ensure_weights_loaded(comp_name)

            try:
                if patches is not None:
                    self._run_over_patches(comp_name, patches)
                else:
                    self._execute_component(comp_name, "forward", None)
            except RuntimeError as e:
                if "not found in resolved" in str(e) or "not resolved" in str(e):
                    continue
                raise

            # Unload weights (skip in serve mode - keep resident for next request)
            if not self.ctx.persistent_mode:
                self._unload_component_weights(comp_name)
                release_flow_memory(self.ctx.primary_device)
        return self.ctx.variable_resolver.resolve_all()

    # the patch runner's tensor conversions (core/flow/shared_steps.ForwardPassSteps)
    @staticmethod
    def _is_tensor(v) -> bool:
        import numpy as np
        import torch
        return torch.is_tensor(v) or isinstance(v, np.ndarray)

    @staticmethod
    def _host(v):
        """A torch tensor or an array as a float32 host array."""
        import numpy as np
        return np.asarray(v, dtype=np.float32) if isinstance(v, np.ndarray) else v.detach().float().cpu().numpy()

    @staticmethod
    def _like(arr, ref):
        """`arr` in the container, device and dtype of `ref`."""
        import numpy as np
        import torch
        if isinstance(ref, np.ndarray):
            return arr.astype(ref.dtype)
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=ref.device, dtype=ref.dtype)

    # the prompt tokenized into input_ids / attention_mask: the iterative handlers' step, the same body
    _preprocess_inputs = IterativeSteps._preprocess_inputs
