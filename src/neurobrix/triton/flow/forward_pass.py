"""Triton Forward Pass Flow Handler - zero torch dependency.

Ported from pytorch/core/flow/forward_pass.py. Executes components in order
from topology.flow.order. All tensor ops via Tensor + kernel wrappers.

No torch imports in this file.
"""

from typing import Any, Dict

from nbxtensor.memory import release_flow_memory
from neurobrix.core.flow.iterative_steps import IterativeSteps
from neurobrix.core.flow.shared_steps import ForwardPassSteps   # the step both branches share
from neurobrix.core.flow.base import ComponentFlowHandler   # the executor's four component callables, both branches


class TritonForwardPassHandler(ForwardPassSteps, ComponentFlowHandler):
    """
    Triton-mode forward pass flow handler.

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
        from neurobrix.core.module.vision.upscale_patches import resolve_tile_spec
        patches = resolve_tile_spec(self.ctx.pkg.cache_path, self.ctx.variable_resolver.resolved)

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

            # Unload weights (skip in serve mode)
            if not self.ctx.persistent_mode:
                self._unload_component_weights(comp_name)
                release_flow_memory(self.ctx.primary_device)

        return self.ctx.variable_resolver.resolve_all()

    # the patch runner's tensor conversions (core/flow/shared_steps.ForwardPassSteps)
    @staticmethod
    def _is_tensor(v) -> bool:
        import numpy as np
        from neurobrix.core.runtime.tensor_compat import is_nbx_tensor
        return is_nbx_tensor(v) or isinstance(v, np.ndarray)

    @staticmethod
    def _host(v):
        """A library tensor or an array as a float32 host array."""
        import numpy as np
        if isinstance(v, np.ndarray):
            return np.asarray(v, dtype=np.float32)
        from nbxtensor import DType
        return (v if v.nbx_dtype == DType.float32 else v.to(DType.float32)).numpy()

    @staticmethod
    def _like(arr, ref):
        """`arr` in the container, device and dtype of `ref`."""
        import numpy as np
        if isinstance(ref, np.ndarray):
            return arr.astype(ref.dtype)
        from nbxtensor import DType, Tensor
        t = Tensor.from_numpy(np.ascontiguousarray(arr, dtype=np.float32), dtype=DType.float32, device=ref.device)
        return t if ref.nbx_dtype == DType.float32 else t.to(ref.nbx_dtype)

    _preprocess_inputs = IterativeSteps._preprocess_inputs
