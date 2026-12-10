"""PyTorch-branch `FusionEngine` consumer (zero nbxtensor, zero triton)."""
from neurobrix.pytorch.fusion.engine import PyTorchFusionEngine, resolve_epilogue_fn

__all__ = ["PyTorchFusionEngine", "resolve_epilogue_fn"]
