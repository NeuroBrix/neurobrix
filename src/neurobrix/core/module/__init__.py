# core/module/__init__.py
"""
NeuroBrix Module Package.

Provides execution strategy modules for different generation paradigms:
- scheduler: Diffusion denoising (iterative_process flow)
- autoregressive: Token-by-token generation (autoregressive flow)
- tokenizer: Text tokenization utilities

CRITICAL: Autoregressive is NOT a scheduler. They are fundamentally different:
- Scheduler: Drives iterative denoising (20-50 steps, noise -> image)
- Autoregressive: Token-by-token LLM generation (N tokens, prompt -> tokens)
"""

# PEP 562 lazy export (D-CORE-MODULE-INIT-TORCH, 2026-09-02): AutoregressiveFactory
# lives in the PyTorch branch (`neurobrix.pytorch.core.module.autoregressive.factory`),
# and every `from neurobrix.core.module.audio.<x> import …` executed by a TRITON flow
# runs this init first — the shared numpy DSP (`mel_dsp`, `stt_longform`) is torch-free.
# Resolving AutoregressiveFactory on first attribute access keeps plain submodule
# imports such as `core.module.audio` torch-free.
__all__ = [
    "AutoregressiveFactory",
]

_LAZY = {
    "AutoregressiveFactory": "neurobrix.pytorch.core.module.autoregressive.factory",
}


def __getattr__(name):
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value
