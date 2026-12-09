"""A common module that only the PyTorch branch uses serves the PyTorch branch alone, and the Triton branch holds no
torch copy of it.

The common speech, speech-CFM, audio-frontend and image-to-video conditioning modules forwarded each missing name to
the branch the process runs. Only PyTorch-branch code imports them, and the Triton branch has its own torch-free
versions (`neurobrix.triton.flow.speech`, `.speech_cfm`, `neurobrix.triton.audio_frontend`,
`neurobrix.triton.i2v_conditioning`), so their torch copies under `triton/core/` were dead code. A Triton run that
read one of those names would still have loaded torch. The tensor validator's copy was imported by nothing.

The five language-model flows (autoregressive, encoder-decoder, audio LLM, dual AR, TTS LLM) are the same case: the
PyTorch branch's flow registry alone loads their common modules, and the Triton executor's only route to their torch
copies was a PyTorch-mode fallback it can never take, since it refuses every PyTorch mode when it is built.

The KV-cache factory builds the PyTorch branch's cache wrapper; only the PyTorch flows open a cache through it (the
Triton branch opens its own in `neurobrix.triton.flow.decoder_cache`).

The token samplers are the same case: the Triton branch draws with its own `neurobrix.triton.samplers`, so the
common sampler names (and the autoregressive package that re-exports them) serve the PyTorch branch alone.

What this test does if the code is wrong: a torch copy back under `triton/core/`, a forwarder that follows the
running branch again, or a PyTorch fallback back in the Triton executor, is named, red."""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"

PYTORCH_ONLY = ["core/audio_frontend.py",
                "core/runtime/resolution/i2v_conditioning.py", "core/flow/audio_llm.py", "core/flow/autoregressive.py",
                "core/flow/dual_ar.py", "core/flow/encoder_decoder.py", "core/flow/tts_llm.py",
                "core/module/cache/factory.py", "core/module/autoregressive/samplers.py"]
NO_TRITON_COPY = PYTORCH_ONLY + ["core/flow/speech.py", "core/flow/speech_cfm.py",
                                 "core/validators/tensor_validator.py", "core/validators/__init__.py",
                                 "core/flow/decode_topk.py", "core/flow/table_gather.py",
                                 "core/module/cache/__init__.py", "core/module/autoregressive/__init__.py"]


@pytest.mark.parametrize("rel", NO_TRITON_COPY)
def test_the_triton_branch_holds_no_torch_copy(rel):
    assert not (SRC / "triton" / rel).exists(), f"triton/{rel} is a torch copy no Triton code reaches"


@pytest.mark.parametrize("rel", PYTORCH_ONLY)
def test_the_common_module_forwards_to_the_pytorch_branch_alone(rel):
    tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
    calls = [n.value for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "__getattr__" for t in n.targets)]
    assert len(calls) == 1 and isinstance(calls[0], ast.Call), f"{rel}: no module __getattr__ forward"
    sides = [k.value.value for k in calls[0].keywords if k.arg == "fixed_side"]
    assert sides == ["pytorch"], f"{rel}: its forward follows the running branch ({ast.unparse(calls[0])})"


def test_the_triton_executor_builds_triton_handlers_alone():
    """It refuses every PyTorch mode at construction, so it holds no PyTorch fallback and imports no torch."""
    text = (SRC / "triton" / "core" / "runtime" / "executor.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in imported if m == "torch" or m.startswith(("torch.", "neurobrix.pytorch"))}
    assert not {m for m in imported if m.startswith("neurobrix.triton.core.flow.")}
    assert 'mode in ("triton", "triton_sequential")' not in text and 'mode not in ("triton", "triton_sequential")' not in text


def test_the_autoregressive_package_has_no_branch_forward():
    import neurobrix.core.module.autoregressive as ar

    tree = ast.parse((SRC / "core" / "module" / "autoregressive" / "__init__.py").read_text(encoding="utf-8"))
    bound_getattr = [
        n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name == "__getattr__")
        or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__getattr__" for t in n.targets))
    ]
    assert bound_getattr == [], "core/module/autoregressive/__init__.py must not bind __getattr__"
    assert ar.__all__ == ["SamplerConfig"]
    from neurobrix.core.module.autoregressive import SamplerConfig  # noqa: F401
