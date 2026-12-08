"""A common module that only the PyTorch branch uses serves the PyTorch branch alone, and the Triton branch holds no
torch copy of it.

The common speech, speech-CFM, audio-frontend and image-to-video conditioning modules forwarded each missing name to
the branch the process runs. Only PyTorch-branch code imports them, and the Triton branch has its own torch-free
versions (`neurobrix.triton.flow.speech`, `.speech_cfm`, `neurobrix.triton.audio_frontend`,
`neurobrix.triton.i2v_conditioning`), so their torch copies under `triton/core/` were dead code. A Triton run that
read one of those names would still have loaded torch. The tensor validator's copy was imported by nothing.

What this test does if the code is wrong: a torch copy back under `triton/core/`, or a forwarder that follows the
running branch again, is named, red."""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"

PYTORCH_ONLY = ["core/audio_frontend.py", "core/flow/speech.py", "core/flow/speech_cfm.py",
                "core/runtime/resolution/i2v_conditioning.py"]
NO_TRITON_COPY = PYTORCH_ONLY + ["core/validators/tensor_validator.py", "core/validators/__init__.py"]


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
