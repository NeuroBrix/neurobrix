"""SNAC audio tokens are decoded only by the codec built into the container (`codec.decoder`), on both branches.

SNAC is a neural network: the engine never loads a vendor package to run it. A container that declares SNAC audio
tokens (`audio_output_type: snac_tokens`) but carries no `codec.decoder` component is refused by name with its
remedy, on the PyTorch branch exactly as on the Triton branch. The token-to-codebook split stays engine computation
(`core.flow.audio_utils.redistribute_snac_codes`)."""
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


def _ctx(executors):
    defaults = {"audio_output_type": "snac_tokens", "audio_token_start": 128266, "vocab_size": 156940}
    resolved = {"global.generated_token_ids": list(range(128266, 128266 + 14))}
    return SimpleNamespace(pkg=SimpleNamespace(defaults=defaults), variable_resolver=SimpleNamespace(resolved=resolved),
                           executors=executors, primary_device="cpu", mode="compiled")


def test_a_snac_container_without_its_codec_is_refused_by_name_on_the_pytorch_branch():
    pytest.importorskip("torch", reason="the PyTorch branch's flow module imports torch")
    from neurobrix.pytorch.core.flow.audio_utils import postprocess_audio_output
    with pytest.raises(RuntimeError, match=r"carries no `codec.decoder` component.*Remedy"):
        postprocess_audio_output(_ctx({}))


def test_a_snac_container_with_its_codec_leaves_the_decode_to_the_codec_stage():
    pytest.importorskip("torch", reason="the PyTorch branch's flow module imports torch")
    from neurobrix.pytorch.core.flow.audio_utils import postprocess_audio_output
    ctx = _ctx({"codec.decoder": object()})
    postprocess_audio_output(ctx)
    assert "global.output_audio" not in ctx.variable_resolver.resolved


def test_no_branch_holds_a_vendor_snac_decode():
    for side in ("pytorch", "triton"):
        for rel in ("core/module/audio/output_processor.py", "core/flow/audio_utils.py", "core/flow/audio.py"):
            path = SRC / side / rel
            if path.exists():
                text = path.read_text(encoding="utf-8")
                assert "decode_snac_tokens" not in text and "import snac" not in text, f"{side}/{rel}"
