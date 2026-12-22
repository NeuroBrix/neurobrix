"""Audio tokens are decoded only by the codec built into the container, on both branches: no copy of a vendor's decode
is in the engine. The refusal of a container without its codec is held by
`test_the_audio_tokens_are_read_as_their_creator_reads_them`."""
from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


def test_no_branch_holds_a_vendor_snac_decode():
    for side in ("pytorch", "triton"):
        for rel in ("core/module/audio/output_processor.py", "core/flow/audio_utils.py", "core/flow/audio.py"):
            path = SRC / side / rel
            if path.exists():
                text = path.read_text(encoding="utf-8")
                assert "decode_snac_tokens" not in text and "import snac" not in text, f"{side}/{rel}"
