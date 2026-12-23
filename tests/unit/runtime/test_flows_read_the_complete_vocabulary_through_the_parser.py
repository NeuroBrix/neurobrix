"""The flows that read weights by name outside the graph read them through the parser (rule 8).

The complete vocabulary (2026-10-04) renames the speech vocoder's `input_embedding` to `token_embed`. The TTS flows (both
modes) found the vocoder's token table by `"embedding" in weight_name`: on a renamed container they find no vocab size
and let the special tokens through to the vocoder. They now name the vendor's structure once and take its key from the
parser.
"""
from __future__ import annotations

from neurobrix.pytorch.neurotax import normalize_tensor_name_strict


def test_the_vocoder_token_table_is_found_by_its_canonical_token():
    import neurobrix.pytorch.core.flow.tts_llm as core_tts
    import neurobrix.triton.flow.tts_llm as triton_tts
    for mod in (core_tts, triton_tts):
        # chatterbox s3gen: partial `flow.input_embedding.weight` -> `acoustic.token_embed.weight`
        new = normalize_tensor_name_strict("flow.input_embedding.weight")
        assert new == "acoustic.token_embed.weight"
        assert mod._TOKEN_EMBED in new.split(".")
        # the speaker projection beside it carries `embed` in no token of its own
        assert mod._TOKEN_EMBED not in normalize_tensor_name_strict("flow.spk_embed_affine_layer.weight").split(".")
