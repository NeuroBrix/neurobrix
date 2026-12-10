"""Audio front-end of the compiled engine: text -> phoneme ids, and the voice style they speak in.

The R30 mirror of `triton/audio_frontend.py` (`preprocess_phonemizer_input_np`): one text-to-ids
function for both engines (`core.module.audio.g2p.phoneme_ids`, its language gate first), the
voicepack read from the container (`modules/voices/`). It lived in `core/flow/stages/kokoro.py`
beside the native Kokoro stage handlers; those had no caller (the Kokoro predictor and decoder run
their built graphs, execution=forward, in both engines), and the module was removed on
2026-10-04 (the maintainer's decision) — this function, the one part the audio flow reaches, moved
here.
"""

import logging
log = logging.getLogger(__name__)
