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


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.audio_frontend; the Triton branch's own is neurobrix.triton.audio_frontend),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, fixed_side="pytorch")
