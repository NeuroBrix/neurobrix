"""The speech leg of a model whose talker is conditioned on the whole question (`flow.speech.condition_type`
"prompt_embeds_plus_hidden"), Triton engine (nbxtensor alone).

What the talker reads and what its tokens mean is `core/flow/spoken_prompt.py`'s, for both branches; its loop, the voice
and the way from sound codes to a wave are the CFM leg's. Here are the tensors between: the two rows embedded by one table
and added, the condition and the voice's print projected into their places, one wave per piece of the text, end to end."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import nbxtensor
import numpy as np
from nbxtensor import DType, Tensor
from nbxtensor.random import SeededDrawStream

from neurobrix.core.config.container_contract import read_count, read_fact
from neurobrix.core.flow.speech_cfm import require, speech_contract
from neurobrix.core.flow.speech_ref_dsp import COPIED
from neurobrix.core.flow.spoken_prompt import WHERE, Rows, TalkerText, print_dtype, talker_choices
from neurobrix.core.runtime.run_seed import seed_of
from neurobrix.triton.flow.speech_cfm import SpeechCFMLeg

_log = logging.getLogger(__name__)


class TalkerLeg(SpeechCFMLeg):
    """Says `state["text"]`, conditioned on `state["condition"]` [1, N, width] (None: on nothing)."""

    def _embedded(self, table: str, ids) -> Tensor:
        return self._run(table, input=Tensor.from_numpy(np.asarray([list(ids)], dtype=np.int64), device=self._dev)).to(DType.float32)

    def _prefix(self, table: str, rows: Rows, condition: Optional[Tensor], printed: Tensor) -> Tensor:
        """[1, S, H]: the two rows' embeddings added, the projected condition and print [1, 1, H] in their places."""
        summed = self._embedded(table, rows.sounds) + self._embedded(table, rows.words)
        heard = [] if condition is None else [condition]
        end = rows.condition + sum(int(part.shape[1]) for part in heard)
        return nbxtensor.cat([summed[:, :rows.condition].contiguous(), *heard, summed[:, end:rows.speaker].contiguous(), printed,
                              summed[:, rows.speaker + 1:].contiguous()], dim=1)

    def run(self, state: Dict[str, Any]) -> None:
        sp, t0 = speech_contract(self.ctx), time.perf_counter()
        self._dev = state["device"]
        comps = require(sp, "components", "functional component slots")
        slots = {k: require(comps, k, "speech components") for k in (
            "backbone", "codec_head", "codec_embedding", "hidden_projection", "speaker_projection")}
        xvec, codes, pmel, name = self._voice(sp, state["text"])
        said = TalkerText(self.ctx, sp, state["text"], None if name == COPIED else name, codes.reshape(-1).tolist())
        # Its creator rounds the voice's print before projecting it. The sound engine hears a copied voice by that rounded
        # print and by no prompt, a declared voice by its own print and prompts.
        rounded = xvec.to(getattr(DType, print_dtype(sp))).to(DType.float32)
        voice = (rounded, codes[:, :0], pmel, name) if name == COPIED else (xvec, codes, pmel, name)
        printed = self._run(slots["speaker_projection"], input=rounded.reshape((1, -1, 1))).to(DType.float32).reshape((1, 1, -1))
        condition = state["condition"]
        if condition is not None:
            condition = self._run(slots["hidden_projection"], input=condition).to(DType.float32)
        heard = 0 if condition is None else int(condition.shape[1])
        table, end = slots["codec_embedding"], read_fact(sp, "codec_eos_token_id", where=WHERE, kind=int)
        beside, longest = self._embedded(table, [said.pad_id]), read_count(sp, "max_new_token", WHERE)
        seed = seed_of(self.resolved)
        stream, waves = SeededDrawStream(seed), []
        for piece in said.pieces:
            prefix = self._prefix(table, said.rows(piece, heard), condition, printed)
            drawn = self._drawn_tokens(slots, prefix, lambda z, so_far: stream.draw(talker_choices(sp, z, len(so_far))),
                                       end, longest, beside)
            waves.append(self._wave(sp, said.codes_of(drawn), voice, seed, piece))
        self._bind_wave(sp, np.concatenate(waves))
        _log.debug(f"   [speech_talker:triton] {len(waves)} pieces, {sum(map(len, waves))} samples in {time.perf_counter() - t0:.1f}s")
