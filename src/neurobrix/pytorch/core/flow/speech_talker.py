"""The speech leg of a model whose talker is conditioned on the whole question (`flow.speech.condition_type`
"prompt_embeds_plus_hidden"), compiled engine.

What the talker reads and what its tokens mean is `core/flow/spoken_prompt.py`'s, for both branches; its loop, the voice
and the way from sound codes to a wave are the CFM leg's. Here are the tensors between: the two rows embedded by one table
and added, the condition and the voice's print projected into their places, one wave per piece of the text, end to end."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
import torch

from neurobrix.core.flow.speech_cfm import log, require, speech_contract
from neurobrix.core.flow.speech_ref_dsp import COPIED
from neurobrix.core.flow.spoken_prompt import WHERE, Rows, TalkerText, print_dtype, talker_choices
from neurobrix.core.config.container_contract import read_count, read_fact
from neurobrix.core.runtime.run_seed import seed_of
from neurobrix.pytorch.core.flow.speech_cfm import SpeechCFMLeg
from neurobrix.pytorch.seeded_draw import SeededDrawStream


class TalkerLeg(SpeechCFMLeg):
    """Says `state["text"]`, conditioned on `state["condition"]` [1, N, width] (None: on nothing)."""

    def _embedded(self, table: str, ids, device) -> torch.Tensor:
        return self._run(table, input=torch.tensor([list(ids)], dtype=torch.long, device=device)).float().to(device)

    def _prefix(self, table: str, rows: Rows, condition: Optional[torch.Tensor], printed: torch.Tensor, device) -> torch.Tensor:
        """[1, S, H]: the two rows' embeddings added, the projected condition and print [1, 1, H] in their places."""
        summed = self._embedded(table, rows.sounds, device) + self._embedded(table, rows.words, device)
        heard = [] if condition is None else [condition]
        end = rows.condition + sum(int(part.shape[1]) for part in heard)
        return torch.cat([summed[:, :rows.condition], *heard, summed[:, end:rows.speaker], printed, summed[:, rows.speaker + 1:]], dim=1)

    def run(self, state: Dict[str, Any]) -> None:
        sp, device, t0 = speech_contract(self.ctx), state["device"], time.perf_counter()
        comps = require(sp, "components", "functional component slots")
        slots = {k: require(comps, k, "speech components") for k in (
            "backbone", "codec_head", "codec_embedding", "hidden_projection", "speaker_projection")}
        xvec, codes, pmel, name = self._voice(sp, device, state["text"])
        said = TalkerText(self.ctx, sp, state["text"], None if name == COPIED else name, codes.reshape(-1).tolist())
        # Its creator rounds the voice's print before projecting it. The sound engine hears a copied voice by that rounded
        # print and by no prompt, a declared voice by its own print and prompts.
        rounded = xvec.to(getattr(torch, print_dtype(sp))).float()
        voice = (rounded, codes[:, :0], pmel, name) if name == COPIED else (xvec, codes, pmel, name)
        printed = self._run(slots["speaker_projection"], input=rounded.reshape(1, -1, 1)).float().reshape(1, 1, -1).to(device)
        condition = state["condition"]
        if condition is not None:
            condition = self._run(slots["hidden_projection"], input=condition).float().to(device)
        heard = 0 if condition is None else int(condition.shape[1])
        table, end = slots["codec_embedding"], read_fact(sp, "codec_eos_token_id", where=WHERE, kind=int)
        beside, longest = self._embedded(table, [said.pad_id], device), read_count(sp, "max_new_token", WHERE)
        seed = seed_of(self.resolved)
        stream, waves = SeededDrawStream(seed), []
        for piece in said.pieces:
            prefix = self._prefix(table, said.rows(piece, heard), condition, printed, device)
            drawn = self._drawn_tokens(slots, prefix, lambda z, so_far: stream.draw(talker_choices(sp, z, len(so_far))),
                                       end, longest, device, beside)
            waves.append(self._wave(sp, said.codes_of(drawn), voice, seed, device, piece))
        self._bind_wave(sp, np.concatenate(waves), device)
        log.debug(f"   [speech_talker] {len(waves)} pieces, {sum(map(len, waves))} samples in {time.perf_counter() - t0:.1f}s")
