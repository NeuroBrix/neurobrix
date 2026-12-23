"""A prompt whose places hold more than a word (a voice, a sound) is read in the plan's chunks: each chunk is handed the
rows of its own positions, and the last is completed with its last row.

What would turn a cell red: a chunk handed the first rows of the prompt again, or a completion by another row."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.flow._component_dtypes import SIDES, Side

PAGE, CHUNK, ROWS = 4, 4, 10


def _session(side, handed):
    cache = SimpleNamespace(page_tokens=PAGE, host_spill=None, card_pages=0, spilled=0, truncate=lambda at: None)
    executor = SimpleNamespace(enable_hidden_states_capture=lambda: None)
    wrapper = SimpleNamespace(cache=cache, masks=(), set_decode_mode=lambda **k: None)
    if side == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession
        session = GraphLMSession.__new__(GraphLMSession)
        session._graph_device, session._reset_sequence_state = lambda: torch.device("cpu"), lambda: None
    else:
        from neurobrix.triton.session import TritonLMSession
        session = TritonLMSession.__new__(TritonLMSession)
        session.reset_for_new_sequence, session.device_idx = lambda: None, 0
    session.executor, session.kv_wrapper, session.uses_absolute_position = executor, wrapper, True
    session.uses_embeds, session.graph_inputs = True, ["inputs_embeds"]
    session._add_visual_stubs = lambda inputs: None
    session._run_prefill_chunk = lambda inputs, at, real: handed.append((at, real, inputs["inputs_embeds"]))
    session._last_chunk_rows = lambda *a: "the last rows"
    return session


@SIDES
def test_each_chunk_is_handed_the_rows_of_its_own_positions(side, monkeypatch):
    branch, handed = Side(side, monkeypatch), []
    if side == "triton":
        from neurobrix.triton import session as module
        monkeypatch.setattr(module._nbx_device, "select", lambda index: None)
        monkeypatch.setattr(module.TritonLMSession, "_lift_positions", lambda self, at: at)
    session = _session(side, handed)
    embeds = branch.tensor(np.repeat(np.arange(ROWS, dtype=np.float32)[None, :, None], 3, axis=2), "float32")
    steps = session.prefill_chunk_steps(list(range(100, 100 + ROWS)), 1, 0, CHUNK, embeds)
    assert list(steps) == [4, 8, 12]
    assert [(at, real) for at, real, _ in handed] == [(0, 4), (4, 4), (8, 2)]
    assert [[int(v) for v in np.asarray(rows.numpy())[0, :, 0]] for _, _, rows in handed] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 9, 9]]


@SIDES
def test_a_prompt_read_at_once_is_handed_its_rows_and_answers_its_states(side):
    session = _session(side, [])
    session._prefill_plan = lambda *a: (None, False)
    session._prefill_one_pass = lambda *asked: asked
    assert session.prefill("the ids", 1, embeds="the rows") == ("the ids", 1, "the rows")
