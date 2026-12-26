"""The decode of a vision-language model, on both branches: what its language model is handed at each step, on the
decoder cache and without it, where it ends, and the rows its speech leg receives.

On the cache the first run reads the whole context and every later one the new token at its own position, with no place
of an image or of a sound in it; without the cache every run reads the whole context. A speech leg reads the rows of
the whole context, the prefill's then one a cached step, in position order, none twice: the language model of the
harness makes a row of its position, and TAP more in its `hidden_tap`, so the rows say what they cover (`_vlm_walk`)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow.base import SPEECH_MODE
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.flow._vlm_walk import AUDIO, H, LM, TAP, Walk, clip_at

A, B, END = 1097, 1098, 1                                          # `a`, `b`, the end of a turn
OPENS, CLOSES = 4, 5                                               # a speech contract's two tokens
CACHED = pytest.mark.parametrize("cached", [True, False], ids=["cached", "recomputed"])

DECODES = [("glm", "image"), ("qwen3_vl", "image"), ("qwen3_omni", "audio"), ("gemma", "image"), ("devstral", "image"),
           ("minicpm", "image"), ("minicpm", "audio"), ("ming", "image")]


def _walk(side, tmp_path, monkeypatch, creator, sense, **more):
    visuals = [("image", [(2, 2)] if creator == "devstral" else [4])] if sense == "image" else []
    walk = Walk(side, tmp_path, monkeypatch, creator, visuals, sense == "audio", **more)
    walk.tokenizer.texts.update({OPENS: "<o>", CLOSES: "<c>"})
    return walk


@SIDES
@CACHED
@pytest.mark.parametrize("creator,sense", DECODES)
def test_a_step_reads_the_new_token_at_its_position_or_the_whole_context(creator, sense, cached, side, tmp_path, monkeypatch):
    walk = _walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, sense, max_tokens=5)
    walk.decode(monkeypatch, [A, B, END], cached)
    (prompt, first), *later = walk.steps
    after = max(plane[-1] for plane in first) + 1
    planes = [[after + k for k in range(2)]] * len(first)
    if cached:
        assert later == [("a", [p[:1] for p in planes]), ("b", [p[1:] for p in planes])]
    else:
        assert later == [(prompt + "a", [p + q[:1] for p, q in zip(first, planes)]),
                         (prompt + "ab", [p + q for p, q in zip(first, planes)])]
    assert walk.resolved["global.generated_token_ids"] == [A, B, END]
    assert walk.host("global.input_ids").tolist() == [walk.tokenizer.encode(
        "".join("[A]" if c == "\1" else "[I]" if c == "\0" else c for c in _as_marks(prompt)), padding=False,
        add_special_tokens=False)]


def _as_marks(text):
    """`text` with each numbered vector one character: `v0` a place of the image, `a0` one of the sound."""
    import re
    return re.sub(r"a\d", "\1", re.sub(r"v\d", "\0", text))


@SIDES
@pytest.mark.parametrize("creator", ["glm", "gemma", "minicpm", "ming"])
def test_a_decode_ends_at_the_bound_of_the_request(creator, side, tmp_path, monkeypatch):
    walk = _walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, "image", resolved={"global.max_tokens": 2})
    walk.decode(monkeypatch, [A, B, A, B])
    assert walk.resolved["global.generated_token_ids"] == [A, B]


@SIDES
def test_a_decoded_token_is_given_no_level_of_the_image(side, tmp_path, monkeypatch):
    walk = _walk(Side(side, monkeypatch), tmp_path, monkeypatch, "qwen3_vl", "image")
    walk.decode(monkeypatch, [A, END])
    assert walk.levels() == [([], []), ([], [])]


@SIDES
def test_the_per_layer_rows_follow_the_decoded_tokens(side, tmp_path, monkeypatch):
    walk = _walk(Side(side, monkeypatch), tmp_path, monkeypatch, "gemma", "image")
    walk.decode(monkeypatch, [A, END])
    assert walk.layer_text() == "a"


# -- the speech leg --------------------------------------------------------------------------------------------------

def _speech(side, monkeypatch, name, leg):
    """The requests the branch's speech leg `leg` of module `name` is run with."""
    import importlib
    base = "neurobrix.pytorch.core.flow" if side.name == "pytorch" else "neurobrix.triton.flow"
    received = []
    monkeypatch.setattr(importlib.import_module(f"{base}.{name}"), leg, lambda flow: SimpleNamespace(run=received.append))
    return received


def _host(rows):
    return np.asarray(rows.numpy())[0, :, 0].tolist()


CFM = {"speech": {"condition_type": "hidden_text_merge", "tts_bos_token_id": OPENS, "tts_eos_token_id": CLOSES,
                  "reference_turn": {"before": "", "after": ""}}}
SPEAKS = {"global.mode": SPEECH_MODE}


@SIDES
@CACHED
@pytest.mark.parametrize("sense", ["text", "image", "audio"])
def test_a_leg_that_merges_the_hidden_rows_receives_one_a_position(sense, cached, side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    received = _speech(side, monkeypatch, "speech_cfm", "SpeechCFMLeg")
    walk = _walk(side, tmp_path, monkeypatch, "minicpm", sense, topology=CFM, max_tokens=5,
                 resolved={**SPEAKS, "global.reference_audio": clip_at(tmp_path)})
    walk.counts[AUDIO] *= 2                                         # the voice is a sound too
    walk.decode(monkeypatch, [A, B, END], cached)
    (given,), count = received, walk.host("global.input_ids").shape[1]
    assert walk.steps[0][0].endswith("say<bot><o>")
    assert _host(given["lm_hidden"]) == list(range(count + 2)) and given["lm_hidden"].shape[2] == H
    assert given["full_ids"] == [*walk.host("global.input_ids")[0].tolist(), A, B, END]


@SIDES
@CACHED
def test_a_leg_that_reads_the_tap_receives_its_row_of_every_position(cached, side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    received = _speech(side, monkeypatch, "speech", "SpeechLeg")
    walk = _walk(side, tmp_path, monkeypatch, "qwen3_omni", "audio", topology={"speech": {"condition_type": "hidden_tap"}},
                 resolved=SPEAKS, max_tokens=5)
    walk.decode(monkeypatch, [A, B, END], cached)
    (given,), count = received, walk.host("global.input_ids").shape[1]
    assert _host(given["hidden_tap"]) == [TAP + p for p in range(count + 2)]
    assert given["generated_ids"] == [A, B, END] and given["prompt"].ids == walk.host("global.input_ids")[0].tolist()
    assert tuple(given["context_embeds"].shape) == (1, count + 2, H)


@SIDES
def test_a_graph_without_a_tap_is_refused_by_name(side, tmp_path, monkeypatch):
    walk = _walk(Side(side, monkeypatch), tmp_path, monkeypatch, "qwen3_omni", "text",
                 topology={"speech": {"condition_type": "hidden_tap"}}, resolved=SPEAKS)
    run = walk.flow._execute_component
    walk.flow._execute_component = lambda *a: (run(*a), walk.resolved.pop(f"{LM}.hidden_tap", None))
    with pytest.raises(RuntimeError, match="hidden_tap"):
        walk.decode(monkeypatch, [A, END])


@SIDES
@pytest.mark.parametrize("sense,opened,ends", [
    ("text", False, [A, CLOSES, END]), ("image", False, [A, CLOSES, END]), ("audio", True, [A, CLOSES])])
def test_a_text_answer_to_a_sound_is_opened_and_ended_by_the_speech_tokens(sense, opened, ends, side, tmp_path, monkeypatch):
    """The creator opens the answer to a sound with its first speech token, and cuts the text at the second."""
    walk = _walk(Side(side, monkeypatch), tmp_path, monkeypatch, "minicpm", sense, topology=CFM, max_tokens=5)
    walk.decode(monkeypatch, [A, CLOSES, END])
    assert walk.steps[0][0].endswith("<bot><o>" if opened else "<bot>")
    assert walk.resolved["global.generated_token_ids"] == ends
