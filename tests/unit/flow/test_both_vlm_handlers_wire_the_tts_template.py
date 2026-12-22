"""Each VLM handler appends the tts template's tail to the prompt ids and adds its stops to the stop set, card-less.

`core.flow.base.tts_template` returns the tail ids and the stop ids for a request; the staged-splice method of each
branch's VLM handler appends the tail to the ids it embeds and unions the stops into the ids that end the decode. The
cells drive that real method for an audio request on a stub context, the audio tower and its projection stubbed, and
read the method's own `ids` and `eos_ids` at the moment it embeds the prompt.

What these tests do if the code is wrong: a handler that drops the appended tail is red on its cell's tail assert; a
handler that drops the stops is red on its cell's stop assert.
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.tokenizer_facts import runner

BOS, EOS, END = 151703, 151704, 2
SPEECH = {"condition_type": "hidden_text_merge", "tts_bos_token_id": BOS, "tts_eos_token_id": EOS}
PROMPT_IDS = [11, 12, 13]
MEL_FRAMES = 9          # stride-2 stem: 5 frames; pool step 2: 2 audio tokens
AUDIO_TOKENS = 2
VLM = {
    "lm_component": "lm",
    "audio_component": "audio",
    "audio_projection_component": "audio_proj",
    "audio_preprocessing": {"sample_rate": 16000, "hop_length": 160,
                            "audio_start_token_id": 7, "audio_end_token_id": 8},
}


class _Embedded(Exception):
    """Raised where the handler embeds its prompt, carrying the method's ids and stop set at that point."""

    def __init__(self, frame):
        super().__init__("embedded")
        self.ids = list(frame.f_locals["ids"])
        self.eos_ids = set(frame.f_locals["eos_ids"])


class _Rows:
    """A component output: the shape the method reads, casts and reshapes as itself."""

    def __init__(self, shape):
        self.shape = shape

    def to(self, *args, **kwargs):
        return self

    def reshape(self, *shape):
        return _Rows((self.shape[0] * self.shape[1], self.shape[-1]))


def _embed_stops_the_run(*args, **kwargs):
    raise _Embedded(sys._getframe(1))


def _stub_handler(cache_path, primary_device, **methods):
    resolved = {"global.prompt": "transcribe", "global.audio_path": "clip.wav", "global.mode": "text"}
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(
            defaults={"max_tokens": 4, "temperature": 0.0, "top_k": 1, "top_p": 1.0,
                      "repetition_penalty": 1.0,
                      "lm_config": {"audio_chunk_length": 1, "audio_pool_step": 2}},
            topology={"flow": {"speech": SPEECH}},
            cache_path=str(cache_path)),
        variable_resolver=SimpleNamespace(resolved=resolved, get=resolved.get),
        executors={}, modules={"tokenizer": runner(eos_token_id=END)}, persistent_mode=True,
        primary_device=primary_device)
    outputs = {"audio": _Rows((1, 5, 4)), "audio_proj": _Rows((1, AUDIO_TOKENS, 4))}
    return SimpleNamespace(
        ctx=ctx,
        _ensure_weights_loaded=lambda name: None,
        _execute_component=lambda name, phase, arg: None,
        _get_component_output=outputs.get,
        _tokenize_with_placeholder_run=lambda *a: (list(PROMPT_IDS), 0, 0),
        **methods)


def _assert_tail_and_stop(handler, vlm):
    with pytest.raises(_Embedded) as reached:
        handler(vlm)
    assert reached.value.ids == PROMPT_IDS + [BOS], "the tts tail is not appended to the prompt ids"
    assert reached.value.eos_ids == {END, EOS}, "the tts stop is not in the stop set"


def test_the_compiled_handler_appends_the_tts_tail_and_stops_at_tts_eos(monkeypatch):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow import vlm as handler_mod
    from neurobrix.pytorch.core.module.audio import input_processor

    monkeypatch.setattr(input_processor.AudioInputProcessor, "process",
                        staticmethod(lambda *a, **k: torch.zeros(80, MEL_FRAMES)))
    lm_exec = SimpleNamespace(_dag={"tensors": {"input::position_ids": {"shape": [1, "S"]}}})
    stub = _stub_handler("unused", torch.device("cpu"),
                         _get_compute_dtype=lambda: torch.float32,
                         _get_embed_weight=lambda name: None,
                         _embed_fn=lambda *a: _embed_stops_the_run)
    stub.ctx.executors["lm"] = lm_exec
    _assert_tail_and_stop(lambda vlm: handler_mod.VLMEngine._execute_staged_splice(stub, vlm), VLM)


def test_the_triton_handler_appends_the_tts_tail_and_stops_at_tts_eos(monkeypatch, tmp_path):
    from neurobrix.triton.flow import vlm as handler_mod
    from neurobrix.core.module.audio import mel_dsp

    graph = tmp_path / "components" / "lm" / "graph.json"
    graph.parent.mkdir(parents=True)
    graph.write_text(json.dumps({"tensors": {"input::position_ids": {"shape": [1, "S"]}}}))
    monkeypatch.setattr(mel_dsp, "extract_features_np",
                        lambda *a, **k: np.zeros((80, MEL_FRAMES), dtype=np.float32))
    monkeypatch.setattr(handler_mod, "Tensor",
                        SimpleNamespace(from_numpy=lambda arr: _Rows(arr.shape)))
    stub = _stub_handler(tmp_path, None,
                         _compute_dtype=lambda: "float32",
                         _get_embed_weight=lambda name: _Rows((16, 4)),
                         _embed_ids=_embed_stops_the_run)
    _assert_tail_and_stop(lambda vlm: handler_mod.TritonVLMEngine._execute_staged_splice(stub, vlm), VLM)
