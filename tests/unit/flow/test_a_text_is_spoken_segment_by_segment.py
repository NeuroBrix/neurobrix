"""The audio flow of both branches (`core/flow/spoken_text`): each segment's ids sit between two pads, its style row is
that of ITS number of phonemes, its stages run in order and the sounds are joined; what the container does not state, or
the model cannot speak, is refused by its name."""
import logging
import struct
from types import SimpleNamespace
import json

import numpy as np
import pytest

from neurobrix.core.flow import spoken_text

VOCAB = {"a": 1, "b": 2, "c": 3, " ": 4}
BLOCK = {"brick": "misaki", "versions": {"misaki": "0.9.4", "espeak_ng": "1.52.0"}, "languages": ["a", "f"],
         "split_pattern": "\\n+", "max_phonemes": 6, "cut_marks": ["."], "cut_closers": [")"], "chunk_chars": 400,
         "tagger": "text_tagger"}
VOICES = {"af_x": "a", "ff_y": "f", "jf_z": "j"}


def _voices(root, dtype=np.float32):
    folder = root / "modules" / "voices"
    folder.mkdir(parents=True)
    header, body, entries = {}, b"", []
    for i, (name, letter) in enumerate(VOICES.items()):
        table = np.arange(6, dtype=dtype)[:, None, None] + 100 * i + np.zeros((6, 1, 4), dtype)
        table[..., 2:] += 50
        raw = table.tobytes()
        header[name] = {"dtype": "F32", "shape": [6, 1, 4], "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
        entries.append({"id": name, "key": name, "shape": [6, 1, 4], "dtype": "float32", "espeak": letter,
                        "language": {"a": "American English", "f": "French", "j": "Japanese"}[letter], "lang_code": letter})
    head = json.dumps(header).encode()
    (folder / "v.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + body)
    (folder / "index.json").write_text(json.dumps({"format": "nbx-module-tensors", "version": "1", "module": "voices",
                                                   "file": "v.safetensors", "entries": entries}))


class _Programs:
    """The text brick's process: a text is its own phonemes, one word a token."""
    opened = []

    def __init__(self, facts):
        self.is_open, self.asked = True, []
        _Programs.opened.append(self)

    def read(self, text, language, tag):
        self.asked.append((text, language))
        if language != "a":
            return {"phonemes": text}
        words = text.split(" ")
        labels = tag([[[len(w)] * 4] * 6 for w in words])
        return {"tokens": [[w, w if label else "", " "] for w, label in zip(words, labels, strict=True)]}

    def close(self):
        self.is_open = False


@pytest.fixture(params=["pytorch", "triton"])
def flow(request, tmp_path, monkeypatch):
    if request.param == "pytorch":
        from neurobrix.pytorch.core.flow.audio import AudioEngine as engine
    else:
        from nbxtensor import Tensor
        from neurobrix.triton.flow import audio
        engine = audio.TritonAudioEngine
        monkeypatch.setattr(audio._nbx_device, "select", lambda *a: None)
        monkeypatch.setattr(Tensor, "from_numpy", staticmethod(lambda a, dtype=None, device=None: np.array(a)))
    _Programs.opened = []
    monkeypatch.setattr(spoken_text, "Misaki", _Programs)
    _voices(tmp_path)

    def build(persistent=False, transient=(), block=None, stages=("first", "last"), defaults=None, **request_values):
        resolved = {f"global.{k}": v for k, v in request_values.items()}
        ran, loaded = [], []
        import torch

        def execute(component, phase, step):
            values = {k: np.asarray(v) for k, v in resolved.items() if hasattr(v, "shape")}
            ran.append((component, values))
            assert component in loaded
            if component == "text_tagger":
                out = np.stack([values["text_tagger.rows"][:, 0, 0] == 9, values["text_tagger.rows"][:, 0, 0] != 9], -1)
            else:
                out = np.full((1, 1, 2), values["global.input_ids"].size if component == "last" else -1.0)
            out = out.astype(np.float32)
            resolved[f"{component}.output_0"] = torch.from_numpy(out) if engine.__name__ == "AudioEngine" else out
        ctx = SimpleNamespace(
            nbx_path_str=str(tmp_path), primary_device="cpu", persistent_mode=persistent, modules={},
            plan=SimpleNamespace(loading_mode="eager", transient_components=set(transient)),
            variable_resolver=SimpleNamespace(resolved=resolved, resolve_all=lambda: resolved),
            pkg=SimpleNamespace(
                topology={"flow": {"type": "audio", "text_front_end": block or BLOCK, "audio": {
                    "direction": "tts", "stages": [{"component": c, "execution": "forward"} for c in stages]}}},
                defaults={"voice": "af_x", "phoneme_lang": "a", "phoneme_vocab": VOCAB, "phoneme_pad_id": 9,
                          **(defaults or {})}))
        self = engine(ctx, execute, lambda c: {}, loaded.append, loaded.remove)
        self.ran, self.loaded = ran, loaded
        return self
    return build


def test_each_segment_is_spoken_in_the_row_of_its_own_length(flow):
    self = flow(prompt="ab ca\nbaz")
    out = self.execute()["global.output_audio"]
    spoken = [v for c, v in self.ran if c == "last"]
    # a phoneme the vocabulary lacks is not spoken, and counts in the length the style is chosen by
    assert [v["global.input_ids"].tolist() for v in spoken] == [[[9, 1, 2, 4, 3, 1, 9]], [[9, 2, 1, 9]]]
    assert [v["global.text_lengths"].tolist() for v in spoken] == [[7], [4]]
    assert [(v["global.text_mask"].shape, v["global.text_mask"].any()) for v in spoken] == [((1, 7), False), ((1, 4), False)]
    assert [v["global.decoder_style"].tolist() for v in spoken] == [[[4.0, 4.0]], [[2.0, 2.0]]]
    assert [v["global.predictor_style"].tolist() for v in spoken] == [[[54.0, 54.0]], [[52.0, 52.0]]]
    assert [c for c, _ in self.ran] == ["text_tagger", "text_tagger", "first", "last", "first", "last"]
    assert out.tolist() == [[[7.0, 7.0, 4.0, 4.0]]]


def test_the_words_are_named_by_the_container_s_network(flow):
    self = flow(prompt="ab cccccccca c")          # the network names the word of nine letters 0, which is not spoken
    self.execute()
    rows = self.ran[0][1]["text_tagger.rows"]
    assert (rows.shape, rows.dtype) == ((3, 6, 4), np.int64)
    assert self.ran[-1][1]["global.input_ids"].tolist() == [[9, 1, 2, 4, 4, 3, 9]]


def test_a_request_s_voice_and_language_are_its_own(flow, caplog):
    self = flow(prompt="ab", speaker="ff_y", language="fr-fr")
    with caplog.at_level(logging.WARNING):
        self.execute()
    assert _Programs.opened[0].asked == [("ab", "f")] and caplog.records == []
    assert self.ran[-1][1]["global.decoder_style"].tolist() == [[101.0, 101.0]]
    with caplog.at_level(logging.WARNING):
        flow(prompt="ab", speaker="ff_y").execute()
    assert [r.getMessage() for r in caplog.records] == [
        "the text is read in en-us and voice ff_y speaks fr-fr: --language fr-fr reads it in the voice's language"]


@pytest.mark.parametrize("asked, said", [
    ({"prompt": "ab", "speaker": "jf_z"}, "voice 'jf_z' speaks Japanese"),
    ({"prompt": "ab", "speaker": "nobody"}, "lists no such voice"),
    ({"prompt": "ab", "language": "it"}, "--language 'it'"),
    ({}, "--prompt"), ({"prompt": " \n "}, "nothing in this text is spoken in en-us"),
    ({"prompt": "ab", "defaults": {"phoneme_vocab": None}}, "phoneme_vocab"),
    ({"prompt": "ab", "defaults": {"phoneme_pad_id": None}}, "phoneme_pad_id"),
    ({"prompt": "ab", "stages": ()}, "states none"),
    ({"prompt": "abcabcab", "block": {**BLOCK, "max_phonemes": 9}}, "6 phonemes at most and this segment has 8"),
])
def test_what_cannot_be_spoken_is_refused_by_its_name(flow, asked, said):
    self = flow(**asked)
    with pytest.raises(RuntimeError, match=said):
        self.execute()
    assert "global.output_audio" not in self.ctx.variable_resolver.resolved


@pytest.mark.parametrize("change, said", [({"direction": "stt"}, "direction"),
                                          ({"stages": [{"component": "x", "execution": "diffusion"}]}, "diffusion")])
def test_a_flow_this_engine_does_not_run_is_refused(flow, change, said):
    self = flow(prompt="ab")
    self.ctx.pkg.topology["flow"]["audio"].update(change)
    with pytest.raises(RuntimeError, match=said):
        self.execute()


def test_a_container_without_voices_is_refused_by_name(flow):
    self = flow(prompt="ab")
    self.ctx.nbx_path_str += "/elsewhere"
    with pytest.raises(RuntimeError, match="holds no voice index"):
        self.execute()


def test_a_plan_that_holds_one_component_at_a_time_unloads_each(flow):
    self = flow(prompt="ab\nba")
    self.ctx.plan.loading_mode = "lazy"
    self.execute()
    assert self.loaded == []


def test_the_programs_stay_open_with_a_kept_model_and_are_opened_again_once_ended(flow):
    kept = flow(persistent=True, transient=("first",), prompt="ab")
    kept.execute()
    kept.execute()
    assert len(_Programs.opened) == 1 and _Programs.opened[0].is_open
    assert set(kept.loaded) == {"text_tagger", "first", "last"}
    _Programs.opened[0].is_open = False
    kept.execute()
    assert len(_Programs.opened) == 2
    _Programs.opened = []
    alone = flow(transient=("first", "text_tagger"), prompt="ab")
    alone.execute()
    assert not _Programs.opened[0].is_open and alone.ctx.modules == {}
    assert set(alone.loaded) == {"last"}
