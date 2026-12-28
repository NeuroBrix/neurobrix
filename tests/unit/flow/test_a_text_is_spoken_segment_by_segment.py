"""The audio flow of both branches (`core/flow/spoken_text`): each segment's ids sit between two pads, its style row is
that of ITS number of phonemes, its stages run in order and the sounds are joined; what the container does not state, or
the model cannot speak, is refused by its name."""
import logging
import re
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

    def split(self, text, pattern):
        return re.split(pattern, text.strip()) if pattern else [text]

    def read(self, text, language, tag, whole_words=False):
        self.asked.append((text, language))
        if language != "a":
            return {"phonemes": text}
        words = text.split(" ")
        if whole_words:
            labels = tag([[w, " ", False] for w in words])
            return {"tokens": [[w, w if label == "SAID" else "", " "] for w, label in zip(words, labels, strict=True)]}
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

    def build(persistent=False, transient=(), block=None, stages=("first", "last"), defaults=None, awaited=None, cover=None,
              **request_values):
        resolved = {f"global.{k}": v for k, v in request_values.items()}
        ran, loaded = [], []
        import torch

        def execute(component, phase, step):
            values = {k: np.asarray(v) for k, v in resolved.items() if hasattr(v, "shape")}
            ran.append((component, values))
            assert component in loaded
            if component == "first":
                frames = np.arange(1, values["global.input_ids"].size + 1, dtype=np.float32)
                resolved["first.pred_dur"] = torch.from_numpy(frames) if engine.__name__ == "AudioEngine" else frames
            if component == "whole":                    # a piece scores its own id as its label
                out = np.stack([values["whole.input_ids"] == 9, values["whole.input_ids"] != 9], -1).astype(np.float32)
                resolved["whole.output_0"] = torch.from_numpy(out) if engine.__name__ == "AudioEngine" else out
                return
            if component == "text_tagger":
                out = np.stack([values["text_tagger.rows"][:, 0, 0] == 9, values["text_tagger.rows"][:, 0, 0] != 9], -1)
            else:
                out = np.full((1, 1, 2), values["global.input_ids"].size if component == "last" else -1.0)
            out = out.astype(np.float32)
            resolved[f"{component}.output_0"] = torch.from_numpy(out) if engine.__name__ == "AudioEngine" else out
        ctx = SimpleNamespace(
            nbx_path_str=str(tmp_path), primary_device="cpu", persistent_mode=persistent, modules={},
            plan=SimpleNamespace(loading_mode="eager", transient_components=set(transient), awaited_lengths=awaited or {}),
            cover_the_length_made=lambda component: cover(component, ran, resolved),
            variable_resolver=SimpleNamespace(resolved=resolved, resolve_all=lambda: resolved),
            pkg=SimpleNamespace(
                topology={"flow": {"type": "audio", "text_front_end": block or BLOCK, "audio": {
                    "direction": "tts", "stages": [{"component": c, "execution": "forward"} for c in stages]}}},
                defaults={"voice": "af_x", "speed": 1.0, "sample_rate": 8, "phoneme_vocab": VOCAB, "phoneme_pad_id": 9,
                          **(defaults or {})}))
        self = engine(ctx, execute, lambda c: {}, lambda c: loaded.append(c) if c not in loaded else None, lambda c: loaded.remove(c) if c in loaded else None)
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


def test_a_component_planned_below_its_longest_is_covered_once_its_length_is_made(flow):
    """Before the component that awaits a length and after the one that makes it, for each segment; no other is asked."""
    asked = []
    self = flow(prompt="ab ca\nbaz", awaited={"last": {"s1": 4}}, cover=lambda component, ran, resolved: asked.append(
        (component, [c for c, _ in ran if c != "text_tagger"], resolved["first.output_0"] is not None)))
    self.execute()
    assert asked == [("last", ["first"], True), ("last", ["first", "last", "first"], True)]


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
        flow(prompt="ab", speaker="ff_y").execute()                       # its own language, where the request names none
        assert _Programs.opened[1].asked == [("ab", "f")] and caplog.records == []
        flow(prompt="ab", speaker="ff_y", language="a").execute()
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


# ---- what a request says of its speech ----

CLOCK = {"method": "predicted_durations", "samples_per_frame": 2, "lead_frames": 1, "languages": ["a"]}


def _spoken(self, name="last"):
    return [v for c, v in self.ran if c == name]


def test_each_segment_is_spoken_at_the_speed_of_its_own_length(flow):
    own = flow(prompt="ab ca\nbaz", defaults={"speed": 1.25})
    own.execute()
    asked = flow(prompt="ab ca\nbaz", speed="0:0.5,5:2")
    asked.execute()
    # a phoneme the vocabulary lacks counts in the length the speed is chosen by, as in the style's
    longer = flow(prompt="abzzz\nab", speed="0:0.5,5:2")
    longer.execute()
    said = [[(v["global.speed"].tolist(), v["global.speed"].dtype) for v in _spoken(one)] for one in (own, asked, longer)]
    assert said == [[([1.25], np.float32)] * 2, [([2.0], np.float32), ([0.5], np.float32)],
                    [([2.0], np.float32), ([0.5], np.float32)]]
    assert asked.ctx.variable_resolver.resolved["global.speed"] == "0:0.5,5:2"        # a run made again reads it again


def test_a_request_cuts_its_text_itself(flow):
    def ids(**asked):
        self = flow(**asked)
        self.execute()
        return [v["global.input_ids"].tolist()[0] for v in _spoken(self)]
    assert ids(prompt="ab,ca", split_pattern=",") == [[9, 1, 2, 9], [9, 3, 1, 9]]
    assert ids(prompt=" ab\nca", split_pattern="", language="f") == [[9, 1, 2, 3, 1, 9]]
    assert _Programs.opened[-1].asked == [("ab\nca", "f")]


def test_the_words_are_named_by_the_network_the_request_chooses(flow, tmp_path):
    folder = tmp_path / "components" / "whole"
    folder.mkdir(parents=True)
    (folder / "words.json").write_text(json.dumps({
        "vocab": {"a": 9, "b": 8, "\u0120": 7}, "merges": [], "bos_id": 0, "eos_id": 1, "pad_id": 2, "window": 4, "stride": 3,
        "labels": ["SAID", "SILENT"], "no_piece_label": "SILENT"}))
    self = flow(prompt="a b aa", tagger="transformer", block={**BLOCK, "transformer_tagger": "whole"})
    self.execute()
    windows = [v["whole.input_ids"] for c, v in self.ran if c == "whole"]
    assert [w.tolist() for w in windows] == [[[0, 9, 7, 8]], [[8, 7, 9, 9]], [[9, 1, 2, 2]]] and windows[0].dtype == np.int64
    assert "text_tagger" not in [c for c, _ in self.ran]
    assert _spoken(self)[0]["global.input_ids"].tolist() == [[9, 1, 4, 4, 1, 1, 9]]
    with pytest.raises(RuntimeError, match="transformer_tagger"):
        flow(prompt="a", tagger="transformer").execute()
    with pytest.raises(RuntimeError, match="--tagger 'big'"):
        flow(prompt="a", tagger="big").execute()


def test_phonemes_are_spoken_as_they_are_given(flow, caplog):
    self = flow(prompt="abz a\u02d0", phonemes=True, speaker="jf_z", word_timestamps=True, defaults={"word_timestamps": CLOCK})
    with caplog.at_level(logging.INFO):
        report = self.execute()["global.spoken"]
    assert _Programs.opened == [] and _spoken(self)[0]["global.input_ids"].tolist() == [[9, 1, 2, 4, 1, 9]]
    assert _spoken(self)[0]["global.decoder_style"].tolist() == [[205.0, 205.0]]          # the row of its six signs
    assert "--phonemes: 'z' '\u02d0': not known by this model, not spoken" in [r.getMessage() for r in caplog.records]
    assert report == {"sample_rate": 8, "segments": [{"text": None, "phonemes": "abz a\u02d0", "start": 0.0, "end": 0.25}]}
    with pytest.raises(RuntimeError, match="7 phonemes were given and this model speaks 6"):
        flow(prompt="abababa", phonemes=True).execute()


def test_a_request_is_told_when_each_word_is_said(flow):
    self = flow(prompt="ab ca\nba", word_timestamps=True, defaults={"word_timestamps": CLOCK})
    first, second = self.execute()["global.spoken"]["segments"]
    # frames 1..7 of [pad a b _ c a pad], the lead one off the first; a blank is shared by the words it stands between, and
    # these words are each followed by one: 2 * (2 + 3) + 4 = 14 half frames, then 18 + 2 * (5 + 6) + 7 = 47
    assert first == {"text": "ab ca", "phonemes": "ab ca", "start": 0.0, "end": 0.25, "words": [
        {"text": "ab", "phonemes": "ab", "start": 0.0, "end": 1.75}, {"text": "ca", "phonemes": "ca", "start": 1.75, "end": 5.875}]}
    assert (second["start"], second["end"]) == (0.25, 0.5) and second["words"][0]["start"] == 0.25


def test_the_words_of_another_language_are_not_timed_and_the_request_is_told(flow, caplog):
    with caplog.at_level(logging.INFO):
        out = flow(prompt="ab", language="f", word_timestamps=True, defaults={"word_timestamps": CLOCK}).execute()
    assert out["global.spoken"]["segments"] == [{"text": "ab", "phonemes": "ab", "start": 0.0, "end": 0.25}]
    assert any("times the words of a text in en-us alone" in r.getMessage() for r in caplog.records)
    assert "global.spoken" not in flow(prompt="ab").execute()                             # told only when it asks


def test_times_no_component_gives_are_refused(flow):
    with pytest.raises(RuntimeError, match="pred_dur"):
        flow(prompt="ab", word_timestamps=True, stages=("last",), defaults={"word_timestamps": CLOCK}).execute()
    with pytest.raises(RuntimeError, match="'word_timestamps'"):
        flow(prompt="ab", word_timestamps=True).execute()


def test_phonemes_alone_run_no_voice(flow):
    self = flow(prompt="ab ca\nba", phonemes_only=True)
    out = self.execute()
    assert out["global.spoken"] == {"segments": [{"text": "ab ca", "phonemes": "ab ca"}, {"text": "ba", "phonemes": "ba"}]}
    assert "global.output_audio" not in out and {c for c, _ in self.ran} == {"text_tagger"}


def test_a_mix_speaks_the_language_of_its_first_voice(flow, tmp_path):
    self = flow(prompt="ab", speaker="ff_y, af_x,af_x")
    self.execute()
    assert _Programs.opened[0].asked == [("ab", "f")]
    np.testing.assert_allclose(_spoken(self)[0]["global.decoder_style"], np.float32([[(101 + 1 + 1) / 3] * 2]), rtol=1e-7)


def test_a_voice_in_a_file_is_spoken_in_the_language_asked(flow, tmp_path):
    torch = pytest.importorskip("torch")
    mine = tmp_path / "mine.pt"
    torch.save(torch.full((6, 1, 4), 7.0), mine)
    self = flow(prompt="ab", speaker=f"{mine},af_x", language="a")
    self.execute()
    assert _spoken(self)[0]["global.decoder_style"].tolist() == [[4.0, 4.0]]
    with pytest.raises(RuntimeError, match=r"is a file, which names no language: pass --language \(en-us, fr-fr\)"):
        flow(prompt="ab", speaker=str(mine)).execute()
    given = flow(prompt="ab", speaker=str(mine), phonemes=True)                          # nothing to read: no language
    given.execute()
    assert _spoken(given)[0]["global.decoder_style"].tolist() == [[7.0, 7.0]]
