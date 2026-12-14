"""A multi-voice container keeps every voice in ONE safetensors file described by `modules/voices/index.json`
(`core/module/audio/voice_index`): both branches list, choose and read the voices from it, and the text is read with
the lexicon the index names for the voice's language. A container without an index keeps the one-file-per-voice
layout and the voice-letter language rule.

Injections, each RED:
  * a voice read from another key than its entry's                  -> test_each_branch_binds_the_voice_s_own_row;
  * the whole file read for one voice                               -> test_one_voice_reads_its_own_bytes_alone;
  * the en-gb voice read with the en-us lexicon                     -> test_the_text_is_read_with_the_lexicon_of_the_voice_s_language;
  * a voice of a language without a lexicon read with another one   -> test_a_voice_whose_language_has_no_lexicon_is_refused;
  * the index's default ignored                                     -> test_the_index_default_is_the_voice_when_none_is_asked;
  * a malformed index accepted                                      -> test_a_malformed_index_is_refused_by_name;
  * an empty voices folder listed as an empty list                  -> test_a_voices_folder_with_neither_an_...;
  * a declared default the index lacks advertised                   -> test_a_declared_default_voice_the_index_does_...;
  * a non-English voice read because it has a lexicon               -> test_a_voice_of_another_language_is_refused_...;
  * an accented word split into fragments, or letters dropped       -> test_a_word_with_accented_letters_is_...;
  * a lexicon or voices file outside the container (.., /, link)    -> test_an_index_naming_a_path_outside_the_...;
  * a voice layout no loader binds read                             -> test_a_voice_in_a_layout_no_loader_binds_...;
  * a voices file the container lacks listed                        -> test_an_index_naming_a_voices_file_the_...
"""
from __future__ import annotations

import gzip
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow import audio_utils
from neurobrix.core.module.audio import g2p, voice_index

VOICES = {"af_a": 0.25, "bf_b": 0.5, "ff_c": 0.75}       # id -> the value its rows hold (row r adds r)
ROWS, WIDTH = 5, 8


def _voice(fill: float) -> np.ndarray:
    return (np.arange(ROWS, dtype=np.float32)[:, None, None] + fill + np.zeros((ROWS, 1, WIDTH), np.float32))


def _container(root, *, default="af_a", entries=None, index_extra=None):
    """A container holding the voices in one file, its index, and the two lexicons the index names."""
    vdir = root / "modules" / "voices"
    vdir.mkdir(parents=True)
    header, body = {"__metadata__": {"format": "nbx-module-tensors", "module": "voices"}}, b""
    for vid, fill in VOICES.items():
        raw = _voice(fill).tobytes()
        header[vid] = {"dtype": "F32", "shape": [ROWS, 1, WIDTH], "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(header).encode()
    (vdir / "voices.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + body)
    g2p_dir = root / "modules" / "g2p"
    g2p_dir.mkdir(parents=True)
    for name, ipa in (("en_lexicon.txt.gz", "tomeɪɾoʊ"), ("en-gb_lexicon.txt.gz", "təmɑːtəʊ")):
        with gzip.open(g2p_dir / name, "wt", encoding="utf-8") as f:
            f.write(f"tomato\t{ipa}\n")
    lex = {"af_a": "modules/g2p/en_lexicon.txt.gz", "bf_b": "modules/g2p/en-gb_lexicon.txt.gz", "ff_c": None}
    esp = {"af_a": "en-us", "bf_b": "en-gb", "ff_c": "fr-fr"}
    index = {"format": "nbx-module-tensors", "version": "1", "module": "voices", "file": "voices.safetensors",
             "default": default,
             "entries": entries if entries is not None else [
                 {"id": v, "key": v, "source": f"voices/{v}.pt", "shape": [ROWS, 1, WIDTH], "dtype": "float32",
                  "language": esp[v], "lang_code": v[0], "espeak": esp[v], "gender": "f", "lexicon": lex[v]}
                 for v in VOICES],
             **(index_extra or {})}
    (vdir / "index.json").write_text(json.dumps(index))
    return root


def _engine(root, speaker=None, defaults=None):
    resolved = {"global.speaker": speaker} if speaker else {}
    return SimpleNamespace(ctx=SimpleNamespace(nbx_path_str=str(root), pkg=SimpleNamespace(defaults=defaults or {}),
                                               variable_resolver=SimpleNamespace(resolved=resolved),
                                               primary_device="cpu"))


def test_the_index_lists_the_voices_and_its_default(tmp_path):
    index = voice_index.index_of(_container(tmp_path))
    assert index.names == sorted(VOICES) and index.default == "af_a"
    assert audio_utils.shipped_voices(tmp_path)[1] == sorted(VOICES)
    assert voice_index.index_of(tmp_path / "elsewhere") is None


def test_the_older_layout_still_lists_one_voice_per_file(tmp_path):
    vdir = tmp_path / "modules" / "voices"
    vdir.mkdir(parents=True)
    for v in ("x_one", "x_two"):
        (vdir / f"{v}.pt").write_bytes(b"")
    assert audio_utils.shipped_voices(tmp_path)[1] == ["x_one", "x_two"]


def test_the_index_default_is_the_voice_when_none_is_asked(tmp_path):
    _container(tmp_path)
    assert audio_utils.requested_voice(_engine(tmp_path), VOICES) == "af_a"
    assert audio_utils.requested_voice(_engine(tmp_path, speaker="bf_b"), VOICES) == "bf_b"
    assert audio_utils.requested_voice(_engine(tmp_path, defaults={"voice": "ff_c"}), VOICES) == "ff_c"
    assert audio_utils.voices_to_choose(tmp_path, {}) == []


def test_an_index_without_a_default_asks_the_request_to_choose(tmp_path):
    _container(tmp_path, default=None)
    assert audio_utils.voices_to_choose(tmp_path, {}) == sorted(VOICES)
    with pytest.raises(RuntimeError, match="declares none as its default"):
        audio_utils.requested_voice(_engine(tmp_path), VOICES)


@pytest.mark.parametrize("change,match", [
    ({"index_extra": {"format": "something-else"}}, "not 'nbx-module-tensors'"),
    ({"index_extra": {"module": "lexicons"}}, "/ 'lexicons', not"),
    ({"index_extra": {"file": ""}}, "names no file"),
    ({"default": "zz_none"}, "declares default 'zz_none'"),
    ({"entries": []}, "lists no voice"),
    ({"entries": [{"id": "af_a", "key": "af_a"}]}, "lists an entry without"),
    ({"entries": [{"id": "af_a", "key": "af_a", "shape": [1], "dtype": "float32", "espeak": "en-us", "lexicon": None}] * 2},
     "lists voice 'af_a' twice"),
    ({"index_extra": {"version": None}}, "is version None; this engine reads version '1'"),
    ({"index_extra": {"version": "2"}}, "is version '2'; this engine reads version '1'"),
    ({"entries": [{"id": "af_a", "key": "af_a", "shape": [ROWS, 1.5, WIDTH], "dtype": "float32", "espeak": "en-us",
                   "lexicon": None}]}, "every dimension must be an integer"),
    ({"entries": [{"id": "af_a", "key": "af_a", "shape": [ROWS, True, WIDTH], "dtype": "float32", "espeak": "en-us",
                   "lexicon": None}]}, "every dimension must be an integer"),
])
def test_a_malformed_index_is_refused_by_name(tmp_path, change, match):
    _container(tmp_path, **change)
    with pytest.raises(RuntimeError, match=match):
        voice_index.index_of(tmp_path)


def test_an_unknown_voice_is_refused_never_substituted(tmp_path):
    index = voice_index.index_of(_container(tmp_path))
    with pytest.raises(RuntimeError, match="lists no such voice. Available voices: af_a, bf_b, ff_c"):
        index.entry("af_heartless")


def test_the_text_is_read_with_the_lexicon_of_the_voice_s_language(tmp_path):
    _container(tmp_path)
    us = g2p.g2p_phonemes("tomato", str(tmp_path), lexicon=voice_index.index_of(tmp_path).lexicon_of("af_a"))
    gb = g2p.g2p_phonemes("tomato", str(tmp_path), lexicon=voice_index.index_of(tmp_path).lexicon_of("bf_b"))
    assert (us, gb) == ("tomeɪɾoʊ", "təmɑːtəʊ")
    vocab = {ch: i + 1 for i, ch in enumerate(sorted(set(us + gb)))}
    assert g2p.phoneme_ids("tomato", str(tmp_path), vocab, "a", "bf_b")[0] == gb
    assert g2p.phoneme_ids("tomato", str(tmp_path), vocab, "a", None)[0] == us          # the index's default voice


def test_a_voice_whose_language_has_no_lexicon_is_refused(tmp_path):
    _container(tmp_path)
    with pytest.raises(RuntimeError, match="no pronunciation lexicon for that language"):
        g2p.phoneme_ids("tomato", str(tmp_path), {"t": 1}, "a", "ff_c")


def test_an_index_that_names_no_default_refuses_a_request_naming_no_voice(tmp_path):
    """The text path (the census's too, before any voice is resolved) refuses rather than picking a voice."""
    _container(tmp_path, default=None)
    with pytest.raises(RuntimeError, match="ships 3 voices and declares none as its default"):
        g2p.phoneme_ids("tomato", str(tmp_path), {"t": 1}, "a", None)


def test_a_lexicon_the_index_names_but_the_container_lacks_is_refused_by_name(tmp_path):
    entries = [{"id": "af_a", "key": "af_a", "shape": [ROWS, 1, WIDTH], "dtype": "float32", "espeak": "en-us",
                "lexicon": "modules/g2p/missing_lexicon.txt.gz"}]
    _container(tmp_path, entries=entries)
    g2p._RUNNER_CACHE.clear()
    with pytest.raises(RuntimeError, match="names the lexicon .*missing_lexicon.txt.gz, which the container does not hold"):
        g2p.phoneme_ids("tomato", str(tmp_path), {"t": 1}, "a", "af_a")


@pytest.mark.parametrize("kind", ["directory", "link to nothing"])
def test_an_index_that_is_not_a_readable_file_is_refused_never_read_as_the_older_layout(tmp_path, kind):
    _container(tmp_path)
    index = tmp_path / voice_index.INDEX_FILE
    index.unlink()
    if kind == "directory":
        index.mkdir()
    else:
        index.symlink_to(tmp_path / "nowhere.json")
    with pytest.raises(RuntimeError, match="is not a file .*: it cannot be read"):
        voice_index.index_of(tmp_path)


@pytest.mark.parametrize("kind", ["missing", "a directory"])
def test_a_voice_whose_named_lexicon_is_not_a_file_is_neither_listed_nor_spoken(tmp_path, kind):
    entries = [{"id": "af_a", "key": "af_a", "shape": [ROWS, 1, WIDTH], "dtype": "float32", "espeak": "en-us",
                "lexicon": "modules/g2p/missing_lexicon.txt.gz"}]
    _container(tmp_path, entries=entries)
    if kind == "a directory":
        (tmp_path / "modules" / "g2p" / "missing_lexicon.txt.gz").mkdir()
    with pytest.raises(RuntimeError, match="names the lexicon of voice 'af_a' as .*missing_lexicon.txt.gz, which"):
        audio_utils.voice_listing(tmp_path, {})


def test_a_lexicon_word_with_no_pronunciation_is_refused_and_never_cached(tmp_path):
    lex = tmp_path / "en_lexicon.txt"
    lex.write_text("tomato\ttəmeɪtoʊ\nsilent\t \n", encoding="utf-8")
    g2p._RUNNER_CACHE.clear()
    for _ in range(2):
        with pytest.raises(ValueError, match="gives the word 'silent' no pronunciation"):
            g2p.load_runner(str(tmp_path), lex)
    assert str(lex) not in g2p._RUNNER_CACHE


def test_an_index_and_a_file_that_disagree_on_a_voice_s_dtype_are_refused(tmp_path):
    from neurobrix.pytorch.core.io import constants_file
    entries = [{"id": "af_a", "key": "af_a", "shape": [ROWS, 1, WIDTH], "dtype": "float16", "espeak": "en-us",
                "lexicon": None}]
    index = voice_index.index_of(_container(tmp_path, entries=entries))
    with pytest.raises(RuntimeError, match=r"says voice 'af_a' is float16 .* stores 'af_a' as float32"):
        index.stored("af_a", constants_file.read_stored_constants)


def test_the_triton_branch_refuses_a_voice_stored_in_a_dtype_numpy_lacks():
    from neurobrix.triton import audio_frontend
    assert audio_frontend._numpy_dtype_of_voice("af_a", "float32") == np.float32
    with pytest.raises(RuntimeError, match="voice 'af_a' is stored as bfloat16"):
        audio_frontend._numpy_dtype_of_voice("af_a", "bfloat16")


def test_one_voice_reads_its_own_bytes_alone(tmp_path):
    from neurobrix.pytorch.core.io import constants_file
    index = voice_index.index_of(_container(tmp_path))
    asked = []

    def read(path, keys):
        asked.append(list(keys))
        return constants_file.read_stored_constants(path, keys)
    raw, dtype, shape = index.stored("bf_b", read)
    assert asked == [["bf_b"]] and len(raw) == ROWS * WIDTH * 4 and (dtype, shape) == ("float32", (ROWS, 1, WIDTH))


def test_an_index_and_a_file_that_disagree_on_a_voice_s_shape_are_refused(tmp_path):
    from neurobrix.pytorch.core.io import constants_file
    entries = [{"id": "af_a", "key": "af_a", "shape": [ROWS, WIDTH], "dtype": "float32", "espeak": "en-us",
                "lexicon": None}]
    index = voice_index.index_of(_container(tmp_path, entries=entries))
    with pytest.raises(RuntimeError, match=r"says voice 'af_a' is float32 \[5, 8\] and voices.safetensors stores "
                                           r"'af_a' as float32 \[5, 1, 8\]"):
        index.stored("af_a", constants_file.read_stored_constants)


@pytest.mark.parametrize("speaker,row", [("bf_b", 3), ("af_a", 99)])
def test_each_branch_binds_the_voice_s_own_row(tmp_path, monkeypatch, speaker, row):
    """The voice's row for the phoneme count (the last row past its end), split into decoder and predictor styles:
    the same values on both branches, from the index's file."""
    import torch
    from nbxtensor import Tensor
    from neurobrix.pytorch.core import audio_frontend as pt
    from neurobrix.triton import audio_frontend as tr
    _container(tmp_path)
    want = _voice(VOICES[speaker])[min(row, ROWS - 1)]
    e = _engine(tmp_path, speaker=speaker)
    pt._load_voicepack(e, row, "cpu")
    got = torch.cat([e.ctx.variable_resolver.resolved["decoder_style"],
                     e.ctx.variable_resolver.resolved["predictor_style"]], dim=-1).numpy()
    assert np.array_equal(got, want)
    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(lambda a, dtype=None, device=None: np.array(a)))
    monkeypatch.setattr(tr, "_set_device_for", lambda ctx: None)
    e = _engine(tmp_path, speaker=speaker)
    tr._load_voicepack_np(e, row)
    got = np.concatenate([e.ctx.variable_resolver.resolved["decoder_style"],
                          e.ctx.variable_resolver.resolved["predictor_style"]], axis=-1)
    assert np.array_equal(got, want)


def test_a_client_is_shown_the_voices_their_languages_and_the_default(tmp_path):
    """`neurobrix inspect --json` and `GET /v1/audio/voices` show the index's voices, their languages and the default
    (the container's declared voice first); the older layout shows its voice ids; a model without voices shows none."""
    _container(tmp_path)
    got = audio_utils.voice_listing(tmp_path, {})
    assert got["default"] == "af_a" and [v["id"] for v in got["voices"]] == sorted(VOICES)
    assert got["voices"][1] == {"id": "bf_b", "language": "en-gb", "espeak": "en-gb", "gender": "f"}
    assert audio_utils.voice_listing(tmp_path, {"voice": "ff_c"})["default"] == "ff_c"
    assert audio_utils.voice_listing(tmp_path / "no_voices", {}) is None


def test_the_voices_route_answers_the_served_model_s_voices(tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    _container(tmp_path)
    package = SimpleNamespace(cache_path=tmp_path, defaults={})
    door = SimpleNamespace(daemon=SimpleNamespace(served_package=lambda: package, served_name=lambda: "voiced"))
    body = routes.audio_voices(door)
    assert body["object"] == "list" and body["default"] == "af_a"
    assert [v["id"] for v in body["data"]] == sorted(VOICES) and body["data"][0]["object"] == "voice"
    package.cache_path = tmp_path / "no_voices"
    with pytest.raises(errors.ApiError, match="voiced ships no voices"):
        routes.audio_voices(door)


def test_inspect_json_carries_the_voices(tmp_path, monkeypatch):
    from neurobrix.cli.commands import info
    _container(tmp_path)
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"voice": "bf_b"}))
    emitted = {}

    class _Container:
        cache_path = tmp_path

        @classmethod
        def load(cls, path):
            return cls()

        def get_manifest(self):
            return {"model_name": "voiced"}

        def list_components(self):
            return []
    import neurobrix.cli.json_out as json_out
    monkeypatch.setattr(json_out, "emit", lambda kind, payload: emitted.update(payload))
    info._emit_inspect_json(_Container, tmp_path)
    assert emitted["voices"]["default"] == "bf_b" and len(emitted["voices"]["voices"]) == len(VOICES)


def test_a_voices_folder_with_neither_an_index_nor_a_voice_file_lists_no_voices(tmp_path):
    """An empty voices folder is a model that ships no voices: the listing is None and the route answers no_voices,
    never an empty list; a folder of voice files still lists them."""
    from neurobrix.serving.openai_api import errors, routes
    (tmp_path / "modules" / "voices").mkdir(parents=True)
    assert audio_utils.voice_listing(tmp_path, {}) is None
    package = SimpleNamespace(cache_path=tmp_path, defaults={})
    door = SimpleNamespace(daemon=SimpleNamespace(served_package=lambda: package, served_name=lambda: "voiced"))
    with pytest.raises(errors.ApiError, match="voiced ships no voices"):
        routes.audio_voices(door)
    (tmp_path / "modules" / "voices" / "x_one.pt").write_bytes(b"")
    assert audio_utils.voice_listing(tmp_path, {}) == {"default": None, "voices": [{"id": "x_one"}]}


def test_a_declared_default_voice_the_index_does_not_list_is_refused_never_advertised(tmp_path):
    _container(tmp_path)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: runtime/defaults.json declares voice 'zz_gone' as the "
                                           "default, and the voice index lists no such voice"):
        audio_utils.voice_listing(tmp_path, {"voice": "zz_gone"})
    assert audio_utils.voice_listing(tmp_path, {"voice": "bf_b"})["default"] == "bf_b"     # a listed one still wins


def test_a_voice_of_another_language_is_refused_even_with_a_lexicon_while_the_front_end_reads_english(tmp_path):
    """A lexicon alone does not make the English normaliser and spelling fallbacks read French; both English accents
    are read as before."""
    entries = [{"id": v, "key": v, "shape": [ROWS, 1, WIDTH], "dtype": "float32", "espeak": esp,
                "lexicon": "modules/g2p/en_lexicon.txt.gz"} for v, esp in (("af_a", "en-us"), ("ff_c", "fr-fr"))]
    entries.append({**entries[0], "id": "bf_b", "key": "bf_b", "espeak": "en-gb",
                    "lexicon": "modules/g2p/en-gb_lexicon.txt.gz"})
    _container(tmp_path, entries=entries)
    g2p._RUNNER_CACHE.clear()
    vocab = {ch: i + 1 for i, ch in enumerate(sorted(set("tomeɪɾoʊtəmɑːtəʊ")))}
    with pytest.raises(RuntimeError, match="voice 'ff_c' speaks fr-fr, and this engine's text front end"):
        g2p.phoneme_ids("tomato", str(tmp_path), vocab, "a", "ff_c")
    assert g2p.phoneme_ids("tomato", str(tmp_path), vocab, "a", "af_a")[0] == "tomeɪɾoʊ"
    assert g2p.phoneme_ids("tomato", str(tmp_path), vocab, "a", "bf_b")[0] == "təmɑːtəʊ"


def test_a_word_with_accented_letters_is_looked_up_whole_never_in_fragments():
    runner = g2p.G2P({"été": "ete", "fox": "fˈɑːks", "cafe": "kæfˈeɪ", "resume": "ɹɪzˈuːm", "rose": "ɹˈoʊz"})
    assert runner.convert("été, fox.") == "ete, fˈɑːks."
    # An accent the lexicon does not spell is refused, never stripped: stripped, resume-with-acutes and rose-with-acute
    # would be read as the different words the lexicon holds (the verb, the flower), with no error.
    for word in ("café", "résumé", "rosé"):
        with pytest.raises(ValueError, match=r"ZERO FALLBACK: the word '%s' is not in the pronunciation" % word):
            runner.convert(word)
    assert runner.convert("Don't fox-trot it's") == "dɑːnt fˈɑːkstɹɑːt ɪts"                   # English as before


def _outside_by_link(root):
    (root.parent / "elsewhere.txt.gz").write_bytes(b"")
    (root / "modules" / "g2p" / "linked.txt.gz").symlink_to(root.parent / "elsewhere.txt.gz")
    return {"lexicon": "modules/g2p/linked.txt.gz"}


@pytest.mark.parametrize("named", [
    {"lexicon": "../elsewhere.txt.gz"},
    {"lexicon": "/etc/hosts"},
    "link",
    {"file": "../../../elsewhere.safetensors"},
    {"file": "/etc/hosts"},
])
def test_an_index_naming_a_path_outside_the_container_is_refused(tmp_path, named):
    root = tmp_path / "container"
    _container(root)
    if named == "link":
        named = _outside_by_link(root)
    data = json.loads((root / voice_index.INDEX_FILE).read_text())
    if "file" in named:
        data["file"] = named["file"]
    else:
        data["entries"][0]["lexicon"] = named["lexicon"]
    (root / voice_index.INDEX_FILE).write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="which resolves outside the container"):
        voice_index.index_of(root)


@pytest.mark.parametrize("shape", [[ROWS, 1, 1, WIDTH], [ROWS, 2, WIDTH // 2], []])
def test_a_voice_in_a_layout_no_loader_binds_is_refused_before_its_bytes_are_read(tmp_path, shape):
    entries = [{"id": "af_a", "key": "af_a", "shape": shape, "dtype": "float32", "espeak": "en-us", "lexicon": None}]
    index = voice_index.index_of(_container(tmp_path, entries=entries))
    read = []
    with pytest.raises(RuntimeError, match=r"says voice 'af_a' is \[.*\], a layout no loader binds"):
        index.stored("af_a", lambda path, keys: read.append(keys))
    assert read == []


def test_an_index_naming_a_voices_file_the_container_lacks_is_refused_before_any_listing(tmp_path):
    from neurobrix.serving.openai_api import routes
    _container(tmp_path, index_extra={"file": "absent.safetensors"})
    package = SimpleNamespace(cache_path=tmp_path, defaults={})
    door = SimpleNamespace(daemon=SimpleNamespace(served_package=lambda: package, served_name=lambda: "voiced"))
    for listing in (lambda: voice_index.index_of(tmp_path), lambda: audio_utils.voice_listing(tmp_path, {}),
                    lambda: routes.audio_voices(door)):
        with pytest.raises(RuntimeError, match="names the voices file 'absent.safetensors', which the container does "
                                               "not hold"):
            listing()
