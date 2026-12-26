"""A multi-voice container keeps every voice in ONE safetensors file described by `modules/voices/index.json`
(`core/module/audio/voice_index`): both branches list, choose and read the voices from it, and each entry says which
language its voice speaks. A container without an index holds no voice."""
from __future__ import annotations

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow import audio_utils
from neurobrix.core.module.audio import voice_index

VOICES = {"af_a": 0.25, "bf_b": 0.5, "ff_c": 0.75}       # id -> the value its rows hold (row r adds r)
ROWS, WIDTH = 5, 8


def _voice(fill: float) -> np.ndarray:
    return (np.arange(ROWS, dtype=np.float32)[:, None, None] + fill + np.zeros((ROWS, 1, WIDTH), np.float32))


def _container(root, *, default="af_a", entries=None, index_extra=None):
    """A container holding the voices in one file, its index."""
    vdir = root / "modules" / "voices"
    vdir.mkdir(parents=True)
    header, body = {"__metadata__": {"format": "nbx-module-tensors", "module": "voices"}}, b""
    for vid, fill in VOICES.items():
        raw = _voice(fill).tobytes()
        header[vid] = {"dtype": "F32", "shape": [ROWS, 1, WIDTH], "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(header).encode()
    (vdir / "voices.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + body)
    esp = {"af_a": "en-us", "bf_b": "en-gb", "ff_c": "fr-fr"}
    index = {"format": "nbx-module-tensors", "version": "1", "module": "voices", "file": "voices.safetensors",
             "default": default,
             "entries": entries if entries is not None else [
                 {"id": v, "key": v, "source": f"voices/{v}.pt", "shape": [ROWS, 1, WIDTH], "dtype": "float32",
                  "language": esp[v], "lang_code": v[0], "espeak": esp[v], "gender": "f"}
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
    assert (index.entry("bf_b").lang_code, index.entry("bf_b").language) == ("b", "en-gb")
    assert voice_index.index_of(tmp_path / "elsewhere") is None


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
    ({"entries": [{"id": "af_a", "key": "af_a", "shape": [ROWS, WIDTH], "dtype": "float32", "espeak": "en-us",
                   "language": "American English"}]}, r"lists an entry without \['lang_code'\]"),
    ({"entries": [{"id": "af_a", "key": "af_a", "shape": [1], "dtype": "float32", "espeak": "en-us",
                "language": "American English", "lang_code": "a"}] * 2},
     "lists voice 'af_a' twice"),
    ({"index_extra": {"version": None}}, "is version None; this engine reads version '1'"),
    ({"index_extra": {"version": "2"}}, "is version '2'; this engine reads version '1'"),
    ({"entries": [{"id": "af_a", "key": "af_a", "shape": [ROWS, 1.5, WIDTH], "dtype": "float32", "espeak": "en-us",
                   "language": "American English", "lang_code": "a"}]}, "every dimension must be an integer"),
    ({"entries": [{"id": "af_a", "key": "af_a", "shape": [ROWS, True, WIDTH], "dtype": "float32", "espeak": "en-us",
                   "language": "American English", "lang_code": "a"}]}, "every dimension must be an integer"),
])
def test_a_malformed_index_is_refused_by_name(tmp_path, change, match):
    _container(tmp_path, **change)
    with pytest.raises(RuntimeError, match=match):
        voice_index.index_of(tmp_path)


def test_an_unknown_voice_is_refused_never_substituted(tmp_path):
    index = voice_index.index_of(_container(tmp_path))
    with pytest.raises(RuntimeError, match="lists no such voice. Available voices: af_a, bf_b, ff_c"):
        index.entry("af_heartless")


@pytest.mark.parametrize("kind", ["directory", "link to nothing"])
def test_an_index_that_is_not_a_readable_file_is_refused_never_read_as_no_voice(tmp_path, kind):
    _container(tmp_path)
    index = tmp_path / voice_index.INDEX_FILE
    index.unlink()
    if kind == "directory":
        index.mkdir()
    else:
        index.symlink_to(tmp_path / "nowhere.json")
    with pytest.raises(RuntimeError, match="is not a file .*: it cannot be read"):
        voice_index.index_of(tmp_path)


def test_an_index_and_a_file_that_disagree_on_a_voice_s_dtype_are_refused(tmp_path):
    from neurobrix.pytorch.core.io import constants_file
    entries = [{"id": "af_a", "key": "af_a", "shape": [ROWS, 1, WIDTH], "dtype": "float16", "espeak": "en-us",
                "language": "American English", "lang_code": "a"}]
    index = voice_index.index_of(_container(tmp_path, entries=entries))
    with pytest.raises(RuntimeError, match=r"says voice 'af_a' is float16 .* stores 'af_a' as float32"):
        index.stored("af_a", constants_file.read_stored_constants)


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
                "language": "American English", "lang_code": "a"}]
    index = voice_index.index_of(_container(tmp_path, entries=entries))
    with pytest.raises(RuntimeError, match=r"says voice 'af_a' is float32 \[5, 8\] and voices.safetensors stores "
                                           r"'af_a' as float32 \[5, 1, 8\]"):
        index.stored("af_a", constants_file.read_stored_constants)


def test_a_client_is_shown_the_voices_their_languages_and_the_default(tmp_path):
    """`neurobrix inspect --json` and `GET /v1/audio/voices` show the index's voices, their languages and the default
    (the container's declared voice first); a model without voices shows none."""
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
    (tmp_path / "topology.json").write_text(json.dumps({"flow": {"type": "tts_llm"}, "components": {}}))
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"voice": "bf_b"}))
    emitted = {}

    class _Container:
        cache_path = tmp_path
        has_preloaded_plan_metadata = False

        @classmethod
        def load(cls, path):
            return cls()

        def get_manifest(self):
            return {"license": "apache-2.0", "model_name": "voiced", "nbx_container_version": "0.2", "family": "tts"}

        def list_components(self):
            return []
    import neurobrix.cli.json_out as json_out
    monkeypatch.setattr(json_out, "emit", lambda kind, payload: emitted.update(payload))
    info._emit_inspect_json(_Container, tmp_path)
    assert emitted["voices"]["default"] == "bf_b" and len(emitted["voices"]["voices"]) == len(VOICES)


def test_a_voices_folder_without_an_index_holds_no_voice(tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    (tmp_path / "modules" / "voices").mkdir(parents=True)
    (tmp_path / "modules" / "voices" / "x_one.pt").write_bytes(b"")
    assert audio_utils.voice_listing(tmp_path, {}) is None and not audio_utils.has_shipped_voicepack(tmp_path)
    package = SimpleNamespace(cache_path=tmp_path, defaults={})
    door = SimpleNamespace(daemon=SimpleNamespace(served_package=lambda: package, served_name=lambda: "voiced"))
    with pytest.raises(errors.ApiError, match="voiced ships no voices"):
        routes.audio_voices(door)


def test_a_request_chooses_only_where_no_default_is_declared(tmp_path):
    assert audio_utils.voices_to_choose(_container(tmp_path / "a", default=None), {}) == sorted(VOICES)
    assert audio_utils.voices_to_choose(_container(tmp_path / "b"), {}) == []
    assert audio_utils.voices_to_choose(tmp_path / "a", {"voice": "bf_b"}) == []


def test_a_declared_default_voice_the_index_does_not_list_is_refused_never_advertised(tmp_path):
    _container(tmp_path)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: runtime/defaults.json declares voice 'zz_gone' as the "
                                           "default, and the voice index lists no such voice"):
        audio_utils.voice_listing(tmp_path, {"voice": "zz_gone"})
    assert audio_utils.voice_listing(tmp_path, {"voice": "bf_b"})["default"] == "bf_b"     # a listed one still wins


@pytest.mark.parametrize("named", ["../../../elsewhere.safetensors", "/etc/hosts", "linked.safetensors"])
def test_an_index_naming_a_path_outside_the_container_is_refused(tmp_path, named):
    root = _container(tmp_path / "container", index_extra={"file": named})
    (tmp_path / "elsewhere.safetensors").write_bytes(b"")
    (root / "modules" / "voices" / "linked.safetensors").symlink_to(tmp_path / "elsewhere.safetensors")
    with pytest.raises(RuntimeError, match="which resolves outside the container"):
        voice_index.index_of(root)


@pytest.mark.parametrize("shape", [[ROWS, 1, 1, WIDTH], [ROWS, 2, WIDTH // 2], [WIDTH], []])
def test_a_voice_in_a_layout_no_loader_binds_is_refused_before_its_bytes_are_read(tmp_path, shape):
    entries = [{"id": "af_a", "key": "af_a", "shape": shape, "dtype": "float32", "espeak": "en-us",
                "language": "American English", "lang_code": "a"}]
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
