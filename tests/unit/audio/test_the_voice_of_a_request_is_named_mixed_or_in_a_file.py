"""The voice of a request (`core/module/audio/spoken_voice`): one of the container's, one in a file, or the mean of
several, as its creator takes them (hexgrad/kokoro `kokoro/pipeline.py` `load_voice`: `torch.mean(torch.stack(...), 0)`)."""
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from neurobrix.core.module.audio import spoken_voice as brick
from neurobrix.core.module.audio.voice_index import VoiceEntry, VoiceIndex

torch = pytest.importorskip("torch")
RNG = np.random.default_rng(3)
TABLES = {name: RNG.standard_normal((5, 1, 8)).astype(np.float32) for name in ("a", "b", "c")}


def _safetensors(path, dtype="F32", **tables):
    header, body = {}, b""
    for name, table in tables.items():
        raw = table.tobytes()
        header[name] = {"dtype": dtype, "shape": list(table.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + body)
    return path


@pytest.fixture
def index(tmp_path):
    entries = {name: VoiceEntry(name, name, (5, 1, 8), "float32", "en-us", "English", "a") for name in TABLES}
    return VoiceIndex(tmp_path, _safetensors(tmp_path / "voices.safetensors", **TABLES), "a", entries)


@pytest.fixture(params=["pytorch", "triton"])
def readers(request):
    if request.param == "pytorch":
        from neurobrix.pytorch.core.io.constants_file import read_pickled_tensors, read_stored_constants
    else:
        from nbxtensor.io import read_pickled_tensors, read_stored_constants
    return read_stored_constants, read_pickled_tensors


def test_a_voice_of_the_container_is_its_own_table(index, readers):
    voice = brick.voice_asked("b", index, *readers)
    assert np.array_equal(voice.table, TABLES["b"][:, 0]) and voice.first is index.entries["b"]
    assert np.array_equal(voice.style(3), TABLES["b"][2]) and voice.style(5).shape == (1, 8)
    with pytest.raises(RuntimeError, match="'b' holds the styles of 5 phonemes at most and this segment has 6"):
        voice.style(6)
    with pytest.raises(RuntimeError, match="lists no such voice"):
        brick.voice_asked("a,z", index, *readers)


@pytest.mark.parametrize("asked", ["a,b", "a, b,c", "a,a,b", "c,c", "a,b,c,a,b,c,a"])
def test_a_mix_is_the_mean_its_creator_takes_bit_for_bit(index, readers, asked):
    names = [name.strip() for name in asked.split(",")]
    want = torch.mean(torch.stack([torch.from_numpy(TABLES[name]) for name in names]), dim=0).numpy()
    voice = brick.voice_asked(asked, index, *readers)
    assert voice.table.dtype == np.float32 and np.array_equal(voice.table, want[:, 0])
    assert voice.first is index.entries[names[0]] and voice.name == asked


@pytest.mark.parametrize("suffix", [".pt", ".PT", ".safetensors"])
@pytest.mark.parametrize("shape", [(5, 8), (5, 1, 8)])
def test_a_voice_in_a_file_is_read_as_one_of_the_container_s(index, readers, tmp_path, suffix, shape):
    table = RNG.standard_normal(shape).astype(np.float32)
    path = tmp_path / f"my voice{suffix}"                                 # a space in the path of a file
    if suffix == ".safetensors":
        _safetensors(path, anything=table)
    else:
        torch.save(torch.from_numpy(table), path)
    voice = brick.voice_asked(str(path), index, *readers)
    assert np.array_equal(voice.table, table.reshape(5, 8)) and voice.first is None
    plain = path.rename(tmp_path / f"mine{suffix}")
    mixed = brick.voice_asked(f"a,{plain}", index, *readers)
    want = torch.mean(torch.stack([torch.from_numpy(TABLES["a"][:, 0]), torch.from_numpy(table.reshape(5, 8))]), dim=0)
    assert np.array_equal(mixed.table, want.numpy()) and mixed.first is index.entries["a"]
    assert brick.voice_asked(f"{plain},a", index, *readers).first is None


@pytest.mark.parametrize("saved, said", [
    (torch.zeros(5, 7), r"\[5, 7\]; a voice of this model is \[phonemes, 8\]"), (torch.zeros(5, 2, 8), r"\[5, 2, 8\]"),
    (torch.zeros(8), r"is \[8\]"), (torch.zeros(0, 8), r"is \[0, 8\]"), (torch.zeros(1, 1, 5, 8), r"\[1, 1, 5, 8\]"),
    ({"x": torch.zeros(5, 8), "y": torch.zeros(5, 8)}, "holds 2 tensors"), (torch.zeros(5, 8, dtype=torch.int64), "stored as int64"),
    (torch.zeros(5, 8, dtype=torch.bfloat16), "stored as bfloat16"), (Path("x"), "is no voice"), ([1.0], "is no voice")])
def test_a_file_that_is_no_voice_of_this_model_is_refused_by_name(index, readers, tmp_path, saved, said):
    path = tmp_path / "mine.pt"
    torch.save(saved, path)
    with pytest.raises(RuntimeError, match=said):
        brick.voice_asked(str(path), index, *readers)


def test_a_file_that_would_run_something_runs_nothing(index, readers, tmp_path):
    ran = tmp_path / "ran"

    class Runs:
        def __reduce__(self):
            return Path.touch, (ran,)
    torch.save(Runs(), tmp_path / "bad.pt")
    with pytest.raises(RuntimeError, match="is no voice"):
        brick.voice_asked(str(tmp_path / "bad.pt"), index, *readers)
    assert not ran.exists()


def test_what_names_no_voice_is_refused(index, readers, tmp_path):
    (tmp_path / "junk.safetensors").write_bytes(b"\xff" * 40)
    (tmp_path / "short.safetensors").write_bytes(b"ab")
    for asked, said in (("nowhere.pt", "no such file"), (str(tmp_path / "junk.safetensors"), "is no voice"),
                        (str(tmp_path / "short.safetensors"), "is no voice"), ("a,,b", "has no name"), ("a,", "has no name")):
        with pytest.raises(RuntimeError, match=said):
            brick.voice_asked(asked, index, *readers)
    longer = _safetensors(tmp_path / "longer.safetensors", v=np.zeros((9, 8), np.float32))
    with pytest.raises(RuntimeError, match=r"one size: 'a' is \[5, 8\], .*longer.safetensors' is \[9, 8\]"):
        brick.voice_asked(f"a,{longer}", index, *readers)


def test_a_comma_always_separates_two_voices(tmp_path, monkeypatch):
    """The creator's `load_voice` splits its text at every comma, whatever files are there: no file is looked for."""
    from neurobrix.core.module.audio.spoken_voice import from_anywhere, voices_named
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a,b.pt").write_bytes(b"")
    assert voices_named("a,b.pt") == ["a", "b.pt"] and from_anywhere("a, b.pt") == f"a,{(tmp_path / 'b.pt').resolve()}"
    (tmp_path / "in,side").mkdir()
    monkeypatch.chdir(tmp_path / "in,side")
    with pytest.raises(RuntimeError, match="a comma separates two voices"):
        from_anywhere("b.pt")
