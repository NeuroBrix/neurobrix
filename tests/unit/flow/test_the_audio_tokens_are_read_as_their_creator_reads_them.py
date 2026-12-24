"""A container that writes its speech as audio tokens is decoded as its creator decodes it, on both branches.

The layout of a frame, the size of the codec's table, the window and the samples kept are facts of the codec's stage
(`audio_codes`). The creator's own loop is written here from its source (canopyai/Orpheus-TTS, `decoder.py` L16-L110)
and the engine's reading is held to it, token by token. No card, no model."""
import copy
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.audio_utils import audio_code_windows, audio_token_codec

START, SIZE = 128266, 4096
CODES = {"codebook_size": SIZE, "layout": {"c0": [0], "c1": [1, 4], "c2": [2, 3, 5, 6]}, "window_frames": 4,
         "keep_samples": [2048, 4096]}


def speaking_package(codes=CODES, **defaults):
    return SimpleNamespace(
        defaults={"audio_output_type": "snac_codec", "audio_token_start": START, **defaults},
        topology={"flow": {"audio": {"stages": [{"component": "model", "execution": "autoregressive"},
                                                {"component": "codec.decoder", "execution": "forward",
                                                 "audio_codes": copy.deepcopy(codes)}]}}},
        manifest={"model_name": "speaker"})


def codec_of(pkg, components=("model", "codec.decoder")):
    return audio_token_codec(pkg.defaults, pkg.topology, components, "speaker")


def creator_windows(ids):
    """`tokens_decoder` and `convert_to_audio` of the creator, its string tokens written `<custom_token_{id - 128256}>`."""
    buffer, count, out = [], 0, []
    for token_id in ids:
        code = token_id - 128256 - 10 - ((count % 7) * 4096)
        if code > 0:
            buffer.append(code)
            count += 1
            if count % 7 == 0 and count > 27:
                multiframe = buffer[-28:]
                c0, c1, c2 = [], [], []
                for j in range(4):
                    i = 7 * j
                    c0 += [multiframe[i]]
                    c1 += [multiframe[i + 1], multiframe[i + 4]]
                    c2 += [multiframe[i + 2], multiframe[i + 3], multiframe[i + 5], multiframe[i + 6]]
                if any(c < 0 or c > 4096 for c in c0 + c1 + c2):
                    continue
                out.append({"c0": c0, "c1": c1, "c2": c2})
    return out


def stream(frames, rng):
    return [START + p * SIZE + rng.randint(1, SIZE - 1) for _ in range(frames) for p in range(7)]


@pytest.mark.parametrize("frames", [0, 3, 4, 5, 12])
def test_a_well_formed_stream_gives_the_creator_s_windows(frames):
    ids = stream(frames, random.Random(frames))
    got = audio_code_windows(ids, codec_of(speaking_package()))
    assert got == creator_windows(ids)
    assert len(got) == max(0, frames - 3)


def test_a_dropped_token_moves_the_place_of_those_after_it():
    """A code of zero, or a text id, in the middle: the creator drops it and counts the kept tokens alone."""
    rng, codec = random.Random(1), codec_of(speaking_package())
    for bad in (START + 3 * SIZE, 17, 128258):       # a zero at its place, a text id, the end of speech
        ids = stream(12, rng)
        ids[10] = bad
        got = audio_code_windows(ids, codec)
        assert got == creator_windows(ids)
        assert got == audio_code_windows(ids[:10] + ids[11:], codec)


def test_a_window_with_a_code_past_the_table_is_left_and_the_stream_goes_on():
    ids = stream(12, random.Random(2))
    ids[7 * 5] = START + SIZE + 1                    # frame 5, place 0: a code of 4097
    got = audio_code_windows(ids, codec_of(speaking_package()))
    assert got == creator_windows(ids)
    assert len(got) == 9 - 4, "the four windows that hold frame 5 are not decoded, the five others are"


def test_the_code_equal_to_the_table_s_size_is_refused_by_name():
    ids = stream(6, random.Random(3))
    ids[7 * 5] = START + SIZE
    with pytest.raises(RuntimeError, match="audio code 4096, one past the codec's 4096 rows"):
        audio_code_windows(ids, codec_of(speaking_package()))


def test_a_model_that_writes_no_audio_token_has_no_codec():
    assert audio_token_codec({}, {"flow": {}}, [], "text") is None


def test_an_output_type_outside_the_contract_is_refused_and_never_silent():
    with pytest.raises(ContractRefusal, match="'audio_output_type' = 'snac_tokens' is outside"):
        codec_of(speaking_package(audio_output_type="snac_tokens"))


@pytest.mark.parametrize("key", sorted(CODES))
def test_a_fact_of_the_codec_absent_is_refused_by_name(key):
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        codec_of(speaking_package({k: v for k, v in CODES.items() if k != key}))


def test_the_first_audio_token_absent_is_refused_by_name():
    pkg = speaking_package()
    del pkg.defaults["audio_token_start"]
    with pytest.raises(ContractRefusal, match="has no 'audio_token_start'"):
        codec_of(pkg)


@pytest.mark.parametrize("change,said", [
    ({"layout": {"c0": [0], "c1": [1, 4], "c2": [2, 3, 6]}}, "each place of a frame"),
    ({"layout": {"c0": [0], "c1": [1, 1], "c2": [2]}}, "each place of a frame"),
    ({"layout": {}}, "each place of a frame"),
    ({"keep_samples": [4096, 2048]}, "impossible window"), ({"keep_samples": [2048]}, "impossible window"),
    ({"window_frames": 0}, "impossible window"), ({"codebook_size": 0}, "impossible window")])
def test_an_impossible_fact_is_refused(change, said):
    with pytest.raises(RuntimeError, match=said):
        codec_of(speaking_package({**CODES, **change}))


def test_the_codec_is_the_container_s_own_and_exactly_one():
    pkg = speaking_package()
    with pytest.raises(RuntimeError, match="carries no 'codec.decoder' component.*Remedy"):
        codec_of(pkg, components=("model",))
    stages = pkg.topology["flow"]["audio"]["stages"]
    stages.append(dict(stages[1]))
    with pytest.raises(RuntimeError, match=r"2 stage\(s\) of its flow carry 'audio_codes'"):
        codec_of(pkg)
    del stages[1:]
    with pytest.raises(RuntimeError, match=r"0 stage\(s\)"):
        codec_of(pkg)


# ---- the flows -------------------------------------------------------------------------------------------------

def handler(branch, pkg, monkeypatch):
    """A flow handler over a codec that writes, in ONE reused buffer, its window's number and each sample's place."""
    seen, rv, loaded = [], {}, []
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow import autoregressive as ar
        h, wrap = ar.AutoregressiveHandler.__new__(ar.AutoregressiveHandler), torch.from_numpy
        h._parse_device = lambda: "cpu"
    else:
        from neurobrix.triton.flow import autoregressive as ar
        h, wrap = ar.TritonAutoregressiveHandler.__new__(ar.TritonAutoregressiveHandler), lambda a: a.view(_Host)
        monkeypatch.setattr(ar, "Tensor", SimpleNamespace(from_numpy=lambda a: a))
    buffer = np.zeros((1, 1, 8192), np.float32)

    def execute(name, phase, _):
        assert name == "codec.decoder"
        assert branch == "pytorch" or loaded == ["codec.decoder"], "this branch loads a component before it runs it"
        assert all(rv[k] is rv[f"codec.decoder.{k}"] for k in ("c0", "c1", "c2"))
        seen.append({k: np.asarray(rv[k]) for k in ("c0", "c1", "c2")})
        buffer[:] = np.arange(8192) + 10000 * len(seen)
        rv["codec.decoder.output_0"] = wrap(buffer)

    h.ctx = SimpleNamespace(pkg=pkg, executors={"model": object(), "codec.decoder": object()},
                            variable_resolver=SimpleNamespace(resolved=rv))
    h._ensure_weights_loaded = loaded.append
    h._execute_component = execute
    return h, seen


class _Host(np.ndarray):
    def clone(self):
        return self.copy()

    def narrow(self, dim, start, length):
        dim = dim % self.ndim
        idx = [slice(None)] * self.ndim
        idx[dim] = slice(start, start + length)
        return self[tuple(idx)]


@pytest.fixture(params=["pytorch", "triton"])
def branch(request, monkeypatch):
    if request.param == "triton":
        from neurobrix.triton.flow import autoregressive as ar
        monkeypatch.setattr(ar, "nbxtensor", SimpleNamespace(cat=lambda parts, dim: np.concatenate(parts, axis=dim)))
    return request.param


def test_the_flow_decodes_each_window_and_keeps_its_middle_samples(branch, monkeypatch):
    h, seen = handler(branch, speaking_package(), monkeypatch)
    ids = stream(6, random.Random(4))
    h._decode_audio_tokens(ids)
    assert [{k: v[0].tolist() for k, v in w.items()} for w in seen] == creator_windows(ids)
    wav = np.asarray(h.ctx.variable_resolver.resolved["global.output_audio"])
    want = np.concatenate([np.arange(2048, 4096) + 10000 * n for n in (1, 2, 3)]).astype(np.float32)
    assert wav.shape == (1, 1, 3 * 2048) and np.array_equal(wav[0, 0], want)


def test_a_stream_too_short_to_speak_is_refused(branch, monkeypatch):
    h, seen = handler(branch, speaking_package(), monkeypatch)
    with pytest.raises(RuntimeError, match="hold no window of 4 audio frames"):
        h._decode_audio_tokens(stream(3, random.Random(5)))
    assert not seen


def test_a_text_model_leaves_the_flow_untouched(branch, monkeypatch):
    h, seen = handler(branch, SimpleNamespace(defaults={}, topology={"flow": {}}, manifest={}), monkeypatch)
    h._decode_audio_tokens([1, 2, 3])
    assert not seen and not h.ctx.variable_resolver.resolved


def test_a_text_decode_loads_the_codec_its_stage_names():
    from neurobrix.core.flow.base import UNLOADED_BY_REQUEST
    flow = {**speaking_package().topology["flow"], "type": "autoregressive_generation",
            "order": ["model", "lm_head", "codec.decoder", "tower"],
            "generation": {"type": "autoregressive_text", "lm_component": "model", "head_component": "lm_head"}}
    unloaded = UNLOADED_BY_REQUEST["autoregressive_generation"]
    assert unloaded(flow, "audio", False) == {"tower"}
    del flow["audio"]
    assert unloaded(flow, "audio", False) == {"tower", "codec.decoder"}


def test_the_census_keys_the_codec_at_the_one_extent_of_a_window(monkeypatch):
    """The kernel census read the codec through two functions that are gone; it reads the window the flow runs."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    import derived_census as D
    pkg, plan = speaking_package(), {"components": [{"name": "model"}, {"name": "codec.decoder"}]}
    (_name, low, high, chain), = D.extent_sites("speaker", pkg.topology, pkg.defaults, plan)
    assert (low, high) == (1, 1) and chain(1) == [("codec.decoder", {"c0": [1, 4], "c1": [1, 8], "c2": [1, 16]})]
    assert D.extent_sites("writer", {"flow": {}}, {}, plan) == []
