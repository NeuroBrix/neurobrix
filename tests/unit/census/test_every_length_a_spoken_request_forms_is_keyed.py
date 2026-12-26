"""What a speech model runs beside its decoder is keyed at every length a request gives it: the networks that name the
words of a text, a text spoken in shorter segments than the one it is planned at, the voices it imitates and the sound it
makes, chunk by chunk or code by code. And what every census asks beside a model's own request.

If the code were wrong: a length left at the one the plan is made at, or at the build's, forms one class, and the
comparison with every length one by one fails."""
import collections
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import derived_census as D  # noqa: E402
from tests.unit.census.test_a_length_the_graph_makes_is_keyed_up_to_its_declared_greatest import (  # noqa: E402, F401
    COMP, MODEL, S1, L_, T_, _op, _t, graph, synthetic)


def _inputs(**shapes):
    """A component's graph as far as a site reads it: its inputs, in order."""
    return {"tensors": {f"input::{name}": {"input_name": name, "shape": shape} for name, shape in shapes.items()},
            "input_tensor_ids": [f"input::{name}" for name in shapes]}


def test_a_text_is_keyed_at_every_segment_shorter_than_the_planned_one(synthetic):
    g = graph()
    g["symbolic_context"]["symbols"]["s9"]["constraints"]["max"] = None      # the request bounds the frames
    aligned = "aten.expand::0::out_0"                                        # [1, segment, frames]
    g["tensors"]["over"] = _t([1, 23], sym=[1, S1])
    g["ops"]["over"] = _op("over", "aten::sum", [aligned], ["over"], [T_(aligned), L_([-1])], dim=[-1])
    g["execution_order"].append("over")                                      # its key holds both lengths
    synthetic(g)
    longest, frames = 20, 70                                                 # each crosses a class

    def keys(at, **more):
        got = D.derive_component(MODEL, COMP, "float32", "triton", at, False, 0, 1, 1, collections.Counter(), **more)
        return {(kernel, key) for _uid, kernel, key in got}
    spoken = keys({"s1": longest}, bounded={"s9": frames}, spoken=(longest, lambda n: {"s1": n}))
    one_by_one = set().union(*(keys({"s1": n}, bounded={"s9": frames}) for n in range(1, longest + 1)))
    assert spoken == one_by_one
    assert keys({"s1": longest}, bounded={"s9": frames}) < spoken


def test_a_segment_is_keyed_on_both_sides_of_a_split_step(synthetic, monkeypatch):
    """The keys of the shortest and the longest segment are one, those of the multiples of 16 between them another."""
    from neurobrix.triton import census as triton_census
    synthetic(graph())
    monkeypatch.setattr(triton_census, "split_sizes", lambda: (16,))
    monkeypatch.setattr(D, "_derive_at", lambda model, comp, dtype, mode, symbols, *a, **k: {
        ("op", "matmul", (symbols["s1"] % 16 == 0,))})
    got = D.derive_component(MODEL, COMP, "float32", "triton", {"s1": 33}, False, 0, 1, 1, collections.Counter(),
                             spoken=(33, lambda n: {"s1": n}))
    assert {key for _uid, _kernel, key in got} == {(True,), (False,)}


@pytest.mark.parametrize("decoded", [False, True])
def test_an_extent_is_keyed_on_both_sides_of_a_split_step(monkeypatch, decoded):
    """One key at 1 and at 33, another at the multiples of 16 between them, whether the extent is an input's length or
    the length of the cache one position reads. Red if `derive_extents` reads an extent's keys from the other side."""
    from neurobrix.triton import census as triton_census
    monkeypatch.setattr(triton_census, "split_sizes", lambda: (16,))

    def chain(n):
        return [("lm", {"__decode__": {"len": n, "dtype": "float16"}} if decoded else {"ids": [1, n]})]
    monkeypatch.setattr(D, "extent_sites", lambda *a: [("text", 1, 33, chain)])
    monkeypatch.setattr(D, "plan_tiling", lambda plan, comp: (None, None))
    monkeypatch.setattr(D, "raw_graph", lambda model, comp: {})

    def launches(n, sides, fallen):
        if sides is not None:
            sides.append(fallen)
            return []
        return [("op", "matmul", (n % 16 == 0,))]
    monkeypatch.setattr(D, "derive_component", lambda *a, decode_kv, sides=None, **k: launches(
        decode_kv["len"], sides, ()))                       # the graph's own lengths say nothing of the cache's
    monkeypatch.setattr(D, "run_at_inputs", lambda m, c, d, mo, inputs, *a, sides=None, **k: (launches(
        inputs["ids"][1], sides, (inputs["ids"][1] % 16 == 0,)), None))
    found = D.derive_extents("m", "triton", {}, {}, {"components": [{"name": "lm", "dtype": "float16"}]}, True,
                              (0, 0, 0), {})
    assert {key for _uid, _kernel, key in found} == {(True,), (False,)}


def test_a_walk_gives_one_length_of_every_class_it_met():
    classes = {}
    D.walked_lengths({"n": 20}, lambda at: {("op", "kernel", (at["n"] // 8,))}, "m/c", classes=classes)
    assert {n // 8 for n in classes["n"]} == {0, 1, 2} and len(classes["n"]) == 3


def test_the_statistics_of_a_layer_norm_are_measured_in_the_dtype_the_run_holds_them_in():
    """Its mean and its inverse deviation stay fp32 beside a float16 output, whatever the graph writes of them."""
    from nbxtensor.ops import launch_keys as LK
    from neurobrix.triton import census
    census._bind_target("c4140-4xv100-16GB-nvlink", None)
    shapes = {"y": [4, 8], "mean": [4, 1], "dev": [4, 1]}

    def rows(kind):
        ops = {"o": {"op_type": kind, "output_tensor_ids": list(shapes), "attributes": {"args": [{}, {"value": [8]}]}}}
        got = D._range_measure_rows({"execution_order": ["o"]}, ops, shapes.get, lambda t: LK.DType.float16, None, LK)
        return {key[2] for _uid, _kernel, key in got}
    assert rows("aten::native_layer_norm") == {"fp16", "fp32"}
    assert rows("aten::chunk") == {"fp16"}


def test_the_statistics_of_a_layer_norm_are_measured_at_the_rows_of_its_output():
    """One value for each row of the output, where the graph wrote the statistics at the extent of its build."""
    from nbxtensor.ops import launch_keys as LK
    from neurobrix.triton import census
    census._bind_target("c4140-4xv100-16GB-nvlink", None)
    shapes = {"y": [2, 32760, 1536], "mean": [1, 1170, 1], "dev": [1, 1170, 1]}
    ops = {"o": {"op_type": "aten::native_layer_norm", "output_tensor_ids": list(shapes),
                 "attributes": {"args": [{}, {"value": [1536]}]}}}
    got = D._range_measure_rows({"execution_order": ["o"]}, ops, shapes.get, lambda t: LK.DType.float32, None, LK)
    assert {key for _uid, _kernel, key in got[1:]} == {key for _k, key in LK.row_reduce_launches("amax", 1, 65520, LK.F32)}


def test_the_words_of_a_text_are_named_at_every_count(tmp_path, monkeypatch):
    from neurobrix.core.components import text_to_phonemes
    from neurobrix.core.module.tokenizer import word_pieces
    facts = SimpleNamespace(max_phonemes=5, split_pattern="\n", tagger="tagger", transformer_tagger="transformer")
    monkeypatch.setattr(text_to_phonemes, "front_end_of", lambda topo, root: facts)
    monkeypatch.setattr(word_pieces, "piece_table", lambda path: SimpleNamespace(window=128) if path.parent.name == "transformer" else None)
    monkeypatch.setattr(D, "raw_graph", lambda model, comp: {"tagger": _inputs(rows=[23, 11]), "transformer": _inputs(ids=[1, 64])}[comp])
    topo = {"flow": {"text_front_end": {}}}
    tagger, pieces = D._word_tagger_sites("m", topo, {"tagger", "transformer"}, "ab\nabcdefg")
    assert tagger[1:3] == (1, 7) and tagger[3](4) == [("tagger", {"rows": [4, 11]})]       # its longest part, in characters
    assert pieces[1:3] == (1, 128) and pieces[3](9) == [("transformer", {"ids": [1, 9]})]
    (short,) = D._word_tagger_sites("m", topo, {"tagger"}, "ab")
    assert short[1:3] == (1, 5)                                                            # a segment's words, at most its phonemes
    assert D._word_tagger_sites("m", {"flow": {}}, {"tagger"}, "ab") == []
    plan = {"components": [{"name": "tagger"}]}
    assert [site[:3] for site in D.extent_sites("m", topo, {}, plan, "ab")] == [short[:3]]  # the census walks it


def test_a_next_token_diffusion_is_keyed_at_the_voices_it_reads_and_the_step_it_speaks(monkeypatch):
    from neurobrix.triton.prism import temporal_stream
    from tests.unit.decoder_facts import NEXT_TOKEN_PARTS as PARTS, decoding
    decoder, listener = PARTS["acoustic_tokenizer"], PARTS["semantic_tokenizer"]
    graphs = {PARTS["acoustic_encoder"]: _inputs(audio=[1, 1, 99]), PARTS["acoustic_connector"]: _inputs(x=[1, 7, 64]),
              PARTS["semantic_connector"]: _inputs(x=[1, 7, 128])}
    for name, channels in ((decoder, 64), (listener, 1)):
        for kind in ("first", "next"):
            graphs[f"{name}#stream_{kind}"] = _inputs(chunk=[2, channels, 5], state=[2, 3, 6])
    monkeypatch.setattr(D, "raw_graph", lambda model, comp: graphs[comp])
    monkeypatch.setattr(temporal_stream, "load", lambda root, comp: {"comp": comp, "input": "input::chunk"})
    monkeypatch.setattr(temporal_stream, "output_frames", lambda decl, kind, n: n * (30 if kind == "first" else 32))
    monkeypatch.setattr("neurobrix.core.module.temporal_stream_runner.stream_input", lambda decl: "chunk")
    topo = decoding("next_token_diffusion", "lm")
    script = SimpleNamespace(sounds=SimpleNamespace(shape=(2, 1, 38)), frames=[10, 7])
    step, voices = D._next_token_speech_sites("m", topo, script)
    assert step[1:3] == (1, 1) and step[3](1) == [
        (f"{decoder}#stream_first", {"chunk": [1, 64, 1], "state": [1, 3, 6]}),
        (f"{listener}#stream_first", {"chunk": [1, 1, 30], "state": [1, 3, 6]}),
        (f"{decoder}#stream_next", {"chunk": [1, 64, 1], "state": [1, 3, 6]}),
        (f"{listener}#stream_next", {"chunk": [1, 1, 32], "state": [1, 3, 6]}),
        (PARTS["acoustic_connector"], {"x": [1, 1, 64]}), (PARTS["semantic_connector"], {"x": [1, 1, 128]})]
    assert voices[1:3] == (1, 10)
    assert voices[3](3) == [(PARTS["acoustic_encoder"], {"audio": [2, 1, 12]}), (PARTS["acoustic_connector"], {"x": [2, 3, 64]})]
    assert voices[3](10)[0][1] == {"audio": [2, 1, 38]}                                    # the last row, partly filled
    assert len(D._next_token_speech_sites("m", topo, SimpleNamespace(sounds=None))) == 1    # `--no-voice`


def test_a_speech_token_voice_is_keyed_over_its_reference_and_the_codes_it_says(monkeypatch):
    from neurobrix.core.flow import speech_cfm
    from neurobrix.core.runtime import speech_model
    slots = {k: k for k in ("speaker_encoder", "speech_tokenizer", "flow_encoder", "flow_decoder", "vocoder", "watermark")}
    speech = {"components": slots, "s3gen_reference_max_seconds": 10, "watermark": {"sample_rate": 16000},
              "vocoder": {"up_rate": 2, "mel_bins": 80, "ref_sample_rate": 24000, "ref_hop_length": 480, "sample_rate": 24000,
                          "spk_embed_dim": 192, "finalize": True},
              "speaker_encoder_dsp": {"frame_shift": 10, "n_mels": 81},
              "speech_tokenizer_dsp": {"sample_rate": 16000, "hop_length": 160, "n_mels": 128, "t3_cond_prompt_len": 150},
              "voice_encoder_dsp": {"sample_rate": 16000, "hop_length": 160, "partial_hop_frames": 77, "partial_frames": 160, "n_mels": 40}}
    cond, other = speech_model.COND_ENCODER, "cond_other"
    graphs = {"speaker_encoder": _inputs(mel=[1, 5, 81]), "speech_tokenizer": _inputs(mel=[1, 128, 5], n=[1]),
              "ve": _inputs(mels=[3, 160, 40]), "flow_encoder": _inputs(codes=[1, 5], spk=[1, 192], prompt_feat=[1, 4, 80]),
              "vocoder": _inputs(mel=[1, 80, 5]), "watermark": _inputs(wave=[1, 5]),
              cond: _inputs(speaker_emb=[2, 256], cond_prompt_speech_tokens=[2, 7]), other: _inputs(prompt_ids=[1, 7])}
    monkeypatch.setattr(D, "raw_graph", lambda model, comp: graphs[comp])
    monkeypatch.setattr(speech_cfm, "constant_shapes", lambda root: {"a.prompt_tokens": [1, 260], "a.prompt_feat": [1, 999, 80]})
    monkeypatch.setattr(speech_model, "tts_llm_stages", lambda topo: ({"component": "ve"}, {"component": "lm"}))
    monkeypatch.setattr(speech_model, "of_many_languages", lambda topo: {"models": {"x": {"cond_encoder": other}}})
    sites = {name: (lo, hi, chain) for name, lo, hi, chain in D._speech_leg_sites("m", {"flow": {"speech": speech}}, 1000)}

    def site(name):
        return sites.pop(name)
    lo, hi, chain = site("speaker_encoder reference frames")
    assert (lo, hi) == (1, 1000) and chain(9) == [("speaker_encoder", {"mel": [1, 9, 81]})]
    lo, hi, chain = site("speech_tokenizer sound frames")
    assert (lo, hi) == (1, 4000) and chain(9) == [("speech_tokenizer", {"mel": [1, 128, 9], "n": [1]})]    # 25 codes a second
    lo, hi, chain = site("ve windows")
    assert (lo, hi) == (1, 13) and chain(2) == [("ve", {"mels": [2, 160, 40]})]
    lo, hi, chain = site(f"{cond} prompt codes")
    assert (lo, hi) == (1, 150) and chain(9) == [(cond, {"speaker_emb": [1, 256], "cond_prompt_speech_tokens": [1, 9]})]
    assert site(f"{other} prompt codes")[2](9) == [(other, {"prompt_ids": [1, 9]})]
    lo, hi, chain = site("speech codes")
    assert not sites and (lo, hi) == (2, 1260)                       # the longest voice of the container, then the codes said
    enc, dec, voc, (mark, heard) = chain(300)
    assert enc == ("flow_encoder", {"codes": [1, 300], "spk": [1, 192], "prompt_feat": [1, 520, 80]})
    assert dec == ("flow_decoder", {"x": [2, 80, 600], "mask": [2, 1, 600], "mu": [2, 80, 600], "t": [2], "spks": [2, 80], "cond": [2, 80, 600]})
    assert voc == ("vocoder", {"mel": [1, 80, 80]})
    assert mark == "watermark" and heard({"output_0": [1, 100]}) == {"wave": [1, 67]}
    assert chain(2)[2] == ("vocoder", {"mel": [1, 80, 2]})           # one code of voice, one to say


def test_a_medium_of_an_asked_command_is_a_file_of_its_size(tmp_path):
    from PIL import Image
    assert Image.open(D._stand_in("image:64x48", tmp_path)).size == (64, 48)
    with wave.open(D._stand_in("sound:480@16000", tmp_path)) as sound:
        assert (sound.getnframes(), sound.getframerate(), sound.getnchannels()) == (480, 16000, 1)
        assert any(sound.readframes(480))                            # not silence
    assert D._stand_in("an image:64x48 of words", tmp_path) == "an image:64x48 of words"


def test_every_census_asks_the_commands_of_the_file_beside_the_tool():
    """Each is a command the engine's own parser reads, its media given by their size."""
    from neurobrix.cli import create_parser
    asked = json.loads(D.ASKED.read_text(encoding="utf-8"))
    assert asked and all(asked.values())
    for model, commands in asked.items():
        for command in commands:
            args = create_parser().parse_args(["run", "--model", model, *command])
            media = [v for v in (getattr(args, name, None) for name in ("input_image", "audio", "reference_audio")) if v]
            assert all(str(v).split(":")[0] in ("image", "sound") for v in media), command


def test_the_table_reads_that_file_unless_told_another(monkeypatch):
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "choose", lambda branch: None)
    monkeypatch.setattr(D, "table", lambda a: a.requests)
    said = ["table", "--models", "m", "--hardware", "h", "--table", "v/p", "--logs", "l"]
    assert D.main(said) == str(D.ASKED)
    assert D.main([*said, "--requests", "mine.json"]) == "mine.json"
