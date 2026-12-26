"""What a request or the calibration of a first run changes in a model is keyed, not the one form the census asked with:
a picture and a film of every size, the voice of a vlm that answers aloud at every length, a talker that routes its
tokens to experts, and every width an op's operands arrive at around the fp32 islands a calibration may pin.

Before, a V100 met "no certified setting" on each: a layer norm of 1 032 patches (a second slice of a film), the
projection of a spoken answer, the linear attention and the one-row product of a calibrated component."""
import collections
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import derived_census as D  # noqa: E402
from nbxtensor import DType  # noqa: E402
from nbxtensor.ops import launch_keys as LK  # noqa: E402
from neurobrix.core.module.vision import visual as V  # noqa: E402
from neurobrix.triton import census as _census  # noqa: E402
from tests.unit._compute_kept import set_for_test  # noqa: E402
from tests.unit.census.test_the_derivation_passes_moe_tokens_and_preserves_pythonpath import _write_fake_model  # noqa: E402

F16, F32 = DType.float16, DType.float32
SLICES = {"type": "minicpm_adaptive_slice", "patch_size": 14, "scale_resolution": 448, "image_seq_length": 64, "do_resize": True}
GRID = {"type": "native_patch_grid", "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2, "min_pixels": 56 * 56,
        "max_pixels": 28 * 28 * 64, "pixel_budget_counts_frames": False, "pre_resize": None, "do_resize": True}


@pytest.fixture(autouse=True)
def on_a_v100(monkeypatch):
    from neurobrix.triton.prism.loader import load_profile
    _census._bind_target("c4140-4xv100-16GB-nvlink", None)
    set_for_test(monkeypatch, hardware_profile=load_profile("c4140-4xv100-16GB-nvlink"))


# --- the sizes of a picture and of a film

def _norm(patches):
    return set(LK.layer_norm_launches(patches, 4096, True, True, F32, F32, F32, F32))


def test_a_vision_tower_is_keyed_at_every_number_of_patches_its_preparation_makes(monkeypatch):
    from neurobrix.core.module.vision import visual_facts
    monkeypatch.setattr(visual_facts, "visual_facts", lambda _path, _sense: SLICES)
    monkeypatch.setattr(D, "_visual_pass", lambda _m, _t, _p, one, count, *_a: (
        [("resampler", {"x": [1, one.pixels.shape[1], 4096]})], (count, 4096), {}))
    sites = {name: site for name, *site in D._visual_size_sites("m", {}, {}, ["video"])}
    lo, hi, chain = sites["video: patches of a pass"]
    assert lo <= 1024 < hi and chain.row_axis
    keyed = set().union(*(_norm(chain(n)[0][1]["x"][1]) for n in range(lo, hi + 1)))
    cited = (1536, 4096, True, True, True, *["fp32"] * 6)
    assert cited in {key for _k, key in _norm(1032)} and cited in {key for _k, key in keyed}
    assert cited not in {key for _k, key in _norm(1024)}                       # the one square picture asked before


def test_the_sizes_of_a_slice_are_those_its_preparation_cuts():
    grids = D._prepared_grids(SLICES, "image")
    assert set(grids.values()) == {64}
    for w, h in ((640, 480), (448, 448), (1920, 1080), (300, 2000)):
        wide, high = V._slice_size(w, h, SLICES, True)
        assert any(t == 1 and a * b == high // 14 * (wide // 14) for t, a, b in grids), (w, h)


def test_a_film_is_listed_from_its_fewest_frames_to_the_most_its_creator_keeps(monkeypatch):
    from neurobrix.core.module.vision import video_frames
    monkeypatch.setattr(video_frames, "sampled_frames", lambda film, _facts: range(min(film.count, 20)))
    assert {t for t, _h, _w in D._prepared_grids(GRID, "image")} == {1}
    grids = D._prepared_grids({**GRID, "min_frames": 4}, "video")
    assert {t for t, _h, _w in grids} == {2, 4, 8, 10}
    assert all(places == t * h * w // 4 for (t, h, w), places in grids.items())
    assert all(h * w * 196 <= GRID["max_pixels"] for _t, h, w in grids if min(h, w) > 2)     # one cell high: as is


def test_a_film_resized_twice_has_the_size_of_the_second_resize(monkeypatch):
    from neurobrix.core.module.vision import video_frames
    monkeypatch.setattr(video_frames, "sampled_frames", lambda film, _facts: range(min(film.count, 8)))
    first = {"factor": 28, "min_pixels": 56 * 56, "max_pixels": 28 * 28 * 16, "total_pixels": 28 * 28 * 64}
    once, twice = (D._prepared_grids({**GRID, "pre_resize": one}, "video") for one in (None, first))
    largest = lambda grids, t: max(h * w for t_, h, w in grids if t_ == t and min(h, w) > 2)
    assert largest(once, 4) == 256 and largest(twice, 4) == 64          # 16 squares of 28: the first resize's own budget


def test_a_grid_counts_the_places_of_its_merged_patches_and_one_edge_gives_every_square():
    edge = {"type": "longest_edge_patch_grid", "patch_size": 14, "merge_size": 2, "longest_edge": 84, "do_resize": True}
    assert D._prepared_grids(edge, "image") == {(1, 2 * h, 2 * w): h * w for h in (1, 2, 3) for w in (1, 2, 3)}


@pytest.mark.parametrize("facts,said", [({**SLICES, "do_resize": False}, "do_resize false"), ({"type": "other"}, "are not listed")])
def test_a_preparation_whose_sizes_are_not_known_is_refused(facts, said):
    with pytest.raises(SystemExit, match=said):
        D._prepared_grids(facts, "image")
    assert D._prepared_grids({"type": "fixed_square_vlm"}, "image") == {}


@pytest.mark.parametrize("facts,grid,pixels,places,mask", [
    (SLICES, (1, 24, 43), (1, 1032, 588), [[24, 43]], (1, 1, 1032)),
    (GRID, (3, 4, 6), (72, 1176), [[3, 4, 6]], None),
    ({"type": "longest_edge_patch_grid", "patch_size": 14}, (1, 2, 4), (1, 3, 28, 56), [[28, 56]], None),
    ({"type": "patch_pos_grid", "patch_size": 16, "pooling_kernel_size": 3, "merge_pooled_patches": False}, (1, 1, 2), (1, 2, 768),
     [[[0, 0], [1, 0]]], None),
    ({"type": "patch_pos_grid", "patch_size": 16, "pooling_kernel_size": 3, "merge_pooled_patches": True}, (1, 1, 2), (1, 2, 6912),
     [[[0, 0], [1, 0]]], None)])
def test_a_pass_holds_what_the_preparation_hands_its_tower(facts, grid, pixels, places, mask):
    one = D._grid_pass(facts, grid)
    assert one.pixels.shape == pixels and one.places.tolist() == places
    assert (one.mask.shape if mask else one.mask) == mask


# --- the voice of a vlm

def _slot(**shapes):
    return {"input_tensor_ids": list(shapes), "tensors": {n: {"input_name": n, "shape": s, "dtype": "int64" if n.startswith("ids") else "float32"} for n, s in shapes.items()}}


VOICE = {"hidden_projection": _slot(x=[1, 7, 4096]), "codec_head": _slot(x=[1, 768]), "text_embedding": _slot(ids=[1, 7]),
         "codec_embedding": _slot(ids=[1, 7]), "backbone": _slot(x=[1, 7, 768], ids_at=[1, 7]),
         "flow_encoder": _slot(ids=[1, 5], ids_n=[1], embedding=[1, 192]), "vocoder": _slot(x=[1, 80, 5]), "flow_decoder": _slot()}
SPEECH = {"components": {k: k for k in (*VOICE, "speech_tokenizer")}, "condition_type": "hidden_text_merge", "max_new_token": 100,
          "vocoder": {"up_rate": 2, "mel_bins": 80}, "speaker_encoder_dsp": {}, "speech_tokenizer_dsp": {}}


def _voice(monkeypatch, speech=SPEECH, graphs=VOICE, planned=(), **asked):
    from neurobrix.core.flow import speech_cfm
    from neurobrix.core.runtime import lm_facts
    monkeypatch.setattr(lm_facts, "lm_component", lambda _topo: "lm")
    monkeypatch.setattr(speech_cfm, "constant_shapes", lambda _root: {"a.prompt_tokens": (1, 30), "b.prompt_tokens": (1, 20)})
    monkeypatch.setattr(speech_cfm, "backbone_rows", lambda _dag, rows: rows)
    monkeypatch.setattr(speech_cfm, "encoder_trim", lambda _voc: 0)
    monkeypatch.setattr(D, "runtime_graph", lambda *_a: {})
    monkeypatch.setattr(D, "raw_graph", lambda _model, comp: graphs[comp])
    monkeypatch.setattr(D, "_cache_reach", lambda *_a: 500)
    sites = D._spoken_answer_sites("m", {"flow": {"speech": speech}}, {}, {"components": [{"name": c} for c in planned]}, asked or {"global.mode": "audio"})
    return {name: site for name, *site in sites}


def test_a_vlm_that_answers_aloud_is_keyed_over_its_whole_voice(monkeypatch):
    sites = _voice(monkeypatch)
    lo, hi, chain = sites["hidden_projection rows"]
    assert (lo, hi) == (1, 500) and chain.row_axis
    ((comp, fed),) = chain(20)
    assert (comp, fed) == ("hidden_projection", {"x": [1, 20, 4096]})
    keyed = {key for n in range(lo, hi + 1) for _k, key in LK.addmm_launches(chain(n)[0][1]["x"][1], 4096, 768, F16, F16, F16, False)}
    assert (32, 768, 4096, True, True, "fp16", "fp16", "fp16", "fp32") in keyed
    assert {name: tuple(site[:2]) for name, site in sites.items()} == {
        "hidden_projection rows": (1, 500), "codec_head rows": (1, 1), "text_embedding rows": (1, 500),
        "codec_embedding rows": (1, 1), "backbone rows": (1, 602), "speech codes": (1, 130)}
    assert sites["speech codes"][2].row_axis and sites["backbone rows"][2].row_axis
    assert sites["backbone rows"][2](9) == [("backbone", {"x": [1, 9, 768], "ids_at": [1, 9]})]


def test_a_reference_sound_longer_than_the_voices_of_the_container_lengthens_what_is_said(monkeypatch):
    graphs = {**VOICE, "speech_tokenizer": _slot(mel=[1, 128, 9], mel_n=[1]), "speaker_encoder": _slot(fbank=[1, 9, 80])}
    speech = {**SPEECH, "components": {k: k for k in graphs}, "speaker_encoder_dsp": {"frame_shift": 10},
              "speech_tokenizer_dsp": {"max_seconds": 30, "sample_rate": 16000, "hop_length": 160, "n_mels": 128, "window_frames": 1000}}
    monkeypatch.setattr(D, "run_at_inputs", lambda _m, _c, _d, _e, fed, *_a: ([], {"output_0": [1, fed["mel"][-1] // 4]}))
    sites = _voice(monkeypatch, speech=speech, graphs=graphs, planned=["speech_tokenizer"])
    assert {name: tuple(site[:2]) for name, site in sites.items() if "sound" in name or "encoder" in name or "codes" in name} == {
        "speaker_encoder rows": (1, 3000), "speech_tokenizer sound frames": (1, 1000), "speech codes": (1, 850)}


def test_a_flow_encoder_that_reads_the_voice_s_own_sound_is_handed_it_at_the_length_of_its_codes(monkeypatch):
    from neurobrix.core.flow.speech_cfm import ENCODER_PROMPT_INPUT
    hears = {**VOICE, "flow_encoder": _slot(ids=[1, 5], embedding=[1, 192], **{ENCODER_PROMPT_INPUT: [1, 9, 80]})}
    chain = _voice(monkeypatch, graphs=hears)["speech codes"][2]
    for codes, voice in ((7, 6), (130, 30)):                    # at most the 30 codes of the longest voice, one left to say
        (slot, fed), *_ = chain(codes)
        assert (slot, fed[ENCODER_PROMPT_INPUT]) == ("flow_encoder", [1, 2 * voice, 80])


def test_a_flow_encoder_that_declares_no_sound_is_handed_its_codes_and_its_voice_print_alone(monkeypatch):
    deaf = {**VOICE, "flow_encoder": _slot(ids=[1, 5], embedding=[1, 192])}
    (slot, fed), *_ = _voice(monkeypatch, graphs=deaf)["speech codes"][2](7)
    assert (slot, fed) == ("flow_encoder", {"ids": [1, 7], "embedding": [1, 192]})


SITES = ("_vlm_sites", "_visual_size_sites", "_text_head_sites", "_spoken_answer_sites")


@pytest.mark.parametrize("asked,called,senses", [
    ({"image_path": "p.png"}, SITES, ["image"]), ({"video_path": "f.mp4"}, SITES, ["video"]),
    ({"image_path": "p.png", "video_path": "f.mp4"}, SITES, ["image", "video"]), ({"audio_path": "s.wav"}, SITES, []),
    ({"voice": {"given": True}}, SITES[3:], None), ({}, (), None)])
def test_a_request_to_a_vlm_is_keyed_over_every_part_of_its_flow_that_runs(monkeypatch, asked, called, senses):
    from neurobrix.core.flow import spoken_prompt
    monkeypatch.setattr(spoken_prompt, "says_a_given_text", lambda _speech, values: "given" in values)
    seen = {}
    for name in SITES:
        monkeypatch.setattr(D, name, lambda *a, _n=name: seen.setdefault(_n, a) and [(_n, 1, 1, None)])
    sites = D.extent_sites("m", {"flow": {"type": "vlm"}}, {}, {"components": []}, **asked)
    assert tuple(name for name, *_ in sites) == called == tuple(seen)
    assert senses is None or seen["_visual_size_sites"][3] == senses


def test_a_vlm_that_answers_in_words_or_has_no_voice_keys_none(monkeypatch):
    assert _voice(monkeypatch, **{"global.mode": "text"}) == {} == _voice(monkeypatch, speech=None)


def test_a_voice_of_several_codebooks_is_keyed_by_its_talker(monkeypatch):
    several = {"hidden_projection": VOICE["hidden_projection"], "codec_head": VOICE["codec_head"], "text_projection": _slot(x=[1, 7, 64]),
               "codec_embedding": VOICE["codec_embedding"], "backbone": VOICE["backbone"], "predictor": _slot(x=[1, 7, 64]),
               "predictor_embedding": _slot(ids=[1, 1]), "vocoder": _slot(codes=[1, 16, 5])}
    speech = {"components": {k: k for k in several}, "num_code_groups": 16, "assistant_layout": {"codec_specials_order": [1, 2, 3]},
              "talker_sampling": {"max_new_tokens": 40}, "vocoder": {"chunk_size": 300, "left_context_size": 25}}
    sites = _voice(monkeypatch, speech=speech, graphs=several)
    assert {name: tuple(site[:2]) for name, site in sites.items()} == {
        "hidden_projection rows": (1, 500), "codec_head rows": (1, 1), "text_projection rows": (1, 500),
        "codec_embedding rows": (1, 3), "backbone rows": (1, 540), "predictor rows": (2, 16),
        "predictor_embedding rows": (1, 1), "vocoder code frames": (1, 325)}
    assert sites["vocoder code frames"][2](9) == [("vocoder", {"codes": [1, 16, 9]})]


# --- a talker of experts

def test_a_talker_that_routes_its_tokens_is_fused_as_its_flow_fuses_it(tmp_path, monkeypatch):
    from neurobrix.core.runtime.graph import moe_fusion
    monkeypatch.setattr(D, "CACHE", tmp_path)
    for name, said in (("Said", {"num_experts": 8, "norm_topk_prob": True}), ("Unsaid", {"num_experts": 8})):
        _write_fake_model(tmp_path, name, "multimodal", "talker")
        flow = {"type": "vlm", "speech": {"talker_moe": said, "components": {"backbone": "talker"}}}
        (tmp_path / name / "topology.json").write_text(json.dumps({"components": {"talker": {}}, "flow": flow}))
        (tmp_path / name / "runtime" / "defaults.json").write_text("{}")
    monkeypatch.setattr(D, "_RUNTIME_GRAPHS", {})
    g = D.runtime_graph("Said", "talker")
    assert moe_fusion.unfused_routers(g) == [] and "custom::moe_fused" in {o["op_type"] for o in g["ops"].values()}
    with pytest.raises(SystemExit, match="norm_topk_prob"):
        D.runtime_graph("Unsaid", "talker")


# --- the islands of a calibration

def _calibrated(monkeypatch, ops, shapes, cdtype="float16", safe=True, placed=None):
    """The keys of a synthetic component under the contract of its later runs, by the real width pass."""
    from neurobrix.triton.prism import runtime_widths as RW
    made = {t for o in ops.values() for t in o["output_tensor_ids"]}
    g = {"ops": {u: {"op_uid": u, **o} for u, o in ops.items()}, "execution_order": list(ops), "torch_dtype": "bfloat16", "symbolic_context": {},
         "tensors": {t: {"tensor_id": t, "shape": list(s), "dtype": "bfloat16", "is_parameter": t not in made, "weight_name": None}
                     for t, s in shapes.items()}, "input_tensor_ids": [], "output_tensor_ids": []}
    monkeypatch.setattr(D, "sequence_graph", lambda *_a: g)
    monkeypatch.setattr(D, "_contract", lambda *_a: RW.PrecisionContract(safe, frozenset(), frozenset(), "a later run"))
    monkeypatch.setattr(D, "_shape_fn", lambda *_a: lambda t: tuple(shapes[t]))
    monkeypatch.setattr(D, "_WIDTHS", {})
    monkeypatch.setattr(D, "built_island_uids", lambda *_a: frozenset())
    return [(k, key) for _u, k, key in D._derive_at("m", "c", cdtype, "triton", {}, False, 0, 1, 1, collections.Counter() if placed is None else placed)]


def _op(kind, ins, out):
    return {"op_type": kind, "input_tensor_ids": list(ins), "output_tensor_ids": [out],
            "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins], "kwargs": {}}}


def _with_and_without(monkeypatch, *graph):
    around = _calibrated(monkeypatch, *graph)
    with monkeypatch.context() as m:
        m.setattr(D, "_island_forms", lambda *_a: {})
        return around, _calibrated(m, *graph)


def test_a_linear_attention_is_keyed_at_every_width_an_island_hands_it(monkeypatch):
    shapes = {"q": (1, 9, 16, 128), "k": (1, 9, 16, 128), "v": (1, 9, 48, 128), "g": (1, 9, 48), "beta": (1, 9, 48),
              "out": (1, 9, 48, 128)}
    ops = {f"m{t}": _op("aten::silu", (f"{t}0",), t) for t in ("q", "k", "v", "g", "beta")}
    ops["rule"] = _op("custom::gated_delta_rule", ("q", "k", "v", "g", "beta"), "out")
    shapes.update({f"{t}0": shapes[t] for t in ("q", "k", "v", "g", "beta")})
    around, alone = _with_and_without(monkeypatch, ops, shapes)
    cited = (128, 128, "fp32", "fp32", "fp32", "fp32", "fp16", "fp32", "fp32", "fp32")
    assert cited in {key for _k, key in around} and cited not in {key for _k, key in alone}
    assert set(alone) < set(around)


def test_a_one_row_product_is_keyed_in_fp32_behind_and_on_an_island(monkeypatch):
    # Constant weight parameter stays fp16 on an fp32 island (widened in-kernel):
    shapes_w = {"x0": (1, 6144), "x": (1, 6144), "param::w": (6144, 2048), "y": (1, 2048)}
    ops_w = {"m": _op("aten::mul", ("x0", "x0"), "x"), "p": _op("aten::matmul", ("x", "param::w"), "y")}
    around_w, alone_w = _with_and_without(monkeypatch, ops_w, shapes_w)
    cited_w = ("gemv_vec", (2048, 6144, "fp16", "fp32", "fp32"))
    assert cited_w in around_w and cited_w not in alone_w
    # Two activations (non-constant right operand) still widen both operands to fp32 on an island:
    shapes_a = {"x0": (1, 6144), "x": (1, 6144), "w": (6144, 2048), "y": (1, 2048)}
    ops_a = {"m": _op("aten::mul", ("x0", "x0"), "x"), "p": _op("aten::matmul", ("x", "w"), "y")}
    around_a, alone_a = _with_and_without(monkeypatch, ops_a, shapes_a)
    cited_a = ("gemv_vec", (2048, 6144, "fp32", "fp32", "fp32"))
    assert cited_a in around_a and cited_a not in alone_a


def test_what_an_island_adds_to_an_op_is_only_the_launches_it_did_not_have(monkeypatch):
    """A product keyed in half precision may take no key once an island hands it fp32: it is no op placed without a key.
    A launch both forms make is listed once."""
    shapes = {"x0": (4, 64, 128), "x": (4, 64, 128), "w": (4, 128, 256), "y": (4, 64, 256), "z": (4, 64, 256)}
    ops = {"m": _op("aten::mul", ("x0", "x0"), "x"), "p": _op("aten::bmm", ("x", "w"), "y"), "s": _op("aten::matmul", ("x", "w"), "z")}
    made = {("aten::bmm", False): ["half"], ("aten::bmm", True): [], ("aten::matmul", False): ["both"], ("aten::matmul", True): ["both", "wide"]}

    def launches(kind, _uid, _o, ins, _shape, dt, *_a, **_kw):
        return [("kernel", key) for key in made[kind, dt(ins[0]).name == "float32"]] if (kind, False) in made else []
    monkeypatch.setattr(D, "_op_launches", launches)
    monkeypatch.setattr(D, "_elementwise_rows", lambda *_a: [])
    placed = collections.Counter()
    assert _calibrated(monkeypatch, ops, shapes, placed=placed) == [("kernel", "half"), ("kernel", "both"), ("kernel", "wide")]
    assert f"{D.KEYLESS}aten::bmm" not in placed


def test_a_first_run_and_a_wide_component_have_no_island_to_key(monkeypatch):
    monkeypatch.setattr(D, "_island_forms", lambda *_a: pytest.fail("no record is read here"))
    shapes = {"x0": (1, 2048), "x": (1, 2048)}
    ops = {"m": _op("aten::mul", ("x0", "x0"), "x")}
    _calibrated(monkeypatch, ops, shapes, safe=False)
    _calibrated(monkeypatch, ops, shapes, cdtype="float32")


def test_an_op_of_many_operands_arrives_all_half_or_all_wide():
    def widths(contract, reads):
        wide = contract.fp32_op_uids
        stored = {"x": "float16"} | {t: "float32" if u in wide else "float16" for u, o in ops.items() for t in o["output_tensor_ids"]}
        return stored, {}
    from neurobrix.triton.prism import runtime_widths as RW
    contract = RW.PrecisionContract(True, frozenset(), frozenset(), "a later run")
    count = lambda n: sum(not k for _w, _c, k in D._island_forms(g, contract, {}, widths)["cat"]) if n else 0
    for n, forms in ((2, 4), (D._OPERANDS_APART, 2 ** D._OPERANDS_APART), (D._OPERANDS_APART + 1, 2)):
        ops = {f"m{i}": _op("aten::mul", ("x", "x"), f"t{i}") for i in range(n)}
        ops["cat"] = _op("aten::cat", [f"t{i}" for i in range(n)], "y")
        g = {"ops": ops, "execution_order": list(ops), "tensors": {t: {"dtype": "bfloat16"} for t in ("x", "y", *(f"t{i}" for i in range(n)))}}
        assert count(n) == forms


def test_an_op_no_record_may_pin_is_never_an_island():
    from neurobrix.core.dtype.calibration import pinnable
    from neurobrix.triton.prism import runtime_widths as RW
    ops = {"m": _op("aten::mul", ("x", "x"), "y"), "turn": _op("aten::transpose", ("y",), "z")}
    assert pinnable("aten::mul") and not pinnable("aten::transpose")
    g = {"ops": ops, "execution_order": list(ops), "tensors": {t: {"dtype": "bfloat16"} for t in "xyz"}}
    wide = lambda contract, _reads: ({"x": "float16", "y": "float32" if "m" in contract.fp32_op_uids else "float16", "z": "float16"}, {})
    forms = D._island_forms(g, RW.PrecisionContract(True, frozenset(), frozenset(), "a later run"), {}, wide)
    assert {uid: [k for _w, _c, k in f] for uid, f in forms.items()} == {"m": [False, True], "turn": [False, False]}
