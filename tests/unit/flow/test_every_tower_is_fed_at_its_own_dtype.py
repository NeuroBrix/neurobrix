"""A vision-language flow hands each of its components tensors at that component's own dtype, on both branches.

A creator runs a vision tower, its projection, an audio tower, its projection and the language model each in the dtype
it chose; the plan carries them one by one. A tensor made at another component's dtype is either rounded before a wider
component reads it, or handed to one that never computes in it. Each cell walks the flow of one container class from the
request to the component named, under plans where any two components differ at least once, and reads the dtype of what
every component was handed. The compiled flow casts the request's pixels itself where the Triton flow leaves them to
the executor's input boundary: those inputs are expected of the branch that makes them.

What a cell does if the code is wrong: a component fed at a neighbour's dtype is red under the plan that separates the
two; a component the plan does not place is refused by the door the context answers through. The patch-position flow is
walked to its decoder cache too: a span that is not the image's soft tokens is red there.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.flow._component_dtypes import SIDES, Side, plans_apart, walk
from tests.unit.tokenizer_facts import config

LM, VISION, PROJ, AUDIO, APROJ = "lm", "vision", "vision_proj", "audio", "audio_proj"


def _wide_ones(plan):
    return "+".join(c for c, dtype in plan.items() if dtype == "float32")


PLANS = plans_apart([LM, VISION, PROJ, AUDIO, APROJ])
H = 4               # every hidden width
MEL_FRAMES = 9
F32 = np.float32

LM_1D = {"inputs_embeds": ["B", "S", H], "position_ids": ["B", "S"]}
LM_MASKED = {"inputs_embeds": ["B", "S", H], "position_ids": [3, "B", "S"], "image_pos_masks": ["B", "S", H],
             "image_embeds": ["N", H], "audio_pos_masks": ["B", "S", H], "audio_embeds": ["N", H]}
NAVIT = {"all_pixel_values": [1, "N", H], "patch_attention_mask": [1, 1, "N"], "tgt_sizes": [1, 2]}
PATCHES = {"hidden_states": ["N", H], "grid_thw": [1, 3]}

GRID = {"global.pixel_values": np.zeros((4, H), F32), "global.image_grid_thw": np.array([[1, 2, 2]])}
NAVIT_IMAGE = {"global.all_pixel_values": np.zeros((1, 4, H), F32),
               "global.patch_attention_mask": np.ones((1, 1, 4), bool), "global.tgt_sizes": np.array([[2, 2]])}
SIZED = {"global.pixel_values": np.zeros((1, 3, 28, 28), F32), "global.image_sizes": np.array([[28, 28]])}
SQUARE = {"global.pixel_values": np.zeros((1, 3, 8, 8), F32)}
CLIP = {"global.audio_path": "clip.wav"}

LONGEST_EDGE = {"preprocessing": {"type": "longest_edge_patch_grid", "patch_size": 14}}
PAD_SQUARE = {"preprocessing": {"type": "pad_square_resize"}, "num_image_tokens": 4}
BOTH = ("pytorch", "triton")

# container class -> graphs, request, vlm block, component outputs, the last component walked to, {input: branches that
# make it}
CLASSES = {
    "a patch-stream image": (
        {VISION: PATCHES, LM: LM_1D}, GRID, {}, {}, VISION, {f"{VISION}.hidden_states": ("pytorch",)}),
    "a windowed audio clip": (
        {VISION: PATCHES, LM: LM_1D}, CLIP, {}, {}, AUDIO, {f"{AUDIO}.input_features": BOTH}),
    "a staged image": (
        {VISION: NAVIT, LM: LM_1D}, NAVIT_IMAGE, {}, {VISION: (1, 4, H)}, PROJ,
        {f"{VISION}.all_pixel_values": ("pytorch",), f"{PROJ}.x": BOTH}),
    "a staged audio clip": (
        {VISION: NAVIT, LM: LM_1D}, CLIP, {}, {AUDIO: (1, 5, H)}, APROJ,
        {f"{AUDIO}.input_features": BOTH, f"{AUDIO}.attention_mask": BOTH, f"{APROJ}.audio_features": BOTH}),
    "a mask-spliced image": (
        {VISION: PATCHES, LM: LM_MASKED}, GRID, {}, {VISION: (4, H)}, PROJ,
        {f"{VISION}.hidden_states": ("pytorch",), f"{PROJ}.image_embeds": BOTH}),
    "a mask-spliced audio clip": (
        {VISION: PATCHES, LM: LM_MASKED}, CLIP, {}, {AUDIO: (1, 5, H)}, APROJ,
        {f"{AUDIO}.x": BOTH, f"{APROJ}.audio_feats": BOTH}),
    "a longest-edge image": (
        {VISION: {"pixel_values": [1, 3, "h", "w"]}, PROJ: {"image_features": ["N", H]}, LM: LM_1D}, SIZED,
        LONGEST_EDGE, {VISION: (1, 4, H)}, PROJ, {f"{VISION}.pixel_values": BOTH, f"{PROJ}.image_features": BOTH}),
    "a fixed-square image": (
        {VISION: {"images": [1, 3, 8, 8]}, PROJ: {"x_or_tuple": [1, "N", H]}, LM: LM_1D}, SQUARE,
        PAD_SQUARE, {VISION: (1, 4, H)}, PROJ, {f"{VISION}.images": BOTH, f"{PROJ}.x_or_tuple": BOTH}),
}
DEFAULTS = {"max_tokens": 2, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "repetition_penalty": 1.0,
            "lm_config": {"audio_n_window": 50, "audio_chunk_length": 1, "audio_pool_step": 2,
                          "audio_ds_kernel_size": 3, "audio_ds_stride": 2}}


def _flow(side, tmp_path, monkeypatch, plan, graphs, resolved, declared):
    """The branch's vlm flow over a container of `graphs` whose vlm block adds `declared`."""
    from neurobrix.core.module.audio import mel_dsp
    monkeypatch.setattr(mel_dsp, "vlm_audio_mel", lambda *a: np.zeros((H, MEL_FRAMES), F32))
    if side.name == "pytorch":
        from neurobrix.pytorch.core.flow.vlm import VLMEngine as Flow
    else:
        from neurobrix.triton.flow.vlm import TritonVLMEngine as Flow
    vlm = {"vision_component": VISION, "vision_projection_component": PROJ, "audio_component": AUDIO,
           "audio_projection_component": APROJ, "lm_component": LM, "image_token_id": 9, "spatial_merge_size": 1,
           "audio_preprocessing": {"sample_rate": 16000, "hop_length": 160}, **declared}
    flow = object.__new__(Flow)
    flow.ctx = side.context(tmp_path, plan, {"flow": {"type": "vlm", "vlm": vlm}}, graphs,
                            {"global.prompt": "hi", **resolved}, DEFAULTS)
    return flow


def _expected(plan, made, side):
    want = {}
    for name, branches in made.items():
        component, key = name.split(".")
        if side.name in branches:
            want.setdefault(component, {})[key] = plan[component]
    return want


def _of_the_made(fed, made, side):
    """What was handed under the inputs this branch's flow makes: the request's own tensors are not the flow's."""
    aliased = {name for name, branches in made.items() if side.name not in branches}
    kept = {c: {k: d for k, d in inputs.items() if f"{c}.{k}" not in aliased} for c, inputs in fed.items()}
    return {c: inputs for c, inputs in kept.items() if inputs}


@SIDES
@pytest.mark.parametrize("plan", PLANS, ids=_wide_ones)
@pytest.mark.parametrize("kind", CLASSES)
def test_each_tower_and_projection_is_fed_at_its_own_dtype(kind, plan, side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    graphs, request, declared, shapes, until, made = CLASSES[kind]
    resolved = {k: v if isinstance(v, str) else side.tensor(v) for k, v in request.items()}
    flow = _flow(side, tmp_path, monkeypatch, plan, graphs, resolved, declared)
    fed = walk(side, flow, flow.execute, shapes, until)
    assert _of_the_made(fed, made, side) == _expected(plan, made, side)


@SIDES
@pytest.mark.parametrize("plan", PLANS, ids=_wide_ones)
def test_a_fixed_square_image_given_as_a_host_array_is_fed_at_the_towers_dtype(plan, side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    graphs, request, declared, shapes, _until, _made = CLASSES["a fixed-square image"]
    flow = _flow(side, tmp_path, monkeypatch, plan, graphs, dict(request), declared)
    assert walk(side, flow, flow.execute, shapes, VISION) == {VISION: {"images": plan[VISION]}}


PATCH_LAYERS, PATCH_WIDTH, IMAGE_IDS, TEXT_IDS = 2, 3, [5, 7, 9, 9, 6], [5, 6]        # 9 is the image's soft token


def _patch_position_flow(side, tmp_path, monkeypatch, plan, image, opened=None):
    """The branch's vlm flow over a container of patch positions and per-layer rows, for a request with or without an
    image. The real prompt step runs over a tokenizer that answers fixed ids; `opened` collects the spans the decoder
    cache is opened with (the stand-in opens none: every forward reads the whole context)."""
    graphs = {VISION: {"pixel_values": [1, "N", H], "pixel_position_ids": [1, "N", 2]},
              LM: {**LM_1D, "per_layer_inputs": ["B", "S", PATCH_LAYERS, PATCH_WIDTH]}}
    request = {"global.pixel_values": side.tensor(np.zeros((1, 4, H), F32)),
               "global.pixel_position_ids": side.tensor(np.zeros((1, 4, 2), np.int64))} if image else {}
    flow = _flow(side, tmp_path, monkeypatch, plan, graphs, request, {})
    texts = tmp_path / "modules" / "tokenizer" / "tokenizer_config.json"
    texts.parent.mkdir(parents=True)
    texts.write_text(json.dumps(config(image_token="<i>", boi_token="<b>", eoi_token="<e>")))
    flow.ctx.modules["tokenizer"].apply_chat_template = lambda *a, **k: list(IMAGE_IDS if image else TEXT_IDS)
    flow._get_embed_weight = lambda name: side.tensor(np.zeros((16, H), F32))
    flow._get_ple_embed_weight = lambda name: side.tensor(np.zeros((16, PATCH_LAYERS * PATCH_WIDTH), F32))
    if side.name == "pytorch":
        import neurobrix.core.flow.decoder_cache as decoder_cache
    else:
        import neurobrix.triton.flow.decoder_cache as decoder_cache
        import neurobrix.triton.flow.vlm as module
        from neurobrix.core.flow import shared_steps
        flow._embed_ids = lambda ids, table, dtype: side.tensor(table.numpy()[np.array([ids])]).to(dtype)
        monkeypatch.setattr(shared_steps, "resolve_vlm_embed_scale", lambda *a, **k: 1.0)    # scaling needs a card
        monkeypatch.setattr(module, "_ContextEmbedsBuffer", lambda context, _bound: SimpleNamespace(
            seq_len=int(context.shape[1]), view=lambda: context, last=lambda: context[:, -1:]))

    def open_decoder_cache(_ctx, _component, _bound, image_spans=()):
        if opened is not None:
            opened.append(image_spans)
    monkeypatch.setattr(decoder_cache, "open_decoder_cache", open_decoder_cache)
    return flow


def _to_the_language_model(side, flow):
    return walk(side, flow, flow.execute, {VISION: (1, 2, H), PROJ: (1, 2, H)}, LM,
                unscoped=("inputs_embeds", "per_layer_inputs"))


@SIDES
@pytest.mark.parametrize("image", [True, False], ids=["an-image", "text-alone"])
@pytest.mark.parametrize("plan", PLANS, ids=_wide_ones)
def test_a_language_model_with_per_layer_inputs_is_fed_at_its_own_dtype(plan, image, side, tmp_path, monkeypatch):
    """Its context (the text rows and the projected image rows) and its per-layer rows, from float32 tables."""
    side = Side(side, monkeypatch)
    fed = _to_the_language_model(side, _patch_position_flow(side, tmp_path, monkeypatch, plan, image))
    assert fed[LM] == {"inputs_embeds": plan[LM], "per_layer_inputs": plan[LM]}


@SIDES
@pytest.mark.parametrize("image", [True, False], ids=["an-image", "text-alone"])
def test_the_decoder_cache_is_opened_with_the_soft_token_positions_of_the_image(image, side, tmp_path, monkeypatch):
    side, opened = Side(side, monkeypatch), []
    _to_the_language_model(side, _patch_position_flow(side, tmp_path, monkeypatch, PLANS[0], image, opened))
    assert len(opened) == 1
    if image:
        ((lo, hi),) = opened[0]
        assert list(range(lo, hi)) == [i for i, token in enumerate(IMAGE_IDS) if token == 9]
    else:
        assert opened[0] == ()
