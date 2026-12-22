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
from tests.unit.tokenizer_facts import config, facts
from tests.unit.vlm_container import front_end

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


PATCH_LAYERS, PATCH_WIDTH = 2, 3
SOUND = {"type": "semicausal_log_mel", "sample_rate": 16000, "n_fft": 512, "win_length": 320, "hop_length": 160,
         "n_mels": 8, "dither": 0.0, "preemphasis": 0.0, "mel_floor": 0.001, "fmin": 0.0, "fmax": 8000.0,
         "padding_side": "right", "max_samples": 480000, "pad_to_multiple_of": 128}
LAST_IS_PAD, KEPT = 3340, [True, False, True, True, False]          # samples whose last frame holds a zero added
TEXT, IMAGE_MARK, SOUND_MARK, OPEN, CLOSE, PAD = 5, 9, 8, 11, 12, 0


class _Turns:
    """A tokenizer whose template writes the parts it is given, one id each."""
    facts = facts(eos_token_id=1, pad_token_id=PAD)
    chat_template_text = ""

    def apply_chat_template(self, messages, **_k):
        content = messages[0]["content"]
        parts = [{"type": "text"}] if isinstance(content, str) else content
        return [2, *({"text": TEXT, "image": IMAGE_MARK, "audio": SOUND_MARK}[p["type"]] for p in parts), 3]

    def encode(self, text, **how):
        assert how == {"padding": False, "add_special_tokens": False}
        return {"<b>": [6], "<e>": [7]}[text]


def _placed_flow(side, tmp_path, monkeypatch, plan, senses=(), opened=None, *, sound=SOUND, order=("image", "audio", "text"),
                 aproj=APROJ, **declared):
    """The branch's vlm flow over a container of placed patches, sounds and per-layer rows, for a request with `senses`.
    `opened` collects the spans the decoder cache is opened with (the stand-in opens none: every forward reads the
    whole context). The rows of token `i` are all `i`."""
    front_end(tmp_path, "patch_pos_grid", audio=sound)
    graphs = {VISION: {"pixel_values": [1, "N", H], "pixel_position_ids": [1, "N", 2]}, PROJ: {"x": [1, "N", H]},
              APROJ: {"y": [1, "N", H]}, AUDIO: {"frames": [1, "N", 640]},
              LM: {**LM_1D, "per_layer_inputs": ["B", "S", PATCH_LAYERS, PATCH_WIDTH]}}
    request = {}
    if "image" in senses:
        request = {"global.pixel_values": side.tensor(np.zeros((1, 4, H), F32)),
                   "global.pixel_position_ids": side.tensor(np.zeros((1, 4, 2), np.int64))}
    if "audio" in senses:
        clip = tmp_path / "clip.wav"
        pytest.importorskip("soundfile").write(clip, np.sin(np.arange(LAST_IS_PAD) / 9).astype(F32), 16000)
        request["global.audio_path"] = str(clip)
    flow = _flow(side, tmp_path, monkeypatch, plan, graphs, request,
                 {"prompt_order": list(order), "audio_valid_output": 1, "audio_projection_component": aproj, **declared})
    flow.ctx.pkg.defaults = {**DEFAULTS, "lm_config": {
        "image_token_id": IMAGE_MARK, "audio_token_id": SOUND_MARK, "audio_start_token_id": OPEN, "audio_end_token_id": CLOSE}}
    texts = tmp_path / "modules" / "tokenizer" / "tokenizer_config.json"
    texts.parent.mkdir(parents=True)
    texts.write_text(json.dumps(config(boi_token="<b>", eoi_token="<e>")))
    flow.ctx.modules["tokenizer"] = _Turns()
    flow.ctx.variable_resolver.resolved[f"{AUDIO}.output_1"] = side.tensor(np.array([KEPT]))
    rows = np.arange(16, dtype=F32)[:, None]
    flow._get_embed_weight = lambda name: side.tensor(np.repeat(rows, H, 1))
    flow._get_ple_embed_weight = lambda name: side.tensor(np.repeat(rows, PATCH_LAYERS * PATCH_WIDTH, 1))
    from neurobrix.core.flow import shared_steps
    monkeypatch.setattr(shared_steps, "resolve_vlm_embed_scale", lambda *a, **k: 1.0)    # scaling needs a card
    if side.name == "pytorch":
        import neurobrix.core.flow.decoder_cache as decoder_cache
    else:
        import neurobrix.triton.flow.decoder_cache as decoder_cache
        import neurobrix.triton.flow.vlm as module
        flow._embed_ids = lambda ids, table, dtype: side.tensor(table.numpy()[np.array([ids])]).to(dtype)
        monkeypatch.setattr(module, "_ContextEmbedsBuffer", lambda context, _bound: SimpleNamespace(
            seq_len=int(context.shape[1]), view=lambda: context, last=lambda: context[:, -1:]))

    def open_decoder_cache(_ctx, _component, _bound, image_spans=()):
        if opened is not None:
            opened.append(image_spans)
    monkeypatch.setattr(decoder_cache, "open_decoder_cache", open_decoder_cache)
    return flow


#: a sound's five vectors are 20, 21 .. 24 after its projection, and before it when there is none; an image's two are 30, 31
_VECTORS = {VISION: (1, 2, H), PROJ: 30, AUDIO: 20, APROJ: 20}


def _to_the_language_model(side, flow):
    """{component: {input: dtype}} up to the language model, whose context stays in the resolver."""
    made = {c: s if isinstance(s, tuple) else np.repeat(np.arange(s, s + (2 if c == PROJ else 5), dtype=F32)[None, :, None], H, 2)
            for c, s in _VECTORS.items()}
    return walk(side, flow, flow.execute, made, LM, unscoped=("inputs_embeds", "per_layer_inputs"))


def _context(side, flow):
    """(the value of every place of the language model's context, of its per-layer rows)."""
    resolved, wide = flow.ctx.variable_resolver.resolved, side.tensor(np.zeros(1, F32)).dtype
    rows, layers = (np.asarray(resolved[k].to(wide).numpy()) for k in ("inputs_embeds", "per_layer_inputs"))
    assert (rows == rows[:, :, :1]).all() and (layers == layers[:, :, :1, :1]).all()
    return rows[0, :, 0].tolist(), layers[0, :, 0, 0].tolist()


IMAGE_RUN, SOUND_RUN = [6, 30, 31, 7], [OPEN, 20, 22, 23, CLOSE]
IMAGE_ROWS, SOUND_ROWS = [6, PAD, PAD, 7], [OPEN, PAD, PAD, PAD, CLOSE]


@SIDES
@pytest.mark.parametrize("senses", [(), ("image",), ("audio",), ("image", "audio")], ids=lambda s: "-".join(s) or "text")
@pytest.mark.parametrize("plan", PLANS, ids=_wide_ones)
def test_a_language_model_of_placed_senses_is_fed_at_its_own_dtype(plan, senses, side, tmp_path, monkeypatch):
    """Its context (the text rows and the projected vectors) and its per-layer rows, from float32 tables; each tower
    and projection at its own; the mask of a sound's frames stays a mask."""
    side = Side(side, monkeypatch)
    flow = _placed_flow(side, tmp_path, monkeypatch, plan, senses)
    fed = _to_the_language_model(side, flow)
    want = {LM: {"inputs_embeds": plan[LM], "per_layer_inputs": plan[LM]}}
    if "image" in senses:
        want |= {VISION: {"pixel_values": plan[VISION]}, PROJ: {"x": plan[PROJ]}}
    if "audio" in senses:
        want |= {AUDIO: {"input_features": plan[AUDIO]}, APROJ: {"y": plan[APROJ]}}
        resolved = flow.ctx.variable_resolver.resolved
        frames, mask = resolved["global.input_features"], np.asarray(resolved["global.input_features_mask"].numpy())
        assert tuple(frames.shape) == (1, 21, 8) and mask.dtype == bool and mask.tolist() == [[True] * 20 + [False]]
    assert fed == want


@SIDES
@pytest.mark.parametrize("order,context,rows", [
    (("image", "audio", "text"), [*IMAGE_RUN, *SOUND_RUN, TEXT], [*IMAGE_ROWS, *SOUND_ROWS, TEXT]),
    (("image", "text", "audio"), [*IMAGE_RUN, TEXT, *SOUND_RUN], [*IMAGE_ROWS, TEXT, *SOUND_ROWS])])
def test_the_vectors_are_read_at_their_places_in_the_creators_order(order, context, rows, side, tmp_path, monkeypatch):
    """The vectors the tower's mask keeps, after the projection, between the sound's two ids; the pad row at every
    place; the image alone is read both ways by the decoder's cache."""
    side, opened = Side(side, monkeypatch), []
    flow = _placed_flow(side, tmp_path, monkeypatch, PLANS[0], ("image", "audio"), opened, order=order)
    _to_the_language_model(side, flow)
    assert _context(side, flow) == ([2, *context, 3], [2, *rows, 3])
    assert opened == [((2, 4),)]


@SIDES
def test_a_component_without_a_projection_is_read_as_it_is(side, tmp_path, monkeypatch):
    """Raw samples cut in rows go to the one input of the component; none is dropped."""
    side, opened = Side(side, monkeypatch), []
    flow = _placed_flow(side, tmp_path, monkeypatch, PLANS[0], ("audio",), opened, aproj=None,
                        sound={"type": "waveform_frames", "sample_rate": 16000, "samples_per_token": 640})
    fed = _to_the_language_model(side, flow)
    assert set(fed) == {AUDIO, LM} and fed[AUDIO] == {"frames": PLANS[0][AUDIO]}
    assert tuple(flow.ctx.variable_resolver.resolved["global.frames"].shape) == (1, 6, 640)
    assert _context(side, flow)[0] == [2, OPEN, 20, 21, 22, 23, 24, CLOSE, TEXT, 3]
    assert opened == [()]


@SIDES
@pytest.mark.parametrize("change,named", [
    ({"prompt_order": None}, "prompt_order"), ({"audio_valid_output": None}, "audio_valid_output"),
    ({"audio_component": None}, "audio_component"), ({"audio_valid_output": 2}, "made no output 2")])
def test_a_sound_the_container_does_not_describe_is_refused_by_name(change, named, side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    flow = _placed_flow(side, tmp_path, monkeypatch, PLANS[0], ("audio",), **change)
    flow._ensure_weights_loaded = flow._unload_component_weights = flow._execute_component = lambda *a: None
    flow._get_component_output = lambda name: side.tensor(np.zeros((1, 5, H), F32))
    with pytest.raises(RuntimeError, match=named):
        flow.execute()


def _senses(side):
    if side.name == "pytorch":
        from neurobrix.pytorch.core.flow import vlm_placed
    else:
        from neurobrix.triton.flow import vlm_placed
    return vlm_placed


def _component(side, tmp_path, monkeypatch, made, unloaded=None):
    """The flow, whose components each hand back `made`; `unloaded` collects the ones it unloads."""
    flow = _placed_flow(side, tmp_path, monkeypatch, PLANS[0])
    flow._ensure_weights_loaded = flow._execute_component = lambda *a: None
    flow._unload_component_weights = lambda name: (unloaded if unloaded is not None else []).append(name)
    flow._get_component_output = lambda name: None if made is None else side.tensor(made)
    return flow


@SIDES
def test_a_component_that_makes_nothing_or_no_mask_is_refused_by_name(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    run, frames = _senses(side).sense_vectors, {"frames": np.zeros((1, 5, 640), F32)}
    with pytest.raises(RuntimeError, match=f"'{AUDIO}' produced no output"):
        run(_component(side, tmp_path / "none", monkeypatch, None), AUDIO, None, frames)
    flow = _component(side, tmp_path / "mask", monkeypatch, np.zeros((1, 5, H), F32))
    with pytest.raises(RuntimeError, match=f"'{AUDIO}' made no output 2"):
        run(flow, AUDIO, None, frames, 2)


@SIDES
@pytest.mark.parametrize("held", [False, True], ids=["one request", "a server"])
def test_a_component_is_loaded_run_and_unloaded_unless_the_next_request_needs_it(held, side, tmp_path, monkeypatch):
    """Vectors [N, width] read as [1, N, width]."""
    side, unloaded = Side(side, monkeypatch), []
    flow = _component(side, tmp_path, monkeypatch, np.zeros((5, H), F32), unloaded)
    flow.ctx.persistent_mode = held
    flow._ensure_weights_loaded = lambda name: unloaded.append(("loaded", name))
    flow._execute_component = lambda name, *a: unloaded.append(("run", name))
    monkeypatch.setattr(_senses(side), "release_flow_memory", lambda *a: None)
    vectors = _senses(side).sense_vectors(flow, AUDIO, None, {"frames": np.zeros((1, 5, 640), F32)})
    assert tuple(vectors.shape) == (1, 5, H)
    assert unloaded == [("loaded", AUDIO), ("run", AUDIO)] + ([] if held else [AUDIO])


@SIDES
def test_an_image_without_a_projection_is_read_as_it_is(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    flow = _component(side, tmp_path, monkeypatch, np.ones((1, 2, H), F32))
    vlm = {"vision_component": VISION, "vision_projection_component": None}
    out = _senses(side).placed_vectors(flow, vlm, {"pixel_values": np.zeros((1, 4, H), F32)}, None)
    assert {sense: tuple(v.shape) for sense, v in out.items()} == {"image": (1, 2, H)}


@SIDES
def test_patches_without_their_positions_are_refused(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    flow = _placed_flow(side, tmp_path, monkeypatch, PLANS[0], ("image",))
    del flow.ctx.variable_resolver.resolved["global.pixel_position_ids"]
    with pytest.raises(RuntimeError, match="preprocessing emitted none"):
        flow.execute()


@SIDES
def test_a_mask_that_keeps_nothing_and_a_video_are_refused(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    flow = _placed_flow(side, tmp_path, monkeypatch, PLANS[0], ("audio",))
    flow._ensure_weights_loaded = flow._unload_component_weights = flow._execute_component = lambda *a: None
    flow._get_component_output = lambda name: side.tensor(np.zeros((1, 5, H), F32))
    resolved = flow.ctx.variable_resolver.resolved
    resolved[f"{AUDIO}.output_1"] = side.tensor(np.zeros((1, 5), bool))
    with pytest.raises(RuntimeError, match="keeps no vector"):
        flow.execute()
    resolved["global.pixel_values_videos"] = resolved[f"{AUDIO}.output_1"]
    with pytest.raises(RuntimeError, match="a video request is refused"):
        flow.execute()
