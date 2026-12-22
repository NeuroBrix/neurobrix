"""What a decoder reads around the vectors of a request is what its creator writes there.

chatterbox starts its speech with two start tokens, both at position 0 of the speech positions (`t3.py` L259, L307 and
L313): `speech_start_positions` gives one position per start token. Devstral closes each row of an image's vectors with
a token, `image_break_token_id` after every row but the last and `image_end_token_id` after that one, and counts its
positions one by one (`processing_pixtral.py`). A weight a stage declares and its component does not hold, and a sound
given with an image to a flow that reads one of them, are refused by name. Both branches, walked on the host up to the
language model. No card."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.audio_utils import auxiliary_weights, speech_start_positions
from neurobrix.core.runtime.prompt_length import image_row_tokens
from tests.unit.flow._component_dtypes import SIDES, WIDE, Reached, Side
from tests.unit.tokenizer_facts import runner

F32 = np.float32
LM = "lm"
SAMPLED = {"max_tokens": 2, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0, "seed": 0}


def _table(rows, step, width=2):
    """A table whose row i holds i * step: a sum of rows says which rows made it."""
    return np.repeat(np.arange(rows, dtype=F32)[:, None] * step, width, axis=1)


def _run_to_the_language_model(flow, monkeypatch):
    """Run `flow` up to its language model's first pass and return what it is handed there, on the host."""
    monkeypatch.setenv("NBX_KV_RECOMPUTE", "1")
    resolved, passes = flow.ctx.variable_resolver.resolved, []

    def execute(component, *_a):
        if component == LM:
            passes.append((np.asarray(resolved["inputs_embeds"].numpy()), np.asarray(resolved["position_ids"].numpy())))
            raise Reached
    flow._ensure_weights_loaded = flow._unload_component_weights = lambda component: None
    flow._execute_component = execute
    with pytest.raises(Reached):
        flow.execute()
    return passes[0]


# -- the speech start tokens -----------------------------------------------------------------------------------------

START, AUX = 7, {"text_emb": "t.weight", "speech_emb": "s.weight", "text_pos_emb": "tp.weight", "speech_pos_emb": "sp.weight",
                 "speech_head": "h.weight"}


def _speech_flow(side, tmp_path, monkeypatch, positions, declared=AUX, held=tuple(AUX.values())):
    """The speech language model's flow over a text [2, 3], one conditioning vector of -1 and tables told apart by
    their scale: text 1, speech 10, text positions 100, speech positions 1000 (row i holds (i + 1) * 1000)."""
    if side.name == "pytorch":
        import neurobrix.pytorch.core.flow.tts_llm as module
        flow = object.__new__(module.TTSLLMEngine)
        flow._tokenize_tts_prompt = lambda defaults, device: side.tensor(np.array([[2, 3]]))
        flow._build_conditioning = lambda *a, **k: side.tensor(np.full((1, 1, 2), -1, F32))
    else:
        import neurobrix.triton.flow.tts_llm as module
        flow = object.__new__(module.TritonTTSLLMEngine)
        monkeypatch.setattr(module, "_nbx_device", SimpleNamespace(select=lambda i: None))
        monkeypatch.setattr(module, "tts_llm_text_ids", lambda *a: [2, 3])
        flow._build_conditioning_via_graph = lambda *a, **k: np.full((1, 1, 2), -1, F32)
    monkeypatch.setattr(module, "speech_contract", lambda ctx: None)
    stages = [{"component": LM, "execution": "autoregressive", "auxiliary_weights": declared}]
    flow.ctx = side.context(tmp_path, {LM: WIDE}, {"flow": {"type": "tts_llm", "stages": stages, "audio": {"stages": stages}}},
                            {LM: {}}, {"global.prompt": "hi", "global.seed": 0}, {**SAMPLED, "speech_start_token_id": START, "speech_stop_token_id": 8,
                                                      "guidance_scale": 0.0, **({} if positions is None else {"speech_start_positions": positions})})
    (tmp_path / "components" / LM / "profile.json").write_text(json.dumps({"config": {"guidance_mode": "none"}}))
    tables = {"t.weight": _table(9, 1), "s.weight": _table(9, 10), "tp.weight": _table(9, 100),
              "sp.weight": _table(9, 1000) + 1000, "h.weight": _table(9, 1)}
    flow.ctx.executors[LM]._weights = {k: side.tensor(tables[k]) for k in held}
    flow._run_voice_encoder = lambda *a: None
    return flow


@SIDES
@pytest.mark.parametrize("positions, starts", [([0, 0], [1070, 1070]), ([0], [1070]), ([0, 2], [1070, 3070])])
def test_the_speech_starts_with_one_token_per_position_the_container_gives(side, positions, starts, tmp_path, monkeypatch):
    embeds, places = _run_to_the_language_model(
        _speech_flow(Side(side, monkeypatch), tmp_path, monkeypatch, positions), monkeypatch)
    assert embeds[0, :, 0].tolist() == [-1, 2, 103, *starts]
    assert places.tolist() == [list(range(3 + len(starts)))]


@SIDES
def test_a_speech_model_without_learned_positions_writes_as_many_start_tokens(side, tmp_path, monkeypatch):
    """With a position table, one start row would spread over the two positions; without one it would stay alone."""
    declared = {role: key for role, key in AUX.items() if role != "speech_pos_emb"}
    embeds, places = _run_to_the_language_model(
        _speech_flow(Side(side, monkeypatch), tmp_path, monkeypatch, [0, 0], declared, tuple(declared.values())), monkeypatch)
    assert embeds[0, :, 0].tolist() == [-1, 2, 103, 70, 70]
    assert places.tolist() == [[0, 1, 2, 3, 4]]


@SIDES
def test_a_speech_model_that_does_not_say_where_it_starts_is_refused(side, tmp_path, monkeypatch):
    with pytest.raises(ContractRefusal, match="speech_start_positions"):
        _refused(_speech_flow(Side(side, monkeypatch), tmp_path, monkeypatch, None))


@SIDES
def test_a_speech_model_without_a_weight_its_stage_declares_is_refused(side, tmp_path, monkeypatch):
    """The learned positions were left out with a warning, and the speech decoded without them."""
    with pytest.raises(RuntimeError, match="does not hold: {'speech_pos_emb': 'sp.weight'}"):
        _refused(_speech_flow(Side(side, monkeypatch), tmp_path, monkeypatch, [0, 0],
                              held=[k for k in AUX.values() if k != "sp.weight"]))


def _refused(flow):
    flow._ensure_weights_loaded = flow._unload_component_weights = lambda component: None
    flow.execute()


def test_a_weight_is_read_under_the_very_key_its_stage_declares():
    """A key that only ends like the declared one is another weight."""
    with pytest.raises(RuntimeError, match="does not hold: {'text_emb': 'text_emb.weight'}"):
        auxiliary_weights({"other.text_emb.weight": 1}, {"text_emb": "text_emb.weight"}, "stage")
    assert auxiliary_weights({"a": 1, "b": 2}, {"x": "b"}, "stage") == {"x": 2}


@pytest.mark.parametrize("positions", [[], [0, -1], [True], ["0"], [0.0]])
def test_positions_that_are_not_positions_are_refused(positions):
    with pytest.raises(RuntimeError, match="speech_start_positions"):
        speech_start_positions({"speech_start_positions": positions}, "defaults")


# -- the tokens that close an image's rows ---------------------------------------------------------------------------

VISION, BREAK, END = "vision", 12, 13
LM_CONFIG = {"image_break_token_id": BREAK, "image_end_token_id": END}


def _image_flow(side, tmp_path, monkeypatch, position_rank=2, lm_config=LM_CONFIG, resolved=None):
    """A vision-language flow over an image of 2 rows of 3 merged patches (vectors 100 to 105) between the text
    tokens [5, 6] and [8]; a token's row of the table holds its id."""
    if side.name == "pytorch":
        import neurobrix.pytorch.core.flow.vlm as module
        flow = object.__new__(module.VLMEngine)
    else:
        import neurobrix.triton.flow.vlm as module
        flow = object.__new__(module.TritonVLMEngine)

        class Whole:      # the context in one piece: writing into a slice of it needs a card
            def __init__(self, initial, max_tokens):
                self.view = lambda: initial
                self.last = lambda: initial[:, -1:]
        monkeypatch.setattr(module, "_ContextEmbedsBuffer", Whole)
    vlm = {"vision_component": VISION, "lm_component": LM, "image_token_id": 9, "spatial_merge_size": 2,
           "input": {"image_variable": "global.pixel_values", "prompt_variable": "global.prompt"},
           "preprocessing": {"type": "longest_edge_patch_grid", "patch_size": 2}}
    places = {2: ["B", "S"], 3: [3, "B", "S"]}[position_rank]
    flow.ctx = side.context(
        tmp_path, {LM: WIDE, VISION: WIDE}, {"flow": {"type": "vlm", "vlm": vlm}},
        {LM: {"inputs_embeds": ["B", "S", 2], "position_ids": places}, VISION: {"pixel_values": [1, 3, "h", "w"]}},
        {"global.prompt": "hi", "global.pixel_values": side.tensor(np.zeros((1, 3, 8, 12), F32)),
         "global.image_sizes": side.tensor(np.array([[8, 12]])), **(resolved or {})}, {**SAMPLED, "lm_config": lm_config})
    flow.ctx.modules["tokenizer"] = runner(eos_token_id=0, pad_token_id=0, bos_token_id=1)
    flow.ctx.executors[LM]._weights = {"embed_tokens.weight": side.tensor(_table(16, 1))}
    flow._tokenize_around_span = lambda *a: ([5, 6], [8])
    flow._get_embed_weight = lambda name: side.tensor(_table(16, 1))
    flow._get_component_output = lambda name: side.tensor(_table(6, 1)[None] + 100)
    return flow


@SIDES
@pytest.mark.parametrize("position_rank", [2, 3])
def test_each_row_of_an_image_is_closed_by_its_token_and_counted_one_by_one(side, position_rank, tmp_path, monkeypatch):
    embeds, places = _run_to_the_language_model(
        _image_flow(Side(side, monkeypatch), tmp_path, monkeypatch, position_rank), monkeypatch)
    assert embeds[0, :, 0].tolist() == [5, 6, 100, 101, 102, BREAK, 103, 104, 105, END, 8]
    planes = places.reshape(-1, 11)
    assert len(planes) == (1 if position_rank == 2 else 3)
    assert all(p.tolist() == list(range(11)) for p in planes)


@SIDES
@pytest.mark.parametrize("missing", sorted(LM_CONFIG))
def test_an_image_without_a_token_that_closes_its_rows_is_refused_by_name(side, missing, tmp_path, monkeypatch):
    kept = {k: v for k, v in LM_CONFIG.items() if k != missing}
    flow = _image_flow(Side(side, monkeypatch), tmp_path, monkeypatch, lm_config=kept)
    flow._execute_component = lambda *a: None
    with pytest.raises(ContractRefusal, match=missing):
        _refused(flow)


def test_an_image_of_one_row_has_only_the_closing_token():
    assert image_row_tokens(LM_CONFIG, 1, "lm_config") == [END]
    assert image_row_tokens(LM_CONFIG, 3, "lm_config") == [BREAK, BREAK, END]


# -- one modality per request ----------------------------------------------------------------------------------------

@SIDES
@pytest.mark.parametrize("seen", ["global.pixel_values", "global.pixel_values_videos"])
def test_a_sound_given_with_what_is_seen_is_refused_and_not_left_unread(side, seen, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    flow = _image_flow(side, tmp_path, monkeypatch, resolved={"global.audio_path": "clip.wav"})
    resolved = flow.ctx.variable_resolver.resolved
    resolved[seen] = resolved.pop("global.pixel_values")
    with pytest.raises(RuntimeError, match="would leave the sound unread"):
        _refused(flow)


@pytest.mark.parametrize("places", [[0, 0], [0]])
def test_the_kernel_census_prefills_one_start_token_per_declared_position(monkeypatch, places):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    import derived_census as D
    from neurobrix.triton.flow import tts_llm
    graphs = {tts_llm.COND_ENCODER: {"tensors": {"out": {"shape": [1, 34, 8]}}, "output_tensor_ids": ["out"]},
              "t3": {"tensors": {"input::inputs_embeds": {"shape": [2, 9, 8]}}}}
    monkeypatch.setattr(D, "raw_graph", lambda _model, comp: graphs[comp])
    monkeypatch.setattr(D, "container_tokenizer", lambda _model: None)
    monkeypatch.setattr(tts_llm, "tts_llm_text_ids", lambda _tok, _prompt, _defaults: [5] * 7)
    monkeypatch.setattr(D, "_decoder_sites", lambda _model, lm, _plan, first, most, _shapes: (lm, first, most))
    topo = {"flow": {"audio": {"stages": [{"component": "t3", "execution": "autoregressive"}]}}}
    site = D._tts_llm_sites("speaker", topo, {"speech_start_positions": places}, {}, "hello", 50)
    assert site[:2] == ("t3", 34 + 7 + len(places))
