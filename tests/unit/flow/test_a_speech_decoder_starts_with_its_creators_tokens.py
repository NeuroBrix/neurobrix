"""A speech decoder starts with the tokens its creator writes, at the positions its creator gives them.

chatterbox starts its speech with two start tokens, both at position 0 of the speech positions (`t3.py` L259, L307 and
L313): `speech_start_positions` gives one position per start token. A weight a stage declares and its component does not
hold is refused by name. Both branches, walked on the host up to the language model. No card."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.audio_utils import auxiliary_weights, speech_start_positions
from neurobrix.core.runtime.graph_executor import GraphExecutor
from tests.unit.flow._component_dtypes import SIDES, WIDE, Reached, Side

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


START, AUX = 7, {"text_emb": "t.weight", "speech_emb": "s.weight", "text_pos_emb": "tp.weight", "speech_pos_emb": "sp.weight",
                 "speech_head": "h.weight"}


def _speech_flow(side, tmp_path, monkeypatch, positions, declared=AUX, held=tuple(AUX.values())):
    """The speech language model's flow over a text [2, 3], one conditioning vector of -1 and tables told apart by
    their scale: text 1, speech 10, text positions 100, speech positions 1000 (row i holds (i + 1) * 1000)."""
    if side.name == "pytorch":
        import neurobrix.pytorch.core.flow.tts_llm as module
        flow = object.__new__(module.TTSLLMEngine)
        flow._tokenize_tts_prompt = lambda *_: side.tensor(np.array([[2, 3]]))
        flow._build_conditioning = lambda *a, **k: side.tensor(np.full((1, 1, 2), -1, F32))
    else:
        import neurobrix.triton.flow.tts_llm as module
        flow = object.__new__(module.TritonTTSLLMEngine)
        monkeypatch.setattr(module, "_nbx_device", SimpleNamespace(select=lambda i: None))
        monkeypatch.setattr(module, "tts_llm_text_ids", lambda *a: [2, 3])
        flow._build_conditioning_via_graph = lambda *a, **k: np.full((1, 1, 2), -1, F32)
    monkeypatch.setattr(module, "speech_contract", lambda ctx: None)
    stages = [{"component": "ve", "execution": "forward", "role": "speaker_embedding"},
              {"component": LM, "execution": "autoregressive", "role": "speech_lm", "auxiliary_weights": declared}]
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
    executor = GraphExecutor.__new__(GraphExecutor)
    executor._weights = {"other.text_emb.weight": 1, "b": 2}
    with pytest.raises(RuntimeError, match="does not hold: {'text_emb': 'text_emb.weight'}"):
        auxiliary_weights(executor, {"component": LM, "auxiliary_weights": {"text_emb": "text_emb.weight"}})
    assert auxiliary_weights(executor, {"component": LM, "auxiliary_weights": {"x": "b"}}) == {"x": 2}
    with pytest.raises(ContractRefusal, match="'auxiliary_weights'"):
        auxiliary_weights(executor, {"component": LM})
    executor._weights = None
    assert executor.held_weight("b") is None


@pytest.mark.parametrize("positions", [[], [0, -1], [True], ["0"], [0.0]])
def test_positions_that_are_not_positions_are_refused(positions):
    with pytest.raises(RuntimeError, match="speech_start_positions"):
        speech_start_positions({"speech_start_positions": positions}, "defaults")


@pytest.mark.parametrize("places", [[0, 0], [0]])
def test_the_kernel_census_prefills_one_start_token_per_declared_position(monkeypatch, tmp_path, places):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    import derived_census as D
    from neurobrix.core.flow import tts_llm
    from neurobrix.core.runtime.speech_model import COND_ENCODER
    graph = tmp_path / "speaker" / "components" / COND_ENCODER / "graph.json"
    graph.parent.mkdir(parents=True)
    graph.write_text(json.dumps({"tensors": {"out": {"shape": [1, 34, 8]}}, "output_tensor_ids": ["out"]}), encoding="utf-8")
    monkeypatch.setattr(D, "CACHE", tmp_path)
    monkeypatch.setattr(D, "raw_graph", lambda _model, comp: {"tensors": {"input::inputs_embeds": {"shape": [2, 9, 8]}}})
    monkeypatch.setattr("neurobrix.core.module.tokenizer.sp_tokenizer.load_tokenizer_from_path", lambda *_: None)
    monkeypatch.setattr(tts_llm, "tts_llm_text_ids", lambda *_: [5] * 7)
    monkeypatch.setattr(D, "_decoder_sites", lambda _model, lm, _plan, first, _shapes: (lm, first))
    topo = {"flow": {"stages": [{"component": "ve", "execution": "forward", "role": "speaker_embedding"},
                                           {"component": "t3", "execution": "autoregressive", "role": "speech_lm"}]}}
    site = D._tts_llm_sites("speaker", topo, {"speech_start_positions": places}, {}, "hello")
    assert site == ("t3", 34 + 7 + len(places))


def _spoken(side, tmp_path, monkeypatch, drawn, most, places=None, **census):
    """(the ids given to the speech leg, the rows of the decoder's context at each of its passes) of a decode that
    draws `drawn`, bounded at `most`; `places` receives the positions of each pass."""
    flow = _speech_flow(side, tmp_path, monkeypatch, [0])
    monkeypatch.setenv("NBX_KV_RECOMPUTE", "1")
    module, resolved = __import__(type(flow).__module__, fromlist=["x"]), flow.ctx.variable_resolver.resolved
    ids, rows, said = iter(drawn), [], []
    monkeypatch.setattr(module, "draw_from_masked_logits", lambda *a, **k: next(ids))
    for name, value in census.items():
        monkeypatch.setattr(module._triton_census, name, value)
    resolved["global.max_tokens"] = most

    def execute(component, *_a):
        rows.append(np.asarray(resolved["inputs_embeds"].numpy())[0, :, 0].tolist())
        if places is not None:
            places.append(np.asarray(resolved["position_ids"].numpy()).reshape(-1).tolist())
        resolved[f"{component}.output_0"] = resolved["inputs_embeds"]
    flow._ensure_weights_loaded = flow._unload_component_weights = lambda component: None
    flow._execute_component = execute
    flow._speak = lambda generated, *_a: said.extend(generated)
    flow.execute()
    return said, rows


@SIDES
def test_a_decode_stops_where_it_is_asked_to(side, tmp_path, monkeypatch):
    from neurobrix import decode_stop
    monkeypatch.setattr(decode_stop, "requested", lambda made: made == 2)
    said, rows = _spoken(Side(side, monkeypatch), tmp_path, monkeypatch, [3, 4, 5], 6)
    assert said == [3, 4] and len(rows) == 2


@pytest.mark.parametrize("pace, drawn, said, lengths", [(2, [3, 4], [3, 3, 3, 4, 4], [4, 7]), (50, [3], [3] * 5, [4]), (0, [3, 8], [3, 8], [4, 5])])
def test_a_census_walk_repeats_the_token_up_to_the_next_size_class_or_the_bound(pace, drawn, said, lengths, tmp_path, monkeypatch):
    made, rows = _spoken(Side("triton", monkeypatch), tmp_path, monkeypatch, drawn, 5, pace=lambda n: pace)
    assert made == said and [len(r) for r in rows] == lengths
