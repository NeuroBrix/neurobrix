"""A model that hears is asked by a sound alone, a text alone, or both (contract 2.6 and 2.7.3, amendment 45): a sound alone
is transcribed with the creator's own ids around it; anything else is a turn of the creator's chat template, a place for
each vector of the sound, answered with the values of `conversation`. The scale of the adapter its creator put beside the
language model's weights follows the request: with a sound, without one, or no scale at all.

Each branch's flow is walked on the host to the end of a short answer: the rows handed to the language model at each pass
are read back as the ids of the table they came from (a row of the sound is negative), and the scale beside them."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.audio_llm import adapter_scale, heard_prompt
from neurobrix.core.flow.conversation import is_a_sound_alone
from neurobrix.core.runtime.lm_facts import defaults_of_the_request
from tests.unit.decoder_facts import TABLE, Executor, decoding
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.sound_facts import loading
from tests.unit.vlm_container import MarkTokenizer

LM, PLACE, EOS = "lm", 40, 1
MARKS = {"<sound>": PLACE, "<open>": 41}
FACTS = {"stt_prefix_ids": [5, 6], "stt_suffix_ids": [7, 8], "stt_language_text": "<{language}>", "max_tokens": 3,
         "temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0,
         "lm_config": {"audio_token_id": PLACE, "audio_start_token_id": None, "audio_end_token_id": None},
         "conversation": {"temperature": 0.2, "top_p": 0.9},
         "adapter": {"component": LM, "input": "adapter_scale", "with_sound": 2.0, "without_sound": 0.0}}
SOUND = {"global.audio_path": "a.wav"}


def _topology(order=("audio", "text")):
    return decoding("audio_llm", LM, components=("ear",), prompt_order=list(order), audio={"stages": [
        {"component": "ear", "execution": "forward", "length_output": None}, {"component": LM, "execution": "autoregressive"}]})


def _tokenizer():
    return MarkTokenizer(MARKS, {"audio": "<sound>"})


def _ids(text):
    return _tokenizer().encode(text, padding=False, add_special_tokens=False)


#: a creator that hears each sound of a request as if it were alone
HEARS = {"type": "raw_waveform", "sample_rate": 16000, "sound_loading": loading(), "several_sounds": "apart"}


def _front_end(root, **member):
    (root / "modules" / "processor").mkdir(parents=True, exist_ok=True)
    (root / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps(member))


@pytest.fixture
def prompt_of(tmp_path):
    """`prompt_of(asked, vectors)`: the prompt of a request over a container whose creator joins the parts of a turn with
    `separator` (None: its template takes them apart)."""
    def prompt(asked, vectors, topology=None, separator="", **facts):
        _front_end(tmp_path, **({} if separator is None else {"part_separator": separator}))
        ctx = SimpleNamespace(pkg=SimpleNamespace(defaults={**FACTS, **facts}, topology=topology or _topology(), cache_path=tmp_path),
                              modules={"tokenizer": _tokenizer()},
                              variable_resolver=SimpleNamespace(resolved=asked, get=lambda name, default=None: asked.get(name, default)))
        return heard_prompt(ctx, vectors)
    return prompt


# ---- the prompt -----------------------------------------------------------------------------------------------------

def test_a_sound_alone_is_transcribed_between_its_creator_s_own_ids(prompt_of):
    prompt = prompt_of(SOUND, [3])
    assert prompt.ids == [5, 6, PLACE, PLACE, PLACE, 7, 8]
    assert prompt.pieces() == [("text", 0, 2), ("audio", 0, 3), ("text", 5, 7)]


@pytest.mark.parametrize("language,written", [("fr", "<fr>"), ("auto", ""), ("AUTO", ""), (None, ""), ("", "")])
def test_the_language_of_a_transcription_stands_before_the_last_of_them(prompt_of, language, written):
    assert prompt_of({**SOUND, "global.language": language}, [1]).ids == [5, 6, PLACE, 7, *_ids(written), 8]


def test_a_creator_that_writes_no_language_is_told_none(prompt_of):
    assert prompt_of({**SOUND, "global.language": "fr"}, [1], stt_language_text=None).ids == [5, 6, PLACE, 7, 8]


@pytest.mark.parametrize("order,separator,turn", [(("audio", "text"), "", "<sound><sound>why?"), (("audio", "text"), None, "<sound><sound>why?"), (("text", "audio"), " ", "why? <sound><sound>")])
def test_a_question_about_a_sound_is_a_turn_in_the_creator_s_order(prompt_of, order, separator, turn):
    prompt = prompt_of({**SOUND, "global.prompt": "why?", "global.language": "fr"}, [2], _topology(order), separator)
    assert prompt.ids == _ids(f"<user>{turn}<bot>")
    at = prompt.ids.index(PLACE)
    assert ("audio", 0, 2) in prompt.pieces() and prompt.runs[0][1:3] == (at, at + 2)


def test_a_text_alone_is_a_turn_and_so_is_a_sound_with_a_system_text(prompt_of):
    assert prompt_of({"global.prompt": "why?"}, []).ids == _ids("<user>why?<bot>")
    assert prompt_of({"global.prompt": "why?", "global.system": "so"}, []).ids == _ids("[so]<user>why?<bot>")
    assert prompt_of({**SOUND, "global.system": "so"}, [1]).ids == _ids("[so]<user><sound><bot>")


def test_the_token_a_creator_opens_a_sound_with_is_written_before_it(prompt_of):
    lm = {**FACTS["lm_config"], "audio_start_token_id": 41}
    assert prompt_of({**SOUND, "global.prompt": "why?"}, [1], lm_config=lm).ids == _ids("<user><open><sound>why?<bot>")


def test_an_order_the_container_does_not_state_is_refused(prompt_of):
    topology = _topology()
    del topology["flow"]["prompt_order"]
    with pytest.raises(ContractRefusal, match="topology.json flow has no 'prompt_order'"):
        prompt_of({**SOUND, "global.prompt": "why?"}, [1], topology)


# ---- what the request is, and its values ------------------------------------------------------------------------------

@pytest.mark.parametrize("asked,alone", [(SOUND, True), ({**SOUND, "global.prompt": " "}, True), ({**SOUND, "global.prompt": "x"}, False),
                                         ({**SOUND, "global.system": "x"}, False), ({"global.prompt": "x"}, False), ({}, False)])
def test_a_transcription_is_a_sound_with_nothing_said_about_it(asked, alone):
    assert is_a_sound_alone(asked) is alone
    got = defaults_of_the_request(FACTS, _topology(), asked)
    assert (got["temperature"], got["top_p"], got["max_tokens"]) == ((0.0, 1.0, 3) if alone else (0.2, 0.9, 3))


def test_a_model_that_answers_without_the_values_of_an_answer_is_refused():
    facts = {k: v for k, v in FACTS.items() if k != "conversation"}
    assert defaults_of_the_request(facts, _topology(), SOUND) == facts
    with pytest.raises(ContractRefusal, match="conversation"):
        defaults_of_the_request(facts, _topology(), {"global.prompt": "x"})


def test_the_scale_of_the_adapter_follows_the_sound():
    assert adapter_scale(FACTS, True) == (LM, "adapter_scale", 2.0) and adapter_scale(FACTS, False) == (LM, "adapter_scale", 0.0)
    assert adapter_scale({"adapter": None}, True) is None
    with pytest.raises(ContractRefusal, match="adapter"):
        adapter_scale({}, True)
    for gone in FACTS["adapter"]:
        kept = {k: v for k, v in FACTS["adapter"].items() if k != gone}
        with pytest.raises(ContractRefusal, match=gone):
            for heard in (True, False):
                adapter_scale({"adapter": kept}, heard)


# ---- the flow of each branch ------------------------------------------------------------------------------------------

class _Asked:
    """One flow over one container, asked several requests in turn, as a served model is."""

    def __init__(self, side, tmp_path, monkeypatch, plan=None, **facts):
        self.side, self.facts, self.topology = Side(side, monkeypatch), {**FACTS, **facts}, _topology()
        self.plan = plan or {LM: "float16", "ear": "float32"}
        if side == "pytorch":
            import neurobrix.pytorch.core.flow.audio_llm as module
            import neurobrix.pytorch.core.flow.audio_utils as front
            import neurobrix.pytorch.core.module.autoregressive.samplers as samplers
            self.engine, names = module.AudioLLMEngine, ("preprocess_audio_input", "postprocess_text_output")
        else:
            import neurobrix.triton.audio_frontend as front
            import neurobrix.triton.flow.audio_llm as module
            import neurobrix.triton.samplers as samplers
            self.engine, names = module.TritonAudioLLMEngine, ("preprocess_audio_input_np", "postprocess_text_output_np")
        self.read, self.sampler, self.left = [], samplers.CombinedSampler, []
        monkeypatch.setattr(front, names[0], lambda *a: self.read.append("the sound"))
        monkeypatch.setattr(front, names[1], lambda *a: None)
        monkeypatch.setattr(samplers, "CombinedSampler", lambda cfg: self.read.append(cfg) or self.sampler(cfg))
        monkeypatch.setattr(samplers, "sample_next_id", lambda s, logits, ids, **_: (11, 12, EOS)[len(ids)])
        rows = np.repeat(np.arange(1200, dtype=np.float32)[:, None], 4, axis=1)
        self.table, self.tmp_path = self.side.tensor(rows, "float32"), tmp_path

    def ask(self, asked, served=True):
        """[(the ids of the rows, the scale under each name it is read by, its dtype) of each pass], and the parts run;
        `places` holds the positions of each pass."""
        resolved, passes, ran, self.places = dict(asked), [], [], []
        ctx = self.side.context(self.tmp_path, self.plan, self.topology, {}, resolved,
                                defaults_of_the_request(self.facts, self.topology, asked), {LM: {TABLE: self.table}})
        ctx.persistent_mode = served
        _front_end(self.tmp_path, part_separator="", **HEARS)
        ctx.modules["tokenizer"] = _tokenizer()
        ctx.executors["ear"] = Executor(_dag=None)
        flow = object.__new__(self.engine)
        flow.ctx = ctx

        def execute(component, *_):
            ran.append(component)
            if component == "ear":
                resolved["ear.output_0"] = self.side.tensor(np.full((1, 6, 4), -1.0, np.float32), "float32")
                return
            embeds = resolved["inputs_embeds"]
            assert resolved["global.inputs_embeds"] is embeds and self.side.dtype_of(embeds) == self.plan[LM]
            scales = [resolved.get(name) for name in ("global.adapter_scale", "adapter_scale")]
            self.places.append(np.asarray(resolved["position_ids"].numpy()).reshape(-1).tolist())
            passes.append(([int(v) for v in self._host(embeds)[0, :, 0]],
                           [None if s is None else self._host(s).tolist() for s in scales],
                           {self.side.dtype_of(s) for s in scales if s is not None}))
            resolved[f"{LM}.output_0"] = embeds
        flow._execute_component = execute
        flow._ensure_weights_loaded = lambda component: None
        flow._unload_component_weights = lambda component: self.left.append((component, ran.count(component)))
        flow.execute()
        assert resolved["global.generated_token_ids"] == [11, 12, EOS]
        return passes, ran

    def _host(self, tensor):
        return tensor.float().numpy() if self.side.name == "pytorch" else tensor.to(_float32()).numpy()


def _float32():
    from nbxtensor import DType
    return DType.float32


@SIDES
def test_a_served_model_is_asked_a_sound_then_a_text_then_a_sound(side, tmp_path, monkeypatch):
    """The scale and the prompt are those of each request, at its first pass and at every one after."""
    model = _Asked(side, tmp_path, monkeypatch)
    heard = [5, 6, *[-1] * 6, 7, 8]
    said = _ids("<user>why?<bot>")
    for asked, rows, scale, parts in ((SOUND, heard, 2.0, ["ear"]), ({"global.prompt": "why?"}, said, 0.0, []), (SOUND, heard, 2.0, ["ear"])):
        model.read.clear()
        passes, ran = model.ask(asked)
        assert passes[0][0] == rows and len(passes) == 3
        assert [p[0][-1] for p in passes[1:]] == [11, 12], "each pass after the first reads the token drawn"
        assert all(p[1] == [[scale], [scale]] and p[2] == {"float16"} for p in passes)
        assert ran == [*parts, LM, LM, LM]
        assert ("the sound" in model.read) is bool(parts), "a request without a sound reads none"


@SIDES
def test_a_question_about_a_sound_is_answered_with_the_adapter_and_the_values_of_an_answer(side, tmp_path, monkeypatch):
    model = _Asked(side, tmp_path, monkeypatch, suppress_tokens=[PLACE])
    passes, _ = model.ask({**SOUND, "global.prompt": "why?"})
    assert passes[0][0] == [-1 if i == PLACE else i for i in _ids("<user>" + "<sound>" * 6 + "why?<bot>")] and passes[0][1] == [[2.0], [2.0]]
    drawn = model.read[-1]
    assert (drawn["temperature"], drawn["top_p"], drawn["suppress_tokens"]) == (0.2, 0.9, (PLACE,))


@SIDES
def test_the_scale_is_made_at_the_dtype_of_the_component_that_reads_it(side, tmp_path, monkeypatch):
    model = _Asked(side, tmp_path, monkeypatch, adapter={**FACTS["adapter"], "component": "ear"})
    assert model.ask(SOUND)[0][0][2] == {"float32"}


@SIDES
def test_a_model_without_an_adapter_is_given_no_scale(side, tmp_path, monkeypatch):
    model = _Asked(side, tmp_path, monkeypatch, adapter=None)
    for asked in (SOUND, {"global.prompt": "why?"}):
        assert all(p[1] == [None, None] for p in model.ask(asked)[0])


@SIDES
@pytest.mark.parametrize("beams", [1, 2])
def test_an_id_its_creator_never_draws_is_drawn_by_no_beam(side, beams, tmp_path, monkeypatch):
    model = _Asked(side, tmp_path, monkeypatch, plan={LM: "float32", "ear": "float32"}, suppress_tokens=[2], length_penalty=1.0)
    resolved = {**SOUND, "global.beam_size": beams}
    ctx = model.side.context(tmp_path, model.plan, model.topology, {}, resolved,
                             defaults_of_the_request(model.facts, model.topology, resolved), {LM: {TABLE: model.table}})
    _front_end(tmp_path, part_separator="")
    ctx.modules["tokenizer"], ctx.executors["ear"] = _tokenizer(), Executor(_dag=None)
    flow = object.__new__(model.engine)
    flow.ctx = ctx

    def execute(component, *_):
        if component == "ear":
            resolved["ear.output_0"] = model.side.tensor(np.full((1, 6, 4), -1.0, np.float32), "float32")
            return
        rows = np.tile(np.array([0, 0, 9, 5], np.float32), (1, int(resolved["inputs_embeds"].shape[1]), 1))
        resolved[f"{LM}.output_0"] = model.side.tensor(rows, "float32")         # the banned id leads at every step
    flow._execute_component = execute
    flow._ensure_weights_loaded = flow._unload_component_weights = lambda component: None
    if beams == 1:          # one beam is the sampler: it is told the same ids
        flow.execute()
        assert model.read[-1]["suppress_tokens"] == (2,)
        return
    flow.execute()
    drawn = resolved["global.generated_token_ids"]
    assert drawn and set(drawn) == {3}


def _two_sounds(text="why?"):
    return {"global.messages": [{"role": "user", "content": [{"type": "audio", "path": "a.wav"}, {"type": "audio", "path": "b.wav"},
                                                              {"type": "text", "text": text}]}]}


def test_each_sound_of_a_turn_has_its_own_places(prompt_of):
    prompt = prompt_of(_two_sounds(), [2, 1])
    assert prompt.ids == _ids("<user><sound><sound><sound>why?<bot>") and [run[1:4] for run in prompt.runs] == [(1, 3, 0), (3, 4, 2)]


@SIDES
def test_the_part_that_hears_leaves_after_the_last_sound(side, tmp_path, monkeypatch):
    asked = _Asked(side, tmp_path, monkeypatch)
    passes, ran = asked.ask(_two_sounds(), served=False)
    assert ran[:2] == ["ear", "ear"] and passes[0][0].count(-1) == 12
    assert [at for name, at in asked.left if name == "ear"] == [2]
