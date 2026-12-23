"""The rows a plan counts for a prompt are those its flow writes, and a container that answers and draws gives each
request the values of its kind.

Before: the text a speaking language model is given (its template around the prompt) was planned at the bare prompt's
length, a next-token diffusion's likewise; a question asked to a model that also draws was answered with the sampling,
the bound and the guidance of an image."""
import importlib
import json
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands.run import request_decode_bound
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.placed_prompt import behind_its_system_text
from neurobrix.core.runtime import prompt_length, prompt_rows
from neurobrix.core.runtime.lm_facts import answers_in_words, defaults_of_the_request
from neurobrix.core.runtime.loader import RuntimePackage
from tests.unit.decoder_facts import decoding
from tests.unit.voice_facts import DEFAULTS, speaking

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])


class _Letters:
    """One id a letter; a special token more where the tokenizer adds its own."""
    pad_token_id = None

    def encode(self, text, add_special_tokens=False, padding=False, **_):
        return [1] * add_special_tokens + [ord(c) for c in text]


@pytest.fixture
def count(tmp_path, monkeypatch):
    monkeypatch.setattr(prompt_length, "container_tokenizer", lambda root: _Letters())
    monkeypatch.setattr(prompt_length, "prompt_tokens", lambda root, prompt, *_a, **_kw: len(prompt))

    def rows(kind, defaults, voice=None, flow=None, **generation):
        (tmp_path / "topology.json").write_text(json.dumps(decoding(kind, "lm", generation=generation, **(flow or {}))))
        return prompt_length.run_prompt_tokens(tmp_path, "hi you", defaults, 4, voice=voice)
    return rows


def test_a_speaking_language_model_is_counted_with_its_template_and_its_voice(count):
    asked = {"kind": "autoregressive_generation", "type": "autoregressive_audio"}
    spoken = {"tts_prompt_template": "<{voice}: {text}>", "voices": ["tara", "leo"], "voice": "tara"}
    assert count(**asked, defaults={}) == len("hi you")
    assert count(**asked, defaults=spoken) == len("<tara: hi you>")
    assert count(**asked, defaults=spoken, voice={"global.speaker": "leo"}) == len("<leo: hi you>")
    assert count(**asked, defaults={"tts_prompt_template": "<{text}>"}) == len("<hi you>"), "a template names no voice"
    with pytest.raises(RuntimeError, match="unknown voice 'zoe'"):
        count(**asked, defaults={"voices": ["tara", "leo"]}, voice={"global.speaker": "zoe"})


SAYS = {**DEFAULTS, "tts_system_prompt": "sys", "tts_text_header": "head", "tts_speaker_line": "S{speaker}: {text}\n",
        "tts_speech_header": "say", "tts_voice_header": "voices", "tts_voice_line": "V{speaker}:{voice}\n",
        "max_tokens": None, "max_length_times": 2, "lm_config": {"max_position_embeddings": 4096}}


def test_a_next_token_diffusion_is_counted_at_its_speaker_s_prompt_and_its_cache_at_its_creator_s_bound(count, tmp_path):
    speaking(tmp_path)
    parts = {"next_token_diffusion": {"voice_constants": "voices"}}
    rows = count("next_token_diffusion", SAYS, voice={"global.no_voice": True}, flow=parts)
    assert rows == 1 + len("sys" "head" "S0: hi you\n" "say") + 1, "the tokenizer's own token, the texts, the start of speech"
    assert count("next_token_diffusion", SAYS, flow=parts) == rows + len("voices" "V0:" "\n") + 1 + 3 + 1, "ten samples: three rows"
    flow = SimpleNamespace(flow={"type": "next_token_diffusion", "generation": {"type": "autoregressive_text"}})
    assert request_decode_bound(SimpleNamespace(max_tokens=None), SAYS, flow, None, rows) == 3 * rows
    assert request_decode_bound(SimpleNamespace(max_tokens=5), SAYS, flow, None, rows) == rows + 5


def test_a_flow_that_decodes_nothing_has_no_prompt_to_count(count):
    assert count("iterative_process", {}) is None


# -- a model that answers about images and draws them --------------------------------------------------------------------

BOTH = decoding("autoregressive_generation", "lm", components=("gen_head",), generation={"type": "autoregressive_image", "head_component": "gen_head"},
                vlm={"vision_component": None})
OWN = {"temperature": 1.0, "guidance_scale": 5.0, "max_tokens": 576, "understanding": {"temperature": 0.1, "max_tokens": 512}}


@pytest.mark.parametrize("topology,mode,said", [(BOTH, "text", True), (BOTH, "chat", True), (BOTH, "image", False), (BOTH, None, False),
                                                (decoding("vlm", "lm", generation={"type": "autoregressive_text"}, vlm={"vision_component": None}), "text", False),
                                                (decoding("autoregressive_generation", "lm", generation={"type": "autoregressive_image"}), "text", False)])
def test_the_values_of_an_answer_stand_over_those_of_an_image(topology, mode, said):
    assert answers_in_words(topology, mode) is said
    got = defaults_of_the_request(OWN, topology, {"global.mode": mode})
    assert (got["temperature"], got["max_tokens"]) == ((0.1, 512) if said else (1.0, 576)) and got["guidance_scale"] == 5.0


def test_a_model_that_does_both_without_the_values_of_an_answer_is_refused():
    with pytest.raises(ContractRefusal, match="understanding"):
        defaults_of_the_request({"temperature": 1.0}, BOTH, {"global.mode": "text"})


@BRANCHES
@pytest.mark.parametrize("mode,temperature", [("text", 0.1), ("image", 1.0)])
def test_the_flow_of_a_request_reads_the_values_of_its_kind(branch, mode, temperature):
    if branch == "pytorch":
        pytest.importorskip("torch")
    executor = object.__new__(importlib.import_module(f"neurobrix.{branch}.core.runtime.executor").RuntimeExecutor)
    for name in ("plan", "executors", "modules", "strategy", "_connections_index", "_loop_id", "_persistent_mode", "_binned_request", "kv_tier", "_nbx_path_str", "mode"):
        setattr(executor, name, None)
    executor.pkg = RuntimePackage(None, None, manifest={}, topology=BOTH, variables={}, defaults=OWN)
    executor.variable_resolver = SimpleNamespace(resolved={"global.mode": mode})
    executor.kv_quant, executor.chunked_prefill_tokens, executor.speculative = "none", 0, "none"
    executor._get_primary_device = lambda: "cpu"
    assert executor._flow_context(None, None, None).pkg.defaults["temperature"] == temperature
    assert executor.pkg.defaults is OWN, "the container's own values are not the request's to change"


@BRANCHES
@pytest.mark.parametrize("mode,batch", [("text", 1), ("chat", 1), ("image", 2)])
def test_a_question_is_planned_for_one_sequence_and_an_image_for_its_guided_pair(branch, mode, batch, tmp_path):
    if branch == "pytorch":
        pytest.importorskip("torch")
    (tmp_path / "components" / "gen_head").mkdir(parents=True)
    (tmp_path / "components" / "gen_head" / "profile.json").write_text(json.dumps(
        {"config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}}))
    asked = SimpleNamespace(mode=mode, guidance_scale=None, input_image=None, last_image=None, height=None, width=None)
    got = importlib.import_module(f"neurobrix.{branch}.prism.request_config").request_batch(asked, OWN, 1, BOTH, tmp_path)
    assert got[0] == batch


def test_the_plan_writes_the_prompt_of_an_answer_with_the_answer_s_values(tmp_path, monkeypatch):
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(OWN))
    monkeypatch.setattr(prompt_length, "container_tokenizer", lambda root: _Letters())
    assert prompt_rows._context(BOTH, tmp_path, {"global.mode": "text"}).pkg.defaults["max_tokens"] == 512
    assert prompt_rows._context(BOTH, tmp_path, {"global.mode": "image"}).pkg.defaults["max_tokens"] == 576


def test_a_turn_stands_behind_the_system_text_of_the_request_else_its_container_s():
    own = {"system_prompt": "Help."}
    assert behind_its_system_text("U: a", None, own) == "Help.\n\nU: a"
    assert behind_its_system_text("U: a", "Be brief.", own) == "Be brief.\n\nU: a"
    assert behind_its_system_text("U: a", None, {"system_prompt": ""}) == "U: a"
    assert behind_its_system_text("U: a", None, {}) == "U: a"
    with pytest.raises(RuntimeError):
        behind_its_system_text("U: a", "Be brief.", {})
