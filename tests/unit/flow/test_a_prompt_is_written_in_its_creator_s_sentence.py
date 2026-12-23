"""An image or video prompt is written in the container's `prompt_template` (contract 2.7.4) before any text encoder
reads it, and every text encoder reads it through its own tokenizer, in both branches."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.iterative_steps import IterativeSteps
from neurobrix.core.module.text.written_prompt import written_prompt
from tests.unit.tokenizer_facts import prompt_facts

OPEN_SORA = "{sentence_with_fps} 4 motion score."          # hpcaitech/Open-Sora 7ad6a96a scripts/diffusion/inference.py


@pytest.mark.parametrize("template, prompt, want", [
    (None, " a {cat} ", " a {cat} "),
    ("{} motion score: 30.", " a {cat} ", " a {cat}  motion score: 30."),
    (OPEN_SORA, "  raining, sea ", "raining, sea. 24 FPS. 4 motion score."),
    (OPEN_SORA, "raining, sea.", "raining, sea. 24 FPS. 4 motion score."),
    (OPEN_SORA, "raining, sea. 16 FPS.", "raining, sea. 16 FPS. 4 motion score."),
    (OPEN_SORA, "raining, sea. 16 FPS", "raining, sea. 16 FPS. 4 motion score."),
    (OPEN_SORA, "16 FPS. raining", "16 FPS. raining. 24 FPS. 4 motion score."),
])
def test_the_prompt_is_the_creator_s_sentence(template, prompt, want):
    assert written_prompt(prompt, {"prompt_template": template, "fps": 24}, {}) == want


def test_the_request_s_rate_and_template_come_first():
    defaults = {"prompt_template": OPEN_SORA, "fps": 24}
    assert written_prompt("sea", defaults, {"global.fps": 12}) == "sea. 12 FPS. 4 motion score."
    assert written_prompt("sea", defaults, {"global.prompt_template": "{}"}) == "sea"


@pytest.mark.parametrize("template", ["", "no mark", "{} {}", "{} {sentence_with_fps}", "{text}", "{} {text}"])
def test_a_template_that_does_not_hold_the_prompt_once_is_refused_by_name(template):
    with pytest.raises(ContractRefusal, match="prompt_template"):
        written_prompt("sea", {"prompt_template": template, "fps": 24}, {})


@pytest.mark.parametrize("defaults, named", [({}, "prompt_template"), ({"prompt_template": OPEN_SORA}, "fps")])
def test_a_value_the_container_does_not_declare_is_refused_by_name(defaults, named):
    with pytest.raises(ContractRefusal, match=named):
        written_prompt("sea", defaults, {})


class _Tokenizer:
    """Ids of a sentence, framed and padded as a T5 tokenizer frames it: its words' lengths, 1 at the end, 0 after."""

    def __init__(self, first, **facts):
        self.first, self.texts = first, []
        self.facts = SimpleNamespace(diffusion_prompt=lambda: prompt_facts(**{"max_sequence_length": 8, **facts}))

    def encode_with_mask(self, text, max_length, padding, add_special_tokens):
        self.texts.append(text)
        ids = [self.first + len(word) for word in text.split()][:max_length - 1] + [1]
        return {"input_ids": ids + [0] * (max_length - len(ids)),
                "attention_mask": [1] * len(ids) + [0] * (max_length - len(ids))}


@pytest.fixture(params=["pytorch", "triton"])
def processor(request, monkeypatch):
    """The branch's TextProcessor, its tensors left as int64 arrays."""
    import importlib
    monkeypatch.setattr(branch_door, "_CHOSEN", [request.param])
    module = importlib.import_module(f"neurobrix.{request.param}.core.module.text.processor")
    monkeypatch.setattr(module, "facts_of", lambda tokenizer, where: tokenizer.facts)
    monkeypatch.setattr(module.TextProcessor, "_place", staticmethod(lambda ids, device: np.asarray(ids).tolist()))
    return module.TextProcessor


def _flow(tokenizers, components, resolved, template="{} on a hill"):
    flow = IterativeSteps.__new__(IterativeSteps)
    flow.ctx = SimpleNamespace(
        modules=tokenizers, primary_device="cpu", variable_resolver=SimpleNamespace(resolved=resolved),
        pkg=SimpleNamespace(defaults={"prompt_template": template}, topology={"components": {c: {} for c in components}}))
    return flow


def test_every_text_encoder_reads_the_written_prompt_through_its_own_tokenizer(processor):
    one, two = _Tokenizer(10), _Tokenizer(20, use_attention_mask=False)
    resolved = {"global.prompt": "a cat"}
    _flow({"tokenizer": one, "tokenizer_2": two}, ["transformer", "text_encoder", "text_encoder_2", "vae"],
          resolved)._preprocess_inputs()
    assert one.texts == two.texts == ["a cat on a hill"]
    assert resolved.pop("global.prompt") == "a cat"
    assert resolved == {"global.input_ids": [11, 13, 12, 11, 14, 1, 0, 0], "global.attention_mask": [1] * 6 + [0] * 2,
                        "global.input_ids_2": [21, 23, 22, 21, 24, 1, 0, 0]}


def test_an_encoder_without_its_tokenizer_is_refused_by_name(processor):
    flow = _flow({"tokenizer": _Tokenizer(10)}, ["text_encoder", "text_encoder_2"], {"global.prompt": "a cat"})
    with pytest.raises(RuntimeError, match="tokenizer_2"):
        flow._preprocess_inputs()


@pytest.mark.parametrize("modules, resolved", [({}, {"global.prompt": "a cat"}), ({"tokenizer": _Tokenizer(10)}, {})])
def test_a_flow_with_no_tokenizer_or_no_prompt_tokenizes_nothing(modules, resolved):
    before = dict(resolved)
    _flow(modules, ["text_encoder"], resolved)._preprocess_inputs()
    assert resolved == before


def test_both_forward_pass_handlers_prepare_the_prompt_the_same_way():
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow.forward_pass import ForwardPassHandler
    from neurobrix.triton.flow.forward_pass import TritonForwardPassHandler
    for handler in (ForwardPassHandler, TritonForwardPassHandler):
        assert handler._preprocess_inputs is IterativeSteps._preprocess_inputs


@pytest.mark.parametrize("policy, text, ids, mask", [
    ("empty_masked", "", [0] * 8, [0] * 8),                                 # genmo's empty negative: the end mark too
    ("empty_masked", "a", [11, 1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]),
    ("empty_masked", " ", [1, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0]),
    ("none", "", [1, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0]),
])
def test_an_empty_prompt_is_masked_whole_when_its_creator_masks_it(processor, policy, text, ids, mask):
    tokenizer = _Tokenizer(10, text_normalization=policy)
    processor_of = processor(tokenizer, {}, {}, SimpleNamespace(get=lambda *a, **k: None))
    assert processor_of.tokenize_negative("cpu", negative_prompt=text) == (ids, mask)
    assert processor_of.tokenize_for_diffusion(text, "cpu") == (ids, mask)
