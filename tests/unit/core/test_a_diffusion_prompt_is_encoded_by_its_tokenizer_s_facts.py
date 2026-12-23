"""A diffusion prompt is encoded by its tokenizer's facts (container contract 2.3, red line 23).

The image and video text encoders read their prompt-encoding facts from `modules/<tok>/tokenizer_config.json` and
nowhere else: `max_sequence_length`, `prefix_inclusive_sequence_length`, `complex_human_instruction`,
`text_normalization`, `text_embedding_padding_policy`, `use_attention_mask`, `use_chat_template`,
`chat_template_kwargs`. Each is refused by name when absent or outside its type, only when a diffusion text path asks
for it (a chat model's tokenizer never carries them). The topology's `extracted_values`, the build's
`shapes.input_ids` stimulus length and `model_type` are read by none of these files.

Mutants seen RED (2026-12-22): the CHI cut length read from `max_sequence_length` instead of the prefix-inclusive
length; `trim_then_zero_pad` not padding up; `pad_to_max` zeroing the pad positions; `none` padding the tokenizer;
the negative prompt left uncleaned; the mask returned under `use_attention_mask` false; a missing chat template
passed through; the `(chi is None) != (prefix is None)` check removed; the dtype read back from the topology.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.components.handlers.text_encoder_handler import (
    TextEncoderComponentHandler as TE,
    finalized_text_length,
)
from neurobrix.core.module.text.processor import diffusion_max_length
from neurobrix.core.module.tokenizer.contract import (
    TEXT_EMBEDDING_PADDING_POLICIES,
    diffusion_prompt_facts,
    tokenizer_facts,
    tokenizer_of_text_encoder,
)
from tests.unit.tokenizer_facts import DIFFUSION, config, diffusion_config, prompt_facts

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
WHERE = "M modules/tokenizer/tokenizer_config.json"
CHI = {"complex_human_instruction": ["inst a", "inst b:"], "prefix_inclusive_sequence_length": 12}


# -- the reader: each key, each refusal by name ---------------------------------------------------------------------

@pytest.mark.parametrize("key,value", [
    ("max_sequence_length", 300),
    ("text_normalization", "strip_lower"),
    ("text_embedding_padding_policy", "trim_then_zero_pad"),
    ("use_attention_mask", False),
    ("use_chat_template", True),
    ("chat_template_kwargs", {"enable_thinking": True}),
])
def test_each_key_is_read_from_the_tokenizer_config(key, value):
    assert getattr(prompt_facts(**{key: value}), key) == value


def test_the_instruction_and_its_prefix_inclusive_length_are_read_together():
    f = prompt_facts(**CHI)
    assert f.complex_human_instruction == ["inst a", "inst b:"]
    assert f.prefix_inclusive_sequence_length == 12
    assert f.where.endswith("tokenizer_config.json")


@pytest.mark.parametrize("key", sorted(DIFFUSION))
def test_a_missing_key_is_refused_by_name(key):
    cfg = diffusion_config()
    del cfg[key]
    with pytest.raises(ContractRefusal, match=rf"{WHERE} has no '{key}'"):
        diffusion_prompt_facts(cfg, WHERE)


@pytest.mark.parametrize("overrides,named", [
    ({"text_normalization": "lower"}, "text_normalization"),
    ({"text_normalization": True}, "text_normalization"),            # the retired clean_caption bool
    ({"text_embedding_padding_policy": "zero_pad"}, "text_embedding_padding_policy"),
    ({"text_embedding_padding_policy": True}, "text_embedding_padding_policy"),   # the retired zero_pad bool
    ({"use_attention_mask": None}, "use_attention_mask"),
    ({"use_chat_template": "yes"}, "use_chat_template"),
    ({"max_sequence_length": None}, "max_sequence_length"),
    ({"max_sequence_length": 0}, "max_sequence_length"),
    ({"chat_template_kwargs": ["enable_thinking"]}, "chat_template_kwargs"),
    ({"complex_human_instruction": ["a", 1], "prefix_inclusive_sequence_length": 12}, "complex_human_instruction"),
    ({"complex_human_instruction": ["a"]}, "prefix_inclusive_sequence_length"),
    ({"prefix_inclusive_sequence_length": 12}, "prefix_inclusive_sequence_length"),
    ({"complex_human_instruction": ["a"], "prefix_inclusive_sequence_length": 8}, "prefix_inclusive_sequence_length"),
])
def test_a_wrong_value_is_refused_by_name(overrides, named):
    with pytest.raises(ContractRefusal, match=named):
        diffusion_prompt_facts(diffusion_config(**overrides), WHERE)


def test_a_chat_tokenizer_carries_no_diffusion_key_and_is_refused_only_when_asked():
    facts = tokenizer_facts(config(), WHERE)              # an LLM tokenizer: read whole, nothing refused
    with pytest.raises(ContractRefusal, match="max_sequence_length"):
        facts.diffusion_prompt()


def test_the_policies_are_the_contract_s_closed_set():
    assert TEXT_EMBEDDING_PADDING_POLICIES == ("none", "pad_to_max", "trim_then_zero_pad")


@pytest.mark.parametrize("component,tokenizer", [
    ("text_encoder", "tokenizer"), ("text_encoder_2", "tokenizer_2"), ("text_encoder_3", "tokenizer_3"),
    ("image_encoder", None), ("vae_encoder", None), ("transformer", None),
])
def test_each_text_encoder_reads_its_own_tokenizer(component, tokenizer):
    assert tokenizer_of_text_encoder(component) == tokenizer


# -- the lengths ----------------------------------------------------------------------------------------------------

def test_the_encoder_runs_at_the_prefix_inclusive_length_behind_an_instruction():
    assert diffusion_max_length(prompt_facts(max_sequence_length=8, **CHI)) == 12
    assert diffusion_max_length(prompt_facts(max_sequence_length=8)) == 8


@pytest.mark.parametrize("overrides,encoded,want", [
    (CHI, 12, 8),                                                          # the instruction cut away
    (CHI, 5, 5),
    ({"text_embedding_padding_policy": "trim_then_zero_pad"}, 5, 8),       # padded up to the length
    ({"text_embedding_padding_policy": "trim_then_zero_pad"}, 10, 10),     # never cut by the pad policy
    ({"text_embedding_padding_policy": "pad_to_max"}, 5, 5),               # as encoded
    ({"text_embedding_padding_policy": "none"}, 5, 5),
])
def test_the_finalized_length_follows_the_declared_policy(overrides, encoded, want):
    assert finalized_text_length(prompt_facts(**overrides), encoded) == want


# -- the prompt text ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("policy,text,want", [
    ("none", "  A <b>Cat</b>  ", "  A <b>Cat</b>  "),
    ("empty_masked", "  A <b>Cat</b>  ", "  A <b>Cat</b>  "),
    ("strip_lower", "  A Cat  ", "a cat"),
    ("wan_whitespace_clean", "  a   cat &amp;amp; dog  ", "a cat & dog"),
    ("deepfloyd_clean_caption", "A <b>Cat</b> www.example.com", "a cat"),
])
def test_the_prompt_is_cleaned_under_the_declared_normalization(policy, text, want):
    assert TE.preprocess_prompt(text, prompt_facts(text_normalization=policy)) == want


def test_the_instruction_is_joined_before_the_cleaned_prompt():
    f = prompt_facts(text_normalization="strip_lower", **CHI)
    assert TE.preprocess_prompt("  A Cat ", f) == "inst a\ninst b:a cat"
    # SANA-Video declares its instruction with no cleaning: the prompt is appended as given
    f = prompt_facts(text_normalization="none", **CHI)
    assert TE.preprocess_prompt("  A Cat ", f) == "inst a\ninst b:  A Cat "


# -- the embeddings (the PyTorch side's tensors; the Triton side's cut is the same narrow + cat) --------------------

@pytest.fixture
def torch_side(monkeypatch):
    torch = pytest.importorskip("torch")
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "_CHOSEN", ["pytorch"])
    return torch


def _seq(torch, n, d=2):
    return torch.arange(1, n * d + 1, dtype=torch.float32).reshape(1, n, d)


def test_trim_then_zero_pad_zeroes_the_padding_and_extends_to_the_length(torch_side):
    torch = torch_side
    f = prompt_facts(text_embedding_padding_policy="trim_then_zero_pad")
    mask = torch.tensor([[1, 1, 1, 0, 0, 0]])
    out = TE.finalize_embeddings(None, _seq(torch, 6), mask, f)
    h = out["hidden_state"]
    assert h.shape[1] == 8 and out["attention_mask"].shape[1] == 8
    assert bool((h[0, :3] != 0).all()) and bool((h[0, 3:] == 0).all())
    assert out["attention_mask"].tolist() == [[1, 1, 1, 0, 0, 0, 0, 0]]


def test_trim_then_zero_pad_without_its_mask_is_refused(torch_side):
    f = prompt_facts(text_embedding_padding_policy="trim_then_zero_pad")
    with pytest.raises(ContractRefusal, match="trim_then_zero_pad"):
        TE.finalize_embeddings(None, _seq(torch_side, 6), None, f)


@pytest.mark.parametrize("policy", ["pad_to_max", "none"])
def test_pad_to_max_and_none_hand_the_encoder_output_as_it_is(torch_side, policy):
    torch = torch_side
    hidden = _seq(torch, 6)
    out = TE.finalize_embeddings(None, hidden, torch.tensor([[1, 1, 1, 0, 0, 0]]),
                                 prompt_facts(text_embedding_padding_policy=policy))
    assert torch.equal(out["hidden_state"], hidden)


def test_the_instruction_is_cut_from_the_conditional_and_the_negative_keeps_its_head(torch_side):
    torch = torch_side
    f = prompt_facts(max_sequence_length=4, **CHI)           # encoder at 12, denoiser at 4
    hidden = _seq(torch, 12, d=1)
    mask = torch.ones(1, 12, dtype=torch.long)
    pos = TE.finalize_embeddings(None, hidden, mask, f, has_chi_prefix=True)
    assert pos["hidden_state"][0, :, 0].tolist() == [1.0, 10.0, 11.0, 12.0]
    neg = TE.finalize_embeddings(None, hidden, mask, f, has_chi_prefix=False)
    assert neg["hidden_state"][0, :, 0].tolist() == [1.0, 2.0, 3.0, 4.0]


# -- both TextProcessor twins ---------------------------------------------------------------------------------------

class _Tok:
    """A diffusion tokenizer stand-in: its contract facts, and the calls the brick makes."""

    def __init__(self, cfg, chat_template=True):
        self.facts = tokenizer_facts(cfg, WHERE)
        self.calls = []
        self.chat = []
        self._chat_template = chat_template

    def has_chat_template(self):
        return self._chat_template

    def apply_chat_template(self, messages, **kw):
        self.chat.append(kw)
        return f"<user>{messages[0]['content']}</user>"

    def encode_with_mask(self, text, max_length=None, padding=True, add_special_tokens=True):
        self.calls.append((text, max_length, padding))
        n = max_length or 3
        return {"input_ids": [7] * n, "attention_mask": [1] * n}


@pytest.fixture(params=["pytorch", "triton"])
def processor(request):
    if request.param == "pytorch":
        from neurobrix.pytorch.core.module.text.processor import TextProcessor
    else:
        from neurobrix.triton.core.module.text.processor import TextProcessor

    def make(cfg, chat_template=True):
        tok = _Tok(cfg, chat_template)
        tp = TextProcessor(tok, defaults={"chat_mode": False}, topology={},
                           variable_resolver=SimpleNamespace(get=lambda *a, **k: None))
        tp._place = lambda ids, _device: ids
        return tp, tok
    return make


def test_the_prompt_is_cleaned_put_behind_its_instruction_and_tokenized_at_the_encoder_length(processor):
    tp, tok = processor(diffusion_config(text_normalization="strip_lower", max_sequence_length=8, **CHI))
    ids, mask = tp.tokenize_for_diffusion("  A Cat ", "cpu")
    assert tok.calls == [("inst a\ninst b:a cat", 12, True)]
    assert len(ids) == 12 and mask is not None


def test_the_negative_is_cleaned_without_the_instruction(processor):
    tp, tok = processor(diffusion_config(text_normalization="strip_lower", **CHI))
    tp.tokenize_negative("cpu", negative_prompt="  Bad Quality ")
    assert tok.calls == [("bad quality", 12, True)]


@pytest.mark.parametrize("policy,padded", [("none", False), ("pad_to_max", True), ("trim_then_zero_pad", True)])
def test_the_tokenizer_pads_unless_the_policy_is_none(processor, policy, padded):
    tp, tok = processor(diffusion_config(text_embedding_padding_policy=policy))
    tp.tokenize_for_diffusion("a", "cpu")
    tp.tokenize_negative("cpu")
    assert [c[2] for c in tok.calls] == [padded, padded]


def test_the_mask_is_handed_on_only_when_the_model_passes_it(processor):
    tp, _ = processor(diffusion_config(use_attention_mask=False))
    assert tp.tokenize_for_diffusion("a", "cpu")[1] is None
    assert tp.tokenize_negative("cpu")[1] is None
    tp, _ = processor(diffusion_config(use_attention_mask=True))
    assert tp.tokenize_for_diffusion("a", "cpu")[1] is not None


def test_the_chat_template_formats_the_prompt_with_its_declared_kwargs(processor):
    """The creator's call arguments are the container's: Z-Image passes add_generation_prompt and enable_thinking
    (Tongyi-MAI/Z-Image@26f23eda src/zimage/pipeline.py:112-116), the registry writes both, the engine adds none."""
    declared = {"add_generation_prompt": True, "enable_thinking": True}
    tp, tok = processor(diffusion_config(use_chat_template=True, chat_template_kwargs=declared))
    tp.tokenize_for_diffusion("a cat", "cpu")
    tp.tokenize_negative("cpu", negative_prompt="")
    assert tok.calls[0][0] == "<user>a cat</user>" and tok.calls[1][0] == "<user></user>"
    assert tok.chat == [{**declared, "tokenize": False}] * 2


@pytest.mark.parametrize("declared", [None, {"enable_thinking": True}])
def test_the_engine_adds_no_template_argument_of_its_own(processor, declared):
    tp, tok = processor(diffusion_config(use_chat_template=True, chat_template_kwargs=declared))
    tp.tokenize_for_diffusion("a cat", "cpu")
    assert tok.chat == [{**(declared or {}), "tokenize": False}]


def test_kwargs_without_use_chat_template_format_nothing(processor):
    tp, tok = processor(diffusion_config(use_chat_template=False, chat_template_kwargs={"enable_thinking": True}))
    tp.tokenize_for_diffusion("a cat", "cpu")
    assert tok.chat == [] and tok.calls[0][0] == "a cat"


def test_a_declared_chat_template_the_tokenizer_lacks_is_refused(processor):
    tp, _ = processor(diffusion_config(use_chat_template=True), chat_template=False)
    with pytest.raises(ContractRefusal, match="use_chat_template"):
        tp.tokenize_for_diffusion("a", "cpu")


def test_a_missing_key_is_refused_through_the_processor(processor):
    cfg = diffusion_config()
    del cfg["use_attention_mask"]
    tp, _ = processor(cfg)
    with pytest.raises(ContractRefusal, match="use_attention_mask"):
        tp.tokenize_for_diffusion("a", "cpu")


def test_a_basic_tokenization_reads_no_diffusion_fact(processor):
    tp, tok = processor(config())                         # a chat model's tokenizer: no diffusion key at all
    tp.tokenize("a", "cpu")
    assert tok.calls == [("a", None, False)]


def test_the_two_twins_are_one_structure():
    """Every method of the Triton twin is the PyTorch twin's with the library's tensor in torch's place; only
    `_place` (where each branch builds its tensor) differs. The Triton twin imports no torch."""
    def methods(rel):
        src = (SRC / rel).read_text()
        cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "TextProcessor")
        return {f.name: ast.get_source_segment(src, f).replace("nbxtensor.Tensor", "torch.Tensor")
                for f in cls.body if isinstance(f, ast.FunctionDef) and f.name != "_place"}, src
    pt, _ = methods("pytorch/core/module/text/processor.py")
    tr, tr_src = methods("triton/core/module/text/processor.py")
    assert pt == tr
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) and "torch" in ast.dump(n).replace("nbxtensor", "")
                   for n in ast.walk(ast.parse(tr_src)))


# -- the flow and the synthesizer -------------------------------------------------------------------------------

def _flow(modules):
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    steps = IterativeSteps.__new__(IterativeSteps)
    steps.ctx = SimpleNamespace(modules=modules, pkg=SimpleNamespace(manifest={"model_name": "M"}))
    return steps


def test_the_flow_finalizes_each_text_encoder_with_its_own_tokenizer_s_facts():
    t1 = SimpleNamespace(facts=tokenizer_facts(diffusion_config(max_sequence_length=77), WHERE))
    t2 = SimpleNamespace(facts=tokenizer_facts(diffusion_config(max_sequence_length=512), WHERE))
    steps = _flow({"tokenizer": t1, "tokenizer_2": t2})
    assert steps._prompt_facts_of("text_encoder").max_sequence_length == 77
    assert steps._prompt_facts_of("text_encoder_2").max_sequence_length == 512
    assert steps._prompt_facts_of("image_encoder") is None


def test_a_text_encoder_without_its_tokenizer_is_refused_by_name():
    with pytest.raises(ContractRefusal, match="text_encoder_2"):
        _flow({})._prompt_facts_of("text_encoder_2")


@pytest.mark.parametrize("plan_dtype", ["bfloat16", "float32"])
def test_a_synthesized_input_takes_the_plan_s_dtype(torch_side, plan_dtype):
    from neurobrix.core.runtime.resolution.input_synthesizer import InputSynthesizer
    plan = SimpleNamespace(components={"c": SimpleNamespace(dtype=plan_dtype, device="cpu:0")}, primary_device="cpu:0")
    topo = {"synthesis": {"c": {"m": {"method": "zeros", "shape": [1, 2]}}},
            "extracted_values": {"_global": {"dominant_dtype": "float16"}}}     # never read
    syn = InputSynthesizer(topo, SimpleNamespace(mode="compiled"), plan, {}, {})
    out = syn.synthesize_missing_inputs("c", {})
    assert out["m"].dtype == getattr(torch_side, plan_dtype)


def test_a_component_the_plan_does_not_allocate_has_no_dtype_to_synthesize_in(torch_side):
    from neurobrix.core.runtime.resolution.input_synthesizer import InputSynthesizer
    plan = SimpleNamespace(components={}, primary_device="cpu:0")
    syn = InputSynthesizer({"synthesis": {"c": {"m": {"method": "zeros", "shape": [1, 2]}}}},
                           SimpleNamespace(mode="compiled"), plan, {}, {})
    with pytest.raises(RuntimeError, match="plan allocates no such component"):
        syn.synthesize_missing_inputs("c", {})


# -- no reader of the purged sources is left -------------------------------------------------------------------------

FILES = [
    "core/module/tokenizer/contract.py",
    "core/components/handlers/text_encoder_handler.py",
    "core/module/text/processor.py",
    "pytorch/core/module/text/processor.py",
    "triton/core/module/text/processor.py",
    "core/flow/iterative_steps.py",
    "core/runtime/resolution/input_synthesizer.py",
    "pytorch/core/flow/iterative_process.py",
    "triton/flow/iterative_process.py",
]
PURGED = {"extracted_values", "model_type", "zero_pad_embeddings", "clean_caption", "dominant_dtype", "_global"}
#: the text-encoding files read no build shape at all (the synthesizer's generic literal-extent cut keeps its own)
NO_SHAPES = {f for f in FILES if "input_synthesizer" not in f}


@pytest.mark.parametrize("rel", FILES)
def test_no_purged_source_is_read(rel):
    tree = ast.parse((SRC / rel).read_text())
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not (strings & PURGED), sorted(strings & PURGED)
    if rel in NO_SHAPES:
        assert "shapes" not in strings
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "get_component_flag" not in names and "_tokenizer_config_with_flags" not in names
