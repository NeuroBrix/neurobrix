"""A tokenizer_config.json written the way the model registry writes it (container contract 2.3): every key present,
for tests that build a tokenizer runner. `config(**overrides)` is the file, `facts(**overrides)` its facts read by
the container contract (a test that drops a key, or gives one a wrong value, sees the engine refuse it)."""
from neurobrix.core.module.tokenizer.contract import tokenizer_facts

BASE = {
    "tokenizer_class": "HFTokenizer",
    "model_max_length": 2048,
    "bos_token": None, "bos_token_id": None,
    "eos_token": None, "eos_token_id": None,
    "pad_token": None, "pad_token_id": None,
    "unk_token": None, "unk_token_id": None,
    "add_bos_token": False, "add_eos_token": False,
    "padding_side": "right", "truncation_side": "right",
    "legacy": None, "do_lower_case": None,
    "added_tokens_decoder": None,
    "chat_template": None, "chat_template_kwargs": None,
}


#: the diffusion prompt-encoding keys (contract 2.3, image and video families), the way the registry writes them
DIFFUSION = {
    "max_sequence_length": 8,
    "prefix_inclusive_sequence_length": None,
    "complex_human_instruction": None,
    "text_normalization": "none",
    "text_embedding_padding_policy": "pad_to_max",
    "use_attention_mask": True,
    "use_chat_template": False,
    "chat_template_kwargs": None,
}


def config(**overrides) -> dict:
    out = dict(BASE)
    out.update(overrides)
    return out


def facts(**overrides):
    return tokenizer_facts(config(**overrides), "test tokenizer_config.json")


def runner(**overrides):
    """A flow test's tokenizer stand-in: an object carrying only its contract facts (what `contract.facts_of` asks)."""
    from types import SimpleNamespace
    return SimpleNamespace(facts=facts(**overrides))


def diffusion_config(**overrides) -> dict:
    """A diffusion text encoder's tokenizer_config.json: every key of the tokenizer, and of its prompt encoding."""
    return config(**{**DIFFUSION, **overrides})


def prompt_facts(**overrides):
    """The diffusion prompt facts of `diffusion_config(**overrides)`, read by the container contract."""
    return facts(**{**DIFFUSION, **overrides}).diffusion_prompt()
