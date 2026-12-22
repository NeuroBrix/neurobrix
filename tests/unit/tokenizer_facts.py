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
    "chat_template": None,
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
