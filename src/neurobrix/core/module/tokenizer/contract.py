"""A text encoder's tokenizer facts, read from `modules/<tok>/tokenizer_config.json` by the container contract
(section 2.3): the one place the engine learns them. Every tokenizer class takes these facts; none reads the raw file,
none keeps a default (red line 23)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

#: contract 2.3 `tokenizer_class`: the engine's five tokenizer runners
TOKENIZER_CLASSES = ("HFTokenizer", "SentencePiece", "TiktokenTokenizer", "BPETokenizer", "Tekken")
SIDES = ("left", "right")
#: the fields of one `added_tokens_decoder` entry, as the creator's file carries them (transformers writes every
#: AddedToken with its text and its five matching flags); none is defaulted
ADDED_TOKEN_FLAGS = ("lstrip", "rstrip", "normalized", "single_word", "special")
#: contract 2.3 (amendment 4): the texts a VLM prompt writes an image with, in the order the prompt spells them
IMAGE_PROMPT_TEXTS = ("image_token", "boi_token", "eoi_token")


@dataclass(frozen=True)
class TokenizerFacts:
    """Contract 2.3, the keys every tokenizer carries (the diffusion-only ones are read by the text encoder)."""
    where: str
    tokenizer_class: str
    model_max_length: int
    bos_token: Optional[str]
    bos_token_id: Optional[int]
    eos_token: Optional[str]
    eos_token_id: Union[int, List[int], None]
    pad_token: Optional[str]
    pad_token_id: Optional[int]
    unk_token: Optional[str]
    unk_token_id: Optional[int]
    add_bos_token: bool
    add_eos_token: bool
    padding_side: str
    truncation_side: str
    legacy: Optional[bool]
    do_lower_case: Optional[bool]
    added_tokens_decoder: Optional[Dict[str, Dict[str, Any]]]
    chat_template: Optional[str]

    def require(self, field: str) -> Any:
        """A nullable fact this use cannot do without (a pad id to pad with, a BOS id to prepend): its value, or a
        refusal naming it. Null is the creator's "absent", never a request to invent one."""
        value = getattr(self, field)
        if value is None:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {self.where} '{field}' is null (absent at the "
                                  f"creator), and this use needs it; the engine does not invent one.")
        return value

    def require_one(self, field: str) -> int:
        """A special id this use takes as ONE id (an id to append, a single stop to compare): a list of stop ids is
        refused by name, never cut to its first element."""
        value = self.require(field)
        if isinstance(value, list):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {self.where} '{field}' = {value!r} is a list of "
                                  f"stop ids; this use takes ONE id. The container must say which.")
        return value


def facts_of(tokenizer: Any, where: str) -> TokenizerFacts:
    """The contract facts of a flow's tokenizer runner (its `facts`), or a refusal naming `where`: a flow reads its
    BOS, EOS, pad and unk ids from the tokenizer's tokenizer_config.json, never from runtime defaults (red line 23)."""
    if tokenizer is None:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} has no tokenizer; the BOS, EOS, pad and unk ids "
                              f"live only in its modules/<tokenizer>/tokenizer_config.json (contract 2.3).")
    facts = getattr(tokenizer, "facts", None)
    if not isinstance(facts, TokenizerFacts):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} tokenizer {type(tokenizer).__name__} carries "
                              f"no contract facts (tokenizer_config.json, contract 2.3).")
    return facts


def tokenizer_facts(config: Mapping[str, Any], where: str) -> TokenizerFacts:
    """The facts of one parsed tokenizer_config.json, each at its contract type, or a refusal naming the key."""
    def r(key, kind, **kw):
        return read_fact(config, key, where=where, kind=kind, **kw)

    max_len = r("model_max_length", int)
    if not 1 <= max_len < 10 ** 9:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'model_max_length' = {max_len} is outside "
                              f"1 <= v < 1e9 (the encoder's capacity, never a sentinel).")
    eos_id = r("eos_token_id", (int, list), nullable=True)
    if isinstance(eos_id, list) and not all(isinstance(i, int) and not isinstance(i, bool) for i in eos_id):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'eos_token_id' = {eos_id!r} is not a list of "
                              f"ints.")
    return TokenizerFacts(
        where=where,
        tokenizer_class=r("tokenizer_class", str, allowed=TOKENIZER_CLASSES),
        model_max_length=max_len,
        bos_token=r("bos_token", str, nullable=True),
        bos_token_id=r("bos_token_id", int, nullable=True),
        eos_token=r("eos_token", str, nullable=True),
        eos_token_id=eos_id,
        pad_token=r("pad_token", str, nullable=True),
        pad_token_id=r("pad_token_id", int, nullable=True),
        unk_token=r("unk_token", str, nullable=True),
        unk_token_id=r("unk_token_id", int, nullable=True),
        add_bos_token=r("add_bos_token", bool),
        add_eos_token=r("add_eos_token", bool),
        padding_side=r("padding_side", str, allowed=SIDES),
        truncation_side=r("truncation_side", str, allowed=SIDES),
        legacy=r("legacy", bool, nullable=True),
        do_lower_case=r("do_lower_case", bool, nullable=True),
        added_tokens_decoder=added_tokens_decoder(config, where),
        chat_template=r("chat_template", str, nullable=True),
    )


def added_tokens_decoder(config: Mapping[str, Any], where: str) -> Optional[Dict[str, Dict[str, Any]]]:
    """Contract 2.3 `added_tokens_decoder` (`dict[str, dict] | null`) of one parsed tokenizer_config.json: the
    vocabulary entries the creator declares outside tokenizer.json, each id a decimal string and each entry its text
    and its five flags; null, the creator declares none. The key absent, or a malformed entry, is refused by name,
    never skipped."""
    table = read_fact(config, "added_tokens_decoder", where=where, kind=dict, nullable=True)
    if table is None:
        return None
    for tid, entry in table.items():
        if not tid.isdigit():
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'added_tokens_decoder' key {tid!r} is not a "
                                  f"token id (a decimal string).")
        name = f"{where} 'added_tokens_decoder'[{tid!r}]"
        read_fact(entry, "content", where=name, kind=str)
        for flag in ADDED_TOKEN_FLAGS:
            read_fact(entry, flag, where=name, kind=bool)
    return table


def image_prompt_texts(config: Mapping[str, Any], where: str) -> Tuple[str, str, str]:
    """Contract 2.3 `image_token`, `boi_token`, `eoi_token` (`str | null`, amendment 4) of one parsed
    tokenizer_config.json: the image placeholder text and the texts that open and close the image span, for a VLM
    prompt that carries an image. Each key absent, or null (the creator writes no such text, and this prompt needs
    it), is refused by name; never an empty string, never the text decoded from an id."""
    texts = []
    for key in IMAGE_PROMPT_TEXTS:
        value = read_fact(config, key, where=where, kind=str, nullable=True)
        if value is None:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' is null (absent at the creator), "
                                  f"and a prompt with an image writes it; the engine does not invent one.")
        texts.append(value)
    return texts[0], texts[1], texts[2]


def read_tokenizer_config(tokenizer_dir: Path) -> dict:
    """The parsed tokenizer_config.json of a tokenizer module, or a refusal naming the missing file."""
    path = Path(tokenizer_dir) / "tokenizer_config.json"
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {path} does not exist; contract 2.3 places every "
                              f"tokenizer fact in it.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)
