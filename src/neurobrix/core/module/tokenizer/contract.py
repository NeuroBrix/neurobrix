"""A text encoder's tokenizer facts, read from `modules/<tok>/tokenizer_config.json` by the container contract
(section 2.3): the one place the engine learns them. Every tokenizer class takes these facts; none reads the raw file,
none keeps a default (red line 23)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.module.text.normalization import text_normalization

#: contract 2.3 `tokenizer_class`: the engine's five tokenizer runners
TOKENIZER_CLASSES = ("HFTokenizer", "SentencePiece", "TiktokenTokenizer", "BPETokenizer", "Tekken")
SIDES = ("left", "right")
#: the fields of one `added_tokens_decoder` entry, as the creator's file carries them (transformers writes every
#: AddedToken with its text and its five matching flags); none is defaulted
ADDED_TOKEN_FLAGS = ("lstrip", "rstrip", "normalized", "single_word", "special")
#: contract 2.3 (amendment 4): the texts a VLM prompt opens and closes an image with
IMAGE_PROMPT_TEXTS = ("boi_token", "eoi_token")
#: contract 2.3 `text_embedding_padding_policy` (K4): how a diffusion text encoder's sequence is padded, closed set
TEXT_EMBEDDING_PADDING_POLICIES = ("none", "pad_to_max", "trim_then_zero_pad")


@dataclass(frozen=True)
class TokenizerFacts:
    """Contract 2.3, the keys every tokenizer carries. The diffusion-only keys stay in `config` (the parsed file) and
    are read by `diffusion_prompt()` when a diffusion text path asks for them: a chat model's tokenizer never carries
    them, so reading them here would refuse every LLM."""
    where: str
    config: Mapping[str, Any] = field(repr=False, compare=False)
    tokenizer_class: str
    model_max_length: Optional[int]      # None: the creator sets its tokenizer no length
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

    def diffusion_prompt(self) -> "DiffusionPromptFacts":
        """This tokenizer's diffusion prompt-encoding facts, each refused by name when absent."""
        return diffusion_prompt_facts(self.config, self.where)


@dataclass(frozen=True)
class DiffusionPromptFacts:
    """Contract 2.3, the keys a diffusion (image, video) text encoder's prompt is encoded with: the one place the
    engine learns its lengths, its cleaning, its padding and whether its mask is passed."""
    where: str
    max_sequence_length: int
    prefix_inclusive_sequence_length: Optional[int]
    complex_human_instruction: Optional[List[str]]
    text_normalization: str
    text_embedding_padding_policy: str
    use_attention_mask: bool
    use_chat_template: bool
    chat_template_kwargs: Optional[Dict[str, Any]]


def diffusion_prompt_facts(config: Mapping[str, Any], where: str) -> DiffusionPromptFacts:
    """The diffusion prompt-encoding facts of one parsed tokenizer_config.json (contract 2.3), each at its contract
    type, or a refusal naming the key. An instruction without its prefix-inclusive length (or the reverse) is refused:
    the encoder would run at a length nobody declared."""
    def r(key, kind, **kw):
        return read_fact(config, key, where=where, kind=kind, **kw)

    msl = r("max_sequence_length", int)
    if msl < 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'max_sequence_length' = {msl} is not a token "
                              f"count (>= 1).")
    chi = r("complex_human_instruction", list, nullable=True)
    if chi is not None and not all(isinstance(line, str) for line in chi):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'complex_human_instruction' = {chi!r} is not a "
                              f"list of str.")
    prefix = r("prefix_inclusive_sequence_length", int, nullable=True)
    if (chi is None) != (prefix is None):
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where} declares 'complex_human_instruction' "
            f"{'null' if chi is None else 'set'} and 'prefix_inclusive_sequence_length' "
            f"{'null' if prefix is None else prefix}; the contract sets both for an instruction model, neither "
            f"otherwise.")
    if prefix is not None and prefix <= msl:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'prefix_inclusive_sequence_length' = {prefix} "
                              f"does not exceed 'max_sequence_length' = {msl}; the instruction holds tokens too.")
    return DiffusionPromptFacts(
        where=where,
        max_sequence_length=msl,
        prefix_inclusive_sequence_length=prefix,
        complex_human_instruction=chi,
        text_normalization=text_normalization(config, where),
        text_embedding_padding_policy=r("text_embedding_padding_policy", str,
                                        allowed=TEXT_EMBEDDING_PADDING_POLICIES),
        use_attention_mask=r("use_attention_mask", bool),
        use_chat_template=r("use_chat_template", bool),
        chat_template_kwargs=r("chat_template_kwargs", dict, nullable=True),
    )


def tokenizer_of_text_encoder(component: str) -> Optional[str]:
    """The tokenizer module of a text encoder component (contract 2.3, one per encoder: `text_encoder` reads
    `tokenizer`, `text_encoder_2` reads `tokenizer_2`), or None for a component that is no text encoder."""
    if component == "text_encoder":
        return "tokenizer"
    if component.startswith("text_encoder_"):
        return "tokenizer_" + component[len("text_encoder_"):]
    return None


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

    max_len = r("model_max_length", int, nullable=True)
    if max_len is not None and not 1 <= max_len < 10 ** 9:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'model_max_length' = {max_len} is outside "
                              f"1 <= v < 1e9 (the encoder's capacity, never a sentinel).")
    eos_id = r("eos_token_id", (int, list), nullable=True)
    if isinstance(eos_id, list) and not all(isinstance(i, int) and not isinstance(i, bool) for i in eos_id):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'eos_token_id' = {eos_id!r} is not a list of "
                              f"ints.")
    return TokenizerFacts(
        where=where,
        config=config,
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


def image_prompt_texts(config: Mapping[str, Any], where: str) -> Tuple[str, str]:
    """Contract 2.3 `boi_token`, `eoi_token` (`str | null`, amendment 4) of one parsed tokenizer_config.json: the
    texts that open and close the image span, for a VLM prompt that carries an image. Each key absent, or null (the
    creator writes no such text, and this prompt needs it), is refused by name; never an empty string, never the text
    decoded from an id."""
    texts = []
    for key in IMAGE_PROMPT_TEXTS:
        value = read_fact(config, key, where=where, kind=str, nullable=True)
        if value is None:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' is null (absent at the creator), "
                                  f"and a prompt with an image writes it; the engine does not invent one.")
        texts.append(value)
    return texts[0], texts[1]


def read_tokenizer_config(tokenizer_dir: Path) -> dict:
    """The parsed tokenizer_config.json of a tokenizer module, or a refusal naming the missing file."""
    path = Path(tokenizer_dir) / "tokenizer_config.json"
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {path} does not exist; contract 2.3 places every "
                              f"tokenizer fact in it.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)
