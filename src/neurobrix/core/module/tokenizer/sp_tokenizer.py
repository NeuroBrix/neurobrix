# core/module/tokenizer/sp_tokenizer.py
"""
Native Tokenizers - ZERO HUGGINGFACE TRANSFORMERS.

Pure-Python runners for the five tokenizer classes of the container contract (section 2.3): SentencePiece,
HFTokenizer (tokenizer.json), BPETokenizer (CLIP merges + vocab), TiktokenTokenizer, Tekken. Every runner takes the
module's `tokenizer_config.json` facts read by the container contract (`contract.tokenizer_facts`) and frames its
ids through one rule (`frame_ids`); none keeps a default of its own (red line 23).

Functions:
- load_tokenizer_from_path: the runner a module's declared `tokenizer_class` names
- frame_ids: special tokens, truncation and padding as the container declares them
"""

from typing import List, Optional, Dict, Any
from pathlib import Path
import json
import logging
import re
import unicodedata

_log = logging.getLogger(__name__)

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.module.tokenizer.contract import (
    TokenizerFacts, read_tokenizer_config, tokenizer_facts,
)


def _check_ids_against_vocab(facts: TokenizerFacts, lookup) -> None:
    """Each special token the container names with its id must be that id in the vocabulary (`lookup`: token string
    to id, None when absent): a container whose string and id disagree is refused, never reconciled."""
    for name in ("bos", "eos", "pad", "unk"):
        token, tid = getattr(facts, f"{name}_token"), getattr(facts, f"{name}_token_id")
        if token is None or tid is None or isinstance(tid, list):
            continue
        found = lookup(token)
        if found != tid:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {facts.where} '{name}_token' {token!r} is id "
                                  f"{found} in the vocabulary, but '{name}_token_id' says {tid}.")


def _table_id(info: Any) -> Optional[int]:
    """The id of one entry of a special-token table (special_tokens.json: an id, or an object with its `id`)."""
    return info.get("id") if isinstance(info, dict) else info


def _special_ids(facts: TokenizerFacts, *fields: str) -> set:
    """The ids the container declares for these special-token fields (a list of stop ids counted whole, nulls
    left out): what a decode that skips special tokens drops."""
    out = set()
    for field in fields:
        value = getattr(facts, field)
        if isinstance(value, list):
            out.update(value)
        elif value is not None:
            out.add(value)
    return out


def frame_ids(content: List[int], facts: TokenizerFacts, max_length: Optional[int], padding: bool,
              add_special_tokens: bool) -> dict:
    """The input ids and attention mask of a text's content ids, as the creator's tokenizer frames them: the BOS and
    EOS its `add_bos_token` / `add_eos_token` declare, the content truncated on its `truncation_side` so the special
    tokens stay, then (when `padding`) padded to `max_length` with its pad id on its `padding_side`. A creator that sets
    its tokenizer no length (`max_length` None) has nothing cut and nothing padded. Every tokenizer class frames through here: one rule, read from the container's
    facts (contract 2.3)."""
    head = [facts.require_one("bos_token_id")] if add_special_tokens and facts.add_bos_token else []
    tail = [facts.require_one("eos_token_id")] if add_special_tokens and facts.add_eos_token else []
    if max_length is None:
        ids = head + list(content) + tail
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}
    room = max_length - len(head) - len(tail)
    if room < 0:
        raise ContractRefusal(f"{facts.where}: max_length {max_length} leaves no room for the special tokens "
                              f"the creator adds ({len(head) + len(tail)}).")
    if len(content) > room:
        full = len(head) + len(content) + len(tail)
        _log.warning(
            "Prompt truncated from %d to %d tokens (text encoder limit; %d tokens dropped on the %s).",
            full, max_length, len(content) - room, facts.truncation_side,
        )
        content = content[:room] if facts.truncation_side == "right" else content[len(content) - room:]
    ids = head + list(content) + tail
    mask = [1] * len(ids)
    if padding and len(ids) < max_length:
        pad = [facts.require("pad_token_id")] * (max_length - len(ids))
        if facts.padding_side == "left":
            ids, mask = pad + ids, [0] * len(pad) + mask
        else:
            ids, mask = ids + pad, mask + [0] * len(pad)
    return {"input_ids": ids, "attention_mask": mask}


class SPTokenizer:
    """
    SentencePiece tokenizer - ZERO HUGGINGFACE.

    Loads spiece.model directly from bytes.
    Compatible with T5/FLAN tokenizer format.

    ZERO HARDCODE: Special token IDs come from config, not hardcoded.
    """

    def __init__(self, spiece_model_bytes: bytes, facts: TokenizerFacts):
        """
        Initialize tokenizer from spiece.model bytes and the container's tokenizer facts (contract 2.3).

        Args:
            spiece_model_bytes: Raw bytes of spiece.model file
            facts: the tokenizer_config.json facts, read by the container contract
        """
        # R34 (Zero Outsider): pure-Python SentencePiece - no `sentencepiece` lib.
        # PySentencePiece parses the .model protobuf directly from bytes (Unigram
        # Viterbi + BPE), byte-exact vs sentencepiece on natural text.
        from .sp_proto import PySentencePiece
        self._sp = PySentencePiece.from_bytes(spiece_model_bytes)
        self._facts = facts
        self._vocab_size = self._sp.get_piece_size()
        self._pad_id = facts.pad_token_id
        self._eos_id = facts.eos_token_id
        self._unk_id = facts.unk_token_id
        self._bos_id = facts.bos_token_id
        self._max_length = facts.model_max_length

    @property
    def facts(self) -> TokenizerFacts:
        """The container's tokenizer_config.json facts (contract 2.3): the one place a flow reads a special id."""
        return self._facts

    @property
    def vocab_size(self) -> int:
        """Return vocabulary size."""
        return self._vocab_size

    @property
    def pad_token_id(self) -> int:
        """Return pad token ID."""
        return self._pad_id

    @property
    def eos_token_id(self) -> int:
        """Return EOS token ID."""
        return self._eos_id

    @property
    def unk_token_id(self) -> int:
        """Return UNK token ID."""
        return self._unk_id

    @property
    def bos_token_id(self) -> int:
        """Return BOS token ID."""
        return self._bos_id

    @property
    def max_length(self) -> Optional[int]:
        """The length the creator sets its tokenizer, None when it sets none."""
        return self._max_length

    def __call__(
        self,
        text: Optional[str] = None,
        prompt: Optional[str] = None,
        max_length: Optional[int] = None,
        **kwargs
    ) -> dict:
        """
        Callable interface for variable resolver compatibility.

        Accepts either 'text' or 'prompt' as input.
        Returns dict with 'input_ids' and 'attention_mask' as int64 arrays
        [1, L] - the tokenizer engine's container; the variable resolver puts
        them in the executing engine's container (R33: no torch here).

        If complex_human_instruction is configured (Sana-style models),
        the instruction is prepended to the user prompt.

        Args:
            text: Text to tokenize
            prompt: Alias for text (for variables.json compatibility)
            max_length: Max sequence length (uses config default if None)
            **kwargs: Additional arguments (ignored)

        Returns:
            Dict with 'input_ids' and 'attention_mask' tensors
        """
        import numpy as np

        # Accept either 'text' or 'prompt'
        input_text = text if text is not None else prompt
        if input_text is None:
            raise RuntimeError(
                "ZERO FALLBACK: SPTokenizer requires 'text' or 'prompt' argument."
            )

        # NOTE: complex_human_instruction is for external prompt enhancement (LLM rewriting)
        # NOT for direct tokenization. Diffusers uses it with a separate model.
        # We tokenize the raw prompt directly.

        # Use encode_with_mask for the core logic
        result = self.encode_with_mask(input_text, max_length=max_length)

        # Convert to tensors (add batch dimension)
        ids = np.asarray([result["input_ids"]], dtype=np.int64)
        mask = np.asarray([result["attention_mask"]], dtype=np.int64)
        return {"input_ids": ids, "attention_mask": mask}

    def encode(
        self,
        text: str,
        max_length: Optional[int] = None,
        padding: bool = False,
        add_special_tokens: bool = True,
    ) -> List[int]:
        """Token ids of `text`, framed by the container's facts (`frame_ids`). No truncation or padding unless
        `max_length` is given explicitly."""
        return self.encode_with_mask(text, max_length, padding, add_special_tokens)["input_ids"]

    def encode_with_mask(
        self,
        text: str,
        max_length: Optional[int] = None,
        padding: bool = True,
        add_special_tokens: bool = True,
    ) -> dict:
        """Token ids of `text` and their attention mask, framed by the container's facts (`frame_ids`): the BOS and
        EOS the creator adds, truncation and padding ONLY when `max_length` is given explicitly (never `model_max_length`)."""
        return frame_ids(self._sp.encode(text), self._facts, max_length, padding, add_special_tokens)

    def token_bytes(self, i: int) -> Optional[bytes]:
        """Token `i`'s bytes inside a text (constrained decoding's vocabulary); None for a special one."""
        return self._sp.token_bytes(i)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs to text.

        Args:
            ids: List of token IDs
            skip_special_tokens: Whether to skip PAD/EOS tokens

        Returns:
            Decoded text string
        """
        if skip_special_tokens:
            special = _special_ids(self._facts, "pad_token_id", "eos_token_id")
            ids = [i for i in ids if i not in special]

        return self._sp.decode(ids)


_CLIP_LITERALS = ("<|startoftext|>", "<|endoftext|>", "'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


class BPETokenizer:
    """
    BPE Tokenizer - ZERO HUGGINGFACE TRANSFORMERS.

    Native implementation for CLIP-style tokenizers.
    Loads merges.txt + vocab.json directly from disk.

    ZERO HARDCODE: Special token IDs come from config, not hardcoded.
    """

    def __init__(
        self,
        vocab: Dict[str, int],
        merges: List[str],
        facts: TokenizerFacts,
    ):
        """
        Initialize BPE tokenizer.

        Args:
            vocab: Token to ID mapping (from vocab.json)
            merges: List of BPE merge rules (from merges.txt)
            facts: the tokenizer_config.json facts, read by the container contract
        """
        self._vocab = vocab
        self._id_to_token = {v: k for k, v in vocab.items()}
        self._facts = facts
        self._vocab_size = len(vocab)

        # Build BPE merge ranking
        self._bpe_ranks = {}
        for i, merge in enumerate(merges):
            parts = merge.split()
            if len(parts) == 2:
                self._bpe_ranks[tuple(parts)] = i

        _check_ids_against_vocab(facts, vocab.get)
        self._bos_id = facts.bos_token_id
        self._eos_id = facts.eos_token_id
        self._pad_id = facts.pad_token_id
        self._unk_id = facts.unk_token_id
        self._max_length = facts.model_max_length
        self._do_lower_case = facts.require("do_lower_case")

        # Build byte encoder for handling bytes
        self._byte_encoder = self._bytes_to_unicode()
        self._byte_decoder = {v: k for k, v in self._byte_encoder.items()}
        self._cache: Dict[str, str] = {}
        for tok in (facts.bos_token, facts.eos_token):
            if tok:
                self._cache[tok] = tok

    def _bytes_to_unicode(self) -> Dict[int, str]:
        """
        Build byte to unicode mapping (CLIP/GPT-2 style).

        Returns a mapping of bytes to unicode strings to avoid BPE
        merges breaking on special bytes.
        """
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(2**8):
            if b not in bs:
                bs.append(b)
                cs.append(2**8 + n)
                n += 1
        cs = [chr(n) for n in cs]
        return dict(zip(bs, cs))

    def _get_pairs(self, word: tuple) -> set:
        """Get all adjacent pairs in a word."""
        pairs = set()
        prev = word[0]
        for char in word[1:]:
            pairs.add((prev, char))
            prev = char
        return pairs

    def _bpe(self, token: str) -> str:
        """Apply CLIP BPE merges to a byte-encoded word, attaching `</w>` to its last symbol."""
        if token in self._cache:
            return self._cache[token]
        if not token:
            return ""
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = self._get_pairs(word)

        if not pairs:
            result = token + "</w>"
            self._cache[token] = result
            return result

        while True:
            bigram = min(
                pairs, key=lambda pair: self._bpe_ranks.get(pair, float("inf"))
            )
            if bigram not in self._bpe_ranks:
                break

            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break

                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1

            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = self._get_pairs(word)

        result = " ".join(word)
        self._cache[token] = result
        return result

    @property
    def facts(self) -> TokenizerFacts:
        """The container's tokenizer_config.json facts (contract 2.3): the one place a flow reads a special id."""
        return self._facts

    @property
    def vocab_size(self) -> int:
        """Return vocabulary size."""
        return self._vocab_size

    @property
    def pad_token_id(self) -> int:
        """Return pad token ID."""
        return self._pad_id

    @property
    def eos_token_id(self) -> int:
        """Return EOS token ID."""
        return self._eos_id

    @property
    def bos_token_id(self) -> Optional[int]:
        """Return BOS token ID."""
        return self._bos_id

    @property
    def unk_token_id(self) -> int:
        """Return UNK token ID."""
        return self._unk_id

    @property
    def max_length(self) -> Optional[int]:
        """The length the creator sets its tokenizer, None when it sets none."""
        return self._max_length

    def __call__(
        self,
        text: Optional[str] = None,
        prompt: Optional[str] = None,
        max_length: Optional[int] = None,
        **kwargs,
    ) -> dict:
        """
        Callable interface for variable resolver compatibility.

        Accepts either 'text' or 'prompt' as input.
        Returns dict with 'input_ids' and 'attention_mask' as int64 arrays
        [1, L] - the tokenizer engine's container; the variable resolver puts
        them in the executing engine's container (R33: no torch here).

        Args:
            text: Text to tokenize
            prompt: Alias for text (for variables.json compatibility)
            max_length: Max sequence length (uses config default if None)
            **kwargs: Additional arguments (ignored)

        Returns:
            Dict with 'input_ids' and 'attention_mask' tensors
        """
        import numpy as np

        # Accept either 'text' or 'prompt'
        input_text = text if text is not None else prompt
        if input_text is None:
            raise RuntimeError(
                "ZERO FALLBACK: BPETokenizer requires 'text' or 'prompt' argument."
            )

        # Use encode_with_mask for the core logic
        result = self.encode_with_mask(input_text, max_length=max_length)

        # Convert to tensors (add batch dimension)
        ids = np.asarray([result["input_ids"]], dtype=np.int64)
        mask = np.asarray([result["attention_mask"]], dtype=np.int64)
        return {"input_ids": ids, "attention_mask": mask}

    @staticmethod
    def _clip_split(text: str) -> List[str]:
        r"""Exact left-to-right greedy scanner matching OpenAI CLIP's pre-tokenization regex:
        `<|startoftext|>|<|endoftext|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+` (case-insensitive).
        """
        out: List[str] = []
        n = len(text)
        i = 0
        while i < n:
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            matched = False
            if ch in "<'":
                for lit in _CLIP_LITERALS:
                    end = i + len(lit)
                    if end <= n and text[i:end].lower() == lit:
                        out.append(text[i:end])
                        i = end
                        matched = True
                        break
            if matched:
                continue
            cat = unicodedata.category(ch)[0]
            if cat == "L":
                j = i + 1
                while j < n and unicodedata.category(text[j])[0] == "L":
                    j += 1
                out.append(text[i:j])
                i = j
            elif cat == "N":
                out.append(ch)
                i += 1
            else:
                j = i + 1
                while j < n:
                    cj = text[j]
                    if cj.isspace() or unicodedata.category(cj)[0] in ("L", "N"):
                        break
                    j += 1
                out.append(text[i:j])
                i = j
        return out

    def _content_ids(self, text: str) -> List[int]:
        """The ids of `text` with no special token (CLIP-style NFC + whitespace clean, pre-split, UTF-8 byte BPE)."""
        cleaned = " ".join(unicodedata.normalize("NFC", text).split())
        if self._do_lower_case:
            cleaned = cleaned.lower()
        tokens: List[int] = []
        for piece in self._clip_split(cleaned):
            encoded = "".join(self._byte_encoder[b] for b in piece.encode("utf-8"))
            for bpe_token in self._bpe(encoded).split(" "):
                if bpe_token in self._vocab:
                    tokens.append(self._vocab[bpe_token])
                else:
                    tokens.append(self._facts.require("unk_token_id"))
        return tokens

    def encode(
        self,
        text: str,
        max_length: Optional[int] = None,
        padding: bool = False,
        add_special_tokens: bool = True,
    ) -> List[int]:
        """Token ids of `text`, framed by the container's facts (`frame_ids`). No truncation or padding unless
        `max_length` is given explicitly."""
        return self.encode_with_mask(text, max_length, padding, add_special_tokens)["input_ids"]

    def encode_with_mask(
        self,
        text: str,
        max_length: Optional[int] = None,
        padding: bool = True,
        add_special_tokens: bool = True,
    ) -> dict:
        """Token ids of `text` and their attention mask, framed by the container's facts (`frame_ids`). No truncation
        or padding unless `max_length` is given explicitly (never `model_max_length`)."""
        return frame_ids(self._content_ids(text), self._facts, max_length, padding, add_special_tokens)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs to text.

        Args:
            ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens

        Returns:
            Decoded text string
        """
        tokens = []
        special = _special_ids(self._facts, "pad_token_id", "eos_token_id", "bos_token_id")
        for id_ in ids:
            if skip_special_tokens and id_ in special:
                continue
            if id_ in self._id_to_token:
                tokens.append(self._id_to_token[id_])

        # Decode byte-level tokens back to UTF-8, turning `</w>` word boundaries into spaces
        buf = bytearray()
        for c in "".join(tokens):
            b = self._byte_decoder.get(c)
            if b is not None:
                buf.append(b)
            else:
                buf.extend(c.encode("utf-8"))
        return buf.decode("utf-8", errors="replace").replace("</w>", " ").strip()


class _ChatTemplated:
    """The chat template of a tokenizer's container (`_chat_template`, null when it has none), rendered as its creator
    renders it."""

    def _as_plain_text(self, messages):
        """The messages as the template receives them; a tokenizer whose creator never reads a special token in a user's
        text marks them here."""
        return messages

    def chat_template_text(self) -> str:
        """The chat template's raw text ('' when absent)."""
        return self._chat_template or ""

    def has_chat_template(self) -> bool:
        """Check if tokenizer has a chat template configured."""
        return self._chat_template is not None

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **kwargs
    ) -> Any:
        """
        Apply chat template to messages using Jinja2.

        Universal method that renders the chat_template from tokenizer_config.json.
        Compatible with HuggingFace tokenizer format.

        Args:
            messages: List of message dicts [{"role": "user", "content": "..."}]
            tokenize: If True, return token IDs; if False, return formatted string
            add_generation_prompt: If True, add assistant prompt suffix
            **kwargs: Forwarded into the template render context - HF
                semantics (templates read e.g. `tools` for the tool
                contract, `enable_thinking`, ...)

        Returns:
            Token IDs (if tokenize=True) or formatted string (if tokenize=False)
        """
        if self._chat_template is None:
            raise RuntimeError(
                "ZERO FALLBACK: No chat_template found in tokenizer_config.json.\n"
                "Cannot apply chat template to messages."
            )

        # The vendor's own rendering environment (chat_template.py): sandboxed, trim/lstrip blocks, loop controls,
        # the reference's tojson, raise_exception and strftime_now.
        from neurobrix.core.module.tokenizer.chat_template import environment
        template = environment().from_string(self._chat_template)
        # the special-token strings the template may write: the creator's, as transformers passes its special tokens
        # map (a token absent at the creator is no name in the render, never a stand-in string)
        specials = {k: v for k, v in (("bos_token", self._facts.bos_token), ("eos_token", self._facts.eos_token))
                    if v is not None}
        formatted = template.render(
            messages=self._as_plain_text(messages),
            add_generation_prompt=add_generation_prompt,
            **specials,
            **kwargs,
        )

        if not tokenize:
            return formatted

        # The template has written every special token it wants (its own BOS, or none): encoded as the vendor's
        # apply_chat_template does, with no special token added (transformers: add_special_tokens=False)
        return self.encode(formatted, add_special_tokens=False)


class HFTokenizer(_ChatTemplated):
    """
    HuggingFace Fast Tokenizer wrapper - uses tokenizers library.

    Loads tokenizer.json directly without HuggingFace transformers dependency.
    Provides same interface as SPTokenizer/BPETokenizer for NeuroBrix compatibility.

    Supports:
    - apply_chat_template(): Universal HuggingFace chat template (Jinja2)
    """

    def __init__(self, tokenizer_path: str, facts: TokenizerFacts):
        """
        Initialize from tokenizer.json path and the container's tokenizer facts (contract 2.3).

        Args:
            tokenizer_path: Path to tokenizer.json file
            facts: the tokenizer_config.json facts, read by the container contract (its `added_tokens_decoder`
                included)
        """
        # R34 (Zero Outsider): pure-Python tokenizer.json interpreter - no Rust
        # `tokenizers` lib. PyTokenizer is byte-exact vs tokenizers.Tokenizer
        # (BPE byte-level + byte_fallback, normalizers, pre-tokenizers, decoders,
        # TemplateProcessing, added_tokens) across all embedded models.
        from .json_bpe import PyTokenizer

        self._tokenizer = PyTokenizer.from_file(tokenizer_path)
        self._facts = facts
        # `legacy: false` (a SentencePiece-style tokenizer): the word-start prefix goes only at the start of the
        # input, as the creator's tokenizer does, not after every added token; true or null (not SentencePiece):
        # the prefix rule of tokenizer.json alone
        self._tokenizer.prefix_only_at_start = facts.legacy is False

        # Merge config-only added tokens (contract 2.3 `added_tokens_decoder`) into the matcher, as
        # PreTrainedTokenizerFast does at load: some vendors (GLM-4V class) declare <|image|>/<|video|> ONLY in
        # tokenizer_config.json, not in tokenizer.json's added_tokens. Null: the creator declares no such entry.
        if facts.added_tokens_decoder is not None:
            for tid, entry in facts.added_tokens_decoder.items():
                self._tokenizer.register_added_token({**entry, "id": int(tid)})

        _check_ids_against_vocab(facts, self._tokenizer.token_to_id)
        self._max_length = facts.model_max_length
        self._pad_id = facts.pad_token_id
        self._eos_id = facts.eos_token_id
        self._bos_id = facts.bos_token_id
        self._chat_template = facts.chat_template

    def encode(
        self,
        text: str,
        max_length: Optional[int] = None,
        padding: bool = False,
        add_special_tokens: bool = True,
    ) -> List[int]:
        """Token ids of `text`, framed by the container's facts (`frame_ids`). No truncation or padding unless
        `max_length` is given explicitly."""
        return self.encode_with_mask(text, max_length, padding, add_special_tokens)["input_ids"]

    def encode_with_mask(
        self,
        text: str,
        max_length: Optional[int] = None,
        padding: bool = True,
        add_special_tokens: bool = True,
    ) -> dict:
        """Token ids of `text` and their attention mask: tokenizer.json's normalizers, pre-tokenizers and model on
        the content (its post-processor left out), then the special tokens, truncation and padding ONLY when
        `max_length` is given explicitly (never `model_max_length`)."""
        content = self._tokenizer.encode(text, add_special_tokens=False).ids
        return frame_ids(content, self._facts, max_length, padding, add_special_tokens)

    def __call__(
        self,
        text: Optional[str] = None,
        prompt: Optional[str] = None,
        max_length: Optional[int] = None,
        **kwargs
    ) -> dict:
        """
        Callable interface for variable resolver compatibility.

        Accepts either 'text' or 'prompt' as input.
        Returns dict with 'input_ids' and 'attention_mask' as int64 arrays
        [1, L] - the tokenizer engine's container; the variable resolver puts
        them in the executing engine's container (R33: no torch here).

        Args:
            text: Text to tokenize
            prompt: Alias for text (for variables.json compatibility)
            max_length: Max sequence length (uses config default if None)
            **kwargs: Additional arguments (ignored)

        Returns:
            Dict with 'input_ids' and 'attention_mask' tensors
        """
        import numpy as np

        # Accept either 'text' or 'prompt'
        input_text = text if text is not None else prompt
        if input_text is None:
            raise RuntimeError(
                "ZERO FALLBACK: HFTokenizer requires 'text' or 'prompt' argument."
            )

        # Use encode_with_mask for the core logic
        result = self.encode_with_mask(input_text, max_length=max_length)

        # Convert to tensors (add batch dimension)
        ids = np.asarray([result["input_ids"]], dtype=np.int64)
        mask = np.asarray([result["attention_mask"]], dtype=np.int64)
        return {"input_ids": ids, "attention_mask": mask}

    def token_bytes(self, i: int) -> Optional[bytes]:
        """Token `i`'s bytes inside a text (constrained decoding's vocabulary); None for a special one."""
        return self._tokenizer.token_bytes(i)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs to text.

        Args:
            ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens

        Returns:
            Decoded text string
        """
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @property
    def facts(self) -> TokenizerFacts:
        """The container's tokenizer_config.json facts (contract 2.3): the one place a flow reads a special id."""
        return self._facts

    @property
    def pad_token_id(self) -> int:
        """Return pad token ID."""
        return self._pad_id

    @property
    def vocab_size(self) -> int:
        """Return vocabulary size."""
        return self._tokenizer.get_vocab_size()

    def token_to_id(self, token: str) -> Optional[int]:
        """Return the integer id of a vocab or added/special token, or None."""
        tid = self._tokenizer.token_to_id(token)
        return tid if isinstance(tid, int) and tid >= 0 else None


class TiktokenTokenizer:
    """
    Tiktoken tokenizer for fish-speech / OpenAudio models.

    Loads *.tiktoken file with optional special_tokens.json.
    Provides same interface as SPTokenizer/HFTokenizer.
    """

    def __init__(self, tiktoken_path: Path, tokenizer_dir: Path, facts: TokenizerFacts):
        self._facts = facts
        self.max_length = facts.model_max_length

        # R34 (Zero Outsider): pure-Python tiktoken BPE - no `tiktoken` lib.
        # PyTiktoken parses the .tiktoken ranks + special_tokens.json and runs
        # the byte-level BPE over the creator's chunks, byte-exact vs tiktoken.
        from .tiktoken_bpe import PyTiktoken
        st_json = tokenizer_dir / "special_tokens.json"
        self._special_tokens = {}
        if st_json.exists():
            with open(st_json, encoding="utf-8") as f:
                self._special_tokens = json.load(f)
        # a `.tiktoken` file holds the merges alone: how the text is cut before them is the container's (amendment 39)
        pattern = read_fact(facts.config, "split_pattern", where=facts.where, kind=str)
        self._enc = PyTiktoken.from_file(str(tiktoken_path), pattern,
                                         special_tokens_path=str(st_json) if st_json.exists() else None)
        # the special ids are the container's (contract 2.3), checked against the special-token table
        _check_ids_against_vocab(facts, lambda tok: _table_id(self._special_tokens.get(tok)))
        self._bos_id = facts.bos_token_id
        self._eos_id = facts.eos_token_id
        self._pad_id = facts.pad_token_id

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs) -> Any:
        ids = self._enc.encode(text, allowed_special="all")
        if add_special_tokens and self._facts.add_bos_token:
            ids = [self._facts.require_one("bos_token_id")] + ids
        if add_special_tokens and self._facts.add_eos_token:
            ids = ids + [self._facts.require_one("eos_token_id")]
        return ids

    def token_bytes(self, i: int) -> Optional[bytes]:
        """Token `i`'s bytes inside a text (constrained decoding's vocabulary); None for a special one."""
        return self._enc.token_bytes(i)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            special_ids = {_table_id(info) for info in self._special_tokens.values()} - {None}
            ids = [i for i in ids if i not in special_ids]
        return self._enc.decode(ids)

    @property
    def facts(self) -> TokenizerFacts:
        """The container's tokenizer_config.json facts (contract 2.3): the one place a flow reads a special id."""
        return self._facts

    @property
    def eos_token_id(self) -> Optional[int]:
        return self._eos_id

    @property
    def bos_token_id(self) -> Optional[int]:
        return self._bos_id

    @property
    def pad_token_id(self) -> int:
        return self._pad_id


#: Stands inside a special token's text that a user wrote, so that it is read as text (a code point no text interchanges).
_PLAIN = "\ufdd0"


class TekkenTokenizer(_ChatTemplated):
    """
    Mistral Tekken tokenizer (tekken.json format).

    Uses mistral_common for native Tekken tokenization.
    Provides same interface as SPTokenizer/HFTokenizer.
    """

    def __init__(self, tekken_path: Path, facts: TokenizerFacts):
        self._facts = facts
        self.max_length = facts.model_max_length

        # R34 (Zero Outsider): pure-Python Tekken BPE - no `mistral_common`.
        # PyTekken reproduces Tekkenizer id semantics (special-token offset,
        # vocab truncation) and is byte-exact vs mistral_common.
        from .tekken_bpe import PyTekken
        self._inner = PyTekken.from_file(str(tekken_path))

        # the special-token table of tekken.json (decode skips it); the ids the framing adds are the container's
        with open(tekken_path, encoding="utf-8") as f:
            tekken_data = json.load(f)
        self._special_tokens = {st.get("token_str", ""): st.get("rank")
                                for st in tekken_data.get("special_tokens", [])}
        _check_ids_against_vocab(facts, self._special_tokens.get)
        self._specials = re.compile("|".join(re.escape(t) for t in sorted(filter(None, self._special_tokens), key=len, reverse=True))
                                    or r"(?!)")
        self._chat_template = facts.chat_template
        self._bos_id = facts.bos_token_id
        self._eos_id = facts.eos_token_id
        self._pad_id = facts.pad_token_id

    def _as_plain_text(self, messages):
        """The creator encodes a user's text alone, so a special token written in it is text: marked, `encode` reads it so."""
        def plain(value):
            if isinstance(value, str):
                return self._specials.sub(lambda m: m[0][0] + _PLAIN + m[0][1:], value.replace(_PLAIN, _PLAIN * 2))
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            return [plain(item) for item in value] if isinstance(value, list) else value
        return plain(messages)

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs) -> Any:
        """The ids of `text`: each special token written in it is its id, what stands between two is encoded alone, as the
        creator encodes the parts of a conversation."""
        ids, at = [], 0
        for found in (*self._specials.finditer(text), None):
            words = text[at:found.start() if found else len(text)]
            ids += self._inner.encode(re.sub(f"{_PLAIN}({_PLAIN}?)", r"\1", words))
            if found:
                ids.append(self._special_tokens[found[0]])
                at = found.end()
        if add_special_tokens and self._facts.add_bos_token:
            ids = [self._facts.require_one("bos_token_id")] + ids
        if add_special_tokens and self._facts.add_eos_token:
            ids = ids + [self._facts.require_one("eos_token_id")]
        return ids

    def token_bytes(self, i: int) -> Optional[bytes]:
        """Token `i`'s bytes inside a text (constrained decoding's vocabulary); None for a special one."""
        return self._inner.token_bytes(i)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            special_ids = set(self._special_tokens.values())
            ids = [i for i in ids if i not in special_ids]
        return self._inner.decode(ids, keep_special=not skip_special_tokens)

    @property
    def facts(self) -> TokenizerFacts:
        """The container's tokenizer_config.json facts (contract 2.3): the one place a flow reads a special id."""
        return self._facts

    @property
    def eos_token_id(self) -> Optional[int]:
        return self._eos_id

    @property
    def bos_token_id(self) -> Optional[int]:
        return self._bos_id

    @property
    def pad_token_id(self) -> int:
        return self._pad_id


def _one_file(tokenizer_dir: Path, pattern: str, where: str) -> Path:
    """The one data file of a declared tokenizer class (`*.model`, `*.tiktoken`): none, or several to choose from,
    is a refusal naming them, never the first a glob happens to return."""
    found = sorted(tokenizer_dir.glob(pattern))
    if len(found) != 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} declares a tokenizer that reads ONE {pattern}; "
                              f"{tokenizer_dir} holds {[p.name for p in found]}.")
    return found[0]


def _file(tokenizer_dir: Path, name: str, where: str) -> Path:
    """A data file the declared tokenizer class reads, or a refusal naming it."""
    path = tokenizer_dir / name
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} declares a tokenizer that reads {name}; "
                              f"{tokenizer_dir} has none.")
    return path


def load_tokenizer_from_path(
    tokenizer_dir: Path,
    where: Optional[str] = None,
) -> "SPTokenizer | BPETokenizer | HFTokenizer | TiktokenTokenizer | TekkenTokenizer":
    """The tokenizer a module declares: its `tokenizer_config.json` facts (contract 2.3) read by the container
    contract, its runner chosen by the declared `tokenizer_class` (never by which files happen to be present), its
    data file read by that runner. `where` names the model for a refusal (default: the module's folder)."""
    tokenizer_dir = Path(tokenizer_dir)
    where = f"{where or tokenizer_dir} tokenizer_config.json"
    config = read_tokenizer_config(tokenizer_dir)
    facts = tokenizer_facts(config, where)
    kind = facts.tokenizer_class
    if kind == "SentencePiece":
        return SPTokenizer(_one_file(tokenizer_dir, "*.model", where).read_bytes(), facts)
    if kind == "HFTokenizer":
        return HFTokenizer(str(_file(tokenizer_dir, "tokenizer.json", where)), facts)
    if kind == "BPETokenizer":
        with open(_file(tokenizer_dir, "vocab.json", where), encoding="utf-8") as f:
            vocab = json.load(f)
        with open(_file(tokenizer_dir, "merges.txt", where), encoding="utf-8") as f:
            merges = [line for line in f.read().split("\n") if line and not line.startswith("#")]
        return BPETokenizer(vocab, merges, facts)
    if kind == "TiktokenTokenizer":
        return TiktokenTokenizer(_one_file(tokenizer_dir, "*.tiktoken", where), tokenizer_dir, facts)
    return TekkenTokenizer(_file(tokenizer_dir, "tekken.json", where), facts)    # "Tekken": the closed set's last
