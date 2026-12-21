# core/module/tokenizer/__init__.py
"""
Tokenizer Module.

Text tokenization for every model family: the five runners of the container contract's `tokenizer_class`
(section 2.3), each built from the module's `tokenizer_config.json` facts (`contract.tokenizer_facts`).

Classes:
- SPTokenizer: SentencePiece
- BPETokenizer: Byte-Pair Encoding (CLIP merges + vocab)
- HFTokenizer: tokenizer.json
- TiktokenTokenizer: *.tiktoken
- TekkenTokenizer: tekken.json

Functions:
- load_tokenizer_from_path: the runner a module's declared `tokenizer_class` names
"""

from neurobrix.core.module.tokenizer.sp_tokenizer import (
    SPTokenizer,
    BPETokenizer,
    HFTokenizer,
    TiktokenTokenizer,
    TekkenTokenizer,
    load_tokenizer_from_path,
)

__all__ = [
    "SPTokenizer",
    "BPETokenizer",
    "HFTokenizer",
    "TiktokenTokenizer",
    "TekkenTokenizer",
    "load_tokenizer_from_path",
]
