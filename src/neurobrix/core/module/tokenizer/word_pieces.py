"""The pieces of each word of a text for a network that names words (container contract `components/<c>/words.json` of
`flow.text_front_end.transformer_tagger`): byte pairs cut as GPT-2 cuts them, read by windows that overlap, one label a
word. The creator's own rules: spacy-curated-transformers `tokenization/bbpe_encoder.py`, `models/with_strided_spans.py`,
`models/pooling.py`. Pure Python and numpy on the host: a branch only runs the network."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, NamedTuple, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_count, read_fact, read_member
from neurobrix.core.module.tokenizer.json_bpe import byte_level_parts, byte_pairs


class PieceTable(NamedTuple):
    """One `words.json`: the byte pairs, the ids that open, close and fill a window, and what a row of scores names."""
    pairs: Any
    bos: int
    eos: int
    pad: int
    window: int
    stride: int
    labels: Tuple[str, ...]
    no_piece_label: str

    def ids(self, word: str) -> List[int]:
        """The pieces of one word, the blank before it included."""
        return [self.pairs.vocab[piece] for part in byte_level_parts(word) for piece in self.pairs.tokenize_piece(part)]

    def windows(self, pieces: Sequence[int]) -> np.ndarray:
        """`pieces` between their two marks, a window every `stride`, the last ones filled up."""
        text = [self.bos, *pieces, self.eos]
        starts = range(0, len(text), self.stride)
        rows = [text[s:s + self.window] for s in starts]
        width = max(len(row) for row in rows)
        return np.asarray([row + [self.pad] * (width - len(row)) for row in rows], dtype=np.int64)

    def scores(self, windows: Sequence[np.ndarray], pieces: int) -> np.ndarray:
        """One row of scores a piece, the marks taken off; a piece two windows read takes the mean of its two rows."""
        length = pieces + 2
        total = np.zeros((length, windows[0].shape[-1]), dtype=np.float32)
        count = np.zeros((length, 1), dtype=np.float32)
        for i, rows in enumerate(windows):
            start = i * self.stride
            kept = min(self.window, length - start)
            total[start:start + kept] += rows[:kept]
            count[start:start + kept] += 1
        return (total / count)[1:-1]


def piece_table(path: Path) -> PieceTable:
    """The table `path` states, each member read by its name."""
    member, where = read_member(path), f"components/{path.parent.name}/words.json"
    vocab, merges = read_fact(member, "vocab", where=where, kind=dict), read_fact(member, "merges", where=where, kind=list)
    labels = read_fact(member, "labels", where=where, kind=list)
    window, stride = read_count(member, "window", where), read_count(member, "stride", where)
    if not vocab or not labels or not window <= 2 * stride <= 2 * window:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where}: 'vocab' and 'labels' hold something and 'stride' = "
                              f"{stride} lies between half of 'window' = {window} and all of it.")
    marks = (read_fact(member, key, where=where, kind=int) for key in ("bos_id", "eos_id", "pad_id"))
    return PieceTable(byte_pairs(vocab, merges), *marks, window, stride, tuple(labels),
                      read_fact(member, "no_piece_label", where=where, kind=str))


def word_labels(words: Sequence[Tuple[str, bool]], blanks: Sequence[str], table: PieceTable,
                run: Callable[[np.ndarray], np.ndarray]) -> List[str]:
    """The label of each word. `words` are (its text, whether it is made of blanks only), `blanks` what follows each one;
    `run` gives the scores of one window `[1, pieces]`, a row a piece."""
    before = ("", *blanks)
    ids = [[] if blank else table.ids(before[i] + text) for i, (text, blank) in enumerate(words)]
    pieces = [i for word in ids for i in word]
    if not pieces:
        return [table.no_piece_label] * len(words)
    scores = table.scores([run(row[None]) for row in table.windows(pieces)], len(pieces))
    if scores.shape[-1] != len(table.labels):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the network gives {scores.shape[-1]} scores a piece and its "
                              f"words.json names {len(table.labels)} labels.")
    named, at = [], 0
    for word in ids:
        rows = scores[at:at + len(word)]
        at += len(word)
        named.append(table.labels[int(rows.mean(axis=0).argmax())] if word else table.no_piece_label)
    return named
