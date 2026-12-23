"""The network a request may choose to name its words (`core/module/tokenizer/word_pieces`): the pieces, the windows and
the means are the creator's, executed beside these (spacy-curated-transformers `models/with_strided_spans.py`,
`models/pooling.py`)."""
import json

import numpy as np
import pytest

from neurobrix.core.module.tokenizer.word_pieces import piece_table, word_labels

G = "\u0120"                                       # the blank, as a byte pair table writes it
MEMBER = {"vocab": {"a": 3, "b": 4, "ab": 5, G: 6, G + "a": 7, "1": 8, ".": 9}, "merges": [["a", "b"], [G, "a"]], "bos_id": 0,
          "eos_id": 2, "pad_id": 1, "window": 6, "stride": 4, "labels": ["X", "NN", "VB"], "no_piece_label": "_SP"}


def _table(tmp_path, **changed):
    path = tmp_path / "components" / "big" / "words.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: v for k, v in {**MEMBER, **changed}.items() if v is not ...}))
    return piece_table(path)


def test_a_word_is_read_with_the_blank_before_it(tmp_path):
    table = _table(tmp_path)
    assert [table.ids(word) for word in ("ab", " ab", "aba", " a1.", "")] == [[5], [6, 5], [5, 3], [7, 8, 9], []]


def test_the_windows_overlap_and_their_scores_are_shared(tmp_path):
    table = _table(tmp_path)
    assert table.windows([10, 11, 12]).tolist() == [[0, 10, 11, 12, 2], [2, 1, 1, 1, 1]]
    rows = table.windows(list(range(10, 17)))
    assert rows.tolist() == [[0, 10, 11, 12, 13, 14], [13, 14, 15, 16, 2, 1], [2, 1, 1, 1, 1, 1]] and rows.dtype == np.int64
    scores = table.scores([np.full((6, 1), n, np.float32) for n in (1.0, 2.0, 5.0)], 7)
    assert scores.dtype == np.float32 and scores[:, 0].tolist() == [1, 1, 1, 1.5, 1.5, 2, 2]


def test_a_word_takes_the_label_of_the_mean_of_its_pieces(tmp_path):
    table, seen = _table(tmp_path), []
    # by the piece
    by_id = {5: [0, 1, 0], 7: [0, 0, 3], 8: [0, 2, 0], 9: [0, 2, 0], 0: [9, 0, 0], 1: [9, 0, 0], 2: [9, 0, 0]}

    def run(window):
        seen.append(window.shape)
        return np.asarray([by_id[int(i)] for i in window[0]], np.float32)
    words, blanks = [("ab", False), ("\n", True), ("a1.", False)], [" ", "", ""]
    # the word after the line break is read with nothing before it; the break itself has no piece
    by_id[3] = [0, 0, 3]
    assert word_labels(words, blanks, table, run) == ["NN", "_SP", "NN"]          # (0,0,3) (0,2,0) (0,2,0): the mean, not the first
    assert seen == [(1, 6), (1, 6)]                                               # one window a pass
    assert word_labels([(" ", True)], [""], table, None) == ["_SP"]
    with pytest.raises(RuntimeError, match="gives 2 scores a piece and its words.json names 3 labels"):
        word_labels(words, blanks, table, lambda window: np.zeros((window.shape[1], 2), np.float32))


@pytest.mark.parametrize("changed, said", [
    *(({key: ...}, key) for key in MEMBER), ({"stride": 2}, "'stride' = 2"), ({"stride": 7}, "'stride' = 7"), ({"window": 0}, "window"),
    ({"labels": []}, "'labels'"), ({"vocab": {}}, "'vocab'")])
def test_each_member_of_the_table_is_the_container_s_or_refused(tmp_path, changed, said):
    with pytest.raises(RuntimeError, match=said):
        _table(tmp_path, **changed)
    assert [_table(tmp_path, stride=n).stride for n in (3, 6)] == [3, 6]
