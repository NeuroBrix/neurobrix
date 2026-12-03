"""The SDPA K layout of a graph CUT for layer_streaming is the one the whole graph recorded.

A layer_streaming plan cuts a component's graph into pieces (`build_segment_graph`): each tensor crossing a seam
becomes a producer-less input that names what it aliases (`seam_alias_of`). When the seam falls between the
decomposition's transpose of K and the attention, the piece holding the attention sees K arrive with no transpose:
the layout pass read that seam as the end of K's chain (0 swaps, "not transposed") while the recorded shapes said
transposed. Qwen2.5-Coder-7B compiled was refused at seq 23 (chain and shapes disagree), and at seq 64 (= head_dim,
where the shapes settle nothing) the layout was silently wrong. At a seam the pass now takes the layout the whole
graph recorded at load; a piece reaching a seam with no recorded layout is refused by name."""
import copy

import pytest

from neurobrix.core.runtime.graph_executor import GraphExecutor
from neurobrix.triton.prism.layer_partition import Segment, build_segment_graph

from tests.unit.kernels.test_sdpa_k_layout_is_read_not_guessed import _dag


def _whole(seq):
    """The q/k/v -> transpose(K) -> SDPA graph with its execution order and consumers, as a loaded component."""
    dag = _dag(transposed=True, seq=seq)
    dag["execution_order"] = ["q_src::0", "v_src::0", "k_src::0", "t::0", "sdpa::0"]
    for uid, op in dag["ops"].items():
        for tid in op["output_tensor_ids"]:
            dag["tensors"][tid]["producer_op_uid"] = uid
        for tid in op["input_tensor_ids"]:
            dag["tensors"][tid].setdefault("consumer_op_uids", []).append(uid)
    dag["output_tensor_ids"] = ["out::0"]
    return dag


def _mark(dag):
    ex = GraphExecutor.__new__(GraphExecutor)
    ex._dag = dag
    ex._mark_sdpa_k_layout()
    return dag


def _piece_with_the_attention(whole):
    """The piece made of the attention alone: q, k and v all cross the seam."""
    return build_segment_graph(whole, Segment(index=1, first_op="sdpa::0", last_op="sdpa::0", op_count=1))


@pytest.mark.parametrize("seq", [23, 64])
def test_the_piece_takes_the_whole_graphs_layout_at_the_seam(seq):
    whole = _mark(_whole(seq))
    assert whole["ops"]["sdpa::0"]["attributes"]["nbx_k_pre_transposed"] is True
    piece = _piece_with_the_attention(whole)
    k_in = piece["ops"]["sdpa::0"]["input_tensor_ids"][1]
    assert piece["tensors"][k_in].get("seam_alias_of") == "k::0", piece["tensors"][k_in]
    attrs = _mark(piece)["ops"]["sdpa::0"]["attributes"]
    assert attrs["nbx_k_pre_transposed"] is True
    assert attrs["nbx_v_pre_transposed"] is False
    assert whole["ops"]["sdpa::0"]["attributes"]["nbx_k_pre_transposed"] is True     # the whole graph untouched


def test_a_piece_with_no_recorded_layout_is_refused_by_name():
    piece = _piece_with_the_attention(_whole(23))          # the whole graph never marked
    with pytest.raises(RuntimeError, match="reaches a seam of a cut graph"):
        _mark(copy.deepcopy(piece))


def test_the_whole_graph_still_disagrees_loudly_when_chain_and_shapes_do():
    whole = _whole(23)
    whole["tensors"]["k::0"]["shape"] = [1, 32, 23, 64]    # shapes say plain, the chain says transposed
    with pytest.raises(RuntimeError, match="say the opposite"):
        _mark(whole)
