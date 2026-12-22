"""The consumed-weight filter is applied in the loader's key space, and it
knows BOTH readers of the weight dict.

2026-09-13: Wan2.2's text encoder rendered in compiled mode and died in triton
at aten.embedding::0 with a None weight. The graph names the embedding
`encoder.token_embed.weight`; the index stores `token_embed.weight`; the
`only=` filter compared the two by exact membership BEFORE the suffix
reconciliation that would have joined them, so the weight was never loaded.

Same day, the full suite on the fixed tree: ten triton cells (four VLMs, two
audio-LLMs, a TTS backbone, two int4 builds, one warm serve) failed with
"requires embed_tokens weight" or a None weight at `aten.mm::0`. The graph is
not the only reader of the weight dict. A language model whose graph takes
`inputs_embeds` never consumes its token embedding - the FLOW handler reads it
by name to build the context and the tied logits - and an int4 build stores a
consumed `X.weight` as three keys the graph never names, each of which the
index says it `encodes`. Register entry 50.

2026-12-22 (#3701): the suffix and prefix reconciliation is gone (red line 23). A read of the 64 served containers
found every parameter named as its graph names it, but one weight of four Wan text encoders, which the container
declares tied (`topology.json` tied_weights). The filter loads a consumed name's own key, or its declared tie's
stored weight, and nothing found by a suffix.

Run: PYTHONPATH=src python -m pytest tests/unit/runtime/test_consumed_weights_reach_the_loader_key_space.py
"""
from neurobrix.core.runtime.graph_executor import GraphExecutor

filt = GraphExecutor.consumed_in_loader_space


def test_a_prefix_difference_is_not_joined_by_a_guess():
    # A graph that names `encoder.X` against an index holding `X`, with no declared tie: nothing consumed is
    # loaded by a suffix; the bind then refuses the names by name (`refuse_unbound_weights`).
    consumed = {"encoder.token_embed.weight", "encoder.block.0.attn.key.weight"}
    graph_params = consumed | {"encoder.block.1.attn.key.weight"}
    index = ["token_embed.weight", "block.0.attn.key.weight", "block.1.attn.key.weight"]
    assert filt(consumed, index, graph_params, flow_reads=False) == set()


def test_none_means_everything_as_before():
    assert filt(None, ["a", "b"], {"a"}) is None


def test_a_weight_the_flow_reads_outside_the_graph_is_loaded():
    # A VLM / audio-LLM language model: the graph takes inputs_embeds, so no
    # op consumes the token embedding; the flow handler reads it by name.
    # The same holds for the head a flow projects logits with. Neither is a
    # block weight, and every non-block weight is loaded, whatever the graph
    # says; an unrouted expert is a block weight no op consumes and stays out.
    consumed = {"block.0.attn.key.weight", "block.0.attn.out.weight"}
    index = ["token_embed.weight", "norm.weight", "lm_head.weight",
             "block.0.attn.key.weight", "block.0.attn.out.weight",
             "block.0.mlp.experts.7.down.weight"]
    graph_params = consumed | {"block.0.mlp.experts.3.down.weight"}
    wanted = filt(consumed, index, graph_params)
    assert {"token_embed.weight", "norm.weight", "lm_head.weight"} <= wanted, wanted
    assert "block.0.mlp.experts.7.down.weight" not in wanted, wanted


def test_an_encoded_weight_is_wanted_through_the_name_the_index_says_it_encodes():
    # int4-g128-asym: the graph names `X.weight`; the index holds three keys
    # per encoded weight, each carrying `encodes: X.weight`. The triplet of a
    # consumed name is wanted; the triplet of an unconsumed block name is not;
    # and a dense block parameter whose leaf happens to be `scales` is judged
    # by its own name, not by a leaf rule.
    consumed = {"block.0.attn.key.weight"}
    graph_params = consumed | {"block.3.attn.key.weight", "block.3.norm.scales"}
    index = ["block.0.attn.key.qweight", "block.0.attn.key.scales", "block.0.attn.key.qmins",
             "block.3.attn.key.qweight", "block.3.attn.key.scales", "block.3.attn.key.qmins",
             "block.3.norm.scales"]
    encodes = {k: k.rsplit(".", 1)[0] + ".weight" for k in index if "attn.key" in k}
    wanted = filt(consumed, index, graph_params, encodes)
    assert wanted == {"block.0.attn.key.qweight", "block.0.attn.key.scales",
                      "block.0.attn.key.qmins"}, wanted


def test_exact_names_are_the_identity_binding():
    # The served container: every index key IS a graph name.
    graph_params = {"block.0.attn.key.weight", "block.1.attn.key.weight", "token_embed.weight"}
    consumed = {"block.0.attn.key.weight"}
    assert filt(consumed, sorted(graph_params), graph_params) == \
        {"block.0.attn.key.weight", "token_embed.weight"}


def test_every_consumed_name_is_held_after_the_filtered_load():
    # What the filter keeps, held under its own name (an encoded triplet folded under the dense name it encodes),
    # covers every consumed name - on the exact and the encoded index shapes.
    cases = [
        ({"block.0.attn.key.weight"}, ["token_embed.weight", "block.0.attn.key.weight", "block.1.attn.key.weight"], {}),
        ({"block.0.attn.key.weight"},
         ["block.0.attn.key.qweight", "block.0.attn.key.scales", "block.0.attn.key.qmins",
          "block.3.attn.key.qweight"],
         {"block.0.attn.key.qweight": "block.0.attn.key.weight",
          "block.0.attn.key.scales": "block.0.attn.key.weight",
          "block.0.attn.key.qmins": "block.0.attn.key.weight",
          "block.3.attn.key.qweight": "block.3.attn.key.weight"}),
    ]
    for consumed, index, encodes in cases:
        loaded = [k for k in index if k in filt(consumed, index, consumed, encodes)]
        assert consumed <= {encodes.get(k, k) for k in loaded}, (consumed, loaded)


def _executor_with(graph_params, tmp_path, index_keys, consumed):
    import json
    ex = GraphExecutor.__new__(GraphExecutor)
    tensors = {f"param::{n}": {"is_parameter": True, "weight_name": n} for n in graph_params}
    ops = {"op0": {"input_tensor_ids": [f"param::{n}" for n in consumed]}}
    ex._dag = {"tensors": tensors, "ops": ops, "execution_order": ["op0"]}
    comp = tmp_path / "components" / "c"; comp.mkdir(parents=True)
    (comp / "weights_index.json").write_text(json.dumps({"tensors": {k: {} for k in index_keys}}))
    return ex


def test_the_run_holds_a_declared_tie_beside_its_stored_weight(tmp_path):
    # The container declares the tie (topology.json tied_weights); the load reads its stored weight and the run
    # holds the graph's name for it by reference - no copy, no suffix.
    import json
    consumed = {"encoder.token_embed.weight", "block.0.attn.key.weight"}
    graph_params = consumed | {"block.1.attn.key.weight"}
    index = ["token_embed.weight", "block.0.attn.key.weight", "block.1.attn.key.weight"]
    ex = _executor_with(graph_params, tmp_path, index, consumed)
    ex._dag["component_name"] = "c"
    ex._cache_path = str(tmp_path)
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"c": {"tied_weights": [
        {"param": "encoder.token_embed.weight", "source_component": "c", "source_weight": "token_embed.weight"}]}}}))
    wanted = ex._consumed_in_loader_space(ex.consumed_weight_names(), tmp_path, "c")
    assert wanted == {"token_embed.weight", "block.0.attn.key.weight"}, wanted
    ex._weights = {k: object() for k in wanted}          # what the loader returns
    ex._bind_tied_weights()
    assert ex._weights["encoder.token_embed.weight"] is ex._weights["token_embed.weight"]
    assert getattr(ex, "_pending_weight_binding", None) is None, "spent once"


def test_an_unreadable_index_loads_everything(tmp_path):
    # The graph-space set handed to a loader that filters index keys by exact
    # membership is the Wan2.2 failure; without an index the answer is None.
    ex = GraphExecutor.__new__(GraphExecutor)
    ex._dag = {"tensors": {}, "ops": {}, "execution_order": []}
    assert ex._consumed_in_loader_space({"a.weight"}, tmp_path, "absent") is None


# ─────────── 2026-09-25: a layer_streaming piece is not a reader for the flow ───────────
#
# The flow reads its component's BASE executor by name; under `layer_streaming` the base holds
# every non-block weight resident (`load_flow_read_weights`) and a piece loads only what its own
# ops consume. Before, every piece loaded every non-block key with every run - granite-speech's
# 8 pieces loaded 48-53 weights each for ~46 they read, the embedding among them, in no plan's
# budget - while the base the flow reads held none (the Mac's 30 "requires embed_tokens weight").

def test_a_piece_loads_only_what_its_ops_consume():
    # A piece holding block 0 and the final norm; the embedding and the head are elsewhere.
    consumed = {"block.0.attn.key.weight", "norm.weight"}
    index = ["token_embed.weight", "norm.weight", "lm_head.weight",
             "block.0.attn.key.weight", "block.1.attn.key.weight"]
    graph_params = consumed
    wanted = filt(consumed, index, graph_params, flow_reads=False)
    assert wanted == {"block.0.attn.key.weight", "norm.weight"}, wanted


def test_a_whole_executor_still_serves_the_flow():
    consumed = {"block.0.attn.key.weight"}
    index = ["token_embed.weight", "norm.weight", "block.0.attn.key.weight"]
    assert filt(consumed, index, consumed) == {"token_embed.weight", "norm.weight",
                                                "block.0.attn.key.weight"}


def test_the_binding_follows_the_same_rule():
    consumed = {"block.0.attn.key.weight"}
    index = ["token_embed.weight", "block.0.attn.key.weight"]
    loaded = GraphExecutor.binding_of_the_loaded(consumed, index, consumed, flow_reads=False)
    assert set(loaded.values()) == {"block.0.attn.key.weight"}, loaded


def test_an_encoded_weight_is_held_and_borrowed_as_the_tensor_it_was_assembled_into():
    """An int4 build stores `head.weight` as `head.qweight`/`.scales`/`.qmins`, and the loader
    assembles them into ONE tensor under `head.weight` (`assemble_quantized`). A base that holds
    it must count the triplet as held (else every call reloads it, and the joined arenas grow),
    and a piece that consumes it must take the assembled tensor, not load a second copy - the
    guardian's review of 2026-09-25."""
    assembled = object()
    lender = {"head.weight": assembled, "norm.weight": object()}
    for leaf in ("qweight", "scales", "qmins"):
        assert GraphExecutor._held_as(f"head.{leaf}", lender, "triton") == "head.weight"
    assert GraphExecutor._held_as("block.0.w.qweight", lender, "triton") is None
    piece = GraphExecutor.__new__(GraphExecutor)
    piece.mode = "triton"                       # encoded builds run on the Triton engine only
    piece._borrow_from = type("Base", (), {"_weights": lender})()
    keep, taken = piece._borrow({"head.qweight", "head.scales", "head.qmins",
                                 "norm.weight", "block.0.w.weight"})
    assert keep == {"block.0.w.weight"}, keep
    assert taken == {"head.weight": assembled, "norm.weight": lender["norm.weight"]}, taken


def test_a_declared_tie_is_loaded_in_a_piece():
    # 2026-10-11, Wan2.1-T2V-1.3B native, layer_streaming: the text encoder's graph names the embedding
    # `encoder.token_embed.weight` (read by aten.embedding::0); the index holds only `token_embed.weight`, which
    # the container declares as its tie. A segment with no flow read that consumes the embedding loads that key.
    graph_params = {"encoder.token_embed.weight", "token_embed.weight",
                    "blocks.0.attn.q.weight", "blocks.1.attn.q.weight"}
    index = ["token_embed.weight", "blocks.0.attn.q.weight", "blocks.1.attn.q.weight"]
    consumed = {"encoder.token_embed.weight", "blocks.0.attn.q.weight"}
    ties = {"encoder.token_embed.weight": "token_embed.weight"}
    assert filt(consumed, index, graph_params, None, False, ties) == {"token_embed.weight", "blocks.0.attn.q.weight"}
    loaded = GraphExecutor.binding_of_the_loaded(consumed, index, graph_params, None, False, ties)
    assert loaded["encoder.token_embed.weight"] == "token_embed.weight"
    assert filt(consumed, index, graph_params, None, False) == {"blocks.0.attn.q.weight"}, "no tie, no suffix"
