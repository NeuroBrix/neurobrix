"""A graph weight binds the stored weight of its own name, or the one its container declares it tied to - nothing else.

The executor used to reconcile names: a trailing-suffix lookup (three copies, both branches) and prefix passes
(swap, prepend `model.`, strip a segment) that bound a graph name to whatever loader key looked like it. A read of
the 64 served containers (staging/dell_3701_weight_names) found every parameter bound by its exact name except one
weight in four Wan text encoders, which the container DECLARES tied (`topology.json` tied_weights: param
`encoder.token_embed.weight`, source `token_embed.weight`). The engine now reads that declaration and refuses the
rest by name.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.graph_executor import GraphExecutor
from neurobrix.core.runtime.graph_weight_map import graph_weight_map
from neurobrix.core.runtime.tied_weights import TiedWeightsError, ties_within

WAN = {"components": {"text_encoder": {"tied_weights": [
    {"param": "encoder.token_embed.weight", "source_component": "text_encoder", "source_weight": "token_embed.weight"}]},
    "lm_head": {"tied_weights": [
        {"param": "weight", "source_component": "model", "source_weight": "token_embed.weight"}]}}}


def test_a_tie_within_the_component_is_read():
    assert ties_within(WAN, "text_encoder") == {"encoder.token_embed.weight": "token_embed.weight"}


def test_a_tie_to_another_component_is_the_flows():
    assert ties_within(WAN, "lm_head") == {}


def test_no_declaration_is_no_tie():
    assert ties_within({"components": {"vae": {}}}, "vae") == {}


@pytest.mark.parametrize("entries", [{"param": "a"}, [{"param": "a", "source_weight": "b"}], ["a"]])
def test_a_malformed_declaration_is_refused(entries):
    with pytest.raises(TiedWeightsError, match="tied_weights"):
        ties_within({"components": {"c": {"tied_weights": entries}}}, "c")


INDEX = ["token_embed.weight", "block.0.attn.query.weight", "final_norm.weight"]
TIES = {"encoder.token_embed.weight": "token_embed.weight"}


def test_a_consumed_tied_param_loads_its_stored_weight():
    wanted = GraphExecutor.consumed_in_loader_space({"encoder.token_embed.weight"}, INDEX, set(), flow_reads=False,
                                                    ties=TIES)
    assert wanted == {"token_embed.weight"}


def test_an_untied_name_the_index_lacks_loads_nothing_by_a_suffix():
    wanted = GraphExecutor.consumed_in_loader_space({"encoder.token_embed.weight", "x.block.0.attn.query.weight"},
                                                    INDEX, set(), flow_reads=False)
    assert wanted == set()


def test_the_load_binding_names_the_tie():
    binding = GraphExecutor.binding_of_the_loaded({"encoder.token_embed.weight", "final_norm.weight"}, INDEX, set(),
                                                  flow_reads=False, ties=TIES)
    assert binding == {"token_embed.weight": "token_embed.weight", "final_norm.weight": "final_norm.weight",
                       "encoder.token_embed.weight": "token_embed.weight"}


def _executor(weights, ties):
    return SimpleNamespace(_dag={"tensors": {}}, _weights=weights, _pending_weight_binding={"a": "a"},
                           _tied_weights=lambda: ties)


def test_the_run_holds_a_tied_param_beside_its_source_by_reference():
    w = object()
    ex = _executor({"token_embed.weight": w}, TIES)
    GraphExecutor._bind_tied_weights(ex)
    assert ex._weights["encoder.token_embed.weight"] is w
    assert ex._pending_weight_binding is None


def test_no_declared_tie_holds_no_alias():
    ex = _executor({"token_embed.weight": object()}, {})
    GraphExecutor._bind_tied_weights(ex)
    assert set(ex._weights) == {"token_embed.weight"}


def test_the_weight_map_binds_exact_names_only():
    w = object()
    tensors = {"param::encoder.token_embed.weight": {}, "param::token_embed.weight": {}, "buffer::b.inv_freq": {}}
    m, _ = graph_weight_map({"token_embed.weight": w, "inv_freq": object()}, tensors, None)
    assert m == {"param::token_embed.weight": w}
