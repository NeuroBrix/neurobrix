"""The KV-cached decoder of a flow is the component the flow NAMES - the VLM flow's
`generation.lm_component` as much as the autoregressive flow's - so Prism charges the
KV cache it plans to that component and an expert store beside it is granted the room
that remains, never the room the cache was promised.

Measured 2026-10-13 on Qwen3-Omni-30B-A3B-Instruct (32 GB V100, triton): the flow is
`vlm` with `lm_component: thinker.model`; `decode_lm_component` returned None, the
solver fell back to the names `language_model` / `model` / `llm` (none exist), the KV
plan was charged to nobody, and the expert store's grant took the whole usable card
(`_zero3_resident_budgets`); the cell died at the lm_head copy with 206 MB free.

What this test does if the code is wrong: the VLM cell fails when the named decoder is
not returned (red before this change); the unknown-name cell fails if a name the flow
gives but the container does not hold is taken; the other cells fail if a flow that
decodes is read as one that does not, or the reverse.

Run: python -m pytest tests/unit/runtime/test_the_decoder_a_flow_names_carries_the_kv_plan.py
"""
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.lm_facts import DECODING_FLOWS, decode_lm_component
from tests.unit.decoder_facts import decoding


def test_a_vlm_flow_names_its_decoder():
    topo = decoding("vlm", "thinker.model", head="thinker.lm_head", components=["thinker.visual"])
    assert decode_lm_component(topo) == "thinker.model"


def test_a_name_the_container_does_not_hold_is_refused():
    topo = decoding("vlm", "language_model")
    topo["components"] = {"model.visual": {}, "model.language_model": {}}
    with pytest.raises(ContractRefusal, match="'language_model' is no component of this container"):
        decode_lm_component(topo)


@pytest.mark.parametrize("kind", DECODING_FLOWS)
def test_every_decoding_flow_names_its_decoder(kind):
    assert decode_lm_component(decoding(kind, "model.decoder", components=["model.encoder"])) == "model.decoder"


def test_a_flow_that_decodes_nothing_has_no_decoder():
    assert decode_lm_component({"flow": {"type": "iterative_process"}, "components": {"transformer": {}}}) is None
