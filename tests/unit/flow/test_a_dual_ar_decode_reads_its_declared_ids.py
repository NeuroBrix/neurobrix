"""A dual-AR decode reads its control ids where the container declares them (contract 2.6 and 2.7.3, amendment 15).

Both flows read `<|semantic:0|>`, `<|im_end|>` and `<|interleave|>` by NAME from the tokenizer's special-token table:
a token name written in the engine. The ids are creator facts the container now carries (`topology.json
flow.dual_ar.semantic_begin_id`, `modality_id`; the turn end in `runtime/defaults.json stop_token_ids`), read by
one brick (`core/flow/audio_utils.dual_ar_ids`) for both branches and the census. Device-free.
"""
from pathlib import Path

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import audio_utils as AU

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
TOPO = {"flow": {"type": "dual_ar", "dual_ar": {"semantic_begin_id": 151658, "modality_id": 151654}}}
DEFAULTS = {"stop_token_ids": [151647]}


def test_the_ids_are_the_container_s():
    assert AU.dual_ar_ids(TOPO, DEFAULTS, "s1-mini") == (151658, 151654, (151647,))


@pytest.mark.parametrize("topology, defaults, key", [
    ({"flow": {"type": "dual_ar"}}, DEFAULTS, "dual_ar"),
    ({"flow": {"type": "dual_ar", "dual_ar": {"modality_id": 1}}}, DEFAULTS, "semantic_begin_id"),
    ({"flow": {"type": "dual_ar", "dual_ar": {"semantic_begin_id": 1}}}, DEFAULTS, "modality_id"),
    (TOPO, {}, "stop_token_ids"),
    (TOPO, {"stop_token_ids": []}, "stop_token_ids"),
    (TOPO, {"stop_token_ids": [True]}, "stop_token_ids"),
])
def test_a_missing_id_is_refused_by_name(topology, defaults, key):
    with pytest.raises(ContractRefusal, match=key):
        AU.dual_ar_ids(topology, defaults, "s1-mini")


def test_the_prompt_starts_with_the_declared_modality_id():
    class _Tok:
        def encode(self, text, add_special_tokens=False):
            return [7]
    ids = AU.dual_ar_prompt_ids([1, 5, 6], 1, 151654, _Tok(), defaults={"speaker_tag_template": "<|speaker:0|>"})
    assert ids == [151654, 7, 5, 6]


@pytest.mark.parametrize("path", ["pytorch/core/flow/dual_ar.py", "triton/flow/dual_ar.py", "core/flow/audio_utils.py"])
def test_no_flow_names_a_control_token(path):
    text = (SRC / path).read_text(encoding="utf-8")
    for name in ('"<|semantic:0|>"', '"<|im_end|>"', '"<|interleave|>"', "special_tokens.json"):
        assert name not in text, (path, name)


def test_every_stop_id_is_drawable_and_stops_on_the_triton_twin():
    from neurobrix.triton.flow.dual_ar import TritonDualAREngine as E
    logits = np.full(20, -5.0)
    logits[4] = 10.0          # the SECOND stop id, outside the semantic range: every listed id is drawable
    sampling = {"repetition_penalty": 1.0, "repetition_window": 4}
    tok = E._draw_slow_token(logits, 10, 14, (3, 4), 0.0, 1.0, sampling, [], np.random.default_rng(0))
    assert tok == 4


@pytest.mark.parametrize("token, ends", [(3, True), (4, True), (5, False), (10, False)])
def test_the_turn_ends_on_each_declared_stop_id(token, ends):
    assert AU.ends_turn(token, (3, 4)) is ends


@pytest.mark.parametrize("path", ["pytorch/core/flow/dual_ar.py", "triton/flow/dual_ar.py"])
def test_both_decodes_stop_through_the_one_predicate(path):
    text = (SRC / path).read_text(encoding="utf-8")
    assert "ends_turn(slow_token, stop_ids)" in text and "in stop_ids" not in text, path


def test_every_stop_id_is_drawable_on_the_pytorch_twin():
    torch = pytest.importorskip("torch", reason="the PyTorch branch's flow module imports torch")
    from neurobrix.pytorch.core.flow.dual_ar import DualAREngine as E
    logits = torch.full((1, 20), -5.0)
    logits[0, 4] = 10.0       # the SECOND stop id, outside the semantic range: every listed id is drawable
    sampling = {"repetition_penalty": 1.0, "repetition_window": 4}
    tok = E._draw_slow_token(logits, 10, 14, (3, 4), 0.0, 1.0, sampling, [], np.random.default_rng(0))
    assert tok == 4
