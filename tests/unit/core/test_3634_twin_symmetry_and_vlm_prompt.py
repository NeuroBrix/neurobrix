"""Unit tests for disk_stream_plan semantic filtering twin symmetry and shared VLM prompt helper."""

import json
from types import SimpleNamespace
import pytest

from neurobrix.core.flow.shared_steps import prepare_patch_pos_vlm_prompt_ids
from tests.unit.tokenizer_facts import facts as _facts
from neurobrix.pytorch.prism import disk_stream_plan as pt_dsp
from neurobrix.triton.prism import disk_stream_plan as tr_dsp


def test_streamable_non_block_sizes_matches_between_pytorch_and_triton(tmp_path):
    (tmp_path / "topology.json").write_text(json.dumps({"flow": {"vlm": {"head_component": "lm_head"}}}), encoding="utf-8")
    comp_dir = tmp_path / "components" / "lm"
    comp_dir.mkdir(parents=True)
    (comp_dir / "weights_index.json").write_text(json.dumps({
        "tensors": {
            "embed_tokens.weight": {"semantic": {"block_type": "emb"}, "shape": [262144, 2560]},
            "norm.weight": {"semantic": {"block_type": "norm"}, "shape": [2560]},
        }
    }), encoding="utf-8")
    head_dir = tmp_path / "components" / "lm_head"
    head_dir.mkdir(parents=True)
    (head_dir / "weights_index.json").write_text(json.dumps({
        "tensors": {
            "weight": {"semantic": {}, "shape": [262144, 2560]},
        }
    }), encoding="utf-8")
    ctr = SimpleNamespace(cache_path=str(tmp_path))
    sizes = {
        "lm": {"embed_tokens.weight": 1000, "norm.weight": 40, "layers.0.weight": 500},
        "lm_head": {"weight": 1200},
    }
    is_blk = lambda k: k.startswith("layers.")
    pt_res = pt_dsp._streamable_non_block_sizes(ctr, ["lm", "lm_head"], sizes, is_blk)
    tr_res = tr_dsp._streamable_non_block_sizes(ctr, ["lm", "lm_head"], sizes, is_blk)
    assert pt_res == tr_res
    streamable, pinned = tr_res
    assert streamable == {"lm": {"embed_tokens.weight": 1000}, "lm_head": {"weight": 1200}}
    assert pinned == 40


def test_prepare_patch_pos_vlm_prompt_ids_expands_and_validates_contiguous_span(tmp_path):
    tok_dir = tmp_path / "modules" / "tokenizer"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({
        "image_token": "<IMG>",
        "boi_token": "<BOI>",
        "eoi_token": "<EOI>",
    }), encoding="utf-8")

    class _FakeTok:
        facts = _facts(pad_token_id=0)
        seen = []

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
            self.seen.append(messages[0]["content"])
            return [1, 2, 99, 99, 99, 3, 4]

    ctx = SimpleNamespace(
        modules={"tokenizer": _FakeTok()},
        pkg=SimpleNamespace(cache_path=str(tmp_path)),
        variable_resolver=SimpleNamespace(get=lambda *a, **kw: None),
    )
    ids, pad_id, lo, hi = prepare_patch_pos_vlm_prompt_ids(
        ctx, "Describe", has_image=True, image_token_id=99, n_soft=3,
    )
    assert ids == [1, 2, 99, 99, 99, 3, 4]
    assert pad_id == 0
    assert (lo, hi) == (2, 5)
    assert _FakeTok.seen[0] == "<BOI><IMG><IMG><IMG><EOI>Describe"

    # Non-contiguous or wrong count fails closed with ZERO FALLBACK
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: expected contiguous run"):
        prepare_patch_pos_vlm_prompt_ids(
            ctx, "Describe", has_image=True, image_token_id=99, n_soft=4,
        )
