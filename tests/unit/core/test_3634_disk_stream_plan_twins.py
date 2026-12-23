"""The two planners' disk_stream_plan tell the weights a stream may leave out alike."""

import json
from types import SimpleNamespace

from neurobrix.pytorch.prism import disk_stream_plan as pt_dsp
from neurobrix.triton.prism import disk_stream_plan as tr_dsp
from tests.unit.decoder_facts import decoding


def test_streamable_non_block_sizes_matches_between_pytorch_and_triton(tmp_path):
    (tmp_path / "topology.json").write_text(json.dumps(decoding("vlm", "lm", head="lm_head")), encoding="utf-8")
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
