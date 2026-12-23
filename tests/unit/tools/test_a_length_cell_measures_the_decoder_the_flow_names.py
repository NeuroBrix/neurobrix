"""`tools/head_dim_length_cell.py` reads the decoder a container's flow names, and says which one it could not measure:
one whose profile declares no head dimension and vocabulary, though another component's does."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import head_dim_length_cell as cell  # noqa: E402
from tests.unit.decoder_facts import decoding  # noqa: E402

FACTS = {"num_heads": 4, "hidden_size": 32, "vocab_size": 90, "num_layers": 2}


def _container(root, **profiles):
    for name, facts in profiles.items():
        (root / "components" / name).mkdir(parents=True)
        (root / "components" / name / "profile.json").write_text(json.dumps({"config": facts}))
    (root / "topology.json").write_text(json.dumps(decoding("vlm", "lm", head="lm_head", components=("vision",), vlm={})))
    return root


def test_the_decoder_is_the_one_the_flow_names(tmp_path):
    found = cell.decoder_of(_container(tmp_path, lm=FACTS, vision={**FACTS, "num_heads": 2}))
    assert (found["lm_component"], found["head_component"], found["head_dim"]) == ("lm", "lm_head", 8)


def test_a_decoder_whose_profile_declares_no_head_dimension_is_named(tmp_path):
    assert cell.decoder_of(_container(tmp_path, lm={}, vision=FACTS)) == {
        "skip": "its decoder 'lm' declares no head dimension and vocabulary in its profile (declared by vision)"}
