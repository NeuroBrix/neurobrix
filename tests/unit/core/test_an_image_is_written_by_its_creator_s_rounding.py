"""An image or a video frame is written from the decoded array by the container's output facts (contract 2.7,
amendments 11 and 12), and its integers are rounded as the model's creator rounds them.

The engine truncated every image and every frame (`astype(uint8)`), read `output_range` from a family file when the
container had none, and chose its pre-normalisation clamp from a table of VAE class names. The creators differ:
numpy's round (halves to even: SwinIR, Z-Image, diffusers' PIL path), 0.5 added then truncated (torchvision
`save_image`, Open-Sora), plain truncation (ai-forever, Allegro). Each oracle below is the creator's line, run with the
creator's library. Mutations (each seen red): truncation for every word, half_up as rint, the clamp range taken from
`output_range`, a missing key given a value.
"""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.output_processor import OutputProcessor

torch = pytest.importorskip("torch")

_FACTS = {"output_range": [-1.0, 1.0],
          "output_processing": {"clamp_before_normalize": False, "clamp_range": [-1.0, 1.0], "normalize": True,
                                "gamma_correction": 1.0, "rounding": "nearest_even"}}


def _proc(**over):
    op = {**_FACTS["output_processing"], **over.pop("output_processing", {})}
    return OutputProcessor.from_defaults({**_FACTS, **over, "output_processing": op}, "m runtime/defaults.json")


def _decoded(seed=0):
    g = np.random.default_rng(seed)
    x = g.uniform(-1.2, 1.2, size=(3, 17, 19)).astype(np.float32)
    # values whose * 255 is exactly a half, so the three roundings disagree there
    x[0, 0, :6] = (np.array([0.5, 1.5, 2.5, 100.5, 127.5, 254.5], dtype=np.float32) / np.float32(255)) * 2 - 1
    return x


def test_nearest_even_is_numpy_s_round_on_the_diffusers_path():
    x = _decoded()
    ref = ((np.clip(x / 2 + 0.5, 0, 1)) * 255).round().astype("uint8")       # diffusers image_processor.py L143
    p = _proc()
    assert np.array_equal(p.to_integers(p.process_array(x), 8), ref)


def test_half_up_is_torchvision_s_save_image():
    x = _decoded()
    t = torch.from_numpy(np.clip(x / 2 + 0.5, 0, 1).astype(np.float32))
    ref = t.mul(255).add_(0.5).clamp_(0, 255).to("cpu", torch.uint8).numpy()   # torchvision utils.py L148
    p = _proc(output_processing={"rounding": "half_up"})
    assert np.array_equal(p.to_integers(p.process_array(x), 8), ref)


def test_floor_is_a_conversion_without_rounding():
    x = _decoded()
    t = (torch.from_numpy(x) / 2.0 + 0.5).clamp(0, 1) * 255                    # Allegro pipeline_allegro.py L821
    ref = t.to(dtype=torch.uint8).numpy()
    p = _proc(output_processing={"rounding": "floor"})
    assert np.array_equal(p.to_integers(p.process_array(x), 8), ref)


def test_the_three_roundings_disagree_on_the_oracle_input():
    # the oracle cells above would pass for any rule if no value fell on a half: show they do
    x = _decoded()
    outs = {r: _proc(output_processing={"rounding": r}) for r in ("nearest_even", "half_up", "floor")}
    got = {r: p.to_integers(p.process_array(x), 8) for r, p in outs.items()}
    assert (got["nearest_even"] != got["half_up"]).any()
    assert (got["nearest_even"] != got["floor"]).any()
    assert (got["half_up"] != got["floor"]).any()


def test_the_clamp_before_the_normalisation_takes_its_own_range():
    x = np.array([-3.0, -0.5, 0.25, 3.0], dtype=np.float32)
    p = _proc(output_processing={"clamp_before_normalize": True, "clamp_range": [-0.5, 0.5]})
    assert p.process_array(x).tolist() == [0.25, 0.25, 0.625, 0.75]


def test_an_upscaler_range_is_written_without_normalisation_shift():
    x = np.array([-0.1, 0.0, 0.5, 1.2], dtype=np.float32)
    p = _proc(output_range=[0.0, 1.0])
    assert p.process_array(x).tolist() == [0.0, 0.0, 0.5, 1.0]


def test_sixteen_bits_round_by_the_same_rule():
    p = _proc(output_processing={"rounding": "half_up"})
    assert p.to_integers(np.array([0.5 / 65535, 1.0], dtype=np.float32), 16).tolist() == [1, 65535]


@pytest.mark.parametrize("key", ["output_range", "output_processing"])
def test_a_missing_top_fact_is_refused_by_name(key):
    d = dict(_FACTS)
    del d[key]
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        OutputProcessor.from_defaults(d, "m runtime/defaults.json")


@pytest.mark.parametrize("key", sorted(_FACTS["output_processing"]))
def test_a_missing_output_fact_is_refused_by_name(key):
    op = dict(_FACTS["output_processing"])
    del op[key]
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        OutputProcessor.from_defaults({**_FACTS, "output_processing": op}, "m runtime/defaults.json")


@pytest.mark.parametrize("over", [{"output_processing": {"rounding": "nearest"}},
                                  {"output_processing": {"rounding": "round"}},
                                  {"output_processing": {"gamma_correction": 0.0}},
                                  {"output_processing": {"clamp_range": [1.0, -1.0]}},
                                  {"output_range": [-1.0]}])
def test_a_fact_outside_its_contract_is_refused(over):
    with pytest.raises(ContractRefusal):
        _proc(**over)


def test_no_family_file_carries_a_model_output_range():
    from pathlib import Path
    import neurobrix
    fam = Path(neurobrix.__file__).parent / "config" / "families"
    for f in sorted(fam.glob("*.yml")):
        assert "output_range" not in f.read_text(encoding="utf-8"), f.name
