"""Each component of the catalogue computes in the dtype its creator runs it in, as the card carries it out, in both
branches' planners; a dtype the engine does not follow is refused by name.

The upscalers and the vocoders their creators run in float32 were planned in float16 on a V100 once the container flag
that kept them wide was no longer read: nothing said so, and nothing here was red."""
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.dtype import creator as C

CATALOGUE = json.loads((Path(__file__).parent / "data" / "catalogue_creator_dtypes.json").read_text())["components"]
SIDES = pytest.mark.parametrize("side", ["pytorch", "triton"])
UPSCALERS = ("HAT-HAT-S_SRx4", "HAT-HAT-L_SRx4_ImageNet-pretrain", "SwinIR-001_classicalSR_DF2K_s64w8_SwinIR-M_x2",
             "SwinIR-001_classicalSR_DIV2K_s48w8_SwinIR-M_x4", "swinir-realworld-x4", "drct-x4")
V100, H100 = ("float32", "float16"), ("float32", "float16", "bfloat16")


def _planner(side, beyond=None):
    if side == "pytorch":
        from neurobrix.pytorch.prism.solver import PrismSolver
    else:
        from neurobrix.triton.prism.solver import PrismSolver
    solver = PrismSolver.__new__(PrismSolver)
    solver._component_beyond_float16 = lambda container, name: (beyond or {}).get(name)
    return solver


def _card(*dtypes):
    return SimpleNamespace(devices=["a card"] if dtypes else [], devices_support_dtype=lambda name: name in dtypes)


def _components(dtypes):
    return [SimpleNamespace(name=name, profile={"config": {"creator_dtype": d}}) for name, d in dtypes.items()]


def _planned(side, dtypes, card, beyond=None):
    return _planner(side, beyond)._resolve_component_dtypes(_components(dtypes), card, None)


@SIDES
@pytest.mark.parametrize("model", UPSCALERS)
def test_an_upscaler_its_creator_runs_in_float32_computes_in_float32_on_every_card(side, model):
    assert CATALOGUE[model] == {"model": "float32"}
    for card in (_card(*V100), _card(*H100), _card()):
        assert _planned(side, CATALOGUE[model], card) == {"model": "float32"}


@SIDES
def test_every_component_of_the_catalogue_follows_its_creator(side):
    seen = Counter()
    for model, dtypes in CATALOGUE.items():
        on_v100, on_h100 = _planned(side, dtypes, _card(*V100)), _planned(side, dtypes, _card(*H100))
        assert on_h100 == dtypes, model                                    # a card that computes all three
        assert on_v100 == {c: "float16" if d == "bfloat16" else d for c, d in dtypes.items()}, model
        assert set(_planned(side, dtypes, _card()).values()) == {"float32"}, model             # the host
        seen.update(dtypes.values())
    assert seen["float32"] == 41 and seen["float16"] and seen["bfloat16"]


@SIDES
def test_the_video_denoiser_its_creator_runs_in_bfloat16_is_carried_in_float16_only_where_its_weights_fit(side):
    dtypes = {"transformer": CATALOGUE["SANA-Video_2B_720p"]["transformer"]}
    assert dtypes == {"transformer": "bfloat16"}
    assert _planned(side, dtypes, _card(*V100)) == {"transformer": "float16"}
    beyond = {"transformer": "block.0.weight reaches 70000"}
    assert _planned(side, dtypes, _card(*V100), beyond) == {"transformer": "float32"}
    assert _planned(side, dtypes, _card(*H100), beyond) == {"transformer": "bfloat16"}


@SIDES
def test_one_component_s_weights_never_widen_its_neighbour(side):
    dtypes = {"text_encoder": "bfloat16", "transformer": "bfloat16", "vae": "float32"}
    assert _planned(side, dtypes, _card(*V100), {"text_encoder": "w reaches 1e6"}) == {
        "text_encoder": "float32", "transformer": "float16", "vae": "float32"}


@SIDES
@pytest.mark.parametrize("profile, named", [
    (None, "profile.json"), ({}, "config"), ({"config": {}}, "creator_dtype"),
    ({"config": {"creator_dtype": None}}, "creator_dtype"), ({"config": {"creator_dtype": "float64"}}, "float64"),
    ({"config": {"creator_dtype": "int8"}}, "int8"), ({"config": {"creator_dtype": "fp16"}}, "fp16")])
def test_a_creator_dtype_absent_or_not_followed_is_refused_naming_the_component(side, profile, named):
    comp = SimpleNamespace(name="the_vae", profile=profile)
    with pytest.raises(ContractRefusal, match=named) as refusal:
        _planner(side)._resolve_component_dtypes([comp], _card(*H100), None)
    assert "the_vae" in str(refusal.value)


@SIDES
def test_the_choice_that_is_not_the_creator_s_is_said_with_its_reason(side, caplog):
    with caplog.at_level("INFO"):
        _planned(side, {"lm": "bfloat16", "vae": "float32"}, _card(*V100))
    said = [r.getMessage() for r in caplog.records if "created in" in r.getMessage()]
    assert len(said) == 1 and "lm: created in bfloat16, computed in float16" in said[0]


def test_a_float16_creator_widens_and_never_takes_bfloat16():
    got = C.served_dtype("float16", "c", supports=lambda d: d in ("float32", "bfloat16"), weights_beyond_float16=lambda: None)
    assert got.dtype == "float32" and "float16" in got.reason


def test_the_weights_are_scanned_only_where_bfloat16_would_be_carried_in_float16():
    def never():
        raise AssertionError("the weights were scanned")
    for creator, card in (("float32", V100), ("float16", V100), ("bfloat16", H100), ("bfloat16", ("float32",))):
        C.served_dtype(creator, "c", supports=lambda d, card=card: d in card, weights_beyond_float16=never)


@SIDES
def test_a_float16_range_nobody_checked_is_said_and_never_taken_for_proven(side):
    """The plan of a container read from its facts alone: the weights are not on this machine."""
    dtypes, planner = {"seen": "bfloat16", "unseen": "bfloat16"}, _planner(side, {"unseen": C.NOT_CHECKED})
    assert planner._resolve_component_dtypes(_components(dtypes), _card(*V100), None) == {
        "seen": "float16", "unseen": "float16"}
    said = {name: choice.reason for name, choice in planner._dtype_choices.items()}
    assert "NOT checked" in said["unseen"] and said["seen"] == "no bfloat16 on this hardware; every weight fits float16"


@SIDES
def test_a_component_that_reads_the_weights_of_another_has_their_range(side, tmp_path, monkeypatch):
    """Ming's image denoiser stores no weight: every one is held by its twin, one tensor in one dtype."""
    from safetensors.numpy import save_file
    from neurobrix.core.dtype import calibration
    monkeypatch.setattr(calibration, "store_dir", lambda *of: tmp_path / "store")
    (tmp_path / "store").mkdir()
    ties = [{"param": "w", "source_component": "twin", "source_weight": "w"}]
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"tied": {"tied_weights": ties}, "twin": {}, "absent": {}}}))
    (tmp_path / "manifest.json").write_text(json.dumps({"model_name": "m"}))
    (tmp_path / "components" / "twin" / "weights").mkdir(parents=True)
    planner = _planner(side)
    del planner._component_beyond_float16
    container = SimpleNamespace(cache_path=str(tmp_path))
    for value, said in ((1.0, None), (1e6, "reaches 1e+06")):
        for old in (tmp_path / "store").iterdir():
            old.unlink()
        save_file({"w": np.full((4,), value, np.float32)}, tmp_path / "components" / "twin" / "weights" / "a.safetensors")
        for name in ("tied", "twin"):
            found = planner._component_beyond_float16(container, name)
            assert found is None if said is None else said in found
    assert planner._component_beyond_float16(container, "absent") == C.NOT_CHECKED


def test_a_card_that_does_not_state_float32_is_refused():
    with pytest.raises(RuntimeError, match="float32"):
        C.served_dtype("float16", "c", supports=lambda d: d == "float16", weights_beyond_float16=lambda: None)


def test_a_component_stored_in_two_dtypes_weighs_what_it_holds_once_loaded():
    index = {"tensors": {"a": {"shape": [10], "dtype": "bfloat16", "size_bytes": 20},
                         "b": {"shape": [5], "dtype": "torch.float32", "size_bytes": 20},
                         "n": {"shape": [5], "dtype": "int64", "size_bytes": 40}}}
    assert C.held_weight_factor(index, "float16", "c") == pytest.approx((20 + 10 + 40) / 80)
    assert C.held_weight_factor(index, "float32", "c") == pytest.approx((40 + 20 + 40) / 80)
    assert C.held_weight_factor({"tensors": {}}, "float16", "c") == 1.0
    with pytest.raises(ContractRefusal, match="dtype"):
        C.held_weight_factor({"tensors": {"a": {"shape": [1], "size_bytes": 2}}}, "float16", "c")


def test_a_plan_is_named_by_its_widest_component():
    assert C.plan_dtype({"lm": "float16", "vae": "float32"}) == "float32"
    assert C.plan_dtype({"lm": "bfloat16"}) == "bfloat16"
    with pytest.raises(RuntimeError, match="no component dtype"):
        C.plan_dtype({})
