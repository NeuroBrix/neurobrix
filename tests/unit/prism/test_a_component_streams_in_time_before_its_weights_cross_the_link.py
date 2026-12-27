"""A component whose clip does not fit but whose exact time chunks do keeps its weights on the card, and a rung's cuts
are its own.

Wan2.1-VACE on a 16 GB card (2026-12-27): its encoder, priced at the demand an out-of-memory showed, was placed under
zero3 by the winning rung, whose window crosses the host link at every pass, though its chunks fit the card with the
weights; and that plan carried the chunks a losing rung had chosen for the same encoder: two placements at once."""
import importlib
from types import SimpleNamespace

import pytest

GIB = 1024 ** 3
STREAM = {"schedule": [1, 4, 4], "frames": 9}


@pytest.fixture(params=["pytorch", "triton"])
def branch(request):
    if request.param == "pytorch":
        pytest.importorskip("torch")
    return request.param


def _solver(branch):
    """A solver with no machine probed, holding one 16 GB card."""
    solver_of = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    structure = importlib.import_module(f"neurobrix.{branch}.prism.structure")
    from neurobrix.core.config.system import PRISM_DEFAULTS
    s = solver_of.PrismSolver.__new__(solver_of.PrismSolver)
    s.oom_reserve_mb = PRISM_DEFAULTS["oom_reserve_mb"]
    s._mode = "compiled" if branch == "pytorch" else "triton"
    s.overhead_factor, s._component_dtypes = 0.05, {"vae": "float16"}
    spec = structure.DeviceSpec(index=0, name="dev", memory_mb=16384, compute_capability="7.0", supports_dtypes=["float16"],
                                architecture="volta", brand=structure.DeviceBrand.NVIDIA)
    card = solver_of.DeviceState(device_string="cuda:0", capacity_mb=15000.0, spec=spec, recommended_mb=15000.0)
    return s, card, solver_of.ComponentMemory


def _place(branch, monkeypatch, tmp_path, weights, clip, chunk):
    """Where `vae` is placed: its clip's activations as observed at an out-of-memory, its chunks' as they are."""
    s, card, Memory = _solver(branch)
    monkeypatch.setattr(s, "_stream_declaration", lambda _c, name: {"symbol": "s1"} if name == "vae" else None, raising=False)
    monkeypatch.setattr(s, "_temporal_stream", lambda _c, _n, fits: dict(STREAM) if fits(chunk) else None, raising=False)
    container = SimpleNamespace(cache_path=tmp_path, _cache_path=tmp_path,
                                get_neural_components=lambda: [SimpleNamespace(name="vae")])
    profile = importlib.import_module(f"neurobrix.{branch}.prism.loader").load_profile("a100-80g")
    mem = Memory(component_name="vae", weight_bytes=int(weights), activation_bytes=int(clip), overhead_bytes=0)
    where, shards = s._place_component(container, "vae", mem, [card], {"vae": {"a.safetensors": 1}}, profile)
    return where, shards["a.safetensors"], s.__dict__.get("_component_stream", {})


def test_a_clip_over_the_card_streams_on_it(branch, monkeypatch, tmp_path):
    # zero3 would hold it too (8 GB of weights on the host, 9 GB of activations on the card): the stream is before it
    assert _place(branch, monkeypatch, tmp_path, weights=8 * GIB, clip=9 * GIB, chunk=GIB) == (
        "cuda:0", "cuda:0", {"vae": STREAM})


def test_a_clip_whose_chunks_do_not_fit_beside_its_weights_goes_to_zero3(branch, monkeypatch, tmp_path):
    assert _place(branch, monkeypatch, tmp_path, weights=30 * GIB, clip=4 * GIB, chunk=GIB) == ("zero3:cuda:0", "cpu", {})


def test_a_clip_that_fits_is_not_cut(branch, monkeypatch, tmp_path):
    assert _place(branch, monkeypatch, tmp_path, weights=GIB, clip=GIB, chunk=GIB) == ("cuda:0", "cuda:0", {})


@pytest.mark.parametrize("streaming_first", [True, False])
def test_a_losing_rung_s_cuts_stay_its_own(branch, monkeypatch, streaming_first):
    s, card, _Memory = _solver(branch)
    declared = {"decoder": {"schedule": [2, 2], "vendor": True}}
    s._component_stream = dict(declared)
    monkeypatch.setattr(s, "_score_strategy", lambda *_a: 1.0, raising=False)
    seen = {}

    def streams(*_a):
        seen["streams"] = dict(s._component_stream)
        s._component_stream["vae"] = dict(STREAM)
        s.__dict__.setdefault("_component_tiling", {})["decoder"] = {"tile": 32}
        return {"vae": ("cuda:0", {})}, [card]

    def zero3(*_a):
        seen["zero3"] = dict(s._component_stream)
        return {"vae": ("zero3:cuda:0", {})}, [card]
    rungs = [("layer_streaming", streams), ("lazy_sequential", zero3)]
    ranked = s._evaluate_all_strategies(rungs if streaming_first else rungs[::-1], [], {}, [card], {}, None, None)
    assert sorted(c[1] for c in ranked) == ["layer_streaming", "lazy_sequential"]
    assert seen == {"streams": declared, "zero3": declared}      # each starts from what the vendor declares, no other cut
    assert s._component_stream == declared and "_component_tiling" not in s.__dict__
    cuts = importlib.import_module(f"neurobrix.{branch}.prism.candidate_cuts")
    seen = {best[1]: (dict(s._component_stream), dict(s.__dict__.get("_component_tiling") or {}))
            for best in cuts.with_its_own(s.__dict__, ranked)}          # what the plan of each is built under
    assert seen == {"lazy_sequential": (declared, {}),
                    "layer_streaming": ({**declared, "vae": STREAM}, {"decoder": {"tile": 32}})}
