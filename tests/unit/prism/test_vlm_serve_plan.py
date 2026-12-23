"""VLM and autoregressive_text served planning (CPU-only, twin PyTorch + Triton).

Covers:
1. `autoregressive_text` containers carrying unused vision components (Devstral-Small-2-24B, Qwen3.8-27B):
   `unloaded_by_request` skips components outside `{lm_component, head_component, codec.decoder}` in both
   single-run and served mode, while keeping `codec.decoder` (Orpheus SNAC) loaded.
2. A served model that answers about images has no request image yet: a tower whose graph names `height` and `width`
   is priced at the largest picture its container's preparation makes (`modules/processor/preprocessor_config.json`,
   contract 2.5); a preparation whose size is the image's own, or a graph of another flow, leaves them unbound and
   `MissingRuntimeValue` names them; a missing file is refused by name.
3. Real `Devstral-Small-2-24B-Instruct-2512` container metadata CPU-only `solve_served` on both PyTorch
   (`mode="compiled"`) and Triton (`mode="triton"`), skipped cleanly if container is absent.
"""
from __future__ import annotations

import json
import os
import pathlib
from unittest.mock import patch

import pytest

from neurobrix.core.flow.base import unloaded_by_request
from neurobrix.core.runtime_values import MissingRuntimeValue
from tests.unit.decoder_facts import decoding
from tests.unit.vlm_container import front_end


def _vision_dag(comp: str = "model.vision_tower") -> dict:
    return {
        "component_name": comp,
        "tensors": {
            "input::pixel_values": {
                "shape": [1, 3, 168, 532],
                "symbolic_shape": {"dims": [{"type": "symbol", "id": "s0", "trace": 1}, 3,
                                            {"type": "symbol", "id": "s1", "trace": 168},
                                            {"type": "symbol", "id": "s2", "trace": 532}]},
                "dtype": "bfloat16",
            }
        },
        "ops": {},
        "execution_order": [],
        "input_tensor_ids": ["input::pixel_values"],
        "output_tensor_ids": [],
        "symbolic_context": {
            "symbols": {
                "s0": {"name": "batch", "trace_value": 1, "source": "input::pixel_values::dim_0"},
                "s1": {"name": "height", "trace_value": 168, "source": "input::pixel_values::dim_2"},
                "s2": {"name": "width", "trace_value": 532, "source": "input::pixel_values::dim_3"},
            },
            "expressions": {},
        },
    }


def _vlm_topology() -> dict:
    order = ["model.vision_tower", "model.multi_modal_projector", "model.language_model", "lm_head"]
    topology = decoding("vlm", "model.language_model", head="lm_head", components=order[:2], order=order,
                        vlm={"vision_component": order[0], "vision_projection_component": order[1]})
    topology["connections"] = [{"from": "global.pixel_values", "to": "model.vision_tower.pixel_values"}]
    return topology


def test_autoregressive_text_unloads_unused_vision_components_and_keeps_codec():
    topo = {
        "flow": {
            "type": "autoregressive_generation",
            "order": [
                "model.language_model",
                "model.multi_modal_projector",
                "model.vision_tower",
                "lm_head",
            ],
            "generation": {
                "type": "autoregressive_text",
                "lm_component": "model.language_model",
                "head_component": "lm_head",
            },
        }
    }
    for served in (False, True):
        assert unloaded_by_request(topo, "text", served=served) == {
            "model.multi_modal_projector",
            "model.vision_tower",
        }

    # Orpheus's codec.decoder stays loaded: the stage that carries `audio_codes` names it
    orpheus_topo = {
        "flow": {
            "type": "autoregressive_generation",
            "order": ["model", "lm_head", "codec.decoder"],
            "generation": {
                "type": "autoregressive_text",
                "lm_component": "model",
                "head_component": "lm_head",
            },
            "audio": {"stages": [{"component": "codec.decoder", "audio_codes": {}}]},
        }
    }
    for served in (False, True):
        assert unloaded_by_request(orpheus_topo, "text", served=served) == set()


def _bound(branch, root):
    """{symbol: value} of the vision tower of a served plan, which has no request image yet."""
    profiler = __import__(f"neurobrix.{branch}.prism.profiler", fromlist=["ActivationProfiler", "InputConfig"])
    bindings = __import__(f"neurobrix.{branch}.prism.flow_bindings", fromlist=["FlowBindings"])
    dag, topo = _vision_dag(), _vlm_topology()
    graph = root / "components" / "model.vision_tower" / "graph.json"
    graph.parent.mkdir(parents=True, exist_ok=True)
    graph.write_text(json.dumps({"tensors": {"input::pixel_values": {
        **dag["tensors"]["input::pixel_values"], "input_name": "pixel_values", "is_input": True}}}))
    ic = profiler.InputConfig(batch_size=1, height=None, width=None, flow=bindings.FlowBindings(topo, root, "served"))
    return profiler.ActivationProfiler(dag).build_symbol_map(ic, placement_floor=True)


@pytest.mark.parametrize("branch", ("pytorch", "triton"))
@pytest.mark.parametrize(("creator", "settings", "side"), (
    ("janus", {}, 384), ("janus", {"image_size": 448}, 448),
    ("devstral", {}, 1540), ("devstral", {"size": {"longest_edge": 1000}}, 1008)))
def test_a_served_plan_prices_the_largest_picture_the_container_makes(branch, creator, settings, side, tmp_path):
    front_end(tmp_path, creator, **settings)
    bound = _bound(branch, tmp_path)
    assert (bound["s1"], bound["s2"]) == (side, side)


@pytest.mark.parametrize("branch", ("pytorch", "triton"))
def test_a_served_vlm_without_its_preprocessor_is_refused_by_name(branch, tmp_path):
    from neurobrix.core.config.container_contract import ContractRefusal
    with pytest.raises(ContractRefusal, match="preprocessor_config.json does not exist"):
        _bound(branch, tmp_path)


@pytest.mark.parametrize("branch", ("pytorch", "triton"))
@pytest.mark.parametrize("creator", ("glm", "gemma", "minicpm"))
def test_a_preparation_whose_size_is_the_image_s_own_gives_no_size(branch, creator, tmp_path):
    front_end(tmp_path, creator)
    with pytest.raises(MissingRuntimeValue, match="height"):
        _bound(branch, tmp_path)


@pytest.mark.parametrize("branch", ("pytorch", "triton"))
def test_non_vlm_spatial_graph_without_height_still_refuses(branch, tmp_path):
    profiler_mod = __import__(f"neurobrix.{branch}.prism.profiler", fromlist=["ActivationProfiler", "InputConfig"])
    fb_mod = __import__(f"neurobrix.{branch}.prism.flow_bindings", fromlist=["FlowBindings"])

    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}},
            "components": {"transformer": {}}, "connections": []}
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {"latent_packing": None}}))
    dag = _vision_dag("transformer")
    fb = fb_mod.FlowBindings(topo, tmp_path, "diff-test")
    ic = profiler_mod.InputConfig(batch_size=1, height=None, width=None, flow=fb)

    with pytest.raises(MissingRuntimeValue, match="height"):
        profiler_mod.ActivationProfiler(dag).build_symbol_map(ic, placement_floor=True)


_DEVSTRAL_ENV = os.environ.get("NBX_TEST_DEVSTRAL_CONTAINER", "")
DEVSTRAL_CONTAINER = pathlib.Path(_DEVSTRAL_ENV) if _DEVSTRAL_ENV else None


@pytest.mark.skipif(DEVSTRAL_CONTAINER is None or not DEVSTRAL_CONTAINER.exists(), reason="NBX_TEST_DEVSTRAL_CONTAINER not set or container absent")
@pytest.mark.parametrize(("branch", "mode"), (("pytorch", "compiled"), ("triton", "triton")))
def test_real_devstral_container_solve_served_cpu_only(branch, mode):
    from neurobrix.cli.commands.run import planned_size
    from neurobrix.core.runtime.resolution.container_size import vae_scale_factor
    from neurobrix.nbx import NBXContainer
    from neurobrix.serving.engine import _temporal_axis

    container = NBXContainer.load(str(DEVSTRAL_CONTAINER))
    manifest = container.get_manifest() or {}
    defaults = json.loads((DEVSTRAL_CONTAINER / "runtime" / "defaults.json").read_text())
    topo = json.loads((DEVSTRAL_CONTAINER / "topology.json").read_text())
    h, w = planned_size(None, defaults, DEVSTRAL_CONTAINER)
    vs = vae_scale_factor(DEVSTRAL_CONTAINER)
    nf, tc = _temporal_axis(defaults, DEVSTRAL_CONTAINER)

    prism = __import__(f"neurobrix.{branch}.prism", fromlist=["InputConfig"])
    fb_mod = __import__(f"neurobrix.{branch}.prism.flow_bindings", fromlist=["FlowBindings"])
    rc_mod = __import__(f"neurobrix.{branch}.prism.request_config", fromlist=["served_plan_fields"])
    sp_mod = __import__(f"neurobrix.{branch}.prism.served_prefill", fromlist=["solve_served"])
    ld_mod = __import__(f"neurobrix.{branch}.prism.loader", fromlist=["load_profile"])
    mb_mod = __import__(f"neurobrix.{branch}.prism.memory_budget", fromlist=["DeviceReading"])

    hw = ld_mod.load_profile("a100-80g")
    hw.cpu = ld_mod.load_profile("c4140-4xv100-16GB-nvlink").cpu
    for d in hw.devices:
        if not getattr(d, "runtime_context_mb", None):
            d.runtime_context_mb = 512
        if not getattr(d, "runtime_total_mb", None):
            d.runtime_total_mb = int(d.memory_mb)
    ic = prism.InputConfig(
        **rc_mod.served_plan_fields(defaults, topo, DEVSTRAL_CONTAINER),
        height=h, width=w, vae_scale=vs, num_frames=nf, temporal_compression=tc,
        flow=fb_mod.FlowBindings(topo, DEVSTRAL_CONTAINER, manifest.get("model_name")),
        max_context=8192,
    )
    fake_reading = mb_mod.DeviceReading(
        kind="cuda", capacity_mb=81920.0, free_mb=81408.0,
        unified=False, display_active=False, held_by_others_mb=0.0,
        own_context_mb=0.0, measured=True, source="cpu_test",
    )
    with patch(f"neurobrix.{branch}.prism.solver.read_device_sharing", return_value=fake_reading), \
         patch(f"neurobrix.{branch}.prism.memory_budget.read_device_sharing", return_value=fake_reading):
        plan, _cfg = sp_mod.solve_served(container, hw, ic, mode=mode)

    assert plan.strategy is not None
    assert plan.kv_cache_plan is not None
    assert plan.kv_cache_plan.max_cache_len > 0
