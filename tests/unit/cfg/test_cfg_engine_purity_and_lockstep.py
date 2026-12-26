"""Purity and lockstep tests for CFGEngine, TritonCFGEngine, and guidance_conditioning bricks (#3470)."""

import json
from types import SimpleNamespace
import numpy as np
import pytest

from neurobrix.core.cfg_steps import CFGMode
from neurobrix.core.runtime_values import MissingRuntimeValue


class _VarResolver:
    def __init__(self, values=None, defaults=None):
        self._values = dict(values or {})
        self.defaults = dict(defaults or {})
        self.resolved = {}

    def get(self, key, **default):
        if key not in self._values and not default:
            raise KeyError(key)
        return self._values.get(key, *default.values())

    def set(self, key, value):
        self._values[key] = value


def _denoiser_cache(tmp_path, guidance_mode):
    """A container cache whose denoiser `transformer` declares contract 2.2 `config.guidance_mode`."""
    comp = tmp_path / "components" / "transformer"
    comp.mkdir(parents=True)
    (comp / "profile.json").write_text(json.dumps({"config": {
        "guidance_mode": guidance_mode, "latent_packing": {"packed": True, "patch_size": 2, "packed_rank": 3, "pos_id_layout": "txt_ids_3ch_zero"} if guidance_mode == "embedded" else None, "cfg_formula": "uncond_plus_scale_diff"}}))
    return tmp_path


def _flux_ctx(guidance_scale, cache_path):
    topo = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": ["transformer"]}},
        "components": {
            "transformer": {
                "interface": {"inputs": ["hidden_states", "guidance", "txt_ids", "img_ids"]},
                "shapes": {
                    "hidden_states": [1, 64, 64],
                    "txt_ids": [1, 16, 3],
                    "img_ids": [1, 64, 3],
                },
            }
        },
        "connections": [],
    }
    pkg = SimpleNamespace(
        manifest={"family": "image", "model_name": "flux-synth"},
        topology=topo,
        defaults={},
        cache_path=cache_path,
    )
    vr = _VarResolver(
        values={"global.guidance_scale": guidance_scale},
        defaults={"latent_height": 16, "latent_width": 16},
    )
    return SimpleNamespace(pkg=pkg, variable_resolver=vr)


def _standard_cfg_ctx(cache_path, guidance_scale=7.5, defaults=None, connections=None):
    topo = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder", "image_encoder"], "loop": {"components": ["transformer"]}},
        "components": {"transformer": {"interface": {"inputs": ["hidden_states", "encoder_hidden_states"]}, "shapes": {}}},
        "connections": list(connections or []),
    }
    pkg = SimpleNamespace(
        manifest={"family": "image", "model_name": "sd-synth"},
        topology=topo,
        defaults=dict(defaults or {}),
        cache_path=cache_path,
    )
    vals = {} if guidance_scale is None else {"global.guidance_scale": guidance_scale}
    vr = _VarResolver(values=vals)
    return SimpleNamespace(pkg=pkg, variable_resolver=vr)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("guidance_scale", [3.5, 1.0, 0.5])
def test_guidance_conditioning_synthesizes_even_at_guidance_scale_le_1(branch, guidance_scale, tmp_path):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.cfg.engine import CFGEngine as Cls
        from neurobrix.pytorch.core.runtime.resolution.guidance_conditioning import prepare_guidance_conditioning
    else:
        from neurobrix.triton.cfg.engine import TritonCFGEngine as Cls
        from neurobrix.triton.guidance_conditioning import prepare_guidance_conditioning

    ctx = _flux_ctx(guidance_scale, _denoiser_cache(tmp_path, "embedded"))
    eng = Cls.from_topology(ctx, lambda *a: None, lambda *a: None)
    assert eng.mode == CFGMode.DISABLED
    assert prepare_guidance_conditioning(ctx, eng.guidance_scale) is True

    g = ctx.variable_resolver.get("global.guidance")
    g_arr = g.numpy() if hasattr(g, "numpy") else np.asarray(g)
    assert np.allclose(g_arr, np.array([guidance_scale], dtype=np.float32))
    img_ids = ctx.variable_resolver.get("global.img_ids")
    assert tuple(img_ids.shape) == (1, 64, 3)
    # txt_ids wait for the pre-loop: their length is the text states', never the build-time stimulus (#3963).
    with pytest.raises(KeyError):
        ctx.variable_resolver.get("global.txt_ids")


def test_cfg_engines_have_no_coordinate_grid_synthesis():
    import neurobrix.triton.cfg.engine as tr_cfg
    assert not hasattr(tr_cfg, "_synthesize_position_ids")
    assert not hasattr(tr_cfg, "txt_ids_carry_a_sequence_axis")

    torch = pytest.importorskip("torch")
    assert torch is not None
    import neurobrix.pytorch.core.cfg.engine as pt_cfg
    assert not hasattr(pt_cfg, "_synthesize_position_ids")
    assert not hasattr(pt_cfg, "txt_ids_carry_a_sequence_axis")


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_cfg_engine_lockstep_missing_guidance_and_sequential_env(branch, monkeypatch, tmp_path):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.cfg.engine import CFGEngine as Cls
    else:
        from neurobrix.triton.cfg.engine import TritonCFGEngine as Cls

    # Missing guidance_scale everywhere raises MissingRuntimeValue (no KeyError)
    cache = _denoiser_cache(tmp_path, "cfg")
    ctx_missing = _standard_cfg_ctx(cache, guidance_scale=None, defaults={})
    with pytest.raises(MissingRuntimeValue):
        Cls.from_topology(ctx_missing, lambda *a: None, lambda *a: None)

    # NBX_CFG_SEQUENTIAL=1 switches both branches to CFGMode.SEQUENTIAL
    monkeypatch.setenv("NBX_CFG_SEQUENTIAL", "1")
    ctx_seq = _standard_cfg_ctx(cache, guidance_scale=5.0)
    eng = Cls.from_topology(ctx_seq, lambda *a: None, lambda *a: None)
    assert eng.mode == CFGMode.SEQUENTIAL


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_cfg_engine_lockstep_encoder_hidden_states_key_passes(branch, tmp_path):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.cfg.engine import CFGEngine as Cls
    else:
        from neurobrix.triton.cfg.engine import TritonCFGEngine as Cls

    # Pass 1 skips image encoder_hidden_states_image and picks text encoder_hidden_states
    cache = _denoiser_cache(tmp_path, "cfg")
    ctx1 = _standard_cfg_ctx(
        cache,
        connections=[
            {"from": "image_encoder.last_hidden_state", "to": "transformer.encoder_hidden_states_image"},
            {"from": "text_encoder.last_hidden_state", "to": "transformer.encoder_hidden_states"},
        ]
    )
    e1 = Cls.from_topology(ctx1, lambda *a: None, lambda *a: None)
    assert e1._get_encoder_hidden_states_key() == "text_encoder.last_hidden_state"

    # Pass 2 resolves global.encoder_hidden_states -> transformer.encoder_hidden_states (I2V)
    ctx2 = _standard_cfg_ctx(
        cache,
        connections=[
            {"from": "image_encoder.last_hidden_state", "to": "transformer.encoder_hidden_states_image"},
            {"from": "global.encoder_hidden_states", "to": "transformer.encoder_hidden_states"},
        ]
    )
    e2 = Cls.from_topology(ctx2, lambda *a: None, lambda *a: None)
    assert e2._get_encoder_hidden_states_key() == "global.encoder_hidden_states"


def test_a_branch_is_its_whole_part_of_the_batch():
    """Two images in three guidance branches: a branch is its two rows, the third starting at row 4."""
    from neurobrix.triton.cfg.engine import _branch_part
    rows = SimpleNamespace(shape=(6, 4), narrow=lambda axis, start, length: (axis, start, length))
    assert [_branch_part(rows, branch, 3) for branch in range(3)] == [(0, 0, 2), (0, 2, 2), (0, 4, 2)]
