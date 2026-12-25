"""The FLUX-family text position ids follow the WIDTH the container declares, never a
convention guessed for every model.

The vendor's conventions, read from its own source: with three axes (t, h, w) - FLUX.1,
Flex.1-alpha, Open-Sora 2.0 (Flux-initialised) - every text token's ids are zeros
(diffusers `pipeline_flux.py`, `encode_prompt`: ``text_ids = torch.zeros(prompt_embeds.shape[1], 3)``);
with a fourth axis the last channel is the text sequence coordinate L (diffusers
`pipeline_flux2_klein.py`, `_prepare_text_ids`: ``cartesian_prod(t, h, w, arange(L))``).

Measured 2026-10-12 on Flex.1-alpha (nbx/campaigns/2026_10_12_mq25_gate/judge/oracle/verdicts.txt):
both CFG engines wrote L into the third channel of its 3-axis ids, so every text token carried an
image-grid rotary (sin table l2 165.9 against the vendor's 131.2) and, on the vendor's own draw at
512x384 with the vendor's guidance, the native engine rendered red petals where the vendor renders
the apple; the weights, the embedders and the image ids all matched the vendor's.

What this test does if the code is wrong: the three-axis cell reads the text ids back and fails
on any non-zero element (seen red on both engines before the fix, 2026-10-12); the four-axis cell
fails if the sequence coordinate is no longer written into the last channel.

Run: python -m pytest tests/unit/cfg/test_flux_text_ids_follow_the_declared_width.py
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest


class _Resolver:
    def __init__(self, values):
        self.values = dict(values)

    def get(self, name, default=None):
        return self.values.get(name, default)

    def set(self, name, val):
        self.values[name] = val


def _ctx(tmp_path, layout, shape):
    comp = tmp_path / "components" / "transformer"
    comp.mkdir(parents=True)
    (comp / "profile.json").write_text(json.dumps({"config": {"latent_packing": {
        "packed": True, "patch_size": 2, "packed_rank": 3, "pos_id_layout": layout}}}))
    topo = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": ["transformer"]}},
        "components": {"transformer": {
            "interface": {"inputs": ["hidden_states", "guidance", "encoder_hidden_states", "txt_ids", "img_ids"]},
            "shapes": {"txt_ids": shape}}},
        "connections": [{"from": "text_encoder.last_hidden_state", "to": "transformer.encoder_hidden_states"}],
    }
    seq = shape[-2]
    pkg = SimpleNamespace(topology=topo, cache_path=tmp_path, manifest={"model_name": "synth"})
    states = SimpleNamespace(shape=(1, seq, 8))
    return SimpleNamespace(pkg=pkg, variable_resolver=_Resolver({"text_encoder.last_hidden_state": states}))


def _as_numpy(v):
    if hasattr(v, "numpy"):
        return np.asarray(v.numpy())
    return np.asarray(v)


def _engine(engine):
    if engine == "triton":
        from neurobrix.triton.guidance_conditioning import size_text_position_ids
    else:
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.runtime.resolution.guidance_conditioning import size_text_position_ids
    return size_text_position_ids


@pytest.mark.parametrize("engine", ["triton", "core"])
@pytest.mark.parametrize("shape", [[512, 3], [1, 31, 3]])
def test_three_axis_text_ids_are_zeros(engine, shape, tmp_path):
    ctx = _ctx(tmp_path, "txt_ids_3ch_zero", shape)
    _engine(engine)(ctx)
    ids = _as_numpy(ctx.variable_resolver.values["global.txt_ids"])
    assert list(ids.shape) == shape
    assert int(np.abs(ids).max()) == 0, "a three-axis text id carries a position"


@pytest.mark.parametrize("engine", ["triton", "core"])
@pytest.mark.parametrize("shape", [[512, 4], [1, 31, 4]])
def test_four_axis_text_ids_carry_the_sequence_coordinate_last(engine, shape, tmp_path):
    ctx = _ctx(tmp_path, "txt_ids_4ch_sequence", shape)
    _engine(engine)(ctx)
    ids = _as_numpy(ctx.variable_resolver.values["global.txt_ids"]).reshape(-1, 4)
    n = ids.shape[0]
    assert np.array_equal(ids[:, -1], np.arange(n)), "the fourth axis is the text sequence coordinate"
    assert int(np.abs(ids[:, :3]).max()) == 0, "t, h, w of a text token are zero"
