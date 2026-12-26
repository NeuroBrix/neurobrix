"""A guidance-embedding denoiser's text position ids follow the run's text length, never the build-time stimulus (#3963).

Measured on Flex.1-alpha (stat_runs 6836): `topology.components.transformer.shapes.txt_ids` held the build-time
stimulus [511, 3] while the pre-loop text states were [1, 512, 4096]; the denoiser concatenates txt_ids and img_ids
then views them as [512 + 4096, 1], so the run failed at aten.view::4 (4607 elements for 4608). diffusers sizes them
on the states (`pipeline_flux.py`, `encode_prompt`: ``text_ids = torch.zeros(prompt_embeds.shape[1], 3)``).

What this test does if the code is wrong: the txt_ids read back with the build-time length (511) instead of the states'
(512) on either branch; a flow that no longer sizes them after its pre-loop fails the order check.

Run: python -m pytest tests/unit/test_guidance_conditioning_txt_ids_seq_len.py
"""
import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.resolution.guidance_conditioning_spec import text_position_ids, txt_ids_shape

_NO = object()
BUILD_LEN, RUN_LEN = 511, 512


class _Resolver:
    def __init__(self, values):
        self.values = dict(values)
        self.defaults = {"latent_height": 32, "latent_width": 32}

    def get(self, name, default=_NO):
        if name in self.values:
            return self.values[name]
        if default is _NO:
            raise KeyError(name)
        return default

    def set(self, name, val):
        self.values[name] = val


def _ctx(tmp_path, layout, txt_shape, states_shape=(1, RUN_LEN, 16), connect=True, guidance=True):
    comp = tmp_path / "components" / "transformer"
    comp.mkdir(parents=True, exist_ok=True)
    (comp / "profile.json").write_text(json.dumps({"config": {"latent_packing": {
        "packed": True, "patch_size": 2, "packed_rank": 3, "pos_id_layout": layout}}}))
    inputs = ["hidden_states", "encoder_hidden_states", "txt_ids", "img_ids"] + (["guidance"] if guidance else [])
    topo = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder_2"], "loop": {"components": ["transformer"]}},
        "components": {"transformer": {"interface": {"inputs": inputs},
                                       "shapes": {"txt_ids": txt_shape, "img_ids": [256, txt_shape[-1]]}}},
        "connections": ([{"from": "text_encoder_2.last_hidden_state", "to": "transformer.encoder_hidden_states"}]
                        if connect else []),
    }
    pkg = SimpleNamespace(topology=topo, cache_path=tmp_path, manifest={"model_name": "synth"})
    values = {"text_encoder_2.last_hidden_state": SimpleNamespace(shape=states_shape)} if states_shape else {}
    return SimpleNamespace(pkg=pkg, variable_resolver=_Resolver(values))


def _brick(branch):
    if branch == "triton":
        from neurobrix.triton import guidance_conditioning as mod
    else:
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.runtime.resolution import guidance_conditioning as mod
    return mod


def _np(v):
    return np.asarray(v.numpy()) if hasattr(v, "numpy") else np.asarray(v)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_rank2_three_axis_ids_take_the_states_length(branch, tmp_path):
    ctx = _ctx(tmp_path, "txt_ids_3ch_zero", [BUILD_LEN, 3])
    _brick(branch).size_text_position_ids(ctx)
    ids = _np(ctx.variable_resolver.values["global.txt_ids"])
    assert ids.shape == (RUN_LEN, 3)
    assert int(np.abs(ids).max()) == 0


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_rank3_four_axis_ids_take_the_states_length_and_batch(branch, tmp_path):
    ctx = _ctx(tmp_path, "txt_ids_4ch_sequence", [1, BUILD_LEN, 4], states_shape=(2, RUN_LEN, 16))
    _brick(branch).size_text_position_ids(ctx)
    ids = _np(ctx.variable_resolver.values["global.txt_ids"])
    assert ids.shape == (2, RUN_LEN, 4)
    for row in ids:
        assert np.array_equal(row[:, -1], np.arange(RUN_LEN))
        assert int(np.abs(row[:, :3]).max()) == 0


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_prepare_leaves_txt_ids_to_the_pre_loop(branch, tmp_path):
    ctx = _ctx(tmp_path, "txt_ids_3ch_zero", [BUILD_LEN, 3])
    assert _brick(branch).prepare_guidance_conditioning(ctx, 3.5) is True
    assert "global.txt_ids" not in ctx.variable_resolver.values
    assert _np(ctx.variable_resolver.values["global.img_ids"]).shape == (256, 3)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_denoiser_without_guidance_input_is_left_alone(branch, tmp_path):
    ctx = _ctx(tmp_path, "txt_ids_3ch_zero", [BUILD_LEN, 3], guidance=False)
    _brick(branch).size_text_position_ids(ctx)
    assert "global.txt_ids" not in ctx.variable_resolver.values


def test_no_connection_to_the_text_states_is_refused(tmp_path):
    ctx = _ctx(tmp_path, "txt_ids_3ch_zero", [BUILD_LEN, 3], connect=False)
    with pytest.raises(RuntimeError, match="transformer.encoder_hidden_states"):
        text_position_ids(ctx.pkg.topology, {"pos_id_layout": "txt_ids_3ch_zero"}, ctx.variable_resolver)


def test_unresolved_text_states_are_refused(tmp_path):
    ctx = _ctx(tmp_path, "txt_ids_3ch_zero", [BUILD_LEN, 3], states_shape=None)
    with pytest.raises(RuntimeError, match="text_encoder_2.last_hidden_state"):
        text_position_ids(ctx.pkg.topology, {"pos_id_layout": "txt_ids_3ch_zero"}, ctx.variable_resolver)


def test_shape_refuses_bad_ranks():
    p3 = {"pos_id_layout": "txt_ids_3ch_zero"}
    assert txt_ids_shape(2, (1, RUN_LEN, 8), p3) == (RUN_LEN, 3)
    with pytest.raises(RuntimeError, match="rank 2 or 3"):
        txt_ids_shape(4, (1, RUN_LEN, 8), p3)
    with pytest.raises(RuntimeError, match=r"\[B, L, H\]"):
        txt_ids_shape(2, (RUN_LEN, 8), p3)


def _flow_sizes_after_pre_loop(execute):
    src = inspect.getsource(execute)
    pre, size = src.find("self._execute_pre_loop("), src.find("size_text_position_ids(self.ctx)")
    return 0 <= pre < size


def test_triton_flow_sizes_txt_ids_after_its_pre_loop():
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler
    assert _flow_sizes_after_pre_loop(TritonIterativeProcessHandler.execute)


def test_pytorch_flow_sizes_txt_ids_after_its_pre_loop():
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler
    assert _flow_sizes_after_pre_loop(IterativeProcessHandler.execute)
