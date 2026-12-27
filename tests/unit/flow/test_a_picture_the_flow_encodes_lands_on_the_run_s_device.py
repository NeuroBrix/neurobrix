"""The Triton flow puts a picture it encodes itself (a reference image, the start of a masked image) on the device of the
run. The context names that device by its text ("cuda:1", "fgp:cuda:2,cuda:3"), never by an object with an `index`."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.triton.flow import iterative_process as ip

DEVICES = pytest.mark.parametrize("text, ordinal", [("cuda:0", 0), ("cuda:1", 1), ("fgp:cuda:2,cuda:3", 2)])


class _Resolver:
    def __init__(self, **held):
        self.resolved = {k.replace("__", "."): v for k, v in held.items()}

    def set(self, name, value):
        self.resolved[name] = value


@pytest.fixture
def flow(monkeypatch):
    def from_numpy(arr, device=None, **_):
        assert type(device) is int, device
        return SimpleNamespace(arr=arr, device=SimpleNamespace(index=device))
    monkeypatch.setattr(ip, "Tensor", SimpleNamespace(from_numpy=from_numpy))
    handler = ip.TritonIterativeProcessHandler.__new__(ip.TritonIterativeProcessHandler)

    def build(text, **held):
        handler.ctx = SimpleNamespace(primary_device=text, variable_resolver=_Resolver(**held),
                                      pkg=SimpleNamespace(defaults={}, manifest={"model_name": "m"}))
        return handler
    return build


@DEVICES
def test_a_reference_picture_is_encoded_on_the_run_s_device(flow, monkeypatch, text, ordinal):
    handler = flow(text, global__image="clip", enc__output_0="clip latent")
    held = handler.ctx.variable_resolver.resolved
    seen = []

    def execute(comp):
        seen.append(held["global.image"])
        held[f"{comp}.output_0"] = "reference latent"
    handler._execute_component = execute

    def build_control(_ctx, _spec, encode_ref_fn):
        assert encode_ref_fn("enc", np.ones((1, 3, 1, 4, 4))) == "reference latent"
        return SimpleNamespace(device=SimpleNamespace(index=ordinal))
    monkeypatch.setattr(ip.vace_control_conditioning, "conditioning_spec", lambda *_: {})
    monkeypatch.setattr(ip.vace_control_conditioning, "build_control", build_control)
    monkeypatch.setattr(ip.vace_control_conditioning, "build_scale", lambda *_: "scale")
    monkeypatch.setattr("neurobrix.core.runtime.resolution.vace_spec.resolve_control_scale", lambda *_: 1.0)
    handler._bind_vace_control("loop")
    assert seen[0].device.index == ordinal and seen[0].arr.dtype == np.float32
    assert held["global.image"] == "clip" and held["enc.output_0"] == "clip latent"


@DEVICES
def test_the_start_of_a_masked_image_is_staged_on_the_run_s_device(flow, text, ordinal):
    from PIL import Image
    handler = flow(text)
    handler._stage_masked_start_encoder_image(Image.new("RGB", (8, 8)), (4, 4))
    staged = handler.ctx.variable_resolver.resolved["global.image"]
    assert staged.device.index == ordinal and staged.arr.shape == (1, 3, 4, 4)
