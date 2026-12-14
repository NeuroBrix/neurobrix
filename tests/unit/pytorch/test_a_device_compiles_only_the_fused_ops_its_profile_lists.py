"""The PyTorch branch runs a fused op through Inductor (`torch.compile`) only where the device's vendor file lists it
in `precision.compiled_inductor_fusions` - each listed op measured there bit-equal to its eager chain and faster, the
branch being the referee the Triton kernels are held to (`pytorch/kernels/ops/fusion_store_torch.inductor_fusions`).

Injections, each RED:
  * every fused op compiled whatever the profile says -> test_an_unlisted_op_runs_its_eager_chain;
  * a profile without the key read as "none"          -> test_a_profile_without_the_key_is_refused_by_name;
  * an unknown name accepted                          -> test_a_profile_naming_no_fused_op_is_refused;
  * GeGLU's two approximations under one name         -> test_geglu_s_two_approximations_are_listed_apart.
"""
from __future__ import annotations

import pytest
import torch

import neurobrix.core.config.loader as loader
from neurobrix.pytorch.kernels.ops import fusion_store_torch as fs


def test_the_m4_pro_lists_the_two_ops_measured_bit_equal_and_faster():
    assert fs.inductor_fusions(("apple", "apple_m4_pro")) == {"swiglu", "geglu"}


@pytest.mark.parametrize("hardware", [None, ("cpu", "arm64"), ("nvidia", "volta")])
def test_no_profile_the_host_or_an_unmeasured_device_compiles_nothing(hardware):
    assert fs.inductor_fusions(hardware) == frozenset()


def test_a_profile_without_the_key_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(loader, "get_vendor_config", lambda *a, **k: {"precision": {"supports_fp16": True}})
    with pytest.raises(RuntimeError, match="declares no precision.compiled_inductor_fusions"):
        fs.inductor_fusions(("nvidia", "volta"))


def test_a_profile_naming_no_fused_op_is_refused(monkeypatch):
    monkeypatch.setattr(loader, "get_vendor_config",
                        lambda *a, **k: {"precision": {"compiled_inductor_fusions": ["swiglu", "softmax"]}})
    with pytest.raises(RuntimeError, match=r"names \['softmax'\], not fused ops"):
        fs.inductor_fusions(("nvidia", "volta"))


def test_a_listed_op_is_compiled_once_and_shared():
    a = fs.resolve_fused_op("custom::swiglu", {}, frozenset({"swiglu"}))
    b = fs.resolve_fused_op("swiglu", {}, frozenset({"swiglu"}))
    assert a is b is fs._COMPILED["swiglu"] and a is not fs.fused_swiglu


def test_an_unlisted_op_runs_its_eager_chain():
    assert fs.resolve_fused_op("custom::swiglu", {}, frozenset()) is fs.fused_swiglu
    assert fs.resolve_fused_op("custom::adaln_modulate", {}, frozenset({"swiglu"})) is fs.fused_adaln_modulate


def test_geglu_s_two_approximations_are_listed_apart():
    erf = fs.resolve_fused_op("custom::geglu", {"approximate": "none"}, frozenset({"geglu"}))
    tanh = fs.resolve_fused_op("custom::geglu", {"approximate": "tanh"}, frozenset({"geglu"}))
    assert erf is fs._COMPILED["geglu"] and tanh is fs.INDUCTOR_FUSABLE["geglu_tanh"]
    with pytest.raises(ValueError, match="Unsupported GeGLU approximation"):
        fs.resolve_fused_op("custom::geglu", {"approximate": "fast"}, frozenset())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="the M4 Pro's listing is proved on its own device")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_the_ops_the_m4_pro_lists_are_bit_equal_compiled_on_mps(dtype):
    """What the profile claims, re-proved: each listed op compiled gives its eager chain's bits, at three extents of
    one dynamic graph."""
    for name in sorted(fs.inductor_fusions(("apple", "apple_m4_pro"))):
        compiled = fs.resolve_fused_op(name, {}, frozenset({name}))
        for rows in (3, 64, 257):
            g = torch.randn(rows, 512, device="mps", dtype=dtype)
            u = torch.randn_like(g)
            assert torch.equal(compiled(g, u), fs.INDUCTOR_FUSABLE[name](g, u)), (name, dtype, rows)
