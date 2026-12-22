"""Every draw of a seeded run is the creator's: torch's CPU generator for the seed, continued in order, in the dtype the
creator draws it in. The PyTorch branch's stream is that generator (`neurobrix.pytorch.run_stream`), the Triton
branch's the library's torch-free reproduction of it (`nbxtensor.random`), within 4 ulp.

The initial noise is a variable its container allocates (`runtime/variables.json`), whose rule carries its dtype in
exactly one of two places: `dtype`, or `dtype_source`, the pointer of the fact that holds it (a denoising loop's noise
is drawn in the `noise_dtype` of its scheduler's configuration).

What this file does if the code is wrong: a branch's initial noise is drawn on the device, in float32 then rounded, in
the engine's own dtype, or twice from the start of the stream; a rule that declares no dtype, or two, is served; a
pointer to a scheduler fact answers without the file or the key; a draw on an unarmed stream returns numbers.

The two generators take their numbers differently in float16 and bfloat16 than in float32, so a draw then rounded is
another draw, not the same one coarser: the shapes here hold more than 16 values and not a multiple of 16."""
import json

import numpy as np
import pytest
import torch

from neurobrix.core.config.container_contract import ContractRefusal
from tests.unit.run_draws import BRANCHES, Stream, armed_executor, resolver, unarmed  # noqa: F401
from tests.unit.host_tensor import HostTensor

SHAPE = (1, 4, 3, 5)
DTYPES = ["float32", "float16", "bfloat16"]

pytestmark = pytest.mark.usefixtures("unarmed")


@pytest.fixture(autouse=True)
def _host_tensors(monkeypatch):
    from neurobrix.triton import run_stream
    monkeypatch.setattr(run_stream, "Tensor", HostTensor)


def _rule(init="randn", **dtype):
    return {"type": "tensor", "role": "state_tensor", "resolver": {
        "method": "allocate", "init": init, **dtype,
        "shape_source": {f"axis_{i}": f"runtime.n{i}" for i in range(len(SHAPE))}}}


SIZES = {f"n{i}": n for i, n in enumerate(SHAPE)}


def _drawn(branch, *rules, seed=42, container=None):
    names = [f"global.v{i}" for i in range(len(rules))]
    executor, _ = armed_executor(branch, {"global.seed": seed}, SIZES, dict(zip(names, rules)), container)
    return [executor.variable_resolver.get(name) for name in names]


def _numbers(tensor):
    return tensor.array if isinstance(tensor, HostTensor) else tensor.float().numpy()


def _is_vendors(branch, tensor, want):
    assert str(tensor.dtype).replace("torch.", "") == str(want.dtype).replace("torch.", "")
    if branch == "pytorch":
        assert torch.equal(tensor, want)
    elif want.dtype == torch.float32:
        np.testing.assert_array_max_ulp(_numbers(tensor), want.numpy(), maxulp=4)
    else:                                                    # 4 ulp of the float32 normal under a coarser rounding
        near = np.isclose(_numbers(tensor), want.float().numpy(), rtol=2.0 ** -7, atol=1e-6)
        assert near.all() and (_numbers(tensor) == want.float().numpy()).mean() > 0.9


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_the_initial_noise_is_the_vendor_s_draw_in_its_dtype_and_the_next_one_follows(branch, dtype):
    first, second = _drawn(branch, _rule(dtype=dtype), _rule(dtype="float32"))
    vendor = torch.Generator().manual_seed(42)
    _is_vendors(branch, first, torch.randn(SHAPE, generator=vendor, dtype=getattr(torch, dtype)))
    _is_vendors(branch, second, torch.randn(SHAPE, generator=vendor))


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_uniform_variable_is_the_stream_s_next_draw(branch):
    first, second = _drawn(branch, _rule("uniform", dtype="float32"), _rule(dtype="float32"))
    vendor = torch.Generator().manual_seed(42)
    np.testing.assert_array_equal(_numbers(first), torch.rand(SHAPE, generator=vendor).numpy())
    _is_vendors(branch, second, torch.randn(SHAPE, generator=vendor))


def _container(tmp_path, facts):
    (tmp_path / "modules" / "scheduler").mkdir(parents=True)
    (tmp_path / "modules" / "scheduler" / "scheduler_config.json").write_text(json.dumps(facts))
    return tmp_path


POINTER = "module.scheduler.config.noise_dtype"


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_loop_s_noise_is_drawn_in_the_dtype_its_scheduler_declares(branch, tmp_path):
    container = _container(tmp_path, {"noise_dtype": "bfloat16", "latents_dtype": "float32"})
    noise, = _drawn(branch, _rule(dtype_source=POINTER), container=container)
    _is_vendors(branch, noise, torch.randn(SHAPE, generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16))


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("declared, named", [
    ({}, "neither of 'dtype' and 'dtype_source'"),
    ({"dtype": "float32", "dtype_source": POINTER}, "dtype and dtype_source of"),
    ({"dtype": None}, "'dtype'")])
def test_a_rule_that_does_not_declare_one_dtype_is_refused(branch, declared, named, tmp_path):
    with pytest.raises(ContractRefusal, match=named):
        _drawn(branch, _rule(**declared), container=_container(tmp_path, {"noise_dtype": "float32"}))


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_defaults_dtype_is_no_dtype_of_a_variable(branch):
    r = resolver(branch, {"global.v": _rule()}, {**SIZES, "dtype": "float32"})
    with pytest.raises(ContractRefusal, match="global.v"):
        r.get("global.v")


@pytest.mark.parametrize("pointer, facts, named", [
    (POINTER, {"latents_dtype": "float32"}, "noise_dtype"),
    (POINTER, None, "no container"),
    ("module.scheduler.noise_dtype", {"noise_dtype": "float32"}, "is not 'module.scheduler.config.<key>'"),
    ("module.tokenizer.config.noise_dtype", {"noise_dtype": "float32"}, "is not 'module.scheduler.config.<key>'")])
def test_a_scheduler_pointer_without_its_fact_is_refused(pointer, facts, named, tmp_path):
    container = None if facts is None else _container(tmp_path, facts)
    with pytest.raises(ContractRefusal, match=named):
        resolver("pytorch", {}, {}, container).resolve_pointer(pointer)


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("init", ["randn", "uniform"])
def test_a_draw_on_an_unarmed_stream_is_refused(branch, init):
    r = resolver(branch, {"global.v": _rule(init, dtype="float32")}, SIZES)
    assert not Stream(branch).active()
    with pytest.raises(RuntimeError, match="no seed"):
        r.get("global.v")
