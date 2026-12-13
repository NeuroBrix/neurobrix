"""`--kv-quant fp8` on the Triton branch is refused by name where the request is read, before any weight is loaded.

The Triton branch's paged KV pool stores `none`, `int8` and `int4_asymmetric`; it has no float8 storage. The library
refused `fp8` only when the cache was built, after the weights were loaded. `validate_kv_runtime_options` now takes the
request's execution mode and refuses what its branch cannot store at once, as `--quantize-weights` and `--speculative`
already do; the PyTorch branch still accepts `fp8`.

What this test does if the code is wrong:
1. the mode is not passed on (the check removed or the keyword ignored): `fp8` with `--triton` is accepted: red;
2. a mode the Triton pool does store is refused with it: red;
3. `fp8` on `--compiled` or with no mode named is refused: red;
4. the engine or the serving daemon does not pass the mode (built with Triton and fp8, it is accepted): red.
No device and no model.
Run: python -m pytest tests/unit/serving/test_a_kv_mode_the_branch_cannot_store_is_refused_before_a_weight_loads.py
"""
from types import SimpleNamespace

import pytest

from neurobrix.core.state.price import ALLOWED_TRITON_KV_QUANT_MODES, validate_kv_runtime_options


@pytest.mark.parametrize("mode", ["triton", "triton-sequential", "triton_sequential"])
def test_fp8_is_refused_on_every_triton_mode_by_name(mode):
    with pytest.raises(ValueError, match=r"ZERO FALLBACK: --kv-quant='fp8' is not supported on the Triton branch.*--compiled"):
        validate_kv_runtime_options(kv_quant="fp8", execution_mode=mode)


@pytest.mark.parametrize("quant", ALLOWED_TRITON_KV_QUANT_MODES)
def test_every_mode_the_triton_pool_stores_is_accepted(quant):
    assert validate_kv_runtime_options(kv_quant=quant, execution_mode="triton")["kv_quant"] == quant


@pytest.mark.parametrize("mode", ["compiled", "sequential", None])
def test_fp8_is_still_accepted_where_the_branch_stores_it(mode):
    assert validate_kv_runtime_options(kv_quant="FP8", execution_mode=mode)["kv_quant"] == "fp8"


def test_the_cli_door_reads_the_requested_mode():
    from neurobrix.cli.commands.serve import kv_runtime_kwargs_from
    triton = SimpleNamespace(kv_quant="fp8", triton=True)
    with pytest.raises(ValueError, match="not supported on the Triton branch"):
        kv_runtime_kwargs_from(triton)
    assert kv_runtime_kwargs_from(SimpleNamespace(kv_quant="fp8", compiled=True)) == {"kv_quant": "fp8"}


@pytest.mark.parametrize("door", ["engine", "daemon"])
def test_the_daemon_doors_refuse_fp8_on_triton_at_construction(door):
    """The engine and the serving daemon are built with a Triton mode and fp8: both refuse by name, nothing loaded."""
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.server import ServingDaemon
    build = InferenceEngine if door == "engine" else ServingDaemon
    extra = {} if door == "engine" else {"engine": SimpleNamespace()}      # an injected engine: only the daemon's own check runs
    with pytest.raises(ValueError, match=r"is not supported on the Triton branch"):
        build("fake-model", "fake-hw", mode="triton", kv_quant="fp8", **extra)
