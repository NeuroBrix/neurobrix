"""A KV mode the Triton branch's pool cannot store is refused by name where the request is read, before any weight is loaded.

The Triton pool stores `none`, `int8`, `fp8` (float8 e4m3fn) and `int4_asymmetric` (nbxtensor's `VALID_KV_QUANT_MODES`).
The library refuses a mode it does not store only when the cache is built, after the weights were loaded.
`validate_kv_runtime_options` takes the request's execution mode and refuses what its branch cannot store at once, as
`--quantize-weights` and `--speculative` already do. `fp8` is stored, so it is accepted on every Triton mode; the refusal
path is proved with a pool that lacks a mode (the tuple narrowed), so it stays proved while the pool stores them all.

What this test does if the code is wrong:
1. the mode is not passed on (the check removed or the keyword ignored): a mode the pool lacks is accepted: red;
2. a mode the Triton pool does store is refused with it (`fp8` included): red;
3. a mode on `--compiled` or with no mode named is refused: red;
4. the engine or the serving daemon does not pass the mode (built with Triton and a missing mode, it is accepted): red;
5. the engine or the serving daemon refuses `fp8` built with a Triton mode, or does not keep it: red.
No device and no model.
Run: python -m pytest tests/unit/serving/test_a_kv_mode_the_branch_cannot_store_is_refused_before_a_weight_loads.py
"""
from types import SimpleNamespace

import pytest

from neurobrix.core.state import price
from neurobrix.core.state.price import ALLOWED_TRITON_KV_QUANT_MODES, validate_kv_runtime_options

MISSING = "int4_asymmetric"        # the mode the narrowed pool below does not store


@pytest.fixture
def pool_without_a_mode(monkeypatch):
    monkeypatch.setattr(price, "ALLOWED_TRITON_KV_QUANT_MODES", tuple(m for m in ALLOWED_TRITON_KV_QUANT_MODES if m != MISSING))


@pytest.mark.parametrize("mode", ["triton", "triton-sequential", "triton_sequential"])
def test_a_mode_the_pool_lacks_is_refused_on_every_triton_mode_by_name(pool_without_a_mode, mode):
    with pytest.raises(ValueError, match=rf"ZERO FALLBACK: --kv-quant='{MISSING}' is not supported on the Triton branch.*--compiled"):
        validate_kv_runtime_options(kv_quant=MISSING, execution_mode=mode)


@pytest.mark.parametrize("quant", ALLOWED_TRITON_KV_QUANT_MODES)
def test_every_mode_the_triton_pool_stores_is_accepted(quant):
    assert validate_kv_runtime_options(kv_quant=quant, execution_mode="triton")["kv_quant"] == quant


@pytest.mark.parametrize("mode", ["triton", "triton-sequential", "triton_sequential"])
def test_fp8_is_accepted_on_every_triton_mode(mode):
    assert "fp8" in ALLOWED_TRITON_KV_QUANT_MODES
    assert validate_kv_runtime_options(kv_quant="FP8", execution_mode=mode)["kv_quant"] == "fp8"


@pytest.mark.parametrize("mode", ["compiled", "sequential", None])
def test_a_mode_is_accepted_where_the_branch_stores_it(pool_without_a_mode, mode):
    assert validate_kv_runtime_options(kv_quant=MISSING.upper(), execution_mode=mode)["kv_quant"] == MISSING


def test_the_cli_door_reads_the_requested_mode(pool_without_a_mode):
    from neurobrix.cli.commands.serve import kv_runtime_kwargs_from
    triton = SimpleNamespace(kv_quant=MISSING, triton=True)
    with pytest.raises(ValueError, match="not supported on the Triton branch"):
        kv_runtime_kwargs_from(triton)
    assert kv_runtime_kwargs_from(SimpleNamespace(kv_quant=MISSING, compiled=True)) == {"kv_quant": MISSING}
    assert kv_runtime_kwargs_from(SimpleNamespace(kv_quant="fp8", triton=True)) == {"kv_quant": "fp8"}


@pytest.mark.parametrize("door", ["engine", "daemon"])
def test_the_daemon_doors_refuse_a_missing_mode_on_triton_at_construction(pool_without_a_mode, door):
    """The engine and the serving daemon are built with a Triton mode and a mode its pool lacks: both refuse by name, nothing loaded."""
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.server import ServingDaemon
    build = InferenceEngine if door == "engine" else ServingDaemon
    extra = {} if door == "engine" else {"engine": SimpleNamespace()}      # an injected engine: only the daemon's own check runs
    with pytest.raises(ValueError, match=r"is not supported on the Triton branch"):
        build("fake-model", "fake-hw", mode="triton", kv_quant=MISSING, **extra)


@pytest.mark.parametrize("door", ["engine", "daemon"])
def test_the_daemon_doors_accept_fp8_on_triton_at_construction_and_keep_it(door):
    """Built with a Triton mode and `fp8`, the engine and the serving daemon pass their construction check (no refusal by
    name) and hold the mode they will hand to the cache."""
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.server import ServingDaemon
    if door == "engine":
        built = InferenceEngine("fake-model", "fake-hw", mode="triton", kv_quant="fp8")
        assert built._kv_opts["kv_quant"] == "fp8"
    else:
        built = ServingDaemon("fake-model", "fake-hw", mode="triton", kv_quant="fp8", engine=SimpleNamespace())
        assert built._kv_runtime_kw["kv_quant"] == "fp8"
