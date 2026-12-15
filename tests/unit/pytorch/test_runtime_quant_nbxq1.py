"""CPU unit tests for validate_weight_quant_option, NBXQ1 persistent cache, and int8 linear ops."""
from __future__ import annotations

import sys

from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F

from neurobrix.core.state.price import ALLOWED_WEIGHT_QUANT_MODES, validate_weight_quant_option
from neurobrix.pytorch.core.dtype.quant_cache import (
    container_quant_fingerprint,
    eligible_linear_weight_ids,
    load_native_or_quantized,
    load_quantized_tensor,
    quant_cache_dir,
    quantize_loaded_linear_weights,
    save_quantized_tensor,
)
from neurobrix.pytorch.core.dtype.runtime_quant import (
    quantize_tensor,
    quantized_addmm,
    quantized_linear,
    quantized_mm,
)


def test_validate_weight_quant_option_refuses_2bit_and_unknown():
    assert ALLOWED_WEIGHT_QUANT_MODES == ("none", "int8", "int4", "int4_hadamard")
    assert validate_weight_quant_option("INT8") == "int8"
    assert validate_weight_quant_option("int4_hadamard") == "int4_hadamard"
    for bad in ("2-bit", "2bit", "int2", "fp4", "unknown"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_weight_quant_option(bad)


def test_runtime_quant_int8_accuracy_and_nbxq1_roundtrip(tmp_path):
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.float16)
    qw = quantize_tensor(w, "int8")
    assert qw.nbytes_total() < w.numel() * w.element_size()

    path = tmp_path / "test.nbxq1"
    save_quantized_tensor(path, qw)
    loaded = load_quantized_tensor(path)

    x = torch.randn(4, 64, dtype=torch.float16)
    y_ref = F.linear(x, w)
    y_q = quantized_linear(x, loaded)
    assert float(F.cosine_similarity(y_ref.float().reshape(-1), y_q.float().reshape(-1), dim=0).item()) > 0.99

    qw_t = loaded.with_pretransposed(True)
    assert torch.allclose(quantized_mm(x, qw_t), y_q, atol=1e-2, rtol=1e-2)
    bias = torch.randn(32, dtype=torch.float16)
    assert torch.allclose(quantized_addmm(bias, x, qw_t), y_q + bias, atol=1e-2, rtol=1e-2)


def test_persistent_nbxq1_cache_hits_and_timing_logs(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    cdir = quant_cache_dir("tinyllama_test")
    assert str(cdir).startswith(str(tmp_path / "nbx_home" / "cache" / "quant"))

    loaded = {"param::w": torch.randn(16, 64, dtype=torch.float16)}
    res1 = quantize_loaded_linear_weights(loaded, {"param::w"}, "int8", device="cpu", fingerprint="tinyllama_test")
    assert res1["param::w"].nbytes_total() < loaded["param::w"].numel() * 2
    assert list(cdir.glob("*.nbxq1"))

    with caplog.at_level("INFO"):
        quantize_loaded_linear_weights(loaded, {"param::w"}, "int8", device="cpu", fingerprint="tinyllama_test")
    assert "cache_hits=1" in caplog.text and "quant_time_s=" in caplog.text and "load_s=" in caplog.text


def test_nbxq1_cache_refuses_shape_mismatch_and_host_held(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    loaded_a = {"param::w": torch.randn(16, 64, dtype=torch.float16)}
    quantize_loaded_linear_weights(loaded_a, {"param::w"}, "int8", device="cpu", fingerprint="fp_mismatch")

    loaded_b = {"param::w": torch.randn(32, 64, dtype=torch.float16)}
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        quantize_loaded_linear_weights(loaded_b, {"param::w"}, "int8", device="cpu", fingerprint="fp_mismatch")

    m1 = tmp_path / "m1"
    (m1 / "components" / "model").mkdir(parents=True)
    (m1 / "components" / "model" / "weights_index.json").write_text("{\"v\": 1}")
    fp1 = container_quant_fingerprint(str(m1), "model", torch.float16)
    (m1 / "components" / "model" / "weights_index.json").write_text("{\"v\": 2}")
    fp2 = container_quant_fingerprint(str(m1), "model", torch.float16)
    assert fp1 != fp2

    ex = SimpleNamespace(quantize_weights="int8", host_held=object(), _dag={}, device="cpu")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        load_native_or_quantized(
            ex, lambda _d: {}, lambda *_a: {}, str(m1), "model",
            None, None, weight_loader_cls=lambda _p: None, torch_dtype=torch.float16, only_keys=None,
        )


def test_dag_ops_and_nonempty_shard_map_quantize(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    dag = {
        "ops": {
            "t0": {"op_type": "aten.t", "input_tensor_ids": ["param::w_lin"], "output_tensor_ids": ["t0_out"]},
            "mm0": {"op_type": "aten.mm", "input_tensor_ids": ["x", "t0_out"]},
        }
    }
    assert "w_lin" in eligible_linear_weight_ids(dag)

    class _Loader:
        def __init__(self, _p):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            pass
        def load_component(self, _c, dev, _dt, only=None):
            assert dev == "cpu"
            return {"w_lin": torch.randn(16, 64, dtype=torch.float16)}

    (tmp_path / "m").mkdir(parents=True, exist_ok=True)
    (tmp_path / "m" / "manifest.json").write_text("{\"v\": 1}")
    ex = SimpleNamespace(quantize_weights="int8", host_held=None, _dag=dag, device="cpu")
    with caplog.at_level("INFO"):
        res = load_native_or_quantized(
            ex, lambda _d: {}, lambda *_a: {}, str(tmp_path / "m"), "model",
            {"w_lin": "cpu"}, None, weight_loader_cls=_Loader, torch_dtype=torch.float16, only_keys=None,
        )
    assert "quantized_tensors=1" in caplog.text
    assert res["w_lin"].nbytes_total() < 16 * 64 * 2


def test_container_fingerprint_refuses_missing_manifest(tmp_path):
    empty_dir = tmp_path / "empty_container"
    empty_dir.mkdir()
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        container_quant_fingerprint(str(empty_dir), "model", torch.float16)


def _make_extracted_container(root, component: str = "model", keys=("w_lin", "norm.weight")):
    import json
    comp_dir = root / "components" / component
    weights_dir = comp_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    shard = weights_dir / "shard_000.safetensors"
    shard.write_bytes(b"stub-safetensors")
    (root / "manifest.json").write_text(json.dumps({"format": "0.2", "model_name": root.name}), encoding="utf-8")
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"weight_map": {k: "shard_000.safetensors" for k in keys}}),
        encoding="utf-8",
    )
    return shard


def test_drop_original_weights_real_layout_and_100pct_nbxq1_reload(tmp_path, monkeypatch, caplog):
    """Run 1 unlinks components/<comp>/weights/shard_000.safetensors; Run 2 reloads 100% from NBXQ1."""
    import logging
    from types import SimpleNamespace
    from neurobrix.pytorch.core.dtype.quant_cache import load_native_or_quantized

    nbx_home = tmp_path / "nbx_home"
    monkeypatch.setenv("NEUROBRIX_HOME", str(nbx_home))
    container = tmp_path / "container"
    shard = _make_extracted_container(container)

    w_lin = torch.randn(32, 64, dtype=torch.float16)
    norm_w = torch.ones(64, dtype=torch.float16)
    calls = {"loader": 0, "read_fn": 0}

    class _StubLoader:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_component(self, component, device, torch_dtype, only=None):
            calls["loader"] += 1
            return {"w_lin": w_lin.clone(), "norm.weight": norm_w.clone()}

    executor = SimpleNamespace(
        quantize_weights="int8",
        drop_original_weights=True,
        host_held=None,
        device="cpu",
        _dag={"ops_metadata": {"0": {"op_type": "aten::linear", "input_tensor_ids": ["x", "param::w_lin"]}}},
    )

    with caplog.at_level(logging.INFO):
        out1 = load_native_or_quantized(
            executor,
            lambda dev: (calls.__setitem__("read_fn", calls["read_fn"] + 1) or {}),
            lambda *a: {},
            str(container),
            "model",
            None,
            None,
            weight_loader_cls=_StubLoader,
            torch_dtype=torch.float16,
            only_keys=None,
        )

    assert not shard.exists(), "shard_000.safetensors must be unlinked after complete NBXQ1 write"
    assert calls["loader"] == 1
    assert any("dropped 1 extracted shard(s)" in r.message for r in caplog.records)

    # Run 2: reload 100% from NBXQ1 without WeightLoader touching disk
    caplog.clear()
    executor2 = SimpleNamespace(
        quantize_weights="int8",
        drop_original_weights=False,
        host_held=None,
        device="cpu",
        _dag=executor._dag,
    )
    with caplog.at_level(logging.INFO):
        out2 = load_native_or_quantized(
            executor2,
            lambda dev: {},
            lambda *a: {},
            str(container),
            "model",
            None,
            None,
            weight_loader_cls=_StubLoader,
            torch_dtype=torch.float16,
            only_keys=None,
        )

    assert calls["loader"] == 1, "Run 2 must reload 100% from NBXQ1 without WeightLoader"
    assert torch.equal(out2["w_lin"].data, out1["w_lin"].data)
    assert torch.equal(out2["norm.weight"], norm_w)
    assert any("cache_hits=1" in r.message and "quant_time_s=0.000" in r.message for r in caplog.records)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fcntl.flock required")
def test_drop_original_weights_skips_when_component_locked(tmp_path, monkeypatch, caplog):
    """Concurrent reader holding shared flock on .weights.lock must prevent shard unlink."""
    import fcntl
    import logging
    from types import SimpleNamespace
    from neurobrix.pytorch.core.dtype.quant_cache import load_native_or_quantized

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    container = tmp_path / "container"
    shard = _make_extracted_container(container)
    lock_path = container / "components" / "model" / ".weights.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    class _StubLoader:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_component(self, component, device, torch_dtype, only=None):
            return {"w_lin": torch.randn(16, 32, dtype=torch.float16), "norm.weight": torch.ones(32, dtype=torch.float16)}

    executor = SimpleNamespace(
        quantize_weights="int8",
        drop_original_weights=True,
        host_held=None,
        device="cpu",
        _dag={"ops_metadata": {"0": {"op_type": "aten::linear", "input_tensor_ids": ["x", "param::w_lin"]}}},
    )

    with open(lock_path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            with caplog.at_level(logging.WARNING):
                load_native_or_quantized(
                    executor,
                    lambda dev: {},
                    lambda *a: {},
                    str(container),
                    "model",
                    None,
                    None,
                    weight_loader_cls=_StubLoader,
                    torch_dtype=torch.float16,
                    only_keys=None,
                )
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    assert shard.exists(), "Locked component shard must NOT be unlinked"
    assert any("component lock held by another process" in r.message for r in caplog.records)


def test_subsequent_none_dtype_triton_and_missing_lock_refusals(tmp_path, monkeypatch):
    """After shards are dropped: none, mismatched dtype, Triton loader, and missing fcntl all refuse by name."""
    from types import SimpleNamespace
    from neurobrix.core.state import quant_cache_layout as _layout
    from neurobrix.pytorch.core.dtype.quant_cache import load_native_or_quantized
    from neurobrix.pytorch.core.io.weight_loader import WeightLoader
    from neurobrix.triton.weight_loader import load_component_weights

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    container = tmp_path / "container"
    shard = _make_extracted_container(container)

    class _StubLoader:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_component(self, component, device, torch_dtype, only=None):
            return {"w_lin": torch.randn(16, 32, dtype=torch.float16), "norm.weight": torch.ones(32, dtype=torch.float16)}

    ex_drop = SimpleNamespace(
        quantize_weights="int8",
        drop_original_weights=True,
        host_held=None,
        device="cpu",
        _dag={"ops_metadata": {"0": {"op_type": "aten::linear", "input_tensor_ids": ["x", "param::w_lin"]}}},
    )
    load_native_or_quantized(
        ex_drop, lambda dev: {}, lambda *a: {}, str(container), "model", None, None,
        weight_loader_cls=_StubLoader, torch_dtype=torch.float16, only_keys=None,
    )
    assert not shard.exists()

    # 1. --quantize-weights none -> named ZERO FALLBACK refusal
    ex_none = SimpleNamespace(quantize_weights="none", drop_original_weights=False, host_held=None, device="cpu")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: original weight shards.*dropped"):
        load_native_or_quantized(
            ex_none, lambda dev: {"ok": True}, lambda *a: {}, str(container), "model", None, None,
            weight_loader_cls=_StubLoader, torch_dtype=torch.float16, only_keys=None,
        )

    # 2. Mismatched torch_dtype -> named refusal naming dtype
    ex_bf16 = SimpleNamespace(quantize_weights="int8", drop_original_weights=False, host_held=None, device="cpu")
    with pytest.raises(RuntimeError, match="dtype=bfloat16"):
        load_native_or_quantized(
            ex_bf16, lambda dev: {}, lambda *a: {}, str(container), "model", None, None,
            weight_loader_cls=_StubLoader, torch_dtype=torch.bfloat16, only_keys=None,
        )

    # 3. Triton loader on dropped home -> named ZERO FALLBACK refusal
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: original weight shards.*dropped"):
        load_component_weights(str(container), "model", 0)

    # 4. PyTorch WeightLoader.load_component on dropped home -> named ZERO FALLBACK refusal
    wl = WeightLoader(str(container))
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: original weight shards.*dropped"):
        wl.load_component("model", "cpu", torch.float16)

    # 5. Missing fcntl lock API -> named ZERO FALLBACK refusal (never silent no-op)
    monkeypatch.setattr(_layout, "_fcntl", None)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK:.*fcntl"):
        _layout.acquire_file_lock(None, exclusive=True, nonblocking=True)


def test_drop_original_weights_cli_and_serving_refusals():
    """--drop-original-weights without --quantize-weights or on Triton/sequential refuses by name."""
    from types import SimpleNamespace
    from neurobrix.cli.commands.serve import accel_runtime_kwargs_from
    from neurobrix.cli.commands.run import _attach_serving_kv_runtime
    from neurobrix.serving.engine import InferenceEngine

    with pytest.raises(ValueError, match="--drop-original-weights requires --quantize-weights"):
        accel_runtime_kwargs_from(SimpleNamespace(speculative="none", quantize_weights="none", drop_original_weights=True))

    kw = accel_runtime_kwargs_from(SimpleNamespace(speculative="none", quantize_weights="int8", drop_original_weights=True))
    assert kw == {"quantize_weights": "int8", "drop_original_weights": True}

    with pytest.raises(ValueError, match="--quantize-weights is not supported by mode .triton."):
        _attach_serving_kv_runtime(SimpleNamespace(), SimpleNamespace(quantize_weights="int8", drop_original_weights=True), "triton")

    with pytest.raises(ValueError, match="ZERO FALLBACK: --drop-original-weights is not supported"):
        _attach_serving_kv_runtime(SimpleNamespace(quantize_weights="none"), SimpleNamespace(quantize_weights="int8", drop_original_weights=True), "triton")

    with pytest.raises(ValueError, match="--quantize-weights is not supported by mode .sequential."):
        _attach_serving_kv_runtime(SimpleNamespace(quantize_weights="none", drop_original_weights=False), SimpleNamespace(quantize_weights="int8", drop_original_weights=True), "sequential")

    eng = object.__new__(InferenceEngine)
    eng.mode = "triton"
    eng._pkg = None
    eng._plan = None
    eng._kv_opts = {"kv_quant": "none", "chunked_prefill_tokens": 0}
    eng._speculative = "none"
    eng._quantize_weights = "int8"
    eng._drop_original_weights = True
    with pytest.raises(ValueError, match="--drop-original-weights"):
        eng._build_serving_executor(lambda *a, **k: SimpleNamespace(kv_quant="none", chunked_prefill_tokens=0))


def test_completeness_allows_dropped_shards_with_valid_nbxq1_cache(tmp_path, monkeypatch):
    """completeness.missing_files allows dropped shards when .shards_dropped.json + NBXQ1 index are valid."""
    import json
    from types import SimpleNamespace
    from neurobrix.nbx.completeness import IncompleteContainer, missing_files, refuse_incomplete
    from neurobrix.pytorch.core.dtype.quant_cache import load_native_or_quantized

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    container = tmp_path / "container"
    shard = _make_extracted_container(container)
    comp_dir = container / "components" / "model"
    (comp_dir / "graph.json").write_text("{}", encoding="utf-8")
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"shards": {"shard_000.safetensors": {}}, "weight_map": {"w_lin": "shard_000.safetensors", "norm.weight": "shard_000.safetensors"}}),
        encoding="utf-8",
    )
    manifest = {"components": {"model": {}}}

    class _StubLoader:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_component(self, component, device, torch_dtype, only=None):
            return {"w_lin": torch.randn(16, 32, dtype=torch.float16), "norm.weight": torch.ones(32, dtype=torch.float16)}

    ex_drop = SimpleNamespace(
        quantize_weights="int8",
        drop_original_weights=True,
        host_held=None,
        device="cpu",
        _dag={"ops_metadata": {"0": {"op_type": "aten::linear", "input_tensor_ids": ["x", "param::w_lin"]}}},
    )
    load_native_or_quantized(
        ex_drop, lambda dev: {}, lambda *a: {}, str(container), "model", None, None,
        weight_loader_cls=_StubLoader, torch_dtype=torch.float16, only_keys=None,
    )
    assert not shard.exists()

    # Valid .shards_dropped.json + NBXQ1 component_index.json -> completeness passes
    assert missing_files(container, manifest) == []
    refuse_incomplete(container, manifest)

    # If NBXQ1 component_index.json is removed -> completeness still refuses IncompleteContainer
    (comp_dir / ".shards_dropped.json").unlink()
    with pytest.raises(IncompleteContainer):
        refuse_incomplete(container, manifest)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fcntl.flock required")
def test_readers_hold_shared_component_lock_blocking_drop(tmp_path, monkeypatch):
    """Active WeightLoader.load_component and Triton load_component_weights hold shared lock blocking drop."""
    from neurobrix.core.state.quant_cache_layout import exclusive_component_lock_nonblocking
    from neurobrix.pytorch.core.io.weight_loader import WeightLoader
    from neurobrix.triton import weight_loader as twl

    container = tmp_path / "container"
    _make_extracted_container(container)
    observed = {}

    def _probe_locked(loader_name):
        with pytest.raises(BlockingIOError):
            with exclusive_component_lock_nonblocking(str(container), "model"):
                pass
        observed[loader_name] = True

    wl = WeightLoader(str(container))
    monkeypatch.setattr(wl, "_load_component_locked", lambda *a, **kw: (_probe_locked("pytorch") or {}))
    wl.load_component("model", "cpu", torch.float16)
    assert observed.get("pytorch") is True

    monkeypatch.setattr(twl, "read_weights_index", lambda *a, **kw: (_probe_locked("triton") or None))
    twl.load_component_weights(str(container), "model", 0)
    assert observed.get("triton") is True


def test_serving_foreground_command_and_sequential_refusal():
    """ServingDaemon._foreground_command forwards quantize/drop flags; sequential serving refuses drop."""
    from types import SimpleNamespace
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.server import ServingDaemon

    d = object.__new__(ServingDaemon)
    d._engine = SimpleNamespace(hardware_id=None, mode="compiled", max_context=None)
    d._idle_timeout = 300
    d._max_concurrent = 1
    d._keep_alive = None
    d._accept_slow = False
    d._ssd_stream_budget_mb = 0
    d._http = None
    d._kv_runtime_kw = {"quantize_weights": "int8", "drop_original_weights": True}
    d.served_name = lambda: "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    cmd = d._foreground_command()
    assert "--quantize-weights" in cmd and "int8" in cmd
    assert "--drop-original-weights" in cmd

    eng = object.__new__(InferenceEngine)
    eng.mode = "sequential"
    eng._pkg = None
    eng._plan = None
    eng._kv_opts = {"kv_quant": "none", "chunked_prefill_tokens": 0}
    eng._speculative = "none"
    eng._quantize_weights = "int8"
    eng._drop_original_weights = True
    with pytest.raises(ValueError, match="not supported in mode .sequential."):
        eng._build_serving_executor(lambda *a, **k: SimpleNamespace(speculative="none", quantize_weights="none"))


def test_serve_reuse_uses_real_get_status_output(monkeypatch):
    """_can_reuse_daemon compares speculative, quantize_weights, and drop_original_weights from real get_status()."""
    import neurobrix.serving.engine as _eng_mod
    from neurobrix.cli.commands.serve import _can_reuse_daemon
    from neurobrix.serving.engine import InferenceEngine

    eng = object.__new__(InferenceEngine)
    eng.model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    eng.hardware_id = "v100-16g"
    eng._family = "llm"
    eng._is_loaded = True
    eng._device = "cpu"
    eng._kv_opts = {}
    eng.mode = "compiled"
    eng.max_context = 2048
    eng._warm_serving = True
    eng._speculative = "none"
    eng._quantize_weights = "int8"
    eng._drop_original_weights = False
    eng._plan = None
    eng._session = None
    # __init__ always sets _executor (None until a model loads); get_status() reads its host tier since 626ed9aa9, so the
    # hand-built engine carries it too.
    eng._executor = None
    eng.one_name = lambda: eng.model_name
    eng.get_loaded_components = lambda: {}

    monkeypatch.setattr(_eng_mod, "daemon_identity", lambda: {})
    st = eng.get_status()

    assert st["quantize_weights"] == "int8"
    assert st["drop_original_weights"] is False
    assert _can_reuse_daemon(st, eng.model_name, "compiled", None, None, {"quantize_weights": "int8"}) is True
    assert _can_reuse_daemon(st, eng.model_name, "compiled", None, None, {"quantize_weights": "int8", "drop_original_weights": True}) is False
    assert _can_reuse_daemon(st, eng.model_name, "compiled", None, None, {}) is False


def test_triton_refusal_names_mode_not_dtype_when_dtypes_match(tmp_path):
    """refuse_if_shards_dropped normalizes DType.float16 vs torch.float16 and names mode=triton."""
    import json
    from neurobrix.core.state.quant_cache_layout import dropped_marker_path, refuse_if_shards_dropped

    container = tmp_path / "container"
    marker = dropped_marker_path(str(container), "model")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"component": "model", "mode": "int8", "torch_dtype": "torch.float16"}), encoding="utf-8")

    with pytest.raises(RuntimeError) as exc_info:
        refuse_if_shards_dropped(str(container), "model", requested_mode="triton", requested_dtype="DType.float16")
    msg = str(exc_info.value)
    assert "mode='triton'" in msg
    assert "dtype=" not in msg


def test_corrupt_and_missing_mode_dropped_marker_refuses_by_name(tmp_path):
    """Corrupt or mode-less .shards_dropped.json must refuse by name, never silently return None."""
    import json
    from neurobrix.core.state.quant_cache_layout import dropped_marker_path, read_dropped_marker

    container = tmp_path / "container"
    marker = dropped_marker_path(str(container), "model")
    marker.parent.mkdir(parents=True, exist_ok=True)

    marker.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: corrupt .shards_dropped.json"):
        read_dropped_marker(str(container), "model")

    marker.write_text(json.dumps({"component": "model"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: incomplete .shards_dropped.json"):
        read_dropped_marker(str(container), "model")


def test_check_then_lock_race_refuses_inside_shared_lock(tmp_path, monkeypatch):
    """A drop occurring right as shared_component_lock is entered must still trigger named refusal inside the lock."""
    import json
    from contextlib import contextmanager
    from neurobrix.core.state.quant_cache_layout import dropped_marker_path
    from neurobrix.pytorch.core.io import weight_loader as pwl_mod
    from neurobrix.triton import weight_loader as twl_mod
    from neurobrix.core.state import quant_cache_layout as _layout

    container = tmp_path / "container"
    _make_extracted_container(container)

    @contextmanager
    def _dropping_lock(nbx_path, component):
        m = dropped_marker_path(nbx_path, component)
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(json.dumps({"component": component, "mode": "int8", "torch_dtype": "torch.float16"}), encoding="utf-8")
        yield

    monkeypatch.setattr(_layout, "shared_component_lock", _dropping_lock)

    wl = pwl_mod.WeightLoader(str(container))
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: original weight shards.*dropped"):
        wl.load_component("model", "cpu", torch.float16)

    with pytest.raises(RuntimeError, match="ZERO FALLBACK: original weight shards.*dropped"):
        twl_mod.load_component_weights(str(container), "model", 0)


def test_atomic_write_succeeds_when_dir_open_refused(tmp_path, monkeypatch):
    """Non-POSIX hosts (Windows) refuse os.open on directories; _atomic_write_bytes must still succeed."""
    import os
    from neurobrix.pytorch.core.dtype.quant_cache import _atomic_write_bytes

    real_open = os.open

    def _no_dir_open(path, flags, *args, **kwargs):
        if os.path.isdir(path):
            raise PermissionError(13, "Windows refuses directory open", str(path))
        return real_open(path, flags, *args, **kwargs)

    import neurobrix.pytorch.core.dtype.quant_cache as _qc
    monkeypatch.setattr(_qc, "_posix_dir_fsync", lambda: False)
    monkeypatch.setattr(os, "open", _no_dir_open)
    target = tmp_path / "sample.nbxq1"
    payload = b"NBXQ1_COMPLETE_PAYLOAD"
    _atomic_write_bytes(target, payload)
    assert target.read_bytes() == payload


def test_daemon_swap_reason_reports_specific_mismatch():
    """_daemon_swap_reason names quantize_weights, hardware, max_context, and drop mismatches."""
    from neurobrix.cli.commands.serve import _daemon_swap_reason

    st = {"model": "m", "mode": "compiled", "hardware": "v100-16g", "max_context": 2048, "quantize_weights": "int8", "speculative": "none", "drop_original_weights": False}
    assert "quantize_weights int8 -> none" in _daemon_swap_reason(st, "m", "m", "compiled", None, None, {})
    assert "hardware v100-16g -> a100-80g" in _daemon_swap_reason(st, "m", "m", "compiled", "a100-80g", None, {"quantize_weights": "int8"})
    assert "max_context 2048 -> 4096" in _daemon_swap_reason(st, "m", "m", "compiled", None, 4096, {"quantize_weights": "int8"})
    assert "drop_original_weights changed" in _daemon_swap_reason(st, "m", "m", "compiled", None, None, {"quantize_weights": "int8", "drop_original_weights": True})
