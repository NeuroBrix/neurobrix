"""CPU unit tests for --quantize-weights / --drop-original-weights on the PyTorch branch around its runtime quantizer
(pytorch/core/runtime/runtime_quant.load_weights_entry): the dropped-shard markers, locks, completeness and the
serving and CLI refusals."""
from __future__ import annotations

import sys

import pytest
import torch

from neurobrix.core.state.price import ALLOWED_WEIGHT_QUANT_MODES, validate_weight_quant_option
from neurobrix.pytorch.core.runtime.runtime_quant import load_weights_entry

_DAG = {"ops": {"0": {"op_type": "aten::linear", "input_tensor_ids": ["x", "param::w_lin"]}}}


def test_validate_weight_quant_option_refuses_2bit_and_unknown():
    assert ALLOWED_WEIGHT_QUANT_MODES == ("none", "int8", "int4", "int4_hadamard")
    for mode in ("none", "int8", "int4", "int4_hadamard"):
        assert validate_weight_quant_option(mode) == mode
    for bad in ("2-bit", "int2", "fp4"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_weight_quant_option(bad)


def _make_extracted_container(root, component: str = "model", keys=("w_lin", "norm.weight")):
    import json
    comp_dir = root / "components" / component
    weights_dir = comp_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    shard = weights_dir / "shard_000.safetensors"
    shard.write_bytes(b"stub-safetensors")
    (root / "manifest.json").write_text(json.dumps({"format": "0.2", "model_name": root.name}), encoding="utf-8")
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"tensors": {k: {"shard": "shard_000.safetensors"} for k in keys}}),
        encoding="utf-8",
    )
    return shard


def _loader(weights, calls=None):
    """A `load_fn` (the PyTorch loader's `load_component_weights` call) over `weights`, counting its reads."""
    def load(_nbx_path, _component, _device, _dtype, shard_map=None, only=None, krsc=None):
        if calls is not None:
            calls.append((shard_map, set(only) if only is not None else None))
        return {k: v.clone() for k, v in weights.items() if only is None or k in only}
    return load


def _load(container, mode, load_fn, *, dtype=torch.float16, drop=False):
    return load_weights_entry(
        mode, None, _DAG, "container", lambda _ids, _p, _c: {"w_lin"}, str(container), "model", "cpu", dtype,
        None, None, None, None, lambda *_a: {}, load_fn, lambda _held, q: q,
        drop_original_weights=drop)


def test_drop_original_weights_real_layout_and_100pct_nbxq1_reload(tmp_path, monkeypatch, caplog):
    """Run 1 unlinks components/<comp>/weights/shard_000.safetensors; Run 2 reloads 100% from NBXQ1."""
    import logging

    (tmp_path / "nbx_home").mkdir(exist_ok=True)
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    container = tmp_path / "container"
    shard = _make_extracted_container(container)
    norm_w = torch.ones(64, dtype=torch.float16)
    calls = []
    load_fn = _loader({"w_lin": torch.randn(32, 64, dtype=torch.float16), "norm.weight": norm_w}, calls)

    with caplog.at_level(logging.INFO):
        out1 = _load(container, "int8", load_fn, drop=True)
    assert not shard.exists(), "shard_000.safetensors must be unlinked after complete NBXQ1 write"
    assert len(calls) == 2                                    # the dense weights, then the linear one on the host
    assert any("dropped 1 extracted shard(s)" in r.message for r in caplog.records)

    # Run 2: reload 100% from NBXQ1 without the loader touching disk
    caplog.clear()
    with caplog.at_level(logging.INFO):
        out2 = _load(container, "int8", load_fn)
    assert len(calls) == 2, "Run 2 must reload 100% from NBXQ1 without the loader"
    assert torch.equal(out2["w_lin"].data, out1["w_lin"].data)
    assert torch.equal(out2["norm.weight"], norm_w)
    assert any("cache_hits=1" in r.message and "dropped_shards=True" in r.message for r in caplog.records)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fcntl.flock required")
def test_drop_original_weights_skips_when_component_locked(tmp_path, monkeypatch, caplog):
    """Concurrent reader holding shared flock on .weights.lock must prevent shard unlink."""
    import fcntl
    import logging

    (tmp_path / "nbx_home").mkdir(exist_ok=True)
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    container = tmp_path / "container"
    shard = _make_extracted_container(container)
    lock_path = container / "components" / "model" / ".weights.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    load_fn = _loader({"w_lin": torch.randn(16, 32, dtype=torch.float16), "norm.weight": torch.ones(32, dtype=torch.float16)})

    with open(lock_path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            with caplog.at_level(logging.WARNING):
                _load(container, "int8", load_fn, drop=True)
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    assert shard.exists(), "Locked component shard must NOT be unlinked"
    assert any("component lock held by another process" in r.message for r in caplog.records)


def test_subsequent_none_dtype_triton_and_missing_lock_refusals(tmp_path, monkeypatch):
    """After shards are dropped: none, mismatched dtype, Triton loader, and missing fcntl all refuse by name."""
    from neurobrix.core.state import quant_cache_layout as _layout
    from neurobrix.pytorch.core.io.weight_loader import WeightLoader
    from neurobrix.triton.weight_loader import load_component_weights

    (tmp_path / "nbx_home").mkdir(exist_ok=True)
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    container = tmp_path / "container"
    shard = _make_extracted_container(container)
    load_fn = _loader({"w_lin": torch.randn(16, 32, dtype=torch.float16), "norm.weight": torch.ones(32, dtype=torch.float16)})
    _load(container, "int8", load_fn, drop=True)
    assert not shard.exists()

    # 1. --quantize-weights none -> named ZERO FALLBACK refusal
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: original weight shards.*dropped"):
        _load(container, "none", load_fn)

    # 2. Mismatched compute dtype -> named refusal naming dtype
    with pytest.raises(RuntimeError, match="dtype=bfloat16"):
        _load(container, "int8", load_fn, dtype=torch.bfloat16)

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
    from neurobrix.nbx.completeness import IncompleteContainer, missing_files, refuse_incomplete

    (tmp_path / "nbx_home").mkdir(exist_ok=True)
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    container = tmp_path / "container"
    shard = _make_extracted_container(container)
    comp_dir = container / "components" / "model"
    (comp_dir / "graph.json").write_text("{}", encoding="utf-8")
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"shards": {"shard_000.safetensors": {}},
                    "tensors": {k: {"shard": "shard_000.safetensors"} for k in ("w_lin", "norm.weight")}}),
        encoding="utf-8",
    )
    manifest = {"components": {"model": {}}}
    load_fn = _loader({"w_lin": torch.randn(16, 32, dtype=torch.float16), "norm.weight": torch.ones(32, dtype=torch.float16)})
    _load(container, "int8", load_fn, drop=True)
    assert not shard.exists()

    # Valid .shards_dropped.json + NBXQ1 manifest and index -> completeness passes
    assert missing_files(container, manifest) == []
    refuse_incomplete(container, manifest)

    # Without the marker -> completeness refuses IncompleteContainer
    (comp_dir / ".shards_dropped.json").unlink()
    with pytest.raises(IncompleteContainer):
        refuse_incomplete(container, manifest)


def test_a_cache_record_of_another_shape_is_skipped_for_the_other_branch_cache(tmp_path, monkeypatch):
    """A branch's cache whose manifest is not a JSON object is not that cache: the other branch's valid cache under the
    marker's fingerprint still makes the dropped component complete (an AttributeError escaped before)."""
    import json
    import shutil
    from neurobrix.core.state.quant_cache_layout import quant_cache_root, read_dropped_marker
    from neurobrix.nbx.completeness import missing_files

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    container = tmp_path / "container"
    _make_extracted_container(container)
    comp_dir = container / "components" / "model"
    (comp_dir / "graph.json").write_text("{}", encoding="utf-8")
    (comp_dir / "weights_index.json").write_text(
        json.dumps({"tensors": {k: {"shard": "shard_000.safetensors"} for k in ("w_lin", "norm.weight")}}),
        encoding="utf-8")
    _load(container, "int8", _loader({"w_lin": torch.randn(16, 32, dtype=torch.float16),
                                      "norm.weight": torch.ones(32, dtype=torch.float16)}), drop=True)
    fp = read_dropped_marker(str(container), "model")["fingerprint"]
    quant_cache_root("triton").mkdir(parents=True)
    shutil.move(str(quant_cache_root("pytorch") / fp), str(quant_cache_root("triton") / fp))
    odd = quant_cache_root("pytorch") / fp
    odd.mkdir()
    (odd / "manifest.json").write_text("[]", encoding="utf-8")
    (odd / "weights_index.json").write_text("{}", encoding="utf-8")
    assert missing_files(container, {"components": {"model": {}}}) == []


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
    d._engine = SimpleNamespace(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0", hardware_id=None, mode="compiled", max_context=None)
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


def test_daemon_swap_reason_reports_specific_mismatch():
    """_daemon_swap_reason names quantize_weights, hardware, max_context, and drop mismatches."""
    from neurobrix.cli.commands.serve import _daemon_swap_reason

    st = {"model": "m", "mode": "compiled", "hardware": "v100-16g", "max_context": 2048, "quantize_weights": "int8", "speculative": "none", "drop_original_weights": False}
    assert "quantize_weights int8 -> none" in _daemon_swap_reason(st, "m", "m", "compiled", None, None, {})
    assert "hardware v100-16g -> a100-80g" in _daemon_swap_reason(st, "m", "m", "compiled", "a100-80g", None, {"quantize_weights": "int8"})
    assert "max_context 2048 -> 4096" in _daemon_swap_reason(st, "m", "m", "compiled", None, 4096, {"quantize_weights": "int8"})
    assert "drop_original_weights changed" in _daemon_swap_reason(st, "m", "m", "compiled", None, None, {"quantize_weights": "int8", "drop_original_weights": True})
