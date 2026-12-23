"""CPU unit tests for PyTorch runtime weight quantization (pytorch/core/runtime/runtime_quant.py), the cells of
tests/unit/triton/test_triton_runtime_quant.py translated to torch, cell for cell."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from neurobrix.core.state.price import validate_weight_quant_option  # noqa: E402
from neurobrix.pytorch.core.dtype.weight_quant import QuantizedWeight  # noqa: E402
from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor  # noqa: E402
from neurobrix.pytorch.core.runtime.runtime_quant import resolve_quantized_linear_op  # noqa: E402
from neurobrix.serving.engine import InferenceEngine  # noqa: E402


def _normal(shape, std, seed, dtype=torch.float16):
    return (torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * std).to(dtype)


def test_pytorch_allows_int8_int4_int4_hadamard_and_refuses_2bit():
    for mode in ("none", "int8", "int4", "int4_hadamard"):
        assert validate_weight_quant_option(mode) == mode
    for bad in ("2-bit", "int2", "fp4"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_weight_quant_option(bad)


def test_pytorch_executor_accepts_speculative_and_quantize_weights():
    eng = InferenceEngine.__new__(InferenceEngine)
    eng.mode = "compiled"
    eng._pkg = None
    eng._plan = None
    eng._kv_opts = {"kv_quant": "none", "chunked_prefill_tokens": 0}
    eng._speculative = "ngram"
    eng._quantize_weights = "int4_hadamard"
    eng._drop_original_weights = False

    ex = SimpleNamespace(kv_quant="none", chunked_prefill_tokens=0, speculative="none", quantize_weights="none")
    built = eng._build_serving_executor(lambda *_a, **_kw: ex)
    assert built.speculative == "ngram"
    assert built.quantize_weights == "int4_hadamard"
    import inspect
    init = inspect.getsource(RuntimeExecutor.__init__)        # the PyTorch executor sets both on every instance
    assert 'self.speculative = "none"' in init and 'self.quantize_weights = "none"' in init


def test_pytorch_runtime_quant_nbxq1_cache_roundtrip_and_op_dispatch(tmp_path):
    from neurobrix.pytorch.core.dtype.weight_quant import load_quantized_tensor, quantize_tensor, save_quantized_tensor

    w_t = _normal((16, 64), 0.25, 7)
    qw = quantize_tensor(w_t, mode="int4_hadamard")
    p = tmp_path / "w_00000.nbxq1"
    save_quantized_tensor(qw, p)
    qw2 = load_quantized_tensor(p, device="cpu")
    assert isinstance(qw2, QuantizedWeight)

    x_t = _normal((4, 64), 0.25, 8)
    lin_op = resolve_quantized_linear_op("linear", lambda *_a: "FALLBACK")
    out_q = lin_op(x_t, qw2, None)
    assert tuple(int(d) for d in out_q.shape) == (4, 16)
    assert lin_op(x_t, w_t, None) == "FALLBACK"


def test_load_or_quantize_linear_weights_cpu_staged_and_warm_skip(tmp_path, monkeypatch):
    from neurobrix.pytorch.core.runtime.runtime_quant import load_or_quantize_linear_weights
    import neurobrix.nbx.weight_presence as wp_mod

    comp_dir = tmp_path / "model"
    (comp_dir / "components" / "model").mkdir(parents=True)
    monkeypatch.setattr(
        wp_mod,
        "read_weights_index",
        lambda component, cdir: {
            "layers.0.q.weight": {"shape": [16, 64], "dtype": "float16"},
            "layers.0.bias": {"shape": [16], "dtype": "float16"},
        },
    )

    calls = []

    def _fake_load(_nbx_path, _component, _device, _compute_dtype, shard_map=None, only=None, **_kwargs):
        calls.append((shard_map, set(only or ())))
        out = {}
        if "layers.0.q.weight" in (only or ()):
            out["layers.0.q.weight"] = _normal((16, 64), 0.2, 5)
        if "layers.0.bias" in (only or ()):
            out["layers.0.bias"] = torch.zeros(16, dtype=torch.float16)
        return out

    import neurobrix.pytorch.core.runtime.runtime_quant as rq_mod
    qcache = tmp_path / "qcache"
    monkeypatch.setattr(rq_mod, "_quant_cache_root", lambda: qcache)       # the cache this test reads and writes
    res1, n1, _ = load_or_quantize_linear_weights(
        str(comp_dir),
        "model",
        "cpu",
        torch.float16,
        {"layers.0.q.weight", "layers.0.bias"},
        "int8",
        model_name="tiny",
        load_fn=_fake_load,
    )
    assert n1 == 1
    assert calls[0][0] == {"__all__": "cpu"}
    assert "layers.0.q.weight" in res1 and "layers.0.bias" in res1

    # Warm hit: must NOT reload the dense fp16 linear weight
    calls.clear()
    res2, n2, qt2 = load_or_quantize_linear_weights(
        str(comp_dir),
        "model",
        "cpu",
        torch.float16,
        {"layers.0.q.weight", "layers.0.bias"},
        "int8",
        model_name="tiny",
        load_fn=_fake_load,
    )
    assert n2 == 1 and qt2 == 0.0
    assert len(calls) == 1
    assert calls[0][1] == {"layers.0.bias"}


def test_load_component_or_quant_with_device_shard_map(tmp_path, monkeypatch):
    import neurobrix.nbx.weight_presence as wp_mod
    import neurobrix.pytorch.core.runtime.runtime_quant as rq_mod
    from neurobrix.pytorch.core.runtime.runtime_quant import load_component_or_quant

    comp_dir = tmp_path / "model"
    (comp_dir / "components" / "model").mkdir(parents=True)
    monkeypatch.setattr(
        wp_mod,
        "read_weights_index",
        lambda _c, _d: {
            "embed.weight": {"shape": [16, 64], "dtype": "float16"},
            "layers.0.q.weight": {"shape": [16, 64], "dtype": "float16"},
        },
    )
    monkeypatch.setattr(rq_mod, "_quant_cache_root", lambda: tmp_path / "qcache")

    calls = []

    def _fake_load(_nbx_path, _comp, _dev, _dt, shard_map=None, only=None, **_kw):
        calls.append((shard_map, set(only or ())))
        return {k: _normal((16, 64), 0.2, 1) for k in (only or ())}

    loaded = load_component_or_quant(
        "int8",
        {"ops": {"aten.linear::0": {"op_type": "aten.linear", "input_tensor_ids": ["x", "param::layers.0.q.weight"]}}},
        "tiny",
        lambda lin_ids, _p, _c: {"layers.0.q.weight"},
        str(comp_dir),
        "model",
        "cpu",
        torch.float16,
        {"__all__": "cuda:0"},
        {"embed.weight", "layers.0.q.weight"},
        None,
        _fake_load,
        lambda a, b: b,
    )
    assert "layers.0.q.weight" in loaded and "embed.weight" in loaded
    assert calls[0] == ({"__all__": "cuda:0"}, {"embed.weight"})
    assert calls[1] == ({"__all__": "cpu"}, {"layers.0.q.weight"})


def test_load_or_quantize_keeps_arenas_alive_until_quantized(tmp_path, monkeypatch):
    import neurobrix.nbx.weight_presence as wp_mod
    import neurobrix.pytorch.core.runtime.runtime_quant as rq_mod

    comp_dir = tmp_path / "model"
    (comp_dir / "components" / "model").mkdir(parents=True)
    monkeypatch.setattr(wp_mod, "read_weights_index", lambda _c, _d: None)

    events = []

    class _ArenaSentinel:
        def __del__(self):
            events.append("arena_freed")

    orig_q = rq_mod.quantize_tensor

    def _spy_q(t, mode="int8", *, group_size=64):
        events.append("quantize")
        return orig_q(t, mode=mode, group_size=group_size)

    monkeypatch.setattr(rq_mod, "quantize_tensor", _spy_q)

    def _fake_load(_p, _c, _d, _dt, **_kw):
        return {
            "_arenas": _ArenaSentinel(),
            "lm_head.weight": torch.ones(16, 64, dtype=torch.float16),
        }

    rq_mod.load_or_quantize_linear_weights(
        str(comp_dir), "model", "cpu", torch.float16, {"lm_head.weight"}, "int8", load_fn=_fake_load,
    )
    assert events == ["quantize", "arena_freed"]


def test_fingerprint_distinguishes_model_and_shard_content(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    from neurobrix.pytorch.core.runtime.runtime_quant import _fingerprint_from_index

    def _make_nbx(name: str, payload: bytes) -> str:
        root = tmp_path / name
        wdir = root / "components" / "model" / "weights"
        wdir.mkdir(parents=True)
        (wdir / "model-00001.bin").write_bytes(payload)
        return str(root)

    nbx_a = _make_nbx("a", b"AAAA" * 128)
    nbx_b = _make_nbx("b", b"BBBB" * 128)
    idx = {"layers.0.q.weight": {"shape": [16, 64], "dtype": "float16", "shard": "model-00001.bin"}}
    keys = {"layers.0.q.weight"}

    fp_a1 = _fingerprint_from_index("model_one", nbx_a, "model", "int8", 64, "float16", keys, idx)
    fp_a2 = _fingerprint_from_index("model_two", nbx_a, "model", "int8", 64, "float16", keys, idx)
    fp_b1 = _fingerprint_from_index("model_one", nbx_b, "model", "int8", 64, "float16", keys, idx)
    assert fp_a1 != fp_a2
    assert fp_a1 != fp_b1
    assert fp_a2 != fp_b1


def test_runtime_quant_refuses_cpu_offload_partial_host_held_and_missing_dag():
    from neurobrix.pytorch.core.runtime.runtime_quant import load_component_or_quant

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        load_component_or_quant(
            "int8", None, "tiny", lambda *_a: set(), "/tmp/nbx", "model",
            "cpu", torch.float16, None, None, None, lambda *_a, **_kw: {}, lambda a, b: b,
        )

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        load_component_or_quant(
            "int8",
            {"ops": {}},
            "tiny",
            lambda *_a: set(),
            "/tmp/nbx",
            "model",
            "cpu",
            torch.float16,
            {"__all__": "cpu"},
            None,
            None,
            lambda *_a, **_kw: {},
            lambda a, b: b,
        )


def test_evict_quant_cache_bounds_entries(tmp_path, monkeypatch):
    import os
    from neurobrix.pytorch.core.runtime.runtime_quant import _evict_quant_cache

    for i, mtime in enumerate((100.0, 200.0, 300.0)):
        d = tmp_path / f"entry_{i}"
        d.mkdir()
        (d / "w_00000.nbxq1").write_bytes(b"x" * 16)
        os.utime(d, (mtime, mtime))

    # keep_dir is the OLDEST dir (entry_0) so a mutant dropping keep_dir will evict it
    # The bounds as the operator declares them (the reader `triton_quant_cache_limits` takes them from here).
    monkeypatch.setenv("NBX_QUANT_CACHE_MAX_ENTRIES", "2")
    monkeypatch.setenv("NBX_QUANT_CACHE_MAX_BYTES", "1024")
    _evict_quant_cache(tmp_path, keep_dir=tmp_path / "entry_0")
    remaining = sorted(p.name for p in tmp_path.iterdir() if p.is_dir())
    assert remaining == ["entry_0", "entry_2"]


def test_load_weights_entry_refuses_host_held_and_partial_loads():
    from neurobrix.pytorch.core.runtime.runtime_quant import load_weights_entry

    for host_held, only in ((object(), None), (None, {"a"})):
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            load_weights_entry(
                "int8", host_held, {"ops": {}}, "tiny", lambda *_a: set(),
                "/tmp/nbx", "model", "cpu", torch.float16, None, only, only, None,
                lambda *_a: {}, lambda *_a, **_kw: {}, lambda a, b: b,
            )


def test_fingerprint_detects_same_path_different_middle_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    from neurobrix.pytorch.core.runtime.runtime_quant import _fingerprint_from_index

    wdir = tmp_path / "same_nbx" / "components" / "model" / "weights"
    wdir.mkdir(parents=True)
    shard = wdir / "model-00001.bin"
    idx = {"layers.0.q.weight": {"shape": [16, 64], "dtype": "float16", "shard": "model-00001.bin"}}
    keys = {"layers.0.q.weight"}

    head = b"H" * (70 * 1024)
    tail = b"T" * (70 * 1024)
    shard.write_bytes(head + (b"M1" * 1024) + tail)
    fp1 = _fingerprint_from_index("model_one", str(tmp_path / "same_nbx"), "model", "int8", 64, "float16", keys, idx)

    shard.write_bytes(head + (b"M2" * 1024) + tail)
    fp2 = _fingerprint_from_index("model_one", str(tmp_path / "same_nbx"), "model", "int8", 64, "float16", keys, idx)
    assert fp1 != fp2


def test_serving_refuses_drop_original_weights_on_an_executor_without_it():
    eng = InferenceEngine.__new__(InferenceEngine)
    eng.mode = "compiled"
    eng._pkg = None
    eng._plan = None
    eng._kv_opts = {"kv_quant": "none", "chunked_prefill_tokens": 0}
    eng._speculative = "none"
    eng._quantize_weights = "int8"
    eng._drop_original_weights = True
    ex = SimpleNamespace(kv_quant="none", chunked_prefill_tokens=0, speculative="none", quantize_weights="none")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        eng._build_serving_executor(lambda *_a, **_kw: ex)


def test_quant_cache_lock_refuses_without_fcntl(tmp_path, monkeypatch):
    import neurobrix.core.state.quant_cache_layout as qcl
    import neurobrix.pytorch.core.runtime.runtime_quant as rq

    monkeypatch.setattr(qcl, "_fcntl", None)
    monkeypatch.setattr(qcl, "_msvcrt", None)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: --quantize-weights requires an OS file lock \\(POSIX "
                                           "fcntl.flock or Windows msvcrt.locking\\)"):
        with rq.quant_cache_lock(tmp_path / "cache", "pytorch", exclusive=True):
            pass


def test_shard_content_digest_uses_stat_cache_on_warm_load(tmp_path, monkeypatch):
    from pathlib import Path
    import neurobrix.pytorch.core.runtime.runtime_quant as rq

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    nbx_dir = tmp_path / "model.nbx"
    weights_dir = nbx_dir / "components" / "transformer" / "weights"
    weights_dir.mkdir(parents=True)
    shard = weights_dir / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"abc123" * 64)
    st = shard.stat()
    monkeypatch.setattr(rq.time, "time_ns", lambda: max(st.st_mtime_ns, st.st_ctime_ns) + 100_000_000)
    index_tensors = {"w": {"shard": shard.name, "shape": [4, 4], "dtype": "float16"}}

    d1 = rq._shard_content_digest(str(nbx_dir), "transformer", index_tensors, {"w"})

    orig_open = Path.open

    def _forbid_shard_open(self, *args, **kwargs):
        if self == shard:
            raise AssertionError("warm shard digest should use stat cache without re-reading shard")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _forbid_shard_open)
    d2 = rq._shard_content_digest(str(nbx_dir), "transformer", index_tensors, {"w"})
    assert d1 == d2


def test_each_quantized_weight_lands_where_the_plan_names_it_cold_and_warm(tmp_path, monkeypatch):
    """A weight-name entry and a shard-path entry of the plan's shard_map each place their weight, cold and warm; a key
    the map does not name lands on the component's device (the loader's placement of the dense weights)."""
    import neurobrix.nbx.weight_presence as wp_mod
    import neurobrix.pytorch.core.runtime.runtime_quant as rq_mod

    keys = ("layers.0.q.weight", "layers.0.k.weight", "layers.0.v.weight")
    index = {k: {"shape": [16, 64], "dtype": "float16", "shard": f"shard_{i}.safetensors"} for i, k in enumerate(keys)}
    (tmp_path / "m" / "components" / "model").mkdir(parents=True)
    monkeypatch.setattr(wp_mod, "read_weights_index", lambda _c, _d: index)
    monkeypatch.setattr(rq_mod, "_quant_cache_root", lambda: tmp_path / "qcache")
    # the component on meta, its shard_1 (layers.0.k) on cpu by its path: only the shard-path entry moves it off meta
    shard_map = {"layers.0.q.weight": "cpu", "components/model/weights/shard_1.safetensors": "cpu"}

    def _fake_load(_p, _c, _d, _dt, shard_map=None, only=None, **_kw):
        return {k: _normal((16, 64), 0.2, i) for i, k in enumerate(sorted(only or ()))}

    def _forbid_load(*_a, **_kw):
        raise AssertionError("the warm pass read the original weights")

    for _pass, load in (("cold", _fake_load), ("warm", _forbid_load)):
        out, n, _ = rq_mod.load_or_quantize_linear_weights(
            str(tmp_path / "m"), "model", "meta", torch.float16, set(keys), "int8", model_name="tiny",
            load_fn=load, shard_map=shard_map)
        assert n == 3, _pass
        assert {k: out[k].data.device.type for k in keys} == {
            "layers.0.q.weight": "cpu", "layers.0.k.weight": "cpu", "layers.0.v.weight": "meta"}, _pass


@pytest.mark.parametrize("ops,tensors,eligible", [
    ({"mm": {"op_type": "aten::mm", "input_tensor_ids": ["x", "param::W"], "output_tensor_ids": ["y"]}}, {}, False),
    ({"mm": {"op_type": "aten::mm", "input_tensor_ids": ["param::W", "x"], "output_tensor_ids": ["y"]}}, {}, False),
    ({"t": {"op_type": "aten::t", "input_tensor_ids": ["param::W"], "output_tensor_ids": ["wt"]},
      "mm": {"op_type": "aten::mm", "input_tensor_ids": ["x", "wt"], "output_tensor_ids": ["y"]}}, {}, True),
    ({"t": {"op_type": "aten::t", "input_tensor_ids": ["param::W"], "output_tensor_ids": ["wt"]},
      "mm": {"op_type": "aten::mm", "input_tensor_ids": ["wt", "x"], "output_tensor_ids": ["y"]}}, {}, False),
    ({"mm": {"op_type": "aten::mm", "input_tensor_ids": ["x", "param::W"], "output_tensor_ids": ["y"]}},
     {"param::W": {"pretransposed": True}}, True),
    ({"am": {"op_type": "aten::addmm", "input_tensor_ids": ["b", "x", "param::W"], "output_tensor_ids": ["y"]}},
     {"param::W": {"pretransposed": True}}, True),
    ({"lin": {"op_type": "aten::linear", "input_tensor_ids": ["x", "param::W"], "output_tensor_ids": ["y"]}}, {}, True),
    ({"lin": {"op_type": "aten::linear", "input_tensor_ids": ["param::W", "x"], "output_tensor_ids": ["y"]}}, {}, False),
])
def test_a_weight_is_quantized_only_where_every_use_reads_it_as_a_linear_weight(ops, tensors, eligible):
    """The quantized GEMM forms x @ W.T: a parameter read as a left operand, or as an untransposed right one (a square
    weight runs silently transposed), is never quantized; through aten::t, or stamped pretransposed, it is."""
    from neurobrix.pytorch.core.runtime.runtime_quant import collect_linear_weight_ids

    assert ("param::W" in collect_linear_weight_ids({"ops": ops, "tensors": tensors})) is eligible


@pytest.mark.parametrize("returned,eligible", [((), True), (("wt",), False), (("param::W",), False)])
def test_a_weight_the_graph_returns_itself_or_through_its_transpose_stays_dense(returned, eligible):
    """The compile keeps a transpose the graph returns (its output is a value the caller reads), and that transpose
    cannot run on a quantized weight: a weight whose aten::t output, or which itself, is a graph output stays dense;
    an internal transpose read only as a GEMM's right operand stays eligible."""
    from neurobrix.pytorch.core.runtime.runtime_quant import collect_linear_weight_ids

    ops = {"t": {"op_type": "aten::t", "input_tensor_ids": ["param::W"], "output_tensor_ids": ["wt"]},
           "mm": {"op_type": "aten::mm", "input_tensor_ids": ["x", "wt"], "output_tensor_ids": ["y"]}}
    dag = {"ops": ops, "tensors": {}, "output_tensor_ids": ["y", *returned]}
    assert ("param::W" in collect_linear_weight_ids(dag)) is eligible


def test_the_windows_lock_holds_the_first_byte_reports_busy_and_waits_out_its_retries(tmp_path, monkeypatch):
    """Without fcntl the file lock goes through msvcrt.locking on byte 0 (a shared request held exclusive): a busy
    non-blocking request raises BlockingIOError (the drop's busy path), a blocking one waits past LK_LOCK's own retries
    (EDEADLK), and the release unlocks that byte."""
    import errno
    import neurobrix.core.state.quant_cache_layout as qcl

    import os
    calls, busy = [], {"left": 2}

    def _locking(fd, mode, nbytes):
        calls.append((mode, nbytes, os.lseek(fd, 0, os.SEEK_CUR)))
        if mode == 2:
            raise OSError(errno.EACCES, "locked")
        if mode == 1 and busy["left"]:
            busy["left"] -= 1
            raise OSError(errno.EDEADLK, "retries ran out")

    monkeypatch.setattr(qcl, "_fcntl", None)
    monkeypatch.setattr(qcl, "_msvcrt", SimpleNamespace(LK_UNLCK=0, LK_LOCK=1, LK_NBLCK=2, locking=_locking),
                        raising=False)
    with (tmp_path / "l").open("a+", encoding="utf-8") as fh:
        fh.write("xy")
        fh.flush()
        with pytest.raises(BlockingIOError):
            qcl.acquire_file_lock(fh, exclusive=True, nonblocking=True)
        fh.seek(2)
        qcl.acquire_file_lock(fh, exclusive=False, nonblocking=False)
        fh.seek(2)
        qcl.release_file_lock(fh)
    assert calls == [(2, 1, 0), (1, 1, 0), (1, 1, 0), (1, 1, 0), (0, 1, 0)]


@pytest.mark.parametrize("nonblocking", [True, False])
def test_a_windows_lock_that_fails_for_another_reason_says_it(tmp_path, monkeypatch, nonblocking):
    """A failed read of the disk is not a busy lock: the caller sees it, whether or not it waits."""
    import errno
    import neurobrix.core.state.quant_cache_layout as qcl

    def _locking(fd, mode, nbytes):
        raise OSError(errno.EIO, "the disk")

    monkeypatch.setattr(qcl, "_fcntl", None)
    monkeypatch.setattr(qcl, "_msvcrt", SimpleNamespace(LK_UNLCK=0, LK_LOCK=1, LK_NBLCK=2, locking=_locking),
                        raising=False)
    with (tmp_path / "l").open("a+", encoding="utf-8") as fh, pytest.raises(OSError) as raised:
        qcl.acquire_file_lock(fh, exclusive=True, nonblocking=nonblocking)
    assert raised.value.errno == errno.EIO
