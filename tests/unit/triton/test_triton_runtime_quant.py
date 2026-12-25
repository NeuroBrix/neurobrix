"""CPU unit tests for Triton runtime weight quantization via public nbxtensor API."""
from __future__ import annotations

import json
from types import SimpleNamespace
import numpy as np
import pytest

from nbxtensor import QuantizedWeight, Tensor
from neurobrix.core.state.price import validate_weight_quant_option
from neurobrix.serving.engine import InferenceEngine
from neurobrix.triton.core.runtime.executor import RuntimeExecutor
from neurobrix.triton.core.runtime.runtime_quant import (
    resolve_quantized_linear_op,
)


def test_triton_allows_int8_int4_int4_hadamard_and_refuses_2bit():
    for mode in ("none", "int8", "int4", "int4_hadamard"):
        assert validate_weight_quant_option(mode) == mode
    for bad in ("2-bit", "int2", "fp4"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_weight_quant_option(bad)


def test_triton_executor_accepts_speculative_and_quantize_weights():
    eng = InferenceEngine.__new__(InferenceEngine)
    eng.mode = "triton"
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
    assert hasattr(RuntimeExecutor, "speculative")
    assert hasattr(RuntimeExecutor, "quantize_weights")


def test_triton_runtime_quant_nbxq1_cache_roundtrip_and_op_dispatch(tmp_path):
    from nbxtensor import quantize_weight_2d, save_quantized_weight, load_quantized_weight

    rng = np.random.default_rng(7)
    w_np = rng.normal(0.0, 0.25, size=(16, 64)).astype(np.float16)
    w_t = Tensor.from_numpy(w_np, device="cpu")
    qw = quantize_weight_2d(w_t, mode="int4_hadamard")
    p = tmp_path / "w_00000.nbxq1"
    save_quantized_weight(qw, p)
    qw2 = load_quantized_weight(p, device="cpu")
    assert isinstance(qw2, QuantizedWeight)

    x_t = Tensor.from_numpy(rng.normal(0.0, 0.25, size=(4, 64)).astype(np.float16), device="cpu")
    lin_op = resolve_quantized_linear_op("linear", lambda *_a, contract_half=None: ("FALLBACK", contract_half))
    out_q = lin_op(x_t, qw2, None)
    assert tuple(int(d) for d in out_q.shape) == (4, 16)
    # a plain weight goes to the fallback with the store width the sequence bound (#3667), conservative by default
    assert lin_op(x_t, w_t, None) == ("FALLBACK", False)
    assert lin_op(x_t, w_t, None, contract_half=True) == ("FALLBACK", True)


def test_load_or_quantize_triton_linear_weights_cpu_staged_and_warm_skip(tmp_path, monkeypatch):
    import numpy as np
    from nbxtensor import DType, Tensor
    from neurobrix.triton.core.runtime.runtime_quant import load_or_quantize_triton_linear_weights
    import neurobrix.nbx.weight_presence as wp_mod

    import nbxtensor.device as dev_mod
    monkeypatch.setattr(dev_mod, "gpu_backend", lambda: "cpu")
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

    def _fake_load(_nbx_path, _component, _device_idx, _compute_dtype, shard_map=None, only=None, **_kwargs):
        calls.append((shard_map, set(only or ())))
        rng = np.random.default_rng(5)
        out = {}
        if "layers.0.q.weight" in (only or ()):
            out["layers.0.q.weight"] = Tensor.from_numpy(rng.normal(0.0, 0.2, (16, 64)).astype(np.float16), device="cpu")
        if "layers.0.bias" in (only or ()):
            out["layers.0.bias"] = Tensor.from_numpy(np.zeros((16,), dtype=np.float16), device="cpu")
        return out

    import nbxtensor.device as dev_mod
    import neurobrix.triton.core.runtime.runtime_quant as rq_mod
    monkeypatch.setattr(dev_mod, "gpu_backend", lambda: "cpu")
    qcache = tmp_path / "qcache"
    monkeypatch.setattr(rq_mod, "_quant_cache_root", lambda: qcache)       # the cache this test reads and writes
    res1, n1, _ = load_or_quantize_triton_linear_weights(
        str(comp_dir),
        "model",
        0,
        DType.float16,
        {"layers.0.q.weight", "layers.0.bias"},
        "int8",
        model_name="tiny",
        load_fn=_fake_load,
    )
    assert n1 == 1
    assert calls[0][0] == {"__all__": "cpu"}
    assert "layers.0.q.weight" in res1 and "layers.0.bias" in res1

    # Warm hit: must NOT reload dense FP16 linear weight!
    calls.clear()
    orig_load_qw = rq_mod.load_quantized_weight
    monkeypatch.setattr(rq_mod, "load_quantized_weight", lambda p, device="cpu": orig_load_qw(p, device="cpu"))
    res2, n2, qt2 = load_or_quantize_triton_linear_weights(
        str(comp_dir),
        "model",
        0,
        DType.float16,
        {"layers.0.q.weight", "layers.0.bias"},
        "int8",
        model_name="tiny",
        load_fn=_fake_load,
    )
    assert n2 == 1 and qt2 == 0.0
    assert len(calls) == 1
    assert calls[0][1] == {"layers.0.bias"}


def test_load_triton_component_or_quant_with_cuda_shard_map(tmp_path, monkeypatch):
    import numpy as np
    from nbxtensor import DType, Tensor
    import neurobrix.nbx.weight_presence as wp_mod
    from neurobrix.triton.core.runtime.runtime_quant import load_triton_component_or_quant

    import nbxtensor.device as dev_mod
    monkeypatch.setattr(dev_mod, "gpu_backend", lambda: "cpu")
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
    import nbxtensor.device as dev_mod
    monkeypatch.setattr(dev_mod, "gpu_backend", lambda: "cpu")
    import neurobrix.triton.core.runtime.runtime_quant as rq_mod
    orig_load_qw = rq_mod.load_quantized_weight
    monkeypatch.setattr(rq_mod, "load_quantized_weight", lambda p, device="cpu": orig_load_qw(p, device="cpu"))
    monkeypatch.setattr(rq_mod, "_quant_cache_root", lambda: tmp_path / "qcache")

    calls = []

    def _fake_load(_nbx_path, _comp, _dev, _dt, shard_map=None, only=None, **_kw):
        calls.append((shard_map, set(only or ())))
        rng = np.random.default_rng(1)
        out = {}
        for k in (only or ()):
            out[k] = Tensor.from_numpy(rng.normal(0.0, 0.2, (16, 64)).astype(np.float16), device="cpu")
        return out

    loaded = load_triton_component_or_quant(
        "int8",
        {"ops": {"aten.linear::0": {"op_type": "aten.linear", "input_tensor_ids": ["x", "param::layers.0.q.weight"]}}},
        "tiny",
        lambda lin_ids, _p, _c: {"layers.0.q.weight"},
        str(comp_dir),
        "model",
        0,
        DType.float16,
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
    import numpy as np
    from nbxtensor import DType, Tensor
    import neurobrix.nbx.weight_presence as wp_mod
    import neurobrix.triton.core.runtime.runtime_quant as rq_mod

    import nbxtensor.device as dev_mod
    monkeypatch.setattr(dev_mod, "gpu_backend", lambda: "cpu")
    comp_dir = tmp_path / "model"
    (comp_dir / "components" / "model").mkdir(parents=True)
    monkeypatch.setattr(wp_mod, "read_weights_index", lambda _c, _d: None)

    events = []

    class _ArenaSentinel:
        def __del__(self):
            events.append("arena_freed")

    orig_q2d = rq_mod.quantize_weight_2d

    def _spy_q2d(t, mode="int8", *, group_size=64):
        events.append("quantize")
        return orig_q2d(t, mode=mode, group_size=group_size)

    monkeypatch.setattr(rq_mod, "quantize_weight_2d", _spy_q2d)

    def _fake_load(_p, _c, _d, _dt, **_kw):
        return {
            "_arenas": _ArenaSentinel(),
            "lm_head.weight": Tensor.from_numpy(np.ones((16, 64), dtype=np.float16), device="cpu"),
        }

    monkeypatch.setattr(rq_mod, "_quant_cache_root", lambda: tmp_path / "qc")
    rq_mod.load_or_quantize_triton_linear_weights(
        str(comp_dir), "model", 0, DType.float16, {"lm_head.weight"}, "int8", load_fn=_fake_load,
    )
    assert events == ["quantize", "arena_freed"]


def test_fingerprint_distinguishes_model_and_shard_content(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    from neurobrix.triton.core.runtime.runtime_quant import _fingerprint_from_index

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
    from nbxtensor import DType
    from neurobrix.triton.core.runtime.runtime_quant import load_triton_component_or_quant

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        load_triton_component_or_quant(
            "int8", None, "tiny", lambda *_a: set(), "/tmp/nbx", "model",
            0, DType.float16, None, None, None, lambda *_a, **_kw: {}, lambda a, b: b,
        )

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        load_triton_component_or_quant(
            "int8",
            {"ops": {}},
            "tiny",
            lambda *_a: set(),
            "/tmp/nbx",
            "model",
            0,
            DType.float16,
            {"__all__": "cpu"},
            None,
            None,
            lambda *_a, **_kw: {},
            lambda a, b: b,
        )


def test_evict_quant_cache_bounds_entries(tmp_path, monkeypatch):
    import os
    from neurobrix.triton.core.runtime.runtime_quant import _evict_quant_cache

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


def test_load_triton_weights_entry_refuses_host_held_and_partial_loads():
    from nbxtensor import DType
    from neurobrix.triton.core.runtime.runtime_quant import load_triton_weights_entry

    for host_held, only in ((object(), None), (None, {"a"})):
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            load_triton_weights_entry(
                "int8", host_held, {"ops": {}}, "tiny", lambda *_a: set(),
                "/tmp/nbx", "model", 0, DType.float16, None, only, only, None,
                lambda *_a: {}, lambda *_a, **_kw: {}, lambda a, b: b,
            )


def test_fingerprint_detects_same_path_different_middle_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    from neurobrix.triton.core.runtime.runtime_quant import _fingerprint_from_index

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


def test_serving_refuses_drop_original_weights_on_triton():
    eng = InferenceEngine.__new__(InferenceEngine)
    eng.mode = "triton"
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
    import neurobrix.triton.core.runtime.runtime_quant as rq

    monkeypatch.setattr(qcl, "_fcntl", None)
    monkeypatch.setattr(qcl, "_msvcrt", None)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: --quantize-weights requires an OS file lock \\(POSIX "
                                           "fcntl.flock or Windows msvcrt.locking\\)"):
        with rq.quant_cache_lock(tmp_path / "cache", "triton", exclusive=True):
            pass


def test_shard_content_digest_uses_stat_cache_on_warm_load(tmp_path, monkeypatch):
    from pathlib import Path
    import neurobrix.triton.core.runtime.runtime_quant as rq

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
    """A weight-name entry and a shard-path entry of the plan's shard_map each place their weight on their card, cold
    and warm; a key the map does not name lands on the component's card (the loader's placement of the dense ones).
    Card-less: the device each weight is asked onto is recorded, the weight itself read on the host."""
    import numpy as np
    from nbxtensor import DType, Tensor
    import neurobrix.nbx.weight_presence as wp_mod
    import neurobrix.triton.core.runtime.runtime_quant as rq_mod

    keys = ("layers.0.q.weight", "layers.0.k.weight", "layers.0.v.weight")
    index = {k: {"shape": [16, 64], "dtype": "float16", "shard": f"shard_{i}.safetensors"} for i, k in enumerate(keys)}
    (tmp_path / "m" / "components" / "model").mkdir(parents=True)
    monkeypatch.setattr(wp_mod, "read_weights_index", lambda _c, _d: index)
    monkeypatch.setattr(rq_mod, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(rq_mod, "_quant_cache_root", lambda: tmp_path / "qcache")
    asked = {}
    real_load, real_quant = rq_mod.load_quantized_weight, rq_mod._quantize_entry_to_cache
    monkeypatch.setattr(rq_mod, "load_quantized_weight",
                        lambda p, device="cpu": (asked.__setitem__(p.name, device), real_load(p, device="cpu"))[1])

    def _quant(orig, path, mode, gs, dev_str, pretranspose=False):
        out = real_quant(orig, path, mode, gs, "cpu", pretranspose)       # its own host reload recorded first
        asked[path.name] = dev_str
        return out
    monkeypatch.setattr(rq_mod, "_quantize_entry_to_cache", _quant)
    shard_map = {"layers.0.q.weight": "cuda:2", "components/model/weights/shard_1.safetensors": "cuda:1"}

    def _fake_load(_p, _c, _d, _dt, shard_map=None, only=None, **_kw):
        rng = np.random.default_rng(3)
        return {k: Tensor.from_numpy(rng.normal(0.0, 0.2, (16, 64)).astype(np.float16), device="cpu")
                for k in sorted(only or ())}

    def _forbid_load(*_a, **_kw):
        raise AssertionError("the warm pass read the original weights")

    for _pass, load in (("cold", _fake_load), ("warm", _forbid_load)):
        asked.clear()
        roots = []
        _, n, _ = rq_mod.load_or_quantize_triton_linear_weights(
            str(tmp_path / "m"), "model", 0, DType.float16, set(keys), "int8", model_name="tiny",
            load_fn=load, shard_map=shard_map, resolved_root_out=roots)
        assert len(roots) == 1 and roots[0].parent == tmp_path / "qcache", _pass
        index_map = json.loads((roots[0] / "weights_index.json").read_text(encoding="utf-8"))
        assert n == 3, _pass
        assert {k: asked[index_map[k]] for k in keys} == {
            "layers.0.q.weight": "cuda:2", "layers.0.k.weight": "cuda:1", "layers.0.v.weight": "cuda:0"}, _pass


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
    from neurobrix.triton.core.runtime.runtime_quant import collect_linear_weight_ids

    assert ("param::W" in collect_linear_weight_ids({"ops": ops, "tensors": tensors})) is eligible


@pytest.mark.parametrize("returned,eligible", [((), True), (("wt",), False), (("param::W",), False)])
def test_a_weight_the_graph_returns_itself_or_through_its_transpose_stays_dense(returned, eligible):
    """The compile keeps a transpose the graph returns (its output is a value the caller reads), and that transpose
    cannot run on a quantized weight: a weight whose aten::t output, or which itself, is a graph output stays dense;
    an internal transpose read only as a GEMM's right operand stays eligible."""
    from neurobrix.triton.core.runtime.runtime_quant import collect_linear_weight_ids

    ops = {"t": {"op_type": "aten::t", "input_tensor_ids": ["param::W"], "output_tensor_ids": ["wt"]},
           "mm": {"op_type": "aten::mm", "input_tensor_ids": ["x", "wt"], "output_tensor_ids": ["y"]}}
    dag = {"ops": ops, "tensors": {}, "output_tensor_ids": ["y", *returned]}
    assert ("param::W" in collect_linear_weight_ids(dag)) is eligible


def _install_cpu_unary_activations(monkeypatch):
    """Install exact NumPy CPU implementations for `nbxtensor.nn.functional` unary ops and `aten::neg`."""
    import math
    import nbxtensor.nn.functional as nbx_f
    from neurobrix.triton.kernels import classification as triton_cls

    def _np_silu(t):
        x = t.numpy().astype(np.float32)
        return Tensor.from_numpy((x / (1.0 + np.exp(-x))).astype(t.numpy().dtype), device="cpu")

    def _np_gelu(t, approximate="none"):
        x = t.numpy().astype(np.float32)
        if approximate == "tanh":
            y = 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))
        else:
            from math import erf
            y = 0.5 * x * (1.0 + np.vectorize(erf)(x / math.sqrt(2.0)))
        return Tensor.from_numpy(y.astype(t.numpy().dtype), device="cpu")

    def _np_relu(t):
        x = t.numpy()
        return Tensor.from_numpy(np.maximum(x, 0).astype(x.dtype), device="cpu")

    def _np_tanh(t):
        x = t.numpy().astype(np.float32)
        return Tensor.from_numpy(np.tanh(x).astype(t.numpy().dtype), device="cpu")

    def _np_sigmoid(t):
        x = t.numpy().astype(np.float32)
        return Tensor.from_numpy((1.0 / (1.0 + np.exp(-x))).astype(t.numpy().dtype), device="cpu")

    def _np_neg(t):
        x = t.numpy()
        return Tensor.from_numpy((-x).astype(x.dtype), device="cpu")

    monkeypatch.setattr(nbx_f, "silu", _np_silu)
    monkeypatch.setattr(nbx_f, "gelu", _np_gelu)
    monkeypatch.setattr(nbx_f, "relu", _np_relu)
    monkeypatch.setattr(nbx_f, "tanh", _np_tanh)
    monkeypatch.setattr(nbx_f, "sigmoid", _np_sigmoid)

    orig_kernel_for = triton_cls.kernel_for
    cpu_ops = {
        "aten::silu": _np_silu,
        "aten::gelu": _np_gelu,
        "aten::relu": _np_relu,
        "aten::tanh": _np_tanh,
        "aten::sigmoid": _np_sigmoid,
        "aten::neg": _np_neg,
    }

    def _patched_kernel_for(op_type, attrs=None):
        if op_type in cpu_ops:
            return cpu_ops[op_type]
        return orig_kernel_for(op_type, attrs)

    import neurobrix.triton.sequence as triton_seq
    monkeypatch.setattr(triton_cls, "kernel_for", _patched_kernel_for)
    monkeypatch.setattr(triton_seq, "_kernel_for", _patched_kernel_for)


def test_quantized_mm_and_addmm_epilogue_dispatch_and_guards(monkeypatch):
    """`maybe_wrap_quantized_op` wraps `mm_epilogue` and `addmm_epilogue` so QuantizedWeight runs
    quantized_matmul/quantized_addmm + public nbxtensor.nn.functional epilogue while dense weights keep fallback."""
    from nbxtensor import quantize_weight_2d, quantized_addmm, quantized_matmul
    import nbxtensor.nn.functional as nbx_f
    from neurobrix.triton.core.runtime.runtime_quant import (
        collect_linear_weight_ids,
        maybe_wrap_quantized_op,
    )

    _install_cpu_unary_activations(monkeypatch)
    rng = np.random.default_rng(11)
    x_t = Tensor.from_numpy(rng.normal(0.0, 0.3, size=(4, 16)).astype(np.float32), device="cpu")
    w_t = Tensor.from_numpy(rng.normal(0.0, 0.3, size=(8, 16)).astype(np.float32), device="cpu")
    b_t = Tensor.from_numpy(rng.normal(0.0, 0.1, size=(8,)).astype(np.float32), device="cpu")
    qw = quantize_weight_2d(w_t, mode="int8")

    def _fb(*args, **kwargs):
        return ("FALLBACK", kwargs)

    assert maybe_wrap_quantized_op(False, "mm_epilogue", _fb) is _fb
    assert maybe_wrap_quantized_op(False, "addmm_epilogue", _fb) is _fb

    mm_op = maybe_wrap_quantized_op(True, "mm_epilogue", _fb)
    addmm_op = maybe_wrap_quantized_op(True, "addmm_epilogue", _fb)

    # Dense weight keeps fallback with all kwargs preserved.
    assert mm_op(x_t, w_t, epilogue="silu", approximate="none", contract_half=True) == (
        "FALLBACK", {"epilogue": "silu", "approximate": "none", "contract_half": True})
    assert addmm_op(b_t, x_t, w_t, beta=1.0, alpha=1.0, epilogue="gelu", approximate="tanh", contract_half=False) == (
        "FALLBACK", {"beta": 1.0, "alpha": 1.0, "epilogue": "gelu", "approximate": "tanh", "contract_half": False})

    # Quantized weight runs quantized_matmul/quantized_addmm + exact epilogue.
    raw_mm = quantized_matmul(x_t, qw)
    raw_addmm = quantized_addmm(b_t, x_t, qw)
    for ep, approx in (("silu", "none"), ("gelu", "none"), ("gelu", "tanh"), ("relu", "none"), ("tanh", "none"), ("sigmoid", "none")):
        expected_mm = nbx_f.gelu(raw_mm, approximate=approx) if ep == "gelu" else getattr(nbx_f, ep)(raw_mm)
        got_mm = mm_op(x_t, qw, epilogue=ep, approximate=approx)
        np.testing.assert_allclose(got_mm.numpy(), expected_mm.numpy(), rtol=0, atol=0)

        expected_addmm = nbx_f.gelu(raw_addmm, approximate=approx) if ep == "gelu" else getattr(nbx_f, ep)(raw_addmm)
        got_addmm = addmm_op(b_t, x_t, qw, epilogue=ep, approximate=approx)
        np.testing.assert_allclose(got_addmm.numpy(), expected_addmm.numpy(), rtol=0, atol=0)

    # Guards: alpha/beta != 1, binary epilogue, unknown epilogue.
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        addmm_op(b_t, x_t, qw, beta=2.0, epilogue="relu")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        mm_op(x_t, qw, epilogue="silu", other=x_t)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        mm_op(x_t, qw, epilogue="bogus")

    # collect_linear_weight_ids recognizes custom::mm_epilogue / custom::addmm_epilogue.
    for op_type, ins in (("custom::mm_epilogue", ["x", "param::W"]), ("custom::addmm_epilogue", ["b", "x", "param::W"])):
        dag = {"ops": {"op0": {"op_type": op_type, "input_tensor_ids": ins, "output_tensor_ids": ["y"]}},
               "tensors": {"param::W": {"pretransposed": True}}}
        assert "param::W" in collect_linear_weight_ids(dag)


@pytest.mark.parametrize("anchor,epilogue,approx,expect_fused", [
    ("aten::mm", "aten::silu", None, True),
    ("aten::addmm", "aten::gelu", "none", True),
    ("aten::addmm", "aten::gelu", "tanh", True),
    ("aten::mm", "aten::relu", None, True),
    ("aten::mm", "aten::tanh", None, True),
    ("aten::mm", "aten::sigmoid", None, True),
    ("aten::mm", "aten::neg", None, False),
])
def test_triton_sequence_quantized_vertical_fusion_cpu(monkeypatch, anchor, epilogue, approx, expect_fused):
    """End-to-end CPU TritonSequence proof: fusion_vertical on by default + use_quantized_weights=True runs
    mm+silu, addmm+gelu, mm+relu, mm+tanh, mm+sigmoid and unfused mm+neg with the exact unfused output."""
    from nbxtensor import DType, quantize_weight_2d
    from neurobrix.core.fusion import FusionEngine
    from neurobrix.triton.dtype import declare_hardware_profile
    from neurobrix.triton.prism import load_profile
    from neurobrix.triton.sequence import TritonSequence

    declare_hardware_profile(load_profile("v100-16g"))
    monkeypatch.setenv("NEUROBRIX_REPLAY", "0")
    from nbxtensor.memory.allocator import DeviceAllocator
    monkeypatch.setattr(DeviceAllocator, "sync_device", staticmethod(lambda: None))
    _install_cpu_unary_activations(monkeypatch)

    def _t(tid):
        return {"type": "tensor", "tensor_id": tid}

    def _build_dag():
        ops = {
            "t0": {
                "op_type": "aten::t",
                "input_tensor_ids": ["param::w"],
                "output_tensor_ids": ["t::wt"],
                "attributes": {"args": [_t("param::w")], "kwargs": {}},
            },
        }
        if anchor == "aten::addmm":
            ops["mm0"] = {
                "op_type": "aten::addmm",
                "input_tensor_ids": ["param::b", "input::x", "t::wt"],
                "output_tensor_ids": ["t::h"],
                "attributes": {"args": [_t("param::b"), _t("input::x"), _t("t::wt")], "kwargs": {}},
            }
        else:
            ops["mm0"] = {
                "op_type": "aten::mm",
                "input_tensor_ids": ["input::x", "t::wt"],
                "output_tensor_ids": ["t::h"],
                "attributes": {"args": [_t("input::x"), _t("t::wt")], "kwargs": {}},
            }
        ep_kwargs = {"approximate": {"type": "scalar", "value": approx}} if approx is not None else {}
        ops["ep0"] = {
            "op_type": epilogue,
            "input_tensor_ids": ["t::h"],
            "output_tensor_ids": ["t::y"],
            "attributes": {"args": [_t("t::h")], "kwargs": ep_kwargs},
        }
        ops["out0"] = {
            "op_type": "aten::neg",
            "input_tensor_ids": ["t::y"],
            "output_tensor_ids": ["t::z"],
            "attributes": {"args": [_t("t::y")], "kwargs": {}},
        }
        tensors = {
            "input::x": {"shape": [4, 16], "dtype": "float32"},
            "param::w": {"shape": [8, 16], "dtype": "float32", "is_parameter": True, "weight_name": "w"},
            "t::wt": {"shape": [16, 8], "dtype": "float32"},
            "t::h": {"shape": [4, 8], "dtype": "float32"},
            "t::y": {"shape": [4, 8], "dtype": "float32"},
            "t::z": {"shape": [4, 8], "dtype": "float32", "is_output": True},
        }
        if anchor == "aten::addmm":
            tensors["param::b"] = {"shape": [8], "dtype": "float32", "is_parameter": True, "weight_name": "b"}
        return {
            "component_name": "quant_vert_probe",
            "input_tensor_ids": ["input::x"],
            "output_tensor_ids": ["t::z"],
            "tensors": tensors,
            "ops": ops,
            "execution_order": list(ops),
        }

    rng = np.random.default_rng(19)
    x_t = Tensor.from_numpy(rng.normal(0.0, 0.3, size=(4, 16)).astype(np.float32), device="cpu")
    w_t = Tensor.from_numpy(rng.normal(0.0, 0.3, size=(8, 16)).astype(np.float32), device="cpu")
    b_t = Tensor.from_numpy(rng.normal(0.0, 0.1, size=(8,)).astype(np.float32), device="cpu")
    qw = quantize_weight_2d(w_t, mode="int8")
    weights = {"w": qw}
    if anchor == "aten::addmm":
        weights["b"] = b_t

    def _run(fusion_env: dict):
        for k in ("NBX_OPTIM_FUSION_VERTICAL", "NBX_DISABLE_FUSION", "NBX_DISABLE_FUSION_VERTICAL"):
            monkeypatch.delenv(k, raising=False)
        for k, v in fusion_env.items():
            monkeypatch.setenv(k, v)
        dag = _build_dag()
        FusionEngine().plan(dag)
        seq = TritonSequence(dag, device_idx=0, compute_dtype=DType.float32, stores_fp64=False)
        seq.use_quantized_weights = True
        seq.compile()
        seq.bind_weights(weights)
        seq.bind_inputs({"input::x": x_t})
        seq.run()
        return seq, seq.gather_outputs(["t::z"])["t::z"].numpy()

    seq_on, out_on = _run({})
    _, out_off = _run({"NBX_OPTIM_FUSION_VERTICAL": "0"})

    op_types = [op.op_type for op in seq_on._ops]
    expected_fused_op = "custom::addmm_epilogue" if anchor == "aten::addmm" else "custom::mm_epilogue"
    assert (expected_fused_op in op_types) is expect_fused, op_types
    np.testing.assert_allclose(out_on, out_off, rtol=0, atol=0)


def test_triton_prism_tables_recognize_mm_and_addmm_epilogue():
    """Every Triton Prism table that names mm/addmm also recognizes mm_epilogue/addmm_epilogue."""
    from neurobrix.triton.prism import operand_rules, profiler, runtime_widths, work

    assert {"mm_epilogue", "addmm_epilogue"} <= runtime_widths.ATEN_AMP_FP16_OPS
    assert {"custom::mm_epilogue", "custom::addmm_epilogue"} <= work._PRODUCTS
    assert work.op_flops("custom::mm_epilogue", [[4, 16], [16, 8]], [[4, 8]], {}) == 2 * 32 * 16
    assert work.op_flops("custom::addmm_epilogue", [[8], [4, 16], [16, 8]], [[4, 8]], {}) == 2 * 32 * 16
    assert {"custom::mm_epilogue", "custom::addmm_epilogue"} <= operand_rules._PRODUCTS
    assert "custom::mm_epilogue" in profiler.IN_PLACE_WEIGHT_READERS
    assert "custom::addmm_epilogue" in profiler.IN_PLACE_WEIGHT_READERS
