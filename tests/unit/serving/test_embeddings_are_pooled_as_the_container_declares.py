"""/v1/embeddings and the embedding family (point 9b, route B validated by the owner 2026-11-09 21:25): the vectors are
the flow's hidden states pooled as the CONTAINER declares (runtime/defaults.json `embedding`), on a fake graph — no
catalogue model is an embedding model yet, and no embedding is derived from a chat model.

What this test would do if the code were wrong: a pooling the engine chose (red: the declaration refused when absent), a
dimension not the container's (red), base64 not the float vector's bytes (red), `dimensions` truncating silently (red),
token-id input accepted (red), a chat family served embeddings (red), a torch tensor (compiled engine) misread (red),
a hidden state left on the accelerator (either engine, any half dtype) not read back to the host (red)."""
from __future__ import annotations

import base64
import struct
import types

import numpy as np
import pytest

from nbxtensor.ops.embedding_pool import l2_normalize, pool_hidden
from neurobrix.core.runtime import output_dispatch as D
from neurobrix.pytorch.core.runtime import output_dispatch as D_PYTORCH   # torch tensors: the PyTorch branch's boundary
from neurobrix.triton.core.runtime import output_dispatch as D_TRITON     # library tensors: the Triton branch's boundary

HIDDEN = np.random.default_rng(5).standard_normal((1, 4, 3)).astype(np.float32)
MASK = np.array([[1, 1, 1, 0]], dtype=np.int64)


def _executor(decl):
    return types.SimpleNamespace(pkg=types.SimpleNamespace(defaults={"embedding": decl} if decl is not None else {}))


DECL = {"output": "encoder.last_hidden_state", "mask": "global.attention_mask", "pooling": "mean", "normalize": True,
        "dimension": 3}


@pytest.mark.parametrize("pooling", ["mean", "cls", "last"])
def test_the_container_s_pooling_is_applied(pooling):
    out = D.extract_embeddings({DECL["output"]: HIDDEN, DECL["mask"]: MASK}, _executor({**DECL, "pooling": pooling}))
    assert np.allclose(out["embeddings"], l2_normalize(pool_hidden(HIDDEN, MASK, pooling)))
    assert out["dimension"] == 3 and out["tokens"] == 3


def test_a_torch_hidden_state_is_read_as_the_compiled_engine_leaves_it():
    torch = pytest.importorskip("torch")
    out = D_PYTORCH.extract_embeddings({DECL["output"]: torch.from_numpy(HIDDEN).to(torch.bfloat16),
                                DECL["mask"]: torch.from_numpy(MASK)}, _executor(DECL))
    want = l2_normalize(pool_hidden(torch.from_numpy(HIDDEN).to(torch.bfloat16).float().numpy(), MASK, "mean"))
    assert np.allclose(out["embeddings"], want)


@pytest.mark.parametrize("decl, outputs, match", [
    (None, {DECL["output"]: HIDDEN}, "declares no"),
    ({**DECL, "dimension": 4}, {DECL["output"]: HIDDEN, DECL["mask"]: MASK}, "not \\[B, T, 4\\]"),
    (DECL, {"other": HIDDEN}, "left no"),
])
def test_refused_by_name(decl, outputs, match):
    with pytest.raises(RuntimeError, match=match):
        D.extract_embeddings(outputs, _executor(decl))


def _door(monkeypatch, family="embedding", result=None):
    from neurobrix.serving.openai_api import routes
    engine = types.SimpleNamespace(family=family)
    daemon = types.SimpleNamespace(_engine=engine, served_name=lambda: "org/emb",
                                   _call_engine=lambda method, params: dict(result))
    monkeypatch.setattr(routes, "_run", lambda door, handler, method, work, deliver=None: (None, work()))
    return routes, types.SimpleNamespace(daemon=daemon)


RESULT = {"embeddings": [[0.6, 0.8, 0.0]], "dimension": 3, "tokens": 2}


def test_the_route_answers_in_openai_s_shape_and_base64_is_the_float_bytes(monkeypatch):
    routes, door = _door(monkeypatch, result=RESULT)
    out = routes.embeddings(door, None, {"model": "org/emb", "input": ["a", "b"]})
    assert out["object"] == "list" and [d["index"] for d in out["data"]] == [0, 1]
    assert out["data"][0] == {"object": "embedding", "index": 0, "embedding": [0.6, 0.8, 0.0]}
    assert out["usage"] == {"prompt_tokens": 4, "total_tokens": 4}
    b64 = routes.embeddings(door, None, {"model": "org/emb", "input": "a", "encoding_format": "base64"})
    raw = base64.b64decode(b64["data"][0]["embedding"])
    assert np.allclose(struct.unpack("<3f", raw), [0.6, 0.8, 0.0])


@pytest.mark.parametrize("body, param", [({"input": [1, 2, 3]}, "input"), ({"input": ""}, "input"),
                                         ({"input": "a", "dimensions": 2}, "dimensions"),
                                         ({"input": "a", "encoding_format": "int8"}, "encoding_format")])
def test_the_route_refuses_by_name(monkeypatch, body, param):
    from neurobrix.serving.openai_api import errors
    routes, door = _door(monkeypatch, result=RESULT)
    with pytest.raises(errors.ApiError) as e:
        routes.embeddings(door, None, {"model": "org/emb", **body})
    assert e.value.status == 400 and getattr(e.value, "param", None) == param


def test_a_chat_family_is_not_served_embeddings(monkeypatch):
    from neurobrix.serving.openai_api import errors
    routes, door = _door(monkeypatch, family="llm", result=RESULT)
    with pytest.raises(errors.ApiError) as e:
        routes.embeddings(door, None, {"model": "org/emb", "input": "a"})
    assert "declares no embedding output" in str(e.value)


def test_a_run_against_the_daemon_writes_the_vectors_where_it_asked(tmp_path):
    """`neurobrix run --output f.json` against a daemon serving an embedding model: the daemon writes the answer there
    (a result without `outputs` was never written: the warm run printed nothing). Red if no file."""
    import json as _json
    from neurobrix.serving.server import ServingDaemon
    d = object.__new__(ServingDaemon)
    d._engine = types.SimpleNamespace(family="embedding", generate=lambda **kw: dict(RESULT))
    out = d._call_engine("generate", {"prompt": "a", "output_path": str(tmp_path / "v.json")})
    assert out["output_path"] == str(tmp_path / "v.json")
    assert _json.loads((tmp_path / "v.json").read_text())["embeddings"] == RESULT["embeddings"]


DEVICE_HIDDEN = np.random.default_rng(7).standard_normal((2, 5, 64)).astype(np.float32)
DEVICE_MASK = np.array([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1]], dtype=np.int64)          # right and left padding
DEVICE_DECL = {**DECL, "dimension": 64}
ROUNDING = {"float32": 0.0, "float16": 2.0 ** -11, "bfloat16": 2.0 ** -8}           # half an ulp at 1, relative


def _pooled(hidden, mask, kind, branch):
    out = branch.extract_embeddings({DECL["output"]: hidden, DECL["mask"]: mask}, _executor({**DEVICE_DECL, "pooling": kind}))
    return np.asarray(out["embeddings"])


@pytest.mark.parametrize("dtype", sorted(ROUNDING))
@pytest.mark.parametrize("kind", ["mean", "cls", "last"])
def test_a_hidden_state_left_on_the_accelerator_by_the_compiled_engine_is_read_back(dtype, kind):
    """The compiled engine leaves its hidden state on the device (CUDA, Apple MPS) in the model's dtype: it is read back
    to the host before pooling (red: a device tensor handed to numpy, a half dtype misread)."""
    torch = pytest.importorskip("torch")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    if device is None:                               # only a machine without an accelerator skips; any other error fails
        pytest.skip("no torch accelerator on this machine")
    t = torch.from_numpy(DEVICE_HIDDEN).to(device, getattr(torch, dtype))
    want = l2_normalize(pool_hidden(t.float().cpu().numpy(), DEVICE_MASK, kind))
    assert np.allclose(_pooled(t, torch.from_numpy(DEVICE_MASK).to(device), kind, D_PYTORCH), want, rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype", sorted(ROUNDING))
@pytest.mark.parametrize("kind", ["mean", "cls", "last"])
def test_a_hidden_state_left_on_the_accelerator_by_the_triton_engine_is_read_back(dtype, kind):
    """The Triton engine leaves an NBXTensor on the device (CUDA, Metal) in the model's dtype: read back within that
    dtype's own rounding of the values, then pooled (red: a device tensor read as an array, a half dtype misread)."""
    from nbxtensor.dtype.nbx_dtype import NBXDtype
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.tensor import NBXTensor
    if DeviceAllocator.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")
    x = NBXTensor.from_numpy(DEVICE_HIDDEN).to(device="cuda:0").to(dtype=getattr(NBXDtype, dtype))
    host = D_TRITON.final_as_array(x, None)
    assert np.all(np.abs(host - DEVICE_HIDDEN) <= ROUNDING[dtype] * np.abs(DEVICE_HIDDEN))
    mask = NBXTensor.from_numpy(DEVICE_MASK.astype(np.float32)).to(device="cuda:0")
    assert np.allclose(_pooled(x, mask, kind, D_TRITON), l2_normalize(pool_hidden(host, DEVICE_MASK, kind)), rtol=0, atol=1e-6)
