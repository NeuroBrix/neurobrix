"""A Triton token table may live on another card (or on the host) than the caller's index tensor.

`triton/flow/table_gather.py:gather_rows` moves an index `Tensor` to the table's device via `to_device` (or
`to_host` for a host table) before `nbxtensor.nn.functional.embedding`, with zero copy when already co-located.
`TritonLMSession` delivers prompt and decode rows on `session.device_idx` under one rule, and multi-component Triton
flows (`vlm`, `audio_llm`, `next_token_diffusion`) align tensors before `cat`/`append`/`add`.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor import Device, Tensor
from neurobrix.core.runtime.lm_facts import TokenTable
from neurobrix.triton.flow import table_gather
from neurobrix.triton.flow.table_gather import TokenRows, align_to_device, gather_rows


class _CardTensor:
    """A minimal tensor double that tracks its device and copies without opening a GPU runtime."""

    def __init__(self, data, device: Device):
        self._arr = np.asarray(data)
        self._dev = device
        self.moves = []

    @property
    def device(self) -> Device:
        return self._dev

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self):
        return self._arr.ndim

    @property
    def dtype(self):
        return self._arr.dtype

    @property
    def nbx_dtype(self):
        return self._arr.dtype

    def numpy(self):
        return self._arr

    def contiguous(self):
        return self

    def narrow(self, dim: int, start: int, length: int):
        sl = [slice(None)] * self._arr.ndim
        sl[dim] = slice(start, start + length)
        return _CardTensor(self._arr[tuple(sl)], self._dev)

    def __getitem__(self, key):
        return _CardTensor(self._arr[key], self._dev)

    def __setitem__(self, key, value):
        if isinstance(value, _CardTensor) and value.device != self.device:
            raise RuntimeError(f"slice assign: dst is on {self.device} and src on {value.device}")
        self._arr[key] = value._arr if isinstance(value, _CardTensor) else value

    def to(self, target):
        if isinstance(target, (Device, str, int)):
            raise AssertionError("gather_rows must use to_device/to_host, never Tensor.to(<device>)")
        return _CardTensor(self._arr.astype(target, copy=False), self._dev)

    def to_device(self, device=0):
        idx = device.index if isinstance(device, Device) else int(device)
        if self._dev.kind != "cpu" and self._dev.index == idx:
            return self
        moved = _CardTensor(self._arr.copy(), Device("cuda", idx))
        self.moves.append(("to_device", idx))
        return moved

    def to_host(self, pinned: bool = False):
        if self._dev.kind == "cpu":
            return self
        moved = _CardTensor(self._arr.copy(), Device("cpu", 0))
        self.moves.append(("to_host", 0))
        return moved


def _strict_embedding(indices: _CardTensor, weight: _CardTensor) -> _CardTensor:
    if indices.device != weight.device:
        raise RuntimeError(
            f"embedding: indices is on {indices.device} and weight on {weight.device}; "
            "the operands of one call are on one device"
        )
    return _CardTensor(weight._arr[indices._arr], weight.device)


def _strict_cat(tensors, dim=0) -> _CardTensor:
    devs = {t.device for t in tensors}
    if len(devs) > 1:
        raise RuntimeError(f"cat: operands on different devices {sorted(str(d) for d in devs)}")
    return _CardTensor(np.concatenate([t._arr for t in tensors], axis=dim), tensors[0].device)


def _table_values() -> np.ndarray:
    return np.arange(8 * 4, dtype=np.float32).reshape(8, 4)


# ---- gather_rows & align_to_device ----------------------------------------------------------------------------------

def test_gather_rows_moves_index_tensor_to_table_card(monkeypatch):
    monkeypatch.setattr(table_gather, "Tensor", _CardTensor)
    monkeypatch.setattr(table_gather.nbxtensor.nn.functional, "embedding", _strict_embedding)
    table = _CardTensor(_table_values(), Device("cuda", 1))
    ids = _CardTensor(np.array([[3, 0, 5]], dtype=np.int64), Device("cuda", 0))

    rows = gather_rows(table, ids)

    assert rows.device == Device("cuda", 1)
    assert ids.moves == [("to_device", 1)]
    assert np.array_equal(rows.numpy(), _table_values()[[[3, 0, 5]]])


def test_gather_rows_moves_gpu_index_tensor_to_host_table(monkeypatch):
    monkeypatch.setattr(table_gather, "Tensor", _CardTensor)
    monkeypatch.setattr(table_gather.nbxtensor.nn.functional, "embedding", _strict_embedding)
    table = _CardTensor(_table_values(), Device("cpu", 0))
    ids = _CardTensor(np.array([[2, 6]], dtype=np.int64), Device("cuda", 0))

    rows = gather_rows(table, ids)

    assert rows.device == Device("cpu", 0)
    assert ids.moves == [("to_host", 0)]
    assert np.array_equal(rows.numpy(), _table_values()[[[2, 6]]])


def test_gather_rows_moves_host_index_tensor_to_table_card(monkeypatch):
    monkeypatch.setattr(table_gather, "Tensor", _CardTensor)
    monkeypatch.setattr(table_gather.nbxtensor.nn.functional, "embedding", _strict_embedding)
    table = _CardTensor(_table_values(), Device("cuda", 1))
    ids = _CardTensor(np.array([[1, 4]], dtype=np.int64), Device("cpu", 0))

    rows = gather_rows(table, ids)

    assert rows.device == Device("cuda", 1)
    assert ids.moves == [("to_device", 1)]
    assert np.array_equal(rows.numpy(), _table_values()[[[1, 4]]])


@pytest.mark.parametrize("dev", [Device("cuda", 0), Device("cpu", 0)])
def test_gather_rows_does_zero_copies_when_index_is_already_on_table_device(monkeypatch, dev):
    seen = []

    def record_embedding(indices, weight):
        seen.append(indices)
        return _strict_embedding(indices, weight)

    monkeypatch.setattr(table_gather, "Tensor", _CardTensor)
    monkeypatch.setattr(table_gather.nbxtensor.nn.functional, "embedding", record_embedding)
    table = _CardTensor(_table_values(), dev)
    ids = _CardTensor(np.array([[7, 1]], dtype=np.int64), dev)

    rows = gather_rows(table, ids)

    assert seen == [ids]
    assert ids.moves == []
    assert rows.device == dev
    assert np.array_equal(rows.numpy(), _table_values()[[[7, 1]]])


# ---- TritonLMSession: one rule for prompt and decode ----------------------------------------------------------------

def _make_session(monkeypatch, table_dev: Device, session_dev_idx: int = 0):
    from neurobrix.triton import session as sess_mod

    monkeypatch.setattr(table_gather, "Tensor", _CardTensor)
    monkeypatch.setattr(table_gather.nbxtensor.nn.functional, "embedding", _strict_embedding)
    monkeypatch.setattr(sess_mod._nbx_device, "select", lambda idx: None)
    monkeypatch.setattr(sess_mod._nbx_device, "select_for_launch", lambda idx: None)
    monkeypatch.setattr(sess_mod._nbx_device, "synchronize", lambda: None)
    class _SessionTensor(_CardTensor):
        @staticmethod
        def from_numpy(arr, device=None):
            return _CardTensor(arr, Device("cuda", session_dev_idx))
    monkeypatch.setattr(sess_mod, "Tensor", _CardTensor)
    monkeypatch.setattr(sess_mod.nt, "Tensor", _CardTensor)
    monkeypatch.setattr(_CardTensor, "from_numpy", _SessionTensor.from_numpy, raising=False)
    monkeypatch.setattr(sess_mod.nt, "cat", _strict_cat)

    table = _CardTensor(_table_values(), table_dev)
    handed = []

    class FakeExecutor:
        device = f"cuda:{session_dev_idx}"

        def held_weight(self, name):
            return table if name == "embed.weight" else None

        def run(self, run_inputs, skip_kills=False):
            handed.append(dict(run_inputs))
            emb = run_inputs.get("inputs_embeds")
            if emb is not None:
                return {"hidden": emb}
            ids_t = run_inputs["input_ids"]
            return {"hidden": _CardTensor(np.zeros((*ids_t.shape, 4), dtype=np.float32), ids_t.device)}

    executor = FakeExecutor()
    token_rows = TokenRows(SimpleNamespace(executors={"lm": executor}), pytest.fail, TokenTable("lm", "embed.weight", 1.0))
    session = sess_mod.TritonLMSession(
        executor=executor,
        kv_wrapper=None,
        hidden_dim=4,
        graph_inputs=["inputs_embeds", "position_ids"],
        uses_embeds=True,
        uses_absolute_position=True,
        device_idx=session_dev_idx,
        token_rows=token_rows,
    )
    return session, handed, table


def test_session_prefill_and_decode_deliver_rows_on_session_card_when_table_is_on_card_1(monkeypatch):
    session, handed, _ = _make_session(monkeypatch, table_dev=Device("cuda", 1), session_dev_idx=0)
    prompt_ids = _CardTensor(np.array([[1, 2, 3]], dtype=np.int64), Device("cuda", 0))

    # One-pass prefill
    h_pre = session.prefill(prompt_ids, batch_size=1)
    assert handed[-1]["inputs_embeds"].device == Device("cuda", 0)
    assert handed[-1]["position_ids"].device == Device("cuda", 0)
    assert session._accumulated_embeds.device == Device("cuda", 0)
    assert np.array_equal(h_pre.numpy(), _table_values()[[[1, 2, 3]]])

    # O(n) decode concatenates onto _accumulated_embeds on cuda:0
    next_id = _CardTensor(np.array([[4]], dtype=np.int64), Device("cuda", 0))
    h_dec = session.decode_step(next_id)
    assert handed[-1]["inputs_embeds"].device == Device("cuda", 0)
    assert np.array_equal(h_dec.numpy(), _table_values()[[[1, 2, 3, 4]]])

    # KV-cached decode_step (table on cuda:1, session on cuda:0)
    class FakeKV:
        def update_position_offset(self): pass
        def get_cache_len(self): return 4
        def set_decode_mode(self): pass
        def reset(self): pass

    session.kv_wrapper = FakeKV()
    h_kv = session.decode_step(_CardTensor(np.array([[5]], dtype=np.int64), Device("cuda", 0)))
    assert handed[-1]["inputs_embeds"].device == Device("cuda", 0)
    assert np.array_equal(h_kv.numpy(), _table_values()[[[5]]])


def test_session_chunked_prefill_gathers_on_card_1_and_delivers_on_card_0(monkeypatch):
    session, handed, _ = _make_session(monkeypatch, table_dev=Device("cuda", 1), session_dev_idx=0)

    class FakeCache:
        page_tokens = 2
        def truncate(self, n): pass

    class FakeKV:
        cache = FakeCache()
        masks = []
        def reset(self): pass
        def begin_chunk(self, s, real, whole_pages=True): pass
        def set_decode_mode(self): pass

    session.kv_wrapper = FakeKV()
    steps = list(session.prefill_chunk_steps([1, 2, 3, 4], batch_size=1, start=0, chunk=2))
    assert steps == [2, 4]
    assert len(handed) == 2
    assert all(inp["inputs_embeds"].device == Device("cuda", 0) for inp in handed)
    assert np.array_equal(handed[0]["inputs_embeds"].numpy(), _table_values()[[[1, 2]]])
    assert np.array_equal(handed[1]["inputs_embeds"].numpy(), _table_values()[[[3, 4]]])


def test_session_single_card_performs_no_extra_copy(monkeypatch):
    session, handed, _ = _make_session(monkeypatch, table_dev=Device("cuda", 0), session_dev_idx=0)
    prompt_ids = _CardTensor(np.array([[1, 2]], dtype=np.int64), Device("cuda", 0))

    session.prefill(prompt_ids, batch_size=1)
    assert prompt_ids.moves == []
    assert handed[-1]["inputs_embeds"].device == Device("cuda", 0)


# ---- Other Triton flow callers: VLM context assembly and buffer append across cards ---------------------------------

def test_vlm_context_of_and_buffer_append_align_cross_card_tensors(monkeypatch):
    from neurobrix.triton.flow import vlm as vlm_mod
    monkeypatch.setattr(table_gather, "Tensor", _CardTensor)

    monkeypatch.setattr(vlm_mod.nbxtensor, "cat", _strict_cat)
    monkeypatch.setattr(
        vlm_mod.nbxtensor, "zeros",
        lambda shape, dtype, device: _CardTensor(np.zeros(shape, dtype=dtype), device),
    )

    class FakeTurn:
        ids = [1, 99, 99, 2]
        def pieces(self):
            return [("text", 0, 1), ("image", 0, 2), ("text", 3, 4)]

    def fake_token_rows(nested_ids, dtype=None):
        return _CardTensor(_table_values()[np.asarray(nested_ids, dtype=np.int64)], Device("cuda", 1))

    image_vecs = _CardTensor(np.ones((1, 2, 4), dtype=np.float32) * 9.0, Device("cuda", 0))
    engine = object.__new__(vlm_mod.TritonVLMEngine)
    ctx_emb = engine._context_of(FakeTurn(), fake_token_rows, {"image": image_vecs}, np.float32)

    assert ctx_emb.device == Device("cuda", 1)
    assert ctx_emb.shape == (1, 4, 4)

    # Buffer living on cuda:0 receives a token_embed gathered on cuda:1
    buf = vlm_mod._ContextEmbedsBuffer(_CardTensor(np.zeros((1, 2, 4), dtype=np.float32), Device("cuda", 0)), max_tokens=2)
    tok_on_card_1 = fake_token_rows([[5]], dtype=np.float32)
    buf.append(tok_on_card_1)
    assert tok_on_card_1.moves == [("to_device", 0)]
    assert np.array_equal(buf.last().numpy(), _table_values()[[[5]]])


def test_align_to_device_is_identity_when_already_on_target_card(monkeypatch):
    monkeypatch.setattr(table_gather, "Tensor", _CardTensor)
    t = _CardTensor(np.ones((1, 4), dtype=np.float32), Device("cuda", 1))
    assert align_to_device(t, Device("cuda", 1)) is t
    assert t.moves == []


def test_gather_rows_handles_real_nbxtensor_cpu_tensor_without_copy(monkeypatch):
    seen = []

    def fake_embedding(indices, weight):
        seen.append((indices, weight))
        return Tensor.from_numpy(weight.numpy()[indices.numpy()], device="cpu")

    monkeypatch.setattr(table_gather.nbxtensor.nn.functional, "embedding", fake_embedding)
    table = Tensor.from_numpy(_table_values(), device="cpu")
    ids = Tensor.from_numpy(np.array([[2, 5]], dtype=np.int64), device="cpu")

    rows = gather_rows(table, ids)

    assert seen == [(ids, table)]
    assert rows.device == Device("cpu", 0)
    assert np.array_equal(rows.numpy(), _table_values()[[[2, 5]]])
