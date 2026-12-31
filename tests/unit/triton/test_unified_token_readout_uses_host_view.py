"""The Triton decode loop reads its drawn tokens and logits rows in place where the host reads the tensor's memory.

On CPU and on Apple Metal (shared storage, `launch_facts()["host_reads_device_address"]` true) a contiguous tensor is
read through `Tensor.host_view()`: the array shares the tensor's bytes, nothing is copied. A non-contiguous view, or a
device whose memory the host cannot address (a discrete card), is read through the standard copy (`numpy()` /
`item()`), and `HostViewRefused` is never raised. bfloat16 has no numpy type: its scalar is decoded by `item()`.

The cpu cases run on a host with no card; the metal cases run where an Apple GPU answers.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor import DType, Tensor

import neurobrix.triton.samplers as samplers
from neurobrix.triton.samplers import CombinedSampler, read_host_array, read_scalar_int, sample_next_id


def _card():
    """The card a decode step computes on here (an Apple GPU or a CUDA card), or None on a host without one."""
    for device in ("metal:0", "cuda:0"):
        try:
            Tensor.from_numpy(np.zeros(1, dtype=np.float32), device=device)
            return device
        except Exception:
            continue
    return None


CARD = _card()
_NEEDS_CARD = pytest.mark.skipif(CARD is None, reason="the Triton sampler computes on a card; none here")
DEVICES = ["cpu", pytest.param(CARD or "card", marks=_NEEDS_CARD)]
COMPUTE = [pytest.param(CARD or "card", marks=_NEEDS_CARD)]


def _in_place(device) -> bool:
    """Whether the host reads a contiguous tensor of `device` in place: always on cpu, on a card by its launch fact
    (true on Apple shared storage, false on a discrete card)."""
    return samplers.reads_in_place(Tensor.from_numpy(np.zeros(1, dtype=np.float32), device=device))


@pytest.fixture
def reads(monkeypatch):
    """Counts the in-place reads and the copies the code under test makes."""
    count = {"host_view": 0, "numpy": 0, "item": 0}
    real = {name: getattr(Tensor, name) for name in count}

    def wrap(name):
        def counted(self, *a, **k):
            count[name] += 1
            return real[name](self, *a, **k)
        return counted

    for name in count:
        monkeypatch.setattr(Tensor, name, wrap(name))
    return count


@pytest.mark.parametrize("device", DEVICES)
def test_a_contiguous_tensor_is_read_in_place(device, reads):
    t = Tensor.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4), device=device)
    in_place = _in_place(device)
    arr = read_host_array(t)
    if in_place:
        assert reads == {"host_view": 1, "numpy": 0, "item": 0}
        assert np.shares_memory(arr, t.host_view())
    else:
        assert reads == {"host_view": 0, "numpy": 1, "item": 0}
    assert arr.tolist() == np.arange(12, dtype=np.float32).reshape(3, 4).tolist()


@pytest.mark.parametrize("device", DEVICES)
def test_a_drawn_token_is_read_in_place(device, reads):
    t = Tensor.from_numpy(np.array([[7]], dtype=np.int64), device=device)
    in_place = _in_place(device)
    assert read_scalar_int(t) == 7
    assert reads == ({"host_view": 1, "numpy": 0, "item": 0} if in_place else {"host_view": 0, "numpy": 0, "item": 1})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cut", ["transpose", "select"])
def test_a_non_contiguous_view_is_copied_without_a_refusal(device, cut, reads):
    base = np.arange(12, dtype=np.float32).reshape(3, 4)
    t = Tensor.from_numpy(base, device=device)
    view = t.transpose(0, 1) if cut == "transpose" else t.select(1, 2)
    want = base.T if cut == "transpose" else base[:, 2]
    assert not view.is_contiguous()
    arr = read_host_array(view)
    assert reads["host_view"] == 0 and reads["numpy"] == 1
    assert arr.tolist() == want.tolist()
    scalar_view = Tensor.from_numpy(np.array([[1, 2], [3, 4]], dtype=np.int64), device=device).transpose(0, 1)
    assert read_scalar_int(scalar_view.select(0, 1).select(0, 0)) == 2


@pytest.mark.parametrize("device", COMPUTE)
def test_a_bfloat16_scalar_is_decoded_by_item(device, reads):
    t = Tensor.from_numpy(np.array([5.0], dtype=np.float32), device=device).to(DType.bfloat16)
    assert read_scalar_int(t) == 5
    assert reads["item"] == 1 and reads["host_view"] == 0


class _DiscreteCardTensor:
    """A contiguous tensor on a card whose memory the host does not address: host_view would refuse it."""
    device = SimpleNamespace(kind="cuda")
    nbx_dtype = DType.int64

    def __init__(self, values):
        self._values = np.asarray(values)
        self.copies = 0

    def is_contiguous(self):
        return True

    def numel(self):
        return int(self._values.size)

    def host_view(self):
        raise AssertionError("host_view called where the host cannot read the card's memory")

    def numpy(self):
        self.copies += 1
        return self._values.copy()

    def item(self):
        self.copies += 1
        return self._values.reshape(-1)[0].item()


def test_a_bfloat16_scalar_is_routed_to_item_on_any_host():
    """bfloat16 has no numpy type (host_view gives raw 2-byte words): its one element goes to item() even on cpu."""
    t = _DiscreteCardTensor([5])
    t.device, t.nbx_dtype = SimpleNamespace(kind="cpu"), DType.bfloat16
    t.host_view = lambda: (_ for _ in ()).throw(AssertionError("a bfloat16 scalar read as raw words"))
    assert read_scalar_int(t) == 5 and t.copies == 1


def test_a_card_the_host_cannot_address_is_read_by_the_standard_copy(monkeypatch):
    facts = {"host_reads_device_address": {"value": False}}
    monkeypatch.setattr(samplers, "launch_facts", lambda *a, **k: facts)
    t = _DiscreteCardTensor([[3, 4]])
    assert read_host_array(t).tolist() == [[3, 4]]
    assert read_scalar_int(_DiscreteCardTensor([9])) == 9
    assert t.copies == 1


def test_a_card_the_host_addresses_is_read_in_place(monkeypatch, reads):
    """The fact decides, not the device name: a non-cpu tensor is read in place when the host reads its memory."""
    facts = {"host_reads_device_address": {"value": True}}
    monkeypatch.setattr(samplers, "launch_facts", lambda *a, **k: facts)
    t = Tensor.from_numpy(np.array([[3, 4]], dtype=np.int64), device="cpu")
    monkeypatch.setattr(Tensor, "device", property(lambda self: SimpleNamespace(kind="cuda")))
    assert read_host_array(t).tolist() == [[3, 4]]
    assert reads["host_view"] == 1 and reads["numpy"] == 0


def test_an_object_that_is_not_an_nbxtensor_tensor_is_read_by_the_copy(monkeypatch):
    """Only an nbxtensor Tensor owns a host view: any other object is copied, even where the host reads the card."""
    facts = {"host_reads_device_address": {"value": True}}
    monkeypatch.setattr(samplers, "launch_facts", lambda *a, **k: facts)
    t = _DiscreteCardTensor([[3, 4]])
    assert read_host_array(t).tolist() == [[3, 4]]
    assert read_scalar_int(_DiscreteCardTensor([9])) == 9
    assert t.copies == 1


def _greedy(temperature=0.0, presence=0.0):
    return CombinedSampler({"temperature": temperature, "top_p": 1.0, "top_k": 0, "min_tokens_to_keep": 1,
                            "repetition_penalty": 1.0, "presence_penalty": presence})


def _logits(device, hot=5, vocab=16, ndim=2):
    row = np.zeros((1, vocab), dtype=np.float32)
    row[0, hot] = 10.0
    if ndim == 3:
        row = row.reshape(1, 1, vocab)
    return Tensor.from_numpy(row, device=device)


@pytest.mark.parametrize("device", COMPUTE)
def test_the_sampler_path_reads_its_token_in_place(device, reads):
    assert sample_next_id(_greedy(), _logits(device, hot=11, ndim=3), None) == 11
    assert (reads["host_view"] >= 1) if _in_place(device) else (reads["host_view"] == 0)


@pytest.mark.parametrize("device", COMPUTE)
def test_the_presence_penalty_reads_its_generated_ids_in_place(device, reads):
    logits = _logits(device, hot=4)
    gen = Tensor.from_numpy(np.array([4, 4], dtype=np.int64), device=device)
    out = samplers.apply_presence_penalty(logits, gen, 20.0)
    assert (reads["host_view"] >= 1 and reads["numpy"] == 0) if _in_place(device) else (reads["host_view"] == 0)
    assert read_host_array(out)[0, 4] < 0


@pytest.mark.parametrize("device", COMPUTE)
def test_the_generator_step_reads_its_token_and_its_diagnostic_row_in_place(device, reads, tmp_path, monkeypatch):
    from neurobrix.triton.generator import TritonGenerator
    topk = tmp_path / "topk.jsonl"
    monkeypatch.setenv("NBX_DECODE_TOPK", str(topk))
    gen = TritonGenerator({"max_tokens": 4, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
                           "repetition_penalty": 1.0, "eos_token_id": None})
    _, done = gen.step(_logits(device, hot=9), 0)
    assert gen._state.generated_tokens == [9] and not done
    assert (reads["host_view"] >= 2 and reads["numpy"] == 0) if _in_place(device) else (reads["host_view"] == 0)
    assert json.loads(topk.read_text().splitlines()[0])["ids"][0] == 9


@pytest.mark.parametrize("device", DEVICES)
def test_the_flow_reads_ids_tokens_and_logits_in_place(device, reads, tmp_path):
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler, _dump_first_logits
    from neurobrix.triton.flow.ngram_speculative import _token_id
    ids = Tensor.from_numpy(np.array([[1, 2, 3]], dtype=np.int64), device=device)
    assert [int(i) for i in TritonAutoregressiveHandler._read_ids_to_list(None, ids)] == [1, 2, 3]
    assert _token_id(Tensor.from_numpy(np.array([[6]], dtype=np.int64), device=device)) == 6
    dump = tmp_path / "logits.json"
    _dump_first_logits(_logits(device, hot=3, ndim=3), str(dump))
    assert (reads["host_view"] == 3 and reads["numpy"] == 0) if _in_place(device) else (reads["host_view"] == 0)
    assert dump.exists()
