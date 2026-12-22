"""An encoder-decoder's logits are its declared head's, run on the decoder's last row alone, where the head lives; the
head is unloaded with the two other components. Both branches."""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.decoder_facts import decoding
from tests.unit.tokenizer_facts import runner


class _HostNBXTensor:
    """Host stand-in for Tensor supporting select, unsqueeze, contiguous, to, and numpy."""

    def __init__(self, arr, device_idx: int = 0):
        self._arr = np.asarray(arr)
        self.shape = self._arr.shape
        self.dtype = self._arr.dtype
        self._dtype = self._arr.dtype
        self._device_idx = device_idx
        self.device = SimpleNamespace(index=device_idx, kind="cpu" if device_idx == 0 else "cuda")
        self.ndim = self._arr.ndim

    @property
    def nbx_dtype(self):
        from nbxtensor.dtype import parse_dtype
        return parse_dtype(str(self._arr.dtype))

    def select(self, dim: int, idx: int):
        return _HostNBXTensor(np.take(self._arr, idx, axis=dim), device_idx=self._device_idx)

    def __getitem__(self, cut):
        return _HostNBXTensor(self._arr[cut], device_idx=self._device_idx)

    def is_contiguous(self) -> bool:
        return self._arr.flags["C_CONTIGUOUS"]

    def contiguous(self):
        return _HostNBXTensor(np.ascontiguousarray(self._arr), device_idx=self._device_idx)

    def to(self, *args, **kwargs):
        return _HostNBXTensor(self._arr.astype(np.float32), device_idx=self._device_idx)

    def numpy(self):
        return self._arr

    @classmethod
    def from_numpy(cls, arr):
        return cls(arr)


def _make_ctx(persistent=True, dtype=None):
    topology = decoding("encoder_decoder", "model.decoder", head="proj_out", components=("model.encoder",), audio={"stages": [
        {"component": "model.encoder", "execution": "forward"},
        {"component": "model.decoder", "execution": "autoregressive", "cross_attention_from": "model.encoder"}]})
    defaults = {
        "max_tokens": 3,
        "temperature": 0.0,
        "repetition_penalty": 1.0,
        "decoder_start_token_id": 50258,
        "suppress_tokens": [1350],
        "begin_suppress_tokens": [],
    }
    return SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, defaults=defaults),
        plan=SimpleNamespace(strategy="first"),
        executors={},
        modules={"tokenizer": runner(eos_token_id=50257)},
        persistent_mode=persistent,
        primary_device="cpu",
        compute_dtype={"proj_out": dtype}.__getitem__,
        variable_resolver=SimpleNamespace(resolved={}, resolve_all=lambda: {}),
    )


def test_pytorch_encoder_decoder_runs_head_component_proj_out(monkeypatch):
    torch = pytest.importorskip("torch")
    import neurobrix.pytorch.core.flow.encoder_decoder as flow
    import neurobrix.core.module.sampling_contract as rules

    monkeypatch.setattr(rules, "sampler_config", lambda *a, **k: {})
    monkeypatch.setattr(rules, "enforce_sampling_support", lambda *a, **k: None)
    monkeypatch.setattr(flow, "_effective_sampling", lambda ctx, d: ({}, set()))

    hidden_dim, vocab_size = 1280, 51866
    ctx = _make_ctx(dtype=torch.float32)
    loaded, head_calls = [], []

    class _HeadExec:
        _dtype_engine = SimpleNamespace(amp_enabled=True)
        dag = {"input_tensor_ids": ["input::input"]}

        def run(self, inputs):
            x = inputs["input"]
            head_calls.append(tuple(x.shape))
            logits = torch.full((1, 1, vocab_size), -10.0, dtype=torch.float32)
            # Pick token 1350 (suppressed -> must be ignored) and token 4242 (expected)
            logits[0, 0, 1350] = 99.0
            logits[0, 0, 4242 if len(head_calls) == 1 else 50257] = 50.0
            return {"aten._unsafe_view::0::out_0": logits}

    ctx.executors["model.decoder"] = SimpleNamespace(_weights={})
    ctx.executors["proj_out"] = _HeadExec()

    def execute_fn(comp, phase, t):
        assert comp == "model.decoder"
        # Decoder outputs hidden states [1, S, 1280], NOT vocab logits
        ctx.variable_resolver.resolved["model.decoder.output_0"] = torch.zeros((1, 2, hidden_dim))

    engine = flow.EncoderDecoderEngine(
        ctx, execute_fn, None, lambda n: loaded.append(n), lambda n: None,
    )
    monkeypatch.setattr(engine, "_decoder_kv_wrapper", lambda *a: None)
    all_ids, all_texts = [], []
    engine._decode_one_window("model.decoder", ctx.pkg.defaults, all_ids, all_texts)

    assert "proj_out" in loaded
    assert head_calls == [(1, 1, hidden_dim), (1, 1, hidden_dim)]
    assert all_ids == [50258, 4242, 50257]


def test_triton_encoder_decoder_runs_head_component_proj_out_and_transfers_device(monkeypatch):
    import neurobrix.triton.flow.encoder_decoder as flow
    import neurobrix.triton.flow.logits_head as logits_head
    import neurobrix.core.module.sampling_contract as rules

    monkeypatch.setattr(rules, "sampler_config", lambda *a, **k: {})
    monkeypatch.setattr(rules, "enforce_sampling_support", lambda *a, **k: None)
    monkeypatch.setattr(flow, "_effective_sampling", lambda ctx, d: ({}, set()))
    monkeypatch.setattr(flow, "Tensor", _HostNBXTensor)
    monkeypatch.setattr(flow._nbx_device, "select", lambda idx: None)
    transfers = []
    monkeypatch.setattr(
        logits_head, "transfer_tensor",
        lambda t, dev: (transfers.append(dev), _HostNBXTensor(t.numpy(), device_idx=dev))[1],
    )

    hidden_dim, vocab_size = 1280, 51866
    ctx = _make_ctx()
    ctx.primary_device = "cuda:0"
    loaded, head_calls = [], []

    class _HeadExec:
        device = "cuda:1"
        _dtype_engine = SimpleNamespace(amp_enabled=True)
        dag = {"input_tensor_ids": ["input::input"]}

        def run(self, inputs):
            x = inputs["input"]
            assert x._device_idx == 1
            head_calls.append(tuple(x.shape))
            arr = np.full((1, 1, vocab_size), -10.0, dtype=np.float32)
            arr[0, 0, 1350] = 99.0
            arr[0, 0, 4242 if len(head_calls) == 1 else 50257] = 50.0
            return {"aten._unsafe_view::0::out_0": _HostNBXTensor(arr, device_idx=1)}

    ctx.executors["model.decoder"] = SimpleNamespace(_weights={})
    ctx.executors["proj_out"] = _HeadExec()

    def execute_fn(comp, phase, t):
        assert comp == "model.decoder"
        ctx.variable_resolver.resolved["model.decoder.output_0"] = _HostNBXTensor(
            np.zeros((1, 2, hidden_dim), dtype=np.float16), device_idx=0
        )

    engine = flow.TritonEncoderDecoderEngine(
        ctx, execute_fn, None, lambda n: loaded.append(n), lambda n: None,
    )
    monkeypatch.setattr(engine, "_decoder_kv_interceptor", lambda *a: None)
    all_ids, all_texts = [], []
    engine._decode_one_window("model.decoder", ctx.pkg.defaults, all_ids, all_texts)

    assert "proj_out" in loaded
    assert transfers == [1, 1]
    assert head_calls == [(1, 1, hidden_dim), (1, 1, hidden_dim)]
    assert all_ids == [50258, 4242, 50257]


def test_execute_unloads_head_component_when_non_persistent(monkeypatch):
    torch = pytest.importorskip("torch")
    import neurobrix.pytorch.core.flow.encoder_decoder as core_flow
    import neurobrix.triton.flow.encoder_decoder as triton_flow
    import neurobrix.pytorch.core.flow.audio_utils as audio_utils
    import neurobrix.triton.audio_frontend as audio_frontend

    monkeypatch.setattr(audio_utils, "preprocess_audio_input", lambda *a: None)
    monkeypatch.setattr(audio_utils, "postprocess_text_output", lambda *a: None)
    monkeypatch.setattr(core_flow, "release_flow_memory", lambda *a: None)
    monkeypatch.setattr(audio_frontend, "preprocess_audio_input_np", lambda *a: None)
    monkeypatch.setattr(audio_frontend, "postprocess_text_output_np", lambda *a: None)
    monkeypatch.setattr(triton_flow, "release_flow_memory", lambda *a: None)

    for is_triton in (False, True):
        ctx = _make_ctx(persistent=False)
        ctx.variable_resolver.resolved["global.input_features"] = np.zeros((1, 128, 3000), dtype=np.float32)
        ctx.executors = {"model.encoder": SimpleNamespace(), "model.decoder": SimpleNamespace(), "proj_out": SimpleNamespace()}
        unloaded = []
        if is_triton:
            eng = triton_flow.TritonEncoderDecoderEngine(
                ctx, lambda *a: None, None, lambda n: None, lambda n: unloaded.append(n)
            )
            monkeypatch.setattr(eng, "_get_component_output", lambda *a: None, raising=False)
        else:
            eng = core_flow.EncoderDecoderEngine(
                ctx, lambda *a: None, None, lambda n: None, lambda n: unloaded.append(n)
            )
            ctx.variable_resolver.resolved["model.encoder.output_0"] = torch.zeros((1, 10, 1280))
        monkeypatch.setattr(eng, "_decode_one_window", lambda *a, **k: None)
        eng.execute()
        assert unloaded == ["model.encoder", "model.decoder", "proj_out"]
