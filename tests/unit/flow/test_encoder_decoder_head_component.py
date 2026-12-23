"""The encoder-decoder flow of each branch, whole: the recording's window reaches the encoder, the decoder is fed its
prompt and then one token at a time, its declared head gives the logits of the rows read alone where the head lives, a
retry draws on the branch's own stream, and the three components are unloaded. No card."""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.decoder_facts import decoding
from tests.unit.transcription_facts import EN, ENCODED, EOS, SOT, STAMP, TRANSCRIBE, Words, declared, row, sound

WIDTH = 8
START = [SOT, EN, TRANSCRIBE]
SAID = [STAMP, 7, 4, 11, STAMP + 60]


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


class _Cache:
    """A decoder cache that counts what the step protocol asks of it."""

    def __init__(self):
        self.offsets = self.decode = 0

    def update_position_offset(self):
        self.offsets += 1

    def set_decode_mode(self, **_):
        self.decode += 1


def _flow(branch, monkeypatch, attempts, *, cached=True, persistent=False, content=2000, asked=None, dtype="float32"):
    """(the branch's engine on a made-up model, what it was seen doing)."""
    from neurobrix.core.module.audio import mel_dsp
    seen = SimpleNamespace(loaded=[], unloaded=[], fed=[], heads=[], places=[], windows=[], moved=[], caches=[], released=[])
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        import neurobrix.pytorch.core.flow.encoder_decoder as flow
        engine_type, make, device = flow.EncoderDecoderEngine, torch.from_numpy, "cpu"
        width = getattr(torch, dtype)
    else:
        import neurobrix.triton.flow.encoder_decoder as flow
        import neurobrix.triton.flow.logits_head as logits_head
        engine_type, make, device, width = flow.TritonEncoderDecoderEngine, _HostNBXTensor, "cuda:0", None
        monkeypatch.setattr(flow, "Tensor", _HostNBXTensor)
        monkeypatch.setattr(flow._nbx_device, "select", lambda index: None)
        monkeypatch.setattr(logits_head, "transfer_tensor",
                            lambda t, to: (seen.moved.append(to), _HostNBXTensor(t.numpy(), device_idx=to))[1])
    host = lambda t: np.asarray(t.numpy() if hasattr(t, "numpy") else t)
    monkeypatch.setattr(flow, "release_flow_memory", seen.released.append)
    heard = sound(content)
    monkeypatch.setattr(mel_dsp, "audio_front_end", lambda folder: {"type": "whisper_mel"})
    monkeypatch.setattr(mel_dsp, "whisper_sound", lambda path, front: heard)
    monkeypatch.setattr("neurobrix.core.flow.audio_utils.model_config_path", lambda nbx: nbx)

    def open_cache(ctx, decoder, positions):
        seen.caches.append((decoder, positions))
        seen.fed.append([])
        seen.cache = _Cache() if cached else None
        return seen.cache
    monkeypatch.setattr(flow, "open_decoder_cache", open_cache)
    stages = [{"component": "model.encoder", "execution": "forward"},
              {"component": "model.decoder", "execution": "autoregressive"}]
    topology = decoding("encoder_decoder", "model.decoder", head="proj_out", components=("model.encoder",),
                        audio={"input": {"variable": "global.input_features"}, "stages": stages})
    resolved = {"global.audio_path": "a.wav", **(asked or {})}

    class Head:
        device = "cuda:1"
        _dtype_engine = SimpleNamespace(amp_enabled=True)
        dag = {"input_tensor_ids": ["input::input"]}

        def run(self, inputs):
            seen.heads.append(tuple(inputs["input"].shape))
            place = int(host(inputs["input"])[0, 0, 0])                       # the row carries its position
            seen.places.append(place)
            said = attempts[len(seen.fed) - 1]
            step = place - (seen.prompt - 1)
            token = said[step] if 0 <= step < len(said) else EOS
            return {"logits": make(row(*(token if isinstance(token, tuple) else (token,)))[None, None])}

    def execute(component, phase, _):
        if component == "model.encoder":
            seen.windows.append(host(resolved["global.input_features"]))
            resolved["model.encoder.output_0"] = make(np.zeros((1, ENCODED, WIDTH), np.float32))
            return
        ids = host(resolved["global.input_ids"])
        assert resolved["input_ids"] is resolved["global.input_ids"] and ids.dtype == np.int64
        fed = seen.fed[-1]
        fed.append(ids[0].tolist())
        if len(fed) == 1:
            seen.prompt = len(fed[0])
        last = sum(map(len, fed)) if cached else len(fed[-1])
        places = np.arange(last - ids.shape[1], last, dtype=np.float32)
        resolved["model.decoder.output_0"] = make(np.repeat(places[None, :, None], WIDTH, axis=2))

    executor = SimpleNamespace(_dag=None, _weights={})
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, defaults=declared()), plan=SimpleNamespace(), nbx_path_str="m",
        executors={"model.encoder": executor, "model.decoder": executor, "proj_out": Head()},
        modules={"tokenizer": Words()}, persistent_mode=persistent, primary_device=device,
        compute_dtype=lambda component: width,
        variable_resolver=SimpleNamespace(resolved=resolved, resolve_all=lambda: dict(resolved),
                                          get=lambda name, default=None: resolved.get(name, default)))
    return engine_type(ctx, execute, None, seen.loaded.append, seen.unloaded.append), seen


BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])


@BRANCHES
def test_a_recording_is_written_by_the_declared_components(branch, monkeypatch):
    engine, seen = _flow(branch, monkeypatch, [SAID])
    out = engine.execute()
    assert out["global.generated_token_ids"] == SAID and out["global.transcription"] == "hel"
    assert seen.fed == [[START, *([t] for t in SAID)]]                        # the prompt whole, then one token a step
    assert (seen.cache.offsets, seen.cache.decode) == (len(SAID), 1)
    assert seen.heads == [(1, 1, WIDTH)] * (2 + len(SAID)), "a head run on more rows than are read"
    assert seen.places == [0, 2, 3, 4, 5, 6, 7], "silence is read where the text starts, then the last row"
    assert seen.moved == ([1] * len(seen.heads) if branch == "triton" else [])
    assert seen.caches == [("model.decoder", 448)]
    (window,) = seen.windows
    assert window.shape == (1, 4, 3000) and window.dtype == np.float32
    assert np.array_equal(window[0, :, :2000], sound(2000)["mel"][:, :2000]) and not window[0, :, 2000:].any()
    assert seen.unloaded == ["model.encoder", "model.decoder", "proj_out"] and len(seen.released) == 1


@BRANCHES
def test_a_row_is_read_back_in_float32(branch, monkeypatch):
    engine, _ = _flow(branch, monkeypatch, [SAID])
    values = np.array([[[0.1, 70000.0]]], dtype=np.float32)
    if branch == "pytorch":
        import torch
        got = engine._row(torch.from_numpy(values))
    else:
        got = engine._row(_HostNBXTensor(values))
    assert got.dtype == np.float32 and np.array_equal(got, values[0, 0])


@BRANCHES
def test_the_encoder_is_the_forward_stage_wherever_it_stands(branch, monkeypatch):
    engine, seen = _flow(branch, monkeypatch, [SAID])
    engine.ctx.pkg.topology["flow"]["audio"]["stages"].reverse()
    assert engine.execute()["global.generated_token_ids"] == SAID


@BRANCHES
def test_a_warm_model_keeps_its_components(branch, monkeypatch):
    engine, seen = _flow(branch, monkeypatch, [SAID], persistent=True)
    engine.execute()
    assert seen.unloaded == [] and seen.released == []


@BRANCHES
def test_without_a_cache_every_step_reads_the_whole_sequence(branch, monkeypatch):
    engine, seen = _flow(branch, monkeypatch, [SAID], cached=False)
    assert engine.execute()["global.generated_token_ids"] == SAID
    assert seen.fed == [[START + SAID[:i] for i in range(len(SAID) + 1)]]


@BRANCHES
def test_a_missed_window_opens_the_decoder_again_and_draws(branch, monkeypatch):
    engine, seen = _flow(branch, monkeypatch, [[STAMP, *[1] * 80], SAID])
    drawn = []
    draw = engine.draw
    monkeypatch.setattr(engine, "draw", lambda values, t: drawn.append((values.dtype, t)) or draw(values, t))
    assert engine.execute()["global.generated_token_ids"] == SAID             # thirty apart: the draw is the argmax
    assert set(drawn) == {(np.dtype(np.float32), 0.2)} and len(seen.caches) == 2 and len(seen.windows) == 1


@BRANCHES
def test_the_options_of_the_request_reach_the_decoder(branch, monkeypatch):
    engine, seen = _flow(branch, monkeypatch, [SAID], asked={
        "global.language": "fr", "global.task": "translate", "global.prompt": "ab", "global.temperature": 0.0})
    from tests.unit.transcription_facts import FR, PREVIOUS, TRANSLATE
    engine.execute()
    assert seen.fed[0][0] == [PREVIOUS, 40, 0, 1, SOT, FR, TRANSLATE] and engine._rules.temperatures == (0.0,)


@BRANCHES
def test_a_front_end_that_makes_no_window_is_refused(branch, monkeypatch):
    from neurobrix.core.module.audio import mel_dsp
    engine, _ = _flow(branch, monkeypatch, [SAID])
    monkeypatch.setattr(mel_dsp, "audio_front_end", lambda folder: {"type": "nemo_mel"})
    with pytest.raises(RuntimeError, match="nemo_mel"):
        engine.execute()


@BRANCHES
def test_a_stage_that_does_not_say_how_it_runs_is_refused(branch, monkeypatch):
    from neurobrix.core.config.container_contract import ContractRefusal
    engine, _ = _flow(branch, monkeypatch, [SAID])
    del engine.ctx.pkg.topology["flow"]["audio"]["stages"][1]["execution"]
    with pytest.raises(ContractRefusal, match="execution"):
        engine.execute()


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_plan_leaves_room_for_the_text_carried_between_windows(branch):
    import importlib
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver
    engine = object.__new__(solver)
    assert engine._effective_prompt_margin(None, declared()) == 1 + 223 + 1 + 3
    assert engine._effective_prompt_margin(None, {"prompt_margin": 40}) == 40
