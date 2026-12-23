"""The NeMo mel (Parakeet, Canary) reads every value from its container and computes what NeMo's
FilterbankFeatures computes at inference (contract 2.5, amendments 9 and 10).

The engine held its own NeMo values (80 mels, n_fft 512, 25 ms / 10 ms, dither 1e-5, pre-emphasis
0.97) and its own DSP: an HTK filterbank without norm, `clip(x, 1e-5)` before the log, a standard
deviation over n clipped at 1e-5, a periodic window, reflect padding, the training dither at
inference. The creator (NVIDIA/NeMo@e938df32 for 2.0.0, @ddcb2d69 for 2.5.0,
nemo/collections/asr/parts/preprocessing/features.py) uses a slaney filterbank, `log(x + 2**-24)`,
a standard deviation over n - 1 plus 1e-5, a symmetric Hann window, no dither at inference, and in
2.5.0 zero padding and a masked last frame.

The oracle below is the creator's forward written with torch and librosa (the creator's two
libraries) line for line; the engine's numpy DSP must match it at fp32 level. Mutations (each seen
red): std over n, htk filterbank, periodic window, reflect for constant, the last frame counted,
clip for add, a dither at inference.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.audio import mel_dsp as M
from tests.unit.sound_facts import loading

torch = pytest.importorskip("torch")
librosa = pytest.importorskip("librosa")

# parakeet-tdt-1.1b (NeMo 2.0.0) and canary-qwen-2.5b (NeMo 2.5.0) as the contract writes them.
_V200 = {"type": "nemo_mel", "sample_rate": 16000, "n_fft": 512, "window_size": 0.025, "window_stride": 0.01,
         "n_mels": 80, "dither": 0.0, "preemphasis": 0.97, "normalize": "per_feature", "mel_norm": "slaney",
         "log_zero_guard_type": "add", "log_zero_guard_value": 2 ** -24, "window_type": "hann",
         "window_periodic": False, "pad_mode": "reflect", "mask_last_frame": False,
         "sound_loading": loading(channels="one")}
_V250 = {**_V200, "n_mels": 128, "pad_mode": "constant", "mask_last_frame": True}


def _processor(tmp_path, cfg):
    d = tmp_path / "modules" / "processor"
    d.mkdir(parents=True, exist_ok=True)
    (d / "preprocessor_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return d


def _clip(n=16000 * 2 + 37, seed=0):
    g = np.random.default_rng(seed)
    t = np.arange(n) / 16000.0
    return (0.3 * np.sin(2 * math.pi * 440 * t) + 0.05 * g.standard_normal(n)).astype(np.float32)


def _creator(audio, c):
    """NeMo FilterbankFeatures.forward at inference (training False: no dither), batch of one."""
    sr, n_fft = c["sample_rate"], c["n_fft"]
    win, hop = int(c["window_size"] * sr), int(c["window_stride"] * sr)
    x = torch.from_numpy(audio)[None].float()
    seq_len = torch.tensor([x.shape[1]])
    seq_len = torch.floor_divide(seq_len + n_fft // 2 * 2 - n_fft, hop) + (0 if c["mask_last_frame"] else 1)
    x = torch.cat((x[:, 0].unsqueeze(1), x[:, 1:] - c["preemphasis"] * x[:, :-1]), dim=1)
    window = torch.hann_window(win, periodic=c["window_periodic"])
    x = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=win, center=True, window=window,
                   return_complex=True, pad_mode=c["pad_mode"])
    x = torch.view_as_real(x)
    x = torch.sqrt(x.pow(2).sum(-1)).pow(2.0)
    fb = torch.tensor(librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=c["n_mels"], fmin=0.0, fmax=sr / 2,
                                          norm=c["mel_norm"]), dtype=torch.float).unsqueeze(0)
    x = torch.matmul(fb, x)
    g = c["log_zero_guard_value"]
    x = torch.log(x + g) if c["log_zero_guard_type"] == "add" else torch.log(torch.clamp(x, min=g))
    valid = torch.arange(x.shape[2]).unsqueeze(0) < seq_len.unsqueeze(1)
    mean = torch.where(valid.unsqueeze(1), x, 0.0).sum(2) / valid.sum(1).unsqueeze(1)
    std = torch.sqrt(torch.sum(torch.where(valid.unsqueeze(1), x - mean.unsqueeze(2), 0.0) ** 2, axis=2)
                     / (valid.sum(1).unsqueeze(1) - 1.0)) + 1e-5
    x = (x - mean.unsqueeze(2)) / std.unsqueeze(2)
    x = x.masked_fill(~valid.unsqueeze(1), 0.0)
    return x.numpy(), int(seq_len[0])


@pytest.mark.parametrize("cfg", [_V200, _V250], ids=["nemo-2.0.0", "nemo-2.5.0"])
def test_the_engine_mel_is_the_creator_mel(tmp_path, cfg):
    audio = _clip()
    p = M.nemo_mel_params(_processor(tmp_path, cfg))
    mel, valid = M.nemo_mel_np(audio, p)
    ref, ref_valid = _creator(audio, cfg)
    assert valid == ref_valid
    assert mel.shape == ref.shape
    assert np.abs(mel - ref).max() < 2e-3, np.abs(mel - ref).max()


def test_a_masked_last_frame_is_zero_and_not_valid(tmp_path):
    audio = _clip()
    mel, valid = M.nemo_mel_np(audio, M.nemo_mel_params(_processor(tmp_path, _V250)))
    assert valid == mel.shape[2] - 1
    assert not mel[0, :, valid:].any()
    mel2, valid2 = M.nemo_mel_np(audio, M.nemo_mel_params(_processor(tmp_path, _V200)))
    assert valid2 == mel2.shape[2]


def test_no_noise_is_added_at_the_inference_amplitude_zero(tmp_path):
    p = M.nemo_mel_params(_processor(tmp_path, _V200))
    a, _ = M.nemo_mel_np(_clip(), p)
    b, _ = M.nemo_mel_np(_clip(), p)
    assert np.array_equal(a, b)


def test_the_mel_file_reads_the_processor_directory_only(tmp_path):
    with pytest.raises(ContractRefusal, match="preprocessor_config.json is absent"):
        M.nemo_mel_params(tmp_path / "modules" / "processor")


@pytest.mark.parametrize("key", sorted(set(_V200) - {"type"}) + ["type"])
def test_every_fact_absent_is_refused_by_name(tmp_path, key):
    cfg = dict(_V200)
    del cfg[key]
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        M.nemo_mel_params(_processor(tmp_path, cfg))


@pytest.mark.parametrize("key,value", [("mel_norm", None), ("mel_norm", "htk"), ("normalize", "all_features"),
                                       ("log_zero_guard_type", "clip"), ("window_type", "hamming"),
                                       ("pad_mode", "replicate"), ("window_periodic", "false"),
                                       ("type", "whisper_mel")])
def test_a_value_outside_its_contract_is_refused(tmp_path, key, value):
    with pytest.raises(ContractRefusal, match=key):
        M.nemo_mel_params(_processor(tmp_path, {**_V200, key: value}))


def test_a_clip_with_one_valid_frame_is_refused(tmp_path):
    p = M.nemo_mel_params(_processor(tmp_path, _V250))
    with pytest.raises(RuntimeError, match="valid mel frame"):
        M.nemo_mel_np(np.zeros(160 * 1 + 5, dtype=np.float32), p)


# ---------------------------------------------------------------------------------------------
# The TDT decode's facts (contract 2.7.5): read, never defaulted.
# ---------------------------------------------------------------------------------------------

_TDT = {"blank_id": 1024, "num_tdt_durations": 5, "tdt_durations": [0, 1, 2, 3, 4],
        "max_symbols_per_step": 10}


def _steps(defaults):
    from types import SimpleNamespace
    from neurobrix.core.flow.shared_steps import RNNTSteps
    s = object.__new__(RNNTSteps)
    s.ctx = SimpleNamespace(pkg=SimpleNamespace(defaults=defaults))
    return s


def test_the_tdt_facts_are_read_as_written():
    assert _steps(dict(_TDT))._rnnt_facts() == _TDT


@pytest.mark.parametrize("key", sorted(_TDT))
def test_a_tdt_fact_absent_is_refused_by_name(key):
    d = dict(_TDT)
    del d[key]
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        _steps(d)._rnnt_facts()


@pytest.mark.parametrize("change", [{"tdt_durations": [0, 1, 2]}, {"tdt_durations": [0, 1, 2, 3, "4"]},
                                    {"max_symbols_per_step": 0}])
def test_a_tdt_fact_that_disagrees_is_refused(change):
    with pytest.raises(ContractRefusal):
        _steps({**_TDT, **change})._rnnt_facts()


def test_no_rnnt_flow_reads_a_vocab_size_or_a_default():
    from pathlib import Path
    root = Path(M.__file__).resolve().parents[3]
    for rel in ("pytorch/core/flow/rnnt.py", "triton/flow/rnnt.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert "vocab_size" not in src, rel
        for key in _TDT:
            assert f'defaults.get("{key}"' not in src, (rel, key)
