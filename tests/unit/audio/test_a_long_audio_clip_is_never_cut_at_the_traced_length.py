"""An audio clip reaches the first stage of its flow at its own length on a dim the graph declares symbolic; only a
dim the graph freezes is fitted, by zero padding a shorter input, and an input longer than a frozen dim is refused by
name, never cut - on both engines.

Why it is pinned. A speech encoder traced on a 700-frame clip carries its frame dim as a symbol (trace value 700).
The input shape reader used to hand the trace value as if it were the graph's contract, and the feature fitting then
zero-padded every clip to 700 frames and silently dropped every frame past 700: a 22 s clip (1100 frames) lost its
second half on both engines while the vendor transcribed all of it.

What this test would do if the code were wrong: a symbolic dim read as frozen pads a short clip and cuts a long one
(the length asserts go red); a frozen dim that cuts or keeps a longer input instead of refusing it lets the encoder
run past its traced extent or lose audio in silence (the refusal assert goes red).
"""
from types import SimpleNamespace

import numpy as np
import pytest


def _sym(sid, trace):
    return {"type": "symbol", "id": sid, "trace": trace}


def _ctx(dims):
    """A flow context whose first stage's graph takes `input::x` declared with `dims` (ints frozen)."""
    concrete = [d["trace"] if isinstance(d, dict) else d for d in dims]
    dag = {"tensors": {"input::x": {"shape": concrete, "input_name": "x", "is_input": True,
                                    "symbolic_shape": {"dims": dims, "concrete": concrete}}}}
    return SimpleNamespace(executors={"encoder": SimpleNamespace(_dag=dag)})


SYMBOLIC_FRAMES = [_sym("s0", 1), _sym("s1", 700), 160]       # [batch, frames, feats]: frames traced at 700
FROZEN_FRAMES = [_sym("s0", 1), 128, 3000]                    # [batch, mels, frames]: frames frozen at 3000


def _pytorch_fit(dims, feats):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow.audio_utils import fit_features_to_build, get_component_input_shape
    shape = get_component_input_shape(_ctx(dims), "encoder")
    return fit_features_to_build(torch.from_numpy(feats), shape).numpy()


def _triton_fit(dims, feats):
    pytest.importorskip("nbxtensor")
    from neurobrix.triton.audio_frontend import fit_features
    from neurobrix.triton.core.flow.audio_utils import get_component_input_shape
    return fit_features(feats, get_component_input_shape(_ctx(dims), "encoder"))


BRANCHES = {"pytorch": _pytorch_fit, "triton": _triton_fit}


def _clip(shape):
    return np.random.default_rng(0).standard_normal(shape).astype(np.float32)


@pytest.mark.parametrize("branch", sorted(BRANCHES))
@pytest.mark.parametrize("frames", [469, 700, 1100])
def test_a_symbolic_dim_keeps_the_clips_own_length(branch, frames):
    feats = _clip((1, frames, 160))
    out = BRANCHES[branch](SYMBOLIC_FRAMES, feats)
    assert out.shape == (1, frames, 160), f"{frames} frames on a symbolic dim came out {out.shape}"
    np.testing.assert_array_equal(out, feats)


@pytest.mark.parametrize("branch", sorted(BRANCHES))
def test_a_frozen_dim_zero_pads_a_shorter_input(branch):
    feats = _clip((1, 128, 1000))
    out = BRANCHES[branch](FROZEN_FRAMES, feats)
    assert out.shape == (1, 128, 3000)
    np.testing.assert_array_equal(out[:, :, :1000], feats)
    assert not out[:, :, 1000:].any(), "the padding is zeros"


@pytest.mark.parametrize("branch", sorted(BRANCHES))
def test_a_frozen_dim_refuses_a_longer_input_by_name(branch):
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK.*3500.*3000"):
        BRANCHES[branch](FROZEN_FRAMES, _clip((1, 128, 3500)))


@pytest.mark.parametrize("module", ["pytorch", "triton"])
def test_the_shape_reader_reports_a_symbolic_dim_as_variable(module):
    if module == "pytorch":
        from neurobrix.pytorch.core.flow.audio_utils import get_component_input_shape
    else:
        pytest.importorskip("nbxtensor")
        from neurobrix.triton.core.flow.audio_utils import get_component_input_shape
    assert get_component_input_shape(_ctx(SYMBOLIC_FRAMES), "encoder") == (None, None, 160)
    assert get_component_input_shape(_ctx(FROZEN_FRAMES), "encoder") == (None, 128, 3000)


@pytest.mark.parametrize("dims,want", [
    (SYMBOLIC_FRAMES, "conformer"),                           # [B, frames, 160]
    ([_sym("s0", 1), 128, _sym("s1", 3000)], "mel_spectrogram"),   # [B, mels, frames]
    (FROZEN_FRAMES, "mel_spectrogram"),
])
def test_the_feature_layout_is_read_through_a_symbolic_dim(dims, want):
    from neurobrix.core.module.audio.mel_dsp import resolve_preprocessing
    from neurobrix.pytorch.core.flow.audio_utils import get_component_input_shape
    assert resolve_preprocessing("raw_waveform", get_component_input_shape(_ctx(dims), "encoder")) == want
    assert resolve_preprocessing("conformer", (None, 128, None)) == "conformer", "a declared layout is kept"


def test_a_raw_waveform_keeps_its_length_on_a_symbolic_dim_and_is_refused_past_a_frozen_one(tmp_path):
    sf = pytest.importorskip("soundfile")
    from neurobrix.core.module.audio.mel_dsp import _raw_waveform
    wav = tmp_path / "clip.wav"
    sf.write(str(wav), _clip((24000,)) * 0.1, 16000)
    assert _raw_waveform(str(wav), tmp_path, (None, 1, None)).shape == (1, 1, 24000)
    assert _raw_waveform(str(wav), tmp_path, (None, 1, 32000)).shape == (1, 1, 32000)
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK.*24000.*16000"):
        _raw_waveform(str(wav), tmp_path, (None, 1, 16000))
