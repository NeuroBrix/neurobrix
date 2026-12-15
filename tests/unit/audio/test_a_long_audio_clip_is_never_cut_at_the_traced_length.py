"""An audio clip reaches the first stage of its flow at its own length on a dim the graph declares symbolic; only a
dim the graph freezes is fitted, by zero padding a shorter input, and an input longer than a frozen dim is refused by
name, never cut - on both engines.

Why it is pinned. A speech encoder traced on a 700-frame clip carries its frame dim as a symbol (trace value 700).
The input shape reader used to hand the trace value as if it were the graph's contract, and the feature fitting then
zero-padded every clip to 700 frames and silently dropped every frame past 700: a 22 s clip (1100 frames) lost its
second half on both engines while the vendor transcribed all of it.

The graph declares each dim in the symbolic vocabulary (`core/runtime/symexpr`): a symbol leaf, an expression node or
a bare string id is variable; a bare int or an int wrapped in a dict (`{"type": "const", "value": v}`, `{"value": v}`)
is frozen. One reader (`core/flow/audio_utils.get_component_input_shape`) serves both branches.

What this test would do if the code were wrong: a symbolic dim read as frozen pads a short clip and cuts a long one
(the length asserts go red); a frozen dim that cuts or keeps a longer input instead of refusing it lets the encoder
run past its traced extent or lose audio in silence (the refusal assert goes red); a wrapped literal read as a symbol
hides the mel layout and lets a feature axis of the wrong width through padded with zeros (the wrapped-literal asserts
go red).
"""
from types import SimpleNamespace

import numpy as np
import pytest


def _sym(sid, trace):
    return {"type": "symbol", "id": sid, "trace": trace}


def _ctx(dims):
    """A flow context whose first stage's graph takes `input::x` declared with `dims` (ints frozen)."""
    concrete = [d.get("trace", d.get("value")) if isinstance(d, dict) else d for d in dims]
    dag = {"tensors": {"input::x": {"shape": concrete, "input_name": "x", "is_input": True,
                                    "symbolic_shape": {"dims": dims, "concrete": concrete}}}}
    return SimpleNamespace(executors={"encoder": SimpleNamespace(_dag=dag)})


SYMBOLIC_FRAMES = [_sym("s0", 1), _sym("s1", 700), 160]       # [batch, frames, feats]: frames traced at 700
FROZEN_FRAMES = [_sym("s0", 1), 128, 3000]                    # [batch, mels, frames]: frames frozen at 3000
WRAPPED_MELS = [_sym("s0", 1), {"type": "const", "value": 128}, 3000]   # the mel dim a literal wrapped in a dict


def _reader(dims):
    from neurobrix.core.flow.audio_utils import get_component_input_shape
    return get_component_input_shape(_ctx(dims), "encoder")


def _layout(dims):
    from neurobrix.core.module.audio.mel_dsp import resolve_preprocessing
    return resolve_preprocessing("raw_waveform", _reader(dims))


def _pytorch_fit(dims, feats):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow.audio_utils import fit_features_to_build
    return fit_features_to_build(torch.from_numpy(feats), _reader(dims), _layout(dims)).numpy()


def _triton_fit(dims, feats):
    pytest.importorskip("nbxtensor")
    from neurobrix.triton.audio_frontend import fit_features
    return fit_features(feats, _reader(dims), _layout(dims))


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


def test_the_shape_reader_reports_a_symbolic_dim_as_variable():
    assert _reader(SYMBOLIC_FRAMES) == (None, None, 160)
    assert _reader(FROZEN_FRAMES) == (None, 128, 3000)
    assert _reader(["s0", 128, {"type": "add", "left": _sym("s1", 1500), "right": 0}]) == (None, 128, None), \
        "a bare string id and an expression node are symbolic"


def test_a_dim_outside_the_symbolic_vocabulary_is_refused_by_name():
    from neurobrix.core.runtime import symexpr
    with pytest.raises(symexpr.UnknownExpression, match="weird_op"):
        _reader([_sym("s0", 1), {"type": "weird_op"}, 3000])


@pytest.mark.parametrize("literal", [{"type": "const", "value": 128}, {"type": "scalar", "value": 128}, {"value": 128}])
def test_a_literal_wrapped_in_a_dict_is_a_frozen_dim(literal):
    dims = [_sym("s0", 1), literal, 3000]
    assert _reader(dims) == (None, 128, 3000)
    assert _layout(dims) == "mel_spectrogram", "the mel layout is seen through a wrapped literal"


@pytest.mark.parametrize("branch", sorted(BRANCHES))
def test_a_feature_axis_of_another_width_is_refused_not_padded(branch):
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK.*100 wide on dim 1.*freezes at 128"):
        BRANCHES[branch](WRAPPED_MELS, _clip((1, 100, 1000)))
    out = BRANCHES[branch](WRAPPED_MELS, _clip((1, 128, 1000)))
    assert out.shape == (1, 128, 3000), "the time axis of the same layout is still zero-padded"


@pytest.mark.parametrize("dims,want", [
    (SYMBOLIC_FRAMES, "conformer"),                           # [B, frames, 160]
    ([_sym("s0", 1), 128, _sym("s1", 3000)], "mel_spectrogram"),   # [B, mels, frames]
    (FROZEN_FRAMES, "mel_spectrogram"),
])
def test_the_feature_layout_is_read_through_a_symbolic_dim(dims, want):
    from neurobrix.core.module.audio.mel_dsp import resolve_preprocessing
    assert _layout(dims) == want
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
