"""Tests for #3937: VLM --mode image require path on both branches (Point 7) and mutant-killing tests (Point 5)."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_vlm_mode_image_uses_core_image_gen_require(branch):
    """Point 7: --mode image in both VLMEngine and TritonVLMEngine imports core.flow.image_gen.require (not _require)."""
    from neurobrix.core.flow import image_gen as core_ig
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow import vlm as vlm_mod
        from neurobrix.pytorch.core.flow import image_gen as ig_mod
        src = inspect.getsource(vlm_mod.VLMEngine._execute_mrope_masked_splice)
    else:
        from neurobrix.triton.flow import vlm as vlm_mod
        from neurobrix.triton.flow import image_gen as ig_mod
        src = inspect.getsource(vlm_mod.TritonVLMEngine._execute_mrope_masked_splice)

    # Branch image_gen must not be imported for _require; the method must import require from core.flow.image_gen
    assert not hasattr(ig_mod, "_require")
    assert "from neurobrix.core.flow.image_gen import require" in src
    assert "_require" not in src
    # Verify core.flow.image_gen.require itself works and raises a named RuntimeError on missing key
    assert core_ig.require({"img_gen_scales": [1, 2]}, "img_gen_scales", "condition layout") == [1, 2]
    with pytest.raises(RuntimeError, match="img_gen_scales"):
        core_ig.require({}, "img_gen_scales", "condition layout")


def test_sound_loading_ffmpeg_reader_and_rate_check(tmp_path, monkeypatch):
    """Point 5 (sound_loading.py:93): ffmpeg reader decodes PCM s16le to float32 and refuses rate mismatch."""
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.module.audio import sound_loading as sl

    wav_path = tmp_path / "tone.wav"
    wav_path.write_bytes(b"dummy")
    pcm = np.array([0, 16384, -16384, 32767], dtype=np.int16).tobytes()
    monkeypatch.setattr(sl, "_ffmpeg", lambda file, opts, of_a_video=False: pcm)

    loading = sl.sound_loading({
        "sound_loading": {
            "reader": "ffmpeg",
            "ffmpeg_args": ["-f", "s16le", "-ac", "1", "-ar", "16000"],
            "channels": "one",
            "resampler": {"tool": "ffmpeg"},
            "other_formats": None,
        }
    }, "test")
    wave = sl.read_sound(str(wav_path), loading, 16000)
    assert wave.dtype == np.float32 and wave.shape == (4,)
    assert np.allclose(wave, np.array([0, 16384, -16384, 32767], dtype=np.float32) / 32768.0)

    with pytest.raises(ContractRefusal, match="16000"):
        sl.read_sound(str(wav_path), loading, 24000)


def test_on_one_sheet_uses_max_dimensions_not_min():
    """Point 5 (heard_video.py:114): sheet cells size to max width and max height across pictures."""
    from neurobrix.core.module.vision.heard_video import on_one_sheet

    small = Image.new("RGB", (10, 20), (255, 0, 0))
    large = Image.new("RGB", (40, 30), (0, 255, 0))
    sheet = on_one_sheet([small, large], {"line_width": 0, "line_color": (0, 0, 0), "background": (0, 0, 0)})
    assert sheet.width >= 40 and sheet.height >= 30
    assert (sheet.width, sheet.height) in ((80, 30), (40, 60))


def test_request_options_sees_allows_null_vision_component(tmp_path):
    """Point 5 (request_options.py:132): flow.vlm with vision_component: null is accepted and reports _sees() == False."""
    from neurobrix.core.runtime.request_options import Model, _sees

    m = Model("audio_only_vlm", "vlm", tmp_path, {"flow": {"vlm": {"vision_component": None, "audio_component": "aud"}}}, {})
    assert _sees(m) is False


def test_input_processor_direct_video_path_returns_visual_variable(tmp_path, monkeypatch):
    """Point 5 (input_processor.py:210): direct video_path through prepare_video_inputs returns read_visual result."""
    from neurobrix.core.module.vision import input_processor as ip

    sentinel = object()
    monkeypatch.setattr(ip, "read_visual", lambda cache_path, sense, path, detail=None: (sense, path, sentinel))
    out = ip.prepare_video_inputs(
        {"flow": {"vlm": {"vision_component": "vis", "image_variable": "global.visual"}}},
        "M",
        str(tmp_path / "clip.mkv"),
        tmp_path,
    )
    assert out == {"global.visual": ("video", str(tmp_path / "clip.mkv"), sentinel)}


def test_read_visual_stack_frames_without_video_sound_passes_false(tmp_path, monkeypatch):
    """Point 5 (visual.py:70): stack_frames alone passes heard=False to _as_heard, while video_sound passes True."""
    from neurobrix.core.module.vision import visual as V

    seen_flags = []
    monkeypatch.setattr(V, "visual_facts", lambda cache_path, sense, beside=False: {"type": "native_patch_grid_video", "exif_transpose": True})
    monkeypatch.setattr(V, "with_detail", lambda facts, sense, detail: dict(facts))
    monkeypatch.setattr(V, "facts_of_container", lambda cache_path: {"method": "by_second", "stack_frames": 2})

    def fake_as_heard(facts, heard, with_sound):
        seen_flags.append(with_sound)
        raise StopIteration("checked")

    monkeypatch.setattr(V, "_as_heard", fake_as_heard)
    for detail in ({"stack_frames": 2}, {"video_sound": True}):
        with pytest.raises(StopIteration):
            V.read_visual(tmp_path, "video", str(tmp_path / "v.mkv"), detail)
    assert seen_flags == [False, True]


def test_flags_table_covers_all_visual_detail_options():
    """Ensure literal FLAGS dict stays in exact sync with visual_detail.DETAIL."""
    from neurobrix.core.module.vision.visual_detail import DETAIL, flag_of
    from neurobrix.core.runtime.request_options import FLAGS

    for name in DETAIL:
        assert name in FLAGS and FLAGS[name] == flag_of(name)
