"""Tests for #3937 + #3938 QA dues (4.a-4.e): real --mode image execution on both branches and mutant-killing tests."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

class _CpuTensor:
    """Pure-numpy Tensor double for cardless CPU unit tests of Triton flow paths (0 skips)."""
    def __init__(self, arr):
        self._a = np.asarray(arr)
        self.shape = self._a.shape
        self.dtype = self._a.dtype
        self.device = SimpleNamespace(index=0)

    def to(self, dtype=None):
        return _CpuTensor(self._a.astype(np.float32) if self._a.dtype != bool else self._a)

    def contiguous(self):
        return _CpuTensor(np.ascontiguousarray(self._a))

    def narrow(self, dim, start, length):
        sl = [slice(None)] * self._a.ndim
        sl[dim] = slice(start, start + length)
        return _CpuTensor(self._a[tuple(sl)])

    def to_numpy(self):
        return self._a

    def __add__(self, other):
        return _CpuTensor(self._a + (other._a if isinstance(other, _CpuTensor) else other))

    def __radd__(self, other):
        return _CpuTensor((other._a if isinstance(other, _CpuTensor) else other) + self._a)

    def __sub__(self, other):
        return _CpuTensor(self._a - (other._a if isinstance(other, _CpuTensor) else other))

    def __mul__(self, other):
        return _CpuTensor(self._a * (other._a if isinstance(other, _CpuTensor) else other))

    def __rmul__(self, other):
        return _CpuTensor((other._a if isinstance(other, _CpuTensor) else other) * self._a)

    def __truediv__(self, other):
        return _CpuTensor(self._a / (other._a if isinstance(other, _CpuTensor) else other))



@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_vlm_mode_image_executes_real_splice_path(branch, tmp_path, monkeypatch):
    """4.a: --mode image runs the real _execute_mrope_masked_splice path through ImageGenLeg on both branches."""
    from neurobrix.core.flow import placed_prompt as pp_mod

    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow import vlm as vlm_mod
        from neurobrix.pytorch.core.flow import image_gen as ig_mod
    else:
        nbxtensor = pytest.importorskip("nbxtensor")
        from nbxtensor import DType, Tensor
        from neurobrix.triton.flow import vlm as vlm_mod
        from neurobrix.triton.flow import image_gen as ig_mod

    assert not hasattr(ig_mod, "_require")

    # Build minimal synthetic container state and fake VLM handler
    H = 8
    scales = [1, 2]  # 1 + 4 = 5 query tokens
    lm_tensors = {
        f"input::{n}": {"shape": [3, 1, 4] if n == "position_ids" else [1, 4, H]}
        for n in ("inputs_embeds", "position_ids", "image_pos_masks", "image_embeds", "audio_pos_masks", "audio_embeds")
    }
    lm_exec = SimpleNamespace(_dag={"tensors": lm_tensors})
    resolved = {"global.mode": "image", "global.prompt": "a red cube"}
    topology = {
        "flow": {
            "vlm": {"vision_component": "vis", "audio_component": None, "image_variable": "global.visual", "prompt_variable": "global.prompt"},
            "image_gen": {
                "components": {"condition_lm": "lm", "connector": "conn", "denoiser": "den", "vae": "vae"},
                "img_gen_scales": scales,
                "query_tokens_constant": "qt",
            },
        }
    }
    defaults = {
        "max_tokens": 8,
        "lm_config": {"image_token_id": 100, "image_start_token_id": 101, "image_end_token_id": 102},
    }
    tok = SimpleNamespace(eos_token_id=2)
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, defaults=defaults, cache_path=tmp_path, manifest={"model_name": "synth"}),
        variable_resolver=SimpleNamespace(resolved=resolved),
        primary_device="cpu",
        executors={"lm": lm_exec},
        modules={"tokenizer": tok},
        persistent_mode=True,
        plan=None,
        compute_dtype=lambda name: (torch.float32 if branch == "pytorch" else DType.float32),
    )

    recorded = {}

    if branch == "pytorch":
        handler = vlm_mod.VLMEngine.__new__(vlm_mod.VLMEngine)
        handler.ctx = ctx
        handler._talks = lambda: False
        handler._decoder = lambda: ("lm", lambda ids_batch, device=None, dtype=None: torch.zeros(1, len(ids_batch[0]), H, dtype=torch.float32), None)
        handler._request_sampler = lambda d: None
        handler._configure_moe = lambda d, e: defaults["lm_config"]
        handler._ensure_weights_loaded = lambda name: None
        handler._execute_component = lambda name, method, step: recorded.update({
            "lm_ran": name,
            "S": int(resolved["inputs_embeds"].shape[1]),
            "mask_true": int(resolved["image_pos_masks"][..., 0].sum().item()),
            "img_src_rows": int(resolved["image_embeds"].shape[0]),
        })
        handler._get_component_output = lambda name: torch.arange(recorded["S"] * H, dtype=torch.float32).reshape(1, recorded["S"], H)
        handler._resolved_with_the_prefilled_ids = lambda gen_ids: {"gen_ids": gen_ids, "output": resolved.get("global.output_image")}
        monkeypatch.setattr(ig_mod.ImageGenLeg, "_load_query_tokens", lambda self: {
            f"qt.{s}x{s}": torch.ones(s * s, H, dtype=torch.float32) * float(s) for s in scales
        })
    else:
        monkeypatch.setattr(vlm_mod.Tensor, "from_numpy", staticmethod(lambda arr, device=None: _CpuTensor(arr)))
        monkeypatch.setattr(vlm_mod.nbxtensor, "cat", lambda xs, dim=0: _CpuTensor(np.concatenate([x._a for x in xs], axis=dim)))
        handler = vlm_mod.TritonVLMEngine.__new__(vlm_mod.TritonVLMEngine)
        handler.ctx = ctx
        handler._talks = lambda: False
        handler._decoder = lambda: ("lm", lambda ids_batch, dtype=None: _CpuTensor(np.zeros((1, len(ids_batch[0]), H), dtype=np.float32)), None)
        handler._request_sampler = lambda d: None
        handler._configure_moe = lambda d, e: defaults["lm_config"]
        handler._ensure_weights_loaded = lambda name: None
        handler._execute_component = lambda name, method, step: recorded.update({
            "lm_ran": name,
            "S": int(resolved["inputs_embeds"].shape[1]),
            "mask_true": int(resolved["image_pos_masks"].to_numpy()[..., 0].sum()),
            "img_src_rows": int(resolved["image_embeds"].shape[0]),
        })
        handler._get_component_output = lambda name: _CpuTensor(np.arange(recorded["S"] * H, dtype=np.float32).reshape(1, recorded["S"], H))
        handler._resolved_with_the_prefilled_ids = lambda gen_ids: {"gen_ids": gen_ids, "output": resolved.get("global.output_image")}
        monkeypatch.setattr(ig_mod.ImageGenLeg, "_load_query_tokens_np", lambda self: {
            f"qt.{s}x{s}": np.ones((s * s, H), dtype=np.float32) * float(s) for s in scales
        })

    def fake_leg_run(self, state):
        recorded["gen_hidden_shape"] = tuple(int(d) for d in state["gen_hidden"].shape)
        self.resolved["global.output_image"] = "SYNTH_PNG"

    monkeypatch.setattr(ig_mod.ImageGenLeg, "run", fake_leg_run)
    monkeypatch.setattr(vlm_mod, "read_request", lambda c, v: SimpleNamespace(messages=[{"role": "user", "content": "a red cube"}], visuals=(), sounds=()))
    monkeypatch.setattr(vlm_mod, "placed_prompt", lambda c, v, m, vis, cnt: SimpleNamespace(
        ids=[10, 11, 12],
        segments=lambda: [("text", 3, None)],
        spans=lambda *senses: (),
    ))
    monkeypatch.setattr(vlm_mod, "facts_of", lambda t, w: SimpleNamespace(require=lambda k: 2))

    if branch == "pytorch":
        out = handler._execute_mrope_masked_splice(topology["flow"]["vlm"])
    else:
        out = handler._execute_mrope_masked_splice(topology["flow"]["vlm"], lm_tensors)

    assert recorded["lm_ran"] == "lm"
    # 3 prompt tokens + (1+1+1) for 1x1 + (1+4+1) for 2x2 = 12 tokens
    assert recorded["S"] == 12
    assert recorded["mask_true"] == 5
    assert recorded["img_src_rows"] == 5
    assert recorded["gen_hidden_shape"] == (1, 4, H)
    assert out["output"] == "SYNTH_PNG"


def test_attach_input_video_passes_non_empty_detail_for_messages(tmp_path, monkeypatch):
    """4.b: _attach_input_video passes asked_detail(args) (not {}) to conversation_visuals for --messages videos."""
    from neurobrix.cli.commands import run as run_mod
    from neurobrix.core.module.vision import input_processor as ip

    seen = {}
    def fake_conv_visuals(topology, cache_path, messages, detail=None, **kwargs):
        seen["detail"] = detail
        seen["messages"] = messages
        return {"global.visual": "VIDEO_VISUAL"}

    monkeypatch.setattr(ip, "conversation_visuals", fake_conv_visuals)
    args = SimpleNamespace(
        messages=[{"role": "user", "content": [{"type": "video", "path": str(tmp_path / "v.mp4")}]}],
        input_video=None,
        fps=4.0,
        max_sampled_frames=12,
    )
    pkg = SimpleNamespace(topology={"flow": {"vlm": {}}}, manifest={"model_name": "M"})
    inputs = {}
    run_mod._attach_input_video(args, pkg, inputs, tmp_path)
    assert seen["detail"] == {"fps": 4.0, "max_sampled_frames": 12}
    assert inputs["global.visual"] == "VIDEO_VISUAL"


def test_as_heard_overrides_distinct_values_only_with_sound():
    """4.c (visual.py:92): _as_heard overrides max_frames, max_slice_nums, use_image_id with distinct values iff with_its_sound=True."""
    from neurobrix.core.module.vision.heard_video import BY_SECOND
    from neurobrix.core.module.vision.visual import _as_heard

    facts = {
        "max_frames": 128,
        "max_slice_nums": 9,
        "use_image_id": True,
        "stack_frames": 1,
        "mosaic": None,
    }
    heard = {
        "method": BY_SECOND,
        "max_frames": 32,
        "max_slice_nums": 2,
        "use_image_id": False,
        "stack_frames": 3,
        "mosaic": {"line_width": 2},
    }
    with_sound = _as_heard(facts, heard, with_its_sound=True)
    assert with_sound["max_frames"] == 32
    assert with_sound["max_slice_nums"] == 2
    assert with_sound["use_image_id"] is False
    assert with_sound["stack_frames"] == 3
    assert with_sound["mosaic"] == {"line_width": 2}

    without_sound = _as_heard(facts, heard, with_its_sound=False)
    assert without_sound["max_frames"] == 128
    assert without_sound["max_slice_nums"] == 9
    assert without_sound["use_image_id"] is True
    assert without_sound["stack_frames"] == 3
    assert without_sound["mosaic"] == {"line_width": 2}


def test_with_the_frames_between_caps_between_to_taken_length(monkeypatch):
    """4.d (visual.py:98): _with_the_frames_between slices frames_between to [:len(taken)] so extra seconds are not decoded."""
    from neurobrix.core.module.vision import visual as V
    from neurobrix.core.module.vision.video_frames import VideoFacts

    # 6-second video at 10 fps (60 frames), max_frames=3, stack_frames=2 -> frames_between returns 6 lists, taken has 3
    video = VideoFacts(count=60, rate=10.0, duration=6.0)
    taken = [0, 10, 20]
    seconds = [0.0, 1.0, 2.0]
    facts = {
        "type": "dummy_test_type",
        "stack_frames": 2,
        "max_frames": 3,
        "mosaic": {"line_width": 0, "line_color": (0, 0, 0), "background": (0, 0, 0)},
    }
    read_calls = []
    def fake_read(indices):
        read_calls.append(list(indices))
        return [Image.new("RGB", (8, 8), (i % 255, 0, 0)) for i in indices]

    monkeypatch.setitem(V._PREPARED, "dummy_test_type", lambda s, frames, secs, f: V.Visual(
        s, (), tuple(V.VisualGroup((1,), (1, 1, 1), sec) for sec in secs), f
    ))
    out = V._with_the_frames_between("video", fake_read, taken, seconds, video, facts)
    # With [:len(taken)], only indices for seconds 0..2 are read (no frames from seconds 3..5 >= index 30)
    assert len(read_calls) == 1
    assert all(idx < 30 for idx in read_calls[0]), f"Decoded beyond taken seconds: {read_calls[0]}"
    assert len(out.groups) >= len(taken)


def test_chat_template_tool_message_joins_text_parts_with_double_newline():
    """4.e (chat_template.py:185): tool message text parts are joined with \n\n (skipping empty strings)."""
    from neurobrix.core.module.tokenizer.chat_template import with_its_json_rewritten

    msg = {
        "role": "tool",
        "content": [
            {"type": "text", "text": "alpha"},
            {"type": "text", "text": ""},
            {"type": "text", "text": "beta"},
        ],
    }
    out = with_its_json_rewritten(msg)
    assert out["content"] == "alpha\n\nbeta"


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
