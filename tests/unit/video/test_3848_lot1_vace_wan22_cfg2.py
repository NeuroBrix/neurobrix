"""CPU unit proofs for #3848 Lot 1: C1b (VACE source_clip, greyscale mask, first/last image),
C19 (Wan2.2 dual-expert guidance_scale_2), C25 (VACE served + HTTP video/mask), C26 (VACE control_scale).
"""
from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

SOURCE_CLIP_SPEC = {
    "size": "from_clip_area",
    "max_tokens": 32760,
    "fit": {
        "exif_transpose": True,
        "crop": "fill_center",
        "crop_start": "floor",
        "resample": "bicubic",
        "antialias": True,
        "align_corners": False,
    },
    "frames": "spread_to_last",
    "mask": {
        "fit": "as_the_clip",
        "channel": 0,
        "threshold": 0.5,
        "absent": "all_active",
    },
}


def _make_vace_container(root: Path, *, with_source_clip: bool = True, with_control_scale: bool = True) -> dict:
    (root / "components" / "transformer").mkdir(parents=True, exist_ok=True)
    (root / "components" / "vae_encoder").mkdir(parents=True, exist_ok=True)
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    vace_cfg = {
        "condition_component": "vae_encoder",
        "z_dim": 16,
        "mask_channels": 64,
        "items_per_pass": 2,
    }
    if with_source_clip:
        vace_cfg["source_clip"] = SOURCE_CLIP_SPEC
    (root / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {
            "guidance_mode": "cfg",
            "cfg_formula": "uncond_plus_scale_diff",
            "guidance_schedule": "constant",
            "patch_size": [1, 2, 2],
            "vace_layers": [0, 2, 4, 6],
            "vace_control_conditioning": vace_cfg,
        }
    }), encoding="utf-8")
    (root / "components" / "vae_encoder" / "profile.json").write_text(json.dumps({
        "config": {
            "vae_scale_factor": 8,
            "temporal_compression_ratio": 4,
            "latent_channels": 16,
            "latents_mean": [0.0] * 16,
            "latents_std": [1.0] * 16,
        }
    }), encoding="utf-8")
    defaults = {
        "height": 64,
        "width": 96,
        "num_frames": 9,
        "num_inference_steps": 4,
        "guidance_scale": 5.0,
        "fps": 16,
        "boundary_ratio": None,
    }
    if with_control_scale:
        defaults["control_scale"] = 1.0
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    topology = {
        "components": {
            "vae_encoder": {"role": "vae_encoder"},
            "transformer": {"role": "denoiser"},
        },
        "flow": {
            "type": "iterative_process",
            "pad_image_to_num_frames": True,
            "condition_image_fit": {"exif_transpose": True, "crop": "fill_center", "resample": "bicubic"},
            "loop": {"driver": "scheduler", "components": ["transformer"]},
        },
        "connections": [],
    }
    (root / "topology.json").write_text(json.dumps(topology), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"model_name": "vace-toy", "family": "video"}), encoding="utf-8")
    return topology


def _make_dual_expert_container(root: Path, *, g1: float = 4.0, g2: float = 3.0, with_g2: bool = True) -> tuple:
    for comp, role in (("transformer", "denoiser"), ("transformer_2", "denoiser_low_noise")):
        (root / "components" / comp).mkdir(parents=True, exist_ok=True)
        (root / "components" / comp / "profile.json").write_text(json.dumps({
            "config": {
                "guidance_mode": "cfg",
                "cfg_formula": "uncond_plus_scale_diff",
                "guidance_schedule": "constant",
            }
        }), encoding="utf-8")
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    defaults = {
        "height": 64,
        "width": 64,
        "num_frames": 5,
        "num_inference_steps": 4,
        "guidance_scale": g1,
        "fps": 16,
        "boundary_ratio": 0.9,
    }
    if with_g2:
        defaults["guidance_scale_2"] = g2
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    topology = {
        "components": {
            "transformer": {"role": "denoiser"},
            "transformer_2": {"role": "denoiser_low_noise"},
        },
        "flow": {
            "type": "iterative_process",
            "loop": {"driver": "scheduler", "components": ["transformer", "transformer_2"]},
        },
        "connections": [],
    }
    (root / "topology.json").write_text(json.dumps(topology), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"model_name": "wan22-toy", "family": "video"}), encoding="utf-8")
    return topology, defaults


def _write_mp4(path: Path, frames_rgb: np.ndarray, fps: int = 8, extra_out_args=None) -> Path:
    from neurobrix.core.components.ffmpeg import ffmpeg_library
    h, w = frames_rgb.shape[1], frames_rgb.shape[2]
    exe = ffmpeg_library().get_ffmpeg_exe()
    cmd = [
        exe, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv444p",
    ]
    if extra_out_args:
        cmd += list(extra_out_args)
    cmd.append(str(path))
    proc = subprocess.run(cmd, input=frames_rgb.astype(np.uint8).tobytes(), capture_output=True, check=True)
    assert proc.returncode == 0
    return path


def _creator_prepare_source_and_encode(video_frames: np.ndarray, mask_frames: np.ndarray | None, fps: float,
                                       area: int, max_tokens: int = 32760, threshold: float = 0.5):
    """Exact creator reference (`wan/utils/vace_processor.py:131-215` + `wan/vace.py:149,234-235,372-374`)."""
    n_vid, h, w, _ = video_frames.shape
    n = n_vid if mask_frames is None else min(n_vid, mask_frames.shape[0])
    z = min(max_tokens, area / 256.0, (h // 16) * (w // 16))
    f = min((n - 1) // 4 + 1, int(max_tokens / z))
    z = min(z, int(max_tokens / f))
    oh = round(math.sqrt(z * h / w))
    ow = int(z / oh)
    out_h, out_w, out_f = 16 * oh, 16 * ow, 4 * (f - 1) + 1

    ts = np.stack([np.arange(n, dtype=np.float32) / np.float32(fps),
                   np.arange(1, n + 1, dtype=np.float32) / np.float32(fps)], axis=1)
    targets = np.linspace(0.0, float(ts[-1].mean()), out_f, dtype=np.float32)
    idx = [int(np.nonzero((ts[:, 0] <= t) & (t <= ts[:, 1]))[0][0]) for t in targets]

    def fit_one(fr):
        if fr.shape[:2] == (out_h, out_w):
            return fr.astype(np.float32) / 127.5 - 1.0
        s = max(out_w / fr.shape[1], out_h / fr.shape[0])
        rh, rw = round(s * fr.shape[0]), round(s * fr.shape[1])
        img = Image.fromarray(fr).resize((rw, rh), Image.BICUBIC)
        top, left = (rh - out_h) // 2, (rw - out_w) // 2
        img = img.crop((left, top, left + out_w, top + out_h))
        return np.asarray(img, dtype=np.float32) / 127.5 - 1.0

    v = np.stack([fit_one(video_frames[i]) for i in idx], axis=0).transpose(3, 0, 1, 2)[None]
    if mask_frames is None:
        m = np.ones((1, 1, out_f, out_h, out_w), dtype=np.float32)
    else:
        m = np.stack([np.clip((fit_one(mask_frames[i])[:, :, 0] + 1.0) / 2.0, 0.0, 1.0)
                      for i in idx], axis=0).astype(np.float32)[None, None]
    b = (m > threshold).astype(np.float32)
    inactive = v * (1.0 - b)
    reactive = v * b
    return np.concatenate([inactive, reactive], axis=0), m, (out_h, out_w, out_f)


# ---------------------------------------------------------------------------
# 1. C1b: VACE creator parity (greyscale mask, non-4k+1 clip, rotation, video-only, images)
# ---------------------------------------------------------------------------

def test_vace_source_clip_greyscale_mask_and_non_4k_plus_1_creator_parity(tmp_path):
    from neurobrix.core.module.vision.image_dsp import vace_fold_mask_np
    from neurobrix.core.module.vision.vace_inputs import prepare_vace_inputs, vace_video_geometry

    topology = _make_vace_container(tmp_path)
    defaults = json.loads((tmp_path / "runtime" / "defaults.json").read_text(encoding="utf-8"))

    # Non-4k+1 clip: 10 frames at 80x112 -> area=64*96 -> should pick 9 frames & aspect-preserving size
    rng = np.random.default_rng(7)
    vid_frames = rng.integers(10, 245, size=(10, 80, 112, 3), dtype=np.uint8)
    # Greyscale mask with distinct levels: 0, 64 (~0.25), 127 (~0.498), 192 (~0.75), 255 (1.0)
    mask_frames = np.zeros((10, 80, 112, 3), dtype=np.uint8)
    mask_frames[:, :16, :, :] = 0
    mask_frames[:, 16:32, :, :] = 64
    mask_frames[:, 32:48, :, :] = 127
    mask_frames[:, 48:64, :, :] = 192
    mask_frames[:, 64:, :, :] = 255

    vid_path = _write_mp4(tmp_path / "clip.mp4", vid_frames, fps=8)
    mask_path = _write_mp4(tmp_path / "mask.mp4", mask_frames, fps=8)

    # Read back decoded frames (codec lossless, exact pixel values) to run creator reference on same input
    from neurobrix.core.module.vision.video_frames import decode_frames
    def _all(p):
        st = decode_frames(str(p))
        next(st)
        return np.stack([fr for _, fr in st], axis=0)
    dec_v, dec_m = _all(vid_path), _all(mask_path)

    ref_pair, ref_mask, (ref_h, ref_w, ref_f) = _creator_prepare_source_and_encode(
        dec_v, dec_m, fps=8.0, area=defaults["height"] * defaults["width"])
    assert ref_f == 9  # (10 - 1) // 4 + 1 = 3 -> 4*(3-1)+1 = 9

    geom = vace_video_geometry(tmp_path, topology, defaults, vid_path, mask_path, "vace-toy")
    assert geom == (ref_h, ref_w, ref_f)

    inputs = {}
    desc = prepare_vace_inputs(tmp_path, topology, defaults, "vace-toy", inputs,
                               height=64, width=96, num_frames=17, video_path=vid_path, mask_path=mask_path)
    assert desc == "video+mask"
    assert (inputs["global.height"], inputs["global.width"], inputs["global.num_frames"]) == (ref_h, ref_w, ref_f)
    np.testing.assert_allclose(inputs["global.image"], ref_pair, atol=1e-6)
    np.testing.assert_allclose(inputs["global.vace_pixel_mask"], ref_mask, atol=1e-6)

    # Greyscale mask MUST be preserved in pixel mask AND folded mask (not binarized!)
    pm = inputs["global.vace_pixel_mask"]
    assert np.any((pm > 0.1) & (pm < 0.4)), "greyscale level ~0.25 must survive in pixel mask"
    assert np.any((pm > 0.6) & (pm < 0.9)), "greyscale level ~0.75 must survive in pixel mask"
    folded = vace_fold_mask_np(pm, (ref_f - 1) // 4 + 1, ref_h // 8, ref_w // 8, 64)
    assert np.any((folded > 0.1) & (folded < 0.4)), "greyscale level must survive in folded mask"
    assert np.any((folded > 0.6) & (folded < 0.9)), "greyscale level must survive in folded mask"


def test_vace_video_alone_is_all_active_and_single_image_mask_broadcasts(tmp_path):
    from neurobrix.core.module.vision.vace_inputs import prepare_vace_inputs

    topology = _make_vace_container(tmp_path)
    defaults = json.loads((tmp_path / "runtime" / "defaults.json").read_text(encoding="utf-8"))
    vid_frames = np.full((5, 64, 96, 3), 200, dtype=np.uint8)
    vid_path = _write_mp4(tmp_path / "clip.mp4", vid_frames, fps=8)

    # Video alone (no mask): mask = all 1s, inactive == 0, reactive == V
    inputs = {}
    desc = prepare_vace_inputs(tmp_path, topology, defaults, "vace-toy", inputs,
                               height=64, width=96, num_frames=5, video_path=vid_path)
    assert desc == "video all-active"
    assert np.all(inputs["global.vace_pixel_mask"] == 1.0)
    assert np.all(inputs["global.image"][0] == 0.0)  # inactive is all zero
    assert np.all(inputs["global.image"][1] > 0.5)   # reactive carries the bright clip

    # Single-image mask broadcasts across all T frames
    m_arr = np.zeros((64, 96, 3), dtype=np.uint8)
    m_arr[:, 48:, :] = 255
    mask_png = tmp_path / "mask.png"
    Image.fromarray(m_arr).save(mask_png)
    inputs2 = {}
    prepare_vace_inputs(tmp_path, topology, defaults, "vace-toy", inputs2,
                        height=64, width=96, num_frames=5, video_path=vid_path, mask_path=mask_png)
    pm = inputs2["global.vace_pixel_mask"]
    assert pm.shape == (1, 1, 5, 64, 96)
    for t in range(5):
        np.testing.assert_allclose(pm[0, 0, t, :, :48], 0.0, atol=1e-5)
        np.testing.assert_allclose(pm[0, 0, t, :, 48:], 1.0, atol=1e-5)


def test_vace_first_last_both_images_and_text_only(tmp_path):
    from neurobrix.core.module.vision.vace_inputs import prepare_vace_inputs

    topology = _make_vace_container(tmp_path)
    defaults = json.loads((tmp_path / "runtime" / "defaults.json").read_text(encoding="utf-8"))

    # Text-only: zeros clip (grey 127.5 in [-1,1]), all-ones mask
    inp_txt = {}
    prepare_vace_inputs(tmp_path, topology, defaults, "vace-toy", inp_txt, height=64, width=96, num_frames=5)
    assert np.all(inp_txt["global.image"] == 0.0)
    assert np.all(inp_txt["global.vace_pixel_mask"] == 1.0)

    # First + last image: frames 0 and -1 kept (mask=0), middle frames zero & mask=1
    first = np.full((1, 3, 5, 64, 96), 0.75, dtype=np.float32)
    last = np.full((1, 3, 5, 64, 96), -0.5, dtype=np.float32)
    inp_both = {"global.image": first, "global.last_image": last}
    prepare_vace_inputs(tmp_path, topology, defaults, "vace-toy", inp_both, height=64, width=96, num_frames=5)
    pm = inp_both["global.vace_pixel_mask"]
    pair = inp_both["global.image"]
    assert "global.last_image" not in inp_both
    assert np.all(pm[:, :, 0] == 0.0) and np.all(pm[:, :, -1] == 0.0)
    assert np.all(pm[:, :, 1:-1] == 1.0)
    np.testing.assert_allclose(pair[0, :, 0], 0.75)
    np.testing.assert_allclose(pair[0, :, -1], -0.5)
    assert np.all(pair[0, :, 1:-1] == 0.0) and np.all(pair[1] == 0.0)


def test_vace_rotated_video_applies_file_rotation(tmp_path):
    from neurobrix.core.module.vision.vace_inputs import vace_video_geometry

    topology = _make_vace_container(tmp_path)
    defaults = json.loads((tmp_path / "runtime" / "defaults.json").read_text(encoding="utf-8"))
    # Stored 64(h) x 96(w), rotated 90 deg -> upright 96(h) x 64(w) (portrait!)
    from neurobrix.core.components.ffmpeg import ffmpeg_library
    frames = np.full((5, 64, 96, 3), 128, dtype=np.uint8)
    plain_path = _write_mp4(tmp_path / "plain.mp4", frames, fps=8)
    rot_path = tmp_path / "rot.mp4"
    subprocess.run([ffmpeg_library().get_ffmpeg_exe(), "-y", "-display_rotation", "90",
                    "-i", str(plain_path), "-c", "copy", str(rot_path)], check=True, capture_output=True)
    out_h, out_w, out_f = vace_video_geometry(tmp_path, topology, defaults, rot_path, None, "vace-toy")
    assert out_h > out_w, f"expected portrait after 90-deg rotation, got {out_h}x{out_w}"
    assert out_f == 5


# ---------------------------------------------------------------------------
# 2. C19: Wan2.2 dual-expert guidance_scale_2 (both branches + Prism + settle)
# ---------------------------------------------------------------------------

def test_dual_expert_guidance_scale_resolution_and_passes(tmp_path):
    from neurobrix.core.cfg_steps import guidance_passes_of
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.guidance_cascade import low_noise_guidance_scale
    from neurobrix.pytorch.prism.request_config import request_batch as pt_batch
    from neurobrix.triton.prism.request_config import request_batch as tr_batch

    topology, defaults = _make_dual_expert_container(tmp_path, g1=4.0, g2=3.0)
    # Container defaults: (4.0, 3.0)
    assert low_noise_guidance_scale(topology, defaults, {}) == 3.0
    # --cfg 5 alone applies to BOTH experts (QA point 3)
    assert low_noise_guidance_scale(topology, defaults, {"global.guidance_scale": 5.0}) == 5.0
    # --cfg 5 --cfg-2 2.5 uses 2.5 for low-noise expert
    assert low_noise_guidance_scale(topology, defaults, {"global.guidance_scale": 5.0, "global.guidance_scale_2": 2.5}) == 2.5

    # Missing guidance_scale_2 in defaults refused by name when request omits both
    topo_no_g2, defs_no_g2 = _make_dual_expert_container(tmp_path / "nog2", with_g2=False)
    with pytest.raises(ContractRefusal, match="guidance_scale_2"):
        low_noise_guidance_scale(topo_no_g2, defs_no_g2, {})

    # guidance_passes_of: 1 pass iff BOTH scales are neutral (1.0)
    assert guidance_passes_of(tmp_path, topology, 1.0, False, 1.0) == 1
    assert guidance_passes_of(tmp_path, topology, 4.0, False, 1.0) == 2
    assert guidance_passes_of(tmp_path, topology, 1.0, False, 3.0) == 2

    # Both Prism twins agree on batch_size & guidance_passes
    for rb in (pt_batch, tr_batch):
        assert rb(SimpleNamespace(cfg=1.0, cfg_2=1.0), defaults, 1, topology, tmp_path) == (1, None)
        assert rb(SimpleNamespace(cfg=1.0, cfg_2=3.0), defaults, 1, topology, tmp_path) == (2, 2)
        assert rb(SimpleNamespace(cfg=5.0, cfg_2=None), defaults, 1, topology, tmp_path) == (2, 2)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_dual_expert_iterative_loop_switches_guidance_scale_at_boundary(branch, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from tests.unit.flow.denoising_loop import Loop, put_under_the_triton_flows, tensor
    if branch == "triton":
        put_under_the_triton_flows(monkeypatch)

    recorded = []

    class RecordingCFG:
        is_enabled = True
        guidance_scale = 5.0
        guidance_scale_2 = 2.0

        def execute_component_with_cfg(self, comp, state, t, scale, image_pull=None):
            recorded.append((comp, float(t.item()) if hasattr(t, "item") else float(t), float(scale)))
            return {"output_0": state * 0.0}

    start = np.ones((1, 2, 2, 2), dtype=np.float32)
    experts = {"b_low": "denoiser_low_noise", "a_high": "denoiser"}
    profile = {
        "guidance_mode": "cfg",
        "cfg_formula": "uncond_plus_scale_diff",
        "guidance_schedule": "constant",
        "timestep_convention": "identity",
        "timestep_scale": 1.0, "timestep_dtype": "float32",
        "output_sign": 1, "out_channels": 2,
    }
    loop = Loop(branch, tmp_path, lambda name, x, t: {"output_0": x * 0.0},
                start=tensor(branch, start), profile=profile, experts=experts,
                defaults={"boundary_ratio": 0.75, "guidance_scale": 5.0, "guidance_scale_2": 2.0})
    loop.handler._cfg_engine = RecordingCFG()
    loop.handler._execute_main_loop("scheduler", list(experts), do_cfg=True, guidance_scale=5.0)

    # 4 steps: sigmas [1.0, 0.875, 0.75, 0.625] -> timesteps [1000, 875, 750, 625], boundary = 750
    assert [comp for comp, _, _ in recorded] == ["a_high", "a_high", "a_high", "b_low"]
    assert [scale for _, _, scale in recorded] == [5.0, 5.0, 5.0, 2.0]

    # Neutral low-noise expert (5.0, 1.0): a_high uses CFG (3 steps), b_low uses single pass (1 direct step)
    recorded.clear()
    direct_calls = []
    loop2 = Loop(branch, tmp_path / "neutral", lambda name, x, t: (direct_calls.append(name) or {"output_0": x * 0.0}),
                 start=tensor(branch, start), profile=profile, experts=experts,
                 defaults={"boundary_ratio": 0.75, "guidance_scale": 5.0, "guidance_scale_2": 1.0})
    cfg2 = RecordingCFG()
    cfg2.guidance_scale_2 = 1.0
    loop2.handler._cfg_engine = cfg2
    loop2.handler._execute_main_loop("scheduler", list(experts), do_cfg=True, guidance_scale=5.0)
    assert [comp for comp, _, _ in recorded] == ["a_high", "a_high", "a_high"]
    assert direct_calls == ["b_low"]


# ---------------------------------------------------------------------------
# 3. C26: VACE control_scale (both branches + RL2 zero Torch on Triton)
# ---------------------------------------------------------------------------

def test_vace_control_scale_both_branches_and_zero_torch(tmp_path):
    torch = pytest.importorskip("torch")
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.runtime.resolution.vace_spec import resolve_control_scale
    from neurobrix.pytorch.core.runtime.resolution import vace_control_conditioning as pt_vace

    # Request > container; missing container fact refused by name; negative & 0.0 allowed; NaN/Inf refused
    assert resolve_control_scale({}, {"control_scale": 1.0}) == 1.0
    assert resolve_control_scale({"global.control_scale": 0.5}, {"control_scale": 1.0}) == 0.5
    assert resolve_control_scale({"global.control_scale": 0.0}, {"control_scale": 1.0}) == 0.0
    assert resolve_control_scale({"global.control_scale": -0.5}, {"control_scale": 1.0}) == -0.5
    with pytest.raises(ContractRefusal, match="control_scale"):
        resolve_control_scale({}, {})
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            resolve_control_scale({"global.control_scale": bad}, {"control_scale": 1.0})

    spec = {"vace_layers": [0, 2, 4, 6]}
    for val in (0.5, 1.5, 0.0, -0.5):
        t = pt_vace.build_scale(spec, torch.device("cpu"), torch.float32, val)
        assert list(t.shape) == [4]
        np.testing.assert_allclose(t.numpy(), np.full((4,), val, dtype=np.float32))

    # RL2: Triton vace_control_conditioning & core vace_inputs import with ZERO torch
    code = (
        "import sys; "
        "import neurobrix.core.module.vision.vace_inputs; "
        "import neurobrix.triton.vace_control_conditioning as tv; "
        "assert 'torch' not in sys.modules, 'torch leaked into triton!'; "
        "import numpy as np; "
        "t = tv.build_scale({'vace_layers': [0, 2, 4]}, 'cpu', -0.5); "
        "assert np.allclose(t.numpy(), [-0.5, -0.5, -0.5])"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# 4. Real CLI parser + settle() + C25 Serving (_request_inputs & HTTP routes)
# ---------------------------------------------------------------------------

def test_cli_parser_and_real_settle_for_all_lot1_flags(tmp_path):
    from neurobrix.cli import create_parser
    from neurobrix.core.runtime.request_options import installed_model, settle

    parser = create_parser()
    # VACE container
    vace_dir = tmp_path / "vace"
    _make_vace_container(vace_dir)
    vace_m = installed_model(vace_dir, json.loads((vace_dir / "manifest.json").read_text(encoding="utf-8")))

    # Video + mask + control-scale -> all read; num-frames/height/width ignored with info line
    args = parser.parse_args(["run", "--model", "vace", "--prompt", "hi", "--video", "a.mp4", "--mask-image", "m.png",
                              "--control-scale", "0.75", "--num-frames", "17", "--height", "320"])
    s = settle(vace_m, vars(args))
    assert "video" not in s.unread and "mask_image" not in s.unread and "control_scale" not in s.unread
    assert "num_frames" in s.unread and "height" in s.unread and s.said is not None

    # Mask WITHOUT video on VACE -> unread with info line!
    args2 = parser.parse_args(["run", "--model", "vace", "--prompt", "hi", "--mask-image", "m.png"])
    s2 = settle(vace_m, vars(args2))
    assert "mask_image" in s2.unread and s2.said is not None

    # --last-image on VACE -> read!
    args3 = parser.parse_args(["run", "--model", "vace", "--prompt", "hi", "--last-image", "end.png"])
    s3 = settle(vace_m, vars(args3))
    assert "last_image" not in s3.unread

    # --cfg-2 on VACE (single expert) -> unread with info line
    args4 = parser.parse_args(["run", "--model", "vace", "--prompt", "hi", "--cfg-2", "2.5"])
    s4 = settle(vace_m, vars(args4))
    assert "cfg_2" in s4.unread and s4.said is not None

    # --cfg-2 on Wan2.2 (dual expert) -> read! --control-scale on Wan2.2 -> unread!
    wan_dir = tmp_path / "wan22"
    _make_dual_expert_container(wan_dir)
    wan_m = installed_model(wan_dir, json.loads((wan_dir / "manifest.json").read_text(encoding="utf-8")))
    args5 = parser.parse_args(["run", "--model", "wan22", "--prompt", "hi", "--cfg", "5", "--cfg-2", "2.5", "--control-scale", "0.5"])
    s5 = settle(wan_m, vars(args5))
    assert "cfg" not in s5.unread and "cfg_2" not in s5.unread
    assert "control_scale" in s5.unread and s5.said is not None


def test_c25_serving_engine_and_http_video_route(tmp_path):
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.openai_api import routes

    vace_dir = tmp_path / "vace"
    topology = _make_vace_container(vace_dir)
    defaults = json.loads((vace_dir / "runtime" / "defaults.json").read_text(encoding="utf-8"))
    manifest = json.loads((vace_dir / "manifest.json").read_text(encoding="utf-8"))

    eng = object.__new__(InferenceEngine)
    eng._container = SimpleNamespace(_cache_path=vace_dir)
    eng._pkg = SimpleNamespace(manifest=manifest, topology=topology, defaults=defaults, cache_path=vace_dir)

    # 1. Text-only VACE through serving _request_inputs
    class _KW(dict):
        def refuse_unread(self, *, also_read=()):
            pass
    inp, _ = eng._request_inputs("a cat", _KW({"control_scale": 0.6}))
    assert inp["global.image"].shape == (2, 3, 9, 64, 96)
    assert inp["global.vace_pixel_mask"].shape == (1, 1, 9, 64, 96)
    assert inp["global.control_scale"] == 0.6

    # 2. Video + mask through serving _request_inputs
    vid_path = _write_mp4(tmp_path / "v.mp4", np.full((5, 64, 96, 3), 180, dtype=np.uint8), fps=8)
    mask_png = tmp_path / "m.png"
    Image.fromarray(np.full((64, 96, 3), 192, dtype=np.uint8)).save(mask_png)
    inp2, _ = eng._request_inputs("edit", _KW({"video_path": str(vid_path), "mask_path": str(mask_png)}))
    assert inp2["global.image"].shape == (2, 3, 5, 64, 96)
    assert inp2["global.vace_pixel_mask"].shape == (1, 1, 5, 64, 96)

    # 3. HTTP /v1/videos/generations accepts input_video, mask_image, control_scale (incl. negative), guidance_scale_2
    vid_b64 = "data:video/mp4;base64," + base64.b64encode(vid_path.read_bytes()).decode("ascii")
    mask_b64 = "data:image/png;base64," + base64.b64encode(mask_png.read_bytes()).decode("ascii")
    captured = {}

    class FakeDoor:
        def __init__(self):
            self.daemon = SimpleNamespace(
                _engine=SimpleNamespace(model_name="vace-toy", family="video", package=eng._pkg,
                                        _container=eng._container, _pkg=eng._pkg),
                model_name="vace-toy", served_name=lambda: "vace-toy",
            )
            self.spool_root = tmp_path / "spool"

        def request_media(self, handler, route, mode, params, suffix):
            captured.update(params)
            assert Path(params["video_path"]).is_file()
            assert Path(params["mask_path"]).is_file()
            return b"FAKE_MP4"

    orig_binary = routes._binary
    routes._binary = lambda door, handler, route, mode, params, suffix: door.request_media(handler, route, mode, params, suffix)
    try:
        out = routes.videos_generations(FakeDoor(), None, {
            "model": "vace-toy",
            "prompt": "edit clip",
            "input_video": vid_b64,
            "mask_image": mask_b64,
            "control_scale": -0.25,
            "response_format": "mp4",
        })
        assert out == b"FAKE_MP4"
        assert captured["mode"] == "v2v"                       # what the container says it reads (`capabilities`)
        assert captured["control_scale"] == -0.25
        assert "video_path" in captured and "mask_path" in captured
    finally:
        routes._binary = orig_binary


def test_dual_expert_cfg_engine_and_step_scale_both_branches_cpu(tmp_path):
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.cfg.engine import CFGEngine
    from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler
    from neurobrix.triton.cfg.engine import TritonCFGEngine
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler

    topology, defaults = _make_dual_expert_container(tmp_path, g1=4.0, g2=3.0)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))

    class FakeVR:
        def __init__(self, d):
            self._d = d
        def get(self, k, default=None):
            return self._d.get(k, default)

    for EngineCls, HandlerCls in ((CFGEngine, IterativeProcessHandler), (TritonCFGEngine, TritonIterativeProcessHandler)):
        # 1. Container defaults -> (4.0, 3.0), enabled
        ctx = SimpleNamespace(
            pkg=SimpleNamespace(cache_path=tmp_path, topology=topology, defaults=defaults, manifest=manifest),
            variable_resolver=FakeVR({}),
        )
        eng = EngineCls.from_topology(ctx, lambda *a: None, lambda *a: None)
        assert eng.is_enabled and eng.guidance_scale == 4.0 and eng.guidance_scale_2 == 3.0

        # 2. --cfg 5.0 alone -> BOTH experts get 5.0
        ctx2 = SimpleNamespace(pkg=ctx.pkg, variable_resolver=FakeVR({"global.guidance_scale": 5.0}))
        eng2 = EngineCls.from_topology(ctx2, lambda *a: None, lambda *a: None)
        assert eng2.is_enabled and eng2.guidance_scale == 5.0 and eng2.guidance_scale_2 == 5.0

        # 3. --cfg 1.0 --cfg-2 1.0 -> NEITHER guides -> 1 pass (DISABLED)
        ctx3 = SimpleNamespace(pkg=ctx.pkg, variable_resolver=FakeVR({"global.guidance_scale": 1.0, "global.guidance_scale_2": 1.0}))
        eng3 = EngineCls.from_topology(ctx3, lambda *a: None, lambda *a: None)
        assert not eng3.is_enabled

        # 4. _step_cfg_scale switches strictly at t < boundary (t >= boundary -> high, t < boundary -> low)
        h = object.__new__(HandlerCls)
        h._cfg_engine = eng
        dual = {"high": "transformer", "low": "transformer_2", "boundary": 750.0}
        assert h._step_cfg_scale(dual, 900.0, 4.0) == 4.0
        assert h._step_cfg_scale(dual, 750.0, 4.0) == 4.0
        assert h._step_cfg_scale(dual, 749.9, 4.0) == 3.0


def test_carbon_audit_dual_expert_mixed_neutral_cfg_warm_media_and_torchvision_fit(tmp_path):
    pytest.importorskip("torch")
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _attach_optional_warm_kwargs
    from neurobrix.core.module.vision.vace_inputs import _fit_source_clip_frame
    from neurobrix.core.runtime.request_options import installed_model, settle
    from neurobrix.pytorch.core.cfg.engine import CFGEngine
    from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler
    from neurobrix.triton.cfg.engine import TritonCFGEngine
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler

    # 1. --cfg 1.0 --cfg-2 3.0 -> CFG enabled, 1 pass at t >= boundary, 2 passes at t < boundary (both branches)
    wan_dir = tmp_path / "wan22"
    topology, defaults = _make_dual_expert_container(wan_dir, g1=4.0, g2=3.0)
    manifest = json.loads((wan_dir / "manifest.json").read_text(encoding="utf-8"))

    class FakeVR:
        def __init__(self, d):
            self._d = d
        def get(self, k, default=None):
            return self._d.get(k, default)

    dual = {"high": "transformer", "low": "transformer_2", "boundary": 750.0}
    for EngineCls, HandlerCls in ((CFGEngine, IterativeProcessHandler), (TritonCFGEngine, TritonIterativeProcessHandler)):
        ctx = SimpleNamespace(
            pkg=SimpleNamespace(cache_path=wan_dir, topology=topology, defaults=defaults, manifest=manifest),
            variable_resolver=FakeVR({"global.guidance_scale": 1.0, "global.guidance_scale_2": 3.0}),
        )
        eng = EngineCls.from_topology(ctx, lambda *a: None, lambda *a: None)
        assert eng.is_enabled and eng.guidance_scale == 1.0 and eng.guidance_scale_2 == 3.0
        h = object.__new__(HandlerCls)
        h.ctx = ctx
        h._cfg_engine = eng
        assert h._step_uses_cfg(True, dual, "transformer", 1.0) is False
        assert h._step_uses_cfg(True, dual, "transformer_2", 3.0) is True
        assert h._step_uses_cfg(True, dual, "transformer", 4.0) is True
        assert h._step_uses_cfg(True, dual, "transformer_2", 1.0) is False

    # 2. Warm path forwards input_image, last_image, video, mask_image as resolved paths
    f_img, f_last, f_vid, f_mask = (tmp_path / n for n in ("a.png", "b.png", "v.mp4", "m.png"))
    args = SimpleNamespace(input_image=str(f_img), last_image=str(f_last), video=str(f_vid), mask_image=str(f_mask))
    kw = {}
    _attach_optional_warm_kwargs(args, kw)
    assert kw["image_path"] == str(f_img.resolve())
    assert kw["last_image_path"] == str(f_last.resolve())
    assert kw["video_path"] == str(f_vid.resolve())
    assert kw["mask_path"] == str(f_mask.resolve())

    # 3. --video + --last-image on VACE -> last_image ignored with info line
    vace_dir = tmp_path / "vace"
    _make_vace_container(vace_dir)
    vace_m = installed_model(vace_dir, json.loads((vace_dir / "manifest.json").read_text(encoding="utf-8")))
    parsed = create_parser().parse_args(["run", "--model", "vace", "--prompt", "hi", "--video", "v.mp4", "--input-image", "a.png", "--last-image", "end.png"])
    s = settle(vace_m, vars(parsed))
    assert "input_image" in s.unread and "last_image" in s.unread and s.said is not None
    import inspect
    from neurobrix.cli.commands.run import _try_warm_path
    warm_src = inspect.getsource(_try_warm_path)
    for k in ('"num_frames"', '"fps"', '"image_cfg"'):
        assert k in warm_src

    # 4. _fit_source_clip_frame parity against torchvision BICUBIC antialias=True (if torchvision installed)
    try:
        import torchvision.transforms.functional as TF
    except ImportError:
        return
    rng = np.random.default_rng(11)
    fr = rng.integers(0, 256, size=(80, 112, 3), dtype=np.uint8)
    got = _fit_source_clip_frame(fr, 64, 96, SOURCE_CLIP_SPEC["fit"])
    s_fac = max(96 / 112, 64 / 80)
    rh, rw = round(s_fac * 80), round(s_fac * 112)
    pil_ref = TF.resize(Image.fromarray(fr), [rh, rw], interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
    top, left = (rh - 64) // 2, (rw - 96) // 2
    pil_ref = TF.crop(pil_ref, top, left, 64, 96)
    ref = np.asarray(pil_ref, dtype=np.float32) / 127.5 - 1.0
    np.testing.assert_allclose(got, ref, atol=1.0 / 127.5)


def test_qa_3863_dual_expert_negative_prompt_kept_when_either_expert_guides(tmp_path):
    from neurobrix.cli import create_parser
    from neurobrix.core.runtime.request_options import installed_model, settle
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.openai_api import routes

    wan_dir = tmp_path / "wan22"
    topology, defaults = _make_dual_expert_container(wan_dir, g1=4.0, g2=3.0)
    manifest = json.loads((wan_dir / "manifest.json").read_text(encoding="utf-8"))
    wan_m = installed_model(wan_dir, manifest)
    parser = create_parser()

    # 1. CLI settle: (1, 3) -> kept, (3, 1) -> kept, (1, 1) -> dropped with info line
    for g1, g2, expect_kept in ((1.0, 3.0, True), (3.0, 1.0, True), (1.0, 1.0, False)):
        args = parser.parse_args(["run", "--model", "wan22", "--prompt", "hi",
                                  "--cfg", str(g1), "--cfg-2", str(g2), "--negative-prompt", "blur"])
        s = settle(wan_m, vars(args))
        assert ("negative_prompt" not in s.unread) is expect_kept
        if not expect_kept:
            assert s.said is not None

    # 2. Serving warm path (_request_inputs): (1, 3) & (3, 1) keep global.negative_prompt, (1, 1) drops it
    pkg = SimpleNamespace(cache_path=wan_dir, manifest=manifest, topology=topology, defaults=defaults)
    eng = object.__new__(InferenceEngine)
    eng._container = SimpleNamespace(_cache_path=wan_dir)
    eng._pkg = pkg

    class _KW(dict):
        def refuse_unread(self, *, also_read=()):
            pass

    for g1, g2, expect_kept in ((1.0, 3.0, True), (3.0, 1.0, True), (1.0, 1.0, False)):
        inp, _ = eng._request_inputs("hi", _KW({"cfg": g1, "cfg_2": g2, "negative_prompt": "blur"}))
        assert ("global.negative_prompt" in inp) is expect_kept

    # 3. HTTP /v1/videos/generations: (1, 3) & (3, 1) keep negative_prompt, (1, 1) drops it
    for g1, g2, expect_kept in ((1.0, 3.0, True), (3.0, 1.0, True), (1.0, 1.0, False)):
        captured = {}

        class FakeDoor:
            daemon = SimpleNamespace(
                _engine=SimpleNamespace(model_name="wan22", family="video", package=pkg),
                model_name="wan22", served_name=lambda: "wan22",
            )
            spool_root = tmp_path / "spool"

        orig_binary = routes._binary
        routes._binary = lambda door, handler, route, mode, params, suffix: (captured.update(params), b"MP4")[1]
        try:
            routes.videos_generations(FakeDoor(), None, {
                "model": "wan22", "prompt": "hi", "guidance_scale": g1, "guidance_scale_2": g2,
                "negative_prompt": "blur", "response_format": "mp4",
            })
        finally:
            routes._binary = orig_binary
        assert ("negative_prompt" in captured) is expect_kept



def test_3863_mutant_killers_short_mask_round_oh_exif_mask_and_planned_size(tmp_path):
    import json
    from PIL import Image
    from neurobrix.core.module.vision.vace_inputs import (
        _fit_source_clip_frame,
        prepare_vace_inputs,
        vace_source_clip_geometry,
        vace_video_geometry,
    )

    # 1. round(s * w) vs int(s * w) pixel-level mutant killer: 7x11 -> 10x10 has s=10/7 -> round=16 != int=15
    fr = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)
    fitted = _fit_source_clip_frame(fr, 10, 10, {"resample": "bicubic", "antialias": True, "align_corners": False})
    pil_ok = Image.fromarray(fr).resize((round(10 / 7 * 11), 10), Image.BICUBIC)
    left_ok = (pil_ok.width - 10) // 2
    expected = np.asarray(pil_ok.crop((left_ok, 0, left_ok + 10, 10)), dtype=np.float32) / 127.5 - 1.0
    pil_bad = Image.fromarray(fr).resize((int(10 / 7 * 11), 10), Image.BICUBIC)
    left_bad = (pil_bad.width - 10) // 2
    wrong_int = np.asarray(pil_bad.crop((left_bad, 0, left_bad + 10, 10)), dtype=np.float32) / 127.5 - 1.0
    assert np.array_equal(fitted, expected)
    assert not np.array_equal(fitted, wrong_int)

    # 2. vace_source_clip_geometry round(math.sqrt(z * h / w)) vs int():
    #    h=480, w=833, default_area=480*832 -> sqrt(1560 * 480 / 833) = 29.982 -> round=30 (oh=480) != int=29 (oh=464)
    oh, ow, nf = vace_source_clip_geometry(480, 833, 33, 480 * 832, 32760, 4, 16)
    assert oh == 480 and ow == 832 and nf == 33

    # 3. Unified _resolve_vace_video_layout: short mask clip truncates n_eff=min(9, 5)=5;
    #    still-image mask with EXIF orientation 6 keeps n_eff=9 and rotates to match video
    cv2 = pytest.importorskip("cv2")
    cdir = tmp_path / "vace_c"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "vae").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {
            "vace_layers": [0], "patch_size": [1, 2, 2],
            "vace_control_conditioning": {
                "condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1,
                "source_clip": {
                    "size": "from_clip_area", "max_tokens": 32760, "frames": "spread_to_last",
                    "fit": {"exif_transpose": True, "crop": "fill_center", "crop_start": "floor", "resample": "bicubic", "antialias": True, "align_corners": False},
                    "mask": {"fit": "as_the_clip", "channel": 0, "threshold": 0.5, "absent": "all_active"},
                },
            },
        },
    }), encoding="utf-8")
    (cdir / "components" / "vae" / "profile.json").write_text(json.dumps({
        "config": {"vae_scale_factor": 8, "temporal_compression_ratio": 4},
    }), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}
    defaults = {"height": 48, "width": 32, "num_frames": 9, "control_scale": 1.0}

    def _write_mp4(path: Path, n_frames: int, h: int, w: int, val: int) -> None:
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 16.0, (w, h))
        for _ in range(n_frames):
            wr.write(np.full((h, w, 3), val, dtype=np.uint8))
        wr.release()

    vid9 = tmp_path / "vid9.mp4"
    msk5 = tmp_path / "msk5.mp4"
    _write_mp4(vid9, 9, 48, 32, 120)
    _write_mp4(msk5, 5, 48, 32, 255)
    g_short = vace_video_geometry(cdir, topo, defaults, str(vid9), str(msk5), "vace")
    assert g_short is not None and g_short[2] == 5

    # Still-image mask 48x32 with EXIF orientation 6 (90 CW -> 32x48, h=48 w=32) does NOT truncate n_eff=9
    still_msk = tmp_path / "msk_exif.jpg"
    raw_arr = np.zeros((32, 48, 3), dtype=np.uint8)
    raw_arr[:, :24, :] = 255  # left half white -> after EXIF 6 (90 CW), top half (y < 24) of 48x32 is white
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(raw_arr).save(still_msk, exif=exif)
    g_still = vace_video_geometry(cdir, topo, defaults, str(vid9), str(still_msk), "vace")
    assert g_still is not None and g_still[2] == 9
    inp_still = {}
    res_still = prepare_vace_inputs(cdir, topo, defaults, "vace", inp_still, height=48, width=32, num_frames=9, video_path=str(vid9), mask_path=str(still_msk))
    assert res_still == "video+mask"
    pm = inp_still["global.vace_pixel_mask"]
    assert pm.shape == (1, 1, 9, 48, 32)
    assert float(pm[0, 0, 0, :20, :].mean()) > 0.9 and float(pm[0, 0, 0, 28:, :].mean()) < 0.1


def test_3863_dues_float64_mkv_mask_and_strict_fit_filter(tmp_path):
    import base64
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.module.vision.vace_inputs import _fit_source_clip_frame, spread_to_last_indices
    from neurobrix.serving.openai_api.media_params import spool_data_url

    # 1. float64->float32 timestamps + float64 linspace (creator decord + preprocessor.py:240)
    idx = spread_to_last_indices(100, 24.0, 17)
    assert len(idx) == 17 and idx[0] == 0 and idx[-1] == 99
    idx_ntsc = spread_to_last_indices(14, 24000 / 1001, 13)
    assert len(idx_ntsc) == 13 and idx_ntsc[8] == 8

    # 2. HTTP video/x-matroska keeps .mkv suffix (NOT .png!)
    b64 = base64.b64encode(b"fake_mkv_bytes").decode("ascii")
    p = spool_data_url(f"data:video/x-matroska;base64,{b64}", tmp_path, kind="image", param="mask_image", default_ext=".png")
    assert p.suffix == ".mkv"

    # 3. _fit_source_clip_frame refuses antialias=False, align_corners=True, and unknown resample
    fr = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ContractRefusal, match="antialias"):
        _fit_source_clip_frame(fr, 16, 16, {"resample": "bicubic", "antialias": False})
    with pytest.raises(ContractRefusal, match="align_corners"):
        _fit_source_clip_frame(fr, 16, 16, {"resample": "bicubic", "align_corners": True})
    with pytest.raises(ContractRefusal, match="nearest"):
        _fit_source_clip_frame(fr, 16, 16, {"resample": "nearest"})
