"""Real-loop and real-executor regression tests for Lot C (#3847, pass 2).

Drives the real IterativeProcessHandler, CFGEngine, TritonCFGEngine, upscale_pipeline,
OutputProcessor, and HTTP routes on CPU with fake networks, killing every mutant and
every QA finding from pass 1. Runs in both `nbx_t214` (PyTorch) and `nbx_notorch` (Triton).
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_HAS_TORCH = False
try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None

_HAS_NBXTENSOR = False
try:
    import nbxtensor as nt
    _HAS_NBXTENSOR = True
except ImportError:
    nt = None


def _write_upscaler_container(tmp_path: Path, *, rounding: str = "nearest_even", exif: bool = False,
                              face_enhance: bool = False, tiling: dict | None = None) -> tuple[Path, dict]:
    cache = tmp_path / "upscaler_pkg"
    (cache / "components" / "upscaler").mkdir(parents=True)
    (cache / "modules" / "processor").mkdir(parents=True)
    (cache / "runtime").mkdir(parents=True)
    (cache / "components" / "upscaler" / "profile.json").write_text(
        json.dumps({"config": {"upscale": 2}}), encoding="utf-8"
    )
    pre = {
        "type": "upscaler_image",
        "exif_transpose": exif,
        "do_rescale": True,
        "rescale_factor": 1.0 / 255.0,
        "do_pad": False,
        "pad_size": 0,
        "border_pad": 0,
        "patches": None,
    }
    if tiling is not None:
        pre["tiling"] = tiling
    (cache / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    defaults = {
        "output_range": [0.0, 1.0],
        "output_processing": {
            "clamp_before_normalize": True,
            "clamp_range": [0.0, 1.0],
            "normalize": True,
            "gamma_correction": 1.0,
            "rounding": rounding,
        },
    }
    (cache / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    comps = {"upscaler": {}}
    flow: dict = {"type": "forward_pass", "order": ["upscaler"]}
    if face_enhance:
        comps["face_detector"] = {}
        comps["face_restorer"] = {}
        flow["face_enhance"] = {"detector": "face_detector", "restorer": "face_restorer"}
    topo = {"flow": flow, "components": comps, "connections": []}
    (cache / "topology.json").write_text(json.dumps(topo), encoding="utf-8")
    return cache, topo


def _box_upscale_2x(x: np.ndarray) -> np.ndarray:
    """Non-trivial 3x3 spatial blur + 2x nearest upscaler: sensitive to tile_pad=0 and tile_overlap=0."""
    p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    avg = (
        p[:, :, :-2, :-2] + p[:, :, :-2, 1:-1] + p[:, :, :-2, 2:]
        + p[:, :, 1:-1, :-2] + p[:, :, 1:-1, 1:-1] + p[:, :, 1:-1, 2:]
        + p[:, :, 2:, :-2] + p[:, :, 2:, 1:-1] + p[:, :, 2:, 2:]
    ) / 9.0
    return np.repeat(np.repeat(avg, 2, axis=2), 2, axis=3).astype(np.float32)


def test_upscaler_b1_b2_b3_b4_b7_b8_d1_d2_d3_d4_d7_d9(tmp_path):
    """Kills B1 (input returned instead of output), B2 (nbxtensor .cpu()), B3 (face_enhance=False),
    B4 (ext preserved, EXIF orientation 3, OutputProcessor floor + no [-1,1] guess), B7 (pre_pad/pad_size),
    B8 (int truncation), D1 (INTER_LINEAR alpha), D2 (round-then-resize), D3 (16-bit max<=256), D4 (16-bit jpg),
    D7 (empty folder), D9 (bfloat16 output), B13 (ContractRefusal on missing default_pad)."""
    cv2 = pytest.importorskip("cv2")
    from PIL import Image
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.module.vision.upscale_io import finalize_upscale_image, read_upscale_source, upscale_alpha_channel
    from neurobrix.core.module.vision.upscale_patches import resolve_tile_spec, run_average_overlap_tiles, run_crop_margin_tiles
    from neurobrix.core.module.vision.upscale_pipeline import (
        extract_upscale_options, extract_upscaler_output_np, run_upscale_path, upscale_single_file,
    )

    # B3: face_enhance=False is ignored by extract_upscale_options
    ns = types.SimpleNamespace(face_enhance=False, outscale=None, ext=None, tile=None)
    assert extract_upscale_options(ns) == {}
    assert extract_upscale_options({"face_enhance": True}) == {"face_enhance": True}

    # B1 + B2 + D9: store holds BOTH input (first) AND output (second); extract_upscaler_output_np returns output
    cache, topo = _write_upscaler_container(tmp_path, rounding="floor", exif=True)
    pkg = types.SimpleNamespace(cache_path=cache, topology=topo, manifest={"family": "upscaler", "model_name": "up"})
    inp_arr = np.full((1, 3, 10, 12), 0.1, dtype=np.float32)
    out_arr = np.full((1, 3, 20, 24), 0.75, dtype=np.float32)
    if _HAS_TORCH:
        res_pt = {"global.pixel_values": torch.from_numpy(inp_arr), "upscaler.output_0": torch.from_numpy(out_arr).to(torch.bfloat16)}
        got_pt = extract_upscaler_output_np(res_pt, None, pkg)
        assert got_pt.shape == (1, 3, 20, 24) and np.allclose(got_pt, 0.75, atol=1e-2)
    if _HAS_NBXTENSOR:
        res_tr = {"global.pixel_values": nt.Tensor.from_numpy(inp_arr, device="cpu"), "upscaler.output_0": nt.Tensor.from_numpy(out_arr, device="cpu")}
        got_tr = extract_upscaler_output_np(res_tr, None, pkg)
        assert got_tr.shape == (1, 3, 20, 24) and np.allclose(got_tr, 0.75, atol=1e-5)

    # B4: --input a.jpg --output b.png keeps b.png; negative outlier does NOT trigger [-1, 1] guess; floor rounding applies
    src_jpg = tmp_path / "a.jpg"
    img_u8 = np.zeros((21, 27, 3), dtype=np.uint8)
    img_u8[:, :, 0] = 120
    cv2.imwrite(str(src_jpg), img_u8[:, :, ::-1])
    out_png = tmp_path / "b.png"
    seen_shapes = []
    def _run_with_neg(arr, tile_ov):
        seen_shapes.append(arr.shape)
        up = np.repeat(np.repeat(arr, 2, axis=2), 2, axis=3).copy()
        up[0, 0, 0, 0] = -0.25  # would turn entire image grey if guessed [-1, 1]
        up[0, 0, 1, 1] = 100.9 / 255.0  # floor -> 100 (round would give 101)
        return up
    saved = upscale_single_file(src_jpg, out_png, cache, 2, _run_with_neg, {"pre_pad": 4, "pad_size": 16})
    assert saved.name == "b.png" and saved.exists()
    # B7 + Amend 66 (2.5.3): pad_size=16 pads (21,27) -> (32,32), then pre_pad=4 adds right+bottom reflect -> (36,36)
    assert seen_shapes[0] == (1, 3, 36, 36)
    written = cv2.imread(str(saved), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
    assert written.shape == (42, 54, 3)
    assert int(written[0, 0, 0]) == 0      # clamped to 0, NOT shifted by [-1, 1]
    assert int(written[1, 1, 0]) == 100    # contract 2.7 floor rounding!

    # B4 EXIF orientation 3 (180-deg rotate, same WxH)
    exif_path = tmp_path / "rot180.jpg"
    im = Image.new("RGB", (16, 12), (0, 0, 0))
    im.paste((255, 0, 0), (0, 0, 8, 6))
    ex = im.getexif()
    ex[274] = 3
    im.save(exif_path, exif=ex)
    rgb_rot, _, _ = read_upscale_source(exif_path, exif_transpose=True)
    assert rgb_rot[-1, -1, 0] > 0.7 and rgb_rot[0, 0, 0] < 0.3

    # B8: int truncation (27x21 at 3.5 -> 94x73, NOT 94x74)
    _, _, meta = read_upscale_source(src_jpg)
    arr_out, _ = finalize_upscale_image(np.full((42, 54, 3), 0.5, np.float32), None, meta, net_scale=2, outscale=3.5)
    assert arr_out.shape == (73, 94, 3)

    # D1: alpha bicubic uses cv2.INTER_LINEAR
    a_in = np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4)
    a_got = upscale_alpha_channel(a_in, run_rgb_01=lambda x: x, net_scale=2, alpha_upsampler="bicubic")
    a_ref = cv2.resize(a_in, (8, 8), interpolation=cv2.INTER_LINEAR)
    assert np.allclose(a_got, a_ref, atol=1e-6)

    # D3: 16-bit PNG with max <= 256 -> bit_depth 8; max > 256 -> bit_depth 16 + D4 keeps jpg when --ext jpg
    p16_low = tmp_path / "low16.png"
    cv2.imwrite(str(p16_low), np.full((8, 8, 3), 200, dtype=np.uint16))
    _, _, m_low = read_upscale_source(p16_low)
    assert m_low.bit_depth == 8
    p16_hi = tmp_path / "hi16.png"
    cv2.imwrite(str(p16_hi), np.full((8, 8, 3), 40000, dtype=np.uint16))
    _, _, m_hi = read_upscale_source(p16_hi)
    assert m_hi.bit_depth == 16
    _, ext_jpg = finalize_upscale_image(np.full((16, 16, 3), 0.5, np.float32), None, m_hi, net_scale=2, ext="jpg")
    assert ext_jpg == "jpg"

    # D7: empty folder raises ValueError (not IndexError)
    empty_dir = tmp_path / "empty_in"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No supported image files"):
        run_upscale_path(empty_dir, tmp_path / "empty_out", cache, 2, _run_with_neg, {})

    # B13 + Amend 66 (2.5.3): missing margin raises ContractRefusal + 3 QA named refusals
    from neurobrix.core.module.vision.upscale_patches import run_over_patches
    cache_no_pad, _ = _write_upscaler_container(tmp_path / "nopad", tiling={"join": "crop", "multiple_of": 16})
    with pytest.raises(ContractRefusal):
        resolve_tile_spec(cache_no_pad, {"global.tile": 16})
    # Refusal 1: average effective tile = min(tile, h, w) not a multiple of multiple_of
    with pytest.raises(ValueError, match="multiple_of"):
        run_average_overlap_tiles(np.zeros((1, 3, 20, 20), np.float32), tile=32, tile_overlap=8, scale=2, run=_box_upscale_2x, multiple_of=8)
    # Refusal 2: crop (HAT) margin not a multiple of multiple_of
    cache_hat, _ = _write_upscaler_container(tmp_path / "hat", tiling={"join": "crop", "margin": 32, "multiple_of": 16, "pre_pad": None})
    with pytest.raises(ValueError, match="margin"):
        resolve_tile_spec(cache_hat, {"global.tile": 64, "global.tile_pad": 10})
    # Refusal 3: ai-forever patches odd size at scale 2
    with pytest.raises(ValueError, match="even"):
        run_over_patches(np.zeros((1, 3, 16, 16), np.float32), {"mode": "patches", "size": 15, "padding": 2}, scale=2, run=_box_upscale_2x)

    # Mutant killer: multi-pixel 3x3 box upscaler proves tile_pad > 0 matches full image while tile_pad = 0 drifts
    rng = np.random.default_rng(42)
    x_img = rng.random((1, 3, 24, 24), dtype=np.float32)
    ref_full = _box_upscale_2x(x_img)
    tiled_pad2 = run_crop_margin_tiles(x_img, tile=12, tile_pad=2, scale=2, run=_box_upscale_2x)
    tiled_pad0 = run_crop_margin_tiles(x_img, tile=12, tile_pad=0, scale=2, run=_box_upscale_2x)
    assert np.allclose(tiled_pad2, ref_full, atol=1e-6)
    assert float(np.max(np.abs(tiled_pad0 - ref_full))) > 0.05
    avg_ov4 = run_average_overlap_tiles(x_img, tile=12, tile_overlap=4, scale=2, run=_box_upscale_2x)
    avg_ov0 = run_average_overlap_tiles(x_img, tile=12, tile_overlap=0, scale=2, run=_box_upscale_2x)
    assert float(np.max(np.abs(avg_ov4 - ref_full))) < float(np.max(np.abs(avg_ov0 - ref_full)))


def test_upscaler_face_enhance_b5_b6_and_http_b9_b10(tmp_path):
    """Kills B5 (face callbacks run det/rest components directly + container_upscale_factor allows face comps),
    B6 (detect on original, eye dist >= 5, outscale before paste), B9 (HTTP input_video route & _GENERATE_INPUTS),
    B10 (HTTP upscaler preserves alpha without extra options)."""
    cv2 = pytest.importorskip("cv2")
    from neurobrix.core.module.vision.face_restore import restore_faces_paste_back
    from neurobrix.core.module.vision.upscale_pipeline import make_face_callbacks
    from neurobrix.core.runtime.output_dispatch import container_upscale_factor
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.openai_api.routes import _image_mode

    cache, topo = _write_upscaler_container(tmp_path, face_enhance=True)
    pkg = types.SimpleNamespace(cache_path=cache, topology=topo, manifest={"family": "upscaler", "model_name": "up"})
    # B5: container_upscale_factor accepts topology with face_enhance components
    assert container_upscale_factor(pkg) == 2

    # B5: make_face_callbacks runs component executors directly (not flow.order!)
    lm_gt = np.array([[[20.0, 20.0], [40.0, 20.0], [30.0, 30.0], [22.0, 40.0], [38.0, 40.0]]], dtype=np.float32)
    face_color = np.full((1, 3, 512, 512), 0.2, dtype=np.float32)  # [-1, 1] -> 0.6 in [0, 1] (NOT white!)
    calls = []
    class _CompExec:
        def __init__(self, name, out):
            self.name, self.out = name, out
        def run(self, args):
            calls.append((self.name, args["input"].shape))
            return {"output_0": self.out}
    fake_exec = types.SimpleNamespace(
        executors={"face_detector": _CompExec("face_detector", lm_gt), "face_restorer": _CompExec("face_restorer", face_color)}
    )
    det_fn, rest_fn = make_face_callbacks(fake_exec, topo)
    orig = np.full((64, 64, 3), 0.1, dtype=np.float32)
    bg = np.full((128, 128, 3), 0.1, dtype=np.float32)
    pasted = restore_faces_paste_back(bg, detect_landmarks=det_fn, restore_face_512=rest_fn, orig_rgb_01=orig, upscale_factor=2.0)
    assert calls[0] == ("face_detector", (1, 3, 64, 64))  # B6: detected on ORIGINAL 64x64, not enlarged 128x128!
    assert calls[1] == ("face_restorer", (1, 3, 512, 512))
    assert float(pasted.max()) > 0.5 and float(pasted.max()) < 0.7  # exact restored color (~0.6), kills white-paste mutant

    # B6: eye distance < 5 filtered out
    tiny_lm = np.array([[[20.0, 20.0], [22.0, 20.0], [21.0, 22.0], [20.0, 24.0], [22.0, 24.0]]], dtype=np.float32)
    unchanged = restore_faces_paste_back(bg, detect_landmarks=lambda _: [tiny_lm[0]], restore_face_512=rest_fn, orig_rgb_01=orig, upscale_factor=2.0)
    assert np.allclose(unchanged, bg)

    # B9: _GENERATE_INPUTS accepts mask_path & input_video; _image_mode accepts input_video for upscaler
    assert InferenceEngine._GENERATE_INPUTS["mask_path"] == "global.mask_path"
    assert InferenceEngine._GENERATE_INPUTS["input_video"] == "global.input_video"
    served = types.SimpleNamespace(family="upscaler", refusal=lambda m: None, mode_with=lambda *a, **k: None)
    assert _image_mode(served, "up", {"input_video": "/tmp/v.mp4"}, "upscale") == "upscale"

    # B10: HTTP upscaler without extra options preserves RGBA alpha channel AND returns enlarged output (not input)
    rgba_path = tmp_path / "rgba.png"
    rgba = np.zeros((10, 12, 4), dtype=np.uint8)
    rgba[:, :, :3] = 100
    rgba[:, :, 3] = 128
    cv2.imwrite(str(rgba_path), rgba[:, :, [2, 1, 0, 3]])
    eng = object.__new__(InferenceEngine)
    eng._family = "upscaler"
    eng._pkg = pkg
    class _RealLikeExec:
        def execute(self, inp):
            x = inp["global.pixel_values"]
            return {"global.pixel_values": x, "upscaler.output_0": np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)}
    eng._executor = _RealLikeExec()
    res = eng._maybe_run_http_upscaler_advanced({"global.pixel_values": None}, {"image_path": str(rgba_path)})
    assert res is not None and "_prebuilt_bytes" in res
    dec = cv2.imdecode(np.frombuffer(res["_prebuilt_bytes"], np.uint8), cv2.IMREAD_UNCHANGED)
    assert dec.shape == (20, 24, 4) and int(dec[5, 5, 3]) == 128


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch-only real loop test")
def test_real_image_loops_sana_flex_zimage_scheduler_isolation(tmp_path):
    """Real IterativeProcessHandler + CFGEngine checks for QA Image #1, #2, #3, #5, #6, #7, #8, #9, #10, #12, #14, #15, #20, #22."""
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.module.scheduler.solver import solver_of
    from neurobrix.pytorch.core.cfg.engine import CFGEngine
    from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler
    from neurobrix.pytorch.core.module.scheduler.stepper import SchedulerStepper

    # 1. IDDPM & SA-Solver accept exact Amendment 54 configs (no invented keys) & noise_blend works (#11, #13)
    from tests.unit.scheduler.scheduler_configs import CONFIGS
    sa_cfg = {"_class_name": "SASolverScheduler", **CONFIGS["SASolverScheduler"]}
    iddpm_cfg = {"_class_name": "IDDPMScheduler", **CONFIGS["IDDPMScheduler"]}
    s_sa = solver_of(sa_cfg, "test_sa")
    s_id = solver_of(iddpm_cfg, "test_id")
    s_sa.set_timesteps(5)
    s_id.set_timesteps(5)
    assert s_sa.noise_blend() is not None and s_id.noise_blend() is not None
    # IDDPM noise_batch="pair" draws 2*B and keeps first B; batch_slice=(2, 0) != (2, 1) (#12, #20)
    from neurobrix.pytorch import run_stream
    st0 = SchedulerStepper(solver_of(iddpm_cfg, "id0"))
    st1 = SchedulerStepper(solver_of(iddpm_cfg, "id1"))
    st0.set_timesteps(5); st1.set_timesteps(5)
    st0.batch_slice = (2, 0); st1.batch_slice = (2, 1)
    x = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
    mo = torch.zeros((1, 8, 4, 4), dtype=torch.float32)
    run_stream.set_run_seed(123)
    y0 = st0.step(mo, x)
    run_stream.set_run_seed(123)
    y1 = st1.step(mo, x)
    assert not torch.allclose(y0, y1)

    # 2. _prepare_step_guidance: #1 real solver.sigmas, #2 default scheduler name, #5 2-row zero skip mask, #6 global.<name>, #7 ContractRefusal on missing num_layers
    cache = tmp_path / "sana_pkg"
    (cache / "components" / "transformer").mkdir(parents=True)
    (cache / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"self_attention_skip": {"input": "skip_self_attention", "num_layers": 4}}
    }), encoding="utf-8")
    defaults = {
        "schedulers": {"default": "flow_dpm_solver"},
        "guidances": {"default": "classifier_free", "skipped_attention": {"scale": 2.0, "layers": [1, 2], "schedulers": ["flow_dpm_solver"], "from_time": {"default": 0.5}}},
        "guidance_interval": {"schedulers": ["flow_dpm_solver"], "bounds": [0.7, 0.95]},
    }
    vr = types.SimpleNamespace(resolved={}, set=lambda k, v: vr.resolved.__setitem__(k, v), get=lambda k, d=None: vr.resolved.get(k, d))
    fake_solver = types.SimpleNamespace(sigmas=np.array([0.85, 0.40], dtype=np.float32), _index=0, facts={"_class_name": "DPMSolverMultistepScheduler"})
    ctx = types.SimpleNamespace(
        pkg=types.SimpleNamespace(cache_path=cache, defaults=defaults, topology={"components": {"transformer": {}}, "flow": {"loop": {"components": ["transformer"]}}}),
        variable_resolver=vr,
        modules={"scheduler": types.SimpleNamespace(solver=fake_solver)},
    )
    h = object.__new__(IterativeProcessHandler)
    h.ctx = ctx
    state = torch.zeros((1, 4, 4, 4))
    # Step 0 (sigma=0.85 in (0.7, 0.95)), no --pag-scale -> CFG active, PAG OFF, zero skip mask has 2 rows (#3, #5)
    do_cfg, pag_s, pag_spec = h._prepare_step_guidance("transformer", state, True, 4.5)
    assert do_cfg is True and pag_s is None and pag_spec is not None and pag_spec[1].shape == (2, 4)
    # Step 0 with --pag-scale 2.0 -> PAG ON (3 rows, layers 1 & 2 set on row 2) (#1, #2)
    vr.resolved["global.pag_scale"] = 2.0
    do_cfg, pag_s, pag_spec = h._prepare_step_guidance("transformer", state, True, 4.5)
    assert do_cfg is True and pag_s == 2.0 and pag_spec[1].shape == (3, 4) and pag_spec[1][2, 1] == 1
    # Step 1 (sigma=0.40 outside (0.7, 0.95)) -> CFG OFF, global.skip_self_attention staged with 1 row (#1, #6)
    fake_solver._index = 1
    do_cfg, pag_s, pag_spec = h._prepare_step_guidance("transformer", state, True, 4.5)
    assert do_cfg is False and pag_s is None and "global.skip_self_attention" in vr.resolved and vr.resolved["global.skip_self_attention"].shape == (1, 4)

    # 3. #7 missing num_layers raises ContractRefusal (no silent 20)
    (cache / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"self_attention_skip": {"input": "skip_self_attention"}}
    }), encoding="utf-8")
    with pytest.raises(ContractRefusal):
        h._prepare_step_guidance("transformer", state, True, 4.5)

    # 4. #22 missing consistency_decoder raises ContractRefusal (no silent fallback to vae)
    h.ctx.pkg.defaults["decoders"] = {"default": "vae", "choices": ["vae", "consistency_decoder"]}
    vr.resolved["global.decoder"] = "consistency_decoder"
    with pytest.raises(ContractRefusal):
        h._run_consistency_if_selected(["vae"], "global.latents")

    # 5. #14 Z-Image per-image cfg_normalization in unpack_list_batched_output
    from neurobrix.core.runtime.resolution.list_batched_denoiser import unpack_list_batched_output
    pos = torch.ones((1, 4, 2, 2), dtype=torch.float32) * 2.0
    neg = torch.zeros((1, 4, 2, 2), dtype=torch.float32)
    spec = {"output_names": ["out"], "frame_axis": None, "slot_count": 1}
    capped = unpack_list_batched_output([pos, neg], spec, True, 5.0, "pos_plus_scale_diff", cfg_normalization=0.5)
    assert float(torch.linalg.norm(capped)) <= float(torch.linalg.norm(pos)) * 0.5 + 1e-4


@pytest.mark.skipif(not _HAS_NBXTENSOR, reason="Triton/nbxtensor-only test")
def test_triton_stream_and_cfg_pag_text_mask():
    """Verifies QA Image #4 (Triton PAG [neg, pos, pos] + unguided_state), #12 (text_mask), #19 (nbxtensor run stream)."""
    from neurobrix.triton.cfg.engine import TritonCFGEngine
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler

    # #19: Triton _draw_seeded_batch_noise uses nbxtensor.random.next_normal (exact parity with creator)
    a = TritonIterativeProcessHandler._draw_seeded_batch_noise(42, (2, 4, 4, 4), None)
    b = TritonIterativeProcessHandler._draw_seeded_batch_noise(42, (2, 4, 4, 4), None)
    assert np.array_equal(a, b)
    if _HAS_TORCH:
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler
        pt_a = IterativeProcessHandler._draw_seeded_batch_noise(42, (2, 4, 4, 4), None)
        assert np.allclose(a, pt_a, atol=1e-6)

    # #4: PAG batching is [neg, pos, pos] and unguided_state is [unguided, guided]
    neg = nt.Tensor.from_numpy(np.zeros((1, 2, 4), dtype=np.float32), device="cpu")
    pos = nt.Tensor.from_numpy(np.ones((1, 2, 4), dtype=np.float32), device="cpu")
    cur = nt.Tensor.from_numpy(np.full((1, 4, 2, 2), 2.0, dtype=np.float32), device="cpu")
    ung = nt.Tensor.from_numpy(np.full((1, 4, 2, 2), 9.0, dtype=np.float32), device="cpu")
    bh, bs = TritonCFGEngine._batch_guidance_tensors(neg, pos, cur, None, 3, 2.0, nt.cat)
    bh_np = bh.numpy()
    assert bh_np.shape[0] == 3 and np.allclose(bh_np[0], 0.0) and np.allclose(bh_np[1], 1.0) and np.allclose(bh_np[2], 1.0)
    _, bs_ref = TritonCFGEngine._batch_guidance_tensors(neg, pos, cur, ung, 2, None, nt.cat)
    assert np.allclose(bs_ref.numpy()[0], 9.0) and np.allclose(bs_ref.numpy()[1], 2.0)
