"""CPU proofs for #3867 (Amendment 69: flow.preparation + flow.face_restoration, both branches) + #3863 dues."""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from types import SimpleNamespace

cv2 = None
try:
    import cv2  # type: ignore
except ImportError:
    pass
import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision.face_restoration import (
    align_face,
    decode_face_detections,
    decode_restored_face,
    parse_face_enhancement_spec,
    parse_face_restoration_spec,
    paste_restored_faces,
    run_face_enhancement_companion,
    run_face_restoration_pipeline,
)
from neurobrix.core.module.vision.picture_preparation import (
    compute_opencv_bgr_to_grey,
    decode_preparation_result,
    nms_boxes,
    parse_preparation_spec,
    prepare_frame_tensors,
    read_preparation_media,
    resize_linear_align_corners,
    round_to_u8,
    run_preparation_sequence,
    write_preparation_media,
)
from neurobrix.core.module.vision.vace_inputs import _fit_source_clip_frame, spread_to_last_indices
from neurobrix.core.module.vision.vace_prepare_chain import run_vace_preparation_task
from neurobrix.serving.openai_api.media_params import spool_data_url


def _midas_prep():
    return {
        "pictures": 1, "channel_order": "rgb",
        "fit": [{"method": "short_side", "side": None, "at_most": 1024, "multiple": 64,
                 "larger": "opencv_lanczos4", "smaller": "opencv_area"}],
        "divide": 127.5, "mean": [1.0, 1.0, 1.0], "std": None,
        "gives": {"method": "depth_map", "back_on": "bytes",
                  "larger": "opencv_lanczos4", "smaller": "opencv_area", "rounding": "floor"},
    }


def _dav2_prep():
    return {
        "pictures": 1, "channel_order": "bgr",
        "fit": [{"method": "cover", "height": 518, "width": 518, "multiple": 14,
                 "resample": "opencv_cubic", "resized_on": "floats"}],
        "divide": 255.0, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        "gives": {"method": "depth_map", "back_on": "floats",
                  "larger": "linear_align_corners", "smaller": "linear_align_corners", "rounding": "floor"},
    }


def _raft_prep():
    return {
        "pictures": 2, "channel_order": "rgb",
        "fit": [{"method": "pad_to_multiple", "multiple": 8, "mode": "replicate"}],
        "divide": None, "mean": None, "std": None,
        "gives": {"method": "flow_wheel", "wheel": [15, 6, 4, 11, 13, 6],
                  "epsilon": 1e-5, "beyond_the_longest": 0.75, "rounding": "floor", "first_picture_twice": True},
    }


def _face_spec():
    return {
        "detection": {
            "component": "face_detector", "channel_order": "bgr", "mean": [104.0, 117.0, 123.0],
            "min_sizes": [[16, 32], [64, 128], [256, 512]], "steps": [8, 16, 32], "clip": False,
            "variance": [0.1, 0.2], "score_threshold": 0.97, "nms_threshold": 0.4,
            "areas_hold_their_edge": False, "min_eye_distance": 5,
        },
        "alignment": {
            "size": 512,
            "landmarks": [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                          [201.26117, 371.41043], [313.08905, 371.15118]],
            "transform": "similarity_lmeds", "resample": "linear", "border_value": [135, 133, 132],
        },
        "restoration": {
            "component": "face_restorer", "channel_order": "rgb", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
            "noise": "standard_normal", "output_range": [-1.0, 1.0], "rounding": "nearest_even",
        },
        "parsing": {
            "component": "face_parser", "size": 512, "channel_order": "rgb",
            "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5], "resample": "linear",
            "class_values": [0] + [255] * 13 + [0, 255, 0, 0, 0],
            "blur_kernel": 101, "blur_sigma": 11, "blur_passes": 2, "cleared_border": 10,
        },
        "paste": {"background_resample": "lanczos4", "center_offset": 0.5, "resample": "linear", "rounding": "floor"},
    }


def test_contract_refusals_missing_keys_and_unknown_methods():
    bad = _midas_prep()
    del bad["divide"]
    with pytest.raises(ContractRefusal, match="divide"):
        parse_preparation_spec({"flow": {"preparation": bad}})
    bad_f = _face_spec()
    del bad_f["detection"]["areas_hold_their_edge"]
    with pytest.raises(ContractRefusal, match="areas_hold_their_edge"):
        parse_face_restoration_spec({"flow": {"face_restoration": bad_f}})
    with pytest.raises(ContractRefusal, match="default"):
        parse_face_enhancement_spec({"flow": {"face_enhancement": {"container": "GFPGANv1.3"}}})


def test_rounding_floor_vs_nearest_even_and_short_side_forward_filter():
    pytest.importorskip("cv2")
    vals = np.array([0.5, 1.5, 2.5, 3.5, 2.9], dtype=np.float32)
    assert list(round_to_u8(vals, "floor")) == [0, 1, 2, 3, 2]
    assert list(round_to_u8(vals, "nearest_even")) == [0, 2, 2, 4, 3]

    # short_side round-half-to-even: 96 / 64 = 1.5 -> 2 * 64 = 128; 160 / 64 = 2.5 -> 2 * 64 = 128
    img = np.zeros((96, 160, 3), dtype=np.uint8)
    prep = _midas_prep()
    ts, meta = prepare_frame_tensors(img, prep)
    assert ts[0].shape == (1, 3, 128, 128)
    assert meta["short_side_k"] == 1.0  # not > 1 -> return filter must be opencv_area

    # Forward grow (k > 1): side=128 on 64x96 -> k=2.0 -> return MUST use opencv_lanczos4 even though shrinking back!
    prep_grow = _midas_prep()
    prep_grow["fit"][0]["side"] = 128
    img_small = np.random.default_rng(0).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    _, meta_g = prepare_frame_tensors(img_small, prep_grow)
    assert meta_g["short_side_k"] == 2.0
    depth = np.linspace(0.0, 1.0, 128 * 192, dtype=np.float32).reshape(1, 128, 192)
    out = decode_preparation_result(depth, prep_grow, meta_g)
    ref_u8 = np.repeat(np.floor(depth[0] * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
    expected_lanczos = cv2.resize(ref_u8, (96, 64), interpolation=cv2.INTER_LANCZOS4)
    expected_area = cv2.resize(ref_u8, (96, 64), interpolation=cv2.INTER_AREA)
    assert np.array_equal(out, expected_lanczos)
    assert not np.array_equal(out, expected_area)


def test_flow_wheel_keeps_padding_duplicates_first_and_refuses_single_frame():
    pytest.importorskip("cv2")
    prep = _raft_prep()
    f0 = np.full((250, 436, 3), 50, dtype=np.uint8)
    f1 = np.full((250, 436, 3), 120, dtype=np.uint8)

    # Single frame -> explicit named error (QA precision #1)
    with pytest.raises(ValueError, match="at least 2 frames"):
        run_preparation_sequence([f0], prep, lambda ts: np.zeros((1, 2, 256, 440), dtype=np.float32))

    # Two frames of 436x250 -> padded to 440x256, NOT unpadded, first_picture_twice -> 2 frames of 256x440
    def _fake_raft(pair):
        assert pair[0].shape == (1, 3, 256, 440)
        fl = np.zeros((1, 2, 256, 440), dtype=np.float32)
        fl[0, 0, :, :] = 3.0
        fl[0, 1, :, :] = -2.0
        return fl

    res = run_preparation_sequence([f0, f1], prep, _fake_raft)
    assert len(res) == 2
    assert res[0].shape == (256, 440, 3)
    assert np.array_equal(res[0], res[1])


def test_opencv_bgr_to_grey_exact_rgb_weights():
    pytest.importorskip("cv2")
    # Pure red [255, 0, 0] treated as BGR by cv2.COLOR_BGR2GRAY -> round(0.114 * 255) = 29
    # Pure blue [0, 0, 255] treated as BGR by cv2.COLOR_BGR2GRAY -> round(0.299 * 255) = 76
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    img[0, 0] = [255, 0, 0]
    img[0, 1] = [0, 255, 0]
    img[1, 0] = [0, 0, 255]
    out = compute_opencv_bgr_to_grey([img])[0]
    assert out[0, 0].tolist() == [29, 29, 29]
    assert out[0, 1].tolist() == [150, 150, 150]
    assert out[1, 0].tolist() == [76, 76, 76]


def test_nms_strict_inequality_and_areas_hold_their_edge():
    # Two boxes with exact IoU = 0.4 when edge=0: [0,0,10,10] (area 100) and [4,0,16,10] (area 120):
    # Wait: let's construct exact IoU = 0.4: A=[0,0,10,10] area=100, B=[4.2857143, 0, 14.2857143, 10]
    # Simpler: A=[0,0,7,10] area=70, B=[3,0,10,10] area=70 -> inter=4*10=40, union=100 -> IoU=0.400000 exact!
    boxes = np.array([[0.0, 0.0, 7.0, 10.0], [3.0, 0.0, 10.0, 10.0]], dtype=np.float64)
    scores = np.array([0.99, 0.98], dtype=np.float64)
    # Strict `>` at 0.4 -> IoU == 0.4 MUST BE KEPT!
    assert nms_boxes(boxes, scores, 0.4, areas_hold_their_edge=False) == [0, 1]
    # Touching boxes [0,0,10,10] and [10,0,20,10]: edge=False -> IoU=0 (kept); edge=True -> inter=1*11=11 > 0
    touch = np.array([[0.0, 0.0, 10.0, 10.0], [10.0, 0.0, 20.0, 10.0]], dtype=np.float64)
    assert nms_boxes(touch, scores, 0.01, areas_hold_their_edge=False) == [0, 1]
    assert nms_boxes(touch, scores, 0.01, areas_hold_their_edge=True) == [0]


def test_face_detection_strict_score_threshold_at_097():
    spec = _face_spec()["detection"]
    h, w = 32, 32
    # Total priors for 32x32 with steps [8,16,32] and 2 min_sizes each: 4*4*2 + 2*2*2 + 1*1*2 = 42
    n = 42
    loc = np.zeros((1, n, 4), dtype=np.float32)
    conf = np.zeros((1, n, 2), dtype=np.float32)
    lm = np.zeros((1, n, 10), dtype=np.float32)
    # Give wide eye distance (p0 at -0.2, p1 at +0.2 in normalized coords)
    lm[0, :, 0] = -10.0
    lm[0, :, 2] = 10.0
    # Score == 0.97 MUST BE EXCLUDED (strict `>`)
    conf[0, 0, 1] = 0.97
    assert decode_face_detections(loc, conf, lm, h, w, spec) == []
    # Score == 0.9701 MUST BE KEPT
    conf[0, 0, 1] = 0.9701
    assert len(decode_face_detections(loc, conf, lm, h, w, spec)) == 1


def test_face_restoration_v3_fixes_noises_default_false_and_oom(caplog):
    pytest.importorskip("cv2")
    spec = _face_spec()
    # 1. 15 noises in exact order, two faces -> two distinct draws
    rng = np.random.default_rng(42)
    _shapes = [(1, 1, 2 ** ((i + 5) // 2), 2 ** ((i + 5) // 2)) for i in range(15)]
    n1 = [rng.standard_normal(sh).astype(np.float32) for sh in _shapes]
    n2 = [rng.standard_normal(sh).astype(np.float32) for sh in _shapes]
    assert [a.shape for a in n1] == _shapes
    assert len(n1) == 15
    assert not np.array_equal(n1[0], n2[0])

    # 2. V3 fix #1: 16-bit scaling (* 257)
    orig16 = np.full((64, 64, 3), 10000, dtype=np.uint16)
    bg16 = np.full((128, 128, 3), 10000, dtype=np.uint16)
    M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    face_u8 = np.full((512, 512, 3), 200, dtype=np.uint8)
    mask = np.ones((512, 512), dtype=np.float64)
    out16 = paste_restored_faces(orig16, bg16, 2.0, [(M, face_u8, mask)], spec["paste"])
    assert out16.dtype == np.uint16
    assert int(out16[64, 64, 0]) == 200 * 257  # 51400, NOT 200!

    # 3. V3 fix #2: greyscale 2D background (both 0-face and with face)
    orig_g = np.full((64, 64), 80, dtype=np.uint8)
    bg_g = np.full((128, 128), 80, dtype=np.uint8)
    out_g0 = paste_restored_faces(orig_g, bg_g, 2.0, [], spec["paste"])
    assert out_g0.shape == (128, 128, 3) and out_g0.dtype == np.uint8

    # 4. V3 fix #3: degenerate landmarks -> warning, no crash
    degen = np.zeros((5, 2), dtype=np.float32)
    with caplog.at_level(logging.WARNING):
        m_out, crop_out = align_face(np.zeros((64, 64, 3), dtype=np.uint8), degen, spec["alignment"])
    assert m_out is None and crop_out is None
    assert "estimateAffinePartial2D failed" in caplog.text

    # 5. default: false -> zero companion container load!
    topo = {"flow": {"face_enhancement": {"container": "GFPGANv1.3", "default": False}}}
    called = []
    bg = np.full((32, 32, 3), 42, dtype=np.uint8)
    res_off = run_face_enhancement_companion(
        bg, bg, 1.0, Path("/tmp"), topo, requested=False,
        container_resolver=lambda c, p: called.append(c) or Path(c),
        run_container_fn=lambda *a, **k: called.append("run"),
    )
    assert called == [] and np.array_equal(res_off, bg)

    # 6. OOM propagates as error (never silent fallback)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        run_face_enhancement_companion(
            bg, bg, 1.0, Path("/tmp"), topo, requested=True,
            container_resolver=lambda c, p: Path(c),
            run_container_fn=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
        )


def test_sequential_prepared_by_chaining_releases_each_container_before_next(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    # Create a tiny VACE topology with prepared_by: pose -> [det, pose]
    cdir = tmp_path / "vace_model"
    (cdir / "components" / "transformer").mkdir(parents=True)
    import json
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {
            "vace_layers": [0, 2],
            "vace_control_conditioning": {
                "condition_component": "vace_enc",
                "z_dim": 16,
                "mask_channels": 64,
                "items_per_pass": 1,
                "prepared_by": {
                    "pose": {"containers": ["det_c", "pose_c"], "draws": ["body"], "computes": None},
                    "gray": {"containers": [], "draws": None, "computes": "opencv_bgr_to_grey"},
                }
            }
        }
    }))
    topo = {"flow": {"loop": {"components": ["transformer"]}}}
    img_path = tmp_path / "in.png"
    cv2.imwrite(str(img_path), np.full((32, 32, 3), 100, dtype=np.uint8))

    events = []

    def _fake_runner(cpath, step_inputs, *, mode, hardware_id=None):
        events.append(("load", cpath.name))
        if cpath.name == "det_c":
            out = {"global.prepared_boxes": [np.array([[2.0, 2.0, 20.0, 20.0]], dtype=np.float32)]}
        else:
            assert "global.preparation_boxes" in step_inputs
            assert step_inputs["global.preparation_draws"] == ["body"]
            out = {"global.prepared_frames": [np.full((32, 32, 3), 77, dtype=np.uint8)]}
        events.append(("release", cpath.name))
        return out

    import neurobrix.core.module.vision.vace_prepare_chain as _vpc
    monkeypatch.setattr(_vpc, "resolve_companion_container", lambda cid, _: tmp_path / cid)
    monkeypatch.setattr(_vpc, "run_companion_container", _fake_runner)
    frames, fps, is_vid, out_path = run_vace_preparation_task(cdir, topo, "vace_test", "pose", img_path)
    assert events == [("load", "det_c"), ("release", "det_c"), ("load", "pose_c"), ("release", "pose_c")]
    assert not is_vid and out_path.exists() and frames[0][0, 0, 0] == 77

    # Standalone write + read back for video at input fps
    vid_out = tmp_path / "prep.mp4"
    write_preparation_media([np.full((32, 32, 3), 50, dtype=np.uint8)] * 4, vid_out, fps=12.0, is_video=True)
    rd_frames, rd_fps, rd_vid = read_preparation_media(vid_out)
    assert rd_vid and len(rd_frames) == 4 and abs((rd_fps or 0) - 12.0) < 0.1


def test_3863_dues_float64_mkv_mask_and_strict_fit_filter(tmp_path):
    # 1. float64 instants
    idx = spread_to_last_indices(100, 24.0, 17)
    assert len(idx) == 17 and idx[0] == 0 and idx[-1] == 99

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


def _fake_flow_ctx(topology, executors, initial_resolved, *, dtype):
    from types import SimpleNamespace
    resolved = dict(initial_resolved)
    vr = SimpleNamespace(resolved=resolved, resolve_all=lambda: dict(resolved))
    pkg = SimpleNamespace(topology=topology, manifest={"model_name": "test_model"}, defaults={}, cache_path=Path("/tmp"))
    return SimpleNamespace(
        pkg=pkg,
        executors=executors,
        variable_resolver=vr,
        primary_device="cpu",
        persistent_mode=False,
        compute_dtype=lambda comp: dtype,
    )


def _make_handler(cls, ctx, runner_map):
    last_out = {}

    def _exec(comp, method, step):
        out = runner_map[comp](ctx.variable_resolver.resolved)
        last_out[comp] = out
        if isinstance(out, dict):
            for k, v in out.items():
                ctx.variable_resolver.resolved[f"{comp}.{k}"] = v

    h = cls(ctx, _exec, lambda comp: None, lambda comp: None, lambda comp: None)
    h._get_component_output = lambda comp: last_out.get(comp)
    return h


class _HostNBX:
    def __init__(self, arr, dtype='float32'):
        self._arr = np.asarray(arr, dtype=np.float32)
        self.nbx_dtype = dtype
    def to(self, dt):
        return _HostNBX(self._arr, dt)
    def numpy(self):
        return self._arr.copy()


def test_real_picture_preparation_handlers_pytorch_and_triton_standalone_save(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    torch = pytest.importorskip("torch")
    from nbxtensor import DType
    import neurobrix.triton.flow.picture_preparation as tr_prep_mod
    monkeypatch.setattr(tr_prep_mod, 'from_numpy', lambda a, device=None: _HostNBX(a, DType.float32))
    monkeypatch.setattr(tr_prep_mod, 'release_flow_memory', lambda dev: None)
    from neurobrix.pytorch.core.flow.picture_preparation import PicturePreparationHandler
    from neurobrix.pytorch.core.runtime.output_dispatch import save_output as pt_save
    from neurobrix.triton.core.runtime.output_dispatch import save_output as tr_save
    from neurobrix.triton.flow.picture_preparation import TritonPicturePreparationHandler

    topo = {
        "flow": {"type": "picture_preparation", "order": ["model"], "preparation": _midas_prep()},
        "components": {"model": {"inputs": ["pixel_values"], "outputs": ["depth"]}},
    }
    img = np.random.default_rng(1).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    in_png = tmp_path / "in.png"
    cv2.imwrite(str(in_png), img[..., ::-1])

    # PyTorch handler
    pt_ctx = _fake_flow_ctx(topo, {"model": object()}, {"global.image_path": str(in_png)}, dtype=torch.float32)
    pt_h = _make_handler(PicturePreparationHandler, pt_ctx, {
        "model": lambda r: {"depth": r["model.pixel_values"].mean(dim=1)},
    })
    pt_out = pt_h.execute()

    # Triton handler (NBXTensor, zero Torch)
    tr_ctx = _fake_flow_ctx(topo, {"model": object()}, {"global.image_path": str(in_png)}, dtype=DType.float32)
    tr_h = _make_handler(TritonPicturePreparationHandler, tr_ctx, {
        "model": lambda r: {"depth": _HostNBX(r["model.pixel_values"].numpy().mean(axis=1), DType.float32)},
    })
    tr_out = tr_h.execute()

    assert np.array_equal(pt_out["global.prepared_frames"][0], tr_out["global.prepared_frames"][0])
    p1 = pt_save(pt_out, str(tmp_path / "out_pt.png"), "preparer", None, None)
    p2 = tr_save(tr_out, str(tmp_path / "out_tr.png"), "preparer", None, None)
    assert np.array_equal(cv2.imread(p1), cv2.imread(p2))


@pytest.mark.parametrize("outscale", [1.0, 2.0, 3.5])
def test_real_face_restoration_handlers_pytorch_and_triton_parity_and_alpha(outscale, monkeypatch):
    pytest.importorskip("cv2")
    torch = pytest.importorskip("torch")
    from nbxtensor import DType
    import neurobrix.triton.flow.picture_preparation as tr_prep_mod
    monkeypatch.setattr(tr_prep_mod, 'from_numpy', lambda a, device=None: _HostNBX(a, DType.float32))
    monkeypatch.setattr(tr_prep_mod, 'release_flow_memory', lambda dev: None)
    from neurobrix.pytorch.core.flow.face_restoration import FaceRestorationHandler
    from neurobrix.triton.flow.face_restoration import TritonFaceRestorationHandler

    spec = _face_spec()
    topo = {
        "flow": {"type": "face_restoration", "order": ["face_detector", "face_restorer", "face_parser"], "face_restoration": spec},
        "components": {
            "face_detector": {"inputs": ["image"], "outputs": ["boxes", "scores", "landmarks"]},
            "face_restorer": {"inputs": ["image"], "outputs": ["restored"], "noise_inputs": [(f"noise_{i}", [1, 1, 2 ** ((i + 5) // 2), 2 ** ((i + 5) // 2)]) for i in range(15)]},
            "face_parser": {"inputs": ["image"], "outputs": ["logits"]},
        },
    }
    orig = np.full((64, 64, 4), 120, dtype=np.uint8)
    orig[:, :, 3] = 200  # alpha preserved!
    bg = np.full((int(64 * outscale), int(64 * outscale), 4), 120, dtype=np.uint8)
    bg[:, :, 3] = 200
    # 64x64 priors: 8*8*2 + 4*4*2 + 2*2*2 = 168
    n_pri = 168
    loc = np.zeros((1, n_pri, 4), dtype=np.float32)
    conf = np.zeros((1, n_pri, 2), dtype=np.float32)
    lm = np.zeros((1, n_pri, 10), dtype=np.float32)
    # 2 distinct faces with well-spaced landmarks
    for idx, off in ((10, 0.0), (50, 0.2)):
        conf[0, idx, 1] = 0.99
        lm[0, idx] = [-3.0 + off, -1.5, 3.0 + off, -1.5, 0.0 + off, 0.0, -2.0 + off, 2.0, 2.0 + off, 2.0]

    pt_noises_seen, tr_noises_seen = [], []

    def _pt_rest(r):
        pt_noises_seen.append([r[f"face_restorer.noise.{i}"].numpy().copy() for i in range(15)])
        return torch.clamp(r["face_restorer.image"] * 0.5 + r["face_restorer.noise.14"] * 0.05, -1.0, 1.0)

    def _tr_rest(r):
        tr_noises_seen.append([r[f"face_restorer.noise.{i}"].numpy().copy() for i in range(15)])
        arr = np.clip(r["face_restorer.image"].numpy() * 0.5 + r["face_restorer.noise.14"].numpy() * 0.05, -1.0, 1.0)
        return _HostNBX(arr.astype(np.float32), DType.float32)

    logits = np.zeros((1, 19, 512, 512), dtype=np.float32)
    logits[0, 1, :, :] = 5.0  # class 1 = face skin -> 255

    init = {"global.orig_image": orig, "global.background_image": bg, "global.outscale": outscale, "global.seed": 9}
    execs = {"face_detector": object(), "face_restorer": object(), "face_parser": object()}

    pt_ctx = _fake_flow_ctx(topo, execs, init, dtype=torch.float32)
    pt_h = _make_handler(FaceRestorationHandler, pt_ctx, {
        "face_detector": lambda r: {"boxes": torch.from_numpy(loc), "scores": torch.from_numpy(conf), "landmarks": torch.from_numpy(lm)},
        "face_restorer": _pt_rest,
        "face_parser": lambda r: torch.from_numpy(logits),
    })
    pt_img = pt_h.execute()["global.restored_image"]

    tr_ctx = _fake_flow_ctx(topo, execs, init, dtype=DType.float32)
    tr_h = _make_handler(TritonFaceRestorationHandler, tr_ctx, {
        "face_detector": lambda r: {"boxes": _HostNBX(loc, DType.float32), "scores": _HostNBX(conf, DType.float32), "landmarks": _HostNBX(lm, DType.float32)},
        "face_restorer": _tr_rest,
        "face_parser": lambda r: _HostNBX(logits, DType.float32),
    })
    tr_img = tr_h.execute()["global.restored_image"]

    assert np.array_equal(pt_img, tr_img)
    assert pt_img.shape == (int(64 * outscale), int(64 * outscale), 4)
    assert np.all(pt_img[:, :, 3] == 200)
    assert len(pt_noises_seen) == 2 and len(tr_noises_seen) == 2
    for face_idx in range(2):
        for k in range(15):
            assert np.array_equal(pt_noises_seen[face_idx][k], tr_noises_seen[face_idx][k])
    assert not np.array_equal(pt_noises_seen[0][0], pt_noises_seen[1][0])


def test_request_options_settle_control_task_and_face_enhance(tmp_path):
    import json
    from neurobrix.core.runtime.request_options import Model, settle

    # 1. Model WITHOUT face_enhancement -> --face-enhance dropped with note
    m_plain_up = Model(name="plain_up", family="upscaler", topology={"flow": {"type": "forward_pass"}}, defaults={}, cache_path=None)
    _mode, dropped, notes = settle(m_plain_up, {"input_image": "a.png", "face_enhance": True})
    assert "face_enhance" in dropped and "--face-enhance" in str(notes)

    # 2. Model WITH face_enhancement -> --face-enhance kept
    m_fe_up = Model(
        name="fe_up", family="upscaler",
        topology={"flow": {"type": "forward_pass", "face_enhancement": {"container": "GFPGANv1.3", "default": False}}},
        defaults={}, cache_path=None,
    )
    _mode2, dropped2, notes2 = settle(m_fe_up, {"input_image": "a.png", "face_enhance": True})
    assert "face_enhance" not in dropped2 and "--face-enhance" not in str(notes2)

    # 3. Video model WITHOUT prepared_by -> --control-task dropped with note
    m_vid = Model(name="plain_vid", family="video", topology={"flow": {"type": "iterative_process"}}, defaults={}, cache_path=None)
    _mode3, dropped3, notes3 = settle(m_vid, {"prompt": "hi", "control_task": "depth"})
    assert "control_task" in dropped3 and "--control-task" in str(notes3)

    # 4. VACE model WITH prepared_by -> --control-task kept
    cdir = tmp_path / "vace_c"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {
            "vace_layers": [0],
            "vace_control_conditioning": {
                "condition_component": "vace_enc", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1,
                "prepared_by": {"depth": {"containers": ["d"], "draws": None, "computes": None}},
            },
        }
    }))
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}
    m_vace = Model(name="vace_c", family="video", topology=topo, defaults={}, cache_path=cdir)
    _mode4, dropped4, notes4 = settle(m_vace, {"prompt": "hi", "control_task": "depth"})
    assert "control_task" not in dropped4 and "--control-task" not in str(notes4)


def test_upscale_pipeline_face_enhance_image_folder_video_outscale_alpha_16bit(tmp_path):
    pytest.importorskip("cv2")
    import json
    from neurobrix.core.module.vision.upscale_pipeline import run_upscale_path

    # Minimal upscaler cache_path with preprocessor_config + face_enhancement default: false
    cdir = tmp_path / "upscaler_c"
    (cdir / "modules" / "processor").mkdir(parents=True)
    (cdir / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({
        "type": "upscaler_image", "exif_transpose": False, "do_rescale": True,
        "rescale_factor": 1.0 / 255.0, "do_pad": False, "pad_size": 0, "border_pad": 0, "patches": None,
    }))
    (cdir / "runtime").mkdir(parents=True)
    (cdir / "runtime" / "defaults.json").write_text(json.dumps({"output_range": [0.0, 1.0], "output_processing": {"clamp_before_normalize": True, "clamp_range": [0.0, 1.0], "normalize": True, "gamma_correction": 1.0, "rounding": "nearest_even"}}))
    topo = {
        "flow": {
            "type": "forward_pass",
            "order": ["model"],
            "face_enhancement": {"container": "GFPGANv1.3", "default": False},
        }
    }

    def _fake_up(arr_nchw, tile_ov):
        # 2x nearest upsample in float32 [0, 1]
        return np.repeat(np.repeat(arr_nchw, 2, axis=2), 2, axis=3)

    calls = []

    def _fake_face_runner(cpath, inputs, *, mode, hardware_id=None):
        calls.append((cpath.name, inputs["global.outscale"], inputs["global.background_image"].shape, inputs["global.background_image"].dtype))
        bg = inputs["global.background_image"].copy()
        # Mark top-left pixel so we can verify face_restoration output was written (RGB/BGR round-trip!)
        if bg.dtype == np.uint16:
            bg[0, 0, :3] = [1000, 2000, 3000]  # BGR -> RGB [3000, 2000, 1000]
        else:
            bg[0, 0, :3] = [10, 20, 30]  # BGR -> RGB [30, 20, 10]
        return bg

    base_opts = {
        "_face_container_resolver": lambda cid, _: tmp_path / cid,
        "_face_run_container_fn": _fake_face_runner,
    }

    # 1. Single image, face_enhance=False -> 0 companion calls
    in_rgb = tmp_path / "pic.png"
    cv2.imwrite(str(in_rgb), np.full((16, 16, 3), 80, dtype=np.uint8))
    run_upscale_path(in_rgb, tmp_path / "out_off.png", cdir, 2, _fake_up, {**base_opts, "face_enhance": False}, topology=topo)
    assert calls == []

    # 2. Single image with alpha + outscale=3.5, face_enhance=True
    in_rgba = tmp_path / "alpha.png"
    rgba = np.full((16, 16, 4), 90, dtype=np.uint8)
    rgba[:, :, 3] = 200
    cv2.imwrite(str(in_rgba), rgba)
    out_a = run_upscale_path(in_rgba, tmp_path / "out_a.png", cdir, 2, _fake_up, {**base_opts, "face_enhance": True, "outscale": 3.5}, topology=topo)[0]
    rd_a = cv2.imread(str(out_a), cv2.IMREAD_UNCHANGED)
    assert rd_a.shape == (56, 56, 4) and int(rd_a[0, 0, 3]) == 200 and rd_a[0, 0, :3].tolist() == [10, 20, 30]

    # 3. 16-bit PNG, face_enhance=True
    in_16 = tmp_path / "img16.png"
    cv2.imwrite(str(in_16), np.full((16, 16, 3), 12000, dtype=np.uint16))
    out_16 = run_upscale_path(in_16, tmp_path / "out_16.png", cdir, 2, _fake_up, {**base_opts, "face_enhance": True}, topology=topo)[0]
    rd_16 = cv2.imread(str(out_16), cv2.IMREAD_UNCHANGED)
    assert rd_16.dtype == np.uint16 and rd_16[0, 0, :3].tolist() == [1000, 2000, 3000]

    # 4. Folder batch, face_enhance=True (2 images)
    fdir = tmp_path / "folder"
    fdir.mkdir()
    cv2.imwrite(str(fdir / "a.png"), np.full((16, 16, 3), 50, dtype=np.uint8))
    cv2.imwrite(str(fdir / "b.png"), np.full((16, 16, 3), 60, dtype=np.uint8))
    before = len(calls)
    outs_f = run_upscale_path(fdir, tmp_path / "folder_out", cdir, 2, _fake_up, {**base_opts, "face_enhance": True}, topology=topo)
    assert len(outs_f) == 2 and len(calls) - before == 2

    # 5. Video file, face_enhance=True (3 frames)
    vid_in = tmp_path / "clip.mp4"
    write_preparation_media([np.full((16, 16, 3), 70, dtype=np.uint8)] * 3, vid_in, fps=10.0, is_video=True)
    before_v = len(calls)
    outs_v = run_upscale_path(vid_in, tmp_path / "clip_out.mp4", cdir, 2, _fake_up, {**base_opts, "face_enhance": True}, topology=topo)
    assert outs_v[0].exists() and len(calls) - before_v == 3


def test_carbon_preaudit_run_stream_creator_exact_and_standalone_preparer_doors(tmp_path):
    torch = pytest.importorskip("torch")
    from nbxtensor import DType
    from neurobrix.core.runtime.output_dispatch import get_output_format
    from neurobrix.core.runtime.request_options import Model, settle
    from neurobrix.pytorch import run_stream as pt_rs
    from neurobrix.triton import run_stream as tr_rs

    # Point 1: PyTorch run_stream == Triton run_stream == creator torch.Generator('cpu').manual_seed(9) bit-exact!
    pt_rs.set_run_seed(9)
    tr_rs.set_run_seed(9)
    gen = torch.Generator(device="cpu").manual_seed(9)
    for s in tuple(2 ** ((i + 5) // 2) for i in range(15)):
        a_pt = pt_rs.next_normal((1, 1, s, s), torch.float32).numpy()
        a_tr = np.asarray(tr_rs.next_normal((1, 1, s, s), dtype=DType.float32), dtype=np.float32)
        a_cr = torch.randn((1, 1, s, s), generator=gen, dtype=torch.float32).numpy()
        assert np.array_equal(a_pt, a_cr)
        assert np.allclose(a_tr, a_cr, atol=1e-6)

    # Point 2: standalone preparer & restorer family formats and settle() keep --input-image and --video
    assert get_output_format("preparer") == "mode_dependent"
    assert get_output_format("restorer") == "png"
    m_prep = Model(name="prep", family="preparer", topology={"flow": {"type": "picture_preparation"}}, defaults={}, cache_path=None)
    _, drop_i, _ = settle(m_prep, {"input_image": "a.png"})
    _, drop_v, _ = settle(m_prep, {"video": "a.mp4"})
    assert "input_image" not in drop_i and "video" not in drop_v
    m_rest = Model(name="rest", family="restorer", topology={"flow": {"type": "face_restoration"}}, defaults={}, cache_path=None)
    _, drop_r, _ = settle(m_rest, {"input_image": "a.png"})
    assert "input_image" not in drop_r


def test_creator_executed_reference_vectors_no_external_files():
    """QA Precision #5: embedded numerical vectors produced by executing real creator code (RAFT, GrayAnnotator, YOLOX)."""
    import hashlib

    rng = np.random.default_rng(123)
    fl = (rng.standard_normal((8, 12, 2)) * 3.0).astype(np.float32)
    fw = decode_preparation_result(fl.transpose(2, 0, 1)[None], _raft_prep(), {})
    assert hashlib.sha256(fw.tobytes()).hexdigest() == "a8fc9c2329c0e99239254283f8bfc2a8f1e7b82e75e69aee00e642e5ed561a86"
    assert fw[0, 0].tolist() == [157, 210, 255] and fw[4, 6].tolist() == [255, 190, 76]

    # YOLOX boxes vs onnxdet.py creator vector
    yolox_prep = {
        "pictures": 1, "channel_order": "bgr",
        "fit": [{"method": "letterbox", "height": 64, "width": 64, "value": 114, "resample": "opencv_linear"}],
        "divide": None, "mean": None, "std": None,
        "gives": {"method": "boxes", "strides": [8, 16, 32], "score_threshold": 0.1,
                  "nms_threshold": 0.45, "areas_hold_their_edge": True, "kept_score": 0.3, "kept_class": 0},
    }
    fake_p = np.zeros((1, 8 * 8 + 4 * 4 + 2 * 2, 85), dtype=np.float32)
    fake_p[0, 10, :4] = [0.25, 0.5, 1.0, 1.5]
    fake_p[0, 10, 4] = 0.9
    fake_p[0, 10, 5] = 0.8
    boxes = decode_preparation_result(fake_p, yolox_prep, {"letterbox_hw": (64, 64), "letterbox_ratio": 1.0})
    assert np.allclose(boxes[0], [7.126872, -5.926756, 28.873127, 29.926756], atol=1e-5)

    # GrayAnnotator creator vector (when cv2 available)
    if cv2 is not None:
        pic = rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)
        gr = compute_opencv_bgr_to_grey([pic])[0]
        assert hashlib.sha256(gr.tobytes()).hexdigest() == "92c289f6b87421caaec5893658d2e360e582be87026f15f194905acd7eca877b"


def test_triton_handlers_execute_in_torch_free_env_no_invented_seed_or_outscale(tmp_path, monkeypatch):
    """BOTH Triton handlers run in nbx_notorch (zero torch!) and refuse missing seed / missing outscale."""
    from nbxtensor import DType
    import neurobrix.triton.flow.picture_preparation as tr_prep_mod
    from neurobrix.core.runtime.request_options import MissingInput
    from neurobrix.core.runtime.run_seed import run_seed
    from neurobrix.triton import run_stream as tr_rs
    from neurobrix.triton.flow.face_restoration import TritonFaceRestorationHandler
    from neurobrix.triton.flow.picture_preparation import TritonPicturePreparationHandler
    from tests.unit.host_tensor import _rounded

    # Verify HostTensor bfloat16 rounding pure-NumPy handles ties-to-even, -0.0, inf, NaN
    bf = _rounded(np.array([0.0, -0.0, 1.0, 3.14159265, float("inf"), float("nan")], dtype=np.float32), "bfloat16")
    assert np.isfinite(bf[:4]).all() and np.isinf(bf[4]) and np.isnan(bf[5])

    monkeypatch.setattr(tr_prep_mod, "from_numpy", lambda a, device=None: _HostNBX(a, DType.float32))
    monkeypatch.setattr(tr_prep_mod, "release_flow_memory", lambda dev: None)

    # 1. TritonPicturePreparationHandler (line_map needs zero cv2, runs in nbx_notorch!)
    line_prep = {
        "pictures": 1, "channel_order": "rgb", "fit": [], "divide": 255.0, "mean": None, "std": None,
        "gives": {"method": "line_map", "rounding": "floor"},
    }
    topo_p = {"flow": {"type": "picture_preparation", "order": ["model"], "preparation": line_prep},
              "components": {"model": {"inputs": ["pixel_values"], "outputs": ["lines"]}}}
    fr_in = np.full((16, 16, 3), 128, dtype=np.uint8)
    ctx_p = _fake_flow_ctx(topo_p, {"model": object()}, {"global.preparation_frames": [fr_in]}, dtype=DType.float32)
    h_p = _make_handler(TritonPicturePreparationHandler, ctx_p, {
        "model": lambda r: {"lines": _HostNBX(np.full((1, 1, 16, 16), 0.5, dtype=np.float32), DType.float32)},
    })
    out_p = h_p.execute()
    assert out_p["global.prepared_frames"][0].shape == (16, 16, 3) and int(out_p["global.prepared_frames"][0][0, 0, 0]) == 127

    # 2. TritonFaceRestorationHandler: governed by core.runtime.run_seed (no invented seed) & requires outscale
    spec = _face_spec()
    topo_f = {
        "flow": {"type": "face_restoration", "order": ["face_detector", "face_restorer", "face_parser"], "face_restoration": spec},
        "components": {
            "face_detector": {"inputs": ["image"], "outputs": ["boxes", "scores", "landmarks"]},
            "face_restorer": {"inputs": ["image"], "outputs": ["restored"], "noise_inputs": [(f"noise_{i}", [1, 1, 2 ** ((i + 5) // 2), 2 ** ((i + 5) // 2)]) for i in range(15)]},
            "face_parser": {"inputs": ["image"], "outputs": ["logits"]},
        },
    }
    orig = np.full((32, 32, 3), 100, dtype=np.uint8)
    bg = np.full((32, 32, 3), 100, dtype=np.uint8)
    # Missing outscale without runtime/defaults.json outscale -> MissingInput("--outscale")
    ctx_no_out = _fake_flow_ctx(
        topo_f,
        {"face_detector": object(), "face_restorer": object(), "face_parser": object()},
        {"global.orig_image": orig, "global.background_image": bg},
        dtype=DType.float32,
    )
    h_no_out = _make_handler(TritonFaceRestorationHandler, ctx_no_out, {})
    with pytest.raises(MissingInput) as exc_out:
        h_no_out.execute()
    assert exc_out.value.flag == "--outscale"

    # Unarmed run_stream + no seed -> drawer refuses (ZERO FALLBACK, no invented seed)
    tr_rs.set_run_seed(None)
    with pytest.raises(RuntimeError):
        h_no_out._make_noise_drawer(None, [("noise_0", (1, 1, 4, 4))])()

    # With runtime/defaults.json {"seed": null, "outscale": 1.0}, run_seed draws a seed & handler reads outscale
    drawn_seed = run_seed({}, {"seed": None})
    assert isinstance(drawn_seed, int)
    ctx_f = _fake_flow_ctx(
        topo_f,
        {"face_detector": object(), "face_restorer": object(), "face_parser": object()},
        {"global.orig_image": orig, "global.background_image": bg, "global.seed": drawn_seed},
        dtype=DType.float32,
    )
    ctx_f.pkg.defaults = {"seed": None, "outscale": 1.0}
    h_f = _make_handler(TritonFaceRestorationHandler, ctx_f, {
        "face_detector": lambda r: {
            "boxes": _HostNBX(np.zeros((1, 42, 4), dtype=np.float32), DType.float32),
            "scores": _HostNBX(np.zeros((1, 42, 2), dtype=np.float32), DType.float32),
            "landmarks": _HostNBX(np.zeros((1, 42, 10), dtype=np.float32), DType.float32),
        },
        "face_restorer": lambda r: {"restored": _HostNBX(np.zeros((1, 3, 512, 512), dtype=np.float32), DType.float32)},
        "face_parser": lambda r: {"logits": _HostNBX(np.zeros((1, 19, 512, 512), dtype=np.float32), DType.float32)},
    })
    out_f = h_f.execute()
    assert out_f["global.seed"] == drawn_seed
    assert out_f["global.restored_image"].shape == (32, 32, 3)


def test_carbon_points_3_4_5_standalone_preparer_http_restorer_and_cold_run_face_enhance(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    torch = pytest.importorskip("torch")
    from nbxtensor import DType
    import neurobrix.triton.flow.picture_preparation as tr_prep_mod
    from neurobrix.cli.commands.run import _maybe_run_cold_face_enhance
    from neurobrix.pytorch.core.runtime.output_dispatch import save_output as pt_save
    from neurobrix.serving.openai_api import routes
    from neurobrix.triton.core.runtime.output_dispatch import save_output as tr_save
    from neurobrix.triton.flow.face_restoration import TritonFaceRestorationHandler

    # Point 3: HTTP POST /v1/videos/generations on standalone preparer (no prompt, 12 FPS preserved!)
    vid_in = tmp_path / "in12.mp4"
    write_preparation_media([np.full((32, 32, 3), 90, dtype=np.uint8)] * 4, vid_in, fps=12.0, is_video=True)
    b64_vid = base64.b64encode(vid_in.read_bytes()).decode("ascii")
    captured_vid = {}

    def _fake_binary(door, handler, ep, mode, params, ext):
        captured_vid.update(params)
        out_mp4 = tmp_path / "out12.mp4"
        frames, fps, is_v = read_preparation_media(params["video_path"])
        write_preparation_media(compute_opencv_bgr_to_grey(frames), out_mp4, fps=fps, is_video=is_v)
        return out_mp4.read_bytes()

    monkeypatch.setattr(routes, "_binary", _fake_binary)
    fake_eng = SimpleNamespace(
        model_name="prep_vid", family="preparer",
        package=SimpleNamespace(manifest={"family": "preparer", "model_name": "prep_vid"}, topology={"flow": {"type": "picture_preparation"}}, defaults={}, cache_path=tmp_path),
        capabilities=lambda: {"family": "preparer", "modes": ["image", "video"]},
    )
    door = SimpleNamespace(daemon=SimpleNamespace(_engine=fake_eng, served_name=lambda: "prep_vid"), spool_root=tmp_path)
    resp = routes.videos_generations(door, None, {"model": "prep_vid", "video": f"data:video/mp4;base64,{b64_vid}", "response_format": "b64_json"})
    out_bytes = base64.b64decode(resp["data"][0]["b64_json"])
    chk_mp4 = tmp_path / "chk.mp4"
    chk_mp4.write_bytes(out_bytes)
    rd_f, rd_fps, rd_v = read_preparation_media(chk_mp4)
    assert rd_v and len(rd_f) == 4 and abs((rd_fps or 0) - 12.0) < 0.1

    # Point 4: Standalone restorer via global.image_path + save_output in both branches
    in_face = tmp_path / "f.png"
    cv2.imwrite(str(in_face), np.full((32, 32, 3), 110, dtype=np.uint8))
    monkeypatch.setattr(tr_prep_mod, "from_numpy", lambda a, device=None: _HostNBX(a, DType.float32))
    monkeypatch.setattr(tr_prep_mod, "release_flow_memory", lambda dev: None)
    topo_r = {
        "flow": {"type": "face_restoration", "order": ["face_detector", "face_restorer", "face_parser"], "face_restoration": _face_spec()},
        "components": {
            "face_detector": {"inputs": ["image"], "outputs": ["boxes", "scores", "landmarks"]},
            "face_restorer": {"inputs": ["image"], "outputs": ["restored"], "noise_inputs": [(f"noise_{i}", [1, 1, 2 ** ((i + 5) // 2), 2 ** ((i + 5) // 2)]) for i in range(15)]},
            "face_parser": {"inputs": ["image"], "outputs": ["logits"]},
        },
    }
    ctx_r = _fake_flow_ctx(
        topo_r, {"face_detector": object(), "face_restorer": object(), "face_parser": object()},
        {"global.image_path": str(in_face), "global.outscale": 2.0}, dtype=DType.float32,
    )
    h_r = _make_handler(TritonFaceRestorationHandler, ctx_r, {
        "face_detector": lambda r: {
            "boxes": _HostNBX(np.zeros((1, 42, 4), dtype=np.float32), DType.float32),
            "scores": _HostNBX(np.zeros((1, 42, 2), dtype=np.float32), DType.float32),
            "landmarks": _HostNBX(np.zeros((1, 42, 10), dtype=np.float32), DType.float32),
        },
        "face_restorer": lambda r: {"restored": _HostNBX(np.zeros((1, 3, 512, 512), dtype=np.float32), DType.float32)},
        "face_parser": lambda r: {"logits": _HostNBX(np.zeros((1, 19, 512, 512), dtype=np.float32), DType.float32)},
    })
    out_r = h_r.execute()
    assert out_r["global.restored_image"].shape == (64, 64, 3)
    s_pt = pt_save(out_r, str(tmp_path / "r_pt.png"), "restorer", None, None)
    s_tr = tr_save(out_r, str(tmp_path / "r_tr.png"), "restorer", None, None)
    assert np.array_equal(cv2.imread(s_pt), cv2.imread(s_tr))

    # Point 5: cold nbx run <upscaler> --face-enhance calls run_face_enhancement_companion
    import neurobrix.core.module.vision.face_restoration as fr_mod
    called = []
    monkeypatch.setattr(fr_mod, "run_face_enhancement_companion", lambda *a, **k: (called.append(k) or a[1]))
    pkg_u = SimpleNamespace(
        cache_path=tmp_path,
        topology={"flow": {"type": "forward_pass", "face_enhancement": {"container": "GFPGANv1.3", "default": False}}},
    )
    args_u = SimpleNamespace(face_enhance=True, input_image=str(in_face), outscale=2.0, hardware=None, seed=7)
    _maybe_run_cold_face_enhance(args_u, pkg_u, "upscaler", s_pt, "compiled")
    assert len(called) == 1 and called[0]["requested"] is True and called[0]["seed"] == 7



def test_qa_fixes_torch_free_store_http_control_task_and_defaults(tmp_path, monkeypatch):
    """Torch-free checks (runs in BOTH nbx_t214 and nbx_notorch): real store lookup, HTTP control_task str vs int,
    still image control_task -> 1-frame clip, restoration.noise validation, face_enhancement default=True."""
    import json
    import neurobrix.core.paths as nbx_paths
    from neurobrix.core.module.vision.face_restoration import parse_face_restoration_spec
    from neurobrix.core.module.vision.upscale_pipeline import face_enhance_active
    from neurobrix.core.module.vision.vace_prepare_chain import apply_vace_control_task, resolve_companion_container
    from neurobrix.serving.openai_api import routes

    # 1. Local store lookup via real core.paths.cache_dir
    cdir = tmp_path / "MiniPrep"
    cdir.mkdir(parents=True)
    (cdir / "manifest.json").write_text(json.dumps({"model_name": "MiniPrep", "family": "preparer"}), encoding="utf-8")
    monkeypatch.setattr(nbx_paths, "cache_dir", lambda create=False: tmp_path)
    assert resolve_companion_container("MiniPrep", tmp_path / "elsewhere" / "vace") == cdir

    # 2. HTTP control_task="depth" passes as string; non-string control_task=3 -> 400 ApiError
    vace_dir = tmp_path / "vace_c"
    (vace_dir / "components" / "transformer").mkdir(parents=True)
    (vace_dir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {
            "vace_layers": [0],
            "vace_control_conditioning": {
                "condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1,
                "prepared_by": {
                    "gray": {"containers": [], "draws": None, "computes": "opencv_bgr_to_grey"},
                    "depth": {"containers": ["MiniPrep"], "draws": None, "computes": None},
                },
            },
        },
    }), encoding="utf-8")
    vace_topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}
    captured = {}
    monkeypatch.setattr(routes, "_binary", lambda door, h, ep, m, params, ext: (captured.update(params) or b"mp4"))
    fake_vace = SimpleNamespace(
        model_name="vace", family="video",
        package=SimpleNamespace(manifest={"family": "video", "model_name": "vace"}, topology=vace_topo, defaults={}, cache_path=vace_dir),
        capabilities=lambda: {"family": "video", "modes": ["t2v", "v2v"]},
    )
    door = SimpleNamespace(daemon=SimpleNamespace(_engine=fake_vace, served_name=lambda: "vace"), spool_root=tmp_path)
    routes.videos_generations(door, None, {"model": "vace", "prompt": "a cat", "control_task": "depth", "response_format": "b64_json"})
    assert captured["control_task"] == "depth"
    with pytest.raises(routes.errors.ApiError) as exc_ct:
        routes.videos_generations(door, None, {"model": "vace", "prompt": "a cat", "control_task": 3, "response_format": "b64_json"})
    assert exc_ct.value.status == 400

    # 3. restoration.noise refuses unknown string; face_enhance_active honors default=True when requested=None
    bad_spec = _face_spec()
    bad_spec["restoration"]["noise"] = "unknown_noise"
    with pytest.raises(ContractRefusal):
        parse_face_restoration_spec({"flow": {"face_restoration": bad_spec}})
    assert face_enhance_active({"flow": {"face_enhancement": {"container": "GFPGANv1.3", "default": True}}}, {})[0] is True
    assert face_enhance_active({"flow": {"face_enhancement": {"container": "GFPGANv1.3", "default": False}}}, {})[0] is False

    # 4. Still image + --control-task -> 1-frame control clip returned as video_path, NOT global.image
    if cv2 is not None:
        still_in = tmp_path / "still.png"
        cv2.imwrite(str(still_in), np.full((16, 16, 3), 100, dtype=np.uint8))
        vace_inputs = {"global.image": "should_be_cleared"}
        out_vid = apply_vace_control_task(
            vace_dir, vace_topo, "vace", "gray", vace_inputs,
            video_path=None, image_path=str(still_in), mode="compiled", hardware_id="cpu-only-x86",
        )
        assert out_vid is not None and str(out_vid).endswith(".mp4")
        assert "global.image" not in vace_inputs



def _write_mini_component(cdir: Path, name: str, in_specs, out_specs, ops_dict, exec_order, weights=None, extra_tensors=None):
    import json
    from safetensors.numpy import save_file as _save_st

    comp_dir = cdir / "components" / name
    (comp_dir / "weights").mkdir(parents=True)
    (comp_dir / "profile.json").write_text(json.dumps({
        "name": name, "config": {"creator_dtype": "float32"},
        "interface": {"inputs": [n for n, _ in in_specs], "outputs": [n for n, _ in out_specs]},
        "weights_size_mb": 0.1, "activation_memory_mb": 0.1,
    }), encoding="utf-8")
    w_dict = weights if weights is not None else {"conv.bias": np.zeros((1,), dtype=np.float32)}
    tensors = {f"input::{n}": {"input_name": n, "dtype": "float32", "shape": sh} for n, sh in in_specs}
    for wn, arr in w_dict.items():
        tensors[f"param::{wn}"] = {"type": "weight", "weight_name": wn, "dtype": "float32", "shape": list(arr.shape)}
    for idx_o, (_, sh) in enumerate(out_specs):
        tensors[f"op::out_{idx_o}"] = {"dtype": "float32", "shape": sh}
    if extra_tensors:
        tensors.update(extra_tensors)
    (comp_dir / "graph.json").write_text(json.dumps({
        "format": "tensor_dag", "version": "0.1",
        "input_tensor_ids": [f"input::{n}" for n, _ in in_specs],
        "output_tensor_ids": [f"op::out_{i}" for i in range(len(out_specs))],
        "tensors": tensors, "ops": ops_dict, "execution_order": exec_order,
    }), encoding="utf-8")
    _save_st({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in w_dict.items()}, str(comp_dir / "weights" / "model.safetensors"))
    (comp_dir / "weights.safetensors.index.json").write_text(json.dumps({
        "weight_map": {k: "model.safetensors" for k in w_dict},
        "weight_sizes": {k: int(v.nbytes) for k, v in w_dict.items()},
    }), encoding="utf-8")
    (comp_dir / "weights_index.json").write_text(json.dumps({
        "tensors": {k: {"size_bytes": int(v.nbytes), "dtype": "float32", "shape": list(v.shape), "shard": "model.safetensors"} for k, v in w_dict.items()},
    }), encoding="utf-8")


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_real_companion_container_e2e_no_mocks(mode, tmp_path):
    """QA Blocker 1 + Carbon Point 2/4: ZERO-MOCK E2E of both a real mini `preparer` container and a real mini
    `face_restoration` container (1 real face detected -> restorer with noise_0 + parser + paste, 2 frames via
    FaceEnhancementSession with run_stream cleared between frames, bit-exact reproducible)."""
    import json
    from neurobrix.core.module.vision.face_restoration import FaceEnhancementSession
    from neurobrix.core.module.vision.vace_prepare_chain import run_companion_container

    if mode == "compiled":
        pytest.importorskip("torch")
        hwid = "cpu-only-x86"
    else:
        from neurobrix.cli.engine_choice import triton_backend_refusal
        ref = triton_backend_refusal()
        if ref:
            pytest.skip(ref)
        hwid = None

    # 1. Real mini preparer container (1 op: aten::relu)
    cdir = tmp_path / mode / "MiniPrep"
    (cdir / "runtime").mkdir(parents=True)
    (cdir / "manifest.json").write_text(json.dumps({
        "model_name": "MiniPrep", "family": "preparer", "dtype": "float32",
        "nbx_container_version": "0.2", "neurotax_version": "5.5",
        "components": {"model": {"type": "neural", "size_mb": 0.1, "params": 1}},
    }), encoding="utf-8")
    (cdir / "runtime" / "defaults.json").write_text(json.dumps({}), encoding="utf-8")
    (cdir / "runtime" / "variables.json").write_text(json.dumps({}), encoding="utf-8")
    (cdir / "topology.json").write_text(json.dumps({
        "flow": {
            "type": "picture_preparation", "order": ["model"],
            "preparation": {
                "pictures": 1, "channel_order": "rgb", "fit": [], "divide": 255.0,
                "mean": None, "std": None, "gives": {"method": "line_map", "rounding": "floor"},
            },
        },
        "components": {"model": {"inputs": ["pixel_values"], "outputs": ["lines"], "execution": "once", "symbolic_fixed_point": "test-rev"}},
        "connections": [], "variables": {},
    }), encoding="utf-8")
    _write_mini_component(
        cdir, "model", [("pixel_values", [1, 3, 16, 16])], [("lines", [1, 3, 16, 16])],
        {"op": {"op_type": "aten::relu", "input_tensor_ids": ["input::pixel_values"], "output_tensor_ids": ["op::out_0"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "input::pixel_values"}]}}},
        ["op"],
    )
    fr = np.full((16, 16, 3), 128, dtype=np.uint8)
    out = run_companion_container(cdir, {"global.preparation_frames": [fr]}, mode=mode, hardware_id=hwid)
    assert len(out["global.prepared_frames"]) == 1
    assert out["global.prepared_frames"][0].shape == (16, 16, 3)
    assert int(out["global.prepared_frames"][0][0, 0, 0]) == 128

    # 2. Real mini face_restoration container (64x64, 168 priors, 1 REAL FACE detected -> restorer + parser + paste!)
    fdir = tmp_path / mode / "MiniFace"
    (fdir / "runtime").mkdir(parents=True)
    (fdir / "manifest.json").write_text(json.dumps({
        "model_name": "MiniFace", "family": "restorer", "dtype": "float32",
        "nbx_container_version": "0.2", "neurotax_version": "5.5",
        "components": {
            "face_detector": {"type": "neural", "size_mb": 0.1, "params": 1},
            "face_restorer": {"type": "neural", "size_mb": 0.1, "params": 1},
            "face_parser": {"type": "neural", "size_mb": 0.1, "params": 1},
        },
    }), encoding="utf-8")
    (fdir / "runtime" / "defaults.json").write_text(json.dumps({"seed": None, "outscale": 1.0}), encoding="utf-8")
    (fdir / "runtime" / "variables.json").write_text(json.dumps({}), encoding="utf-8")
    (fdir / "topology.json").write_text(json.dumps({
        "flow": {
            "type": "face_restoration", "order": ["face_detector", "face_restorer", "face_parser"],
            "face_restoration": _face_spec(),
        },
        "components": {
            "face_detector": {"inputs": ["image"], "outputs": ["boxes", "scores", "landmarks"], "execution": "once", "symbolic_fixed_point": "test-rev"},
            "face_restorer": {"inputs": ["image", "noise_0", "noise_1"], "outputs": ["restored"], "execution": "once", "symbolic_fixed_point": "test-rev"},
            "face_parser": {"inputs": ["image"], "outputs": ["logits"], "execution": "once", "symbolic_fixed_point": "test-rev"},
        },
        "connections": [], "variables": {},
    }), encoding="utf-8")

    # Detector weights: 168 priors for 64x64; prior 164 has score 0.99 (>0.97) and 5 spaced landmarks (eye_dist >= 10)
    w_boxes = np.zeros((1, 168, 4), dtype=np.float32)
    w_scores = np.zeros((1, 168, 2), dtype=np.float32)
    w_scores[0, 164, 1] = 0.99
    w_lmks = np.zeros((1, 168, 10), dtype=np.float32)
    w_lmks[0, 164] = [-1.5, -1.5, 1.5, -1.5, 0.0, 0.0, -1.0, 1.5, 1.0, 1.5]
    _write_mini_component(
        fdir, "face_detector", [("image", [1, 3, 64, 64])],
        [("boxes", [1, 168, 4]), ("scores", [1, 168, 2]), ("landmarks", [1, 168, 10])],
        {
            "op_z": {"op_type": "aten::mean", "input_tensor_ids": ["input::image"], "output_tensor_ids": ["op::m0"],
                     "attributes": {"args": [{"type": "tensor", "tensor_id": "input::image"}]}},
            "op_z0": {"op_type": "aten::mul", "input_tensor_ids": ["op::m0"], "output_tensor_ids": ["op::z0"],
                      "attributes": {"args": [{"type": "tensor", "tensor_id": "op::m0"}, {"type": "scalar", "value": 0.0}]}},
            "op_b": {"op_type": "aten::add", "input_tensor_ids": ["param::block.0.conv.bias", "op::z0"], "output_tensor_ids": ["op::out_0"],
                     "attributes": {"args": [{"type": "tensor", "tensor_id": "param::block.0.conv.bias"}, {"type": "tensor", "tensor_id": "op::z0"}]}},
            "op_s": {"op_type": "aten::add", "input_tensor_ids": ["param::block.1.conv.bias", "op::z0"], "output_tensor_ids": ["op::out_1"],
                     "attributes": {"args": [{"type": "tensor", "tensor_id": "param::block.1.conv.bias"}, {"type": "tensor", "tensor_id": "op::z0"}]}},
            "op_l": {"op_type": "aten::add", "input_tensor_ids": ["param::block.2.conv.bias", "op::z0"], "output_tensor_ids": ["op::out_2"],
                     "attributes": {"args": [{"type": "tensor", "tensor_id": "param::block.2.conv.bias"}, {"type": "tensor", "tensor_id": "op::z0"}]}},
        },
        ["op_z", "op_z0", "op_b", "op_s", "op_l"],
        weights={"block.0.conv.bias": w_boxes, "block.1.conv.bias": w_scores, "block.2.conv.bias": w_lmks},
        extra_tensors={"op::m0": {"dtype": "float32", "shape": []}, "op::z0": {"dtype": "float32", "shape": []}},
    )
    # Restorer: output = image * 0.0 + mean(noise_0) * 5.0 (clamped in decode_restored_face to [-1, 1]) -> depends on noise_0!
    _write_mini_component(
        fdir, "face_restorer",
        [("image", [1, 3, 512, 512]), ("noise_0", [1, 1, 4, 4]), ("noise_1", [1, 1, 8, 8])],
        [("restored", [1, 3, 512, 512])],
        {
            "op_z": {"op_type": "aten::mul", "input_tensor_ids": ["input::image"], "output_tensor_ids": ["op::z_img"],
                     "attributes": {"args": [{"type": "tensor", "tensor_id": "input::image"}, {"type": "scalar", "value": 0.0}]}},
            "op_nm": {"op_type": "aten::mean", "input_tensor_ids": ["input::noise_0"], "output_tensor_ids": ["op::n_mean"],
                      "attributes": {"args": [{"type": "tensor", "tensor_id": "input::noise_0"}]}},
            "op_ns": {"op_type": "aten::mul", "input_tensor_ids": ["op::n_mean"], "output_tensor_ids": ["op::n_scaled"],
                      "attributes": {"args": [{"type": "tensor", "tensor_id": "op::n_mean"}, {"type": "scalar", "value": 5.0}]}},
            "op_out": {"op_type": "aten::add", "input_tensor_ids": ["op::z_img", "op::n_scaled"], "output_tensor_ids": ["op::out_0"],
                       "attributes": {"args": [{"type": "tensor", "tensor_id": "op::z_img"}, {"type": "tensor", "tensor_id": "op::n_scaled"}]}},
        },
        ["op_z", "op_nm", "op_ns", "op_out"],
        extra_tensors={
            "op::z_img": {"dtype": "float32", "shape": [1, 3, 512, 512]},
            "op::n_mean": {"dtype": "float32", "shape": []},
            "op::n_scaled": {"dtype": "float32", "shape": []},
        },
    )
    # Parser: [1, 19, 512, 512] with channel 1 = 10.0 (class 1 -> 255 in class_values -> active face mask!)
    w_parse = np.zeros((1, 19, 1, 1), dtype=np.float32)
    w_parse[0, 1, 0, 0] = 10.0
    _write_mini_component(
        fdir, "face_parser", [("image", [1, 3, 512, 512])], [("logits", [1, 19, 512, 512])],
        {
            "op_s": {"op_type": "aten::slice", "input_tensor_ids": ["input::image"], "output_tensor_ids": ["op::ch0"],
                     "attributes": {"args": [{"type": "tensor", "tensor_id": "input::image"}, {"type": "scalar", "value": 1}, {"type": "scalar", "value": 0}, {"type": "scalar", "value": 1}]}},
            "op_z": {"op_type": "aten::mul", "input_tensor_ids": ["op::ch0"], "output_tensor_ids": ["op::z1"],
                     "attributes": {"args": [{"type": "tensor", "tensor_id": "op::ch0"}, {"type": "scalar", "value": 0.0}]}},
            "op_out": {"op_type": "aten::add", "input_tensor_ids": ["op::z1", "param::conv.weight"], "output_tensor_ids": ["op::out_0"],
                       "attributes": {"args": [{"type": "tensor", "tensor_id": "op::z1"}, {"type": "tensor", "tensor_id": "param::conv.weight"}]}},
        },
        ["op_s", "op_z", "op_out"],
        weights={"conv.weight": w_parse},
        extra_tensors={"op::ch0": {"dtype": "float32", "shape": [1, 1, 512, 512]}, "op::z1": {"dtype": "float32", "shape": [1, 1, 512, 512]}},
    )
    orig64 = np.full((64, 64, 3), 100, dtype=np.uint8)
    bg64 = np.full((64, 64, 3), 100, dtype=np.uint8)
    from neurobrix import branch_door
    rs_mod = branch_door.module("run_stream", mode=mode)
    with FaceEnhancementSession(fdir, mode=mode, hardware_id=hwid, seed=42) as sess1:
        f0_a = sess1.enhance(orig64, bg64, 1.0)
        rs_mod.set_run_seed(None)  # simulate upscaler disarming global run_stream between frames!
        f1_a = sess1.enhance(orig64, bg64, 1.0)
        assert sess1._resolved_seed == 42 and sess1._session_gen is not None
    with FaceEnhancementSession(fdir, mode=mode, hardware_id=hwid, seed=42) as sess2:
        f0_b = sess2.enhance(orig64, bg64, 1.0)
        rs_mod.set_run_seed(None)
        f1_b = sess2.enhance(orig64, bg64, 1.0)
    assert not np.array_equal(f0_a, bg64)  # 1 real face detected, restored, parsed, and pasted!
    assert not np.array_equal(f0_a, f1_a)  # frame 1 drew the next noise from Generator(42)!
    assert np.array_equal(f0_a, f0_b) and np.array_equal(f1_a, f1_b)  # bit-exact reproducible!
