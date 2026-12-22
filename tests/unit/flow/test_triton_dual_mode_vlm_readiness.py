"""Zero-Torch Triton twin tests for #3517: executor routing, direct-logits, and fixed-square vision brick."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import nbxtensor as nt
from neurobrix.triton.core.runtime.executor import RuntimeExecutor
from neurobrix.triton.flow.vlm import TritonVLMEngine
from neurobrix.triton.flow.vlm_fixed_square import run_fixed_square_vision
from neurobrix.triton.flow.vlm_longest_edge import validate_visual_inputs


DUAL_TOPOLOGY = {
    "components": {
        "vision_model": {},
        "aligner": {},
        "language_model": {},
        "gen_vision_model": {},
        "gen_aligner": {},
        "gen_embed": {},
        "gen_head": {},
    },
    "flow": {
        "type": "autoregressive_generation",
        "generation": {
            "type": "autoregressive_image",
            "decoder_component": "gen_vision_model",
            "lm_component": "language_model",
            "head_component": "gen_head",
            "embed_component": "gen_embed",
            "aligner_component": "gen_aligner",
        },
        "vlm": {
            "vision_component": "vision_model",
            "vision_projection_component": "aligner",
            "lm_component": "language_model",
            "head_component": None,
            "image_token_id": 100594,
            "image_start_token_id": 100016,
            "image_end_token_id": 100593,
            "num_image_tokens": 4,
            "prompt_template": "<|User|>: {modality}\n{text}\n\n<|Assistant|>:",
            "input": {"image_variable": "global.images", "prompt_variable": "global.prompt"},
            "preprocessing": {"type": "pad_square_resize", "image_size": 384},
        },
    },
}


class _StubEmbedTable:
    def __init__(self, weight: np.ndarray) -> None:
        self._w = weight
        self.shape = weight.shape
        self.called = False

    def stream_logits(self, last_hidden):
        self.called = True
        return nt.from_numpy((last_hidden.numpy() @ self._w.T).astype(np.float32), device="cpu")


def test_triton_executor_detect_flow_type_dual_mode_text_and_image():
    ex = object.__new__(RuntimeExecutor)
    ex.pkg = SimpleNamespace(topology=DUAL_TOPOLOGY)
    ex.variable_resolver = SimpleNamespace(resolved={"global.mode": "text", "global.prompt": "hello"})
    assert ex._detect_flow_type() == "vlm"
    ex.variable_resolver = SimpleNamespace(resolved={"global.mode": "chat", "global.images": np.zeros((1, 3, 4, 4))})
    assert ex._detect_flow_type() == "vlm"
    ex.variable_resolver = SimpleNamespace(resolved={"global.mode": "image", "global.prompt": "a red fox"})
    assert ex._detect_flow_type() == "autoregressive_generation"


def test_triton_fixed_square_vision_and_vlm_direct_logits(tmp_path):
    vlm = DUAL_TOPOLOGY["flow"]["vlm"]
    assert validate_visual_inputs(vlm, {}, has_image=True, has_video=False, grid_thw=None, video_grid_thw=None, audio_path=None) is False

    # Stage real aligner/graph.json tensors map (input::x_or_tuple)
    align_dir = tmp_path / "components" / "aligner"
    align_dir.mkdir(parents=True)
    (align_dir / "graph.json").write_text(json.dumps({"tensors": {"input::x_or_tuple": {}}}), encoding="utf-8")

    resolved = {}
    outputs = {
        "vision_model": nt.from_numpy(np.ones((1, 4, 6), dtype=np.float32), device="cpu"),
        "aligner": nt.from_numpy(np.ones((1, 4, 8), dtype=np.float32), device="cpu"),
    }
    ran, unloaded = [], []
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=str(tmp_path)),
        variable_resolver=SimpleNamespace(resolved=resolved),
        persistent_mode=True,
        primary_device="cpu",
        compute_dtype={"vision_model": nt.DType.float32, "aligner": nt.DType.float16}.__getitem__,
    )
    ops = (
        lambda name: None,
        lambda name, phase, step: ran.append(name),
        lambda name: outputs[name],
        lambda name: unloaded.append(name),
    )
    pv = nt.from_numpy(np.zeros((1, 3, 384, 384), dtype=np.float32), device="cpu")
    modal, n_modal, grid = run_fixed_square_vision(
        ctx, ops, vlm, "vision_model", {"input::images": {}}, pv, nt.DType.float32,
    )
    assert ran == ["vision_model", "aligner"]
    # each component is fed at its own dtype, not at the decoder's
    assert resolved["vision_model.images"].nbx_dtype == nt.DType.float32
    assert resolved["aligner.x_or_tuple"].nbx_dtype == nt.DType.float16
    assert tuple(modal.shape) == (1, 4, 8) and n_modal == 4 and grid == (1, 1, 4)

    # Direct-logits [B, S, V] and tied-embedding [B, S, H]
    eng = object.__new__(TritonVLMEngine)
    rng = np.random.default_rng(42)
    embed_np = rng.standard_normal((32, 8)).astype(np.float32)
    embed_table = _StubEmbedTable(embed_np)

    direct_np = rng.standard_normal((1, 5, 32)).astype(np.float32)
    out_direct = eng._compute_logits(nt.from_numpy(direct_np, device="cpu"), embed_table, "embed_weight_tied", None)
    assert not embed_table.called
    assert np.allclose(out_direct.numpy(), direct_np[:, -1:, :], atol=1e-6)

    hidden_np = rng.standard_normal((1, 5, 8)).astype(np.float32)
    out_tied = eng._compute_logits(nt.from_numpy(hidden_np, device="cpu"), embed_table, "embed_weight_tied", None)
    assert embed_table.called
    assert np.allclose(out_tied.numpy(), hidden_np[:, -1:, :] @ embed_np.T, atol=1e-4)


def test_triton_flow_bindings_vision_inputs_pad_square_resize(tmp_path):
    from PIL import Image
    from neurobrix.triton.prism.flow_bindings import FlowBindings as TrFlowBindings

    img_p = tmp_path / "sample.png"
    Image.new("RGB", (64, 48), (200, 100, 50)).save(img_p)
    comp_dir = tmp_path / "components" / "vision_model"
    comp_dir.mkdir(parents=True)
    (comp_dir / "graph.json").write_text(json.dumps({"tensors": {"input::images": {"shape": [1, 3, 384, 384]}}}), encoding="utf-8")
    topo = json.loads(json.dumps(DUAL_TOPOLOGY))
    topo["flow"]["vlm"]["preprocessing"] = {
        "type": "pad_square_resize", "image_size": 384,
        "background_color": [127, 127, 127], "rescale_factor": 1.0 / 255.0,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    }
    fb_tr = TrFlowBindings(topo, tmp_path, image_path=img_p)
    assert fb_tr.vision_inputs("vision_model") == {"images": (1, 3, 384, 384)}
