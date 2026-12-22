"""Unit tests for #3517: universal dual-mode autoregressive_image + flow.vlm readiness."""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from neurobrix.core.flow.base import unloaded_by_request
from neurobrix.core.flow.vlm_fixed_square import is_fixed_square_vlm, tokenize_fixed_square
from neurobrix.core.module.vision.input_processor import ImageInputProcessor
from neurobrix.core.runtime.build_modes import build_refuses_mode
from neurobrix.core.runtime.capabilities import _modes_descriptor
from neurobrix.core.runtime.lm_facts import decode_sequences
from tests.unit.tokenizer_facts import facts as _facts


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
        "order": [
            "aligner",
            "gen_aligner",
            "gen_embed",
            "gen_head",
            "gen_vision_model",
            "language_model",
            "vision_model",
        ],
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
            "num_image_tokens": 576,
            "prompt_template": "<|User|>: {modality}\n{text}\n\n<|Assistant|>:",
            "input": {"image_variable": "global.images", "prompt_variable": "global.prompt"},
            "preprocessing": {
                "type": "pad_square_resize",
                "image_size": 384,
                "background_color": [127, 127, 127],
                "rescale_factor": 1.0 / 255.0,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            },
        },
    },
}


class _MiniTokenizer:
    facts = _facts(bos_token_id=100000, eos_token_id=100001)
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(c) for c in text] if text else []


def test_capabilities_advertises_text_and_image_for_dual_build():
    fam_cfg = {"modes": {"supported": ["text", "chat", "image"], "default": "image"}}
    desc = _modes_descriptor("multimodal", fam_cfg, DUAL_TOPOLOGY, has_vae_enc=False)
    assert desc["supported"] == ["text", "chat", "image"]
    assert desc["default"] == "image"

    image_only = {"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_image"}}}
    desc_only = _modes_descriptor("multimodal", fam_cfg, image_only, has_vae_enc=False)
    assert "text" not in desc_only["supported"]
    assert "image" in desc_only["supported"]
    assert build_refuses_mode(image_only, "text") is not None


def test_unloaded_by_request_partitions_dual_mode_legs():
    assert unloaded_by_request(DUAL_TOPOLOGY, mode="image", served=False) == {"vision_model", "aligner"}
    assert unloaded_by_request(DUAL_TOPOLOGY, mode="text", served=False, inputs=frozenset({"image"})) == {
        "gen_vision_model", "gen_head", "gen_embed", "gen_aligner",
    }
    un_txt = unloaded_by_request(DUAL_TOPOLOGY, mode="text", served=False, inputs=frozenset())
    assert {"gen_vision_model", "gen_head", "gen_embed", "gen_aligner", "vision_model", "aligner"} <= un_txt
    assert "language_model" not in un_txt
    assert unloaded_by_request(DUAL_TOPOLOGY, mode="text", served=True) == set()


def test_decode_sequences_is_1_for_dual_text_mode_and_2_for_image_cfg(tmp_path):
    """The image head guides by its contract 2.2 guidance_mode cfg and its formula (Janus: uncond_plus_scale_diff,
    neutral 1.0, amendment 14): two sequences in image mode, one at the neutral scale and in text or chat mode."""
    import json
    head = tmp_path / "components" / "gen_head"
    head.mkdir(parents=True)
    (head / "profile.json").write_text(json.dumps(
        {"config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}}), encoding="utf-8")
    defaults = {"guidance_scale": 5.0}
    assert decode_sequences(DUAL_TOPOLOGY, defaults, {"global.mode": "text"}, tmp_path) == 1
    assert decode_sequences(DUAL_TOPOLOGY, defaults, {"global.mode": "chat"}, tmp_path) == 1
    assert decode_sequences(DUAL_TOPOLOGY, defaults, {"global.mode": "image"}, tmp_path) == 2
    assert decode_sequences(DUAL_TOPOLOGY, defaults, {"global.mode": "image", "global.guidance_scale": 1.0},
                            tmp_path) == 1


def test_pad_square_resize_preprocessing_contract(tmp_path):
    img_path = tmp_path / "rect.png"
    Image.new("RGB", (200, 100), (255, 0, 0)).save(img_path)
    cfg = DUAL_TOPOLOGY["flow"]["vlm"]["preprocessing"]
    arr = ImageInputProcessor.process("pad_square_resize", str(img_path), preprocessor_config=cfg)
    assert arr.shape == (1, 3, 384, 384)
    assert arr.dtype == np.float32
    assert np.allclose(arr[0, :, 192, 192], [1.0, -1.0, -1.0], atol=1e-4)
    expected_bg = (127.0 / 255.0 - 0.5) / 0.5
    assert np.allclose(arr[0, :, 0, 0], [expected_bg] * 3, atol=1e-4)

    bad_cfg = dict(cfg)
    del bad_cfg["background_color"]
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        ImageInputProcessor.process("pad_square_resize", str(img_path), preprocessor_config=bad_cfg)


def test_tokenize_fixed_square_canonical_forge_contract_and_multiturn():
    vlm = DUAL_TOPOLOGY["flow"]["vlm"]
    defaults = {"lm_config": {"image_start_token_id": 100016, "image_end_token_id": 100593}}
    assert is_fixed_square_vlm(vlm)

    # Image+text: bos + "<|User|>: " + begin_of_image(100016) | [576 visual] | end_of_image(100593) + "\nhi\n\n<|Assistant|>:"
    pre, suf = tokenize_fixed_square(_MiniTokenizer(), "hi", vlm, defaults, has_visual=True)
    assert pre[0] == 100000
    assert pre[-1] == 100016
    assert suf[0] == 100593

    # Pure text: bos + "<|User|>: hi\n\n<|Assistant|>:" (no image framing tokens)
    txt_ids, txt_suf = tokenize_fixed_square(_MiniTokenizer(), "hi", vlm, defaults, has_visual=False)
    assert txt_ids[0] == 100000
    assert 100016 not in txt_ids and 100593 not in txt_ids
    assert txt_suf == []

    # Multi-turn serve messages
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "2+2?"},
    ]
    mt_ids, _ = tokenize_fixed_square(_MiniTokenizer(), "2+2?", vlm, defaults, has_visual=False, messages=msgs)
    assert mt_ids[0] == 100000
    assert len(mt_ids) > len(txt_ids)


def test_pytorch_executor_detect_flow_type_dual_mode_text_and_image():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor

    ex = object.__new__(RuntimeExecutor)
    ex.pkg = SimpleNamespace(topology=DUAL_TOPOLOGY)
    ex.variable_resolver = SimpleNamespace(resolved={"global.mode": "text", "global.prompt": "hello"})
    assert ex._detect_flow_type() == "vlm"
    ex.variable_resolver = SimpleNamespace(resolved={"global.mode": "chat", "global.images": np.zeros((1, 3, 4, 4))})
    assert ex._detect_flow_type() == "vlm"
    ex.variable_resolver = SimpleNamespace(resolved={"global.mode": "image", "global.prompt": "a red fox"})
    assert ex._detect_flow_type() == "autoregressive_generation"


def test_pytorch_fixed_square_vision_and_vlm_direct_logits():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    import torch
    from neurobrix.pytorch.core.flow.vlm import VLMEngine
    from neurobrix.pytorch.core.flow.vlm_fixed_square import run_fixed_square_vision
    from neurobrix.pytorch.core.flow.vlm_longest_edge import validate_visual_inputs

    # validate_visual_inputs accepts pad_square_resize without grid_thw or global.image_sizes
    vlm = dict(DUAL_TOPOLOGY["flow"]["vlm"], num_image_tokens=4)
    assert validate_visual_inputs(vlm, {}, has_image=True, has_video=False, grid_thw=None, video_grid_thw=None, audio_path=None) is False

    # run_fixed_square_vision drives resolved[...] + exec_comp + get_out + unload_comp
    resolved = {}
    outputs = {"vision_model": torch.ones(1, 4, 6), "aligner": torch.ones(1, 4, 8)}
    ran, unloaded = [], []
    ctx = SimpleNamespace(
        variable_resolver=SimpleNamespace(resolved=resolved),
        executors={"aligner": SimpleNamespace(_dag={"tensors": {"input::x_or_tuple": {}}})},
        persistent_mode=False,
        primary_device=torch.device("cpu"),
        compute_dtype={"vision_model": torch.float32, "aligner": torch.float16}.__getitem__,
    )
    ops = (
        lambda name: None,
        lambda name, phase, step: ran.append(name),
        lambda name: outputs[name],
        lambda name: unloaded.append(name),
    )
    modal, n_modal, grid = run_fixed_square_vision(
        ctx, ops, vlm, "vision_model", {"input::images": {}},
        np.zeros((1, 3, 384, 384), dtype=np.float32), torch.device("cpu"), torch.float32,
    )
    assert ran == ["vision_model", "aligner"]
    assert unloaded == ["vision_model", "aligner"]
    # each component is fed at its own dtype, not at the decoder's
    assert resolved["vision_model.images"].dtype == torch.float32 and resolved["aligner.x_or_tuple"].dtype == torch.float16
    assert modal.shape == (1, 4, 8) and n_modal == 4 and grid == (1, 1, 4)

    # Direct-logits [B, S, V] and tied-embedding [B, S, H]
    eng = object.__new__(VLMEngine)
    embed_w = torch.randn(32, 8, dtype=torch.float32)
    direct = torch.randn(1, 5, 32, dtype=torch.float32)
    assert torch.equal(eng._compute_logits(direct, embed_w, "embed_weight_tied", None), direct[:, -1:, :])
    hidden = torch.randn(1, 5, 8, dtype=torch.float32)
    assert torch.allclose(eng._compute_logits(hidden, embed_w, "embed_weight_tied", None), torch.matmul(hidden[:, -1:, :], embed_w.T), atol=1e-5)


def test_b1_b2_b3_flow_bindings_decode_bound_and_generic_multiturn(tmp_path):
    from neurobrix.cli.commands.run import request_decode_bound, request_image_positions

    # [B3] Generic non-DeepSeek prompt_template multi-turn (both has_visual=False and has_visual=True)
    custom_vlm = dict(DUAL_TOPOLOGY["flow"]["vlm"], prompt_template="Human: {modality}\n{text}\nBot:")
    defaults = {"lm_config": {"image_start_token_id": 100016, "image_end_token_id": 100593}}
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hey"},
        {"role": "user", "content": "look"},
    ]
    class _StrTok:
        facts = _facts(bos_token_id=1)
        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]
    pre_v, suf_v = tokenize_fixed_square(_StrTok(), "look", custom_vlm, defaults, has_visual=True, messages=msgs)
    pre_str = "".join(chr(c) for c in pre_v[1:-1])
    suf_str = "".join(chr(c) for c in suf_v[1:])
    assert "Human: hi" in pre_str and "Bot: hey" in pre_str
    assert "<|User|>:" not in pre_str and "<|Assistant|>:" not in suf_str
    assert pre_v[-1] == 100016 and suf_v[0] == 100593

    # [B1] + [B2] PyTorch FlowBindings.vision_inputs + request_decode_bound + request_image_positions
    img_p = tmp_path / "sample.png"
    Image.new("RGB", (64, 48), (200, 100, 50)).save(img_p)
    comp_dir = tmp_path / "components" / "vision_model"
    comp_dir.mkdir(parents=True)
    import json
    (comp_dir / "graph.json").write_text(json.dumps({"tensors": {"input::images": {"shape": [1, 3, 384, 384]}}}), encoding="utf-8")

    if importlib.util.find_spec("torch") is not None:
        from neurobrix.pytorch.prism.flow_bindings import FlowBindings as PtFlowBindings
        fb_pt = PtFlowBindings(DUAL_TOPOLOGY, tmp_path, image_path=img_p)
        vis_in = fb_pt.vision_inputs("vision_model")
        assert vis_in == {"images": (1, 3, 384, 384)}
        assert request_image_positions(fb_pt) == 576
        args = SimpleNamespace(max_tokens=256, mode="text", input_image=str(img_p), prompt="hello", system="",
                               input_video=None, audio=None, reference_audio=None)
        bound = request_decode_bound(args, {"type": "autoregressive_image"}, fb_pt)
        assert bound == 256 + 576 + len(b"hello")
        args_img = SimpleNamespace(max_tokens=256, mode="image", input_image=None, prompt="fox", system="",
                                   input_video=None, audio=None, reference_audio=None)
        assert request_decode_bound(args_img, {"type": "autoregressive_image"}, fb_pt) is None


def test_is_conditioning_image_recognizes_top_level_vlm_preprocessing(tmp_path):
    from neurobrix.core.module.vision.input_processor import is_conditioning_image
    from neurobrix.cli.commands.run import request_decode_bound

    janus_topo = {
        "flow": {
            "type": "autoregressive_generation",
            "vlm": {
                "vision_component": "vision_model",
                "num_image_tokens": 576,
                "input": {"image_variable": "global.images"},
                "preprocessing": {"type": "pad_square_resize", "image_size": 384},
            },
        }
    }
    assert is_conditioning_image(janus_topo, tmp_path) is False
    assert is_conditioning_image({"flow": {"type": "iterative_process"}}, tmp_path) is True

    flow = SimpleNamespace(flow=janus_topo["flow"], vision_inputs=lambda c: {"pixel_values": (1, 3, 384, 384)})
    args = SimpleNamespace(max_tokens=64, mode=None, input_image="apple.png", prompt="hi", system=None)
    assert request_decode_bound(args, {"type": "autoregressive_image"}, flow, mode="text") == 64 + 576 + 2


def test_request_decode_tokens_accepts_flow_bindings_object():
    from neurobrix.cli.commands.run import _request_decode_tokens

    fb = SimpleNamespace(flow={"type": "autoregressive_generation", "vlm": {"vision_component": "vision_model"}})
    args = SimpleNamespace(max_tokens=64)
    assert _request_decode_tokens(args, {"type": "autoregressive_image"}, fb, "text") == 64
    assert _request_decode_tokens(args, {"type": "autoregressive_image"}, fb, "image") is None


def test_vlm_1d_rope_segment_guard_present_in_both_branches():
    from pathlib import Path
    root = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
    pt_src = (root / "pytorch" / "core" / "flow" / "vlm.py").read_text(encoding="utf-8") if (root / "pytorch").exists() else ""
    tr_src = (root / "triton" / "flow" / "vlm.py").read_text(encoding="utf-8")
    if pt_src:
        assert "if has_visual and merge is not None and not _le:" in pt_src
    assert "if has_visual and merge is not None and not _le:" in tr_src


def test_vlm_fixed_square_encode_passes_padding_false():
    from neurobrix.core.flow.vlm_fixed_square import tokenize_fixed_square

    seen_padding = []
    class _PadTok:
        facts = _facts(bos_token_id=100000)
        def encode(self, text, padding=True, add_special_tokens=True):
            seen_padding.append(padding)
            if padding:
                return [1, 2] + [0] * 16382
            return [10, 11]

    vlm = {"prompt_template": "<|User|>: {modality}\n{text}\n\n<|Assistant|>:", "image_start_token_id": 100016, "image_end_token_id": 100593}
    defaults = {"lm_config": {"image_start_token_id": 100016, "image_end_token_id": 100593}}
    pre, suf = tokenize_fixed_square(_PadTok(), "Describe.", vlm, defaults, has_visual=True)
    assert seen_padding == [False, False]
    assert len(pre) == 4 and len(suf) == 3
