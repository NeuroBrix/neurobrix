"""Unit tests for twin-branch Mac 24 GB unified-memory Prism KV margin & PLE disk-streaming."""
from __future__ import annotations

import json
from types import SimpleNamespace

from neurobrix.core.flow.shared_steps import _disk_stream_embed_ref
from neurobrix.pytorch.prism.solver import PrismSolver as PyTorchPrismSolver
from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy


def test_pytorch_kv_min_tokens_includes_vlm_max_soft_tokens(tmp_path):
    pc_dir = tmp_path / "modules" / "processor"
    pc_dir.mkdir(parents=True)
    (pc_dir / "processor_config.json").write_text(
        json.dumps({"image_processor": {"max_soft_tokens": 1120}}),
        encoding="utf-8",
    )
    container = SimpleNamespace(cache_path=tmp_path)
    defaults = {"max_tokens": 512, "prompt_margin": 128}
    solver = PyTorchPrismSolver.__new__(PyTorchPrismSolver)
    solver._read_defaults = lambda _c: defaults
    solver._kv_declared = lambda _c: None
    solver._input_config = None
    solver._serve_mode = True
    solver._serve_requested = False

    margin = solver._effective_prompt_margin(container, defaults)
    assert margin == 1248
    min_toks = solver._kv_min_tokens(container)
    # 2 * (512 + 1248) = 3520, strictly > old 2 * (512 + 128) = 1280
    assert min_toks >= 2048


def test_pytorch_role_keys_resolves_both_token_and_ple_embed():
    streamed_keys = {
        "token_embed.weight": 64 * 1024 * 1024,
        "ple_token_embed.weight": 64 * 1024 * 1024,
    }
    tensors_meta = {
        "token_embed.weight": {
            "shape": [262144, 2560],
            "semantic": {"block_type": "emb", "module": "token"},
        },
        "ple_token_embed.weight": {
            "shape": [262144, 10752],
            "semantic": {"block_type": "emb"},
        },
    }
    embed_keys, head_key = LayerStreamingStrategy._role_keys_from_facts(
        "model.language_model", None, streamed_keys, tensors_meta, {}
    )
    assert sorted(embed_keys) == ["ple_token_embed.weight", "token_embed.weight"]
    assert head_key is None


def test_disk_stream_embed_ref_separates_token_and_ple():
    calls = []

    class DummyStrat:
        def make_disk_stream_embed_ref(self, specs, *, device, compute_dtype=None):
            calls.append(sorted(specs.keys()))
            return specs

    executor = SimpleNamespace(
        disk_stream_strategy=DummyStrat(),
        disk_stream_specs={
            "token_embed.weight": {"kind": "embed"},
            "ple_token_embed.weight": {"kind": "embed"},
        },
        device="mps:0",
        dtype=None,
    )
    tok_ref = _disk_stream_embed_ref(executor, ple=False)
    ple_ref = _disk_stream_embed_ref(executor, ple=True)
    assert list(tok_ref.keys()) == ["token_embed.weight"]
    assert list(ple_ref.keys()) == ["ple_token_embed.weight"]
    assert calls == [["token_embed.weight"], ["ple_token_embed.weight"]]


def test_disk_stream_embed_ref_exposes_shape():
    from neurobrix.pytorch.strategies.disk_tensor_stream import DiskStreamEmbedRef

    ref = DiskStreamEmbedRef(
        None,
        {"token_embed.weight": {"kind": "embed", "shape": [262144, 2560], "sf_dtype": "BF16"}},
        device="mps:0",
    )
    assert ref.shape == (262144, 2560)


def test_effective_prompt_margin_refuses_corrupt_processor_config(tmp_path):
    import pytest

    pc_dir = tmp_path / "modules" / "processor"
    pc_dir.mkdir(parents=True)
    (pc_dir / "processor_config.json").write_text("{bad json", encoding="utf-8")
    solver = PyTorchPrismSolver.__new__(PyTorchPrismSolver)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        solver._effective_prompt_margin(SimpleNamespace(cache_path=tmp_path), {"prompt_margin": 128})


def test_kv_min_tokens_capped_by_declared_window(tmp_path):
    pc_dir = tmp_path / "modules" / "processor"
    pc_dir.mkdir(parents=True)
    (pc_dir / "processor_config.json").write_text(
        json.dumps({"image_processor": {"max_soft_tokens": 1120}}),
        encoding="utf-8",
    )
    solver = PyTorchPrismSolver.__new__(PyTorchPrismSolver)
    solver._read_defaults = lambda _c: {"max_tokens": 1536, "prompt_margin": 128}
    solver._kv_declared = lambda _c: ("model.language_model", {"window": 2048})
    solver._input_config = None
    solver._serve_mode = True
    solver._serve_requested = False
    assert solver._kv_min_tokens(SimpleNamespace(cache_path=tmp_path)) == 2048
