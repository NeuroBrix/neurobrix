"""Unit tests for twin-branch Mac 24 GB unified-memory Prism KV margin."""
from __future__ import annotations

import json
from types import SimpleNamespace

from neurobrix.pytorch.prism.solver import PrismSolver as PyTorchPrismSolver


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
    solver._input_config = None
    solver._serve_mode = True
    solver._serve_requested = False

    margin = solver._effective_prompt_margin(container, defaults)
    assert margin == 1248
    min_toks = solver._kv_min_tokens(container)
    # 2 * (512 + 1248) = 3520, strictly > old 2 * (512 + 128) = 1280
    assert min_toks >= 2048
