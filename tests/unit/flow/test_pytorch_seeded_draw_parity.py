"""Parity and isolation tests for PyTorch seeded_draw and core/flow shared_steps."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
pytest.importorskip("torch")
import torch

from nbxtensor.random import seeded_draw as lib_draw
from neurobrix.core.flow import shared_steps
from neurobrix.pytorch import seeded_draw as pt_draw

REPO = Path(__file__).resolve().parents[3]


def test_seeded_gaussian_matches_library_bit_for_bit():
    for seed in (0, 42, 1234, 999999):
        for shape in ((1, 4, 8, 8), (1, 80, 32)):
            a = pt_draw.seeded_gaussian(seed, shape)
            b = lib_draw.seeded_gaussian(seed, shape)
            assert a.dtype == np.float32 and b.dtype == np.float32
            assert a.shape == b.shape == shape
            assert np.array_equal(a, b)


def test_draw_from_probabilities_matches_library_for_numpy_and_torch():
    rng_logits = np.random.default_rng(7)
    logits = rng_logits.standard_normal(256)
    seen = [3, 17, 42, 17]

    assert pt_draw.draw_from_probabilities(logits, 0.0, seen_ids=seen, repetition_penalty=1.2) == (
        lib_draw.draw_from_probabilities(logits, 0.0, seen_ids=seen, repetition_penalty=1.2)
    )

    for top_p in (1.0, 0.85, 0.5):
        r_pt = np.random.RandomState(1234)
        r_lib = np.random.RandomState(1234)
        for _ in range(10):
            row = rng_logits.standard_normal(128)
            pt_tok = pt_draw.draw_from_probabilities(
                torch.from_numpy(row), 0.7, top_p=top_p, seen_ids=seen, repetition_penalty=1.15, rng=r_pt
            )
            lib_tok = lib_draw.draw_from_probabilities(
                row, 0.7, top_p=top_p, seen_ids=seen, repetition_penalty=1.15, rng=r_lib
            )
            assert pt_tok == lib_tok


def test_draw_from_masked_logits_matches_library():
    rng_logits = np.random.default_rng(19)
    seen = [1, 5, 9, 100]

    for min_p, top_p in ((0.0, 1.0), (0.05, 0.95), (0.1, 0.8)):
        r_pt = np.random.RandomState(1234)
        r_lib = np.random.RandomState(1234)
        for _ in range(10):
            row = rng_logits.standard_normal(200)
            pt_tok = pt_draw.draw_from_masked_logits(
                torch.from_numpy(row), 0.8, top_p=top_p, min_p=min_p, seen_ids=seen, repetition_penalty=1.2, rng=r_pt
            )
            lib_tok = lib_draw.draw_from_masked_logits(
                row, 0.8, top_p=top_p, min_p=min_p, seen_ids=seen, repetition_penalty=1.2, rng=r_lib
            )
            assert pt_tok == lib_tok


def test_seeded_draw_stream_draw_and_chattts_match_library():
    rng_logits = np.random.default_rng(31)
    s_pt = pt_draw.SeededDrawStream(2026)
    s_lib = lib_draw.SeededDrawStream(2026)
    seen = [2, 4, 4, 15]

    for step in range(12):
        row = rng_logits.standard_normal(150)
        if step % 3 == 0:
            row[10] = row[11]  # tie-breaking check
        a = s_pt.draw(torch.from_numpy(row), temperature=0.8, top_k=20, top_p=0.9, seen_ids=seen, repetition_penalty=1.1)
        b = s_lib.draw(row, temperature=0.8, top_k=20, top_p=0.9, seen_ids=seen, repetition_penalty=1.1)
        assert a == b
        assert s_pt.draws == s_lib.draws

    for step in range(8):
        row = rng_logits.standard_normal(150)
        a = s_pt.draw_chattts(
            row, temperature=0.7, top_p=0.85, top_k=15, min_tokens_to_keep=3,
            seen_ids=seen, repetition_penalty=1.15, penalty_window=8,
            eos_masked=(step < 3), eos_id=0,
        )
        b = s_lib.draw_chattts(
            row, temperature=0.7, top_p=0.85, top_k=15, min_tokens_to_keep=3,
            seen_ids=seen, repetition_penalty=1.15, penalty_window=8,
            eos_masked=(step < 3), eos_id=0,
        )
        assert a == b
        assert s_pt.draws == s_lib.draws


def test_shared_steps_tensor_helpers_without_nbxtensor():
    t = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    arr = np.array([3.0, 4.0], dtype=np.float32)
    assert shared_steps._is_tensor(t)
    assert shared_steps._is_tensor(arr)
    assert not shared_steps._is_tensor([1, 2])
    result = shared_steps.float32_host(t.float())
    assert isinstance(result, np.ndarray) and result.dtype == np.float32
    assert np.allclose(result, np.array([1.0, 2.0], dtype=np.float32))
    assert shared_steps.float32_host(arr) is arr


def test_core_flows_import_and_draw_without_nbxtensor():
    import ast

    for rel in (
        "shared_steps.py",
        "dual_ar.py",
        "tts_llm.py",
        "speech.py",
        "speech_cfm.py",
        "image_gen.py",
        "autoregressive.py",
    ):
        tree = ast.parse((REPO / "src" / "neurobrix" / "core" / "flow" / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("nbxtensor"), f"{rel} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("nbxtensor"), f"{rel} imports from {node.module}"

    script = """
import importlib.abc
import sys

class _BlockNbxtensor(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "nbxtensor" or fullname.startswith("nbxtensor."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockNbxtensor())
import neurobrix

import torch
import numpy as np
from neurobrix.core.flow import shared_steps, speech, speech_cfm, image_gen
from neurobrix.pytorch import seeded_draw

assert shared_steps._is_tensor(torch.zeros(2, 3))
assert np.array_equal(shared_steps.float32_host(torch.tensor([1.5, 2.5])), np.array([1.5, 2.5], dtype=np.float32))
g = seeded_draw.seeded_gaussian(7, (1, 2, 4))
assert g.shape == (1, 2, 4) and g.dtype == np.float32
newly = {k for k in sys.modules if (k == "nbxtensor" or k.startswith("nbxtensor.")) and k not in pre_nbxt}
assert not newly, f"unexpected nbxtensor imports: {newly}"
print("OK")
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO / "src"))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "OK" in proc.stdout


@pytest.mark.parametrize("logits", [[-np.inf, -np.inf], [0.5, np.nan, 1.0], [0.5, np.inf, 1.0]],
                         ids=["all_masked", "a_nan_logit", "a_pos_inf_logit"])
def test_unusable_distribution_refusal_matches_library(logits):
    pt_stream = pt_draw.SeededDrawStream(7)
    lib_stream = lib_draw.SeededDrawStream(7)
    with pytest.raises(pt_draw.UnusableDistribution, match="not finite"):
        pt_stream.draw(logits, temperature=1.0)
    with pytest.raises(lib_draw.UnusableDistribution, match="not finite"):
        lib_stream.draw(logits, temperature=1.0)
    assert pt_stream.draws == lib_stream.draws == 0

    with pytest.raises(pt_draw.UnusableDistribution, match="not finite"):
        pt_stream.draw_chattts(logits, temperature=1.0, top_p=1.0, top_k=0)
    with pytest.raises(lib_draw.UnusableDistribution, match="not finite"):
        lib_stream.draw_chattts(logits, temperature=1.0, top_p=1.0, top_k=0)
    assert pt_stream.draws == lib_stream.draws == 0


@pytest.mark.parametrize("temperature", [0.0, -1.0], ids=["zero", "negative"])
@pytest.mark.parametrize("logits", [[-np.inf, -np.inf], [0.5, np.nan, 1.0], [0.5, np.inf, 1.0]],
                         ids=["all_masked", "a_nan_logit", "a_pos_inf_logit"])
def test_greedy_draw_refusal_matches_library(logits, temperature):
    for method, extra in (("draw", {}), ("draw_chattts", {"top_p": 1.0, "top_k": 0})):
        pt_stream = pt_draw.SeededDrawStream(7)
        lib_stream = lib_draw.SeededDrawStream(7)
        with pytest.raises(pt_draw.UnusableDistribution, match="not finite"):
            getattr(pt_stream, method)(logits, temperature=temperature, **extra)
        with pytest.raises(lib_draw.UnusableDistribution, match="not finite"):
            getattr(lib_stream, method)(logits, temperature=temperature, **extra)
        assert pt_stream.draws == lib_stream.draws == 0


@pytest.mark.parametrize(
    "filters",
    [{"top_k": 1}, {"top_p": 0.5}, {"top_k": 2, "top_p": 0.5}],
    ids=["top_k", "top_p", "both"],
)
def test_nan_logit_refused_before_filters_matches_library(filters):
    pt_stream = pt_draw.SeededDrawStream(7)
    lib_stream = lib_draw.SeededDrawStream(7)
    with pytest.raises(pt_draw.UnusableDistribution, match="not finite"):
        pt_stream.draw([0.5, np.nan, 1.0], temperature=1.0, **filters)
    with pytest.raises(lib_draw.UnusableDistribution, match="not finite"):
        lib_stream.draw([0.5, np.nan, 1.0], temperature=1.0, **filters)
    assert pt_stream.draws == lib_stream.draws == 0

    pt_stream = pt_draw.SeededDrawStream(7)
    lib_stream = lib_draw.SeededDrawStream(7)
    kw = dict(temperature=1.0, top_p=filters.get("top_p", 1.0), top_k=filters.get("top_k", 0), min_tokens_to_keep=1)
    with pytest.raises(pt_draw.UnusableDistribution, match="not finite"):
        pt_stream.draw_chattts([0.5, np.nan, 1.0, 0.2], **kw)
    with pytest.raises(lib_draw.UnusableDistribution, match="not finite"):
        lib_stream.draw_chattts([0.5, np.nan, 1.0, 0.2], **kw)
    assert pt_stream.draws == lib_stream.draws == 0


def test_overflow_and_eos_masked_refusals_and_valid_greedy_match_library():
    pt_stream = pt_draw.SeededDrawStream(7)
    lib_stream = lib_draw.SeededDrawStream(7)
    with pytest.raises(pt_draw.UnusableDistribution, match="not finite"):
        pt_stream.draw([1e300, 0.0], temperature=1e-10)
    with pytest.raises(lib_draw.UnusableDistribution, match="not finite"):
        lib_stream.draw([1e300, 0.0], temperature=1e-10)
    assert pt_stream.draws == lib_stream.draws == 0

    pt_stream = pt_draw.SeededDrawStream(7)
    lib_stream = lib_draw.SeededDrawStream(7)
    with pytest.raises(pt_draw.UnusableDistribution, match="not finite"):
        pt_stream.draw_chattts([-np.inf, 2.0, -np.inf], temperature=1.0, top_p=1.0, top_k=0, eos_masked=True, eos_id=1)
    with pytest.raises(lib_draw.UnusableDistribution, match="not finite"):
        lib_stream.draw_chattts([-np.inf, 2.0, -np.inf], temperature=1.0, top_p=1.0, top_k=0, eos_masked=True, eos_id=1)
    assert pt_stream.draws == lib_stream.draws == 0

    valid = [-np.inf, 2.0, -np.inf, 3.0, 1.0]
    assert pt_draw.SeededDrawStream(3).draw(valid, temperature=0.0) == lib_draw.SeededDrawStream(3).draw(valid, temperature=0.0) == 3
    assert pt_draw.SeededDrawStream(3).draw_chattts(valid, temperature=0.0, top_p=1.0, top_k=0) == lib_draw.SeededDrawStream(3).draw_chattts(valid, temperature=0.0, top_p=1.0, top_k=0) == 3
