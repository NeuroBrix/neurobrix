"""Tests for windowless KV state handling in serving price checks and auto-ephemeral run routing."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands import run as run_mod
from neurobrix.core.state.price import StateUndeclared, kv_cache_size


def _make_args(**kw):
    base = dict(
        model="windowless-model",
        hardware=None,
        ephemeral=False,
        explain_plan=False,
        certified_only=False,
        turns=None,
        profile_kernels=None,
        proof_card=None,
        compiled=False,
        sequential=False,
        triton=True,
        triton_sequential=False,
        reference_image=None,
        reference_audio=None,
        input_image=None,
        input_video=None,
        mask_image=None,
        video=None,
        fps=None,
        num_frames=None,
        system=None,
        set=None,
        no_resolution_binning=False,
        max_context=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _write_topology(root: Path, *, window: int | None) -> None:
    topology = {
        "components": {
            "t3": {"role": "language_model"},
        },
        "flow": {"type": "tts_llm", "stages": [{"component": "t3", "execution": "autoregressive"}]},
        "state": {
            "t3": [
                {
                    "kind": "kv",
                    "layers": 4,
                    "kv_heads": 2,
                    "k_dim": 64,
                    "v_dim": 64,
                    "window": window,
                }
            ]
        },
    }
    (root / "topology.json").write_text(json.dumps(topology), encoding="utf-8")


def _write_nbx_archive(path: Path, *, window: int | None) -> None:
    topology = {
        "components": {
            "t3": {"role": "language_model"},
        },
        "flow": {"type": "tts_llm", "stages": [{"component": "t3", "execution": "autoregressive"}]},
        "state": {
            "t3": [
                {
                    "kind": "kv",
                    "layers": 4,
                    "kv_heads": 2,
                    "k_dim": 64,
                    "v_dim": 64,
                    "window": window,
                }
            ]
        },
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("topology.json", json.dumps(topology))


def test_kv_cache_size_serve_windowless_unbounded_raises() -> None:
    """Unbounded serve on a windowless KV entry raises StateUndeclared."""
    entry = {"kind": "kv", "layers": 4, "kv_heads": 2, "k_dim": 64, "v_dim": 64, "window": None}
    with pytest.raises(
        StateUndeclared,
        match="ZERO FALLBACK: serving plans the decoder's whole window, and its KV state declares none",
    ):
        kv_cache_size(
            entry=entry,
            token_bytes=1024,
            max_tokens=128,
            prompt_margin=128,
            serve=True,
            remaining_bytes=16 * 1024 * 1024,
            max_context=None,
        )


def test_kv_cache_size_serve_windowless_with_explicit_max_context_bounds_cache() -> None:
    """Explicit max_context bounds a windowless KV entry when serving, respecting memory limits."""
    entry = {"kind": "kv", "layers": 4, "kv_heads": 2, "k_dim": 64, "v_dim": 64, "window": None}
    plan = kv_cache_size(
        entry=entry,
        token_bytes=1024,
        max_tokens=128,
        prompt_margin=128,
        serve=True,
        remaining_bytes=16 * 1024 * 1024,
        max_context=4096,
    )
    assert plan["max_cache_len"] == 4096
    assert plan["memory_bytes"] == 4096 * 1024

    tight = kv_cache_size(
        entry=entry,
        token_bytes=1024,
        max_tokens=128,
        prompt_margin=128,
        serve=True,
        remaining_bytes=1024 * 1024,
        max_context=4096,
    )
    assert tight["max_cache_len"] == 1024


def test_should_use_ephemeral_for_local_windowless_kv_containers(tmp_path: Path, monkeypatch) -> None:
    """_should_use_ephemeral returns True for local windowless-KV containers unless max_context is set."""
    for env_key in ("NBX_CENSUS", "NBX_EPHEMERAL", "NBX_AUTOTUNE_CERTIFIED_ONLY"):
        monkeypatch.delenv(env_key, raising=False)

    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    monkeypatch.setattr("neurobrix.cli.utils.get_cache_dir", lambda: cache_root)

    # 1. Extracted cache directory with window=None -> True (and False when max_context is given)
    extracted = cache_root / "windowless-dir"
    extracted.mkdir()
    _write_topology(extracted, window=None)
    assert run_mod._should_use_ephemeral(_make_args(model="windowless-dir")) is True
    assert run_mod._should_use_ephemeral(_make_args(model="windowless-dir", max_context=4096)) is False

    # 2. Direct .nbx archive path with window=None -> True (and False when max_context is given)
    nbx_file = tmp_path / "windowless.nbx"
    _write_nbx_archive(nbx_file, window=None)
    assert run_mod._should_use_ephemeral(_make_args(model=str(nbx_file))) is True
    assert run_mod._should_use_ephemeral(_make_args(model=str(nbx_file), max_context=4096)) is False

    # 3. Local container with declared window -> False
    windowed = cache_root / "windowed-dir"
    windowed.mkdir()
    _write_topology(windowed, window=2048)
    assert run_mod._should_use_ephemeral(_make_args(model="windowed-dir")) is False

    # 4. Model not installed on disk -> False
    assert run_mod._should_use_ephemeral(_make_args(model="not-installed-model")) is False
