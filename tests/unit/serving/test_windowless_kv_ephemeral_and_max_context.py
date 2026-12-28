"""Tests for windowless KV state handling in serving price checks and auto-ephemeral run routing."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands import run as run_mod
from neurobrix.core.state.price import StateUndeclared, kv_cache_size
from tests.unit.decoder_facts import decoding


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


def _topology_dict(*, window: int | None, with_components: bool = True) -> dict:
    topo = {
        **decoding("tts_llm", "t3", stages=[{"component": "t3", "execution": "autoregressive"}]),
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
    if not with_components:
        del topo["components"]
    return topo


def _write_dir_container(root: Path, *, model_name: str, window: int | None, with_components: bool = True) -> None:
    (root / "manifest.json").write_text(json.dumps({"nbx_container_version": "0.2", "model_name": model_name}), encoding="utf-8")
    (root / "topology.json").write_text(
        json.dumps(_topology_dict(window=window, with_components=with_components)),
        encoding="utf-8",
    )


def _write_nbx_archive(path: Path, *, model_name: str, window: int | None, with_components: bool = True) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"nbx_container_version": "0.2", "model_name": model_name}))
        zf.writestr(
            "topology.json",
            json.dumps(_topology_dict(window=window, with_components=with_components)),
        )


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

    home_root = tmp_path / "home"
    cache_root = home_root / "cache"
    cache_root.mkdir(parents=True)
    monkeypatch.setenv("NEUROBRIX_HOME", str(home_root))
    monkeypatch.setenv("NEUROBRIX_CACHE_DIR", str(cache_root))
    monkeypatch.setattr("neurobrix.cli.utils.get_cache_dir", lambda: cache_root)
    import neurobrix.nbx.cache as cache_mod
    monkeypatch.setattr(cache_mod._cache, "cache_dir", cache_root)

    # 1. Extracted cache directory with window=None -> True (and False when max_context is given)
    extracted = cache_root / "windowless-dir"
    extracted.mkdir()
    _write_dir_container(extracted, model_name="windowless-dir", window=None)
    assert run_mod._has_windowless_kv_state("windowless-dir") is True
    assert run_mod._should_use_ephemeral(_make_args(model="windowless-dir")) is False
    assert run_mod._should_use_ephemeral(_make_args(model="windowless-dir", max_context=4096)) is False

    # 2. model.nbx inside cache entry -> True (and False when max_context is given)
    cached_nbx_dir = cache_root / "windowless-cached-nbx"
    cached_nbx_dir.mkdir()
    _write_dir_container(cached_nbx_dir, model_name="windowless-cached-nbx", window=None)
    _write_nbx_archive(cached_nbx_dir / "model.nbx", model_name="windowless-cached-nbx", window=None)
    (cached_nbx_dir / ".cache_meta.json").write_text(json.dumps({"source": str(cached_nbx_dir / "model.nbx")}), encoding="utf-8")
    assert run_mod._has_windowless_kv_state("windowless-cached-nbx") is True
    assert run_mod._should_use_ephemeral(_make_args(model="windowless-cached-nbx")) is False
    assert run_mod._should_use_ephemeral(_make_args(model="windowless-cached-nbx", max_context=4096)) is False

    # 3. Direct .nbx archive path with window=None -> True (and False when max_context is given)
    nbx_dir = tmp_path / "windowless"
    nbx_dir.mkdir()
    nbx_file = nbx_dir / "model.nbx"
    _write_nbx_archive(nbx_file, model_name="windowless", window=None)
    assert run_mod._has_windowless_kv_state(str(nbx_file)) is True
    assert run_mod._should_use_ephemeral(_make_args(model=str(nbx_file))) is False
    assert run_mod._should_use_ephemeral(_make_args(model=str(nbx_file), max_context=4096)) is False

    # 4. Container without topology components map -> False (no fallback guessing)
    no_comps = cache_root / "no-comps-dir"
    no_comps.mkdir()
    _write_dir_container(no_comps, model_name="no-comps-dir", window=None, with_components=False)
    assert run_mod._should_use_ephemeral(_make_args(model="no-comps-dir")) is False

    # 5. Local container with declared window -> False
    windowed = cache_root / "windowed-dir"
    windowed.mkdir()
    _write_dir_container(windowed, model_name="windowed-dir", window=2048)
    assert run_mod._should_use_ephemeral(_make_args(model="windowed-dir")) is False

    # 6. Model not installed on disk -> False
    assert run_mod._should_use_ephemeral(_make_args(model="not-installed-model")) is False


def test_should_use_ephemeral_for_bare_post_resolve_entry_name(tmp_path: Path, monkeypatch) -> None:
    """_should_use_ephemeral resolves bare post-resolve_model_arg entry names like 'chatterbox'."""
    for env_key in ("NBX_CENSUS", "NBX_EPHEMERAL", "NBX_AUTOTUNE_CERTIFIED_ONLY"):
        monkeypatch.delenv(env_key, raising=False)

    home_root = tmp_path / "home"
    cache_root = home_root / "cache"
    cache_root.mkdir(parents=True)
    monkeypatch.setenv("NEUROBRIX_HOME", str(home_root))
    monkeypatch.setenv("NEUROBRIX_CACHE_DIR", str(cache_root))
    monkeypatch.setattr("neurobrix.cli.utils.get_cache_dir", lambda: cache_root)
    import neurobrix.nbx.cache as cache_mod
    monkeypatch.setattr(cache_mod._cache, "cache_dir", cache_root)

    chatterbox_dir = cache_root / "chatterbox"
    chatterbox_dir.mkdir()
    _write_dir_container(chatterbox_dir, model_name="chatterbox", window=None)
    from neurobrix.nbx.names import record_name
    record_name(chatterbox_dir, "ResembleAI/chatterbox")

    assert run_mod._has_windowless_kv_state("chatterbox") is True
    assert run_mod._should_use_ephemeral(_make_args(model="chatterbox")) is False
    assert run_mod._should_use_ephemeral(_make_args(model="chatterbox", max_context=4096)) is False


def test_has_windowless_kv_state_nbx_ignores_sibling_topology_json(tmp_path: Path, monkeypatch) -> None:
    """A hand-given .nbx archive reads its own topology, ignoring any sibling topology.json in target.parent."""
    home_root = tmp_path / "home"
    cache_root = home_root / "cache"
    cache_root.mkdir(parents=True)
    monkeypatch.setenv("NEUROBRIX_HOME", str(home_root))
    monkeypatch.setenv("NEUROBRIX_CACHE_DIR", str(cache_root))
    import neurobrix.nbx.cache as cache_mod
    monkeypatch.setattr(cache_mod._cache, "cache_dir", cache_root)

    nbx_dir = tmp_path / "hand_nbx"
    nbx_dir.mkdir()
    (nbx_dir / "topology.json").write_text(
        json.dumps(_topology_dict(window=None, with_components=True)),
        encoding="utf-8",
    )
    nbx_file = nbx_dir / "model.nbx"
    _write_nbx_archive(nbx_file, model_name="hand_nbx", window=448)

    assert run_mod._has_windowless_kv_state(str(nbx_file)) is False
    assert run_mod._should_use_ephemeral(_make_args(model=str(nbx_file))) is False
