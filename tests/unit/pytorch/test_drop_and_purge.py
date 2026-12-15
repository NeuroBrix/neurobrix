"""Unit tests for PyTorch --drop-original-weights, the inspect --json quant cache scanner, and --purge-quant-cache: the
cells of tests/unit/triton/test_triton_drop_and_purge.py translated to torch, cell for cell."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


# `only` None (a direct call) and the executor's consumed set (what the entry hands on): the drop runs for both
@pytest.mark.parametrize("consumed", [None, {"layers.0.q.weight", "embed_tokens.weight"}])
# a declared tensor the graph never reads: neither quantized nor consumed, so the drop would leave its shard the only copy
@pytest.mark.parametrize("declares_unread", [False, True])
def test_pytorch_drop_original_weights_warm_load_and_refusals(tmp_path, monkeypatch, consumed, declares_unread):
    import neurobrix.pytorch.core.runtime.runtime_quant as rq
    from neurobrix.core.state.quant_cache_layout import inspect_quant_disk_cache, read_dropped_marker

    (tmp_path / "nbx_home").mkdir()
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))

    nbx_dir = tmp_path / "models" / "tiny"
    w_dir = nbx_dir / "components" / "model" / "weights"
    w_dir.mkdir(parents=True)
    shard = w_dir / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"S" * 128)
    (nbx_dir / "components" / "model" / "weights_index.json").write_text(
        json.dumps({"tensors": {"layers.0.q.weight": {"shard": shard.name, "shape": [8, 64], "dtype": "float16"},
                                **({"unread.extra": {"shard": shard.name, "shape": [4], "dtype": "float16"}}
                                   if declares_unread else {})}}),
        encoding="utf-8",
    )
    dag = {
        "ops": {
            "mm0": {"op_type": "aten::linear", "input_tensor_ids": ["x", "param::layers.0.q.weight"], "output_tensor_ids": ["y"]}
        }
    }

    g = torch.Generator().manual_seed(7)
    w_arr = (torch.randn(8, 64, generator=g) * 0.2).to(torch.float16)
    e_arr = (torch.randn(16, 8, generator=g) * 0.2).to(torch.float16)

    def _fake_load(_nbx_path, _comp, _dev, _dt, **_kw):
        only = _kw.get("only")
        all_t = {"layers.0.q.weight": w_arr, "embed_tokens.weight": e_arr}
        return {k: v for k, v in all_t.items() if only is None or k in only}

    monkeypatch.setattr(
        rq,
        "_quantize_entry_to_cache",
        lambda orig, nbxq_path, mode, gs, dev_str, pretranspose=False: (
            (nbxq_path.write_bytes(b"NBXQ1"), SimpleNamespace(mode=mode))[1],
            64,
            0.001,
        ),
    )
    monkeypatch.setattr(rq, "load_quantized_tensor", lambda p, device="cpu": SimpleNamespace(loaded_from=str(p), device=device))

    if declares_unread:
        with pytest.raises(RuntimeError, match="ZERO FALLBACK: cannot --drop-original-weights for 'model': the quant "
                                               "cache at .* would not hold 1 declared tensor\\(s\\) \\(unread.extra\\)"):
            rq.load_component_or_quant(
                "int8", dag, "tiny", lambda ids, *_: {"layers.0.q.weight"}, str(nbx_dir), "model",
                "cpu", torch.float16, None, consumed, None, _fake_load, lambda _l, q: q,
                drop_original_weights=True,
            )
        assert shard.exists() and read_dropped_marker(str(nbx_dir), "model") is None
        return
    loaded = rq.load_component_or_quant(
        "int8", dag, "tiny", lambda ids, *_: {"layers.0.q.weight"}, str(nbx_dir), "model",
        "cpu", torch.float16, None, consumed, None, _fake_load, lambda _l, q: q,
        drop_original_weights=True,
    )
    assert "embed_tokens.weight" in loaded and "layers.0.q.weight" in loaded
    assert not shard.exists()
    marker = read_dropped_marker(str(nbx_dir), "model")
    assert marker is not None and marker["mode"] == "int8"

    # inspect_quant_disk_cache finds the PyTorch cache under cache/quant/pytorch/
    info = inspect_quant_disk_cache(str(nbx_dir))
    assert info["has_original_weights"] is False
    assert info["cached_quant_modes"] == ["int8"]
    assert info["total_quant_cache_bytes"] > 0

    # qw_mode="none" refuses by name after shards dropped
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: original weight shards"):
        rq.load_component_or_quant(
            "none", dag, "tiny", lambda *_: set(), str(nbx_dir), "model",
            "cpu", torch.float16, None, None, None, _fake_load, lambda _l, q: q,
        )

    # Warm quantized load succeeds with shards deleted (never calls _fake_load)
    def _forbid_load(*_a, **_kw):
        raise AssertionError("warm dropped load should not read original shards")

    warm = rq.load_component_or_quant(
        "int8", dag, "tiny", lambda *_: set(), str(nbx_dir), "model",
        "cpu", torch.float16, None, None, None, _forbid_load, lambda _l, q: q,
    )
    assert "embed_tokens.weight" in warm and "layers.0.q.weight" in warm


def test_purge_quant_caches_scopes_by_model_and_refuses_dropped(tmp_path, monkeypatch):
    from neurobrix.core.state.quant_cache_layout import dropped_marker_path, inspect_quant_disk_cache, purge_quant_caches

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    m1 = tmp_path / "cache" / "m1"
    m2 = tmp_path / "cache" / "m2"
    (m1 / "components" / "model" / "weights").mkdir(parents=True)
    (m2 / "components" / "model" / "weights").mkdir(parents=True)
    (m1 / "components" / "model" / "weights" / "a.safetensors").write_bytes(b"A" * 32)
    (m2 / "components" / "model" / "weights" / "b.safetensors").write_bytes(b"B" * 32)

    q_pt_1 = tmp_path / "nbx_home" / "cache" / "quant" / "pytorch" / "fp_m1"
    q_pt_2 = tmp_path / "nbx_home" / "cache" / "quant" / "pytorch" / "fp_m2"
    q_triton_1 = tmp_path / "nbx_home" / "cache" / "quant" / "triton" / "fp_m1"
    for d, nbx, mode in ((q_pt_1, m1, "int4"), (q_pt_2, m2, "int8"), (q_triton_1, m1, "int8")):
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"nbx_path": str(nbx.resolve()), "mode": mode}), encoding="utf-8")
        (d / "w.nbxq1").write_bytes(b"X" * 64)

    info1 = inspect_quant_disk_cache(str(m1))
    assert info1["cached_quant_modes"] == ["int4", "int8"]

    res = purge_quant_caches(str(m1))
    assert res["bytes_freed"] > 0
    assert not q_pt_1.exists() and not q_triton_1.exists()
    assert q_pt_2.exists()

    # Refuses purge if original shards were dropped
    dropped_marker_path(str(m2), "model").write_text(json.dumps({"mode": "int8"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: cannot --purge-quant-cache"):
        purge_quant_caches(str(m2))


def test_drop_uses_current_fingerprint_not_stale_sorted_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))
    model_dir = tmp_path / "models" / "ModelStale"
    comp_dir = model_dir / "components" / "lm"
    comp_dir.mkdir(parents=True)
    (comp_dir / "shard_0.safetensors").write_bytes(b"orig")
    (comp_dir / "weights_index.json").write_text(json.dumps({"w": "shard_0.safetensors"}), encoding="utf-8")

    # Stale cache dir that sorts alphabetically BEFORE any real fingerprint
    q_pt = tmp_path / "cache" / "quant" / "pytorch"
    stale_dir = q_pt / "000_stale_bfloat16"
    stale_dir.mkdir(parents=True)
    (stale_dir / "manifest.json").write_text(
        json.dumps({"nbx_path": str(model_dir.resolve()), "component": "lm", "mode": "int8", "compute_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    (stale_dir / "weights_index.json").write_text(json.dumps({"w": "w.nbxq1"}), encoding="utf-8")
    (stale_dir / "w.nbxq1").write_bytes(b"stale")

    current_dir = q_pt / "zzz_current_float16"
    current_dir.mkdir(parents=True)
    (current_dir / "manifest.json").write_text(
        json.dumps({"nbx_path": str(model_dir.resolve()), "component": "lm", "mode": "int8", "compute_dtype": "float16"}),
        encoding="utf-8",
    )
    (current_dir / "weights_index.json").write_text(json.dumps({"w": "w.nbxq1"}), encoding="utf-8")
    (current_dir / "w.nbxq1").write_bytes(b"curr")

    import neurobrix.pytorch.core.runtime.runtime_quant as rq

    def fake_split(*args, resolved_root_out=None, **kwargs):
        if resolved_root_out is not None:
            resolved_root_out.append(current_dir)
        return {"norm.weight": torch.ones(4, dtype=torch.float16)}, {"w": "q"}

    monkeypatch.setattr(rq, "load_weights_split", fake_split)
    rq.load_component_or_quant(
        "int8", {"ops": {}}, "ModelStale", lambda *a: set(),
        str(model_dir), "lm", "cpu", torch.float16, None, None, None,
        lambda *a, **kw: {}, lambda d, q: q,
        drop_original_weights=True,
    )
    marker = json.loads((comp_dir / ".shards_dropped.json").read_text(encoding="utf-8"))
    assert marker["fingerprint"] == "zzz_current_float16"
    assert not (comp_dir / "shard_0.safetensors").exists()

    # Incomplete cache dir must refuse loudly
    incomplete = q_pt / "incomplete_dir"
    incomplete.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="incomplete quant cache"):
        rq._drop_shards_if_ready(str(model_dir), "lm", "int8", torch.float16, {}, cache_dir=incomplete)


def test_purge_per_dir_bytes_and_remove_all_reports_skipped(tmp_path, monkeypatch, capsys):
    from neurobrix.core.state.quant_cache_layout import purge_quant_caches, unlink_extracted_shards_under_lock
    from neurobrix.cli.commands.registry import _purge_model_quant_cache

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))
    model_dir = tmp_path / "cache" / "models" / "ModelPurgeBytes"
    comp_dir = model_dir / "components" / "lm"
    comp_dir.mkdir(parents=True)
    (comp_dir / "shard_0.safetensors").write_bytes(b"orig")

    d1 = tmp_path / "cache" / "quant" / "pytorch" / "ModelPurgeBytes_lm_1"
    d1.mkdir(parents=True)
    (d1 / "manifest.json").write_text(json.dumps({"nbx_path": str(model_dir.resolve()), "mode": "int8"}), encoding="utf-8")
    (d1 / "a.bin").write_bytes(b"1" * 100)

    d2 = tmp_path / "cache" / "quant" / "triton" / "ModelPurgeBytes_lm_2"
    d2.mkdir(parents=True)
    (d2 / "manifest.json").write_text(json.dumps({"nbx_path": str(model_dir.resolve()), "mode": "int8"}), encoding="utf-8")
    (d2 / "b.bin").write_bytes(b"2" * 250)

    # Measured without removing anything (the purge's own removal stood down for this call only), so the
    # real purge below finds the same directories.
    from neurobrix.core.state import quant_cache_layout as qcl
    with monkeypatch.context() as m:
        m.setattr(qcl, "shutil", SimpleNamespace(rmtree=lambda path: None))
        res = purge_quant_caches(str(model_dir))
    assert d1.is_dir() and d2.is_dir()
    sizes = {e["path"]: e["bytes"] for e in res["removed_entries"]}
    assert sizes[str(d1)] != sizes[str(d2)]
    assert sum(sizes.values()) == res["bytes_freed"]

    record = {"removed": []}
    _purge_model_quant_cache("ModelPurgeBytes", model_dir, record, standalone=True)
    assert [e["bytes"] for e in record["removed"]] == [sizes[str(d1)], sizes[str(d2)]]

    # Missing cache_path refuses when standalone=True (no Path(model_name) fallback)
    with pytest.raises(SystemExit):
        _purge_model_quant_cache("MissingModel", tmp_path / "missing", {"removed": []}, standalone=True)

    # Dropped shards under remove --all (standalone=False) emits and records skipped_quant_caches
    unlink_extracted_shards_under_lock(str(model_dir), "lm", fingerprint="fp1", mode="int8", dtype_label="float16")
    rec_all = {"removed": []}
    _purge_model_quant_cache("ModelPurgeBytes", model_dir, rec_all, standalone=False)
    out = capsys.readouterr().out
    assert "Skipped quant cache purge for ModelPurgeBytes" in out
    assert rec_all["skipped_quant_caches"][0]["model"] == "ModelPurgeBytes"


def test_a_dropped_components_cache_survives_the_eviction_of_another_models_cold_build(tmp_path, monkeypatch):
    """The cache a dropped component's marker names is that component's only copy: a cold build of another model under a
    one-entry bound evicts around it (its pin, written with the marker under the cache lock), never it."""
    import os
    import neurobrix.pytorch.core.runtime.runtime_quant as rq
    from neurobrix.core.state.quant_cache_layout import quant_cache_root, read_dropped_marker

    (tmp_path / "nbx_home").mkdir()
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    monkeypatch.setenv("NBX_QUANT_CACHE_MAX_ENTRIES", "1")
    monkeypatch.setattr(rq, "_quantize_entry_to_cache", lambda orig, nbxq_path, mode, gs, dev_str, pretranspose=False: (
        (nbxq_path.write_bytes(b"NBXQ1"), SimpleNamespace(mode=mode))[1], 64, 0.001))
    monkeypatch.setattr(rq, "load_quantized_tensor", lambda p, device="cpu": SimpleNamespace(loaded_from=str(p)))
    dag = {"ops": {"lin": {"op_type": "aten::linear", "input_tensor_ids": ["x", "param::layers.0.q.weight"],
                           "output_tensor_ids": ["y"]}}}
    w = torch.zeros((8, 64), dtype=torch.float16)

    def _load(name, drop):
        nbx_dir = tmp_path / "models" / name
        (nbx_dir / "components" / "model" / "weights").mkdir(parents=True)
        (nbx_dir / "components" / "model" / "weights" / "s.safetensors").write_bytes(b"S" * 64)
        (nbx_dir / "components" / "model" / "weights_index.json").write_text(json.dumps(
            {"tensors": {"layers.0.q.weight": {"shard": "s.safetensors", "shape": [8, 64], "dtype": "float16"}}}),
            encoding="utf-8")
        rq.load_component_or_quant("int8", dag, name, lambda *_: {"layers.0.q.weight"}, str(nbx_dir), "model", "cpu",
                                   torch.float16, None, None, None, lambda *_a, **_k: {"layers.0.q.weight": w},
                                   lambda _l, q: q, drop_original_weights=drop)
        return nbx_dir

    fp_a = read_dropped_marker(str(_load("a", True)), "model")["fingerprint"]
    root = quant_cache_root("pytorch")
    os.utime(root / fp_a, (100.0, 100.0))                    # the oldest entry: the first eviction would take it
    _load("b", False)
    assert (root / fp_a / "weights_index.json").is_file()
    assert len([d for d in root.iterdir() if d.is_dir()]) == 2


def test_a_drop_that_lands_between_the_check_and_the_locks_refuses_the_purge(tmp_path, monkeypatch):
    """The purge checks the dropped markers again once it holds every component lock: a drop that wrote its marker
    after the first check refuses the purge by name, and the cache (that component's only copy) stays."""
    from contextlib import contextmanager
    import neurobrix.core.state.quant_cache_layout as layout

    (tmp_path / "nbx_home").mkdir()
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    m = tmp_path / "cache" / "m"
    (m / "components" / "model" / "weights").mkdir(parents=True)
    q = layout.quant_cache_root("pytorch") / "fp_m"
    q.mkdir(parents=True)
    (q / "manifest.json").write_text(json.dumps({"nbx_path": str(m.resolve()), "mode": "int8"}), encoding="utf-8")
    real_lock = layout.exclusive_component_lock_nonblocking

    @contextmanager
    def _lock_after_a_drop(nbx_path, component):
        layout.dropped_marker_path(nbx_path, component).write_text(
            json.dumps({"mode": "int8", "fingerprint": "fp_m"}), encoding="utf-8")
        with real_lock(nbx_path, component):
            yield

    monkeypatch.setattr(layout, "exclusive_component_lock_nonblocking", _lock_after_a_drop)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: cannot --purge-quant-cache for 'm': original weight shards "
                                           "were dropped for component\\(s\\) \\(model\\)"):
        layout.purge_quant_caches(str(m))
    assert q.is_dir()


def test_the_purge_removes_the_models_caches_of_the_old_flat_pytorch_layout_and_keeps_another_models(tmp_path, monkeypatch):
    """Installs that ran PyTorch quant before the per-branch roots hold `quant/<fp>/component_index.json`: the purge
    finds the model's own, removes them under the component locks and counts them; another model's stays."""
    from neurobrix.core.state.quant_cache_layout import purge_quant_caches, quant_cache_root

    (tmp_path / "nbx_home").mkdir()
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    flat = quant_cache_root("pytorch").parent
    dirs = {}
    for name in ("m1", "m2"):
        model = tmp_path / "cache" / name
        (model / "components" / "model" / "weights").mkdir(parents=True)
        d = dirs[name] = flat / f"{name}_model_fp"
        d.mkdir(parents=True)
        (d / "component_index.json").write_text(json.dumps({"version": 1, "component": "model", "mode": "int8",
                                                            "nbx_path": str(model)}), encoding="utf-8")
        (d / "w.nbxq1").write_bytes(b"Q" * 40)
    res = purge_quant_caches(str(tmp_path / "cache" / "m1"))
    assert res["removed_dirs"] == [str(dirs["m1"])] and res["bytes_freed"] > 40 and res["modes"] == ["int8"]
    assert not dirs["m1"].exists() and dirs["m2"].is_dir()


def test_a_drop_whose_cache_an_eviction_removed_first_refuses_and_keeps_the_shards(tmp_path, monkeypatch):
    """The drop checks its cache under eviction's lock: an eviction that held the lock first left no cache, so the drop
    refuses by name and the original shards stay (checked before the lock, the drop would unlink them with no copy)."""
    import shutil
    from contextlib import contextmanager
    import neurobrix.pytorch.core.runtime.runtime_quant as rq

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))
    model_dir = tmp_path / "models" / "ModelEvicted"
    comp_dir = model_dir / "components" / "lm"
    comp_dir.mkdir(parents=True)
    (comp_dir / "shard_0.safetensors").write_bytes(b"orig")
    (comp_dir / "weights_index.json").write_text(json.dumps({"w": "shard_0.safetensors"}), encoding="utf-8")
    cache = tmp_path / "cache" / "quant" / "pytorch" / "fp_evicted"
    cache.mkdir(parents=True)
    (cache / "manifest.json").write_text(json.dumps({"nbx_path": str(model_dir.resolve()), "component": "lm"}),
                                         encoding="utf-8")
    (cache / "weights_index.json").write_text(json.dumps({"w": "w.nbxq1"}), encoding="utf-8")
    (cache / "w.nbxq1").write_bytes(b"q")
    real_lock = rq.quant_cache_lock

    @contextmanager
    def _evicted_before_the_lock(root, branch, *, exclusive):
        if cache.is_dir():
            shutil.rmtree(cache)                        # the eviction that held the lock first
        with real_lock(root, branch, exclusive=exclusive):
            yield

    monkeypatch.setattr(rq, "quant_cache_lock", _evicted_before_the_lock)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: cannot --drop-original-weights for 'lm': incomplete quant cache"):
        rq._drop_shards_if_ready(str(model_dir), "lm", "int8", torch.float16, {}, cache_dir=cache)
    assert (comp_dir / "shard_0.safetensors").is_file() and not (comp_dir / ".shards_dropped.json").exists()


def test_a_purge_that_runs_during_a_drop_never_loses_the_weights(tmp_path, monkeypatch):
    """A purge started while a drop holds its branch's cache lock (here inside the drop's dense save) waits on that lock:
    either the drop completes with its cache intact and the purge then refuses by name on the dropped marker, or the
    purge ran first and the drop refuses by name keeping the original shards. The weights always keep one copy."""
    import threading
    import time
    import neurobrix.pytorch.core.runtime.runtime_quant as rq
    from neurobrix.core.state.quant_cache_layout import purge_quant_caches, quant_cache_root

    (tmp_path / "nbx_home").mkdir()
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "nbx_home"))
    model_dir = tmp_path / "models" / "ModelRace"
    comp_dir = model_dir / "components" / "lm"
    comp_dir.mkdir(parents=True)
    shard = comp_dir / "shard_0.safetensors"
    shard.write_bytes(b"orig")
    (comp_dir / "weights_index.json").write_text(json.dumps({"w": "shard_0.safetensors"}), encoding="utf-8")
    cache = quant_cache_root("pytorch") / "ModelRace_lm_fp"
    cache.mkdir(parents=True)
    (cache / "manifest.json").write_text(json.dumps({"nbx_path": str(model_dir.resolve()), "component": "lm",
                                                     "mode": "int8"}), encoding="utf-8")
    (cache / "weights_index.json").write_text(json.dumps({"w": "w.nbxq1"}), encoding="utf-8")
    (cache / "w.nbxq1").write_bytes(b"q")
    purge = {}

    def _purge():
        try:
            purge["result"] = purge_quant_caches(str(model_dir))
        except RuntimeError as exc:
            purge["error"] = str(exc)

    thread = threading.Thread(target=_purge)
    real_save = rq._save_nonquant_cache

    def _save_then_purge(cache_dir, loaded):
        real_save(cache_dir, loaded)
        thread.start()
        time.sleep(0.5)                                      # the purge's moment, inside the drop's locked window

    monkeypatch.setattr(rq, "_save_nonquant_cache", _save_then_purge)
    drop_error = None
    try:
        rq._drop_shards_if_ready(str(model_dir), "lm", "int8", torch.float16, {"norm.weight": torch.ones(4, dtype=torch.float16)}, cache_dir=cache)
    except RuntimeError as exc:
        drop_error = str(exc)
    thread.join(timeout=30)
    assert not thread.is_alive()
    if drop_error is None:
        assert (cache / "weights_index.json").is_file() and (cache / "w.nbxq1").is_file()
        assert (comp_dir / ".shards_dropped.json").is_file() and not shard.exists()
        assert "result" not in purge
        assert "ZERO FALLBACK: cannot --purge-quant-cache for 'ModelRace'" in purge["error"]
    else:
        assert "ZERO FALLBACK: cannot --drop-original-weights for 'lm'" in drop_error
        assert shard.is_file() and not (comp_dir / ".shards_dropped.json").exists()
        assert "result" in purge
