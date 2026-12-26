"""Card 4011:
1. `neurobrix inspect` on an installed model refuses an incomplete container via `whole_manifest`
   (non-zero exit code, names the missing file, both text and `--json`), while an uninstalled
   `.nbx` archive file keeps its direct read.
2. `tests/conftest.py` passes the caller original home variables from master to `pytest -n`
   workers so `real_home` and `REAL_ENV`/`REAL_HOME`/`REAL_CACHE`/`REAL_STORE` resolve to the
   same directory with and without `-n`.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.cli import main
from neurobrix.cli.commands.info import cmd_inspect
from neurobrix.nbx.completeness import IncompleteContainer


def _write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc) if not isinstance(doc, str) else doc, encoding="utf-8")


def _installed_container(cache_root: Path, name: str = "Some-Image-Model") -> Path:
    c = cache_root / name
    _write(c / "manifest.json", {
        "nbx_container_version": "0.2",
        "model_name": name,
        "family": "image",
        "license": "Apache-2.0",
        "origin": {"repository": f"SomeOrg/{name}"},
        "components": {"transformer": {"type": "neural"}, "vae": {"type": "neural"}},
        "modules": {
            "scheduler": {
                "type": "scheduler",
                "path": "modules/scheduler/",
                "config": "modules/scheduler/scheduler_config.json",
            }
        },
    })
    _write(c / "topology.json", {"flow": {"type": "diffusion"}, "components": {}})
    _write(c / "runtime" / "variables.json", {})
    _write(c / "runtime" / "defaults.json", {})
    _write(c / "modules" / "scheduler" / "scheduler_config.json", {})
    for comp in ("transformer", "vae"):
        _write(c / "components" / comp / "graph.json", {"nodes": []})
        _write(
            c / "components" / comp / "weights_index.json",
            {"format": "nbx-weights-index", "shards": {"shard_000.safetensors": {"size_mb": 1}}},
        )
        _write(c / "components" / comp / "weights" / "shard_000.safetensors", "")
    return c


def _run_cli(argv: list[str]) -> tuple[str, str, int]:
    out, err = io.StringIO(), io.StringIO()
    rc = 0
    old_argv, old_out = sys.argv, sys.stdout
    sys.argv = ["neurobrix"] + argv
    try:
        with contextlib.redirect_stderr(err):
            sys.stdout = out
            try:
                r = main()
                rc = 0 if r is None else int(r)
            except SystemExit as e:
                rc = int(e.code or 0)
    finally:
        sys.argv, sys.stdout = old_argv, old_out
    return out.getvalue(), err.getvalue(), rc


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_inspect_installed_model_missing_graph_exits_nonzero_and_names_file(tmp_path, monkeypatch, as_json):
    cache = tmp_path / "cache"
    model_dir = _installed_container(cache)
    monkeypatch.setenv("NEUROBRIX_CACHE", str(cache))
    argv = ["inspect", "Some-Image-Model"] + (["--json"] if as_json else [])

    # Whole installed model inspects cleanly.
    out_ok, _err_ok, rc_ok = _run_cli(argv)
    assert rc_ok == 0
    if as_json:
        assert json.loads(out_ok)["model"] == "Some-Image-Model"
    else:
        assert "Model: Some-Image-Model" in out_ok

    # Remove components/vae/graph.json -> non-zero exit naming the missing file, no misleading stdout.
    (model_dir / "components" / "vae" / "graph.json").unlink()
    out_bad, err_bad, rc_bad = _run_cli(argv)
    assert rc_bad != 0
    assert "components/vae/graph.json" in err_bad
    assert out_bad == ""

    # Passing the installed directory path directly also refuses via IncompleteContainer.
    with pytest.raises(IncompleteContainer, match="components/vae/graph.json"):
        cmd_inspect(SimpleNamespace(nbx_path=str(model_dir), json=as_json, topology=False, weights=False))


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_inspect_uninstalled_nbx_archive_keeps_its_read(tmp_path, monkeypatch, as_json):
    from neurobrix.nbx import cache as nbx_cache

    monkeypatch.setattr(nbx_cache, "_cache", nbx_cache.NBXCache(tmp_path / "extract_cache"))
    nbx_file = tmp_path / "Standalone" / "model.nbx"
    nbx_file.parent.mkdir(parents=True)
    with zipfile.ZipFile(nbx_file, "w") as zf:
        zf.writestr("manifest.json", json.dumps({
            "model_name": "Standalone",
            "nbx_container_version": "0.2",
            "family": "llm",
            "license": "Apache-2.0",
            "components": {"model": {"type": "neural"}},
        }))
        zf.writestr("topology.json", json.dumps({"flow": {"type": "autoregressive"}}))

    argv = ["inspect", str(nbx_file)] + (["--json"] if as_json else [])
    out, err, rc = _run_cli(argv)
    assert rc == 0, f"uninstalled .nbx inspect failed: {err}"
    if as_json:
        assert json.loads(out)["model"] == "Standalone"
    else:
        assert "Model: Standalone" in out


def test_real_home_probe_child(real_home):
    """Child probe driven by the xdist real_home tests in this file."""
    out_path = os.environ.get("_NBX_REAL_HOME_PROBE_OUT")
    if not out_path:
        pytest.skip("real_home xdist probe runs only in the child processes of this file")
    import tests.conftest as conf

    Path(out_path).write_text(
        json.dumps({
            "real_home": str(real_home),
            "REAL_HOME": str(conf.REAL_HOME),
            "REAL_CACHE": str(conf.REAL_CACHE),
            "REAL_STORE": str(conf.REAL_STORE),
            "REAL_ENV": conf.REAL_ENV,
        }),
        encoding="utf-8",
    )


def _clean_env(home_env: dict[str, str | None], out_file: Path) -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("PYTEST_XDIST_", "NEUROBRIX_", "_NBX_TEST_REAL_ENV"))
    }
    for k, v in home_env.items():
        if v is not None:
            env[k] = v
    env["_NBX_REAL_HOME_PROBE_OUT"] = str(out_file)
    return env


def _run_probe(out_file: Path, *, xdist: bool, home_env: dict[str, str | None]) -> dict:
    repo = Path(__file__).resolve().parents[3]
    env = _clean_env(home_env, out_file)
    cmd = [
        sys.executable, "-m", "pytest", "-q",
        *(["-n", "2"] if xdist else []),
        "tests/unit/cli/test_inspect_completeness_and_real_home_xdist.py",
        "-k", "test_real_home_probe_child",
    ]
    res = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"probe failed (xdist={xdist}):\n{res.stdout}\n{res.stderr}"
    return json.loads(out_file.read_text(encoding="utf-8"))


def _run_worker_handoff_probe(out_file: Path, *, home_env: dict[str, str | None]) -> dict:
    """Import `tests.conftest` in a master process (mutating os.environ to `_SESSION_HOME`),
    then spawn a child `pytest` process with `PYTEST_XDIST_WORKER=gw0` inheriting that mutated
    environment: the exact handoff `pytest -n` performs, runnable with or without xdist installed."""
    repo = Path(__file__).resolve().parents[3]
    env = _clean_env(home_env, out_file)
    master_code = (
        "import os, subprocess, sys; "
        "import tests.conftest; "
        "worker_env = dict(os.environ, PYTEST_XDIST_WORKER=\x27gw0\x27); "
        "raise SystemExit(subprocess.call(["
        "sys.executable, \x27-m\x27, \x27pytest\x27, \x27-q\x27, "
        "\x27tests/unit/cli/test_inspect_completeness_and_real_home_xdist.py\x27, "
        "\x27-k\x27, \x27test_real_home_probe_child\x27], env=worker_env))"
    )
    res = subprocess.run([sys.executable, "-c", master_code], cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"worker handoff probe failed:\n{res.stdout}\n{res.stderr}"
    return json.loads(out_file.read_text(encoding="utf-8"))


def test_real_home_worker_inherits_caller_env_from_master(tmp_path):
    caller_home = tmp_path / "caller_home"
    caller_cache = tmp_path / "caller_cache"
    caller_store = tmp_path / "caller_store"
    for d in (caller_home, caller_cache, caller_store):
        d.mkdir()
    home_env = {
        "NEUROBRIX_HOME": str(caller_home),
        "NEUROBRIX_CACHE": str(caller_cache),
        "NEUROBRIX_STORE": str(caller_store),
    }

    plain = _run_probe(tmp_path / "plain.json", xdist=False, home_env=home_env)
    worker = _run_worker_handoff_probe(tmp_path / "worker.json", home_env=home_env)

    assert plain == worker
    assert worker["real_home"] == str(caller_home)
    assert worker["REAL_HOME"] == str(caller_home)
    assert worker["REAL_CACHE"] == str(caller_cache)
    assert worker["REAL_STORE"] == str(caller_store)
    assert worker["REAL_ENV"]["NEUROBRIX_HOME"] == str(caller_home)
    assert worker["REAL_ENV"]["NEUROBRIX_CACHE"] == str(caller_cache)
    assert worker["REAL_ENV"]["NEUROBRIX_STORE"] == str(caller_store)

    plain_unset = _run_probe(tmp_path / "plain_unset.json", xdist=False, home_env={})
    worker_unset = _run_worker_handoff_probe(tmp_path / "worker_unset.json", home_env={})
    assert plain_unset == worker_unset
    assert "nbx-test-home-" not in worker_unset["real_home"]
    assert worker_unset["REAL_ENV"]["NEUROBRIX_HOME"] is None


def test_real_home_sees_the_same_directory_with_and_without_xdist(tmp_path, pytestconfig):
    if not pytestconfig.pluginmanager.has_plugin("xdist"):
        pytest.skip("pytest-xdist plugin is not active in this environment")
    caller_home = tmp_path / "caller_home"
    caller_cache = tmp_path / "caller_cache"
    caller_store = tmp_path / "caller_store"
    for d in (caller_home, caller_cache, caller_store):
        d.mkdir()
    home_env = {
        "NEUROBRIX_HOME": str(caller_home),
        "NEUROBRIX_CACHE": str(caller_cache),
        "NEUROBRIX_STORE": str(caller_store),
    }

    plain = _run_probe(tmp_path / "plain.json", xdist=False, home_env=home_env)
    parallel = _run_probe(tmp_path / "parallel.json", xdist=True, home_env=home_env)
    assert plain == parallel

    plain_unset = _run_probe(tmp_path / "plain_unset.json", xdist=False, home_env={})
    parallel_unset = _run_probe(tmp_path / "parallel_unset.json", xdist=True, home_env={})
    assert plain_unset == parallel_unset
    assert "nbx-test-home-" not in parallel_unset["real_home"]
