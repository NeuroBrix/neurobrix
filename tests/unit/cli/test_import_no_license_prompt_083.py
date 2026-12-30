"""Engine 0.8.3 (card #4245): `neurobrix import` without licence acceptance prompt,
Rule 3 informational note for `--accept-license`, and `NEUROBRIX_CLIENT` /
`NEUROBRIX_TOKEN` forwarding for Studio vs CLI Hub statistics.

All network is mocked (`requests.get`). No GPU, no real network.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
import requests

import neurobrix.cli.commands.registry as reg


ORG = "vendor"
NAME = "model-7b"
REGISTRY = "https://hub.invalid"


class _FakeResp:
    def __init__(self, payload=None, status=200, body=b"", headers=None):
        self._payload = payload
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]


def _make_archive(tmp_path: Path) -> bytes:
    p = tmp_path / "src.nbx"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"model_name": NAME, "name": NAME, "family": "llm"}))
        zf.writestr("components/x/graph.json", "{}")
        zf.writestr("topology.json", json.dumps({"flow": {"type": "autoregressive_generation"}}))
    return p.read_bytes()


def _wire_hub(monkeypatch, tmp_path, *, license_id, license_name, gated):
    body = _make_archive(tmp_path)
    sha = hashlib.sha256(body).hexdigest()
    captured_download_headers = []

    def fake_get(url, timeout=None, headers=None, **kw):
        if url.endswith(f"/api/models/{ORG}/{NAME}"):
            return _FakeResp({
                "model": {
                    "fileSize": len(body),
                    "category": "LLM",
                    "license": license_id,
                    "licenseName": license_name,
                    "gated": gated,
                    "sha256": sha,
                }
            })
        if url.endswith("/download"):
            captured_download_headers.append(dict(headers or {}))
            return _FakeResp({"url": f"{REGISTRY}/blob", "fileName": f"{NAME}.nbx", "sha256": sha})
        if url.endswith("/blob"):
            return _FakeResp(body=body, headers={"content-length": str(len(body))})
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(reg, "license_acceptances_file", lambda: tmp_path / "acc.json")
    monkeypatch.setattr(reg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(reg, "STORE_DIR", tmp_path / "store")
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    import neurobrix.core.paths as paths
    monkeypatch.setattr(paths, "CONFIG_FILE", tmp_path / "paths.json")
    monkeypatch.delenv("NBX_ACCEPT_LICENSE", raising=False)
    monkeypatch.delenv("NEUROBRIX_CLIENT", raising=False)
    monkeypatch.delenv("NEUROBRIX_TOKEN", raising=False)
    return captured_download_headers


def _args(**overrides):
    base = dict(
        model_ref=f"{ORG}/{NAME}",
        registry=REGISTRY,
        force=False,
        keep=False,
        no_keep=False,
        accept_license=False,
        json=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


@pytest.mark.parametrize(
    "license_id,license_name,gated",
    [
        ("apache-2.0", "Apache 2.0", False),
        ("llama3.1", "Llama 3.1 Community License", True),
        ("flux-1-dev-non-commercial", "FLUX.1 [dev] Non-Commercial License", True),
    ],
)
@pytest.mark.parametrize("as_json", [False, True])
def test_import_downloads_directly_without_accept_license_or_tty(
    tmp_path, monkeypatch, capsys, engine_log, license_id, license_name, gated, as_json
):
    """Any model (permissive or non-permissive/gated) downloads directly without --accept-license
    and without a TTY, while still reporting its licence in model info."""
    _wire_hub(monkeypatch, tmp_path, license_id=license_id, license_name=license_name, gated=gated)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("import must never prompt for licence"))

    reg.cmd_import(_args(accept_license=False, json=as_json))
    out, err = capsys.readouterr()

    assert (tmp_path / "cache" / NAME / "manifest.json").exists()
    assert not (tmp_path / "acc.json").exists()
    assert f"license: {license_name}" in engine_log()
    assert "Note: --accept-license is ignored" not in err

    if as_json:
        events = [json.loads(line) for line in out.splitlines() if line.strip()]
        assert events[0]["event"] == "info"
        assert events[0]["license"] == license_id
        assert events[0]["license_name"] == license_name
        assert events[-1]["event"] == "done"
        assert all(e["event"] != "license" for e in events)


def test_accept_license_flag_succeeds_and_notes_on_stderr_outside_json_stdout(
    tmp_path, monkeypatch, capsys
):
    """Rule 3: --accept-license is accepted, ignored, and emits an informational note on stderr
    without polluting the NDJSON stdout stream."""
    _wire_hub(monkeypatch, tmp_path, license_id="llama3.1", license_name="Llama 3.1", gated=True)

    reg.cmd_import(_args(accept_license=True, json=True))
    out, err = capsys.readouterr()

    events = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert events[0]["event"] == "info" and events[-1]["event"] == "done"
    assert "Note: --accept-license is ignored" in err
    assert "Note: --accept-license is ignored" not in out


def test_download_headers_default_cli_no_auth(tmp_path, monkeypatch):
    """Without env overrides, /download sends X-NeuroBrix-Client: neurobrix-cli/<ver> and no Authorization."""
    from neurobrix import __version__
    seen = _wire_hub(monkeypatch, tmp_path, license_id="apache-2.0", license_name="Apache 2.0", gated=False)

    reg.cmd_import(_args())

    assert len(seen) == 1
    assert seen[0]["X-NeuroBrix-Client"] == f"neurobrix-cli/{__version__}"
    assert "Authorization" not in seen[0]
    assert "X-License-Accepted" not in seen[0]


def test_download_headers_forward_studio_client_and_token_without_logging_secret(
    tmp_path, monkeypatch, capsys, engine_log
):
    """When invoked by Studio with NEUROBRIX_CLIENT and NEUROBRIX_TOKEN, both headers are forwarded
    and the token is never written to stdout, stderr, or logs (RL 16)."""
    seen = _wire_hub(monkeypatch, tmp_path, license_id="llama3.1", license_name="Llama 3.1", gated=True)
    secret_token = "nbx_secret_studio_token_987654321"
    monkeypatch.setenv("NEUROBRIX_CLIENT", "  neurobrix-studio/0.1.6  ")
    monkeypatch.setenv("NEUROBRIX_TOKEN", f"  {secret_token}  ")

    reg.cmd_import(_args(json=True))
    out, err = capsys.readouterr()
    logs = engine_log()

    assert len(seen) == 1
    assert seen[0]["X-NeuroBrix-Client"] == "neurobrix-studio/0.1.6"
    assert seen[0]["Authorization"] == f"Bearer {secret_token}"
    assert secret_token not in out
    assert secret_token not in err
    assert secret_token not in logs


def test_download_headers_blank_env_vars_fall_back_to_cli_and_no_auth(tmp_path, monkeypatch):
    """Whitespace-only NEUROBRIX_CLIENT / NEUROBRIX_TOKEN fall back cleanly."""
    from neurobrix import __version__
    seen = _wire_hub(monkeypatch, tmp_path, license_id="mit", license_name="MIT", gated=False)
    monkeypatch.setenv("NEUROBRIX_CLIENT", "   ")
    monkeypatch.setenv("NEUROBRIX_TOKEN", "   ")

    reg.cmd_import(_args())

    assert len(seen) == 1
    assert seen[0]["X-NeuroBrix-Client"] == f"neurobrix-cli/{__version__}"
    assert "Authorization" not in seen[0]
