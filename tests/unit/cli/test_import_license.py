"""Licence handling for `neurobrix import` (Engine 0.8.3).

Pins the import contract:
  - model licence metadata is displayed in model info, and import never
    prompts or blocks for licence acceptance (gated, ungated, or free,
    non-TTY or TTY);
  - --accept-license and NBX_ACCEPT_LICENSE=1 are accepted for backwards
    compatibility and ignored with an informational note on stderr,
    without writing a local acceptance file;
  - legacy bare-name acceptance entries in _is_license_accepted still
    migrate to the org/name key;
  - structured registry errors on the download-URL step are relayed
    (LICENSE_LOGIN_REQUIRED gets a dedicated explanation), with the raw
    print kept only for non-JSON bodies.

All network is mocked (requests.get monkeypatched). No GPU, no network.

Run: PYTHONPATH=src python -m pytest tests/unit/cli/test_import_license.py
"""
from __future__ import annotations

import argparse
import io
import json
import sys

import pytest
import requests

import neurobrix.cli.commands.registry as reg


ORG = "acme"
NAME = "gated-7b"
MODEL_REF = f"{ORG}/{NAME}"
REGISTRY = "https://registry.test"
LICENSE_ID = "test-license-1.0"
LICENSE_NAME = "Test License 1.0"

MODEL_INFO = {
    "model": {
        "fileSize": 1234,
        "category": "LLM",
        "description": "A gated test model",
        "license": LICENSE_ID,
        "licenseName": LICENSE_NAME,
        "licenseUrl": f"/licenses/{LICENSE_ID}",
        "gated": True,
    }
}


class _DownloadReached(Exception):
    """Sentinel raised by the mocked download endpoint: cmd_import proceeded
    directly to the download-URL step without prompting or blocking."""


class _FakeResponse:
    def __init__(self, payload=None, status_code=200, json_error=False):
        self._payload = payload
        self.status_code = status_code
        self._json_error = json_error

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error", response=self)

    def json(self):
        if self._json_error:
            raise ValueError("response body is not JSON")
        return self._payload


class _NonTTYStdin(io.StringIO):
    def isatty(self):
        return False


class _TTYStdin(io.StringIO):
    def isatty(self):
        return True


def _install_registry_api(monkeypatch, download_behavior, model_info=None):
    """Mock requests.get: model metadata always answers; the download-URL
    endpoint delegates to download_behavior()."""

    def fake_get(url, *args, **kwargs):
        if url == f"{REGISTRY}/api/models/{ORG}/{NAME}":
            return _FakeResponse(MODEL_INFO if model_info is None else model_info)
        if url == f"{REGISTRY}/api/models/{ORG}/{NAME}/download":
            return download_behavior()
        raise AssertionError(f"unexpected URL fetched: {url}")

    monkeypatch.setattr(requests, "get", fake_get)


def _download_reached():
    raise _DownloadReached()


def _args(accept_license=False):
    return argparse.Namespace(
        model_ref=MODEL_REF,
        registry=REGISTRY,
        force=False,
        no_keep=False,
        accept_license=accept_license,
    )


@pytest.fixture(autouse=True)
def _isolated_state(monkeypatch, tmp_path):
    """Isolate acceptance file + cache/store dirs; clear env overrides."""
    monkeypatch.setattr(reg, "license_acceptances_file", lambda: tmp_path / "license_acceptances.json")
    monkeypatch.setattr(reg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(reg, "STORE_DIR", tmp_path / "store")
    monkeypatch.delenv("NBX_ACCEPT_LICENSE", raising=False)
    monkeypatch.delenv("NEUROBRIX_CLIENT", raising=False)
    monkeypatch.delenv("NEUROBRIX_TOKEN", raising=False)


# -- Direct import without licence prompt or block (Engine 0.8.3) ------


def test_an_ungated_licensed_model_proceeds_without_prompt(monkeypatch, capsys, engine_log):
    info = {"model": dict(MODEL_INFO["model"], gated=False)}
    _install_registry_api(monkeypatch, _download_reached, model_info=info)
    monkeypatch.setattr(sys, "stdin", _NonTTYStdin())
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("import must never prompt"))
    with pytest.raises(_DownloadReached):
        reg.cmd_import(_args())
    captured = capsys.readouterr()
    out = captured.out + engine_log()
    assert f"license: {LICENSE_NAME}" in out
    assert not reg.license_acceptances_file().exists()


def test_a_model_without_a_license_is_free_no_question(monkeypatch, capsys, engine_log):
    info = {"model": {k: v for k, v in MODEL_INFO["model"].items() if k not in ("license", "licenseName", "licenseUrl")}}
    _install_registry_api(monkeypatch, _download_reached, model_info=info)
    monkeypatch.setattr(sys, "stdin", _NonTTYStdin())
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("import must never prompt"))
    with pytest.raises(_DownloadReached):
        reg.cmd_import(_args())
    out = capsys.readouterr().out + engine_log()
    assert "LICENSE NOTICE" not in out and not reg.license_acceptances_file().exists()


def test_gated_model_noninteractive_proceeds_without_flag(monkeypatch, capsys, engine_log):
    _install_registry_api(monkeypatch, _download_reached)
    monkeypatch.setattr(sys, "stdin", _NonTTYStdin())
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("import must never prompt"))

    with pytest.raises(_DownloadReached):
        reg.cmd_import(_args())

    captured = capsys.readouterr()
    out = captured.out + engine_log()
    assert f"license: {LICENSE_NAME}" in out
    assert "Note: --accept-license is ignored" not in captured.err


def test_gated_model_tty_proceeds_without_prompting(monkeypatch, capsys, engine_log):
    _install_registry_api(monkeypatch, _download_reached)
    monkeypatch.setattr(sys, "stdin", _TTYStdin())
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("import must never prompt"))

    with pytest.raises(_DownloadReached):
        reg.cmd_import(_args())

    out = capsys.readouterr().out + engine_log()
    assert f"license: {LICENSE_NAME}" in out


# -- Rule 3: --accept-license / NBX_ACCEPT_LICENSE=1 ignored with note -


def test_accept_license_flag_is_ignored_with_note_on_stderr(monkeypatch, capsys, engine_log):
    _install_registry_api(monkeypatch, _download_reached)
    monkeypatch.setattr(sys, "stdin", _NonTTYStdin())

    with pytest.raises(_DownloadReached):
        reg.cmd_import(_args(accept_license=True))

    captured = capsys.readouterr()
    assert "Note: --accept-license is ignored" in captured.err
    assert f"license: {LICENSE_NAME}" in (captured.out + engine_log())
    assert not reg.license_acceptances_file().exists()


def test_env_var_is_ignored_with_note_on_stderr(monkeypatch, capsys, engine_log):
    _install_registry_api(monkeypatch, _download_reached)
    monkeypatch.setattr(sys, "stdin", _NonTTYStdin())
    monkeypatch.setenv("NBX_ACCEPT_LICENSE", "1")

    with pytest.raises(_DownloadReached):
        reg.cmd_import(_args())

    captured = capsys.readouterr()
    assert "Note: --accept-license is ignored" in captured.err
    assert not reg.license_acceptances_file().exists()


# -- Legacy bare-name cache helper migration ---------------------------


def test_is_license_accepted_migrates_bare_key_directly():
    reg.license_acceptances_file().parent.mkdir(parents=True, exist_ok=True)
    reg.license_acceptances_file().write_text(json.dumps(
        {NAME: {"license": LICENSE_ID, "accepted_at": "2026-01-01T00:00:00+00:00"}}
    ))

    assert reg._is_license_accepted(ORG, NAME) is True
    data = json.loads(reg.license_acceptances_file().read_text())
    assert MODEL_REF in data and NAME not in data
    # Idempotent on the migrated file.
    assert reg._is_license_accepted(ORG, NAME) is True
    # A different org does not inherit the migrated acceptance.
    assert reg._is_license_accepted("other-org", "other-model") is False


# -- Server error relay on the download-URL step -----------------------


def test_license_login_required_error_is_relayed(monkeypatch, capsys, engine_log):
    server_msg = "Log in and accept the license on the hub."
    _install_registry_api(monkeypatch, lambda: _FakeResponse(
        {"code": "LICENSE_LOGIN_REQUIRED", "message": server_msg},
        status_code=401,
    ))

    with pytest.raises(SystemExit) as exc:
        reg.cmd_import(_args())
    assert exc.value.code == 1

    out = capsys.readouterr().out + engine_log()
    assert server_msg in out
    assert "logged-in license acceptance" in out


def test_other_structured_error_relayed_with_status(monkeypatch, capsys, engine_log):
    _install_registry_api(monkeypatch, lambda: _FakeResponse(
        {"error": "download quota exceeded"},
        status_code=429,
    ))

    with pytest.raises(SystemExit) as exc:
        reg.cmd_import(_args())
    assert exc.value.code == 1

    out = capsys.readouterr().out + engine_log()
    assert "download quota exceeded" in out
    assert "429" in out


def test_a_5xx_with_a_body_that_is_not_json_says_the_hub_did_not_answer(monkeypatch, capsys, engine_log):
    _install_registry_api(monkeypatch, lambda: _FakeResponse(
        status_code=500, json_error=True,
    ))

    with pytest.raises(SystemExit) as exc:
        reg.cmd_import(_args())
    assert exc.value.code == 1

    out = capsys.readouterr().out + engine_log()
    assert "did not answer" in out


# -- CLI parser wiring -------------------------------------------------


def test_parser_exposes_accept_license_flag():
    from neurobrix.cli import create_parser

    args = create_parser().parse_args(["import", MODEL_REF, "--accept-license"])
    assert args.accept_license is True

    args = create_parser().parse_args(["import", MODEL_REF])
    assert args.accept_license is False
