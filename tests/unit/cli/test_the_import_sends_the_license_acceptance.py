"""`neurobrix import` headers on `GET /api/models/<org>/<name>/download` (Engine 0.8.3):
- No `X-License-Accepted` header is sent (model licence acceptance is no longer required).
- By default, `X-NeuroBrix-Client: neurobrix-cli/<ver>` is sent with no `Authorization`.
- When `NEUROBRIX_CLIENT` and `NEUROBRIX_TOKEN` are set (e.g. by Studio), they are forwarded
  as `X-NeuroBrix-Client` and `Authorization: Bearer <token>`."""
from __future__ import annotations

import types

import pytest

from neurobrix.cli.commands import registry as R


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._p


class _Stop(Exception):
    pass


def _import(monkeypatch, tmp_path, license_id, *, env_client=None, env_token=None):
    import requests
    seen = {}

    def get(url, timeout=None, headers=None, **kw):
        if url.endswith("/download"):
            seen["headers"] = dict(headers or {})
            raise _Stop()
        return _Resp({"model": {"license": license_id, "fileSize": 0}})

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(R, "CACHE_DIR", tmp_path / "cache")
    if env_client is None:
        monkeypatch.delenv("NEUROBRIX_CLIENT", raising=False)
    else:
        monkeypatch.setenv("NEUROBRIX_CLIENT", env_client)
    if env_token is None:
        monkeypatch.delenv("NEUROBRIX_TOKEN", raising=False)
    else:
        monkeypatch.setenv("NEUROBRIX_TOKEN", env_token)
    args = types.SimpleNamespace(registry="http://hub.invalid", model_ref="org/model", force=False, json=False,
                                 accept_license=False, no_keep=False)
    with pytest.raises(_Stop):
        R._import_body(args)
    return seen["headers"]


@pytest.mark.parametrize("license_id", ["apache-2.0", "llama3.1", None])
def test_download_never_sends_license_accepted_header(monkeypatch, tmp_path, license_id):
    headers = _import(monkeypatch, tmp_path, license_id)
    assert "X-License-Accepted" not in headers


@pytest.mark.parametrize("license_id", ["apache-2.0", None])
def test_the_download_names_the_engine_client_and_its_version(monkeypatch, tmp_path, license_id):
    """Without env overrides, the CLI identifies itself as neurobrix-cli/<ver> with no Authorization."""
    from neurobrix import __version__
    headers = _import(monkeypatch, tmp_path, license_id)
    assert headers.get("X-NeuroBrix-Client") == f"neurobrix-cli/{__version__}"
    assert "Authorization" not in headers


def test_download_forwards_studio_client_and_token_from_env(monkeypatch, tmp_path):
    headers = _import(
        monkeypatch, tmp_path, "apache-2.0",
        env_client="neurobrix-studio/0.1.6",
        env_token="nbx_test_token_abc",
    )
    assert headers.get("X-NeuroBrix-Client") == "neurobrix-studio/0.1.6"
    assert headers.get("Authorization") == "Bearer nbx_test_token_abc"
