"""D-IMPORT-RESUMABLE-DOWNLOAD: a download that dies keeps its bytes and resumes.

Against a local HTTP server that honours Range, and one that does not; the cut
is injected by a server that closes the stream after K bytes. Seen saying yes
(a resume appends exactly the missing tail, bytes identical) and no (a short
stream never produces the final file; a server that ignores Range is not
appended to). A stalled stream (a read timeout mid-body) is retried by the
brick itself from the partial, a bounded number of times, without real pauses.

Run: PYTHONPATH=src python -m pytest tests/unit/cli/test_import_resumes_a_partial_download.py
"""
import hashlib
import http.server
import socketserver
import threading
import time
from pathlib import Path

import pytest
import requests

from neurobrix.cli.commands.registry import (DOWNLOAD_ATTEMPTS, DOWNLOAD_RETRY_DELAYS_S, IncompleteDownload,
                                             download_resumable, partial_path)

PAYLOAD = bytes(range(256)) * 4096          # 1 MiB, every byte position distinct mod 256


def _server(range_support: bool, cut_after: int | None = None):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            start = 0
            rng = self.headers.get("Range")
            if rng and range_support:
                start = int(rng.split("=")[1].split("-")[0])
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(PAYLOAD)-1}/{len(PAYLOAD)}")
            else:
                self.send_response(200)
            body = PAYLOAD[start:]
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if cut_after is not None:
                self.wfile.write(body[:cut_after]); self.wfile.flush()
                self.connection.close()          # the cut
                return
            self.wfile.write(body)
    srv = socketserver.TCPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/m.nbx"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_a_full_download_lands_under_its_final_name_only(tmp_path):
    srv, url = _server(range_support=True)
    try:
        dest = tmp_path / "m.nbx"
        assert download_resumable(url, dest, get=requests.get, chunk_size=65536) == len(PAYLOAD)
        assert _sha(dest) == hashlib.sha256(PAYLOAD).hexdigest()
        assert not partial_path(dest).exists()
    finally:
        srv.shutdown()


def test_a_cut_keeps_the_partial_and_never_writes_the_final_name(tmp_path, monkeypatch):
    monkeypatch.setattr("neurobrix.cli.commands.registry.DOWNLOAD_ATTEMPTS", 1)
    srv, url = _server(range_support=True, cut_after=300_000)
    try:
        dest = tmp_path / "m.nbx"
        with pytest.raises(IncompleteDownload):
            download_resumable(url, dest, get=requests.get, chunk_size=65536)
        assert not dest.exists(), "a fragment must never carry the container's name"
        part = partial_path(dest)
        assert part.exists() and 0 < part.stat().st_size < len(PAYLOAD)
    finally:
        srv.shutdown()


def test_a_resume_appends_exactly_the_missing_tail(tmp_path):
    dest = tmp_path / "m.nbx"; part = partial_path(dest)
    part.write_bytes(PAYLOAD[:123_457])                       # what an earlier run left
    srv, url = _server(range_support=True)
    try:
        download_resumable(url, dest, get=requests.get, chunk_size=65536)
        assert _sha(dest) == hashlib.sha256(PAYLOAD).hexdigest() and not part.exists()
    finally:
        srv.shutdown()


def test_a_server_without_range_support_is_read_from_zero_not_appended_to(tmp_path):
    dest = tmp_path / "m.nbx"; part = partial_path(dest)
    part.write_bytes(b"\xff" * 1000)                          # a partial the server cannot continue
    srv, url = _server(range_support=False)
    try:
        download_resumable(url, dest, get=requests.get, chunk_size=65536)
        assert _sha(dest) == hashlib.sha256(PAYLOAD).hexdigest(), "appending would have spliced two streams"
    finally:
        srv.shutdown()


def test_a_partial_longer_than_the_announced_size_is_dropped_not_trusted(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    dest = tmp_path / "m.nbx"; part = partial_path(dest)
    part.write_bytes(b"\x00" * (len(PAYLOAD) + 10))
    srv, url = _server(range_support=True)
    try:
        # the server answers 416 or 206 past the end in the wild; ours answers 206 with an
        # empty body, which the brick reads as a resume that delivered nothing - refused.
        try:
            download_resumable(url, dest, get=requests.get, chunk_size=65536)
        except IncompleteDownload:
            pass
        assert not dest.exists() or _sha(dest) == hashlib.sha256(PAYLOAD).hexdigest()
    finally:
        srv.shutdown()


class _Stalled:
    """A response whose body delivers `body`, then stalls the way a CDN read does (ReadTimeout), or ends."""

    def __init__(self, status, headers, body, stall):
        self.status_code, self.headers, self._body, self._stall = status, headers, body, stall

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)

    def iter_content(self, chunk_size):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]
        if self._stall:
            raise requests.exceptions.ReadTimeout("Read timed out.")


def _stalling_get(stall_at, stalls, final_status=None):
    """A `get` that stalls `stalls` times (the first after `stall_at` bytes, the next after none), then serves the
    rest honouring Range - or answers `final_status` instead of the rest."""
    calls = []

    def get(url, stream, timeout, headers):
        start = int(headers["Range"].split("=")[1].rstrip("-")) if "Range" in headers else 0
        calls.append(start)
        if len(calls) > stalls and final_status:
            return _Stalled(final_status, {}, b"", stall=False)
        head = ({"Content-Range": f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}"} if start else
                {"content-length": str(len(PAYLOAD))})
        stall = len(calls) <= stalls
        end = (stall_at if len(calls) == 1 else start) if stall else len(PAYLOAD)
        return _Stalled(206 if start else 200, head, PAYLOAD[start:end], stall)
    return get, calls


@pytest.mark.parametrize("stall_at", [0, 300_000])
def test_a_stalled_stream_resumes_by_itself_from_the_partial(tmp_path, stall_at, monkeypatch):
    get, calls = _stalling_get(stall_at, stalls=1)
    pauses, retries = [], []
    monkeypatch.setattr(time, "sleep", pauses.append)
    dest = tmp_path / "m.nbx"
    assert download_resumable("https://cdn.example/m.nbx", dest, get=get, chunk_size=65536,
                              on_retry=lambda *a: retries.append(a)) == len(PAYLOAD)
    assert _sha(dest) == hashlib.sha256(PAYLOAD).hexdigest() and not partial_path(dest).exists()
    assert calls == [0, stall_at] if stall_at else calls == [0, 0]
    assert pauses == [DOWNLOAD_RETRY_DELAYS_S[0]]
    assert [r[:4] for r in retries] == [(2, DOWNLOAD_ATTEMPTS, stall_at, DOWNLOAD_RETRY_DELAYS_S[0])]


def test_a_stream_that_keeps_stalling_fails_after_the_bounded_attempts_and_keeps_its_partial(tmp_path, monkeypatch):
    get, calls = _stalling_get(300_000, stalls=99)
    pauses = []
    monkeypatch.setattr(time, "sleep", pauses.append)
    dest = tmp_path / "m.nbx"
    with pytest.raises(IncompleteDownload, match="stream broke at 300000 bytes"):
        download_resumable("https://cdn.example/m.nbx", dest, get=get, chunk_size=65536)
    assert len(calls) == DOWNLOAD_ATTEMPTS
    assert pauses == list(DOWNLOAD_RETRY_DELAYS_S)
    assert not dest.exists() and partial_path(dest).stat().st_size == 300_000


@pytest.mark.parametrize("status, retried", [(403, False), (410, False), (503, True)])
def test_a_refusal_on_a_retry_stops_there_and_a_server_failure_is_retried(tmp_path, status, retried, monkeypatch):
    get, calls = _stalling_get(300_000, stalls=1, final_status=status)
    pauses = []
    monkeypatch.setattr(time, "sleep", pauses.append)
    with pytest.raises(requests.HTTPError):
        download_resumable("https://cdn.example/m.nbx", tmp_path / "m.nbx", get=get, chunk_size=65536)
    assert len(calls) == (DOWNLOAD_ATTEMPTS if retried else 2)
    assert partial_path(tmp_path / "m.nbx").stat().st_size == 300_000
