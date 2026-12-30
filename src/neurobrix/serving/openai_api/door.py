"""The HTTP door: an OpenAI-compatible server on the SAME daemon as the Unix socket.

`ThreadingHTTPServer` (stdlib): one thread per connection, which only parses, submits the work to the daemon's one
inference worker, waits and writes the answer back - the dispatcher's shape (serving/server.py). The engine call
blocks, so an asyncio loop would only add a hop to an executor.

Where it listens: `serving.http_host` / `serving.http_port` (config/system.yml) unless `serve --http-host` /
`--http-port` say otherwise. A non-loopback address without an API key is refused at start; with a key, every
request carries `Authorization: Bearer <key>` (compared in constant time). A port already taken is refused naming the
process that holds it.

Streaming is Server-Sent Events: one `data: <json>` line per chunk, then `data: [DONE]`; the response is
close-delimited (no length), as OpenAI's own.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from email.parser import BytesParser
from email.policy import HTTP as _HTTP_POLICY
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

from neurobrix.serving.openai_api import errors, routes

_log = logging.getLogger(__name__)

_HTTP_SETTINGS = {"http_host": (str,), "http_port": (int,), "http_max_queued": (int,), "http_max_body_mb": (int,)}


def http_settings() -> Dict[str, Any]:
    """The door's settings, from `serving:` in config/system.yml; a missing or invalid one is refused by name."""
    import yaml
    from neurobrix.core.workspace import SYSTEM_YML
    cfg = (yaml.safe_load(SYSTEM_YML.read_text(encoding="utf-8")) or {}).get("serving") or {}
    out = {}
    for key, types in _HTTP_SETTINGS.items():
        v = cfg.get(key)
        bad = isinstance(v, bool) or not isinstance(v, types) or (isinstance(v, int) and v <= 0) or v == ""
        if bad:
            raise RuntimeError(f"ZERO FALLBACK: the HTTP door needs `serving.{key}` in {SYSTEM_YML}, got {v!r}.")
        out[key] = v
    return out


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def read_api_key(path: Optional[str]) -> Optional[str]:
    """The API key, from a file (never from the command line, where `ps` shows it). An empty file is refused."""
    if path is None:
        return None
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise RuntimeError(f"ZERO FALLBACK: the API key file {path} is empty.")
    return text


def port_owner(port: int) -> str:
    """Who holds a TCP port, read from the system: `lsof` where it exists, else Linux's /proc. Said, never guessed."""
    lsof = shutil.which("lsof")
    if lsof:
        try:
            out = subprocess.run([lsof, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpc"], capture_output=True,
                                 text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError) as e:
            return f"its owner could not be read ({e})"
        pid = cmd = None
        for line in out.splitlines():
            if line.startswith("p"):
                pid = line[1:]
            elif line.startswith("c"):
                cmd = line[1:]
        if pid:
            return f"held by {cmd or '?'} (PID {pid})"
    if sys.platform.startswith("linux"):
        inodes = set()
        for table in ("/proc/net/tcp", "/proc/net/tcp6"):
            try:
                rows = Path(table).read_text(encoding="utf-8").splitlines()[1:]
            except OSError:
                continue
            for row in rows:
                cols = row.split()
                if len(cols) > 9 and cols[3] == "0A" and int(cols[1].rsplit(":", 1)[1], 16) == port:
                    inodes.add(cols[9])
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                for fd in (proc / "fd").iterdir():
                    link = os.readlink(fd)
                    if link.startswith("socket:[") and link[8:-1] in inodes:
                        comm = (proc / "comm").read_text(encoding="utf-8", errors="replace").strip()
                        return f"held by {comm} (PID {proc.name})"
            except OSError:
                continue
        if inodes:
            return "held by a process this user cannot see"
    return "its owner could not be read (no lsof, no /proc)"


class _SSE:
    """The event stream of one response, written by the connection thread. Its 200 and headers go out with its FIRST
    event (`started`): a request that fails before it answers with its own status, never an error inside a 200 - the
    served Qwen3-Coder's out-of-memory reached an agent as "refused (200)" (2026-11-12)."""

    def __init__(self, handler: "_Handler") -> None:
        self._h = handler
        self.gone = False
        self.started = False

    def _open(self) -> None:
        if self.started:
            return
        self.started = True
        h = self._h
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Cache-Control", "no-cache")
        h.send_header("Connection", "close")
        h.send_note()
        h.end_headers()
        h.wfile.flush()

    def send(self, obj: Any) -> None:
        if self.gone:
            return
        data = b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n"
        try:
            self._open()
            self._h.wfile.write(data)
            self._h.wfile.flush()
        except OSError as e:
            self._vanished(e)

    def guard(self, fn, *args) -> None:
        """Run a per-token delivery; a client gone stops the operation at the next token (an orphan)."""
        if self.gone:
            return
        try:
            fn(*args)
        except OSError as e:
            self._vanished(e)

    def fail(self, error: Dict[str, Any]) -> None:
        """The end of an answer already begun that an error stops."""
        self.send(error)
        self.done()

    def _vanished(self, why) -> None:
        self.gone = True
        op_id = self._h.op_id
        if op_id is not None:
            self._h.door.daemon._ops.request_stop(op_id, "orphan")
            _log.debug(f"[HTTP] Client of {op_id} vanished ({why}) - stopping it at the next token")

    def done(self) -> None:
        if not self.gone:
            try:
                self._open()
                self._h.wfile.write(b"data: [DONE]\n\n")
                self._h.wfile.flush()
            except OSError as e:
                self._vanished(e)
        self._h.close_connection = True


class _SoundAnswer(_SSE):
    """The bytes of one sound sent as they are made, its 200 and headers with the first: in chunks to a client of HTTP/1.1,
    whose end is told by the last; one cut short by an error has none, and its connection closes."""

    def _open(self) -> None:
        if self.started:
            return
        self.started, h = True, self._h
        h.send_response(200)
        h.send_header("Content-Type", "audio/wav")
        h.send_header("Connection", "close")
        if self._chunked:
            h.send_header("Transfer-Encoding", "chunked")
        if h.op_id is not None:
            h.send_header("X-NeuroBrix-Op-Id", h.op_id)
        h.send_note()
        h.end_headers()

    @property
    def _chunked(self) -> bool:
        return self._h.request_version != "HTTP/1.0"

    def send(self, data: bytes) -> None:
        self.guard(self._write, data)

    def _write(self, data: bytes) -> None:
        self._open()
        self._h.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if self._chunked else data)
        self._h.wfile.flush()

    def done(self) -> None:
        if self._chunked:
            self.guard(self._h.wfile.write, b"0\r\n\r\n")
        self._h.close_connection = True

    def fail(self, error: Dict[str, Any]) -> None:
        _log.error(f"[HTTP] the sound of {self._h.op_id} is cut short: {error}")
        self._h.close_connection = True


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "NeuroBrix"
    door: "HttpDoor" = None   # set on the subclass the door builds

    def _log_request(self, fmt, *args) -> None:   # the daemon's log, not stderr lines per request
        _log.debug("[HTTP] " + fmt % args)

    # http.server calls these by name: `log_message` for each request line, `do_<VERB>` for each request.
    log_message = _log_request

    # -- plumbing ----------------------------------------------------------------
    def requested_op_id(self) -> Optional[str]:
        return self.headers.get("X-NeuroBrix-Op-Id") or None

    def send_note(self) -> None:
        """The request's informational note (a max_tokens trimmed to the context end: routes.chat_completions) as the
        header X-NeuroBrix-Note of its 200, JSON, stream or bytes alike; logged once. A response the model served
        (`_require_slow_consent` passed) under a slow plan also says so: the plan's label as the header
        X-NeuroBrix-Slow-Plan (`core.slow_consent.SLOW_PLAN_HEADER`), read when the response goes out - the plan a
        re-plan gave mid-request included. An HTTP header is latin-1: both are sent in ASCII."""
        if self.note:
            _log.info(f"[HTTP] {self.note}")
            self.send_header("X-NeuroBrix-Note", self.note.encode("ascii", "replace").decode("ascii"))
        slow = self.door.daemon.slow_plan_label() if self.served_by_plan else None
        if slow:
            from neurobrix.core.slow_consent import SLOW_PLAN_HEADER
            self.send_header(SLOW_PLAN_HEADER, slow.encode("ascii", "replace").decode("ascii"))

    def _send_json(self, status: int, obj: Any) -> None:
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if self.op_id is not None:
            self.send_header("X-NeuroBrix-Op-Id", self.op_id)
        if status == 200:
            self.send_note()
        self.end_headers()
        self.wfile.write(payload)

    def _send_bytes(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if self.op_id is not None:
            self.send_header("X-NeuroBrix-Op-Id", self.op_id)
        if status == 200:
            self.send_note()
        self.end_headers()
        self.wfile.write(data)

    def start_sse(self) -> _SSE:
        """This response's event stream; its 200 goes out with its first event (`_SSE`)."""
        self._sse = _SSE(self)
        return self._sse

    def start_sound(self) -> _SoundAnswer:
        """This response's sound, sent as it is made; its 200 goes out with its first bytes (`_SoundAnswer`)."""
        self._sse = _SoundAnswer(self)
        return self._sse

    def _authorized(self) -> bool:
        key = self.door.api_key
        if key is None:
            return True
        got = self.headers.get("Authorization") or ""
        scheme, _, token = got.partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(), key.encode())

    def _body(self) -> bytes:
        length = self.headers.get("Content-Length")
        if length is None:
            raise errors.ApiError(411, "a request body needs Content-Length", "invalid_request_error")
        n = int(length)
        bound = self.door.settings["http_max_body_mb"] * 1024 * 1024
        if n > bound:
            raise errors.ApiError(413, f"the body is {n} bytes; serving.http_max_body_mb allows {bound}",
                                  "invalid_request_error")
        return self.rfile.read(n)

    def _json(self) -> Dict[str, Any]:
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip()
        raw = self._body()
        if ctype != "application/json":
            raise errors.ApiError(400, f"the body must be application/json, got {ctype or 'no Content-Type'}")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise errors.ApiError(400, f"the body is not JSON: {e}")
        if not isinstance(body, dict):
            raise errors.ApiError(400, "the body must be a JSON object")
        return body

    def _form(self) -> Dict[str, Any]:
        ctype = self.headers.get("Content-Type") or ""
        if not ctype.startswith("multipart/form-data"):
            raise errors.ApiError(400, f"the body must be multipart/form-data, got {ctype or 'no Content-Type'}")
        raw = self._body()
        msg = BytesParser(policy=_HTTP_POLICY).parsebytes(
            b"Content-Type: " + ctype.encode("latin-1") + b"\r\n\r\n" + raw)
        if not msg.is_multipart():
            raise errors.ApiError(400, "the multipart body has no parts")
        form: Dict[str, Any] = {}
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            payload = part.get_payload(decode=True) or b""
            filename = part.get_filename()
            value: Any = (filename, payload) if filename is not None else payload.decode("utf-8")
            if name in form:
                prev = form[name]
                form[name] = [*prev, value] if isinstance(prev, list) else [prev, value]
            else:
                form[name] = value
        return form

    def _require_slow_consent(self, body: Optional[Dict[str, Any]] = None,
                              form: Optional[Dict[str, Any]] = None) -> None:
        from neurobrix.core.slow_consent import (
            SLOW_CONSENT_HEADER,
            extract_body_slow_consent,
            header_grants_slow_consent,
        )
        body_ok = False
        if body is not None:
            try:
                body_ok = extract_body_slow_consent(body)
            except ValueError as exc:
                raise errors.ApiError(400, str(exc), param="accept_slow") from exc
        elif form is not None and "accept_slow" in form:
            body_ok = header_grants_slow_consent(str(form.pop("accept_slow")))
        header_ok = header_grants_slow_consent(self.headers.get(SLOW_CONSENT_HEADER))
        # the request's consent counts for its own work (`routes._run` carries it on its operation: a plan a re-plan
        # after a device out-of-memory gives this request runs, `Replan.consented`), never for the request after it
        self.accept_slow = header_ok or body_ok
        self.served_by_plan = True              # its 200 says the slow plan that served it (`send_note`)
        pending = self.door.daemon.slow_plan_consent_pending()
        if pending is None:
            return
        if self.accept_slow:
            # the loaded plan's pending question, answered: the grant covers THAT plan (`pending`, the one this check
            # read) while it stays loaded - a re-plan, a reload or an unload clears it (`InferenceEngine._plan_loaded`),
            # and a new descent asks again. A re-plan adopted since this check is such a descent: nothing is granted,
            # and this request runs on its own consent alone, as any request's descent does
            self.door.daemon.grant_slow_consent(pending)
            return
        raise errors.SlowConsentApiError(self.door.daemon.served_name(), pending)

    def _dispatch_post(self, door: "HttpDoor", path: str) -> Any:
        if path in ("/v1/audio/transcriptions", "/v1/audio/translations"):
            form = self._form()
            self._require_slow_consent(form=form)
            out = (routes.audio_transcriptions(door, self, form, default_task="translate", endpoint="/v1/audio/translations") if path == "/v1/audio/translations" else routes.audio_transcriptions(door, self, form))
            if isinstance(out, str):
                self._send_bytes(200, out.encode("utf-8"), "text/plain; charset=utf-8")
                return None
            return out
        json_routes = {
            "/v1/chat/completions": routes.chat_completions,
            "/v1/completions": routes.completions,
            "/v1/images/generations": routes.images_generations,
            "/v1/embeddings": routes.embeddings,
        }
        if path in json_routes:
            body = self._json()
            self._require_slow_consent(body=body)
            return json_routes[path](door, self, body)
        if path == "/v1/audio/speech":
            body = self._json()
            self._require_slow_consent(body=body)
            out = routes.audio_speech(door, self, body)
            if isinstance(out, bytes):
                self._send_bytes(200, out, "audio/wav")
                return None
            return out
        if path == "/v1/plan":
            return routes.plan(door, self, self._json(), from_query=False)
        if path == "/v1/videos/generations":
            body = self._json()
            self._require_slow_consent(body=body)
            out = routes.videos_generations(door, self, body)
            if isinstance(out, (bytes, bytearray)):
                self._send_bytes(200, bytes(out), "video/mp4")
                return None
            return out
        if path.startswith("/v1/videos/"):
            body = self._json()
            self._require_slow_consent(body=body)
        raise errors.ApiError(404, f"no route POST {path}", "invalid_request_error", None, "unknown_route")

    # -- verbs --------------------------------------------------------------------
    def _serve(self) -> None:
        verb = self.command                     # the request's method, as http.server parsed it
        self.op_id = None
        self.accept_slow = False                # the request's own consent to a slow plan (_require_slow_consent)
        self.note = None                        # the request's informational note, sent as a header (send_note)
        self.served_by_plan = False             # a model route: its 200 carries the slow-plan label (send_note)
        self._sse = None
        door = self.door
        door.activity(+1)
        try:
            if not self._authorized():
                raise errors.ApiError(401, "Missing or wrong API key: send `Authorization: Bearer <key>`.", code="invalid_api_key")
            path = self.path.split("?", 1)[0].rstrip("/")
            if verb == "GET" and path == "/health":
                return self._send_json(200, {"status": "ok", "model": door.daemon.served_name()})
            if verb == "GET" and path == "/v1/duplex/ws":
                from neurobrix.serving.openai_api.duplex_ws import handle_duplex_ws
                handle_duplex_ws(door, self)
                return None
            if verb == "GET" and path == "/v1/models":
                return self._send_json(200, routes.models(door))
            if verb == "GET" and path == "/v1/capabilities":
                return self._send_json(200, routes.capabilities(door))
            if verb == "GET" and path == "/v1/audio/voices":
                return self._send_json(200, routes.audio_voices(door))
            if verb == "GET" and path == "/v1/plan":
                from urllib.parse import parse_qs, urlparse
                qs = {k: v[-1] for k, v in parse_qs(urlparse(self.path).query).items() if v}
                return self._send_json(200, routes.plan(door, self, qs, from_query=True))
            if verb == "GET" and path.startswith("/v1/models/"):
                asked = path[len("/v1/models/"):]
                if asked != door.daemon.served_name():
                    raise errors.model_not_found(asked, door.daemon.served_name())
                return self._send_json(200, routes.model_record(door))
            if verb == "POST":
                out = self._dispatch_post(door, path)
            else:
                raise errors.ApiError(404, f"no route {verb} {path}", "invalid_request_error", None,
                                      "unknown_route")
            if out is not None:
                self._send_json(200, out)
        except errors.ApiError as e:
            if self._sse is not None and self._sse.started:
                self._sse.fail(e.body())
            else:
                self._send_json(e.status, e.body())
        except OSError as e:
            _log.debug(f"[HTTP] connection lost: {e}")
            self.close_connection = True
        except Exception as e:   # an engine refusal or a defect: said, never a dropped connection
            _log.exception("[HTTP] request failed")
            err = errors.ApiError(500, f"{type(e).__name__}: {e}", "server_error", code="engine_error")
            if self._sse is not None and self._sse.started:
                self._sse.fail(err.body())
            else:
                try:
                    self._send_json(err.status, err.body())
                except OSError:
                    self.close_connection = True
        finally:
            door.activity(-1)

    do_GET = do_POST = _serve


class HttpDoor:
    """The door of one daemon: bound at `open()`, served on its own accept thread, closed with the daemon."""

    def __init__(self, daemon, host: Optional[str] = None, port: Optional[int] = None,
                 api_key: Optional[str] = None, settings: Optional[Dict[str, Any]] = None) -> None:
        self.daemon = daemon
        self.settings = settings if settings is not None else http_settings()
        self.host = host if host is not None else self.settings["http_host"]
        self.port = int(port) if port is not None else self.settings["http_port"]
        self.api_key = api_key
        if not is_loopback(self.host) and api_key is None:
            raise RuntimeError(
                f"ZERO FALLBACK: the HTTP door on {self.host} (not a loopback address) needs an API key "
                f"(serve --api-key-file <file>): without one, anyone on the network drives the model.")
        from neurobrix.serving.protocol import DAEMON_DIR
        self.spool_root = Path(DAEMON_DIR) / "spool" / str(os.getpid())
        self.started = int(time.time())
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._active = 0
        self._last = time.monotonic()
        self._lock = threading.Lock()
        self.duplex_lock = threading.Lock()

    # -- what the routes ask ------------------------------------------------------
    def watch(self, handler: _Handler, op) -> None:
        """Notice a client that vanished while its non-streamed request runs: the daemon's own connection watch."""
        t = threading.Thread(target=self.daemon._watch_client, args=(handler.connection, op),
                             name=f"nbx-http-watch-{op.op_id}", daemon=True)
        t.start()

    def activity(self, delta: int) -> None:
        with self._lock:
            self._active += delta
            self._last = time.monotonic()

    def idle_for(self) -> float:
        """Seconds since the last request began or ended; 0 while one is open."""
        with self._lock:
            return 0.0 if self._active else time.monotonic() - self._last

    # -- life ---------------------------------------------------------------------
    def open(self) -> Dict[str, Any]:
        handler = type("NbxHandler", (_Handler,), {"door": self})
        try:
            server = ThreadingHTTPServer((self.host, self.port), handler, bind_and_activate=False)
            server.daemon_threads = True
            server.server_bind()
            server.server_activate()
        except OSError as e:
            raise RuntimeError(f"the HTTP door cannot listen on {self.host}:{self.port}: {e.strerror or e}; "
                               f"port {self.port} {port_owner(self.port)}. Choose another with --http-port.") from e
        self._server = server
        self.port = server.server_address[1]
        self.spool_root.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=server.serve_forever, name="nbx-http", daemon=True)
        self._thread.start()
        return self.endpoint()

    def endpoint(self) -> Dict[str, Any]:
        return {"host": self.host, "port": self.port, "base_url": f"http://{self.host}:{self.port}/v1",
                "auth": self.api_key is not None}

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        shutil.rmtree(self.spool_root, ignore_errors=True)
