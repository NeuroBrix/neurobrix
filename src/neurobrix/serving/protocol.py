"""
NeuroBrix Serving Protocol — Length-prefixed JSON-RPC over IPC.

Wire format: [4 bytes: uint32 big-endian message length][JSON payload]

IPC transport:
  - Unix/macOS: AF_UNIX domain socket (zero network overhead)
  - Windows: AF_INET TCP on localhost — a fixed port for the default instance,
    a port the OS hands out (recorded in `<stem>.port`) for an instance named
    by NBX_SOCKET_PATH, so instances never collide (Studio request 8)

ZERO HARDCODE: No HTTP, no REST, no gRPC.
Same-machine IPC only — minimal overhead for GPU-bound workloads.
"""

import hashlib
import os
import stat
import sys
import json
import struct
import socket
from typing import Any, Dict, List, Mapping, Optional
from pathlib import Path

# Platform detection
IS_WINDOWS = sys.platform == "win32"

# Daemon file locations
from neurobrix.core.paths import engine_home as _engine_home
DAEMON_DIR = _engine_home()

#: The fixed loopback port of the DEFAULT Windows instance (no `NBX_SOCKET_PATH`):
#: the historical transport, kept byte-for-byte for the instance that never
#: named itself.
DEFAULT_WINDOWS_PORT = 19384


def af_unix_max_bytes(platform: str) -> int:
    """Maximum usable UTF-8 byte length for an AF_UNIX socket path on `platform`
    (sizeof(sockaddr_un.sun_path) - 1 for the trailing NUL byte: 107 on Linux,
    103 on macOS and BSD)."""
    return 107 if platform.startswith("linux") else 103


def _darwin_user_temp_dir(platform: str) -> Optional[str]:
    """Per-user macOS temp directory from confstr(CS_DARWIN_USER_TEMP_DIR), or None."""
    if platform != "darwin" or sys.platform != "darwin" or not hasattr(os, "confstr"):
        return None
    try:
        return os.confstr("CS_DARWIN_USER_TEMP_DIR") or None
    except (ValueError, OSError):
        return None


def _usable_runtime_base(raw: Optional[str], uid: int, *, require_owner: bool) -> Optional[Path]:
    """Return Path(raw) when it is an existing writable absolute directory
    (and owned by `uid` when `require_owner` is set), else None."""
    if not raw:
        return None
    base = Path(raw)
    if not base.is_absolute():
        return None
    try:
        st = os.stat(base)
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode):
        return None
    if require_owner and st.st_uid != uid:
        return None
    if not os.access(base, os.W_OK | os.X_OK):
        return None
    return base


def _runtime_base_candidates(
    platform: str,
    env: Mapping[str, str],
    uid: int,
    darwin_user_temp_dir: Optional[str] = None,
) -> List[Path]:
    """Ordered runtime base directories for relocated Unix sockets, ending with /tmp."""
    candidates: List[Path] = []
    if platform == "darwin":
        user_tmp = (_darwin_user_temp_dir(platform) if darwin_user_temp_dir is None
                    else (darwin_user_temp_dir or None))
        for raw in (user_tmp, env.get("TMPDIR")):
            base = _usable_runtime_base(raw, uid, require_owner=False)
            if base is not None:
                candidates.append(base)
    else:
        base = _usable_runtime_base(env.get("XDG_RUNTIME_DIR"), uid, require_owner=True)
        if base is not None:
            candidates.append(base)
    candidates.append(Path("/tmp"))
    return candidates


def resolve_unix_socket_path(
    preferred: Path,
    *,
    platform: str,
    env: Mapping[str, str],
    uid: Optional[int] = None,
    darwin_user_temp_dir: Optional[str] = None,
) -> Path:
    """Single resolver for Unix daemon socket paths.

    Keeps `preferred` unchanged when its UTF-8 byte length fits within the
    platform AF_UNIX sun_path limit. Otherwise places the socket in a short,
    deterministic per-user/per-home subdirectory (`nbx-<uid>-<sha256[:12]>/d.sock`)
    under the first short-enough platform runtime directory (XDG_RUNTIME_DIR on
    Linux, CS_DARWIN_USER_TEMP_DIR / TMPDIR on macOS), falling back to /tmp so
    the daemon never refuses to start under a long HOME."""
    max_bytes = af_unix_max_bytes(platform)
    if len(str(preferred).encode("utf-8")) <= max_bytes:
        return preferred
    owner_uid = os.getuid() if uid is None else uid
    canonical = os.path.realpath(str(preferred))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    subdir = f"nbx-{owner_uid}-{digest}"
    for base in _runtime_base_candidates(platform, env, owner_uid, darwin_user_temp_dir):
        candidate = base / subdir / "d.sock"
        if len(str(candidate).encode("utf-8")) <= max_bytes:
            return candidate
    return Path("/tmp") / subdir / "d.sock"


def ensure_private_socket_dir(socket_path: Path, *, uid: Optional[int] = None) -> Path:
    """Create and verify the 0700 private runtime directory holding `socket_path`.

    Refuses symlinks, non-directories, and directories owned by another user;
    tightens looser permissions on an existing user-owned directory to 0700."""
    parent = socket_path.parent
    try:
        os.mkdir(parent, 0o700)
    except FileExistsError:
        pass
    st = os.lstat(parent)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing to use symlinked socket directory: {parent}")
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Socket directory path is not a directory: {parent}")
    owner_uid = os.getuid() if uid is None else uid
    if st.st_uid != owner_uid:
        raise PermissionError(
            f"Socket directory {parent} is owned by uid {st.st_uid}, expected {owner_uid}"
        )
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(parent, 0o700)
    return parent


class Instance:
    """One daemon instance's identity: where it listens and which files carry
    its pid, log and (on Windows) its port. `NBX_SOCKET_PATH` names an
    instance on EVERY platform (Studio request 8): on Unix it is the socket
    path; on Windows there is no socket file, so the stem names the pid, log
    and port files and the daemon takes a port the OS hands out at bind
    (`bind_address()` port 0), records it in `<stem>.port`, and every client
    of that instance reads it there (`connect_address()`). Two instances
    never share a port; the default instance keeps the fixed port.

    Built once at import for this process (`_configure`), and again in a
    test for a platform that is not this one."""

    def __init__(
        self,
        platform: str,
        env: Dict[str, str],
        daemon_dir: Optional[Path] = None,
        *,
        darwin_user_temp_dir: Optional[str] = None,
    ) -> None:
        self.is_windows = platform == "win32"
        base_dir = daemon_dir if daemon_dir is not None else DAEMON_DIR
        named = env.get("NBX_SOCKET_PATH")
        stem = Path(named) if named else None
        self._private_socket_dir = False
        if self.is_windows:
            self.socket_path = None
            self.family = socket.AF_INET
            if stem is not None:
                self.pid_path = stem.with_suffix(".pid")
                self.log_path = stem.with_suffix(".log")
                self.port_path = stem.with_suffix(".port")
                self._fixed_port = None
            else:
                self.pid_path = base_dir / "daemon.pid"
                self.log_path = base_dir / "daemon.log"
                self.port_path = None
                self._fixed_port = DEFAULT_WINDOWS_PORT
        else:
            # NBX_SOCKET_PATH: per-instance socket override so independent
            # daemons can coexist (harness finding 2026-08-13: parallel pinned
            # runners collided on the single default socket). Both the server
            # AND every client read the same env through resolve_unix_socket_path.
            # Metadata files (pid/log/ready) stay with the home or stem dir.
            preferred = stem if stem is not None else base_dir / "daemon.sock"
            self.socket_path = resolve_unix_socket_path(
                preferred,
                platform=platform,
                env=env,
                darwin_user_temp_dir=darwin_user_temp_dir,
            )
            self._private_socket_dir = self.socket_path != preferred
            self.family = socket.AF_UNIX
            self.pid_path = (stem.with_suffix(".pid") if stem is not None
                             else base_dir / "daemon.pid")
            self.log_path = (stem.with_suffix(".log") if stem is not None
                             else base_dir / "daemon.log")
            self.port_path = None
            self._fixed_port = None
        # Where a launcher that cannot hand the daemon a pipe (Windows) reads
        # its ready record: the instance's own, never shared between two.
        self.ready_path = stem.with_suffix(".ready") if stem is not None else base_dir / "daemon.ready"

    def ensure_socket_dir(self) -> None:
        """Ensure the Unix socket parent directory exists (0700 when relocated)."""
        if self.is_windows or self.socket_path is None:
            return
        if self._private_socket_dir:
            ensure_private_socket_dir(self.socket_path)
        else:
            self.socket_path.parent.mkdir(parents=True, exist_ok=True)

    # -- addresses --------------------------------------------------------
    def bind_address(self):
        """What the daemon binds: the socket path on Unix; on Windows the
        fixed port for the default instance, port 0 (the OS chooses a free
        one) for a named instance."""
        if not self.is_windows:
            return str(self.socket_path)
        return ("127.0.0.1", self._fixed_port if self._fixed_port is not None else 0)

    def record_bound_port(self, sock: socket.socket) -> Optional[int]:
        """After `bind`, write the port the OS handed a named Windows instance
        to its port file, so its clients find it. Returns the port."""
        if not self.is_windows:
            return None
        port = int(sock.getsockname()[1])
        if self.port_path is not None:
            self.port_path.parent.mkdir(parents=True, exist_ok=True)
            self.port_path.write_text(str(port))
        return port

    def connect_address(self):
        """What a client connects to. A named Windows instance whose port file
        is absent has no daemon: refused by name, never a guess at a port."""
        if not self.is_windows:
            return str(self.socket_path)
        if self._fixed_port is not None:
            return ("127.0.0.1", self._fixed_port)
        if self.port_path is None or not self.port_path.exists():
            raise RuntimeError(
                f"ZERO FALLBACK: no daemon for instance {self.port_path.stem if self.port_path else '?'} "
                f"(no port file {self.port_path}). Start it first: neurobrix serve --model <name>")
        return ("127.0.0.1", int(self.port_path.read_text().strip()))

    def endpoint(self) -> Dict[str, Any]:
        """Where this instance's daemon listens, as a record (Studio request 1)."""
        if not self.is_windows:
            return {"kind": "unix", "path": str(self.socket_path)}
        if self._fixed_port is not None:
            return {"kind": "tcp", "address": "127.0.0.1", "port": self._fixed_port}
        port = (int(self.port_path.read_text().strip())
                if self.port_path is not None and self.port_path.exists() else None)
        return {"kind": "tcp", "address": "127.0.0.1", "port": port,
                "port_file": str(self.port_path)}

    def instance_files(self):
        """The files a stopped or crashed instance leaves behind, to remove."""
        return [p for p in (self.socket_path, self.pid_path, self.port_path) if p is not None]


def _configure(
    platform: str,
    env,
    daemon_dir: Optional[Path] = None,
    *,
    darwin_user_temp_dir: Optional[str] = None,
) -> Instance:
    return Instance(platform, dict(env), daemon_dir=daemon_dir, darwin_user_temp_dir=darwin_user_temp_dir)


INSTANCE = _configure(sys.platform, os.environ)
SOCKET_PATH = INSTANCE.socket_path
PID_PATH = INSTANCE.pid_path
LOG_PATH = INSTANCE.log_path
PORT_PATH = INSTANCE.port_path
IPC_FAMILY = INSTANCE.family
#: The bind address of this process's instance. On a named Windows instance
#: the port is 0 until the daemon binds; clients use `INSTANCE.connect_address()`.
IPC_ADDRESS = INSTANCE.bind_address()

# Protocol constants
HEADER_SIZE = 4  # uint32 big-endian
MAX_MESSAGE_SIZE = 64 * 1024 * 1024  # 64MB safety limit


def send_message(sock: socket.socket, data: Dict[str, Any]) -> None:
    """Send a length-prefixed JSON message over a socket."""
    payload = json.dumps(data, default=str).encode("utf-8")
    header = struct.pack(">I", len(payload))
    sock.sendall(header + payload)


class MalformedFrame(RuntimeError):
    """A frame the peer sent that is not a protocol message.

    `resync` tells whether the stream is still framed after it: a payload that
    is not a JSON object arrived whole (its length was honest), so the next
    frame can be read; an invalid length leaves no frame boundary to trust,
    and the connection must be closed after the error is answered."""

    def __init__(self, message: str, resync: bool) -> None:
        super().__init__(message)
        self.resync = resync


def recv_message(sock: socket.socket) -> Optional[Dict[str, Any]]:
    """Receive a length-prefixed JSON message from a socket.

    None when the peer closed the connection (also mid-frame). A frame that is
    not a JSON object raises `MalformedFrame` naming what was wrong."""
    # Read header
    header = _recv_exact(sock, HEADER_SIZE)
    if header is None:
        return None

    msg_len = struct.unpack(">I", header)[0]
    if msg_len > MAX_MESSAGE_SIZE:
        raise MalformedFrame(
            f"Message too large: {msg_len} bytes (max {MAX_MESSAGE_SIZE})", resync=False)
    if msg_len == 0:
        raise MalformedFrame("Empty frame: a message is one JSON object", resync=True)

    # Read payload
    payload = _recv_exact(sock, msg_len)
    if payload is None:
        return None

    try:
        message = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise MalformedFrame(f"Frame is not UTF-8 JSON: {e}", resync=True) from e
    if not isinstance(message, dict):
        raise MalformedFrame(
            f"Frame is JSON {type(message).__name__}, not an object", resync=True)
    return message


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    """Receive exactly n bytes from socket, or None on disconnect."""
    data = bytearray()
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


#: The wire protocol's version. It changes when a method's request or response
#: shape changes; adding a method does not change it. Every response envelope
#: carries it beside the engine's version so a client refuses what it does not
#: know instead of guessing (Studio requests 1 and 7). One number, read here.
PROTOCOL_VERSION = 1

#: The client protocol versions this daemon serves, inclusive. A request
#: outside it is refused at that frame, before any work, and the connection is
#: closed (Studio request 7): a client of another shape is told so instead of
#: reading answers it cannot parse. Widened only when the daemon learns to
#: serve an older shape beside its own.
PROTOCOL_RANGE = (PROTOCOL_VERSION, PROTOCOL_VERSION)

#: The version of a request that carries no `protocol` field: every client
#: written before the field existed spoke version 1 without saying so. Served
#: only while it lies in PROTOCOL_RANGE; refused like any other once it is not.
UNSTAMPED_VERSION = 1


def version_refusal(request: Dict[str, Any]) -> Optional[str]:
    """Why this request's protocol version is not served here, or None."""
    declared = request["protocol"] if "protocol" in request else UNSTAMPED_VERSION
    if type(declared) is not int:         # bool is an int subclass: refused too
        return (f"malformed request: `protocol` must be an integer, "
                f"got {type(declared).__name__} {declared!r}")
    low, high = PROTOCOL_RANGE
    if low <= declared <= high:
        return None
    from neurobrix import __version__
    side = "daemon" if declared > high else "client"
    return (f"protocol {declared} is not served here: this daemon (engine {__version__}) "
            f"accepts protocol {low}..{high}; update the {side}")


def endpoint() -> Dict[str, Any]:
    """Where this process's daemon instance listens, as a record (Studio request 1)."""
    return INSTANCE.endpoint()


def make_request(method: str, **params) -> Dict[str, Any]:
    """Build a JSON-RPC request, stamped with the protocol this client speaks."""
    return {
        "protocol": PROTOCOL_VERSION,
        "method": method,
        "params": params,
    }


def make_response(result: Any = None, error: Optional[str] = None,
                  op_id: Optional[str] = None) -> Dict[str, Any]:
    """Build a JSON-RPC response. Every envelope names the protocol and the
    engine that produced it; a message that belongs to an operation (a work
    request's reply or error) also names its `op_id` (Studio request 3)."""
    from neurobrix import __version__
    head = {"protocol": PROTOCOL_VERSION, "engine": __version__}
    if op_id is not None:
        head["op_id"] = op_id
    if error is not None:
        return {**head, "error": error}
    return {**head, "result": result}
