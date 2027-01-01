"""
DaemonClient - Connect to running ServingDaemon via IPC.

Provides static is_running() check and request/response helpers.
Used by CLI commands (chat, run warm-path) to communicate with daemon.

IPC transport:
  - Unix/macOS: AF_UNIX domain socket
  - Windows: AF_INET TCP on localhost (the instance's port, see protocol.py)
"""

import os
import socket
from typing import Any, Dict, Optional

from neurobrix.serving.protocol import (
    SOCKET_PATH, PID_PATH,
    IPC_FAMILY, IS_WINDOWS, INSTANCE,
    send_message, recv_message,
    make_request,
)


#: the environment variable that names, to the measurement a daemon starts, the pid of the daemon that waits for it
MEASURES_FOR = "NBX_MEASURES_FOR"


def _a_thread_runs(pid: int) -> bool:
    """Whether a thread of process `pid` is not yet a zombie (Linux: `/proc/<pid>/task/<tid>/stat`). A thread that
    left the list between the two reads has ended."""
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except FileNotFoundError:
        return False
    for tid in tids:
        try:
            with open(f"/proc/{pid}/task/{tid}/stat", encoding="utf-8", errors="replace") as f:
                stat = f.read()
        except FileNotFoundError:
            continue
        if stat[stat.rindex(")") + 2:][:1] not in ("Z", "X"):
            return True
    return False


class DaemonClient:
    """
    Client for communicating with ServingDaemon over IPC socket.

    Usage:
        if DaemonClient.is_running():
            client = DaemonClient()
            client.connect()
            result = client.generate(prompt="Hello")
            client.close()
    """

    def __init__(self):
        self._sock: Optional[socket.socket] = None

    @staticmethod
    def is_running() -> bool:
        """Check if daemon is alive: PID file exists and process running."""
        if not PID_PATH.exists():
            return False

        # Unix: also check socket file exists
        if not IS_WINDOWS and (SOCKET_PATH is None or not SOCKET_PATH.exists()):
            return False

        try:
            pid = int(PID_PATH.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            return False
        return DaemonClient.process_alive(pid, DaemonClient.get_pid_started())

    @staticmethod
    def another_is_running() -> bool:
        """A daemon runs, and this process is not the measurement it started and waits for (`MEASURES_FOR`,
        `core/runtime/first_measure`): that one runs on the card the daemon has given back."""
        return DaemonClient.is_running() and os.environ.get(MEASURES_FOR) != str(DaemonClient.get_pid())

    @staticmethod
    def process_started(pid) -> Optional[str]:
        """The start time of process `pid` as the kernel counts it (Linux: field 22 of `/proc/<pid>/stat`), or None
        where it cannot be read. Read with the pid, it tells the daemon from a later process that reuses its pid."""
        try:
            with open(f"/proc/{int(pid)}/stat", encoding="utf-8", errors="replace") as f:
                stat = f.read()
            return stat[stat.rindex(")") + 2:].split()[19]
        except (OSError, ValueError, IndexError, TypeError):
            return None

    @staticmethod
    def process_alive(pid: int, started: Optional[str] = None) -> bool:
        """Whether process `pid` is still alive. An exited process its parent has not reaped yet (a zombie) holds no
        memory and runs no code: it counts as gone - once every thread of it has ended, not when its main thread has. A process of another user is not this daemon: gone too. With
        `started` (`process_started` read with the pid), a process that now holds the pid but started at another time
        is another process: the daemon is gone; so is one whose start time can no longer be read, since nothing then
        proves it is the daemon, and a process not proven to be the daemon is never waited on nor signalled."""
        if started is not None and DaemonClient.process_started(pid) != started:
            return False
        try:
            if IS_WINDOWS:
                # Windows: use ctypes to check if process exists
                import ctypes
                from ctypes import wintypes
                kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                kernel32.OpenProcess.restype = wintypes.HANDLE
                kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel32.CloseHandle.restype = wintypes.BOOL
                PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                if not handle:
                    return False
                try:
                    # a handle still opens on an exited process while anyone holds one: its exit code tells
                    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
                    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
                    STILL_ACTIVE = 259
                    status = wintypes.DWORD()
                    if not kernel32.GetExitCodeProcess(handle, ctypes.byref(status)):
                        return True            # unreadable: the handle opened, so it is taken as alive
                    return status.value == STILL_ACTIVE
                finally:
                    kernel32.CloseHandle(handle)
            os.kill(pid, 0)  # Unix: signal 0 = check if process exists
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            return False
        try:
            # Linux: the state letter follows the command name's closing parenthesis; Z is a zombie
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
                stat = f.read()
            if stat[stat.rindex(")") + 2:][:1] != "Z":
                return True
            # Z there is the MAIN thread's state: it reads Z as soon as that thread has ended, while another thread of
            # the process may still run (the exit of a daemon that held a large model releases its memory and its
            # device context there, seconds after its pid read Z). The process has exited once no thread of it runs.
            return _a_thread_runs(pid)
        except FileNotFoundError:
            if os.path.isdir("/proc/self"):
                return False            # procfs is there and the pid left it between the two reads
        except (OSError, ValueError):
            return True
        # No procfs (macOS): a zombie still answers signal 0. Our own exited child is reaped here, so it reads as gone;
        # another process's zombie is read from `ps` (state Z: gone; no line: gone).
        try:
            done, _ = os.waitpid(pid, os.WNOHANG)
            return done == 0
        except ChildProcessError:
            pass
        import subprocess
        try:
            state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                                   timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return True                         # unreadable: signal 0 answered, so it is taken as alive
        return bool(state) and not state.startswith("Z")

    @staticmethod
    def answers() -> bool:
        """A daemon is running AND takes a connection on its socket. `is_running` reads the pid file, the
        socket file and the pid's liveness; a daemon that died leaves both files, and a pid the system later gives
        to another process reads as alive. A caller that must not act while a serve reads (`clean`) asks this:
        a stale socket refuses the connection, and that is not a running serve."""
        if not DaemonClient.is_running():
            return False
        client = DaemonClient()
        try:
            client.connect()
        except (RuntimeError, OSError):
            return False
        finally:
            client.close()
        return True

    @staticmethod
    def get_pid() -> Optional[int]:
        """Get daemon PID, or None if not running."""
        if not PID_PATH.exists():
            return None
        try:
            return int(PID_PATH.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            return None

    @staticmethod
    def get_pid_started() -> Optional[str]:
        """Get the kernel start time recorded beside `PID_PATH` (`PID_PATH.with_suffix(".started")`),
        or None when absent (bare PID file or non-procfs platform)."""
        started_path = PID_PATH.with_suffix(".started")
        if not started_path.exists():
            return None
        try:
            val = started_path.read_text(encoding="utf-8").strip()
            return val or None
        except OSError:
            return None

    def connect(self) -> None:
        """Connect to daemon socket."""
        if IS_WINDOWS:
            # TCP: try connecting to localhost port
            address = INSTANCE.connect_address()   # refuses by name when a named instance has no port file
            self._sock = socket.socket(IPC_FAMILY, socket.SOCK_STREAM)
            try:
                self._sock.connect(address)
            except (ConnectionRefusedError, OSError):
                self._sock.close()
                self._sock = None
                raise RuntimeError(
                    f"ZERO FALLBACK: Cannot connect to daemon on {address[0]}:{address[1]}. "
                    "Start daemon first: neurobrix serve --model <name>"
                )
        else:
            # Unix domain socket
            if SOCKET_PATH is None or not SOCKET_PATH.exists():
                raise RuntimeError(
                    "ZERO FALLBACK: Daemon socket not found. "
                    "Start daemon first: neurobrix serve --model <name>"
                )
            self._sock = socket.socket(IPC_FAMILY, socket.SOCK_STREAM)
            try:
                self._sock.connect(str(SOCKET_PATH))
            except ConnectionRefusedError:
                self._sock.close()
                self._sock = None
                raise RuntimeError(
                    "ZERO FALLBACK: Daemon socket exists but connection refused. "
                    "Daemon may have crashed. Check with: neurobrix serve"
                )

    def close(self) -> None:
        """Close connection."""
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def send(self, method: str, **params) -> Dict[str, Any]:
        """Send JSON-RPC request and return response."""
        return self._roundtrip(make_request(method, **params))

    @staticmethod
    def _work_request(method: str, op_id: Optional[str], **params) -> Dict[str, Any]:
        """A work request; `op_id` (optional) names its operation so the
        caller can cancel it from another connection before the reply."""
        request = make_request(method, **params)
        if op_id is not None:
            request["op_id"] = op_id
        return request

    def _roundtrip(self, request: Dict[str, Any]) -> Dict[str, Any]:
        if self._sock is None:
            raise RuntimeError("ZERO FALLBACK: Not connected. Call connect() first.")

        send_message(self._sock, request)

        response = recv_message(self._sock)
        if response is None:
            raise RuntimeError("ZERO FALLBACK: Daemon disconnected.")

        if "error" in response:
            raise RuntimeError(f"Daemon error: {response['error']}")

        return response.get("result", {})

    def generate(self, prompt: str, op_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Send generate request. The result carries `op_id` and `status`
        ("completed", or "cancelled" / "orphaned" / "stopped" with `steps`)."""
        return self._roundtrip(self._work_request("generate", op_id, prompt=prompt, **kwargs))

    def generate_stream(self, prompt: str, op_id: Optional[str] = None, **kwargs):
        """Send generate with stream=true; yield events as they arrive.

        Yields ("token", event) per decoded token - event carries
        {step, n, token, done, op_id} and, for a text family, {text, rewind}: the
        text to append after taking back `rewind` characters, decoded by the
        engine's tokenizer - then ("result", result) once, and returns.
        The per-token events arrive live from the daemon's decode loop, so
        the wall-clock of the first ("token", ...) yield IS the real TTFT.
        """
        if self._sock is None:
            raise RuntimeError("ZERO FALLBACK: Not connected. Call connect() first.")

        request = self._work_request("generate", op_id, prompt=prompt, stream=True, **kwargs)
        send_message(self._sock, request)

        while True:
            msg = recv_message(self._sock)
            if msg is None:
                raise RuntimeError("ZERO FALLBACK: Daemon disconnected mid-stream.")
            if "error" in msg:
                raise RuntimeError(f"Daemon error: {msg['error']}")
            if "stream" in msg:
                yield ("token", msg["stream"])
                continue
            yield ("result", msg.get("result", {}))
            return

    def cancel(self, op_id: str) -> Dict[str, Any]:
        """Cancel an operation (send it on a connection other than the one
        running it). Returns {outcome, op_id, state, steps}; `outcome` is one of
        cancelled, already_cancelled, already_finished, unknown_op, cancel_pending
        - only "cancelled" confirms that this request stopped it."""
        return self._roundtrip(make_request("cancel", op_id=op_id))

    def chat(self, message: str, op_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Send chat request. Returns {text, context, op_id, status}."""
        return self._roundtrip(self._work_request("chat", op_id, message=message, **kwargs))

    def complete(self, messages: list, tools=None, op_id: Optional[str] = None,
                 **kwargs) -> Dict[str, Any]:
        """Stateless completion over caller-managed messages. Returns {text, op_id, status}."""
        return self._roundtrip(self._work_request("complete", op_id, messages=messages,
                                                  tools=tools, **kwargs))

    def template(self) -> Dict[str, Any]:
        """Fetch the loaded model's chat template text. Returns {text}."""
        return self.send("template")

    def new_chat(self) -> Dict[str, Any]:
        """Reset conversation history."""
        return self.send("new_chat")

    def status(self) -> Dict[str, Any]:
        """Get daemon status."""
        return self.send("status")

    def shutdown(self) -> Dict[str, Any]:
        """Request daemon shutdown."""
        return self.send("shutdown")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.close()
