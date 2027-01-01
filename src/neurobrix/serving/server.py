"""
ServingDaemon - Long-lived process that holds the InferenceEngine.

Listens on IPC socket for length-prefixed JSON requests (serving/protocol.py).

THE DISPATCHER (Studio requests 3-4; doctrine: docs/reference/studio-engine-requests.md,
"the dispatcher's shape", dfe596c5):

  * One thread per connection; the accept loop only accepts. A connection that
    is running a work request is the WORK channel of that request; any other
    connection is a CONTROL channel and is answered while the work runs.
  * One inference at a time, on ONE thread: every engine call - the load, the
    work methods (`generate`, `chat`, `complete`), the device sync, the session
    mutation `new_chat`, the unload - runs on the daemon's inference worker
    (serving/worker.py), FIFO, whichever door (socket or HTTP) and connection
    sent it. A connection thread parses, submits, waits, and sends back the
    stream events and the reply. `status`, `cancel`, `template` and `shutdown`
    are answered on the connection thread while a generation runs (`shutdown`
    queues the unload behind the running work once it stopped). `new_chat` is a
    worker job although the 2026-09-16 shape listed it as control: it clears the
    conversation a running `chat` reads and appends to.
  * Every work request is an operation with an id (`op_id`, the client's or
    the daemon's), echoed by its reply, its errors and its stream events. The
    operations live in a table under its OWN lock (serving/operations.py).
  * `cancel {op_id}` sets the operation's stop flag, a threading.Event the work
    thread binds through `neurobrix.decode_stop`; both engines' decode loops
    read it once per token (stdlib-only seam, R33). The cancel is answered only
    after the decode loop returned AND every device of the plan was synced
    (`InferenceEngine.sync_devices`) - never on a timeout or a disconnect.

THE ORPHANED GENERATION (decided here, by the doctrine "no decode into the
void", decode_progress.py): when the client of a running work request vanishes
- its stream send fails, or the connection watcher sees it closed - the daemon
STOPS the generation at the next per-token seam, through the same stop flag,
and records the operation `orphaned`. It is never reported as a confirmed
cancel: a later `cancel` of it answers `already_finished` with state
`orphaned`; a client timeout is the client's own business and changes nothing
here. The inference lock is then free for the next client instead of being
held by a decode nobody reads.

Supports background daemonization:
  - Unix/macOS: fork to background, parent waits for ready signal
  - Windows: subprocess.Popen with CREATE_NEW_PROCESS_GROUP

Single terminal workflow:
    neurobrix serve → neurobrix chat → neurobrix stop

ZERO HARDCODE: Model name and hardware profile from CLI args; the dispatcher's
limits and timeouts from config/system.yml `serving:`.
"""

import contextlib
import functools
import json
import math
import os
import sys
import select
import signal
import socket
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from neurobrix import decode_progress
from neurobrix.core.module.audio.sound_as_made import written_as_made
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.operations import OperationTable, Operation, serving_settings
from neurobrix.serving.fault_watchdog import abort_on_sticky_fault
from neurobrix.serving.operation_run import OperationRun, Seams
from neurobrix.serving.worker import InferenceWorker, PrefixKey, Work, request_prefix_key
from neurobrix.serving.protocol import (
    SOCKET_PATH, PID_PATH, LOG_PATH, DAEMON_DIR,
    IPC_FAMILY, IS_WINDOWS, INSTANCE,
    send_message, recv_message, MalformedFrame, version_refusal,
    make_response,
)
import logging
from neurobrix import branch_door as _branch_door
_log = logging.getLogger(__name__)

#: The prefix of the one stdout line that carries the daemon's ready record.
READY_LINE = "NBX-READY"

#: The methods that run the model: each is an operation under the inference lock.
WORK_METHODS = ("generate", "chat", "complete")


def stream_listener(conn: socket.socket, engine, op_id: Optional[str] = None,
                    on_send_failure=None, chat_mode=None) -> "decode_progress.TokenListener":
    """The per-token listener of one streaming request. Every event carries
    `step`, `n`, `token`, `done` (and `op_id` when the request is an
    operation); for a family whose answer is text, it also carries the decoded
    delta (`text`, `rewind`) from the engine's own tokenizer (Studio request 2;
    `serving/text_stream.py`). Both engines emit at the same site, so one
    listener serves both (R30).

    `on_send_failure(exc)`, when given, is called instead of raising when the
    client is gone: the dispatcher stops the generation at the next seam (an
    orphan, see the module docstring) and no further event is sent.

    The daemon calls it on the CONNECTION thread, fed from the operation's
    event queue: the text decode never runs on the inference worker."""
    decoder = None
    if _answers_in_text(engine):
        tokenizer = engine.tokenizer
        if tokenizer is not None:
            from neurobrix.serving.text_stream import TextDeltaDecoder
            decoder = TextDeltaDecoder(tokenizer, gap=engine.reply_gap(chat_mode) if hasattr(engine, "reply_gap") else "")
    gone = []

    def _on_token(step: int, n: int, token_id: int, done: bool) -> None:
        if gone:
            return
        event = {"step": step, "n": n, "token": token_id, "done": done}
        if op_id is not None:
            event["op_id"] = op_id
        if decoder is not None:
            event.update(decoder.push(token_id))
        try:
            send_message(conn, {"stream": event})
        except OSError as e:
            if on_send_failure is None:
                raise
            gone.append(e)
            on_send_failure(e)

    return _on_token
def _answers_in_text(engine) -> bool:
    """Whether the loaded family's answer is text - read from the family's
    own declaration (output dispatch), never from a name."""
    from neurobrix.core.runtime.output_dispatch import get_output_format
    try:
        return get_output_format(engine.family or "") in ("txt", "mode_dependent")
    except RuntimeError:
        return False


def validate_keep_alive(value: Any) -> Optional[float]:
    """Validate `--keep-alive <seconds>`: None or -1 (stay resident), 0 (unload
    after every request), or > 0 (idle VRAM auto-unload TTL in seconds)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"--keep-alive must be a number in seconds (-1, 0, or > 0), got {value!r}")
    try:
        secs = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"--keep-alive must be a number in seconds (-1, 0, or > 0), got {value!r}") from exc
    if math.isnan(secs) or math.isinf(secs):
        raise ValueError(f"--keep-alive must be a finite number (-1, 0, or > 0), got {value!r}")
    if secs < 0.0 and secs != -1.0:
        raise ValueError(
            f"--keep-alive must be -1 (stay resident), 0 (unload after each request), or > 0, got {value!r}"
        )
    return secs


class StoppedWhileLoading(BaseException):
    """A SIGTERM or SIGINT received while the daemon loads its model. Raised by the signal handler into the main
    thread's wait on the load (a BaseException, as KeyboardInterrupt is, so no `except Exception` on the way takes it
    for a load failure): the load runs on the inference worker, which nothing can interrupt from outside, so the daemon
    ends its process instead of waiting for the load to finish (`_start_serving`)."""

    def __init__(self, signum: int):
        self.signum = int(signum)
        super().__init__(f"stopped by {signal.Signals(self.signum).name} while loading the model")


def _resolve_idle_timeout(idle_timeout: Optional[float]) -> float:
    """Resolve daemon idle timeout: configured `idle_timeout_s` when omitted, else a positive number of seconds."""
    if idle_timeout is None:
        from neurobrix.core.settings import get as _get_setting
        return float(_get_setting("idle_timeout_s"))
    if isinstance(idle_timeout, bool) or not isinstance(idle_timeout, (int, float)) or idle_timeout <= 0:
        raise ValueError(f"idle_timeout must be a positive number of seconds, got {idle_timeout!r}")
    return float(idle_timeout)


class ServingDaemon:
    """
    Long-running process that holds InferenceEngine with weights in VRAM.
    Accepts connections via Unix socket, dispatches to engine methods.
    """

    def __init__(
        self,
        model_name: str,
        hardware_id: str,
        mode: str = "compiled",
        idle_timeout: Optional[float] = None,
        engine=None,
        http: Optional[Dict[str, Any]] = None,
        max_context: Optional[int] = None, rope_factor: Optional[float] = None,
        keep_alive: Optional[float] = None,
        watchdog_exit_fn=None,
        accept_slow: bool = False,
        ssd_stream_budget_mb: int = 0,
        kv_quant: str = "none",
        hicache_l2_mb: int = 0,
        hicache_l3_dir: Optional[str] = None,
        chunked_prefill_tokens: int = 0,
        speculative: str = "none",
        quantize_weights: str = "none",
        drop_original_weights: bool = False,
        max_concurrent: int = 1,
        no_compact: bool = False,
    ):
        from neurobrix.core.state.price import (validate_kv_runtime_options, validate_max_context, validate_speculative_option,
                                                validate_ssd_stream_budget_mb, validate_weight_quant_option)
        max_context = validate_max_context(max_context)
        self._keep_alive = validate_keep_alive(keep_alive)
        self._watchdog_exit_fn = watchdog_exit_fn or os._exit
        # `engine` is injected only by a test (a fake engine that yields tokens
        # without a model); the daemon builds its InferenceEngine.
        self._accept_slow, self._rope_factor = bool(accept_slow), rope_factor
        self._ssd_stream_budget_mb = validate_ssd_stream_budget_mb(ssd_stream_budget_mb)
        _kv_opts = validate_kv_runtime_options(execution_mode=mode, kv_quant=kv_quant, hicache_l2_mb=hicache_l2_mb, hicache_l3_dir=hicache_l3_dir, chunked_prefill_tokens=chunked_prefill_tokens, no_compact=no_compact)
        self._kv_runtime_kw = {k: v for k, v in _kv_opts.items() if v not in ("none", 0, None, "")}
        _spec = validate_speculative_option(speculative, execution_mode=mode)
        _qw = validate_weight_quant_option(quantize_weights)
        if _spec != "none":
            self._kv_runtime_kw["speculative"] = _spec
        if _qw != "none":
            self._kv_runtime_kw["quantize_weights"] = _qw
        if drop_original_weights:
            if _qw == "none":
                raise ValueError("ZERO FALLBACK: --drop-original-weights requires --quantize-weights (e.g. int8)")
            self._kv_runtime_kw["drop_original_weights"] = True
        self._http = http
        self._engine = (engine if engine is not None
                        else self._build_engine(InferenceEngine, model_name, hardware_id, mode, max_context))
        # an Intel GPU refused at run time (pytorch/prism/intel_refusal.py): the daemon reloads once on the CPU plan - only
        # when it resolved the machine's profile itself (an explicit --hardware is the user's: it is not replaced)
        self._auto_hardware, self._intel_refused = not hardware_id, False
        self._idle_timeout = _resolve_idle_timeout(idle_timeout)
        self._running = False
        # The SIGTERM / SIGINT received, once one is (`_handle_signal`): a stop is never lost, whatever the daemon was
        # doing; while `_loading` (the main thread waits on the load) the handler raises StoppedWhileLoading there.
        self._stop_signal: Optional[int] = None
        self._loading = False
        self._server_socket: Optional[socket.socket] = None
        # Where the launcher waits for the ready record, besides stdout: the
        # write end of its pipe (POSIX) or a file (a launcher with no pipe).
        self._ready_fd: Optional[int] = None
        self._ready_file = None
        self._settings = serving_settings()
        self._ops = OperationTable(self._settings["operations_retained"])
        # The one thread every engine call runs on (serving/worker.py).
        # `--max-concurrent` above 1: the requests `engine.batchable` names interleave their units on it, within a token
        # budget of the chunked-prefill size when one is set (a unit costs a token: the budget then never bounds a tick
        # below the number of requests that may be live).
        self._max_concurrent = max_concurrent
        self._worker = self._build_worker(max_concurrent)
        # The OpenAI-compatible HTTP door, when asked (`serve --http`): {host, port, api_key_file}, each None
        # for the setting's own value (serving/openai_api/door.py), set before the engine is built (`_build_engine`).
        # Opened after the load, beside the socket.
        self._door = None
        # Open connections and their threads, under their own lock.
        self._conn_lock = threading.Lock()
        self._connections: Dict[socket.socket, threading.Thread] = {}
        self._last_activity = time.monotonic()
        self._unload_pending = False

    def _build_worker(self, max_concurrent) -> InferenceWorker:
        """The inference worker: `--max-concurrent` an integer >= 1, above 1 with a token budget of the chunked-prefill size
        when one is set (a unit costs a token, so the budget then never bounds a tick below the number of live requests)."""
        if isinstance(max_concurrent, bool) or not isinstance(max_concurrent, int) or max_concurrent < 1:
            raise ValueError(f"--max-concurrent must be an integer >= 1, got {max_concurrent!r}")
        budget = max(max_concurrent, int(self._kv_runtime_kw.get("chunked_prefill_tokens", 0))) if max_concurrent > 1 else None
        return InferenceWorker(max_concurrent=max_concurrent, token_budget=budget)

    def start(self, foreground: bool = False, ready_fd: Optional[int] = None,
              ready_file=None, exit_parent: bool = True) -> None:
        """
        Load model and start serving.

        If foreground=True, runs in current process (blocks terminal).
        If foreground=False (default):
          - Linux: fork to background, the parent waits on a pipe
          - macOS: a subprocess (fork+setsid breaks Metal), the parent waits on a pipe
          - Windows: a subprocess with CREATE_NEW_PROCESS_GROUP, the parent
            watches the instance's ready file

        `ready_fd` / `ready_file` are where the process that launched this
        one waits for the ready record (`--ready-fd` / `--ready-file`);
        stdout carries it in every case (`READY_LINE`).
        """
        self._ready_fd = ready_fd
        self._ready_file = ready_file
        if not foreground:
            if IS_WINDOWS or sys.platform == "darwin":
                # Windows + macOS: spawn subprocess (fork+setsid breaks Metal GPU on macOS)
                self._daemonize_subprocess(exit_parent=exit_parent)
                return  # Parent returns after spawning child
            if not self._daemonize_unix(exit_parent=exit_parent):
                return  # Parent returns cleanly when exit_parent=False
            self._serve_as_forked_child()                 # never returns: the child's process ends there

        self._start_serving()

    def _serve_as_forked_child(self) -> None:
        """The forked child (stdout/stderr on LOG_PATH): it serves, then its process ends HERE. It never returns into the
        code of the command that forked it, which would otherwise run on in the daemon's process after its cleanup. It
        ends as the watchdog ends it: `os._exit` unless a test injected another exit. That exit skips the interpreter's
        exit handlers, so what they write is written first (the routing an expert store measured)."""
        code = 1
        try:
            self._start_serving()
            code = 0
        except Exception:
            _log.exception("[Daemon] Stopped on an error")
        finally:
            self._watchdog_exit_fn(self._close_forked_child(code))

    def end_process(self) -> None:
        """End the process of a foreground daemon that served and stopped: the log is flushed, then the process ends as a
        forked child's does. The command runs it as the last exit handler, after those of the libraries: the
        interpreter's teardown, which follows, would free the graphs and the weights object by object, seconds after the
        listener closed, for memory the process's end gives back at once."""
        logging.shutdown()
        self._watchdog_exit_fn(self._close_forked_child(0))

    def _close_forked_child(self, code: int) -> int:
        """Write what the exit handlers would have written and flush the log; the exit code, made non-zero when either
        failed (the log may have lost its last lines: not a clean end)."""
        try:
            from neurobrix.core.runtime.routing_reuse import write_pending
            write_pending()
        except Exception:
            _log.exception("[Daemon] The routing measurements could not be written")
            code = code or 1
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError) as exc:
                code = code or 1
                try:
                    os.write(2, f"[Daemon] could not flush its log: {exc}\n".encode())
                except OSError:
                    pass                   # no channel left to say it on; the exit code says it
        return code

    def _daemonize_subprocess(self, exit_parent: bool = True) -> None:
        """
        Spawn background daemon via subprocess (Windows + macOS).

        On macOS, os.fork() + os.setsid() breaks Metal GPU access
        (MTLCompilerService is per-session). Subprocess preserves the GPU context.
        On Windows, subprocess is the only option (no os.fork).

        The child is this command again in the foreground, told where its
        launcher waits: an inherited pipe on macOS (`pass_fds`), the
        instance's ready file on Windows, where subprocess passes no fd.
        """
        import subprocess

        DAEMON_DIR.mkdir(parents=True, exist_ok=True)

        cmd = self._foreground_command()

        log_file = open(str(LOG_PATH), "w", encoding="utf-8")

        popen_kwargs = {
            "stdout": log_file,
            "stderr": log_file,
            "stdin": subprocess.DEVNULL,
            "env": {**os.environ, "NBX_LOG": "debug", "PYTHONIOENCODING": "utf-8"},       # the daemon's log holds every line
        }

        read_fd = None
        caller_ready_file = Path(self._ready_file) if self._ready_file is not None else None
        wait_ready_path = caller_ready_file if caller_ready_file is not None else INSTANCE.ready_path
        if IS_WINDOWS:
            CREATE_NEW_PROCESS_GROUP = 0x00000200
            DETACHED_PROCESS = 0x00000008
            popen_kwargs["creationflags"] = CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS
            if wait_ready_path.exists():
                wait_ready_path.unlink()   # a dead daemon's record is not this one's
            cmd += ["--ready-file", str(wait_ready_path)]
        else:
            # macOS/Linux: start_new_session detaches without breaking GPU
            popen_kwargs["start_new_session"] = True
            read_fd, write_fd = os.pipe()
            popen_kwargs["pass_fds"] = (write_fd,)
            cmd += ["--ready-fd", str(write_fd)]
            if caller_ready_file is not None:
                cmd += ["--ready-file", str(caller_ready_file)]

        proc = subprocess.Popen(cmd, **popen_kwargs)
        if read_fd is not None:
            os.close(write_fd)   # only the child holds it: its exit closes the pipe

        _log.debug(f"[Serve] Loading model in background (PID {proc.pid})...")
        _log.debug(f"[Serve] Log: {LOG_PATH}")

        record = wait_ready(proc, read_fd=read_fd,
                            ready_file=None if read_fd is not None else wait_ready_path,
                            poll_s=self._settings["ready_poll_s"],
                            unlink=(caller_ready_file is None))
        _raise_if_slow_consent(record)
        if not _announce(record):
            if exit_parent:
                sys.exit(1)
            raise RuntimeError(f"Daemon failed to start: {record.get('error', 'unknown error')}")

    def _foreground_command(self) -> list:
        """This `serve` again, in the foreground: the child serves the model,
        hardware profile, execution mode, idle timeout and HTTP door the parent
        was asked for (the mode flag is the mode's name, `--triton-sequential`
        for `triton_sequential`)."""
        # the model by its one name; a model given as a directory path is given again by that path, the only
        # reference that loads it (its one name, the manifest's, is not installed under the cache: names.name_of)
        given = self._engine.model_name
        cmd = [sys.executable, "-m", "neurobrix", "serve",
               "--model", given if Path(given).name != given else self.served_name(),
               *(["--hardware", self._engine.hardware_id] if self._engine.hardware_id else []),
               f"--{self._engine.mode.replace('_', '-')}",
               "--timeout", str(int(self._idle_timeout)),
               *(["--max-context", str(self._engine.max_context)]
                 if getattr(self._engine, "max_context", None) is not None else []),
               *(["--rope-factor", str(self._rope_factor)]
                 if getattr(self, "_rope_factor", None) is not None else []),
               *(["--keep-alive", str(self._keep_alive)]
                 if self._keep_alive is not None else []),
               *(["--max-concurrent", str(self._max_concurrent)] if self._max_concurrent > 1 else []),
               *(["--accept-slow"] if getattr(self, "_accept_slow", False) else []),
               *(["--ssd-stream-budget-mb", str(self._ssd_stream_budget_mb)]
                 if getattr(self, "_ssd_stream_budget_mb", 0) > 0 else []),
               *(["--kv-quant", str(self._kv_runtime_kw["kv_quant"])]
                 if "kv_quant" in getattr(self, "_kv_runtime_kw", {}) else []),
               *(["--hicache-l2-mb", str(self._kv_runtime_kw["hicache_l2_mb"])]
                 if "hicache_l2_mb" in getattr(self, "_kv_runtime_kw", {}) else []),
               *(["--hicache-l3-dir", str(self._kv_runtime_kw["hicache_l3_dir"])]
                 if "hicache_l3_dir" in getattr(self, "_kv_runtime_kw", {}) else []),
               *(["--chunked-prefill-tokens", str(self._kv_runtime_kw["chunked_prefill_tokens"])]
                 if "chunked_prefill_tokens" in getattr(self, "_kv_runtime_kw", {}) else []),
               *(["--no-compact"] if "no_compact" in getattr(self, "_kv_runtime_kw", {}) else []),
               *(["--speculative", str(self._kv_runtime_kw["speculative"])]
                 if "speculative" in getattr(self, "_kv_runtime_kw", {}) else []),
               *(["--quantize-weights", str(self._kv_runtime_kw["quantize_weights"])]
                 if "quantize_weights" in getattr(self, "_kv_runtime_kw", {}) else []),
               *(["--drop-original-weights"]
                 if getattr(self, "_kv_runtime_kw", {}).get("drop_original_weights") else []),
               "--foreground"]
        if self._http is not None:
            cmd.append("--http")
            for key, flag in (("host", "--http-host"), ("port", "--http-port"),
                              ("api_key_file", "--api-key-file")):
                if self._http.get(key) is not None:
                    cmd += [flag, str(self._http[key])]
        return cmd

    def _resolve_hardware(self) -> None:
        """No `--hardware`: the default profile of the devices this process sees, resolved in the daemon's own
        process - never in the launcher before the fork, whose detection would leave a CUDA context the forked child
        cannot use (cudaErrorInitializationError)."""
        if self._engine.hardware_id:
            return
        get_or_create_default_profile = _branch_door.names("prism", "autodetect", "get_or_create_default_profile")[0]
        self._engine.hardware_id = get_or_create_default_profile()

    def _build_engine(self, engine_cls, model_name: str, hardware_id: Optional[str], mode: str,
                      max_context: Optional[int]):
        """The daemon's engine, as the first load and the reload after an Intel GPU's refusal both build it: its model,
        profile, mode and context window, with the daemon's slow-plan consent (`--accept-slow`) and, behind an HTTP
        door, the slow-plan question deferred to the door's 409 (`defer_slow_consent`). The reload built it with its
        name, profile and mode alone, so a daemon started with `--accept-slow` lost that consent after it."""
        kw = {"ssd_stream_budget_mb": self._ssd_stream_budget_mb} if getattr(self, "_ssd_stream_budget_mb", 0) > 0 else {}
        kw.update(getattr(self, "_kv_runtime_kw", None) or {})
        return engine_cls(model_name, hardware_id, mode, max_context=max_context, accept_slow=self._accept_slow, **({'rope_factor': self._rope_factor} if self._rope_factor is not None else {}),
                          defer_slow_consent=(self._http is not None), **kw)

    def _reload_after_intel_refusal(self, exc: BaseException) -> Optional[str]:
        """An Intel GPU's refusal (pytorch/prism/intel_refusal.py: nbxtensor's IntelDeviceError in `exc`'s chain, with a
        result that says the chip cannot do it, naming a device this daemon's profile plans) - called on the engine's
        thread: said by name, recorded, the machine detected again and a NEW engine loaded once on the plan it then
        gets; the refused device's engine is released only once the new one is loaded, so a reload that fails leaves
        the daemon as it was (its error raised: the caller's). Returns the sentence; None when there is no such
        refusal, when the daemon already reloaded after one, or when its profile was given (`--hardware`)."""
        intel_refusal = _branch_door.names("prism", "", "intel_refusal")[0]
        err = intel_refusal.intel_error(exc)
        if err is None or err.result not in intel_refusal.CANNOT or self._intel_refused or not self._auto_hardware:
            return None
        old = self._engine
        devices = intel_refusal.refused_devices(intel_refusal.planned_devices(old.hardware_id), err)
        if not devices:
            return None
        self._intel_refused = True
        said = intel_refusal.sentence(devices, err, "the daemon loads the model again without it.")
        _log.warning(f"[Daemon] {said}")
        intel_refusal.record(devices, f"refused at run time: {err.call}: {err.result}", old.hardware_id)
        new = self._build_engine(type(old), old.model_name, None, old.mode, getattr(old, "max_context", None))
        get_or_create_default_profile = _branch_door.names("prism", "autodetect", "get_or_create_default_profile")[0]
        new.hardware_id = get_or_create_default_profile()
        new.load()
        self._engine = new
        try:
            old.unload()
        except Exception as e:                     # the refused device's engine: its release failing is said, not fatal
            _log.warning(f"[Daemon] releasing the refused device's engine: {e}")
        _log.warning(f"[Daemon] reloaded on {new.hardware_id} after the Intel GPU's refusal")
        return said

    def slow_plan_consent_pending(self):
        return self._engine.slow_plan_consent_pending()

    def grant_slow_consent(self, asked) -> bool:
        """The engine's grant to the pending plan `asked` (`InferenceEngine.grant_slow_consent`), on the engine's thread:
        serialised with the re-plan a request adopts there, so it grants only the plan it was asked about."""
        return self._worker.call(lambda: self._engine.grant_slow_consent(asked), "grant_slow_consent")

    def slow_plan_label(self) -> Optional[str]:
        return self._engine.slow_plan_label()

    def served_package(self):
        """The loaded container the daemon serves (its cache path and runtime defaults), for a route that reads it."""
        return self._engine.package

    def served_name(self) -> str:
        """The one name of the model this daemon serves (the API's model id): the hub name `import` recorded
        beside its cache entry, else (an entry installed before 0.6.3) the entry's name (neurobrix/nbx/names.py), as the
        engine bound it to the artefact it loads (InferenceEngine.one_name)."""
        return self._engine.one_name()

    @property
    def duplex_engine(self):
        """Active InferenceEngine backing duplex WebSocket and half-duplex routes."""
        return self._engine

    def has_duplex_support(self) -> bool:
        """True when the served model declares `flow.duplex` in its container topology."""
        return bool(self._engine.has_duplex_support())

    def call_on_worker(self, fn, name: str = "duplex"):
        """Execute `fn` on the daemon's single inference worker thread."""
        worker = self._worker
        if worker is None:
            raise RuntimeError("ServingDaemon inference worker is not active.")
        return worker.call(fn, name)

    def open_http_door(self) -> Dict[str, Any]:
        """Open the OpenAI-compatible door (serving/openai_api/door.py) on this daemon; its endpoint record."""
        from neurobrix.serving.openai_api.door import HttpDoor, read_api_key
        cfg = self._http or {}
        self._door = HttpDoor(self, host=cfg.get("host"), port=cfg.get("port"),
                              api_key=read_api_key(cfg.get("api_key_file")))
        return self._door.open()

    def _daemonize_unix(self, exit_parent: bool = True) -> bool:
        """
        Unix/macOS: fork to background. Parent waits for ready signal, then exits.
        Child continues execution with stdout/stderr → LOG_PATH.

        Uses a pipe for clean ready signaling (no polling).
        """
        # Create pipe: parent reads, child writes the ready record when model loaded
        read_fd, write_fd = os.pipe()

        pid = os.fork()

        if pid > 0:
            # ── PARENT PROCESS ──
            os.close(write_fd)

            # Wait for child to signal ready (or die)
            _log.debug(f"[Serve] Loading model in background (PID {pid})...")
            _log.debug(f"[Serve] Log: {LOG_PATH}")

            record = wait_ready(_ForkedChild(pid), read_fd=read_fd)
            _raise_if_slow_consent(record)
            ok = _announce(record)
            if exit_parent:
                sys.exit(0 if ok else 1)
            if not ok:
                raise RuntimeError(f"Daemon failed to start: {record.get('error', 'unknown error')}")
            return False

        else:
            # ── CHILD PROCESS (daemon) ──
            os.close(read_fd)
            self._ready_fd = write_fd

            # Detach from terminal (new session)
            os.setsid()

            # Redirect stdout/stderr to log file
            DAEMON_DIR.mkdir(parents=True, exist_ok=True)
            log_fd = os.open(str(LOG_PATH), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.dup2(log_fd, sys.stdout.fileno())
            os.dup2(log_fd, sys.stderr.fileno())
            os.close(log_fd)
            import logging                                   # the daemon's log holds every line
            from neurobrix.cli import LOGGERS, terminal
            terminal.set_level(logging.DEBUG, LOGGERS, tracebacks=True)

            # Redirect stdin from /dev/null
            devnull = os.open(os.devnull, os.O_RDONLY)
            os.dup2(devnull, sys.stdin.fileno())
            os.close(devnull)
            return True

    def _ready_record(self, error: Optional[BaseException] = None) -> Dict[str, Any]:
        """What the launcher learns at start-up, as one record: ready (bound,
        listening, model loaded) with where and what is served, or failed
        with why. The identity part is the one `neurobrix info --json` prints."""
        from neurobrix.serving.engine import daemon_identity
        rec = {"state": "failed" if error is not None else "ready", "pid": os.getpid(),
               "model": self._engine.model_name, **daemon_identity()}
        if error is not None:
            from neurobrix.core.slow_consent import (SLOW_CONSENT_ERROR_CODE, SlowPlanConsentRequired,
                                                     engine_switch_question)
            rec["error"] = f"{type(error).__name__}: {error}"
            # the engine's plan needs the user's consent, or none of its plans fits the card and another engine has
            # the CPU plan: the structured answer, naming that engine and the estimate (the launcher's door decides)
            switch = engine_switch_question(error, self._engine.model_name)
            if switch is not None or isinstance(error, SlowPlanConsentRequired):
                rec["error_code"] = SLOW_CONSENT_ERROR_CODE
                rec["slow_consent"] = (switch or error).to_record()
        else:
            rec["name"] = self._engine.one_name()     # the model's one name, what a user reads
            rec["family"] = self._engine.family or "unknown"
            rec["serving"] = "warm" if self._engine._warm_serving else "cold"
            rec["context"] = self._engine.context_line()
            if self._door is not None:
                rec["http"] = self._door.endpoint()
        return rec

    def _signal_ready(self, record: Dict[str, Any]) -> None:
        """Say the ready record: one stdout line in every run (a launcher that
        reads the child's stdout, e.g. Studio), then the launcher's pipe or
        file when it gave one. A record that cannot be delivered is said in
        the log; the daemon serves on (its clients do not need the launcher)."""
        line = json.dumps(record, separators=(",", ":"))
        print(f"{READY_LINE} {line}", flush=True)      # the launcher's protocol line (stdout), never a log record
        if self._ready_fd is not None:
            fd, self._ready_fd = self._ready_fd, None
            try:
                os.write(fd, (line + "\n").encode())
            except OSError as e:
                _log.debug(f"[Daemon] ready signal not delivered on fd {fd}: {e}")
            finally:
                os.close(fd)
        if self._ready_file is not None:
            path, self._ready_file = Path(self._ready_file), None
            tmp = path.with_name(path.name + ".tmp")
            try:
                tmp.write_text(line + "\n", encoding="utf-8")
                os.replace(tmp, path)   # the launcher never reads half a record
            except OSError as e:
                _log.debug(f"[Daemon] ready signal not delivered to {path}: {e}")

    def _start_serving(self) -> None:
        """Load model, bind socket, enter serve loop."""
        # A fatal signal the interpreter can still report (SIGSEGV, SIGABRT, SIGBUS, SIGILL, SIGFPE) writes every
        # thread's stack to the daemon's log before the process dies: a daemon that dies says where. (A SIGKILL
        # cannot be reported by its victim: `neurobrix stop` names it from the pid file it leaves.)
        import faulthandler
        faulthandler.enable(file=sys.__stderr__, all_threads=True)   # fd 2: the log once daemonized
        # Signal handling (SIGINT works on all platforms, SIGTERM on Unix only)
        signal.signal(signal.SIGINT, self._handle_signal)
        if hasattr(signal, 'SIGTERM'):
            signal.signal(signal.SIGTERM, self._handle_signal)

        # Ensure daemon and socket directories exist (0700 when relocated for AF_UNIX)
        DAEMON_DIR.mkdir(parents=True, exist_ok=True)
        PID_PATH.parent.mkdir(parents=True, exist_ok=True)
        INSTANCE.ensure_socket_dir()

        # Clean stale socket (Unix only - TCP has no file)
        if SOCKET_PATH is not None and SOCKET_PATH.exists():
            SOCKET_PATH.unlink()

        # Write PID (and its kernel start time beside it, before PID_PATH appears, so `stop` can prove
        # a loading daemon before its socket exists without ever waiting on or signalling a reused PID).
        from neurobrix.serving.client import DaemonClient
        my_pid = os.getpid()
        started_path = PID_PATH.with_suffix(".started")
        my_started = DaemonClient.process_started(my_pid)
        if my_started is not None:
            started_path.write_text(my_started, encoding="utf-8")
        elif started_path.exists():
            started_path.unlink()
        PID_PATH.write_text(str(my_pid), encoding="utf-8")

        stopped: Optional[StoppedWhileLoading] = None
        try:
            # The profile of this process's visible devices, resolved HERE (after a fork): see _resolve_hardware.
            self._resolve_hardware()
            # Load model (weights to VRAM) - on the inference worker, the thread
            # every later engine call of this daemon runs on.
            self._load_unless_stopped()

            # Bind socket - platform-adaptive
            server_socket = socket.socket(IPC_FAMILY, socket.SOCK_STREAM)
            if IS_WINDOWS:
                # Allow port reuse on Windows (prevents "address already in use" after crash)
                server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            _bind(server_socket, INSTANCE.bind_address())
            # A named Windows instance took the port the OS handed out: record
            # it where its clients read it (Studio request 8).
            INSTANCE.record_bound_port(server_socket)
            server_socket.listen(self._settings["listen_backlog"])
            if self._http is not None:
                self.open_http_door()

            self._signal_ready(self._ready_record())

            _log.debug(f"[Daemon] Listening on {INSTANCE.endpoint()}")
            _log.debug(f"[Daemon] Idle timeout: {self._idle_timeout}s")

            self.serve(server_socket)

        except StoppedWhileLoading as stop:
            stopped = stop
            self._signal_ready(self._ready_record(stop))

        except Exception as e:
            self._signal_ready(self._ready_record(e))
            raise

        finally:
            self._cleanup()

        if stopped is not None:
            # The abandoned load still runs on the worker thread: the process ends here, its log flushed, without the
            # interpreter's exit handlers, which would run beside that load (the same exit as a forked child's).
            _log.debug(f"[Daemon] {stopped}: the load is abandoned, the process ends")
            self._watchdog_exit_fn(self._close_forked_child(128 + stopped.signum))

    def _load_unless_stopped(self) -> None:
        """Load the model on the inference worker, the main thread waiting with the signal handler armed to raise
        StoppedWhileLoading into that wait (`_loading`); a signal received before the wait opens or after it closes is
        raised here. The wait is the only code the handler interrupts, so nothing the main thread writes is cut."""
        self._raise_if_stopped()
        self._loading = True
        try:
            try:
                self._worker.call(self._engine.load, "load")
            except Exception as exc:               # an Intel GPU's refusal at load: said, then loaded on the CPU plan
                if self._worker.call(functools.partial(self._reload_after_intel_refusal, exc), "reload") is None:
                    raise
        finally:
            self._loading = False
        self._raise_if_stopped()

    def _raise_if_stopped(self) -> None:
        if self._stop_signal is not None:
            raise StoppedWhileLoading(self._stop_signal)

    # ------------------------------------------------------------------
    # The accept loop: it only accepts, every connection gets its thread.
    # ------------------------------------------------------------------
    def serve(self, server_socket: socket.socket) -> None:
        """Serve on a bound, listening socket until shutdown, a signal or the
        idle timeout. The daemon calls it after loading; a test calls it on a
        socket of its own with a fake engine."""
        self._server_socket = server_socket
        self._last_activity = time.monotonic()
        self._server_socket.settimeout(self._accept_timeout())
        self._running = self._stop_signal is None      # a signal received before the listener is not undone here
        self._serve_loop()

    def _idle_for(self) -> float:
        """Seconds since the daemon was last active (0 while a client or op is active)."""
        if self._open_connections() or self._ops.live():
            return 0.0
        idle = max(0.0, time.monotonic() - self._last_activity)
        if self._door is not None:
            return min(idle, self._door.idle_for())
        return idle

    def _accept_timeout(self) -> float:
        """Next socket accept timeout: wake for keep-alive unload before idle shutdown."""
        if self._keep_alive is None or self._keep_alive <= 0.0:
            return self._idle_timeout
        idle = self._idle_for()
        until_shutdown = max(0.01, self._idle_timeout - idle)
        if getattr(self._engine, "is_loaded", True):
            until_unload = max(0.01, self._keep_alive - idle)
            return min(until_shutdown, until_unload)
        return until_shutdown

    def _schedule_idle_unload(self) -> None:
        """Submit a single idle-unload job on the inference worker thread."""
        if self._unload_pending or not getattr(self._engine, "is_loaded", True):
            return
        self._unload_pending = True

        def _unload_if_still_idle() -> None:
            try:
                if (self._running
                        and self._keep_alive is not None
                        and self._keep_alive > 0.0
                        and getattr(self._engine, "is_loaded", True)
                        and self._idle_for() >= self._keep_alive):
                    self._unload_weights(f"idle {self._keep_alive}s")
            finally:
                self._unload_pending = False

        self._worker.submit(_unload_if_still_idle, name="keep-alive-unload")

    def _on_accept_timeout(self) -> bool:
        """Handle an accept() timeout; return True when the daemon should shut down."""
        if self._open_connections():
            return False   # a client is connected (maybe generating): not idle
        idle = self._idle_for()
        if idle >= self._idle_timeout:
            _log.debug(f"[Daemon] Idle timeout ({self._idle_timeout}s) - shutting down")
            return True
        if self._keep_alive is not None and self._keep_alive > 0.0 and idle >= self._keep_alive:
            self._schedule_idle_unload()
        return False

    def _serve_loop(self) -> None:
        """Accept connections; hand each to its own thread."""
        while self._running:
            self._server_socket.settimeout(self._accept_timeout())
            try:
                conn, _ = self._server_socket.accept()
            except socket.timeout:
                if self._on_accept_timeout():
                    break
                continue
            except OSError:
                if self._running:
                    _log.debug("[Daemon] Socket error")
                break
            if not self._running:
                conn.close()
                break
            thread = threading.Thread(target=self._serve_connection, args=(conn,),
                                      name="nbx-conn", daemon=True)
            with self._conn_lock:
                self._connections[conn] = thread
            thread.start()
        self._running = False
        # The loop owns its listener and closes it only once it has left
        # accept(): closed from another thread, a macOS listener drops the
        # queued wake connection and leaves accept() blocked for good.
        try:
            self._server_socket.close()
        except OSError as e:
            _log.debug(f"[Daemon] Listener close: {e}")
        self._drain()

    def _open_connections(self) -> int:
        with self._conn_lock:
            return len(self._connections)

    def _drain(self) -> None:
        """At exit: stop what still runs, let the connection threads deliver
        the replies of the work they stopped, then close every connection."""
        self._ops.stop_all("shutdown")
        deadline = time.monotonic() + self._settings["drain_timeout_s"]
        if not self._worker.idle.wait(self._settings["drain_timeout_s"]):
            _log.debug("[Daemon] A generation did not stop within drain_timeout_s - exiting beside it")
        with self._conn_lock:
            items = list(self._connections.items())
        for conn, _ in items:
            try:
                conn.shutdown(socket.SHUT_RD)   # unblocks a thread waiting for its next request
            except OSError as e:
                _log.debug(f"[Daemon] Connection already closed at drain: {e}")
        for _, thread in items:
            thread.join(max(0.0, deadline - time.monotonic()))

    # ------------------------------------------------------------------
    # One connection.
    # ------------------------------------------------------------------
    def _serve_connection(self, conn: socket.socket) -> None:
        try:
            self._handle_connection(conn)
        except OSError as e:
            # The client went away while we wrote to or read from it.
            _log.debug(f"[Daemon] Connection lost: {e}")
        except Exception as e:
            _log.debug(f"[Daemon] Connection error: {e}")
            traceback.print_exc()
        finally:
            self._last_activity = time.monotonic()
            with self._conn_lock:
                self._connections.pop(conn, None)
            conn.close()

    def _handle_connection(self, conn: socket.socket) -> None:
        """Serve one client connection (may carry multiple requests, in order)."""
        conn.settimeout(None)  # No timeout on established connections
        from neurobrix.core.runtime.phase_trace import mark as _phase_mark

        while self._running:
            try:
                request = recv_message(conn)
            except MalformedFrame as e:
                send_message(conn, make_response(error=f"malformed frame: {e}"))
                if not e.resync:
                    return   # no frame boundary left to trust: close
                continue
            if request is None:
                break  # Client disconnected

            refused = version_refusal(request)
            if refused is not None:
                send_message(conn, make_response(error=refused))
                return   # a client of another protocol: told why, then closed

            method = request.get("method", "")
            _phase_mark(f"server.recv.{method or '?'}")
            response = self._dispatch(request, conn)
            send_message(conn, response)
            _phase_mark("server.sent")

            if method == "shutdown" and "result" in response:
                self._close_listener()
                break

    # ------------------------------------------------------------------
    # Dispatch.
    # ------------------------------------------------------------------
    def _dispatch(self, request: Dict[str, Any], conn: socket.socket) -> Dict[str, Any]:
        """Dispatch one request. Work methods become operations under the
        inference lock; control methods never wait on a running generation.

        `conn` is the client connection - used by work requests to push
        per-token stream events ahead of the final response on the same
        length-prefixed wire, and to notice a client that vanished."""
        method = request.get("method", "")
        params = request.get("params", {})
        if params is None:
            params = {}
        if not isinstance(method, str) or not isinstance(params, dict):
            return make_response(
                error=f"malformed request: `method` must be a string and `params` an object, "
                      f"got {type(method).__name__} and {type(params).__name__}")

        if method in WORK_METHODS:
            return self._run_work(method, params, request.get("op_id"), conn)

        try:
            if method == "status":
                extra = {"http": self._door.endpoint()} if self._door is not None else {}
                if self._keep_alive is not None:
                    extra["keep_alive"] = self._keep_alive
                return make_response({**self._engine.get_status(), **extra,
                                      "operations": self._ops.live()})

            elif method == "cancel":
                return self._cancel(params)

            elif method == "template":
                return make_response({"text": self._engine.chat_template_text()})

            elif method == "new_chat":
                self._worker.call(self._engine.new_conversation, "new_chat")
                return make_response({"status": "ok"})

            elif method == "shutdown":
                return self._shutdown()

            else:
                return make_response(error=f"Unknown method: {method}")

        except Exception as e:
            traceback.print_exc()
            return make_response(error=str(e))

    # -- work -------------------------------------------------------------
    def _run_work(self, method: str, params: Dict[str, Any], requested_id,
                  conn: socket.socket) -> Dict[str, Any]:
        """One work request of the socket door: an operation run on the worker,
        its stream events sent on `conn` as they come, then its reply."""
        stream = method == "generate" and bool(params.pop("stream", False))
        # the request's consent to a slow plan (`--accept-slow`): this request's only, carried on its operation - the
        # plan a re-plan after a device out-of-memory gives it then runs (`Replan.consented`); never the daemon's grant
        accept_slow = params.pop("accept_slow", False) is True
        deliver = None
        try:
            op = self._ops.open(method, requested_id)
        except ValueError as e:
            return make_response(error=f"refused: {e}")
        op.accept_slow = accept_slow
        if stream:
            deliver = stream_listener(conn, self._engine, op.op_id,
                                      on_send_failure=lambda e: self._orphan(op, e),
                                      chat_mode=params.get("chat_mode"))
        watcher = threading.Thread(target=self._watch_client, args=(conn, op),
                                   name=f"nbx-watch-{op.op_id}", daemon=True)
        watcher.start()
        steps = None
        if self.batches_requests() and method in ("generate", "complete") and self._engine.batchable(method, params):
            steps = functools.partial(self._call_engine_steps, method, dict(params))
        state, result = self.run_operation(op, Work(lambda: self._call_engine(method, params), steps),
                                           deliver, prefix_key=request_prefix_key(method, params))
        return self._work_reply(op, state, result)

    def run_operation(self, op: Operation, work, deliver=None, *, prefix_key: Optional[PrefixKey] = None, hear=None):
        """Run `work` (a zero-argument engine call) for the open operation `op`
        on the inference worker, behind every job queued before it; returns
        `(state, result)` - state None when the operation was stopped while it
        waited and never ran. Shared by both doors.

        `deliver(step, n, token_id, done)`, when given, is called on THIS
        (the connection's) thread for every per-token event, in order, while
        the work runs: the worker only queues the event, it never blocks on a
        client. `hear(samples)`, when given, is called the same way for each piece of the request's sound as it is made
        (`decode_progress.hearing`). The stop seam (`decode_stop`) and the step listener
        (`decode_progress`) are thread-local: they are bound on the worker,
        around the call.

        A `work` that carries `steps` (a `Work`: the same request as a factory of its units, `engine.batchable`) is, with
        `--max-concurrent` above 1, submitted as stepped work and interleaved with the other live requests
        (serving/operation_run.py); at 1 `work` runs as always."""
        run = OperationRun(Seams(self._ops, lambda: self._engine, self._ensure_loaded, self._check_sticky_fault,
                                 self._reload_after_intel_refusal, self._unload_weights, self._keep_alive == 0.0,
                                 self._touched), op, deliver, hear)
        steps = getattr(work, "steps", None)
        if steps is not None and self._worker.max_concurrent > 1:
            job = self._worker.submit_stepped(run.stepped(steps), name=op.op_id, prefix_key=prefix_key)
        else:
            job = self._worker.submit(lambda: run.whole(work), name=op.op_id, prefix_key=prefix_key)
        return run.deliver_until_end(job)

    def _watch_client(self, conn: socket.socket, op: Operation) -> None:
        """While `op` runs, notice a client that vanished (its connection
        closed or reset) and orphan the operation. Data from a live client
        (a pipelined next request) ends the watch: the client is there."""
        poll = self._settings["orphan_poll_s"]
        while not op.done.is_set():
            try:
                readable, _, _ = select.select([conn], [], [], poll)
                if not readable:
                    continue
                if conn.recv(1, socket.MSG_PEEK) == b"":
                    self._orphan(op, "connection closed")
                return
            except (OSError, ValueError) as e:
                # ValueError: the socket was closed under us (fd -1).
                self._orphan(op, e)
                return

    def _orphan(self, op: Operation, why) -> None:
        _, prior = self._ops.request_stop(op.op_id, "orphan")
        if prior is None:
            _log.debug(f"[Daemon] Client of {op.op_id} vanished ({why}) - stopping it at the next token")

    def _call_engine(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if method == "generate":
            output_path = params.pop("output_path", None)
            as_made = params.pop("as_made", None) and output_path
            with (
                written_as_made(
                    output_path,
                    self._engine.package.topology,
                    self._engine.package.defaults,
                    model=self._engine.package.manifest.get("model_name") or "",
                )
                if as_made else contextlib.nullcontext()
            ):
                result = self._engine.generate(**params)
            # For binary-output families (image, video, tts wav): save the
            # tensor to disk and return the path instead of raw tensors.
            # Text families (llm, vlm, multimodal-text, stt, audio_llm) put
            # the answer directly in the JSON response.
            from neurobrix.core.runtime.output_dispatch import get_output_format
            fmt = get_output_format(self._engine.family)   # an unknown family is refused by name, never read as text
            if output_path and fmt != "txt" and "outputs" in result:
                # The request mode rides to save_output - multimodal-
                # strict families resolve their extension from it.
                saved = self._engine.save_output(
                    result["outputs"], output_path,
                    mode=params.get("mode"),
                    orig_hw=result.pop("_upscale_orig_hw", None))
                result.pop("outputs", None)
                result["output_path"] = saved
            elif output_path and fmt == "mode_dependent" and "text" in result:
                # a model of several modes that answered in text: its file, as the cold run writes it
                from neurobrix.core.runtime.output_dispatch import save_text
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                result["output_path"] = save_text({"global.transcription": result["text"]}, output_path, None)
            elif output_path and fmt == "json":
                # an embedding answer is already plain data: written as the cold run writes it (save_embeddings' file)
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                Path(output_path).write_text(json.dumps(result), encoding="utf-8")
                result["output_path"] = output_path
            elif "outputs" in result:
                # Can't serialize raw tensors - drop them
                result.pop("outputs", None)
            return result

        if method == "chat":
            message = params.get("message", "")
            kwargs = {k: v for k, v in params.items() if k != "message"}
            text = self._engine.chat(message, **kwargs)
            session = self._engine._session
            # `summarized`: whether this turn compacted the conversation before the ceiling (serving/session.py), and
            # `compaction` what it did (the messages the model's summary replaced, the summary): announced, never silent
            compaction = session.last_compaction if session is not None else None
            notes = getattr(self._engine, "last_chat_notes", None) or []
            return {"text": text, "context": session.get_context_info() if session is not None else {},
                    "summarized": compaction is not None, "compaction": compaction,
                    **({"note": "; ".join(notes)} if notes else {})}

        # complete
        messages = params.get("messages") or []
        tools = params.get("tools")
        kwargs = {k: v for k, v in params.items() if k not in ("messages", "tools")}
        return {"text": self._engine.complete(messages, tools=tools, **kwargs)}

    def _touched(self) -> None:
        self._last_activity = time.monotonic()

    def batches_requests(self) -> bool:
        """Whether requests may interleave: `--max-concurrent` above 1, and a daemon that keeps its weights between
        requests (keep-alive 0 unloads them after each one)."""
        return self._max_concurrent > 1 and self._keep_alive != 0.0

    def _call_engine_steps(self, method: str, params: Dict[str, Any]):
        """`_call_engine` of a `generate` or `complete` request as its units: the same answer (text families only: the
        text is in the reply, no output file)."""
        if method == "generate":
            params.pop("output_path", None)
            result = yield from self._engine.generate_steps(**params)
            result.pop("outputs", None)
            return result
        messages = params.get("messages") or []
        tools = params.get("tools")
        kwargs = {k: v for k, v in params.items() if k not in ("messages", "tools")}
        reply = yield from self._engine.complete_turn_steps(messages, tools=tools, **kwargs)
        return {"text": reply["text"]}

    def _work_reply(self, op: Operation, state: Optional[str], result) -> Dict[str, Any]:
        snap = self._ops.snapshot(op)
        if snap["state"] == "failed":
            return make_response(error=snap.get("detail") or "failed", op_id=op.op_id)
        out = dict(result or {})
        out["op_id"] = op.op_id
        out["status"] = snap["state"]
        if snap["state"] != "completed":
            # cancelled / orphaned / stopped: what was produced before the stop
            out["steps"] = snap["steps"]
            if snap.get("detail"):
                out["detail"] = snap["detail"]
        return make_response(out, op_id=op.op_id)

    # -- control ----------------------------------------------------------
    def _cancel(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """`cancel {op_id}`. Every outcome is named - none is a silent ok:

          cancelled          this request stopped it; its decode loop returned
                             and the devices were synced before this reply
          already_cancelled  an earlier cancel stopped (or is stopping) it
          already_finished   it ended on its own, or was orphaned/stopped/failed;
                             `state` says which
          unknown_op         no operation has (or still remembers) this id
          cancel_pending     the stop is set but the loop did not return within
                             serving.cancel_ack_timeout_s - NOT a confirmation
        """
        op_id = params.get("op_id")
        if not isinstance(op_id, str) or not op_id:
            return make_response(error=f"cancel needs params.op_id (a non-empty string), got {op_id!r}")
        op, prior = self._ops.request_stop(op_id, "cancel")
        if prior == "unknown":
            return make_response({"outcome": "unknown_op", "op_id": op_id})
        if prior != "finished":
            if not op.done.wait(self._settings["cancel_ack_timeout_s"]):
                snap = self._ops.snapshot(op)
                return make_response({"outcome": "cancel_pending", "op_id": op_id,
                                      "state": snap["state"], "steps": snap["steps"]})
        snap = self._ops.snapshot(op)
        if snap["state"] == "cancelled":
            outcome = "cancelled" if prior is None else "already_cancelled"
        else:
            outcome = "already_finished"
        return make_response({"outcome": outcome, "op_id": op_id,
                              "state": snap["state"], "steps": snap["steps"]})

    def _shutdown(self) -> Dict[str, Any]:
        """Stop every running operation (`stopped`), wait for it to return,
        then close the engine's stores on the inference worker. The listener
        closes once this reply is sent, and the process ends: its end gives the
        card back whole. A release component by component collected the whole
        process once per component, longer than the client waits for this reply,
        and the daemon was killed while it answered."""
        self._running = False
        for op in self._ops.stop_all("shutdown"):
            op.done.wait(self._settings["cancel_ack_timeout_s"])
        job = self._worker.submit(self._engine.close, "close")
        if not job.done.wait(self._settings["cancel_ack_timeout_s"]):
            self._close_listener()
            return make_response(error="shutdown: the running generation did not stop within "
                                       "serving.cancel_ack_timeout_s; the daemon exits without closing its stores")
        job.outcome()
        return make_response({"status": "ok"})

    def _close_listener(self) -> None:
        """Stop the accept loop from any thread. Closing a listening socket
        does NOT wake an `accept()` blocked in another thread (Linux, macOS),
        and on macOS a close right after the wake connection drops that
        connection from the queue, so `accept()` never returns (seen 2026-10-11
        on the M4: every second daemon of a test run hung). So this only wakes
        the loop, by one connection to its own address; the loop sees
        `_running` False, leaves, and closes its listener itself."""
        self._running = False
        sock = self._server_socket
        if sock is None:
            return
        try:
            addr = sock.getsockname()
            with socket.socket(sock.family, socket.SOCK_STREAM) as wake:
                wake.settimeout(self._settings["drain_timeout_s"])
                wake.connect(addr)
        except OSError as e:
            _log.debug(f"[Daemon] Listener already closed or unreachable at wake: {e}")

    def _handle_signal(self, signum, frame):
        """Shutdown on SIGTERM/SIGINT: while serving, the operations stop and the accept loop ends; while loading, the
        main thread's wait on the load is interrupted (StoppedWhileLoading) and the process ends."""
        sig_name = signal.Signals(signum).name
        _log.debug(f"[Daemon] Received {sig_name} - shutting down")
        self._stop_signal = signum
        if self._loading:
            raise StoppedWhileLoading(signum)
        self._ops.stop_all("shutdown")
        # Close server socket to unblock accept()
        self._close_listener()

    def _ensure_loaded(self) -> None:
        """Transparently reload weights on the inference worker if previously unloaded for keep-alive."""
        if not getattr(self._engine, "is_loaded", True):
            _log.info("[Daemon] Reloading model weights after keep-alive idle unload...")
            self._engine.load()

    def _unload_weights(self, reason: str) -> None:
        """Unload model weights on the inference worker so VRAM returns to ~0 MiB."""
        if not getattr(self._engine, "is_loaded", True):
            return
        _log.info(f"[Daemon] Unloading model weights from VRAM ({reason})")
        try:
            self._engine.unload()
        except Exception as e:
            traceback.print_exc()
            self._check_sticky_fault(e)
            _log.warning(f"[Daemon] Idle VRAM unload failed ({reason}): {e}")

    def _cleanup_files_for_abort(self) -> None:
        """Best-effort removal of daemon IPC/PID/ready files prior to watchdog os._exit(1)."""
        paths = list(INSTANCE.instance_files()) + [PID_PATH.with_suffix(".started")]
        if self._ready_file is not None:
            paths.append(Path(self._ready_file))
        for f in paths:
            try:
                if f.exists():
                    f.unlink()
            except OSError:
                pass

    def _check_sticky_fault(self, exc: BaseException) -> bool:
        """Abort immediately via watchdog on unrecoverable sticky GPU faults."""
        return abort_on_sticky_fault(
            exc,
            cleanup_fn=self._cleanup_files_for_abort,
            exit_fn=self._watchdog_exit_fn,
        )

    def _cleanup(self) -> None:
        """Clean up socket and PID files."""
        if self._server_socket is not None:
            try:
                self._server_socket.close()
            except OSError as e:
                _log.debug(f"[Daemon] Listener close: {e}")

        # The instance's files: socket (Unix), pid, port (named Windows instance)
        for f in list(INSTANCE.instance_files()) + [PID_PATH.with_suffix(".started")]:
            if f.exists():
                try:
                    f.unlink()
                except OSError as e:
                    _log.debug(f"[Daemon] Could not remove {f}: {e}")

        if self._door is not None:
            try:
                self._door.close()
            except OSError as e:
                _log.debug(f"[Daemon] HTTP door close: {e}")
        self._worker.stop()
        _log.debug("[Daemon] Cleaned up")


def _bind(sock, address) -> None:
    """Bind the daemon's socket; a Unix socket path longer than the OS's AF_UNIX address holds (sun_path, sys/un.h:
    104 bytes on macOS, 108 on Linux) is refused naming the path and what to change, not left as Python's raw error."""
    try:
        sock.bind(address)
    except OSError as e:
        if "path too long" not in str(e):
            raise
        raise RuntimeError(f"the daemon's socket path is {len(str(address).encode())} bytes ({address}), longer than "
                           f"this operating system's AF_UNIX addresses hold ({e}): set NEUROBRIX_HOME to a shorter "
                           f"directory") from e


class _ForkedChild:
    """The `poll()` of a forked child, so `wait_ready` reads its exit code."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: Optional[int] = None

    def poll(self) -> Optional[int]:
        if self.returncode is None:
            done, status = os.waitpid(self.pid, os.WNOHANG)
            if done:
                self.returncode = os.waitstatus_to_exitcode(status)
        return self.returncode

    def wait(self) -> int:
        if self.returncode is None:
            self.returncode = os.waitstatus_to_exitcode(os.waitpid(self.pid, 0)[1])
        return self.returncode


def wait_ready(proc, read_fd: Optional[int] = None, ready_file=None,
               poll_s: Optional[float] = None, unlink: bool = True) -> Dict[str, Any]:
    """The launcher's side: the daemon's ready record, or a failed record
    naming the exit code of a child that ended without one.

    With `read_fd` (POSIX) it blocks on the pipe the child inherited: no
    sleep, no deadline - the child's exit closes the pipe. With `ready_file`
    (Windows) it watches the file every `poll_s` until the file appears or
    the child exits; the file is removed once read."""
    if read_fd is not None:
        with os.fdopen(read_fd, "r", encoding="utf-8") as pipe:
            line = pipe.readline()
        if line.strip():
            return json.loads(line)
        code = proc.wait()
    else:
        path = Path(ready_file)
        if poll_s is None:
            poll_s = serving_settings()["ready_poll_s"]
        while True:
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                if unlink:
                    path.unlink()
                return record
            code = proc.poll()
            if code is not None:
                if path.exists():
                    continue   # written just before the exit: read it
                break
            time.sleep(poll_s)
    from neurobrix.core.slow_consent import EXIT_SLOW_PLAN_CONSENT_REQUIRED, SLOW_CONSENT_ERROR_CODE
    rec = {"state": "failed", "pid": proc.pid, "exit_code": code,
           "error": f"the daemon process exited with code {code} before it was ready; see {LOG_PATH}"}
    if code == EXIT_SLOW_PLAN_CONSENT_REQUIRED:
        rec["error_code"] = SLOW_CONSENT_ERROR_CODE
    return rec


def _raise_if_slow_consent(record: Dict[str, Any]) -> None:
    """Propagate a child daemon slow-plan consent refusal to the parent CLI process."""
    from neurobrix.core.slow_consent import SLOW_CONSENT_ERROR_CODE, SlowPlanConsentRequired
    if record.get("error_code") != SLOW_CONSENT_ERROR_CODE:
        return
    payload = record.get("slow_consent")
    if isinstance(payload, dict):
        raise SlowPlanConsentRequired.from_record(payload)
    raise SlowPlanConsentRequired.from_record({"model": record.get("model") or "model"})


def _announce(record: Dict[str, Any]) -> bool:
    """What `neurobrix serve` says once its background daemon answered: one line."""
    if record.get("state") != "ready":
        _log.error(f"Error: the daemon did not start: {record.get('error')}")
        return False
    _log.info(f"Serving {record['name']} ({record['family']}, {record['serving']} serving) - neurobrix chat to talk, "
              f"neurobrix stop to end.")
    if record.get("context"):
        _log.info(record["context"])
    if record.get("http"):
        _log.info(f"OpenAI-compatible API: {record['http']['base_url']}")
    return True
