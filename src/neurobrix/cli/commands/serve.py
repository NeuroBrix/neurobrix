"""
neurobrix serve - Start persistent model serving daemon.

Loads model weights into VRAM once, keeps them warm.
Runs in background by default - terminal returns immediately after model loads.

Usage:
    neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --hardware v100-32g
    neurobrix serve --model deepseek-ai/deepseek-moe-16b-chat --hardware c4140-4xv100-custom-nvlink
    neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --hardware v100-32g --foreground
"""

import logging
import sys

log = logging.getLogger(__name__)


def _selected_serve_mode(args) -> tuple[str, str | None]:
    """Return `(mode, default_note)` from CLI flags without logging or probing runtime availability."""
    from neurobrix.core.runtime import engines

    flags = [
        getattr(args, 'compiled', False),
        getattr(args, 'sequential', False),
        getattr(args, 'triton', False),
        getattr(args, 'triton_sequential', False),
    ]
    if sum(bool(f) for f in flags) > 1:
        from neurobrix.cli.engine_choice import ONE_MODE_ONLY
        log.error(ONE_MODE_ONLY)
        sys.exit(1)
    if getattr(args, 'sequential', False):
        return "sequential", None
    if getattr(args, 'triton_sequential', False):
        return "triton_sequential", None
    if getattr(args, 'triton', False):
        return "triton", None
    if getattr(args, 'compiled', False):
        return "compiled", None
    return engines.default_mode()


def _resolve_serve_mode(args) -> str:
    """Resolve and validate the execution mode for `neurobrix serve`."""
    from neurobrix.core.runtime import engines

    mode, said = _selected_serve_mode(args)
    if said:
        log.info(f"[Serve] {said}")
    if mode in engines.TRITON_MODES and not engines.gpu_in_sight():
        # the CPU-only case the gate exists for; with a GPU in sight nothing touches a GPU runtime before the daemon's fork
        from neurobrix.cli.engine_choice import triton_backend_refusal
        refusal = triton_backend_refusal()
        if refusal is not None:
            log.error(f"Error: {refusal}")
            sys.exit(1)
    try:
        engines.require_engine(mode)
    except (engines.PyTorchBranchNotInstalledError, engines.TritonBranchNotInstalledError,
            engines.CensusShadowNotCoveredError) as exc:
        log.error(f"Error: {exc}")
        sys.exit(1)
    return mode


_STOP_POLL_S = 0.2
_REAP_REPORT_INTERVAL_S = 5.0


def _shutdown_ack_timeout_s(settings: dict) -> float:
    """Socket timeout for `shutdown`: `server._shutdown` waits at most twice `cancel_ack_timeout_s`
    (stopping running operations, then closing stores on the worker) plus `drain_timeout_s`."""
    return 2.0 * float(settings["cancel_ack_timeout_s"]) + float(settings["drain_timeout_s"])


def _wait_daemon_files_removed(timeout_s: float) -> bool:
    """Poll until the daemon has removed its instance files (`not DaemonClient.is_running()`)
    or `timeout_s` elapses."""
    import time
    from neurobrix.serving.client import DaemonClient

    deadline = time.monotonic() + timeout_s
    while True:
        if not DaemonClient.is_running():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_STOP_POLL_S)


def _wait_process_reaped(
    pid,
    started,
    *,
    quiet: bool,
    phase: str,
) -> bool:
    """Wait without a fixed cap for process `pid` to exit after the daemon closed its endpoint
    (`phase="acknowledged"`), after a loading daemon received SIGTERM (`phase="loading"`), or
    after SIGKILL (`phase="killed"`). Emits periodic status lines while waiting and handles Ctrl-C
    honestly without ever sending a signal."""
    import time
    from neurobrix.serving.client import DaemonClient

    if pid is None:
        return True
    start = time.monotonic()
    next_report = start + _REAP_REPORT_INTERVAL_S
    try:
        while DaemonClient.process_alive(pid, started):
            now = time.monotonic()
            if not quiet and now >= next_report:
                elapsed = now - start
                if phase == "killed":
                    print(
                        f"Waiting for the operating system to finish releasing the killed daemon's memory "
                        f"(PID {pid}, {elapsed:.0f} s)...",
                        flush=True,
                    )
                elif phase == "loading":
                    print(
                        f"Waiting for the loading serving daemon (PID {pid}) to exit ({elapsed:.0f} s)...",
                        flush=True,
                    )
                else:
                    print(
                        f"Waiting for the serving daemon (PID {pid}) to release its memory ({elapsed:.0f} s)...",
                        flush=True,
                    )
                while next_report <= now:
                    next_report += _REAP_REPORT_INTERVAL_S
            time.sleep(_STOP_POLL_S)
    except KeyboardInterrupt:
        if not quiet:
            if phase == "killed":
                print(
                    f"The daemon (PID {pid}) received SIGKILL; the operating system is still releasing its memory.",
                    flush=True,
                )
            elif phase == "loading":
                print(
                    f"The loading serving daemon (PID {pid}) received SIGTERM and is still exiting.",
                    flush=True,
                )
            else:
                print(
                    f"The serving daemon (PID {pid}) has closed its endpoint and is still releasing its memory "
                    f"in the background.",
                    flush=True,
                )
        return False
    return True


def _send_socket_shutdown() -> bool:
    """Request a clean socket shutdown from the running daemon."""
    from neurobrix.serving.client import DaemonClient
    from neurobrix.serving.operations import serving_settings

    ack_timeout_s = _shutdown_ack_timeout_s(serving_settings())
    client = DaemonClient()
    try:
        client.connect()
        sock = getattr(client, "_sock", None)
        if sock is not None:
            sock.settimeout(ack_timeout_s)
        client.shutdown()
        return True
    except Exception:
        return False
    finally:
        client.close()


def query_running_daemon() -> dict:
    """Return status dict of the running serving daemon, or empty dict on error."""
    from neurobrix.serving.client import DaemonClient

    try:
        client = DaemonClient()
        client.connect()
        st = client.status()
        client.close()
        return st if isinstance(st, dict) else {}
    except Exception:
        return {}


_query_running_daemon = query_running_daemon


def _resolve_serve_timeout(args) -> int:
    """Resolve `serve` idle timeout: explicit `--timeout` (positive int), else configured `idle_timeout_s`."""
    from neurobrix.core import settings as _settings
    raw_timeout = getattr(args, 'timeout', None)
    if raw_timeout is not None:
        if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, int) or raw_timeout <= 0:
            log.error(f"Error: --timeout must be a positive integer (seconds), got {raw_timeout!r}")
            sys.exit(1)
        return raw_timeout
    try:
        return _settings.get("idle_timeout_s")
    except _settings.SettingRefused as exc:
        log.error(f"Error: {exc}")
        sys.exit(1)


def _start_with_slow_consent(build_daemon, start_daemon, *, accept_slow: bool) -> None:
    """Start a daemon, prompting on an interactive TTY or exiting 75 if slow consent is needed."""
    from neurobrix.cli.slow_consent import SlowPlanConsentRequired, enforce_cli_slow_consent

    try:
        start_daemon(build_daemon(accept_slow))
    except SlowPlanConsentRequired as exc:
        if exc.engine:
            raise           # another engine's plan: this process runs one branch, its door starts another (offer_the_cpu_plan)
        enforce_cli_slow_consent(exc.model, exc.assessment, accept_slow=False)
        start_daemon(build_daemon(True))


def _ends_the_process_it_served_in() -> list:
    """The list a foreground `serve` puts its daemon in once it has served and stopped: that daemon then ends the process
    as the last exit handler. Handlers run last-in first-out: called before the engine's libraries are loaded, so theirs
    run first. A daemon that never served is not in it, and the process ends as any other."""
    import atexit
    served: list = []
    atexit.register(lambda: served and served[0].end_process())
    return served


def cmd_serve(args):
    """Start the serving daemon."""
    foreground = getattr(args, 'foreground', False)
    served = _ends_the_process_it_served_in() if foreground else []
    from neurobrix.serving.client import DaemonClient
    from neurobrix.serving.server import ServingDaemon, validate_keep_alive

    # Check if already running
    from neurobrix.cli.utils import resolve_model_arg
    args.model = resolve_model_arg(args.model)

    if DaemonClient.is_running():
        pid = DaemonClient.get_pid()
        log.error(f"Error: a daemon is already running (PID {pid}): neurobrix chat talks to it, neurobrix stop ends it")
        sys.exit(1)

    mode = _resolve_serve_mode(args)

    timeout = _resolve_serve_timeout(args)
    from neurobrix.core.state.price import validate_max_context
    try:
        max_context = validate_max_context(getattr(args, 'max_context', None))
        keep_alive = validate_keep_alive(getattr(args, 'keep_alive', None))
    except ValueError as exc:
        log.error(f"Error: {exc}")
        sys.exit(1)

    # Resolve hardware: explicit profile or auto-detect
    # The default profile is resolved by the DAEMON, in its own process (ServingDaemon._resolve_hardware): its
    # detection initialises the CUDA driver, and a CUDA context created before the fork of a background daemon is
    # unusable in the child (CUDA error: initialization error; the plan then fell to cpu_execution, measured
    # 2026-11-08 on card 0). Same profile, resolved where it is used.
    hardware_id = args.hardware or None

    log.debug(f"[Serve] {args.model} | hardware {hardware_id if args.hardware else 'auto-detect'} | mode {mode} | "
              f"idle timeout {timeout}s")

    http = None
    _http_flags = [f for f, v in (("--http-host", getattr(args, 'http_host', None)),
                                  ("--http-port", getattr(args, 'http_port', None)),
                                  ("--api-key-file", getattr(args, 'api_key_file', None))) if v is not None]
    if getattr(args, 'http', False):
        http = {"host": args.http_host, "port": args.http_port, "api_key_file": args.api_key_file}
    elif _http_flags:
        log.error(f"Error: {', '.join(_http_flags)} configure the HTTP API: add --http to open it.")
        sys.exit(1)

    try:
        extra_kw = _build_daemon_kwargs(max_context, int(getattr(args, "ssd_stream_budget_mb", 0) or 0))
        if getattr(args, "rope_factor", None) is not None:
            from neurobrix.core.runtime.long_context import validate_rope_factor
            extra_kw["rope_factor"] = validate_rope_factor(args.rope_factor)
        max_concurrent = getattr(args, "max_concurrent", 1)
        if max_concurrent != 1:
            extra_kw["max_concurrent"] = max_concurrent          # validated by the daemon (an integer >= 1)
        def _serve(daemon) -> None:
            daemon.start(foreground=foreground, ready_fd=getattr(args, 'ready_fd', None),
                         ready_file=getattr(args, 'ready_file', None))
            served.append(daemon)

        _start_with_slow_consent(
            lambda allow_slow: ServingDaemon(
                model_name=args.model, hardware_id=hardware_id, mode=mode,
                idle_timeout=float(timeout), http=http,
                keep_alive=keep_alive, accept_slow=allow_slow,
                **extra_kw, **kv_runtime_kwargs_from(args),
                **accel_runtime_kwargs_from(args),
            ),
            _serve,
            accept_slow=bool(getattr(args, 'accept_slow', False)),
        )
    except Exception as exc:
        # the engine has no plan that fits the card, another engine has the CPU plan: refused when a flag forced the
        # engine, else its consent asked and `serve` started again under it (does not return)
        from neurobrix.cli.commands.run import explicit_engine_mode
        from neurobrix.cli.slow_consent import offer_the_cpu_plan
        offer_the_cpu_plan(exc, forced=explicit_engine_mode(args) is not None,
                           accept_slow=bool(getattr(args, 'accept_slow', False)), model=args.model)
        raise




def _finish_acknowledged_stop(pid, started, *, quiet: bool, socket_path, pid_path) -> bool:
    """Wait without a cap for an acknowledged daemon to release its memory, then clean up."""
    if not _wait_process_reaped(pid, started, quiet=quiet, phase="acknowledged"):
        return False
    _cleanup_daemon_files(socket_path, pid_path)
    if not quiet:
        print("Stopped the serving daemon.")
    return True


def _wait_loading_daemon_cleanup(pid: int, started: str, pid_path, timeout_s: float) -> bool:
    """Poll until a loading daemon signalled with SIGTERM removes its PID file or exits,
    or `timeout_s` elapses."""
    import time
    from neurobrix.serving.client import DaemonClient

    deadline = time.monotonic() + timeout_s
    while True:
        if not pid_path.exists() or not DaemonClient.process_alive(pid, started):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_STOP_POLL_S)


def _stop_loading_daemon(
    pid: int,
    started: str,
    *,
    quiet: bool,
    socket_path,
    pid_path,
    is_windows: bool,
) -> bool:
    """Stop a proven daemon that is still loading its model (PID file written, socket not yet bound):
    send SIGTERM so `ServingDaemon._handle_signal` raises `StoppedWhileLoading`, wait for cleanup
    within `drain_timeout_s`, then wait for process exit with honest messages (or escalate to SIGKILL
    if it ignores SIGTERM and keeps its PID file)."""
    import os
    import signal
    from neurobrix.serving.operations import serving_settings

    drain_timeout_s = float(serving_settings()["drain_timeout_s"])
    log.debug(f"[Stop] Daemon (PID {pid}) is still loading; sending SIGTERM...")
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        _cleanup_daemon_files(socket_path, pid_path)
        if not quiet:
            print("The serving daemon had already exited.")
        return True

    try:
        cleaned = _wait_loading_daemon_cleanup(pid, started, pid_path, drain_timeout_s)
    except KeyboardInterrupt:
        if not quiet:
            print(
                f"The loading serving daemon (PID {pid}) received SIGTERM and is still exiting.",
                flush=True,
            )
        return False

    if cleaned:
        if not _wait_process_reaped(pid, started, quiet=quiet, phase="loading"):
            return False
        _cleanup_daemon_files(socket_path, pid_path)
        if not quiet:
            print("Stopped the serving daemon.")
        return True

    return _force_kill_daemon(
        pid, started, quiet=quiet, socket_path=socket_path, pid_path=pid_path, is_windows=is_windows,
    )


def _force_kill_daemon(pid, started, *, quiet: bool, socket_path, pid_path, is_windows: bool) -> bool:
    """Send SIGKILL (or taskkill /F on Windows) to an unresponsive daemon, clean up its files,
    and wait for the OS to finish releasing its memory."""
    import os
    import signal
    import subprocess as _sp
    from neurobrix.serving.client import DaemonClient

    if pid is not None and DaemonClient.process_alive(pid, started):
        if is_windows:
            log.warning("Warning: the daemon did not answer; sending taskkill /F")
            try:
                _sp.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
            except FileNotFoundError:
                os.kill(pid, signal.SIGTERM)
        else:
            log.warning("Warning: the daemon did not answer; sending SIGKILL")
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        _cleanup_daemon_files(socket_path, pid_path)
        if not _wait_process_reaped(pid, started, quiet=quiet, phase="killed"):
            return False
    else:
        _cleanup_daemon_files(socket_path, pid_path)
    if not quiet:
        print("Stopped the serving daemon.")
    return True


def stop_daemon(quiet: bool = False) -> bool:
    """Stop the running serving daemon with escalation: socket shutdown (the daemon ends by itself)
    -> SIGTERM -> SIGKILL. A proven daemon still loading its model (PID file without socket yet) is
    stopped via SIGTERM (`StoppedWhileLoading`). Once a serving daemon has removed its instance files,
    never signal it and wait without a fixed cap for its process to release memory. Returns True if no
    daemon is running afterward, False if interrupted while stopping or releasing memory."""
    import os
    import signal
    from neurobrix.serving.client import DaemonClient
    from neurobrix.serving.operations import serving_settings
    from neurobrix.serving.protocol import SOCKET_PATH, PID_PATH, IS_WINDOWS, INSTANCE

    if not DaemonClient.is_running():
        dead = DaemonClient.get_pid()
        recorded_started = None if dead is None else DaemonClient.get_pid_started()
        if (
            dead is not None
            and recorded_started is not None
            and DaemonClient.process_alive(dead, recorded_started)
        ):
            return _stop_loading_daemon(
                dead, recorded_started,
                quiet=quiet, socket_path=SOCKET_PATH, pid_path=PID_PATH,
                is_windows=IS_WINDOWS,
            )
        if not quiet:
            if dead is not None:
                from neurobrix.serving.protocol import LOG_PATH
                print(f"No daemon is running: the daemon (PID {dead}) ended without its shutdown - it was killed "
                      f"(a SIGKILL leaves no line in its log; the kernel's out-of-memory killer is the usual sender). "
                      f"Its last lines: {LOG_PATH}")
            else:
                print("No daemon is running.")
        [f.unlink() for f in list(INSTANCE.instance_files()) + [PID_PATH.with_suffix(".started")] if f.exists()]
        return True

    pid = DaemonClient.get_pid()
    started = None if pid is None else DaemonClient.process_started(pid)   # a later process reusing the pid is not it
    drain_timeout_s = float(serving_settings()["drain_timeout_s"])
    log.debug(f"[Stop] Sending shutdown to daemon (PID {pid})...")

    try:
        if (_send_socket_shutdown() and _wait_daemon_files_removed(drain_timeout_s)) or not DaemonClient.is_running():
            return _finish_acknowledged_stop(pid, started, quiet=quiet, socket_path=SOCKET_PATH, pid_path=PID_PATH)

        if pid is not None:
            log.debug("[Stop] Sending termination signal...")
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, OSError):
                _cleanup_daemon_files(SOCKET_PATH, PID_PATH)
                if not quiet:
                    print("The serving daemon had already exited.")
                return True
            if _wait_daemon_files_removed(drain_timeout_s):
                return _finish_acknowledged_stop(pid, started, quiet=quiet, socket_path=SOCKET_PATH, pid_path=PID_PATH)
    except KeyboardInterrupt:
        if not quiet:
            print(
                f"Interrupted while waiting for the serving daemon (PID {pid}) to shut down.",
                flush=True,
            )
        return False

    return _force_kill_daemon(
        pid, started, quiet=quiet, socket_path=SOCKET_PATH, pid_path=PID_PATH, is_windows=IS_WINDOWS,
    )


def _requested_exec_mode(obj) -> str | None:
    """The execution mode the request names (`--compiled`, `--triton`, ...), None when it leaves it to the default."""
    exec_mode = getattr(obj, "mode", None) or _selected_serve_mode(obj)[0]
    return None if exec_mode == "auto" else exec_mode


def kv_runtime_kwargs_from(obj) -> dict:
    from neurobrix.core.state.price import validate_kv_runtime_options
    opts = validate_kv_runtime_options(
        execution_mode=_requested_exec_mode(obj),
        kv_quant=getattr(obj, "kv_quant", "none"),
        hicache_l2_mb=getattr(obj, "hicache_l2_mb", 0),
        hicache_l3_dir=getattr(obj, "hicache_l3_dir", None),
        chunked_prefill_tokens=getattr(obj, "chunked_prefill_tokens", 0),
        no_compact=getattr(obj, "no_compact", False),
    )
    return {k: v for k, v in opts.items() if v not in ("none", 0, None, "")}


def accel_runtime_kwargs_from(obj) -> dict:
    from neurobrix.core.state.price import validate_speculative_option, validate_weight_quant_option
    exec_mode = _requested_exec_mode(obj)
    spec = validate_speculative_option(getattr(obj, "speculative", "none"), execution_mode=exec_mode)
    qw = validate_weight_quant_option(getattr(obj, "quantize_weights", "none"))
    drop = bool(getattr(obj, "drop_original_weights", False))
    if drop and qw == "none":
        raise ValueError("ZERO FALLBACK: --drop-original-weights requires --quantize-weights (e.g. int8)")
    out = {}
    if spec != "none":
        out["speculative"] = spec
    if qw != "none":
        out["quantize_weights"] = qw
    if drop:
        out["drop_original_weights"] = True
    return out


def _build_daemon_kwargs(max_context, ssd_stream_budget_mb: int, kv_kwargs=None, rope_factor=None) -> dict:
    from neurobrix.core.state.price import validate_ssd_stream_budget_mb
    kw = {"max_context": max_context} if max_context is not None else {}
    budget = validate_ssd_stream_budget_mb(ssd_stream_budget_mb)
    if budget > 0:
        kw["ssd_stream_budget_mb"] = budget
    if rope_factor is not None:
        from neurobrix.core.runtime.long_context import validate_rope_factor
        kw["rope_factor"] = validate_rope_factor(rope_factor)
    if kv_kwargs:
        kw.update(kv_kwargs)
    return kw


def _daemon_swap_reason(
    st: dict, current_model: str | None, model_name: str, resolved_mode: str,
    hardware_id, max_context, kv_kwargs: dict, rope_factor=None,
) -> str:
    """Summarize why an already-running daemon is being replaced."""
    reasons = []
    if current_model != model_name:
        reasons.append(f"model {current_model or 'unknown'} -> {model_name}")
    if hardware_id is not None and st.get("hardware") != hardware_id:
        reasons.append(f"hardware {st.get('hardware')} -> {hardware_id}")
    if max_context is not None and st.get("max_context") != max_context:
        reasons.append(f"max_context {st.get('max_context')} -> {max_context}")
    for key in ("kv_quant", "quantize_weights", "speculative"):
        cur_v, req_v = st.get(key) or "none", kv_kwargs.get(key) or "none"
        if cur_v != req_v:
            reasons.append(f"{key} {cur_v} -> {req_v}")
    for key in ("drop_original_weights", "no_compact"):
        if bool(st.get(key, False)) != bool(kv_kwargs.get(key, False)):
            reasons.append(f"{key} changed")
    if st.get("mode") != resolved_mode:
        reasons.append(f"mode {st.get('mode')} -> {resolved_mode}")
    if rope_factor is not None and (st.get("rope_factor") is None or float(st["rope_factor"]) != float(rope_factor)):
        reasons.append(f"rope_factor {st.get('rope_factor')} -> {rope_factor}")
    return ", ".join(reasons) or "configuration changed"


def _can_reuse_daemon(st: dict, model_name: str, mode, hardware_id, max_context, kv_kwargs: dict, rope_factor=None) -> bool:
    """True when the running daemon matches model, mode, hardware, context, KV format and accel flags in both
    directions."""
    req_qw = kv_kwargs.get("quantize_weights") or "none"
    req_spec = kv_kwargs.get("speculative") or "none"
    req_drop = bool(kv_kwargs.get("drop_original_weights", False))
    return (
        st.get("model") == model_name
        and (mode is None or st.get("mode") == mode)
        and (hardware_id is None or st.get("hardware") == hardware_id)
        and (max_context is None or st.get("max_context") == max_context)
        and (rope_factor is None or (st.get("rope_factor") is not None and float(st["rope_factor"]) == float(rope_factor)))
        and req_qw == (st.get("quantize_weights") or "none")
        and req_spec == (st.get("speculative") or "none")
        and req_drop == bool(st.get("drop_original_weights", False))
        and (kv_kwargs.get("kv_quant") or "none") == (st.get("kv_quant") or "none")
        and bool(kv_kwargs.get("no_compact", False)) == bool(st.get("no_compact", False))
    )


def ensure_serving(
    model_name: str,
    *,
    hardware_id=None,
    mode=None,
    max_context=None,
    accept_slow: bool = False,
    ssd_stream_budget_mb: int = 0,
    rope_factor=None,
    **kv_kwargs,
) -> str:
    """Ensure a serving daemon is running with `model_name` (and `mode`/`hardware_id` if explicitly requested).

    Returns:
      * "reused"  - daemon already serves `model_name` (warm reuse, zero reload);
      * "swapped" - previous daemon cleanly shut down (VRAM unloaded) and new daemon started;
      * "started" - no daemon was running; new background daemon auto-started.
    """
    from neurobrix.serving.client import DaemonClient
    from neurobrix.serving.server import ServingDaemon
    from neurobrix.core.runtime import engines

    from neurobrix.core.state.price import validate_max_context
    max_context = validate_max_context(max_context)
    hardware_id = hardware_id or None

    if mode is not None:
        engines.require_engine(mode)

    daemon_running = DaemonClient.is_running()
    current_model = None
    if daemon_running:
        st = _query_running_daemon()
        current_model = st.get("model")
        if _can_reuse_daemon(st, model_name, mode, hardware_id, max_context, kv_kwargs, rope_factor=rope_factor):
            return "reused"

    if mode is None:
        resolved_mode, _said = engines.default_mode()
        log.info(f"[Serve] {_said}")
    else:
        resolved_mode = mode

    # Validate engine availability BEFORE stopping any healthy running daemon.
    if resolved_mode in engines.TRITON_MODES and not engines.gpu_in_sight():
        from neurobrix.cli.engine_choice import triton_backend_refusal
        refusal = triton_backend_refusal()
        if refusal is not None:
            raise RuntimeError(refusal)
    engines.require_engine(resolved_mode)

    action = "started"
    if daemon_running:
        reason_str = _daemon_swap_reason(st, current_model, model_name, resolved_mode, hardware_id, max_context, kv_kwargs, rope_factor=rope_factor)
        log.info(
            f"[Serve] Auto-swapping daemon from {current_model or 'unknown'} to {model_name} "
            f"({reason_str}; unloading VRAM cleanly)..."
        )
        if not stop_daemon(quiet=True):
            raise RuntimeError(
                f"Cannot swap to {model_name}: the running serving daemon did not stop cleanly. "
                f"Stop it manually with: neurobrix stop"
            )
        action = "swapped"

    log.info(f"[Serve] Auto-starting daemon for {model_name} (mode={resolved_mode})...")
    daemon_kwargs = _build_daemon_kwargs(max_context, ssd_stream_budget_mb, kv_kwargs, rope_factor=rope_factor)

    _start_with_slow_consent(
        lambda allow_slow: ServingDaemon(
            model_name=model_name, hardware_id=hardware_id, mode=resolved_mode,
            accept_slow=allow_slow, **daemon_kwargs,        # the daemon's own idle timeout
        ),
        lambda daemon: daemon.start(foreground=False, exit_parent=False),
        accept_slow=bool(accept_slow),
    )
    return action


def cmd_stop(args):
    """Stop the serving daemon with escalation: socket -> SIGTERM -> force kill."""
    if not stop_daemon(quiet=False):
        sys.exit(1)


def _cleanup_daemon_files(socket_path, pid_path):
    """Remove the instance's files: socket and pid, and a named Windows
    instance's port file (Studio request 8)."""
    from neurobrix.serving.protocol import INSTANCE
    extra = [pid_path.with_suffix(".started")] if pid_path is not None else []
    for p in set((socket_path, pid_path, *extra)) | set(INSTANCE.instance_files()):
        try:
            if p is not None and p.exists():
                p.unlink()
        except OSError:
            pass
