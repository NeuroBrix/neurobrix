"""When HOME (or NBX_SOCKET_PATH) is long, an AF_UNIX socket path under it can
exceed the OS sun_path limit (104 bytes on macOS/BSD, 108 on Linux). The daemon
must never refuse to start: a single resolver places the socket in a private
0700 per-user/per-home runtime subdirectory while keeping metadata files in the
home directory, so server and client always agree on the same short path."""
from __future__ import annotations

import os
import socket
import stat
import sys
from pathlib import Path

import pytest

from neurobrix.serving.protocol import (
    DEFAULT_WINDOWS_PORT,
    Instance,
    af_unix_max_bytes,
    recv_message,
    resolve_unix_socket_path,
    send_message,
)


def _long_home(tmp_path: Path, tag: str) -> Path:
    """Create a >150-char home directory path under tmp_path."""
    pad = f"{tag}_" + ("x" * 150)
    home = tmp_path / pad / ".neurobrix"
    home.mkdir(parents=True, exist_ok=True)
    assert len(str(home).encode("utf-8")) > 150
    return home


def test_short_home_keeps_default_socket_path_unchanged(short_tmp_path):
    short_dir = short_tmp_path / "nbx"
    short_dir.mkdir()
    for plat in ("linux", "darwin"):
        inst = Instance(plat, {}, daemon_dir=short_dir)
        assert inst.socket_path == short_dir / "daemon.sock"
        assert inst.pid_path == short_dir / "daemon.pid"
        assert inst.log_path == short_dir / "daemon.log"
        assert inst.ready_path == short_dir / "daemon.ready"


def test_long_home_linux_uses_xdg_runtime_dir_with_0700_dir(short_tmp_path):
    long_dir = _long_home(short_tmp_path, "lin_xdg")
    xdg = short_tmp_path / "xdg"
    xdg.mkdir(mode=0o700)

    inst = Instance("linux", {"XDG_RUNTIME_DIR": str(xdg)}, daemon_dir=long_dir)
    assert inst.socket_path is not None
    assert len(str(inst.socket_path).encode("utf-8")) < 108
    assert inst.socket_path.parent.parent == xdg
    assert inst.socket_path.name == "d.sock"
    # Metadata files stay in the home directory (no AF_UNIX limit on regular files).
    assert inst.pid_path == long_dir / "daemon.pid"
    assert inst.log_path == long_dir / "daemon.log"
    assert inst.ready_path == long_dir / "daemon.ready"

    inst.ensure_socket_dir()
    st = os.lstat(inst.socket_path.parent)
    assert stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)
    assert st.st_uid == os.getuid()
    assert stat.S_IMODE(st.st_mode) == 0o700


def test_long_home_linux_falls_back_to_tmp_when_xdg_absent_or_too_long(tmp_path):
    long_dir = _long_home(tmp_path, "lin_fallback")

    inst_absent = Instance("linux", {}, daemon_dir=long_dir)
    assert inst_absent.socket_path is not None
    assert len(str(inst_absent.socket_path).encode("utf-8")) < 108
    assert inst_absent.socket_path.parent.parent == Path("/tmp")

    long_xdg = tmp_path / ("r" * 150)
    long_xdg.mkdir()
    inst_long_xdg = Instance("linux", {"XDG_RUNTIME_DIR": str(long_xdg)}, daemon_dir=long_dir)
    assert inst_long_xdg.socket_path == inst_absent.socket_path
    assert len(str(inst_long_xdg.socket_path).encode("utf-8")) < 108


def test_long_home_darwin_uses_user_temp_dir_or_tmpdir_and_falls_back_to_tmp(short_tmp_path):
    long_dir = _long_home(short_tmp_path, "mac")
    darwin_tmp = short_tmp_path / "ut"
    darwin_tmp.mkdir(mode=0o700)

    # 1. CS_DARWIN_USER_TEMP_DIR (short)
    inst_darwin = Instance("darwin", {}, daemon_dir=long_dir, darwin_user_temp_dir=str(darwin_tmp))
    assert inst_darwin.socket_path is not None
    assert len(str(inst_darwin.socket_path).encode("utf-8")) < 104
    assert inst_darwin.socket_path.parent.parent == darwin_tmp
    inst_darwin.ensure_socket_dir()
    assert stat.S_IMODE(os.lstat(inst_darwin.socket_path.parent).st_mode) == 0o700

    # 2. TMPDIR (short) when CS_DARWIN_USER_TEMP_DIR is unavailable
    short_tmpdir = short_tmp_path / "td"
    short_tmpdir.mkdir(mode=0o700)
    inst_tmpdir = Instance("darwin", {"TMPDIR": str(short_tmpdir)}, daemon_dir=long_dir, darwin_user_temp_dir="")
    assert inst_tmpdir.socket_path is not None
    assert len(str(inst_tmpdir.socket_path).encode("utf-8")) < 104
    assert inst_tmpdir.socket_path.parent.parent == short_tmpdir

    # 3. Fallback to /tmp when TMPDIR is itself too long
    long_tmpdir = short_tmp_path / ("t" * 150)
    long_tmpdir.mkdir()
    inst_fallback = Instance("darwin", {"TMPDIR": str(long_tmpdir)}, daemon_dir=long_dir, darwin_user_temp_dir="")
    assert inst_fallback.socket_path is not None
    assert len(str(inst_fallback.socket_path).encode("utf-8")) < 104
    assert inst_fallback.socket_path.parent.parent == Path("/tmp")


def test_two_different_long_homes_never_collide_and_server_client_agree(tmp_path):
    home_a = _long_home(tmp_path, "home_a")
    home_b = _long_home(tmp_path, "home_b")
    xdg = tmp_path / "xdg"
    xdg.mkdir(mode=0o700)
    env = {"XDG_RUNTIME_DIR": str(xdg)}

    srv_a = Instance("linux", env, daemon_dir=home_a)
    cli_a = Instance("linux", env, daemon_dir=home_a)
    srv_b = Instance("linux", env, daemon_dir=home_b)

    assert srv_a.socket_path == cli_a.socket_path
    assert srv_a.bind_address() == cli_a.connect_address() == str(srv_a.socket_path)
    assert srv_a.endpoint() == {"kind": "unix", "path": str(srv_a.socket_path)}
    assert srv_a.socket_path != srv_b.socket_path

    # Two distinct named NBX_SOCKET_PATHs under the same long dir also never collide.
    named_1 = Instance("linux", {**env, "NBX_SOCKET_PATH": str(home_a / "one.sock")}, daemon_dir=home_a)
    named_2 = Instance("linux", {**env, "NBX_SOCKET_PATH": str(home_a / "two.sock")}, daemon_dir=home_a)
    assert named_1.socket_path != named_2.socket_path
    assert named_1.pid_path == home_a / "one.pid"
    assert named_2.pid_path == home_a / "two.pid"


def test_private_socket_dir_refuses_symlink_and_tightens_loose_permissions(tmp_path):
    long_dir = _long_home(tmp_path, "sec")
    xdg = tmp_path / "xdg"
    xdg.mkdir(mode=0o700)
    inst = Instance("linux", {"XDG_RUNTIME_DIR": str(xdg)}, daemon_dir=long_dir)
    assert inst.socket_path is not None
    subdir = inst.socket_path.parent

    # Symlink at the target subdir must be refused.
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    subdir.symlink_to(decoy)
    with pytest.raises(PermissionError, match="symlink"):
        inst.ensure_socket_dir()
    subdir.unlink()

    # Pre-existing dir owned by current user with loose mode 0o755 is tightened to 0o700.
    subdir.mkdir(mode=0o755)
    os.chmod(subdir, 0o755)
    inst.ensure_socket_dir()
    assert stat.S_IMODE(os.lstat(subdir).st_mode) == 0o700


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="Unix-socket transport")
def test_real_af_unix_bind_and_connect_with_150_char_home(tmp_path):
    long_dir = _long_home(tmp_path, "real_bind")
    xdg = tmp_path / "xdg"
    xdg.mkdir(mode=0o700)
    inst = Instance(sys.platform, {"XDG_RUNTIME_DIR": str(xdg), "TMPDIR": str(xdg)}, daemon_dir=long_dir)
    assert inst.socket_path is not None
    assert len(str(inst.socket_path).encode("utf-8")) <= af_unix_max_bytes(sys.platform)

    inst.ensure_socket_dir()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(inst.bind_address())
        srv.listen(1)
        cli.connect(inst.connect_address())
        conn, _ = srv.accept()
        try:
            send_message(cli, {"ping": "ok"})
            assert recv_message(conn) == {"ping": "ok"}
        finally:
            conn.close()
    finally:
        cli.close()
        srv.close()
        if inst.socket_path.exists():
            inst.socket_path.unlink()


def test_windows_is_unchanged_even_with_long_home(tmp_path):
    long_dir = _long_home(tmp_path, "win")
    inst = Instance("win32", {}, daemon_dir=long_dir)
    assert inst.socket_path is None
    assert inst.family == socket.AF_INET
    assert inst.bind_address() == ("127.0.0.1", DEFAULT_WINDOWS_PORT)
    assert inst.pid_path == long_dir / "daemon.pid"


def test_resolve_unix_socket_path_respects_platform_byte_limits(tmp_path):
    assert af_unix_max_bytes("linux") == 107
    assert af_unix_max_bytes("darwin") == 103
    xdg = tmp_path / "x"
    xdg.mkdir(mode=0o700)
    exact_104 = Path("/" + "a" * 91 + "/daemon.sock")  # 104 bytes: fits Linux (<=107), too long for macOS (>103)
    assert len(str(exact_104).encode("utf-8")) == 104
    assert resolve_unix_socket_path(exact_104, platform="linux", env={"XDG_RUNTIME_DIR": str(xdg)}) == exact_104
    mac_path = resolve_unix_socket_path(exact_104, platform="darwin", env={"TMPDIR": str(xdg)}, darwin_user_temp_dir="")
    assert mac_path != exact_104
    assert len(str(mac_path).encode("utf-8")) <= 103
