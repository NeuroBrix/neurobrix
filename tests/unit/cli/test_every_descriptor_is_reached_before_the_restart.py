"""Before an exec starts the command again, every descriptor of the process above the standard three is made
close-on-exec (`process_restart._closed_on_exec`). Only a descriptor that closed meanwhile (the listing's own) is
skipped; any other failure to mark one stops the restart, said. Where the system lists no descriptor of the process,
every number below the process's limit is reached — never a part of them — and a process with no limit is refused.

What each test would do if the code were wrong: a failure other than a closed descriptor is swallowed and the exec runs
with a descriptor that survives it (red); descriptors above 65 535 are left inheritable (red); an unbounded process
starts again with descriptors nobody marked (red)."""
from __future__ import annotations

import errno
import sys

import pytest

from neurobrix import process_restart

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX exec: Windows starts a child process")


def _no_listing(monkeypatch):
    def _listdir(where):
        raise FileNotFoundError(errno.ENOENT, "no listing", where)
    monkeypatch.setattr(process_restart.os, "listdir", _listdir)


def test_a_closed_descriptor_is_skipped(monkeypatch):
    monkeypatch.setattr(process_restart, "_open_descriptors", lambda: [0, 1, 2, 7])

    def _closed(fd, flag):
        raise OSError(errno.EBADF, "Bad file descriptor")
    monkeypatch.setattr(process_restart.os, "set_inheritable", _closed)
    process_restart._closed_on_exec()


def test_any_other_failure_stops_the_restart(monkeypatch):
    monkeypatch.setattr(process_restart, "_open_descriptors", lambda: [0, 1, 2, 7])

    def _refused(fd, flag):
        raise OSError(errno.EPERM, "Operation not permitted")
    monkeypatch.setattr(process_restart.os, "set_inheritable", _refused)
    with pytest.raises(OSError) as out:
        process_restart._closed_on_exec()
    assert out.value.errno == errno.EPERM


def test_without_a_listing_every_number_below_the_limit_is_reached(monkeypatch):
    import resource
    _no_listing(monkeypatch)
    monkeypatch.setattr(resource, "getrlimit", lambda which: (131072, 131072))
    fds = process_restart._open_descriptors()
    assert 70000 in fds and len(fds) == 131072


def test_without_a_listing_or_a_limit_the_restart_is_refused(monkeypatch):
    import resource
    _no_listing(monkeypatch)
    monkeypatch.setattr(resource, "getrlimit", lambda which: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    with pytest.raises(RuntimeError, match="no limit"):
        process_restart._open_descriptors()
