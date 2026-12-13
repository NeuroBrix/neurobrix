"""The streamed segment's log line carries the Windows commit figures, so a run that dies with os error 1455
(commit refused, RAM free or not) shows what it had committed against its limit.

What this test does if the code is wrong:
1. `commit_line` says nothing on Windows, or says something elsewhere (the guard removed): red;
2. the phrase loses the machine figure, its limit or the process's private bytes: red;
3. a reading that fails gives a phrase instead of nothing: red;
4. either engine's `layer_streaming` stops adding it to the `segment N computed` line: red;
5. a Windows struct has the wrong size (the OS refuses the call or reads garbage): red.
No Windows, no device: the OS reading is a stand-in. Run: python -m pytest tests/unit/core/test_the_windows_commit_is_said_beside_each_streamed_segment.py"""
import ctypes
import inspect

import pytest

from neurobrix.core import host_memory as H

FIGURES = {"commit_mb": 61234, "commit_limit_mb": 97385, "process_private_mb": 48012}


def test_windows_says_the_machine_commit_its_limit_and_the_process_private_bytes():
    line = H.commit_line(read=lambda: FIGURES, platform="win32")
    assert "host commit 61234 of 97385 MB" in line and "this process private 48012 MB" in line


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_platforms_say_nothing_and_never_read(platform):
    def boom():
        raise AssertionError("read off Windows")
    assert H.commit_line(read=boom, platform=platform) == ""


def test_a_reading_that_failed_says_nothing():
    assert H.commit_line(read=lambda: None, platform="win32") == ""


def test_the_windows_structures_have_the_sizes_the_os_expects():
    assert ctypes.sizeof(H._PerformanceInformation) == 104       # PERFORMANCE_INFORMATION, 64-bit
    assert ctypes.sizeof(H._ProcessMemoryCountersEx) == 80       # PROCESS_MEMORY_COUNTERS_EX, 64-bit


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_each_engines_streamed_segment_line_carries_it(branch):
    import importlib
    src = inspect.getsource(importlib.import_module(f"neurobrix.{branch}.strategies.layer_streaming"))
    at = src.index("segment {sub.get('segment_index')} computed")
    assert "_segment_memory_line(seg_exec)" in src[at:at + 400] and "commit_line()" in src[src.index("def _segment_memory_line"):src.index("def _device_line")]
