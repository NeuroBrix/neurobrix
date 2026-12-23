"""The engine reads and writes media files with the ffmpeg program the `imageio-ffmpeg` package carries, and no other:
absent, or replaced by one of the system, it is refused by name; nothing is asked and nothing is installed."""
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from neurobrix.core.components import ffmpeg
from neurobrix.core.module.vision import video_frames
from neurobrix.core.runtime import output_dispatch
from tests.unit.child_env import child_env


def test_the_program_is_the_package_s_own():
    import imageio_ffmpeg
    exe = Path(ffmpeg.ffmpeg_library().get_ffmpeg_exe())
    assert exe.is_file() and exe.resolve().parent == Path(imageio_ffmpeg.__file__).resolve().parent / "binaries"


def test_an_absent_package_is_refused_by_name_and_nothing_is_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("the engine asked a question"))
    monkeypatch.setattr(subprocess, "check_call", lambda *_a, **_k: pytest.fail("the engine installed a package"))
    for call in (ffmpeg.ffmpeg_library, lambda: video_frames.frame_count("clip.mp4"),
                 lambda: output_dispatch.write_video_h264("clip.mp4", np.zeros((2, 16, 16, 3), np.uint8), 16)):
        with pytest.raises(RuntimeError, match="ZERO FALLBACK: the package 'imageio-ffmpeg' is absent"):
            call()


@pytest.mark.parametrize("found", ["/usr/bin/ffmpeg", "ffmpeg", None])
def test_a_program_of_the_system_never_takes_its_place(monkeypatch, tmp_path, found):
    def named():
        if found is None:
            raise RuntimeError("No ffmpeg exe could be found")
        return found
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", types.SimpleNamespace(
        __file__=str(tmp_path / "imageio_ffmpeg" / "__init__.py"), get_ffmpeg_exe=named))
    with pytest.raises(RuntimeError, match="carries no ffmpeg program for this platform"):
        ffmpeg.ffmpeg_library()


def test_the_brick_imports_without_torch():
    repo = Path(__file__).resolve().parents[3]
    proc = subprocess.run([sys.executable, str(repo / "tools" / "r33_import_without_torch.py"),
                           "neurobrix.core.components.ffmpeg"], capture_output=True, text=True,
                          env=child_env({"PYTHONPATH": str(repo / "src"), "PATH": "/usr/bin:/bin"}))
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
