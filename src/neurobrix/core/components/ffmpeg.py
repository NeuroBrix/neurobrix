"""FFmpeg, the one program the engine opens and writes media files with: the binary the `imageio-ffmpeg` package carries.

One path: the packaged binary, a mandatory dependency of the engine, of a known version. A program found on the system
is never used in its place (its version is unknown), nothing is asked of the user and nothing is installed at run time:
a package that is absent, or that carries no binary for this platform, is refused by name."""
from __future__ import annotations

from pathlib import Path
from types import ModuleType


def ffmpeg_library() -> ModuleType:
    """The `imageio_ffmpeg` module, once its own binary is known to be the one it runs."""
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError("ZERO FALLBACK: the package 'imageio-ffmpeg' is absent; the engine reads and writes media "
                           "files with the ffmpeg program it carries. It is installed with neurobrix: reinstall it.") from exc
    carried = Path(imageio_ffmpeg.__file__).resolve().parent / "binaries"
    try:
        found = imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError:
        found = None
    if found is None or Path(found).resolve().parent != carried:
        raise RuntimeError(f"ZERO FALLBACK: 'imageio-ffmpeg' carries no ffmpeg program for this platform (it names "
                           f"{found!r}); the engine runs the program of that package and no other.")
    return imageio_ffmpeg


def ffmpeg_exe() -> str:
    """The path of the ffmpeg program."""
    return ffmpeg_library().get_ffmpeg_exe()
