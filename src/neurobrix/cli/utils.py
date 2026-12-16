"""
CLI shared constants and utilities.

All command modules import from here - single source of truth for paths.
"""

from pathlib import Path

from neurobrix import __version__

# Package root for accessing bundled config (hardware/, vendors/)
PACKAGE_ROOT = Path(__file__).parent.parent

# Where this machine keeps its containers and its extracted models.
#
# These were literals under ~/.neurobrix until 2026-09-17, and this file's own
# docstring called itself the single source of truth for paths while three other
# places answered the same question their own way (`nbx/cache.py`'s
# DEFAULT_CACHE_DIR, and two readers of $NEUROBRIX_CACHE). They come from
# `core.paths` now, which resolves environment -> ~/.neurobrix/paths.json ->
# default and REFUSES a configured location that does not exist.
#
# Resolved lazily on demand via helpers and PEP 562 `__getattr__`, so importing
# `neurobrix.cli.utils` (or running `--help`, `--version`, `setup`, `doctor`)
# never touches the filesystem or fails on an invalid store/cache path.
from neurobrix.core.paths import cache_dir as _cache_dir
from neurobrix.core.paths import neurobrix_home as _home
from neurobrix.core.paths import store_dir as _store_dir


def get_store_dir(*, create: bool = True) -> Path:
    override = globals().get("STORE_DIR")
    return override if override is not None else _store_dir(create=create)


def get_cache_dir(*, create: bool = True) -> Path:
    override = globals().get("CACHE_DIR")
    return override if override is not None else _cache_dir(create=create)


def __getattr__(name: str):
    if name == "NEUROBRIX_HOME":
        return _home()
    if name == "STORE_DIR":
        return _store_dir()
    if name == "CACHE_DIR":
        return _cache_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Registry.
#
# The public name is the default because this is the public engine and a user
# anywhere in the world reaches the hub through it. A machine that sits on the
# hub's own network sets NEUROBRIX_REGISTRY to the internal entry point and
# never goes out to the internet to come back to a box three metres away.
#
# That is not a convenience. On 2026-09-12 the public name was unreachable from
# the hub's own rack for an evening: `neurobrix.es` sits behind Cloudflare, and
# Spanish operators apply a court order (Juzgado de lo Mercantil no 6 de
# Barcelona, 18 Dec 2024, in force through the 2026/27 season) to Cloudflare's
# shared addresses during football matches. The name resolved to a blocking
# device presenting a self-signed certificate, and every publish from this rack
# failed on certificate verification -- correctly. It returns every weekend.
import os as _os


def registry_url() -> str:
    """The registry this machine declares (`NEUROBRIX_REGISTRY`), the public name when it declares none or an empty
    value."""
    return _os.environ.get("NEUROBRIX_REGISTRY") or "https://neurobrix.org"


REGISTRY_URL = registry_url()
# The package index the engine asks, once a day, for the latest releases (cli/update_check: says when it is behind).
PYPI_INDEX_URL = _os.environ.get("NEUROBRIX_PYPI_INDEX") or "https://pypi.org/pypi"

# The model references `neurobrix import --help` and its error messages show as
# examples. Each is a model the hub serves, as recorded in
# docs/reference/model-status.md (the "(registry)" column); a test holds them to
# that record, so a renamed or withdrawn model fails the suite instead of
# lingering in the help. `neurobrix hub` lists the live catalogue.
IMPORT_EXAMPLES = (
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "hexgrad/Kokoro-82M",
)


def resolve_model_arg(asked: str) -> str:
    """The cache entry a user's `--model` designates (neurobrix/nbx/names.py): the recorded hub name, or - for an
    entry installed before 0.6.3, with no record - its directory name, said with the one-line migration note. A
    recorded entry asked by its directory name is refused naming its hub name (exit 1)."""
    import logging
    import sys
    from neurobrix.nbx.names import NameRefused, resolve
    try:
        entry, note = resolve(get_cache_dir(), asked)
    except NameRefused as e:
        logging.getLogger("neurobrix.cli").error(f"Error: {e}")
        sys.exit(1)
    if note is not None:
        logging.getLogger("neurobrix.cli").warning(f"Note: {note}")
    return entry


def find_model(model_name: str) -> Path:
    """
    Find a model in ~/.neurobrix/cache/.

    DATA-DRIVEN: No --family required at runtime.
    Family is stored in manifest.json (set at import time).

    Search: ~/.neurobrix/cache/{model_name}/

    Args:
        model_name: Name of the model to find

    Returns:
        Path to the model.nbx file or extracted cache directory

    Raises:
        FileNotFoundError: If model not found
    """
    cache_dir = get_cache_dir()
    cache_model = cache_dir / model_name
    if cache_model.exists() and (cache_model / "manifest.json").exists():
        nbx_in_cache = cache_model / "model.nbx"
        if nbx_in_cache.exists():
            return nbx_in_cache
        # Extracted directory (no .nbx, just manifest + components)
        return cache_model

    # Not found - provide helpful error
    from neurobrix.nbx.names import accepted_names
    available = [f"  - {name}" for name in accepted_names(cache_dir)]     # the names --model accepts, never folders

    error_msg = f"Model '{model_name}' not found.\n"
    if available:
        error_msg += "Installed models:\n" + "\n".join(available)
    else:
        # Name the directory that was searched. Models live under the
        # INVOKING user's home, so running the same command under sudo finds
        # an empty cache and reports "no models installed" about a machine
        # that has them - someone reaching for sudo over a permissions hunch
        # then has no way to see why (hub walkthrough, 2026-09-03).
        error_msg += (
            f"No models installed in {cache_dir}\n"
            "  Install from registry: neurobrix import <org>/<model>\n"
            "  Note: models live under the invoking user's home directory, so "
            "`sudo neurobrix ...`\n"
            "  searches root's cache, not yours."
        )

    raise FileNotFoundError(error_msg)


#: request flags the command line accepts and no flow reads yet, each with what it would have done: accepted in
#: silence, the model ran as if the flag were absent (2026-11-10: `--reference-audio` with a voice to clone gave the
#: bytes of the run without it). A flag leaves this table the day a flow reads it.
UNREAD_FLAGS = {
    "reference_audio": ("--reference-audio", "cloning a voice from a reference recording is not wired in this version; "
                                             "the model speaks with its own or a preset voice (--speaker)"),
    "reference_image": ("--reference-image", "conditioning on a style reference image is not wired in this version"),
}


def refuse_unread_flags(args) -> None:
    """A flag no flow reads is refused by name before anything loads, never accepted and ignored (ZERO FALLBACK)."""
    for field, (flag, why) in UNREAD_FLAGS.items():
        if getattr(args, field, None):
            raise SystemExit(f"ZERO FALLBACK: {flag} is given and nothing reads it: {why}. Remove the flag.")


def format_size(size_bytes: int) -> str:
    """Format byte count as human-readable string."""
    if size_bytes > 1024**3:
        return f"{size_bytes / (1024**3):.1f} GB"
    elif size_bytes > 1024**2:
        return f"{size_bytes / (1024**2):.0f} MB"
    elif size_bytes > 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes} B"


def plan_why_unsaid(plan) -> str:
    """The plan's reason (`selection_reason`) as the run's 'Why:' line prints it: without the busy-card note Prism has
    already said as a WARNING (`busy_replan["said"]`), so the note is read once. The plan's record keeps it whole."""
    why = getattr(plan, "selection_reason", "") or ""
    said = (getattr(plan, "busy_replan", None) or {}).get("said")
    if said and why.startswith(said):
        why = why[len(said):].lstrip("; ")
    return why
