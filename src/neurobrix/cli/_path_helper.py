"""PATH diagnostic helper — guides users when `neurobrix` CLI isn't on PATH."""

import os
import sys
import shutil
import sysconfig


def get_scripts_dir() -> str:
    """Return the directory where pip installs console_scripts."""
    # The running interpreter's own directory first: in a virtual environment the scripts sit beside its python
    # (on a Mac the user-site directory came first and doctor named ~/Library/Python/3.12/bin from inside a venv)
    own_scripts = os.path.dirname(sys.executable)
    # User installs (pip install --user)
    user_scripts = sysconfig.get_path("scripts", f"{os.name}_user")
    # Global/venv installs
    global_scripts = sysconfig.get_path("scripts")

    # Check which one actually has neurobrix (.exe on Windows)
    names = ("neurobrix.exe", "neurobrix") if sys.platform == "win32" else ("neurobrix",)
    for d in (own_scripts, global_scripts, user_scripts):
        if d and any(os.path.isfile(os.path.join(d, n)) for n in names):
            return d

    # Fallback: return whichever exists (prefer venv scripts when inside a venv)
    if sys.prefix != sys.base_prefix:
        return own_scripts or global_scripts or user_scripts or ""
    return user_scripts or global_scripts or own_scripts or ""


def check_cli_on_path() -> None:
    """Print a helpful message if `neurobrix` isn't on PATH."""
    if shutil.which("neurobrix"):
        return  # All good

    scripts_dir = get_scripts_dir()
    if not scripts_dir:
        return

    print("\033[33m")  # yellow
    print("  neurobrix is installed but not on your PATH.")
    print(f"  Script location: {scripts_dir}")
    print()
    if sys.prefix != sys.base_prefix:
        # a virtual environment that is not activated: its activation puts its scripts on PATH, no shell file to edit
        act = (os.path.join(sys.prefix, "Scripts", "activate") if os.name == "nt"
               else "source " + os.path.join(sys.prefix, "bin", "activate"))
        print(f"  To fix, activate the environment: {act}")
    else:
        _print_path_fix(scripts_dir)
    print()
    print("  Or run directly with: python -m neurobrix <command>")
    print("\033[0m")  # reset


def _print_path_fix(scripts_dir: str) -> None:
    """Print OS-specific PATH instructions."""
    if sys.platform == "darwin":
        shell = os.environ.get("SHELL", "")
        if "zsh" in shell:
            rc = "~/.zshrc"
        elif "bash" in shell:
            rc = "~/.bash_profile"
        else:
            rc = "~/.zshrc"  # macOS default
        print(f"  To fix, run:")
        print(f"    echo 'export PATH=\"{scripts_dir}:$PATH\"' >> {rc}")
        print(f"    source {rc}")

    elif sys.platform == "win32":
        print(f"  To fix, run (PowerShell as Admin):")
        print(f'    [Environment]::SetEnvironmentVariable("PATH", "{scripts_dir};" + '
              f'[Environment]::GetEnvironmentVariable("PATH", "User"), "User")')
        print()
        print(f"  Or via Settings: search 'Environment Variables' > Path > New > {scripts_dir}")

    else:  # Linux
        shell = os.environ.get("SHELL", "")
        if "zsh" in shell:
            rc = "~/.zshrc"
        elif "fish" in shell:
            rc = "~/.config/fish/config.fish"
            print(f"  To fix, run:")
            print(f"    fish_add_path {scripts_dir}")
            return
        else:
            rc = "~/.bashrc"
        print(f"  To fix, run:")
        print(f"    echo 'export PATH=\"{scripts_dir}:$PATH\"' >> {rc}")
        print(f"    source {rc}")


def print_path_diagnostics() -> None:
    """The PATH part of `neurobrix doctor`: one line when all is well (the facts under -v), the fix when it is not."""
    import logging
    from neurobrix import __version__
    log = logging.getLogger(__name__)
    log.debug(f"Python:          {sys.executable}")
    log.debug(f"Version:         {sys.version.split()[0]}")
    log.debug(f"Platform:        {sys.platform}")
    log.debug(f"Scripts dir:     {get_scripts_dir()}")
    log.debug(f"neurobrix found: {shutil.which('neurobrix') or 'NOT ON PATH'}")
    on_path = bool(shutil.which("neurobrix"))
    print(f"neurobrix {__version__} · Python {sys.version.split()[0]} · "
          f"{'on PATH' if on_path else 'NOT on PATH'}")
    if not on_path:
        check_cli_on_path()
