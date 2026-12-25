"""Suite-wide conftest.

A test that cannot run must SAY so, not fail: on a host with no device to give it (no card visible to the process,
or a GPU runtime installed without its driver), a card test skips by name. The condition and the conversion live in
`tests/_no_device.py`, the engine suite's copy of the library suite's own `tests/_no_device.py` (the library owns the
device question; its door, `nbxtensor.device.count()`, is what is asked; the library lives in its own repository and
ships no test helper, so the engine's suite carries the file, byte for byte), and this file registers its hooks. Its
docstring says how "no driver" is told from "a broken driver": a host whose driver is there and refuses is never
armed, and its failures stay failures. (Measured on 2026-09-16 under `CUDA_VISIBLE_DEVICES=`: 50 failures, 42 of them
the absence of a card; on 2026-11-13 on a host whose runtime has no driver: 169.)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------------------------------------------------
# A card-less suite never writes the real home, whatever the caller sets.
#
# The engine keeps its per-user state under its home (`neurobrix.core.paths.engine_home()`: $NEUROBRIX_HOME, else
# `~/.neurobrix/paths.json`'s `home`, else ~/.neurobrix): the replay cache (also read by the library through
# $NEUROBRIX_REPLAY_CACHE), the setup probe cache, the daemon's directory and its request spool, the hardware profiles,
# the calibration store, the render checkpoints, the license acceptances, the update check, the quantized weight cache;
# the cache and the store follow the home unless $NEUROBRIX_CACHE / $NEUROBRIX_STORE name them; the machine's
# configuration is `~/.neurobrix/config/paths.json` (`paths.CONFIG_FILE`). Before this block a unit run wrote several of
# them into the real home (the probe cache and the spool of the account that ran it).
#
# So, before the engine is imported, the process's home is a session directory of its own, and each test runs in a
# home of its own (`_isolated_home`, autouse): the variables set, and every module constant computed from the real
# home (a path under it, `DAEMON_DIR`, `GENERATED_DIR`, `CONFIG_FILE`, ...) re-pointed into the test's home. A test
# that needs the real home asks for it by name: the `real_home` fixture. `installed_container` reads the real cache
# (a model installed on this machine) and writes nothing.
# ---------------------------------------------------------------------------------------------------------------------
import contextlib as _contextlib
import json as _json
import os as _os
import shutil as _shutil
import tempfile as _tempfile

#: the variables that place the engine's per-user state, as the caller set them (None: unset)
HOME_VARIABLES = ("NEUROBRIX_HOME", "NEUROBRIX_CACHE", "NEUROBRIX_STORE", "NEUROBRIX_REPLAY_CACHE")
#: master -> xdist workers carrier so workers inherit the caller's original variables, not the master's `_SESSION_HOME`
_REAL_ENV_CARRIER = "_NBX_TEST_REAL_ENV"


def _capture_real_env() -> dict:
    raw = _os.environ.get(_REAL_ENV_CARRIER)
    if raw and "PYTEST_XDIST_WORKER" in _os.environ:
        try:
            payload = _json.loads(raw)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and _os.environ.get("NEUROBRIX_HOME") == payload.get("session_home"):
            env = payload.get("env")
            if isinstance(env, dict):
                return {k: env.get(k) for k in HOME_VARIABLES}
    return {k: _os.environ.get(k) for k in HOME_VARIABLES}


def _apply_env(env: dict) -> None:
    for k, v in env.items():
        if v is None:
            _os.environ.pop(k, None)
        else:
            _os.environ[k] = v


REAL_ENV = _capture_real_env()
_apply_env(REAL_ENV)
from neurobrix.core import paths as _paths  # noqa: E402
REAL_CONFIG_FILE = _paths.CONFIG_FILE
#: every root the real per-user state can sit under: the default home, the configured one, the caller's variables
REAL_ROOTS = tuple(dict.fromkeys(
    [Path.home() / ".neurobrix", _paths.engine_home()]
    + [Path(v).expanduser() for v in REAL_ENV.values() if v]))
#: the real home, cache and store as the caller's environment resolves them (what `real_home` puts back)
REAL_HOME = _paths.engine_home()
try:
    REAL_CACHE, REAL_STORE = (_paths.cache_dir(create=False), _paths.store_dir(create=False))
except _paths.PathNotConfigured:                    # a configured location that is not there: named by the engine
    REAL_CACHE, REAL_STORE = (REAL_HOME / "cache", REAL_HOME / "store")
_REPO = Path(__file__).resolve().parents[1]
_SESSION_HOME = Path(_tempfile.mkdtemp(prefix="nbx-test-home-"))
#: the prefix of every home this suite makes; a constant computed under one is re-pointed too
_HOME_PREFIX = "nbx-test-home-"


def _point_home_at(home: Path, setenv, delenv) -> None:
    home.mkdir(parents=True, exist_ok=True)
    setenv("NEUROBRIX_HOME", str(home))
    setenv("NEUROBRIX_REPLAY_CACHE", str(home / ".cache" / "triton" / "replay_cache"))
    delenv("NEUROBRIX_CACHE")
    delenv("NEUROBRIX_STORE")


_os.environ[_REAL_ENV_CARRIER] = _json.dumps({"env": REAL_ENV, "session_home": str(_SESSION_HOME)})
_point_home_at(_SESSION_HOME, _os.environ.__setitem__, lambda k: _os.environ.pop(k, None))


def _under(value, roots):
    """(root, relative part) when `value` is a path under one of `roots`, else None."""
    if not isinstance(value, (str, Path)) or (isinstance(value, str) and not _os.path.isabs(value)):
        return None
    p = Path(value)
    for root in roots:
        try:
            return root, p.relative_to(root)
        except ValueError:
            continue
    return None


def _made_home(value):
    """The relative part of a path under a home this suite made (a constant computed while one was in force)."""
    if not isinstance(value, (str, Path)) or (isinstance(value, str) and not _os.path.isabs(value)):
        return None
    parts = Path(value).parts
    for i, part in enumerate(parts):
        if part.startswith((_HOME_PREFIX, "nbx_test_home")):
            return Path(*parts[i + 1:]) if i + 1 < len(parts) else Path()
    return None


#: module name -> the names of its upper-case constants, read once per module (a constant's name does not change)
_CONSTANT_NAMES = {}


def _constant_names(name, module):
    names = _CONSTANT_NAMES.get(name)
    if names is None:
        names = _CONSTANT_NAMES[name] = tuple(
            a for a in list(vars(module)) if a.lstrip("_")[:1].isupper() and a.lstrip("_").replace("_", "").isupper())
    return names


def _ours(name, module) -> bool:
    """The engine, its library, and every module of this repository (its tools and benchmarks compute `CACHE` and
    the like at their import)."""
    if name.startswith(("neurobrix", "nbxtensor")):
        return True
    f = getattr(module, "__file__", None)
    return bool(f) and str(f).startswith(str(_REPO) + _os.sep)


def _home_constants(real: bool = True, made: bool = True):
    """(module, name, relative part, type) of every upper-case module constant of the engine, its library or this
    repository that is a path under a real root (`real`) or under a home this suite made (`made`)."""
    found = []
    for name, module in list(sys.modules.items()):
        if module is None or module is sys.modules.get(__name__) or not _ours(name, module):
            continue                    # this module's REAL_* constants keep the real paths real_home restores
        for attr in _constant_names(name, module):
            value = getattr(module, attr, None)
            hit = _under(value, REAL_ROOTS) if real else None
            rel = hit[1] if hit else (_made_home(value) if made else None)
            if rel is not None:
                found.append((module, attr, rel, type(value)))
    return found


@_contextlib.contextmanager
def real_home_environment():
    """The caller's own home for the duration: its variables, and `paths.CONFIG_FILE` as the engine computed it."""
    saved = {k: _os.environ.get(k) for k in HOME_VARIABLES}
    config_file = _paths.CONFIG_FILE
    try:
        for k, v in REAL_ENV.items():
            if v is None:
                _os.environ.pop(k, None)
            else:
                _os.environ[k] = v
        _paths.CONFIG_FILE = REAL_CONFIG_FILE
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                _os.environ.pop(k, None)
            else:
                _os.environ[k] = v
        _paths.CONFIG_FILE = config_file


def _real_of(rel: Path) -> Path:
    """Where a path relative to a made home sits in the real one: the cache and the store where the caller keeps them."""
    head = rel.parts[:1]
    if head == ("cache",):
        return REAL_CACHE.joinpath(*rel.parts[1:])
    if head == ("store",):
        return REAL_STORE.joinpath(*rel.parts[1:])
    return REAL_HOME / rel


@pytest.fixture
def real_home(monkeypatch):
    """The real home, asked for by name: the test runs with the caller's variables, and every constant a module
    computed under a home this suite made points back at the real one; the test may write there. Only the tests that
    read this machine's installed models or its generated hardware profile ask for it."""
    for module, attr, rel, kind in _home_constants(real=False):
        monkeypatch.setattr(module, attr, kind(_real_of(rel)) if kind is not str else str(_real_of(rel)))
    with real_home_environment():
        yield Path(_paths.engine_home())


@pytest.fixture
def real_home_roots():
    """Every root the real per-user state can sit under (`REAL_ROOTS`), for the cell that proves it untouched."""
    return REAL_ROOTS


@pytest.fixture(autouse=True)
def _isolated_home(request, monkeypatch, tmp_path_factory):
    """Each test in a home of its own (see the block above); `real_home` opts out."""
    if "real_home" in request.fixturenames:
        yield None
        return
    home = tmp_path_factory.mktemp("nbx_test_home", numbered=True)
    _point_home_at(home, monkeypatch.setenv, lambda k: monkeypatch.delenv(k, raising=False))
    for module, attr, rel, kind in _home_constants():
        monkeypatch.setattr(module, attr, kind(home / rel) if kind is not str else str(home / rel))
    yield home


def pytest_unconfigure(config):
    _shutil.rmtree(_SESSION_HOME, ignore_errors=True)


def _no_device_module():
    name = "_no_device"
    if name not in sys.modules:
        path = Path(__file__).resolve().parent / "_no_device.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_ND = _no_device_module()
pytest_configure = _ND.pytest_configure
pytest_runtest_setup = _ND.pytest_runtest_setup
pytest_runtest_call = _ND.pytest_runtest_call
pytest_make_collect_report = _ND.pytest_make_collect_report


@pytest.fixture
def tl_dot_gemms(monkeypatch):
    """The bound profile with its matrix unit undeclared: every GEMM keeps its tl.dot kernel and its key.

    A cell that asserts a GEMM's or a flash call's autotune KEY speaks of that path. On a profile that declares
    `matrix_unit` (Volta's m8n8k4, its fp32 split included) the unit takes those launches with no key
    (`launch_keys.matrix_unit_takes`), so such a cell bound to the V100 profile went red the day the unit
    was declared - the key it asserts is still the one an arch without the unit launches. The ONE decision
    point, `nbxtensor.tuning.without_matrix_unit`, answers `{}` (what it answers for a profile that declares none); the
    unit's own placement is asserted by the cells that leave it declared."""
    from nbxtensor import tuning
    with tuning.without_matrix_unit():
        yield


def installed_container(name: str, weights_read: bool = False) -> Path:
    """The container `name` in the cache the ENGINE resolves, or a skip that names it and the path.

    THE ONE PLACE a test learns whether a real container is on this machine. The cache root is
    `neurobrix.core.paths.cache_dir()` - `NEUROBRIX_CACHE`, then `~/.neurobrix/paths.json`, then the
    default - never a literal in a test: a literal is blind to where another machine keeps its
    models, and blind to the run that hides the cache to prove this very skip.

    Installed means extracted: its `manifest.json` is there, the first file every reader opens.
    Absent is not a result, so it is a SKIP, by name - before 2026-10-12 a machine without a model
    (the M4, 140 failed + 14 errors under tests/unit/{prism,runtime}) reported one red per test that
    plans it, and a real red drowned in them. Everything PAST the manifest - a missing component, a
    graph that will not load - is the container's defect and fails, so this helper is called first
    and never wrapped in a try.

    A container built before the contract's `creator_dtype` is served with the registry's own values, as a view that
    leaves the installed one untouched and holds no weight values (`tests/unit/_pre_contract_prompts.with_creator_dtypes`);
    a test that computes with the weights passes `weights_read=True` and is refused such a container."""
    from neurobrix.core import paths
    from tests.unit._pre_contract_prompts import with_creator_dtypes
    with real_home_environment():                 # the machine's installed models: read, never written
        root = paths.cache_dir(create=False) / name
    if not (root / "manifest.json").is_file():
        pytest.skip(f"container {name} not installed at {root}")
    return with_creator_dtypes(root, weights_read)

# The engine provides its tensor library with what the library does not own (src/neurobrix/triton/_nbxtensor_host.py): a test
# that imports nbxtensor alone runs under the engine all the same, whatever test ran before it.
import neurobrix  # noqa: E402,F401
try:
    import nbxtensor as _nbxtensor  # noqa: F401
except ImportError:
    pass
else:
    import neurobrix.triton._nbxtensor_host as _nbxtensor_host
    _nbxtensor_host.install()

# No test asks the real package index: every `neurobrix` the suite starts (in process or as a child) runs with the
# update check off; tests/unit/cli/test_the_engine_says_when_it_is_behind_the_index.py turns it on against a fake one.
import os as _os  # noqa: E402
_os.environ["NEUROBRIX_NO_UPDATE_CHECK"] = "1"


@pytest.fixture
def engine_log(caplog):
    """The engine's lines as a test reads them: `engine_log()` returns the text of every record the `neurobrix.*` and
    `nbxtensor.*` loggers emitted since the last call (every level - what `-v` / NBX_LOG=debug prints), and consumes
    them, as `capsys.readouterr()` does. The engine logs; it does not print (nbxtensor/terminal.py): a test that read its
    lines from stdout reads them here."""
    import logging
    caplog.set_level(logging.DEBUG, logger="neurobrix")
    caplog.set_level(logging.DEBUG, logger="nbxtensor")

    def text() -> str:
        out = "\n".join(r.getMessage() for r in caplog.records)
        caplog.clear()
        return out
    return text


@pytest.fixture(autouse=True)
def _logging_restored():
    """Each test leaves the logging as it found it. A command a test drives (`neurobrix.cli.main`, `plan`, `import`)
    configures the terminal the way a process does once (`cli/terminal.configure`: the `neurobrix` and `nbxtensor`
    levels, the root's level and its one stderr handler) and never undoes it; a later test that reads the engine's INFO
    lines through `caplog` then read nothing (the Triton fusion store's and the chunked prefill's log cells, red in the
    full run only)."""
    import logging
    named = ("neurobrix", "nbxtensor")
    root = logging.getLogger()
    saved = {n: (logging.getLogger(n).level, list(logging.getLogger(n).handlers), logging.getLogger(n).propagate,
                 logging.getLogger(n).disabled) for n in named}
    root_level, disable = root.level, logging.root.manager.disable
    terminal = sys.modules.get("neurobrix.cli.terminal")
    term = (terminal._HANDLER, list(terminal._TRACEBACKS)) if terminal is not None else (None, [False])
    yield
    for n, (level, handlers, propagate, disabled) in saved.items():
        lg = logging.getLogger(n)
        lg.setLevel(level)
        lg.handlers[:] = handlers
        lg.propagate, lg.disabled = propagate, disabled
    root.setLevel(root_level)                 # the root's handlers are pytest's own capture: only the terminal's goes
    logging.disable(disable)
    terminal = sys.modules.get("neurobrix.cli.terminal")
    if terminal is not None:
        if terminal._HANDLER is not None and terminal._HANDLER is not term[0]:
            root.removeHandler(terminal._HANDLER)
        terminal._HANDLER, terminal._TRACEBACKS[:] = term[0], term[1]


@pytest.fixture(autouse=True)
def _branch_door_unchosen():
    """Each test starts with no branch chosen (`neurobrix.branch_door`) and no profile declared to a branch's facts
    twin: a process runs one branch, and a test process runs many commands one after the other, each choosing its own
    (the side whose vendor files it reads, `core/config/loader._side`)."""
    from neurobrix import branch_door
    from neurobrix.core.config import loader
    branch_door._CHOSEN[0] = loader._DECLARED_TO[0] = None     # nor any prism loader's declaration (`declare_facts`)
    yield
    branch_door._CHOSEN[0] = loader._DECLARED_TO[0] = None


@pytest.fixture(autouse=True)
def _library_bindings_restored():
    """Each test leaves the library's process bindings as it found them, whatever its outcome and whatever file it sits
    in: the hardware profile and the kernels' float64 declared to the library (`nbxtensor.tuning.bind_hardware`, which
    restores them and the ladder cache at its exit), the compile target unbound (`backend.launcher.bind_target(None)`:
    the host's driver answers again, what the first test of a process starts from) and the device description in force
    forgotten (`nbxtensor.backend.device_files.forget`: read again under that target at its next use).

    A census, a benchmark or a tool binds them for a one-shot process and keeps them; a test process is not one-shot.
    Before 2026-12-24 only the census and tools directories restored the target: the benchmark's `bind_profile` left
    the V100 target bound for every file after it in the worker, and the vendor-tile convolution cell priced a small
    convolution as lighter in chunks (red after it, green alone; `tests/unit/test_suite_order_isolation.py`). In 2026-09
    the same leak compiled every later kernel test for NVIDIA on a Mac (about 412 reds in an in-order run). Without the
    library there is nothing to restore."""
    if importlib.util.find_spec("nbxtensor") is None:
        yield
        return
    from nbxtensor import tuning
    from nbxtensor.backend import device_files, launcher     # the modules, not a door a test may have replaced
    with tuning.bind_hardware(None):
        try:
            yield
        finally:
            launcher.bind_target(None)
            device_files.forget()


@pytest.fixture
def branch_side(request, _branch_door_unchosen):
    """THE fixture of a test that reads a vendor file outside a command that chose its branch: the branch door's choice
    set to the side the test's `branch_side` mark names ("triton" when it names none) - a vendor file is refused by
    name to a process that chose no side (`core/config/loader._side`). Reset after the test by `_branch_door_unchosen`.
    Applied per file: `pytestmark = pytest.mark.usefixtures("branch_side")`."""
    from neurobrix import branch_door
    mark = request.node.get_closest_marker("branch_side")
    branch_door._CHOSEN[0] = mark.args[0] if mark else "triton"
    yield branch_door._CHOSEN[0]
