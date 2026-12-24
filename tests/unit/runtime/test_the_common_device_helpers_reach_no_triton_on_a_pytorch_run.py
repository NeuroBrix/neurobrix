"""The common device helpers a PyTorch run reaches import no nbxtensor and no Triton package (R34).

`core/device_utils.py`, `core/runtime/runtime_growth.py`, `core/config/loader.py` and the `run`, `doctor` and `upscale`
commands imported nbxtensor at their top, so a `--compiled` or `--sequential` run loaded the Triton library through
them. Now the Triton branch's readings are imported only on that branch (`neurobrix.triton.device_ops`, the Triton
growth reading, the commands' Triton drains), the PyTorch branch reads its device through torch, and the device-name
arch string is an engine-neutral rule in core that matches the library's.

The import proof runs in a child process with nbxtensor, `neurobrix.triton`, `neurobrix.kernels` and `triton` refused
(the test process itself loads nbxtensor through tests/conftest.py).
"""
from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

from tests.unit.child_env import child_env

SRC = Path(__file__).resolve().parents[3] / "src"

_CHILD = textwrap.dedent("""
    import sys, types
    from pathlib import Path

    class Refuse:
        def find_spec(self, name, path=None, target=None):
            if (name.split(".")[0] in ("nbxtensor", "triton") or name.startswith("neurobrix.triton")
                    or name.startswith("neurobrix.kernels")):
                raise ImportError("refused R34: " + name)

    sys.meta_path.insert(0, Refuse())

    # the ATen branch owns the device: a torch stand-in whose CUDA calls are recorded (no card here)
    calls = []
    cuda = types.SimpleNamespace(
        synchronize=lambda d: calls.append(("synchronize", d.type, d.index)),
        empty_cache=lambda: calls.append(("empty_cache",)),
        memory_allocated=lambda i: 3 * 2**20, memory_reserved=lambda i: 5 * 2**20,
        get_device_properties=lambda i: types.SimpleNamespace(total_memory=16 * 2**20))
    sys.modules["torch"] = types.SimpleNamespace(
        cuda=cuda, device=lambda d: types.SimpleNamespace(type=str(d).partition(":")[0], index=int(str(d).partition(":")[2] or 0)))

    import neurobrix.cli.commands.run as run
    import neurobrix.cli.commands.doctor  # noqa: F401
    import neurobrix.cli.commands.upscale  # noqa: F401
    import neurobrix.pytorch.strategies.value_parking  # noqa: F401
    from neurobrix import branch_door
    branch_door._CHOSEN = ["pytorch"]
    from neurobrix.core import device_utils as du
    from neurobrix.core.config import loader
    from neurobrix.core.runtime import runtime_growth as rg

    du.device_sync("cuda:1")
    du.device_empty_cache("cuda:1")
    stats = du.device_memory_stats("cuda:1")
    assert calls == [("synchronize", "cuda", 1), ("empty_cache",)], calls
    assert stats == {"allocated_mb": 3.0, "reserved_mb": 5.0, "total_mb": 16.0, "free_mb": 11.0}, stats
    assert loader.device_arch_string("Apple M4 Pro") == "apple-m4-pro"

    card = types.SimpleNamespace(index=0, has_unified_memory=True)
    for mode in ("compiled", "sequential"):        # unified memory: the sampler reads its growth, no baseline
        assert run.growth_baseline(mode, types.SimpleNamespace(devices=[card])) is None
    from neurobrix.pytorch.core.runtime import runtime_growth as reader      # a discrete card's, PyTorch's own reader
    sys.modules["torch"].version = types.SimpleNamespace(cuda=None)
    assert reader.untracked_mb([0]) is None

    rg._root = lambda: Path(sys.argv[1])           # the PyTorch growth record, written with no Triton import
    assert rg.record("m", "compiled", "apple_silicon", {0: 10.0}, {0: 25.0}) == 15.0
    assert rg.load("m", "compiled", "apple_silicon") == 15.0

    loaded = sorted(m for m in sys.modules if m.split(".")[0] == "nbxtensor" or m.startswith(("neurobrix.triton", "neurobrix.kernels")))
    assert not loaded, loaded
    print("R34-OK")
""")


def test_a_pytorch_run_reads_its_device_and_growth_with_no_triton_import(tmp_path):
    out = subprocess.run([sys.executable, "-c", _CHILD, str(tmp_path)], capture_output=True, text=True,
                         env=child_env({"PYTHONPATH": str(SRC), "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"}),
                         cwd=str(tmp_path), timeout=300)
    assert out.returncode == 0 and "R34-OK" in out.stdout, out.stdout[-2000:] + out.stderr[-4000:]


def test_the_executor_imports_no_triton_library_at_its_top():
    """graph_executor still imports a dtype module that loads nbxtensor (a later change), so its import cannot be proven
    yet in the child: its OWN module-level imports name neither nbxtensor nor the Triton packages."""
    tree = ast.parse((SRC / "neurobrix" / "core" / "runtime" / "graph_executor.py").read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [a.name for n in top if isinstance(n, ast.Import) for a in n.names]
    names += [n.module for n in top if isinstance(n, ast.ImportFrom) and n.module]
    bad = [m for m in names if m.split(".")[0] == "nbxtensor" or m.startswith(("neurobrix.triton", "neurobrix.kernels"))]
    assert not bad, bad


def test_the_engine_arch_string_is_the_librarys():
    from nbxtensor.backend.device_names import arch_string as lib
    from neurobrix.core.device_utils import device_arch_string as eng
    for model in (None, "", "Apple M4 Pro", " Tesla V100-SXM2-32GB ", "NVIDIA GeForce RTX 4090", "AMD Instinct MI300X"):
        assert eng(model) == lib(model), model


def test_the_triton_branch_reads_its_card_through_the_library(monkeypatch):
    """With no torch in the process, the common helpers take the Triton branch's readings (`triton/device_ops.py`)."""
    from nbxtensor import device as nd, memory as nm
    from neurobrix.core import device_utils as du
    from neurobrix.triton import device_ops
    assert (device_ops.drain, device_ops.release_cached) == (nd.drain, nm.release_cached)    # the library's own
    seen = []
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    monkeypatch.setattr(device_ops, "drain", lambda i: seen.append(("drain", i)))
    monkeypatch.setattr(device_ops, "release_cached", lambda: seen.append(("pool",)))
    monkeypatch.setattr(nd, "mem_info", lambda i: (6 * 2**20, 16 * 2**20))
    monkeypatch.setattr(nm, "bytes_in_use", lambda i: 2 * 2**20)
    du.device_sync("cuda:2")
    du.device_empty_cache("cuda:2")
    assert seen == [("drain", 2), ("pool",)]
    assert du.device_memory_stats("cuda:2") == {"allocated_mb": 2.0, "reserved_mb": 10.0, "total_mb": 16.0,
                                                 "free_mb": 6.0}
