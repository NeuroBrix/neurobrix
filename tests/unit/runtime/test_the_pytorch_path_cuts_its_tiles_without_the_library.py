"""A compiled or sequential run sizes its tiles, its attention chunks and its KV pages without the library (red line
R34): the PyTorch branch's own sizes (`neurobrix/pytorch/tiling_sizes.py`) and page bookkeeping
(`neurobrix/pytorch/kv_pages.py`), in the planner and in the runtime alike.

What each test would do if the code were wrong:
  1. the AST scan names every file of the PyTorch path that imports the library's tiling sizes, its tiling table, its
     page bookkeeping or its paged decode module (red on f74a3cba4: pytorch/prism/solver.py, profiler.py,
     attention_scratch.py, core/module/tiling_engine.py, pytorch/core/runtime/graph/device_attention.py,
     core/module/cache/factory.py, core/runtime/graph/paged_kv_cache.py), and every compiled-only file of them that
     still reaches the Triton branch, the kernels package or the branch door;
  2. a child process with those library modules, `neurobrix.triton` and `neurobrix.kernels` refused at import, on the
     PyTorch branch, runs every tiling read of those files: an import of any of them on that path fails it by name.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "src" / "neurobrix"

#: the library's tiling and page modules the PyTorch branch never imports (it keeps its own twins)
LIBRARY_TILING = ("nbxtensor.ops.tiling_sizes", "nbxtensor.ops.tiling_policy", "nbxtensor.memory.pages",
                  "nbxtensor.ops.paged_decode_attn")

#: the PyTorch path's files that size tiles, attention chunks or KV pages
PYTORCH_PATH = ("pytorch/tiling_sizes.py", "pytorch/kv_pages.py", "pytorch/prism/solver.py",
                "pytorch/prism/profiler.py", "pytorch/prism/attention_scratch.py", "core/module/operation_splitter.py",
                "pytorch/core/module/tiling_engine.py", "pytorch/core/module/operation_splitter.py", "pytorch/operation_split_sizes.py", "pytorch/core/runtime/graph/device_attention.py",
                "pytorch/core/module/cache/factory.py", "pytorch/core/runtime/graph/paged_kv_cache.py")

#: those that only a PyTorch run reaches: they import their own side directly, never the other one nor the door
COMPILED_ONLY = ("pytorch/tiling_sizes.py", "pytorch/kv_pages.py", "pytorch/core/module/tiling_engine.py", "pytorch/core/module/operation_splitter.py", "pytorch/operation_split_sizes.py",
                 "pytorch/core/runtime/graph/device_attention.py",
                 "pytorch/core/module/cache/factory.py", "pytorch/core/runtime/graph/paged_kv_cache.py")


def _imports(path: Path):
    """(line, module) of every import of the file, a `from X import Y` read as both X and X.Y (none for a file the
    tree does not hold yet: the child process below runs what the files import)."""
    out = []
    if not path.is_file():
        return out
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            out += [(n.lineno, a.name) for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out.append((n.lineno, n.module))
            out += [(n.lineno, f"{n.module}.{a.name}") for a in n.names]
    return out


def _is_under(module: str, roots) -> bool:
    return any(module == r or module.startswith(r + ".") for r in roots)


def test_no_file_of_the_pytorch_path_imports_the_librarys_tiling():
    found = [f"{rel}:{line} {mod}" for rel in PYTORCH_PATH for line, mod in _imports(ENGINE / rel)
             if _is_under(mod, LIBRARY_TILING)]
    assert not found, "the PyTorch path imports the library's tiling or pages (R34):\n  " + "\n  ".join(found)


def test_a_compiled_only_file_imports_its_own_side_only():
    found = []
    for rel in COMPILED_ONLY:
        found += [f"{rel}:{line} {mod}" for line, mod in _imports(ENGINE / rel)
                  if _is_under(mod, ("nbxtensor.ops", "nbxtensor.memory", "neurobrix.triton", "neurobrix.kernels",
                                     "neurobrix.branch_door"))]
    assert not found, "a compiled-only file reaches the other branch or the door:\n  " + "\n  ".join(found)


def test_the_tiling_engine_imports_no_library_at_its_top():
    """The TilingEngine serves both branches: at its top it imports neither the library nor a side (it asks the
    branch door for the tiling sizes of the branch the process runs)."""
    tree = ast.parse((ENGINE / "core/module/operation_splitter.py").read_text())
    top = []
    for n in tree.body:
        if isinstance(n, ast.Import):
            top += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module:
            top.append(n.module)
    assert not [m for m in top if _is_under(m, ("nbxtensor", "neurobrix.triton", "neurobrix.kernels",
                                                "neurobrix.pytorch"))], top


_CHILD = textwrap.dedent("""
    import importlib.abc, sys
    REFUSED = %r
    class Refuse(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if any(name == r or name.startswith(r + ".") for r in REFUSED):
                raise ImportError(f"R34: the PyTorch path imported {name}")
            return None
    sys.meta_path.insert(0, Refuse())
    for m in list(sys.modules):
        if any(m == r or m.startswith(r + ".") for r in REFUSED):
            del sys.modules[m]
    from types import SimpleNamespace
    import torch
    from neurobrix import branch_door
    assert branch_door.choose("compiled") == "pytorch"

    # the PyTorch engine's TilingEngine: its overlap, the chunked conv3d, the residual chain and in-place thresholds
    from neurobrix.pytorch.core.module import operation_splitter as ops, tiling_engine as te
    tsz = branch_door.module("tiling_sizes")
    assert tsz.__name__ == "neurobrix.pytorch.tiling_sizes", tsz.__name__
    x, w = torch.randn(1, 2, 5, 4, 4, dtype=torch.float64), torch.randn(3, 2, 3, 3, 3, dtype=torch.float64)
    ref = torch.nn.functional.conv3d(x, w, None, 1, 1, 1)
    got = ops.conv3d_chunked(x, w, None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1)
    assert torch.equal(got, ref)
    assert ops.OperationSplitter._detect_residual_chains(SimpleNamespace(_dag=None)) == []
    graph = {"input_tensor_ids": ["x"], "output_tensor_ids": ["y"],
             "tensors": {"x": {"shape": [1, 3, 64, 64]}, "y": {"shape": [1, 3, 256, 256]}}}
    engine = te.TilingEngine.from_graph(graph, {"config": {"upscale": 4, "window_size": None}})
    assert engine is not None and engine.overlap == 8, engine

    # the compiled attention's chunks: priced by the PyTorch Prism, cut by the compiled engine
    from neurobrix.pytorch.core.runtime.graph import device_attention as da
    from neurobrix.pytorch.prism import attention_scratch as ats
    memory = {"compiled_sdpa_full_scores": True, "compiled_sdpa_chunks_in_flight": 2, "sdpa_math_min_chunk_rows": 32,
              "compiled_sdpa_scores_device_fraction": 0.05}
    plan = ats.chunk_plan(memory, 64 << 20, 1, 8, 4096, 4096)
    assert plan is not None and ats.scratch_bytes(memory, 64 << 20, 1, 8, 4096, 4096) > 0
    da._say(1, 8, 4096, 4096, 64 << 20, plan, 2)

    # the compiled paged KV cache: its page size and its pages
    from neurobrix.pytorch.core.module.cache.factory import paged_params
    tokens, async_release = paged_params(4, 64, 64, "float32", ("cpu", "arm64"), SimpleNamespace(memory_bytes=64 << 20))
    assert tokens > 0 and async_release is False
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
    cfg = KVCacheConfig(num_layers=1, num_kv_heads=2, k_head_dim=4, v_head_dim=4, max_cache_len=128, dtype="float32",
                        initial_cache_len=16, page_tokens=tokens, async_release=False)
    cache = PagedKVCache(cfg, tokens, False)
    k = torch.randn(1, 2, 40, 4)
    got_k, _ = cache.update(0, k, k)
    assert torch.equal(got_k, k)
    cache.clear()

    loaded = sorted(m for m in sys.modules if any(m == r or m.startswith(r + ".") for r in REFUSED))
    assert not loaded, loaded
    print("ok")
""")


def test_a_pytorch_run_cuts_its_tiles_with_the_library_refused():
    refused = LIBRARY_TILING + ("neurobrix.triton", "neurobrix.kernels")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.run([sys.executable, "-c", _CHILD % (refused,)], capture_output=True, text=True, timeout=300,
                       env=env, cwd=str(ROOT))
    assert p.returncode == 0 and p.stdout.strip().endswith("ok"), (p.stdout[-1500:], p.stderr[-3000:])
