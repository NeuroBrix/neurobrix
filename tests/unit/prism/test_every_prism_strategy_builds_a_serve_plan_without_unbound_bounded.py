"""Every Prism strategy (single_gpu, layer_streaming, cpu_*, multi-card) must build a
SERVE plan for a text model on BOTH PyTorch and Triton branches, computing `_bounded`
from the plan itself rather than leaving it unbound outside multi-card.

A missing container when NEUROBRIX_TEST_MODEL_DIR is configured is a FAILURE, never a skip.
"""
import copy
import os
from pathlib import Path
import pytest

from neurobrix.nbx import NBXContainer
from neurobrix.pytorch.prism import InputConfig as PtInputConfig, PrismSolver as PtPrismSolver
from neurobrix.triton.prism import InputConfig as TrInputConfig, PrismSolver as TrPrismSolver
from tests.unit.prism._pinned_machine import (
    APPLE_M4_PRO,
    V100_16GB,
    no_door,
    pin_host,
    profile,
)

MODEL_DIR_ENV = "NEUROBRIX_TEST_MODEL_DIR"
GRANITE = "granite-3.1-1b-a400m-instruct"
QWEN7B = "Qwen2.5-Coder-7B-Instruct"

BRANCHES = [
    ("pytorch", PtPrismSolver, PtInputConfig, "compiled"),
    ("triton", TrPrismSolver, TrInputConfig, "triton"),
]


def _load_v02(name: str) -> NBXContainer:
    raw_dir = os.environ.get(MODEL_DIR_ENV, "").strip()
    if not raw_dir:
        pytest.skip(f"{MODEL_DIR_ENV} is not set")
    base = Path(raw_dir)
    if not base.is_dir():
        pytest.fail(f"{MODEL_DIR_ENV} directory does not exist: {base}")
    root = base / name
    if not root.is_dir():
        pytest.fail(f"Required v0.2 container missing at {root}")
    return NBXContainer.load(str(root))


@pytest.mark.parametrize("branch,solver_cls,ic_cls,mode", BRANCHES)
def test_single_gpu_serve_plan_on_one_v100_16gb(monkeypatch, branch, solver_cls, ic_cls, mode):
    no_door(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "idle host")
    c = _load_v02(GRANITE)
    p = solver_cls().solve_smart(c, profile(V100_16GB), ic_cls(batch_size=1), serve_mode=True, mode=mode)
    assert p.strategy in ("single_gpu", "single_gpu_lifecycle"), (branch, p.strategy)
    assert p.kv_cache_plan is not None, (branch, p.strategy)


@pytest.mark.parametrize("branch,solver_cls,ic_cls,mode", BRANCHES)
def test_single_gpu_serve_plan_on_mac_m4_pro(monkeypatch, branch, solver_cls, ic_cls, mode):
    no_door(monkeypatch)
    pin_host(monkeypatch, 24576, 18186, "idle Mac M4 Pro")
    c = _load_v02(GRANITE)
    p = solver_cls().solve_smart(c, profile(APPLE_M4_PRO), ic_cls(batch_size=1), serve_mode=True, mode=mode)
    assert p.strategy in ("single_gpu", "single_gpu_lifecycle"), (branch, p.strategy)
    assert p.kv_cache_plan is not None, (branch, p.strategy)


@pytest.mark.parametrize("branch,solver_cls,ic_cls,mode", BRANCHES)
def test_layer_streaming_serve_plan(monkeypatch, branch, solver_cls, ic_cls, mode):
    no_door(monkeypatch)
    pin_host(monkeypatch, 24576, 10240, "constrained unified host")
    tight_mac = copy.deepcopy(APPLE_M4_PRO)
    for dev in tight_mac["devices"]:
        dev["vram_mb"] = 8192
        dev["usable_mb"] = 6144
        dev["free_mb"] = 6144
    c = _load_v02(QWEN7B)
    p = solver_cls().solve_smart(c, profile(tight_mac), ic_cls(batch_size=1), serve_mode=True, mode=mode)
    assert p.strategy in ("layer_streaming", "zero3", "cpu_streaming", "cpu_execution"), (branch, p.strategy)
    assert p.kv_cache_plan is not None, (branch, p.strategy)


@pytest.mark.parametrize("branch,solver_cls,ic_cls,mode", BRANCHES)
def test_cpu_serve_plan(monkeypatch, branch, solver_cls, ic_cls, mode):
    no_door(monkeypatch)
    pin_host(monkeypatch, 65536, 48000, "cpu-only host")
    cpu_spec = copy.deepcopy(V100_16GB)
    cpu_spec["devices"] = []
    c = _load_v02(GRANITE)
    p = solver_cls().solve_smart(c, profile(cpu_spec), ic_cls(batch_size=1), serve_mode=True, mode=mode)
    assert p.strategy in ("cpu_execution", "cpu_streaming"), (branch, p.strategy)
    assert p.kv_cache_plan is not None, (branch, p.strategy)


@pytest.mark.parametrize("branch,solver_cls,ic_cls,mode", BRANCHES)
def test_multi_card_serve_plan(monkeypatch, branch, solver_cls, ic_cls, mode):
    no_door(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "idle dual-V100 host")
    dual_spec = copy.deepcopy(V100_16GB)
    d0 = copy.deepcopy(dual_spec["devices"][0])
    d1 = copy.deepcopy(dual_spec["devices"][0])
    d0["index"] = 0
    d1["index"] = 1
    dual_spec["devices"] = [d0, d1]
    c = _load_v02(QWEN7B)
    p = solver_cls().solve_smart(c, profile(dual_spec), ic_cls(batch_size=1), serve_mode=True, mode=mode)
    assert p.kv_cache_plan is not None, (branch, p.strategy)
