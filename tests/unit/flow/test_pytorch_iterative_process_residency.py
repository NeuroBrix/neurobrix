"""Unit tests for PyTorch IterativeProcessHandler._unload_component under eager, transient, lazy, and persistent modes."""
from __future__ import annotations

from types import SimpleNamespace

from neurobrix.pytorch.core.flow import iterative_process as pt_ip


def _make_iter_flow(loading_mode: str, persistent_mode: bool = False, transient_components=(), comp: str = "text_encoder"):
    unloads, releases = [], []
    ctx = SimpleNamespace(
        persistent_mode=persistent_mode,
        primary_device="cuda:0",
        plan=SimpleNamespace(loading_mode=loading_mode, transient_components=transient_components),
        executors={comp: SimpleNamespace()},
    )
    flow = pt_ip.IterativeProcessHandler.__new__(pt_ip.IterativeProcessHandler)
    flow.ctx = ctx
    flow._unload_component_weights = lambda c: unloads.append(c)
    return flow, unloads, releases


def test_pytorch_iterative_process_unload_component(monkeypatch):
    releases = []
    monkeypatch.setattr(pt_ip, "release_flow_memory", lambda dev: releases.append(dev))

    # Eager non-transient stays resident when force=False.
    f_eager, u_eager, _ = _make_iter_flow("eager")
    f_eager._unload_component("text_encoder")
    assert u_eager == [] and releases == []

    # Eager transient component MUST unload to honor Prism SINGLE_GPU_LIFECYCLE budget.
    f_trans, u_trans, _ = _make_iter_flow("eager", transient_components=("text_encoder",))
    f_trans._unload_component("text_encoder")
    assert u_trans == ["text_encoder"] and releases == ["cuda:0"]

    # force=True unloads even when eager non-transient.
    releases.clear()
    f_eager._unload_component("text_encoder", force=True)
    assert u_eager == ["text_encoder"] and releases == ["cuda:0"]

    # Lazy unloads.
    releases.clear()
    f_lazy, u_lazy, _ = _make_iter_flow("lazy")
    f_lazy._unload_component("text_encoder")
    assert u_lazy == ["text_encoder"] and releases == ["cuda:0"]

    # Persistent mode never unloads even with force=True.
    releases.clear()
    f_pers, u_pers, _ = _make_iter_flow("lazy", persistent_mode=True)
    f_pers._unload_component("text_encoder", force=True)
    assert u_pers == [] and releases == []
