"""Tests for #3923: InputResolver binds flow-staged graph inputs even when topology declares other connections,
and CFGEngine by_branch splits and restores 1D [n] per-branch switch inputs on both branches."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.cfg_steps import CFGSteps
from neurobrix.core.runtime.resolution.input_resolver import InputResolver


class _FakeVR:
    def __init__(self, resolved=None):
        self.resolved = dict(resolved or {})
        self.loop_state = {}

    def set(self, k, v):
        self.resolved[k] = v

    def get(self, k):
        return self.resolved.get(k)


def _make_dag(input_names):
    return {
        "tensors": {
            f"input::{name}": {"tensor_id": f"input::{name}", "input_name": name, "is_input": True}
            for name in input_names
        }
    }


def test_input_resolver_binds_staged_graph_inputs_alongside_declared_connections():
    """When topology.json declares static connections (hidden_states, encoder_hidden_states) on a component,
    dynamic flow-staged graph inputs (skip_self_attention, use_guidance_embedding) in variable_resolver.resolved
    are still bound, while declared connections always keep priority."""
    vr = _FakeVR({
        "global.hidden_states": "LATENT",
        "text_encoder.output_0": "EMBEDS",
        "global.skip_self_attention": "SKIP_GLOBAL",
        "global.use_guidance_embedding": "SWITCH_GLOBAL",
        "transformer.custom_local": "LOCAL_OVERRIDE",
        "global.custom_local": "GLOBAL_SHADOWED",
        # Should NOT overwrite declared connection for encoder_hidden_states
        "global.encoder_hidden_states": "WRONG_GLOBAL_EMBEDS",
    })
    connections_index = {
        "transformer": {
            "hidden_states": ["global.hidden_states"],
            "encoder_hidden_states": ["text_encoder.output_0"],
        }
    }
    executors = {
        "transformer": SimpleNamespace(
            _dag=_make_dag([
                "hidden_states",
                "encoder_hidden_states",
                "skip_self_attention",
                "use_guidance_embedding",
                "custom_local",
                "optional_absent",
            ])
        )
    }
    resolver = InputResolver(
        variable_resolver=vr,
        connections_index=connections_index,
        topology={"connections": []},
        loop_id="loop_0",
        executors=executors,
    )
    out = resolver.resolve_component_inputs("transformer")
    assert out["hidden_states"] == "LATENT"
    assert out["encoder_hidden_states"] == "EMBEDS"
    assert out["skip_self_attention"] == "SKIP_GLOBAL"
    assert out["use_guidance_embedding"] == "SWITCH_GLOBAL"
    assert out["custom_local"] == "LOCAL_OVERRIDE"
    assert "optional_absent" not in out


def test_collect_staged_branch_switches_registers_and_ignores_non_matching():
    """CFGSteps._collect_staged_branch_switches registers 1D [n] staged graph inputs for by_branch splitting
    and restoration, while ignoring already-batched keys and non-1D or wrong-length tensors."""
    vr = _FakeVR({
        "global.use_guidance_embedding": np.array([1, 1], dtype=np.int64),
        "use_guidance_embedding": np.array([1, 1], dtype=np.int64),
        "global.img_ids": np.zeros((2, 3), dtype=np.float32),  # 2D -> ignored
        "global.other_1d": np.array([1, 2, 3], dtype=np.int64),  # len 3 != n=2 -> ignored
    })
    ctx = SimpleNamespace(
        variable_resolver=vr,
        executors={"transformer": SimpleNamespace(_dag=_make_dag(["use_guidance_embedding", "img_ids", "other_1d"]))},
    )

    class _DummyCFG(CFGSteps):
        def __init__(self, c):
            self._ctx = c

    cfg = _DummyCFG(ctx)
    batched = {}
    extra_restore = {}
    cfg._collect_staged_branch_switches("transformer", 2, batched, extra_restore)

    assert "global.use_guidance_embedding" in batched
    assert "use_guidance_embedding" in batched
    assert "global.use_guidance_embedding" in extra_restore
    assert "use_guidance_embedding" in extra_restore
    assert "global.img_ids" not in batched
    assert "global.other_1d" not in batched


def test_pytorch_cfg_by_branch_splits_and_restores_staged_switch():
    """In PyTorch CFGEngine with cfg_split_components, a 1D [n] switch staged in global.<name> is split
    to [1] per branch during _guidance_pass and restored to [n] afterwards."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.cfg.engine import CFGEngine

    sw_full = torch.tensor([0, 1], dtype=torch.int64)
    vr = _FakeVR({
        "global.use_guidance_embedding": sw_full,
        "use_guidance_embedding": sw_full,
        "global.latents": torch.zeros(2, 4),
    })
    ctx = SimpleNamespace(
        variable_resolver=vr,
        executors={"transformer": SimpleNamespace(_dag=_make_dag(["use_guidance_embedding"]))},
        plan=SimpleNamespace(cfg_split_components=["transformer"]),
        loop_id="loop_0",
    )
    seen_switches = []

    cfg = CFGEngine.__new__(CFGEngine)
    cfg._ctx = ctx
    cfg._execute_component = lambda comp, tag, **kw: (
        seen_switches.append(vr.resolved["global.use_guidance_embedding"].tolist()),
        {"output_0": vr.resolved["global.use_guidance_embedding"].float().unsqueeze(-1)},
    )[1]
    cfg._extract_primary_output = lambda comp, out: out["output_0"]

    batched = {"global.latents": torch.zeros(2, 4)}
    extra_restore = {}
    cfg._collect_staged_branch_switches("transformer", 2, batched, extra_restore)
    out = cfg._guidance_pass("transformer", batched, torch.tensor([10.0, 10.0]), [], [])
    assert seen_switches == [[0], [1]]
    assert out.shape == (2, 1)

    for k, v in extra_restore.items():
        vr.set(k, v)
    assert vr.resolved["global.use_guidance_embedding"].tolist() == [0, 1]
    assert vr.resolved["use_guidance_embedding"].tolist() == [0, 1]


def test_triton_cfg_by_branch_splits_and_restores_staged_switch():
    """In Triton CFGEngine with cfg_split_components, a 1D [n] switch staged in global.<name> is split
    to [1] per branch during _guidance_pass and restored to [n] afterwards."""
    nbxtensor = pytest.importorskip("nbxtensor")
    from neurobrix.triton.cfg.engine import TritonCFGEngine

    sw_full = nbxtensor.Tensor.from_numpy(np.array([0, 1], dtype=np.int64))
    vr = _FakeVR({
        "global.use_guidance_embedding": sw_full,
        "use_guidance_embedding": sw_full,
        "global.latents": nbxtensor.Tensor.from_numpy(np.zeros((2, 4), dtype=np.float32)),
    })
    ctx = SimpleNamespace(
        variable_resolver=vr,
        executors={"transformer": SimpleNamespace(_dag=_make_dag(["use_guidance_embedding"]))},
        plan=SimpleNamespace(cfg_split_components=["transformer"]),
        loop_id="loop_0",
    )
    seen_switches = []

    cfg = TritonCFGEngine.__new__(TritonCFGEngine)
    cfg._ctx = ctx
    cfg._execute_component = lambda comp, tag, **kw: (
        seen_switches.append(vr.resolved["global.use_guidance_embedding"].numpy().tolist()),
        {"output_0": nbxtensor.Tensor.from_numpy(vr.resolved["global.use_guidance_embedding"].numpy().astype(np.float32).reshape(1, 1))},
    )[1]
    cfg._extract_primary_output = lambda comp, out: out["output_0"]

    batched = {"global.latents": vr.resolved["global.latents"]}
    extra_restore = {}
    cfg._collect_staged_branch_switches("transformer", 2, batched, extra_restore)
    ts = nbxtensor.Tensor.from_numpy(np.array([10.0, 10.0], dtype=np.float32))
    out = cfg._guidance_pass("transformer", batched, ts, [], [])
    assert seen_switches == [[0], [1]]
    assert list(out.shape) == [2, 1]

    for k, v in extra_restore.items():
        vr.set(k, v)
    assert vr.resolved["global.use_guidance_embedding"].numpy().tolist() == [0, 1]
    assert vr.resolved["use_guidance_embedding"].numpy().tolist() == [0, 1]
