"""Every path that runs an RMS norm or a gated delta rule uses the numbers its graph states, and refuses by name an op
that does not state them. A norm run in bands used 1e-6 whatever its graph stated: the epsilon came under the name
`epsilon` and the band read `eps` (Sana's image decoder states 1e-5)."""
from __future__ import annotations

import importlib

import pytest
import torch

from neurobrix.core.runtime.op_arguments import gated_delta_facts, stated_argument
from neurobrix.core.state import recurrent_spec

NORM = {"args": [], "kwargs": {"epsilon": 0.5}}
RULE = {"qk_l2norm": False, "eps": 0.25, "scale": 2.0}


def _norm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _operands():
    g = torch.Generator().manual_seed(3)
    return torch.randn(1, 6, 4, 8, generator=g), torch.randn(8, generator=g)


def test_an_argument_the_graph_does_not_state_is_refused_by_name():
    assert stated_argument({"kwargs": {"epsilon": {"type": "scalar", "value": 0.0}}}, "epsilon", "op") == 0.0
    with pytest.raises(KeyError, match=r"custom::rms_norm states no 'epsilon' \(it states \['args'\]\)"):
        stated_argument({"args": []}, "epsilon", "custom::rms_norm")


@pytest.mark.parametrize("missing", sorted(RULE))
def test_a_gated_delta_rule_states_its_three_numbers(missing):
    assert gated_delta_facts({"kwargs": RULE}) == (False, 0.25, 2.0)
    with pytest.raises(KeyError, match=f"custom::gated_delta_rule states no '{missing}'"):
        gated_delta_facts({"kwargs": {k: v for k, v in RULE.items() if k != missing}})


def test_the_recurrent_state_holds_the_numbers_of_its_op():
    op = {"op_type": recurrent_spec.GDR_OP_TYPE, "input_tensor_ids": [], "output_tensor_ids": ["y"],
          "attributes": {"kwargs": RULE}}
    spec = recurrent_spec.discover_recurrent_ops({"ops": {"r": op}, "tensors": {}, "execution_order": ["r"]})
    assert spec.gdr_ops == (recurrent_spec.GdrOpSpec("r", False, 0.25, 2.0),)


def test_a_norm_in_bands_uses_the_stated_epsilon():
    from neurobrix.pytorch.core.module.operation_splitter import make_tiled_rms
    x, w = _operands()
    assert torch.allclose(make_tiled_rms(2)(x, w, epsilon=0.5), _norm(x, w, 0.5), atol=1e-6)
    with pytest.raises(TypeError, match="epsilon"):
        make_tiled_rms(2)(x, w)


def test_a_norm_in_bands_hands_the_stated_epsilon_to_the_library(monkeypatch):
    from neurobrix.triton.core.module.operation_splitter import make_tiled_rms
    bands = importlib.import_module("neurobrix.triton.kernels.ops.fused_upsample_conv")
    seen = {}
    monkeypatch.setattr(bands, "tiled_rms_norm_spatial", lambda x, w, eps, **kw: seen.update(eps=eps, **kw))
    make_tiled_rms(2)("x", "w", epsilon=0.5, weight_dtype="d")
    assert seen == {"eps": 0.5, "tile_factor": 2, "weight_dtype": "d"}
    with pytest.raises(TypeError, match="epsilon"):
        make_tiled_rms(2)("x", "w")


def test_a_residual_chain_reads_the_epsilon_its_norm_states():
    from neurobrix.pytorch.kernels.ops.residual_chain_torch import _norm_entry
    out = {}
    assert _norm_entry({"input_tensor_ids": ["x", "param::w"], "attributes": NORM}, {"w": torch.ones(8)}, out)
    assert out["norm_eps"] == 0.5
    with pytest.raises(KeyError, match="states no 'epsilon'"):
        _norm_entry({"input_tensor_ids": ["x", "param::w"], "attributes": {}}, {"w": torch.ones(8)}, {})


def test_the_pytorch_engines_run_the_stated_epsilon():
    from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver
    from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher
    x, w = _operands()
    for run in (lambda a: CompiledOpResolver._make_rms_norm(None, a)(x, w),
                lambda a: NativeATenDispatcher._dispatch_rms_norm(None, [x, w], a)):
        assert torch.allclose(run(NORM), _norm(x, w, 0.5), atol=1e-6)
        with pytest.raises(KeyError, match="states no 'epsilon'"):
            run({"args": []})


def test_the_triton_dtype_engine_refuses_a_norm_without_its_epsilon():
    from nbxtensor import DType
    from neurobrix.triton.dtype import TritonDtypeEngine
    engine = TritonDtypeEngine(DType.float32, stores_fp64=False)
    engine.wrap_op("rms_norm", lambda *a, **k: None, op_record={"attributes": NORM})
    with pytest.raises(KeyError, match="states no 'epsilon'"):
        engine.wrap_op("rms_norm", lambda *a, **k: None, op_record={"attributes": {}})


@pytest.mark.parametrize("branch", ("pytorch", "triton"))
def test_the_work_of_a_rule_counts_the_norm_it_states(branch):
    flops = importlib.import_module(f"neurobrix.{branch}.prism.work").op_flops
    shapes = [[1, 4, 2, 16], [1, 4, 2, 16], [1, 4, 2, 16]]
    count = lambda normalised: flops("custom::gated_delta_rule", shapes, [], {"kwargs": {**RULE, "qk_l2norm": normalised}})      # noqa: E731
    assert count(True) - count(False) == 1 * 4 * 2 * 2 * (3 * 16 + 1)
    with pytest.raises(KeyError, match="states no 'qk_l2norm'"):
        flops("custom::gated_delta_rule", shapes, [], {})
