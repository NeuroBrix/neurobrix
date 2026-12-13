"""The adaLN modulation `norm_out * (scale + 1) + shift` of a diffusion transformer block: the shared matcher finds
exactly the chains that can become one op, and both fusion stores lower a chain to it (Triton to the library's
`fused_adaln_modulate`, PyTorch to the same three roundings). Graphs here are the shape of a real denoiser's block."""
import copy

import pytest

from neurobrix.core.optim.adaln_match import find_adaln_chains


def _tensor(shape, dtype="float32"):
    return {"shape": list(shape), "dtype": dtype}


def _graph(dtype="float32", x=(2, 64, 32), mod=(2, 1, 32), shift_order="late", extra_consumer=False):
    """norm -> add(scale, 1) -> mul -> add(shift), as the container's graph spells it."""
    tensors = {t: _tensor(x if t in ("n0", "m0", "o0") else mod, dtype)
               for t in ("n0", "scale", "shift", "g0", "m0", "o0")}
    ops = {
        "norm": {"op_type": "aten::native_layer_norm", "input_tensor_ids": ["h"], "output_tensor_ids": ["n0"],
                 "attributes": {"args": []}},
        "gain": {"op_type": "aten::add", "input_tensor_ids": ["scale"], "output_tensor_ids": ["g0"],
                 "attributes": {"args": [{"type": "tensor", "tensor_id": "scale"}, {"type": "scalar", "value": 1}],
                                "kwargs": {}}},
        "mul": {"op_type": "aten::mul", "input_tensor_ids": ["n0", "g0"], "output_tensor_ids": ["m0"],
                "attributes": {"args": [], "kwargs": {}}},
        "bias": {"op_type": "aten::add", "input_tensor_ids": ["m0", "shift"], "output_tensor_ids": ["o0"],
                 "attributes": {"args": [], "kwargs": {}}, "output_shapes": [list(x)], "output_dtypes": [dtype]},
    }
    order = ["norm", "gain", "mul", "bias"]
    if extra_consumer:
        ops["tap"] = {"op_type": "aten::relu", "input_tensor_ids": ["g0"], "output_tensor_ids": ["t0"],
                      "attributes": {"args": []}}
        order.append("tap")
    return tensors, ops, order


def test_a_block_s_modulation_is_found():
    tensors, ops, order = _graph()
    (ch,) = find_adaln_chains(tensors, ops, order)
    assert (ch.scale_add_uid, ch.mul_uid, ch.shift_add_uid) == ("gain", "mul", "bias")
    assert (ch.x_tid, ch.scale_tid, ch.shift_tid, ch.out_tid) == ("n0", "scale", "shift", "o0")


def test_the_operand_order_of_the_product_does_not_matter():
    tensors, ops, order = _graph()
    ops["mul"]["input_tensor_ids"] = ["g0", "n0"]
    assert [c.x_tid for c in find_adaln_chains(tensors, ops, order)] == ["n0"]


@pytest.mark.parametrize("breaker", ["tap", "mixed_dtype", "alpha", "shape", "inplace", "blocked", "protected", "scalar_two"])
def test_a_chain_that_is_not_exactly_the_modulation_is_left_alone(breaker):
    tensors, ops, order = _graph(extra_consumer=(breaker == "tap"))
    blocked, protected = set(), set()
    if breaker == "mixed_dtype":
        tensors["shift"]["dtype"] = "bfloat16"
    elif breaker == "alpha":
        ops["gain"]["attributes"]["kwargs"] = {"alpha": 2}
    elif breaker == "shape":
        tensors["scale"]["shape"] = [2, 3, 32]
        tensors["shift"]["shape"] = [2, 3, 32]
    elif breaker == "inplace":
        ops["mid"] = {"op_type": "aten::add_", "input_tensor_ids": ["g0"], "output_tensor_ids": ["g0"],
                      "attributes": {"args": []}}
        order.insert(2, "mid")
    elif breaker == "blocked":
        blocked = {"mul"}
    elif breaker == "protected":
        protected = {"m0"}
    elif breaker == "scalar_two":
        ops["gain"]["attributes"]["args"][1]["value"] = 2
    assert find_adaln_chains(tensors, ops, order, blocked, protected) == []


def test_a_modulation_row_shared_by_every_batch_is_found():
    tensors, ops, order = _graph(mod=(32,))
    assert len(find_adaln_chains(tensors, ops, order)) == 1
    tensors, ops, order = _graph(mod=(1, 1, 32))
    assert len(find_adaln_chains(tensors, ops, order)) == 1


def test_the_matcher_imports_only_the_standard_library():
    import neurobrix.core.optim.adaln_match as m
    src = open(m.__file__, encoding="utf-8").read()
    assert "torch" not in src and "nbxtensor" not in src and chr(0x2014) not in src


def test_the_triton_store_replaces_the_chain_by_one_library_op():
    from neurobrix.triton import fusion_store as fs
    tensors, ops, order = _graph()
    assert fs.fuse_adaln_modulate_ops(tensors, ops, order) == 1
    assert order == ["norm", "custom.adaln_modulate_fused::0"]
    fused = ops["custom.adaln_modulate_fused::0"]
    assert fused["input_tensor_ids"] == ["n0", "scale", "shift"] and fused["output_tensor_ids"] == ["o0"]
    assert "gain" not in ops and "mul" not in ops and "bias" not in ops
    assert fs.resolve_fused_kernel("custom::adaln_modulate_fused") is not None


def test_the_triton_pass_obeys_its_diagnostic_gate(monkeypatch):
    from neurobrix.triton import fusion_store as fs
    tensors, ops, order = _graph()
    monkeypatch.setenv("NBX_DISABLE_ADALN_FUSION", "1")
    fs.apply_fusion_store_passes(tensors, ops, order, set())
    assert order == ["norm", "gain", "mul", "bias"]


def test_the_pytorch_store_rewrites_the_same_chain():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.kernels.ops import fusion_store_torch as ft
    tensors, ops, order = _graph()
    counts = ft.apply_pytorch_fusion_store(tensors, ops, order, {"o0"})
    assert counts["adaln_modulate"] == 1
    assert order == ["norm", "bias"] and ops["bias"]["op_type"] == "custom::adaln_modulate"
    assert ops["bias"]["input_tensor_ids"] == ["n0", "scale", "shift"]
    fn = ft.resolve_fused_op("custom::adaln_modulate", {})
    g = torch.Generator().manual_seed(0)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        x, s, h = (torch.randn(2, 9, 16, generator=g).to(dt), torch.randn(2, 1, 16, generator=g).to(dt),
                   torch.randn(2, 1, 16, generator=g).to(dt))
        assert torch.equal(fn(x, s, h), x * (s + 1) + h)


def test_a_graph_without_the_pattern_is_not_touched():
    from neurobrix.triton import fusion_store as fs
    tensors, ops, order = _graph()
    del ops["gain"]
    order.remove("gain")
    before = copy.deepcopy((ops, order))
    assert fs.fuse_adaln_modulate_ops(tensors, ops, order) == 0
    assert (ops, order) == before


def test_the_plan_time_graph_gets_the_same_adaln_pass_the_run_applies(monkeypatch):
    """The plan-time copy of the graph (normalize.py) is rewritten the way the sequence will rewrite it: the run's
    adaLN pass is in its list, behind the same gate, and gives the same graph."""
    from neurobrix.triton.core.optim.passes.normalize import _triton_pure_passes
    from neurobrix.triton import fusion_store as fs
    (adaln,) = [p for p in _triton_pure_passes() if p[0] == "adaln_modulate"]
    assert adaln[2] == "NBX_DISABLE_ADALN_FUSION"
    planned = _graph()
    assert adaln[1](None, *planned) == 1
    run = _graph()
    fs.apply_fusion_store_passes(*run, set())
    assert planned[2] == run[2] and planned[1].keys() == run[1].keys()
    assert not [p for p in _triton_pure_passes(skip_fusion_store=True) if p[0] == "adaln_modulate"]
