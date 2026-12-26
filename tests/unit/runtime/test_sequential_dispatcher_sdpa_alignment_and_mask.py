"""NativeATenDispatcher SDPA routes align Q/K/V through DtypeEngine, preserve boolean
attention masks, align floating-point masks without materializing broadcast views, and
parse dropout_p / is_causal / scale consistently with compiled_ops.py."""
import pytest

pytestmark = pytest.mark.usefixtures("branch_side")


_SDPA_OPS = (
    "aten::_scaled_dot_product_flash_attention_for_cpu",
    "aten::_scaled_dot_product_efficient_attention",
    "aten::_scaled_dot_product_flash_attention",
    "aten::scaled_dot_product_attention",
)


def _extract_output(op_type, result):
    if op_type == "aten::scaled_dot_product_attention":
        return result
    return result[0]


def _compiled_sdpa_output(op_type, dtype_engine, q, k, v, attrs):
    import torch
    from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver

    resolver = CompiledOpResolver(
        torch.device("cpu"),
        dtype_engine.compute_dtype,
        hardware=dtype_engine.hardware,
    )
    fn = resolver.get_op_func(op_type, attrs)
    res = fn(q, k, v)
    return _extract_output(op_type, res)


@pytest.mark.parametrize("op_type", _SDPA_OPS)
def test_mixed_operands_align_via_dtype_engine_and_match_compiled(op_type, monkeypatch):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine
    from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher
    from neurobrix.core.config import loader as config_loader

    gen = torch.Generator().manual_seed(31)
    q = torch.randn((1, 2, 6, 8), generator=gen, dtype=torch.float32)
    k = torch.randn((1, 2, 6, 8), generator=gen, dtype=torch.float16)
    v = torch.randn((1, 2, 6, 8), generator=gen, dtype=torch.float16)
    attrs = {"nbx_k_pre_transposed": False, "nbx_v_pre_transposed": False, "kwargs": {"is_causal": False}}

    # 1. No DtypeEngine with mixed operands -> ZERO FALLBACK RuntimeError
    disp_no_engine = NativeATenDispatcher(device="cpu", compute_dtype=torch.float32, dtype_engine=None)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        disp_no_engine.dispatch(op_type, [q, k, v], attrs)

    # 2. No DtypeEngine with uniform operands -> succeeds
    out_uniform = _extract_output(
        op_type,
        disp_no_engine.dispatch(op_type, [q, k.float(), v.float()], attrs),
    )
    assert out_uniform.dtype == torch.float32

    # 3. Real hardware profile (volta -> narrowest -> float16), matches compiled_ops
    eng_narrow = DtypeEngine(torch.float16, hardware=("nvidia", "volta"))
    disp_narrow = NativeATenDispatcher(device="cpu", compute_dtype=torch.float16, dtype_engine=eng_narrow)
    out_seq_narrow = _extract_output(op_type, disp_narrow.dispatch(op_type, [q, k, v], attrs))
    out_comp_narrow = _compiled_sdpa_output(op_type, eng_narrow, q, k, v, attrs)
    assert out_seq_narrow.dtype == torch.float16
    assert out_comp_narrow.dtype == torch.float16
    assert torch.allclose(out_seq_narrow, out_comp_narrow, atol=1e-4, rtol=1e-4)

    # 4. Hardware profile with precision.attention_operands == "widest" -> float32
    #    (kills any local narrowest/min(element_size) patch that bypasses DtypeEngine)
    orig_get_vendor = config_loader.get_vendor_config

    def widest_vendor_config(*args, **kwargs):
        cfg = dict(orig_get_vendor(*args, **kwargs))
        cfg["precision"] = dict(cfg.get("precision", {}), attention_operands="widest")
        return cfg

    monkeypatch.setattr(config_loader, "get_vendor_config", widest_vendor_config)
    eng_wide = DtypeEngine(torch.float16, hardware=("nvidia", "volta"))
    disp_wide = NativeATenDispatcher(device="cpu", compute_dtype=torch.float16, dtype_engine=eng_wide)
    out_seq_wide = _extract_output(op_type, disp_wide.dispatch(op_type, [q, k, v], attrs))
    out_comp_wide = _compiled_sdpa_output(op_type, eng_wide, q, k, v, attrs)
    assert out_seq_wide.dtype == torch.float32
    assert out_comp_wide.dtype == torch.float32
    assert torch.allclose(out_seq_wide, out_comp_wide, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "op_type",
    (
        "aten::_scaled_dot_product_efficient_attention",
        "aten::_scaled_dot_product_flash_attention",
        "aten::scaled_dot_product_attention",
    ),
)
def test_bool_mask_preserved_and_float_mask_aligned(op_type):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine
    from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher

    gen = torch.Generator().manual_seed(43)
    q = torch.randn((1, 2, 4, 8), generator=gen, dtype=torch.float32)
    k = torch.randn((1, 2, 6, 8), generator=gen, dtype=torch.float32)
    v = torch.randn((1, 2, 6, 8), generator=gen, dtype=torch.float32)
    # Give masked-out positions huge values so casting bool->float (1.0/0.0 bias) diverges sharply.
    v[:, :, 3:, :] = 100.0

    bool_mask = torch.tensor([[[[True, True, True, False, False, False]] * 4] * 2], dtype=torch.bool)
    attrs = {"nbx_k_pre_transposed": False, "nbx_v_pre_transposed": False}

    eng = DtypeEngine(torch.float32, hardware=("nvidia", "volta"))
    disp = NativeATenDispatcher(device="cpu", compute_dtype=torch.float32, dtype_engine=eng)

    if op_type == "aten::scaled_dot_product_attention":
        inputs_bool = [q, k, v, bool_mask]
    else:
        inputs_bool = [q, k, v, bool_mask, False, 0.0, False]

    out_bool = _extract_output(op_type, disp.dispatch(op_type, inputs_bool, attrs))
    ref_bool = F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask)
    bad_additive = F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask.to(q.dtype))

    assert torch.allclose(out_bool, ref_bool, atol=1e-5, rtol=1e-5)
    assert (out_bool - bad_additive).abs().max().item() > 10.0

    # Floating-point fp16 mask (including 0-stride expanded view) aligns to q.dtype (fp32)
    base_mask = torch.tensor([[[[0.0, 0.0, -2.0, -1000.0, -1000.0, -1000.0]]]], dtype=torch.float16)
    expanded_mask = base_mask.expand(1, 2, 4, 6)
    if op_type == "aten::scaled_dot_product_attention":
        inputs_flt = [q, k, v, expanded_mask]
    else:
        inputs_flt = [q, k, v, expanded_mask, False, 0.0, False]

    out_flt = _extract_output(op_type, disp.dispatch(op_type, inputs_flt, attrs))
    ref_flt = F.scaled_dot_product_attention(q, k, v, attn_mask=expanded_mask.to(q.dtype))
    assert out_flt.dtype == torch.float32
    assert torch.allclose(out_flt, ref_flt, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "op_type",
    (
        "aten::_scaled_dot_product_efficient_attention",
        "aten::_scaled_dot_product_flash_attention",
    ),
)
def test_efficient_flash_safe_flags_and_scale_from_input_or_kwargs(op_type):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher

    gen = torch.Generator().manual_seed(59)
    q = torch.randn((1, 2, 5, 8), generator=gen, dtype=torch.float32)
    k = torch.randn((1, 2, 5, 8), generator=gen, dtype=torch.float32)
    v = torch.randn((1, 2, 5, 8), generator=gen, dtype=torch.float32)

    disp = NativeATenDispatcher(device="cpu", compute_dtype=torch.float32)

    # Tensor-valued is_causal / dropout_p and positional scale at inputs[7]
    attrs_pos = {"nbx_k_pre_transposed": False, "nbx_v_pre_transposed": False}
    out_pos = _extract_output(
        op_type,
        disp.dispatch(
            op_type,
            [q, k, v, None, False, torch.tensor(0.0), torch.tensor(1.0), 0.125],
            attrs_pos,
        ),
    )
    ref_causal_scaled = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.125)
    ref_non_causal = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=0.125)
    assert torch.allclose(out_pos, ref_causal_scaled, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(out_pos, ref_non_causal, atol=1e-2)

    # Scale provided via attributes["kwargs"]["scale"]
    attrs_kw = {
        "nbx_k_pre_transposed": False,
        "nbx_v_pre_transposed": False,
        "kwargs": {"scale": 0.125},
    }
    out_kw = _extract_output(
        op_type,
        disp.dispatch(
            op_type,
            [q, k, v, None, False, 0.0, True],
            attrs_kw,
        ),
    )
    assert torch.allclose(out_kw, ref_causal_scaled, atol=1e-5, rtol=1e-5)
