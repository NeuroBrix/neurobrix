"""
ATen Operations Execution Classification.

Classifies ATen ops by their execution strategy:
- TRITON: Pure Triton kernel (exists in kernels/ops/ and dispatch.py)
- METADATA: No compute kernel needed (shape/view/memory/creation ops)

Auto-aligned with dispatch.py - any op in dispatch is TRITON.
"""
from neurobrix.core.aten_names import canonical_aten

def kernel_for(op_type: str, attrs=None):
    """The library kernel of a built graph's op (`aten::multiply`, `custom::rms_norm`, `mul`), its ATen alias resolved
    first - the alias table is the engine's knowledge of built graphs, never the library's - or None. Given the op's
    graph attributes `attrs`, an op whose flags are bound from them (`attribute_bound_ops`) answers its bound callable."""
    if attrs is not None:
        from neurobrix.triton.kernels.attribute_bound_ops import bound_op
        bound = bound_op(canonical_aten(op_type.split("::")[-1]), attrs)
        if bound is not None:
            return bound
    from neurobrix.triton.fusion_store import resolve_fused_kernel
    fused_fn = resolve_fused_kernel(op_type)
    if fused_fn is not None:
        return fused_fn
    from nbxtensor.tuning import resolve_op
    bare = op_type.split("::")[-1] if "::" in op_type else op_type
    canon = canonical_aten(bare)
    fn = resolve_op(canon)
    if fn is None and canon == "polar":
        from neurobrix.triton.complex_ops import polar
        return polar
    return fn
