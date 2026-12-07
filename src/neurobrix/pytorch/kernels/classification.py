"""
ATen Operations Execution Classification.

Classifies ATen ops by their execution strategy:
- TRITON: Pure Triton kernel (exists in kernels/ops/ and dispatch.py)
- METADATA: No compute kernel needed (shape/view/memory/creation ops)

Auto-aligned with dispatch.py — any op in dispatch is TRITON.
"""
from neurobrix.core.aten_names import METADATA_OPS as _METADATA_OPS, canonical_aten

def kernel_for(op_type: str):
    """The library kernel of a built graph's op (`aten::multiply`, `custom::rms_norm`, `mul`), its ATen alias resolved
    first — the alias table is the engine's knowledge of built graphs, never the library's — or None."""
    from nbxtensor.ops.dispatch import dispatch
    bare = op_type.split("::")[-1] if "::" in op_type else op_type
    canon = canonical_aten(bare)
    fn = dispatch(canon)
    if fn is None and canon == "polar":
        from neurobrix.triton.complex_ops import polar
        return polar
    return fn
