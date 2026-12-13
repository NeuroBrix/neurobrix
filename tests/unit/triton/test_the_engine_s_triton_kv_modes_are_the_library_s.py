"""The KV modes the engine lets a Triton request ask for are the ones the library's paged pool stores.

`price.ALLOWED_TRITON_KV_QUANT_MODES` refuses a mode before any weight loads; the library (`nbxtensor`) refuses it only
when the cache is built. Two lists that nothing ties drift: the engine would refuse a mode the library gained, or accept
one it dropped and fail late again.

What this test does if the code is wrong:
1. the library gains or loses a mode and the engine's tuple is not changed with it: red.
No device, no model: the two tuples are read and compared.
Run: python -m pytest tests/unit/triton/test_the_engine_s_triton_kv_modes_are_the_library_s.py
"""
from neurobrix.core.state.price import ALLOWED_TRITON_KV_QUANT_MODES
from nbxtensor._impl.ops.paged_kv_quant import VALID_KV_QUANT_MODES


def test_the_engine_refuses_exactly_the_modes_the_library_does_not_store():
    assert tuple(ALLOWED_TRITON_KV_QUANT_MODES) == tuple(VALID_KV_QUANT_MODES)
