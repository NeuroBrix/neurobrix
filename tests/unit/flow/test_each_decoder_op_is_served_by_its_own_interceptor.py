"""The table a decoder's key-value cache registers on the executor: one entry per intercepted op, on both branches.

What this would do if the code were wrong: a positional op left out or handed another op's method, an attention op served
by the method of another argument order, or (compiled branch) an attention op with no interceptor accepted, changes the
table compared here. No card: the cache's object is a stand-in whose methods answer their own names."""
import pytest

from neurobrix.core.flow import decoder_cache as compiled
from neurobrix.triton.flow import decoder_cache as triton

SDPA = "aten::scaled_dot_product_attention"
EFFICIENT = "aten::_scaled_dot_product_efficient_attention"
CUDNN = "aten::_scaled_dot_product_cudnn_attention"
FLASH = "aten::_scaled_dot_product_flash_attention"
DAG = {"ops": {uid: {"op_type": op} for uid, op in
               {"s": SDPA, "e": EFFICIENT, "c": CUDNN, "f": FLASH}.items()}}
PLAN = {"self_attn_uids": ["s", "e", "c", "f"], "arange_uids": ["a"], "position_slice_uids": ["p"],
        "position_cumsum_uids": ["n"]}
POSITIONS = {"a": "intercept_arange", "p": "intercept_position_slice", "n": "intercept_position_cumsum"}


class _Named:
    """Every method is its own name; `get_interceptors` is the compiled wrapper's table by op type."""

    def __getattr__(self, name):
        return name

    def get_interceptors(self):
        return {op: f"by_type:{op}" for op in (SDPA, EFFICIENT, CUDNN, FLASH)}


def test_the_compiled_table():
    assert compiled._interceptor_of_each_op(_Named(), PLAN, DAG) == {
        "s": f"by_type:{SDPA}", "e": f"by_type:{EFFICIENT}", "c": f"by_type:{CUDNN}", "f": f"by_type:{FLASH}", **POSITIONS}


def test_the_triton_table():
    assert triton._interceptor_of_each_op(_Named(), PLAN, DAG) == {
        "s": "intercept", "e": "intercept_efficient", "c": "intercept_efficient", "f": "intercept_flash", **POSITIONS}


def test_the_compiled_table_refuses_an_attention_op_it_has_no_interceptor_for():
    dag = {"ops": {**DAG["ops"], "e": {"op_type": "aten::another_attention"}}}
    with pytest.raises(RuntimeError, match="no KV interceptor for aten::another_attention"):
        compiled._interceptor_of_each_op(_Named(), PLAN, dag)
