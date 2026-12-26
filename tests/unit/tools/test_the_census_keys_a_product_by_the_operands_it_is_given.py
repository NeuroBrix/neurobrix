"""`bmm` widens its own fp16 operand for the launch where the hardware computes no bf16, and stores by the operand it was
GIVEN (`launch_keys.bmm_out`). Read at the widened copy, the store was keyed fp32 where a calibrated run stores fp16."""
import collections
import sys
from pathlib import Path

import pytest

pytest.importorskip("nbxtensor")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

import derived_census as D  # noqa: E402
from nbxtensor import DType  # noqa: E402
from nbxtensor.ops import launch_keys as LK  # noqa: E402

from neurobrix.triton.prism import runtime_widths as RW  # noqa: E402

PROFILE = "c4140-4xv100-16GB-nvlink"        # a committed V100 profile: no native bf16
BATCH, ROWS, INNER, COLUMNS = 6, 31, 64, 1500


def _graph():
    a, b, out = [BATCH, ROWS, INNER], [BATCH, INNER, COLUMNS], [BATCH, ROWS, COLUMNS]
    tensors = {n: {"shape": s, "dtype": "float16", "is_input": n != "out"} for n, s in (("a", a), ("b", b), ("out", out))}
    op = {"op_uid": "p", "op_type": "aten::bmm", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["out"],
          "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ("a", "b")]}}
    return {"tensors": tensors, "ops": {"p": op}, "execution_order": ["p"], "input_tensor_ids": ["a", "b"],
            "output_tensor_ids": ["out"], "torch_dtype": "float16", "symbolic_context": {"symbols": {}}}


def _contract(safe):
    import dataclasses
    return dataclasses.replace(RW.conservative_contract("test"), safe=safe)


@pytest.mark.parametrize("safe, stored", [(True, "fp16"), (False, "fp32")])
def test_the_store_is_keyed_by_the_operand_the_product_is_given(monkeypatch, safe, stored):
    from neurobrix.triton import census
    from neurobrix.triton.prism.loader import load_profile
    from tests.unit._compute_kept import set_for_test
    census._bind_target(PROFILE, None)
    set_for_test(monkeypatch, hardware_profile=load_profile(PROFILE))
    graph = _graph()
    monkeypatch.setattr(D, "sequence_graph", lambda *of: graph)
    monkeypatch.setattr(D, "_contract", lambda model, comp, cdtype: _contract(safe))
    keys = [k for _uid, kernel, k in D.derive_component("m", "c", "float16", "triton", {}, False, 1 << 30, 1, 8,
                                                         collections.Counter())
            if kernel == LK.BADDBMM]
    given, *pinned = keys
    assert given == LK.bmm_launches(ROWS, INNER, COLUMNS, DType.float16, DType.float16, False, contract_half=safe)[0][1]
    assert given[-2] == stored
    assert [key[-2] for key in pinned] == (["fp32"] if safe else [])     # the island a calibration record may make of it


@pytest.mark.parametrize("safe", [True, False])
def test_the_copy_the_product_makes_is_priced_and_never_handed(safe):
    casts, handed = {}, {}
    RW.runtime_dtypes(_graph(), "float16", "triton", has_native_bf16=False, attention_operands="narrowest",
                      contract=_contract(safe), stores_fp64=False, casts=casts, handed=handed)
    assert casts == {"p": [("a", "float32")]} and handed == {}
