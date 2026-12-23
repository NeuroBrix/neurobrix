"""`RuntimeWidths.guarded_mul`: which products the engine's fp16 overflow guard computes and stores in fp32, each
branch's plan the same: a square, or a product by a scalar above 1, of an fp16 tensor in fp16 compute."""
import importlib
import importlib.util
from types import SimpleNamespace

import pytest

HALF = [("x", "float16", False)]


def _guarded(branch, inputs=("x",), args=(), name="mul", compute="float16", floats=HALF):
    if branch == "pytorch" and importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed: the PyTorch branch's Prism is not importable on this host")
    W = importlib.import_module(f"neurobrix.{branch}.prism.runtime_widths")
    rule = next(c.__dict__["guarded_mul"] for c in vars(W).values() if isinstance(c, type) and "guarded_mul" in c.__dict__)
    op = {"input_tensor_ids": list(inputs), "attributes": {"args": list(args)}}
    return rule(SimpleNamespace(c=compute), op, name, floats)


def _scalar(value, kind="scalar"):
    return {"type": kind, "value": value}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("stored, case", [
    (True, dict(inputs=("x", "x"))),
    (False, dict(inputs=("x", "y"), args=[_scalar(3.0)])),
    (True, dict(args=[{"type": "tensor"}, _scalar(-2)])),
    (False, dict(args=[{"type": "tensor"}, _scalar(1.0)])),
    (False, dict(args=[{"type": "tensor"}, _scalar(True)])),
    (False, dict(args=[{"type": "tensor"}, _scalar(3.0, "list")])),
    (False, dict(args=[3.0, _scalar("3")])),
    (False, dict(inputs=("x", "x"), name="add")),
    (False, dict(inputs=("x", "x"), compute="bfloat16")),
    (False, dict(inputs=("x", "x"), floats=[])),
    (False, dict(inputs=("x", "x"), floats=[("x", "float32", False)])),
])
def test_the_guard_s_rule(branch, stored, case):
    assert _guarded(branch, **case) is stored
