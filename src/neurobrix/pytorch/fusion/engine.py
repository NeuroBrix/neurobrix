"""`PyTorchFusionEngine` — PyTorch-branch consumer of `FusionPlan` (zero nbxtensor, zero triton)."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional

import torch
import torch.nn.functional as F

from neurobrix.core.fusion.plan import FUSION_PLAN_KEY, FusionPlan, VerticalFusionGroup
from neurobrix.core.optim.passes.fusion_vertical import LAYOUT_TRANSPARENT, graph_output

_log = logging.getLogger(__name__)

_TORCH_ANCHORS = {
    "aten::mm": "custom::torch_mm_epilogue",
    "aten::addmm": "custom::torch_addmm_epilogue",
    "aten::bmm": "custom::torch_bmm_epilogue",
}


def _apply_epilogue(out: torch.Tensor, epilogue: str, gelu_tanh: bool, other: Optional[torch.Tensor]) -> torch.Tensor:
    if epilogue == "silu":
        return F.silu(out)
    if epilogue == "gelu":
        return F.gelu(out, approximate="tanh" if gelu_tanh else "none")
    if epilogue == "relu":
        return F.relu(out)
    if epilogue == "tanh":
        return torch.tanh(out)
    if epilogue == "sigmoid":
        return torch.sigmoid(out)
    if epilogue == "add":
        return out + other
    if epilogue == "mul":
        return out * other
    raise RuntimeError(f"ZERO FALLBACK: unsupported torch vertical epilogue {epilogue!r}")


def resolve_epilogue_fn(op_type: str, epilogue: str, gelu_tanh: bool = False) -> Callable[..., torch.Tensor]:
    """Return a native PyTorch callable for `custom::torch_{mm,addmm,bmm}_epilogue`."""
    if op_type == "custom::torch_mm_epilogue":
        def _mm_ep(a, b, other=None):
            return _apply_epilogue(torch.mm(a, b), epilogue, gelu_tanh, other)
        return _mm_ep
    if op_type == "custom::torch_addmm_epilogue":
        def _addmm_ep(bias, a, b, other=None):
            return _apply_epilogue(torch.addmm(bias, a, b), epilogue, gelu_tanh, other)
        return _addmm_ep
    if op_type == "custom::torch_bmm_epilogue":
        def _bmm_ep(a, b, other=None):
            return _apply_epilogue(torch.bmm(a, b), epilogue, gelu_tanh, other)
        return _bmm_ep
    raise RuntimeError(f"ZERO FALLBACK: unknown torch fused op {op_type!r}")


class PyTorchFusionEngine:
    """Consumes `FusionPlan` symmetrically in `CompiledSequence` using native `torch` ops."""

    @staticmethod
    def resolve_epilogue_fn(op_type: str, epilogue: str, gelu_tanh: bool = False) -> Callable[..., torch.Tensor]:
        return resolve_epilogue_fn(op_type, epilogue, gelu_tanh=gelu_tanh)

    def _can_reach_epilogue(
        self,
        grp: VerticalFusionGroup,
        ops: Dict[str, Any],
        tensors: Dict[str, Any],
        graph_outputs: set[str],
        consumers: Dict[str, List[str]],
    ) -> bool:
        cur = ops.get(grp.anchor_uid)
        e_op = ops.get(grp.epilogue_uid)
        if cur is None or e_op is None or cur.get("op_type") not in _TORCH_ANCHORS:
            return False
        hops = 0
        while hops <= 6:
            outs = cur.get("output_tensor_ids") or ()
            if len(outs) != 1 or graph_output(outs[0], graph_outputs, tensors):
                return False
            cons = consumers.get(outs[0], ())
            if len(cons) != 1:
                return False
            if cons[0] == grp.epilogue_uid:
                e_outs = e_op.get("output_tensor_ids") or ()
                return len(e_outs) == 1 and not graph_output(e_outs[0], graph_outputs, tensors)
            nxt = ops.get(cons[0])
            if nxt is None or nxt.get("op_type") not in LAYOUT_TRANSPARENT:
                return False
            cur = nxt
            hops += 1
        return False

    def apply_to_dag(
        self,
        dag: Dict[str, Any],
        *,
        env: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, int]:
        """Lower eligible `FusionPlan.vertical` chains in-place to `custom::torch_*_epilogue`."""
        fp = FusionPlan.from_dict(dag.get(FUSION_PLAN_KEY))
        if fp is None or not fp.vertical:
            return {"vertical_fused": 0, "vertical_skipped": 0}
        ops = dag.get("ops") or {}
        tensors = dag.get("tensors") or {}
        order = dag.get("execution_order") or []
        graph_outputs = set(dag.get("output_tensor_ids") or ())

        consumers: Dict[str, List[str]] = {}
        for uid in order:
            od = ops.get(uid)
            if od is None:
                continue
            for tid in od.get("input_tensor_ids") or ():
                consumers.setdefault(tid, []).append(uid)

        fused = 0
        skipped = 0
        rewire: Dict[str, str] = {}
        drops: set[str] = set()
        for grp in fp.vertical:
            if not self._can_reach_epilogue(grp, ops, tensors, graph_outputs, consumers):
                skipped += 1
                continue
            a_op = ops[grp.anchor_uid]
            e_op = ops[grp.epilogue_uid]
            e_outs = e_op["output_tensor_ids"]
            a_outs = a_op["output_tensor_ids"]
            a_op["op_type"] = _TORCH_ANCHORS[a_op["op_type"]]
            attrs = a_op.setdefault("attributes", {})
            kwargs = attrs.setdefault("kwargs", {})
            kwargs["epilogue"] = {"type": "scalar", "value": grp.epilogue}
            kwargs["gelu_tanh"] = {"type": "scalar", "value": grp.gelu_tanh}
            if grp.other_input_tid is not None:
                a_op.setdefault("input_tensor_ids", []).append(grp.other_input_tid)
                a_op.setdefault("args", []).append({"type": "tensor", "tensor_id": grp.other_input_tid})
            rewire[e_outs[0]] = a_outs[0] if grp.via_hops == 0 else (e_op.get("input_tensor_ids") or [a_outs[0]])[0]
            drops.add(grp.epilogue_uid)
            fused += 1

        if drops:
            order[:] = [uid for uid in order if uid not in drops]
            for uid in drops:
                ops.pop(uid, None)
            for uid in order:
                op = ops.get(uid)
                if op is None:
                    continue
                op["input_tensor_ids"] = [rewire.get(t, t) for t in (op.get("input_tensor_ids") or ())]
                for arg in op.get("args") or ():
                    if isinstance(arg, dict) and arg.get("type") == "tensor" and arg.get("tensor_id") in rewire:
                        arg["tensor_id"] = rewire[arg["tensor_id"]]
        return {"vertical_fused": fused, "vertical_skipped": skipped}
