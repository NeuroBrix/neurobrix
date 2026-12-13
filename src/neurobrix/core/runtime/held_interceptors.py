"""The interceptors a graph executor's ops call, read and installed as one value, so a request's KV cache can be put back.

A text request registers the interceptors of its own KV cache on the graph executor it runs (`register_op_interceptors`
on the compiled engine, `register_triton_interceptors` on the Triton one); the ops call whatever is registered. When the
units of two requests interleave on one executor, the request that resumes needs its own back
(core/serving/request_scope.py). Both engines' registrations are named here, once; nothing is kept beyond the two dicts.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

Held = Tuple[Dict[str, Any], Dict[str, Any]]
_OPS, _TRITON = "_op_interceptors", "_pending_triton_interceptors"      # as core/runtime/replan.py names them


def held(graph_executor: Any) -> Held:
    """The interceptors `graph_executor`'s ops call now: the compiled engine's, by op type, and the Triton engine's."""
    return (dict(getattr(graph_executor, _OPS, None) or {}), dict(getattr(graph_executor, _TRITON, None) or {}))


def hold(graph_executor: Any, state: Held) -> None:
    """Install what `held` returned, through the executor's own registration (its followers hear of it too)."""
    ops, triton = state
    if ops:
        graph_executor.register_op_interceptors(ops)
    if triton:
        graph_executor.register_triton_interceptors(triton)
