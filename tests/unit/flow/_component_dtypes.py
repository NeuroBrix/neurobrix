"""A flow walked on the host with every component at a dtype of its own: what each component is handed says whose dtype
its tensor was made at.

`Side` is one branch of the engine: how it makes a host tensor and names its dtype, and the graph, request and context a
flow reads. The context answers `compute_dtype` through the engine's own door over a stated plan, so a component the
plan does not place is refused here as it is in a run. `walk` runs a flow up to a component and returns the dtypes that
component and the ones before it were handed; the components are stand-ins whose outputs carry their own dtype.

The library's operations need a card; its host tensors do not. `host_tensors` keeps the library's tensors and casts, on
the host, and joins, adds and gathers them in numpy under the library's own dtype rules.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.decoder_facts import Executor
from tests.unit.tokenizer_facts import runner
from tests.unit.vlm_container import front_end, graph_of

NARROW, WIDE = "float16", "float32"
SIDES = pytest.mark.parametrize("side", ["pytorch", "triton"])
MODES = {"pytorch": "compiled", "triton": "triton"}


def plans_apart(components):
    """Plans over two dtypes under which any two of `components` differ at least once: a component fed at another
    one's dtype is seen in one of them, whichever the other is."""
    return [{c: (NARROW, WIDE)[(i >> bit) & 1] for i, c in enumerate(components)}
            for bit in range(max(1, (len(components) - 1).bit_length()))]


def only_wide(component, components):
    """The plan that gives float32 to `component` alone."""
    return {c: WIDE if c == component else NARROW for c in components}


class Reached(Exception):
    """The walk has run the component it was asked to reach."""


class Side:
    def __init__(self, name, monkeypatch):
        self.name, self.mode = name, MODES[name]
        if name == "pytorch":
            self.torch = pytest.importorskip("torch")
        else:
            host_tensors(monkeypatch)

    def tensor(self, array, dtype=None):
        """A host tensor of this branch holding `array`, in the dtype named (the array's own when None)."""
        if self.name == "pytorch":
            t = self.torch.from_numpy(np.array(array))
            return t if dtype is None else t.to(getattr(self.torch, dtype))
        from nbxtensor import DType, Tensor
        t = Tensor.from_numpy(np.array(array))
        return t if dtype is None else t.to(DType[dtype])

    def dtype_of(self, value):
        """The name of a floating tensor's dtype; None for ids, masks and plain values."""
        if not (hasattr(value, "is_floating_point") and value.is_floating_point()):
            return None
        return str(value.dtype).replace("torch.", "") if self.name == "pytorch" else value.nbx_dtype.name

    def context(self, tmp_path, plan, topology, graphs, resolved, defaults, weights=None):
        """The context of a request over a container whose component graphs declare `graphs` ({component: {input:
        its shape, or (its dtype, its shape)}}), each branch reading them where it does (the executor's graph, the container's file), and whose
        components hold `weights` ({component: {weight: tensor}})."""
        from neurobrix.core.flow.base import FlowContext
        executors = {}
        if not (tmp_path / "modules" / "processor" / "preprocessor_config.json").exists():
            front_end(tmp_path)
        for component, inputs in graphs.items():
            graph = graph_of({n: s if isinstance(s, tuple) else ("float32", s) for n, s in inputs.items()})
            path = tmp_path / "components" / component / "graph.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(graph))
            executors[component] = Executor(_dag=graph)
        for component, held in (weights or {}).items():
            executors.setdefault(component, Executor(_dag=None))._weights = held
        ctx = SimpleNamespace(
            plan=SimpleNamespace(components={c: SimpleNamespace(dtype=d) for c, d in plan.items()}), mode=self.mode,
            pkg=SimpleNamespace(topology=topology, defaults=defaults, cache_path=str(tmp_path), manifest={}),
            variable_resolver=SimpleNamespace(
                resolved=resolved, get=lambda key, default=None: resolved.get(key, default), resolve_all=lambda: {}),
            modules={"tokenizer": runner(eos_token_id=0, pad_token_id=0)}, executors=executors, persistent_mode=True,
            primary_device="cpu", nbx_path_str=str(tmp_path), constraint=None,
            component_ended=lambda component: None, kv_session=None, reload_component_contract=None)
        ctx.compute_dtype = FlowContext.compute_dtype.__get__(ctx)
        return ctx


def walk(side, flow, run, shapes, until, unscoped=()):
    """Run `run()` up to the component `until` and return {component: {input: dtype name}} of the floating tensors
    each component was handed. `shapes` gives each component's output (a shape, or its values); `unscoped` names the inputs a flow leaves under
    their bare name for the component `until` (a language model's context)."""
    ctx, fed = flow.ctx, {}
    resolved = ctx.variable_resolver.resolved
    outputs = {c: side.tensor(np.zeros(s, np.float32) if isinstance(s, tuple) else s, ctx.plan.components[c].dtype) for c, s in shapes.items()}

    def execute(component, *_a):
        prefix = component + "."
        handed = {k[len(prefix):]: v for k, v in resolved.items() if k.startswith(prefix)}
        if component == until:
            handed.update({n: resolved[n] for n in unscoped})
        fed[component] = {n: side.dtype_of(v) for n, v in handed.items() if side.dtype_of(v)}
        if component == until:
            raise Reached
    flow._ensure_weights_loaded = flow._unload_component_weights = lambda component: None
    flow._execute_component = execute
    flow._get_component_output = outputs.get
    with pytest.raises(Reached):
        run()
    return fed


def host_tensors(monkeypatch):
    """The library's tensors on the host: made there by default, its operations over them done in numpy."""
    import nbxtensor
    from nbxtensor import DType, Tensor
    make = Tensor.from_numpy

    def host(array, device=None, dtype=None):
        return make(np.ascontiguousarray(array), device="cpu")

    def wider(a, b):
        return np.promote_types(a.dtype, b.dtype)

    def cat(tensors, dim=0):      # the library's rule: the first tensor's dtype is the result's
        dtype = tensors[0].nbx_dtype
        joined = np.concatenate([t.to(dtype).numpy() for t in tensors], axis=dim)
        if dtype == DType.bfloat16:                # no numpy dtype of its own: its bits travel as uint16
            return make(joined.view(np.uint16), device="cpu", dtype=dtype)
        return host(joined)

    def add(a, b):                # the library's rule: the wider of the two
        a, b = a.numpy(), b.numpy()
        return host(a.astype(wider(a, b)) + b.astype(wider(a, b)))

    def zeros(shape, dtype=None, device=None):
        return host(np.zeros(shape, np.float32)).to(dtype if dtype is not None else DType.float32)

    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(host))
    monkeypatch.setattr(nbxtensor, "cat", cat)
    monkeypatch.setattr(nbxtensor, "add", add)
    monkeypatch.setattr(Tensor, "__add__", add)
    monkeypatch.setattr(nbxtensor, "index_select", lambda t, dim, index: host(np.take(t.numpy(), index.numpy(), dim)))
    monkeypatch.setattr(nbxtensor, "zeros", zeros)
    monkeypatch.setattr(nbxtensor.nn.functional, "embedding", lambda ids, table: host(table.numpy()[ids.numpy()]))
