"""The dtype a component computes in, from the dtype its creator wrote - ONE rule for both branches.

`components/<c>/profile.json :: config.creator_dtype` states the dtype the model's creator runs the component in
(contract §2.2, every component). The card decides only how that dtype is carried out:

  creator    the card computes it    the card does not
  float32    float32                 (every card computes float32)
  float16    float16                 float32: every float16 value is a float32 value
  bfloat16   bfloat16                float16 where the card computes it and every weight of the component fits its
                                     range, else float32

A card's preferred dtype, the dtype the weights are stored in, the dtype the graph was built in and the model's name
take no part. Under float16 the products keep a float32 store and the precision certificate places the float32
islands (`core/runtime/precision_contract`), op by op, in both branches.

Pure Python (no tensor)."""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, NamedTuple, Optional

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.dtype.config import is_floating_name

#: What the contract lets `config.creator_dtype` state.
CREATOR_DTYPES = ("float32", "bfloat16", "float16")
#: The answer about weights this machine does not hold: neither a weight past the range nor a proof that all fit.
NOT_CHECKED = "NOT CHECKED"
_WIDTH = {"float32": 4, "bfloat16": 2, "float16": 2}


class ServedDtype(NamedTuple):
    """The dtype a component computes in, and why where it is not the creator's own."""
    dtype: str
    creator: str
    reason: Optional[str] = None


def creator_dtype(profile: Optional[Mapping[str, Any]], component: str) -> str:
    """`config.creator_dtype` of one component's profile, refused by name when absent or not a contract value."""
    where = f"components/{component}/profile.json"
    if not isinstance(profile, Mapping):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} is absent: the dtype the creator runs "
                              f"{component!r} in (config.creator_dtype) cannot be read.")
    config = read_fact(profile, "config", kind=dict, where=where)
    stated = read_fact(config, "creator_dtype", kind=str, where=f"{where} config")
    if stated not in CREATOR_DTYPES:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} config.creator_dtype is {stated!r}; the contract "
                              f"knows {CREATOR_DTYPES}.")
    return stated


def served_dtype(creator: str, component: str, *, supports: Callable[[str], bool],
                 weights_beyond_float16: Callable[[], Optional[str]]) -> ServedDtype:
    """The dtype `component` computes in on a card. `supports(name)`: the hardware profile's own statement, for every
    device of the plan. `weights_beyond_float16()`: the first weight of THIS component past the float16 range, named
    with its magnitude, None when a scan found every one inside it, or `NOT_CHECKED` when this machine does not hold
    them; asked only when bfloat16 would be carried in float16."""
    if creator not in CREATOR_DTYPES:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the creator dtype {creator!r} of {component!r} is not one "
                              f"of {CREATOR_DTYPES}.")
    if not supports("float32"):
        raise RuntimeError(f"ZERO FALLBACK: the hardware profile does not state float32 for every device; no dtype "
                           f"can be decided for {component!r}.")
    if supports(creator):
        return ServedDtype(creator, creator)
    if creator == "float16":
        return ServedDtype("float32", creator, "no float16 on this hardware; float32 holds every float16 value")
    if not supports("float16"):
        return ServedDtype("float32", creator, "no bfloat16 and no float16 on this hardware")
    beyond = weights_beyond_float16()
    if beyond == NOT_CHECKED:
        return ServedDtype("float16", creator, "no bfloat16 on this hardware; its weights are not on this machine, so "
                                               "their float16 range is NOT checked: a weight past it makes a run "
                                               "compute this component in float32")
    if beyond is not None:
        return ServedDtype("float32", creator, f"no bfloat16 on this hardware, and float16 is refused: {beyond}")
    return ServedDtype("float16", creator, "no bfloat16 on this hardware; every weight fits float16")


def held_weight_factor(weights_index: Optional[Mapping[str, Any]], served: str, component: str) -> float:
    """What one stored byte of `component`'s weights weighs once loaded at the dtype it computes in: every floating
    tensor is held at `served`, every other as stored (the loaders' rule). Read from the stored tensors' own dtype,
    shape and bytes (`weights_index.json`), so a component stored in two dtypes is priced as it is, and never from a
    name given to the whole component. 1.0 for a component that stores no tensor."""
    tensors = (weights_index or {}).get("tensors") or {}
    stored = held = 0
    for name, meta in tensors.items():
        where = f"components/{component}/weights_index.json tensors[{name!r}]"
        nbytes = read_fact(meta, "size_bytes", kind=int, where=where)
        dtype = read_fact(meta, "dtype", kind=str, where=where).replace("torch.", "")
        stored += nbytes
        if is_floating_name(dtype):
            held += math.prod(int(d) for d in read_fact(meta, "shape", kind=list, where=where)) * _WIDTH[served]
        else:
            held += nbytes
    return held / stored if stored else 1.0


def plan_dtype(component_dtypes: Mapping[str, str]) -> str:
    """The one dtype a plan is named by, its components' widest: what a report prints. A tensor or a cache is made at
    the dtype of the component that reads it, never at this one."""
    if not component_dtypes:
        raise RuntimeError("ZERO FALLBACK: no component dtype is decided; the plan has no dtype to name.")
    return max(component_dtypes.values(), key=lambda d: (_WIDTH[d], d))


def dtype_record(alloc: Any) -> dict:
    """What a plan's record says of the dtype `alloc`'s component computes in, and why it is not its creator's."""
    return {"dtype": getattr(alloc, "dtype", None), "dtype_reason": getattr(alloc, "dtype_reason", None)}


def explain_dtype(alloc: Any) -> list:
    """The line a printed plan carries under a component that does not compute in its creator's dtype."""
    said = dtype_record(alloc)
    return [f"  {'':<20}    computed in {said['dtype']}: {said['dtype_reason']}"] if said["dtype_reason"] else []
