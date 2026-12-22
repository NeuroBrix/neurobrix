"""Whether an `aten::expand` size, as the graph gives it, broadcasts the input the run hands it.

The graph's expand sizes are read from its resolved arguments (symbols evaluated at the request's binding). A size
that does not broadcast the input is a dimension frozen in the container at its build-time value: the engine refuses
it by name. It never puts the input's own extent in place of the graph's - that silent repair hid every frozen
dimension behind a run that looked right.

Broadcast rule (`aten::expand(Tensor self, SymInt[] size)`): the size is aligned on the input's trailing axes; an
aligned axis keeps its extent when the size says -1 or the same extent, and grows only from 1; a leading new axis
takes a non-negative extent. Torch-free and library-free: plain shapes, shared by both engine branches.
"""
from __future__ import annotations

from typing import Optional, Sequence


def expand_refusal(input_shape: Sequence[int], size: Sequence[int]) -> Optional[str]:
    """None when `size` broadcasts `input_shape`; else the refusal naming the axis and both shapes."""
    shape, target = [int(d) for d in input_shape], [int(d) for d in size]
    lead = len(target) - len(shape)
    why = None
    if lead < 0:
        why = f"the size has {len(target)} axes for an input of {len(shape)}"
    else:
        for axis, want in enumerate(target):
            have = shape[axis - lead] if axis >= lead else None
            if have is None:
                if want < 0:
                    why = f"new axis {axis} takes {want}"
                    break
            elif want != -1 and want != have and have != 1:
                why = f"axis {axis} holds {have} and the graph asks {want}"
                break
    if why is None:
        return None
    return (f"ZERO FALLBACK: aten::expand of an input {shape} to the graph's size {target}: {why}. A dimension is "
            f"frozen in the container at its build-time value; rebuild it with that dimension symbolic.")
