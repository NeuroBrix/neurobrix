"""What the captured decode steps of a component hold on its device, priced beside its weights (PyTorch Prism only).

The compiled engine replays the decode step of the stateful text decoder as a device command graph
(pytorch/core/runtime/graph/command_graph.py, `DecodeCommandGraph`): the step's capturable ops are recorded once per
step key (the binding of the shape symbols and the inputs' shapes) and replayed for every later token of that key.

What the graphs hold, read from the engine:

* each captured step key draws its graphs' tensors from a memory pool of its own (`DeviceGraphBackend.new_pool`,
  called once per capture; the step's segments share it). The pool holds what the capture allocated: the step's
  tensors at one decode token - the intermediates, reused through the pool once dead, and each segment's outputs read
  past it, held while the graph lives. Up to `STEPS_KEPT` step keys are kept, the oldest released past that, each with
  its pool;
* every segment is warmed up on a side stream before its capture: those allocations come from the side stream's own
  blocks, which the default stream never takes back, so one more step at one token stays held beside the pools;
* the KV cache is in no pool: the attention that reads and grows it runs eagerly between the segments.

Priced: the component's activation walk bound at one decode token (`one_token_peak_bytes`, the same walk and widths
as its request figure), once per kept step key and once for the side stream, held as long as the component is loaded
(a pool lives with the executor, as the weights do). Only where a decode step is captured: the stateful decode
component under the compiled engine, on a device type the engine's own gate admits (`command_graph_refusal`: its
diagnostic switch unset and torch exposing a command-graph backend for the type); zero elsewhere.

The engine's module is imported where a decode component is priced, never at the planner's import: it imports torch.
"""
from __future__ import annotations

from dataclasses import replace

#: the side stream the segments warm up on: its blocks are held beside the kept steps' pools
_SIDE_STREAMS = 1


def captured_on(device_string: str, mode: str) -> bool:
    """Whether a decode step placed on `device_string` ("cuda:0", "cpu", ...) under the Prism mode `mode` is captured:
    the compiled engine (the one that runs the compiled sequence) and the engine's gate for the device's type."""
    if mode != "compiled":
        return False
    from neurobrix.pytorch.core.runtime.graph.command_graph import command_graph_refusal
    return not command_graph_refusal(str(device_string).split(":")[0])


def reserve_bytes(one_token_peak_bytes: int) -> int:
    """The bytes the captured steps hold: the one-token walk once per kept step key and once for the side stream."""
    from neurobrix.pytorch.core.runtime.graph.command_graph import STEPS_KEPT
    return (STEPS_KEPT + _SIDE_STREAMS) * max(0, int(one_token_peak_bytes))


def decode_reserve_bytes(profiler, input_config, is_decode: bool, profile, mode: str, **walk) -> int:
    """What the captured decode steps of a component hold (`reserve_bytes`): its activation walk (`profiler`, with the
    request figure's own `walk` keywords) bound at one decode token, where the component is the stateful decode
    component (`is_decode`) and the profile's accelerators capture it (`captured_on`); 0 otherwise. The walk prices
    no attention scratch: the attention runs eagerly, outside the pools."""
    if not is_decode or not any(captured_on(d.get_device_string(), mode) for d in getattr(profile, "devices", None) or ()):
        return 0
    step = profiler.estimate_peak_memory(input_config=replace(input_config, seq_len=1), **walk)
    return reserve_bytes(step.peak_bytes)


def held_mb(mem, device_string: str, mode: str) -> float:
    """`mem`'s captured-step reserve (`ComponentMemory.command_graph_bytes`) in MB where it is placed on
    `device_string`, 0 where no decode step is captured there."""
    held = int(getattr(mem, "command_graph_bytes", 0) or 0)
    return held / (1024 * 1024) if held and captured_on(device_string, mode) else 0.0
