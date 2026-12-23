"""The parts of a transducer (flow type `rnnt`) as its container states them - one reader for the plan, which counts the
runs of each part, and for the flow that runs them. Pure Python (no torch, no Triton)."""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

STAGES = "topology.json flow.audio.stages"


class Transducer(NamedTuple):
    """The three components of a transducer and the names their graphs give what the search feeds them."""
    encoder: Mapping[str, Any]            # its stage
    decoder: str
    token_input: str
    states: Mapping[str, int]             # input of the decoder's graph -> rank of the output that feeds it next
    joint: str
    frame_input: str
    row_input: str


def transducer_of(flow: Mapping[str, Any]) -> Transducer:
    """The transducer `flow` declares; a missing or doubled stage, a missing name are refused by name."""
    stages = read_fact(read_fact(flow, "audio", where="topology.json flow", kind=dict), "stages",
                       where="topology.json flow.audio", kind=list)

    def only(execution):
        found = [stage for stage in stages if stage.get("execution") == execution]
        if len(found) != 1:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): a transducer has one {execution!r} stage, {STAGES} "
                                  f"holds {len(found)}.")
        return found[0]
    step = only("rnnt_greedy")
    where = f"{STAGES}[rnnt_greedy]"
    joint_inputs = read_fact(step, "joint_inputs", where=where, kind=dict)
    states = read_fact(step, "states", where=where, kind=dict)
    return Transducer(
        encoder=only("forward"), decoder=read_fact(step, "component", where=where, kind=str),
        token_input=read_fact(step, "token_input", where=where, kind=str),
        states={name: read_fact(states, name, where=f"{where}.states", kind=int) for name in states},
        joint=read_fact(step, "joint_component", where=where, kind=str),
        frame_input=read_fact(joint_inputs, "encoder", where=f"{where}.joint_inputs", kind=str),
        row_input=read_fact(joint_inputs, "decoder", where=f"{where}.joint_inputs", kind=str))
