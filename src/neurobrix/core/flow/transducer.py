"""A transducer's answer to a sound (flow type `rnnt`): the facts its container states and the creator's greedy search.
Pure Python, shared by both branches; each branch runs the graphs on its own tensors (`pytorch/core/flow/rnnt.py`,
`triton/flow/rnnt.py`).

The encoder makes one vector per frame. The decoder's graph is ONE step: the last token kept and the states kept go in,
its row and the next states come out. The joint network's graph scores one frame beside one row. A token that is not
the blank is kept, with the states its step made; on a blank the token, the states and so the row stay
(NVIDIA/NeMo@e938df32 nemo/collections/asr/parts/submodules/rnnt_greedy_decoding.py L2529-L2606). A sound is searched
whole, as the creator's `transcribe` does: no window, no overlap."""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Sequence, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.flow.audio_utils import declared_dims
from neurobrix.core.flow.shared_steps import valid_audio_length

_log = logging.getLogger(__name__)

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


class Search(NamedTuple):
    """The greedy search's facts (runtime/defaults.json, contract 2.7.5)."""
    blank: int
    durations: Tuple[int, ...]            # the frames each duration score skips
    most: int                             # the tokens one frame gives at most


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


def search_of(defaults: Mapping[str, Any]) -> Search:
    """The search's facts, refused by name when absent or at odds with each other."""
    where = "runtime/defaults.json"
    durations = read_fact(defaults, "tdt_durations", where=where, kind=list)
    count, most = (read_fact(defaults, key, where=where, kind=int) for key in ("num_tdt_durations", "max_symbols_per_step"))
    if not durations or len(durations) != count or any(
            isinstance(one, bool) or not isinstance(one, int) or one < 0 for one in durations):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'tdt_durations' = {durations!r} is not "
                              f"'num_tdt_durations' = {count} numbers of frames; the engine searches a transducer that "
                              f"scores durations, and no other.")
    if most < 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'max_symbols_per_step' = {most} gives no token.")
    return Search(read_fact(defaults, "blank_id", where=where, kind=int), tuple(durations), most)


def greedy_search(frames: int, search: Search, start: Any, step: Callable[[int, Any], Tuple[Any, Any]],
                  scores: Callable[[int, Any], Any]) -> List[int]:
    """The tokens of `frames` encoder vectors. `step(token, states)` runs the decoder once: its row and the states that
    follow; `scores(frame, row)` runs the joint network: one numpy row, a score per token, the blank last, then a score
    per duration. The first step takes the blank and `start`, the states of zeros."""
    tokens: List[int] = []
    token, states, made = search.blank, start, None
    frame = 0
    while frame < frames:
        given = 0
        while given < search.most:
            if made is None:                                  # after a blank the same step would give the same row
                made = step(token, states)
            row = scores(frame, made[0])
            if len(row) != search.blank + 1 + len(search.durations):
                raise RuntimeError(f"ZERO FALLBACK: the joint network gives {len(row)} scores; the container declares "
                                   f"{search.blank + 1} tokens, the blank last, and {len(search.durations)} durations.")
            best = int(row[:search.blank + 1].argmax())
            skip = search.durations[int(row[search.blank + 1:].argmax())]
            if best != search.blank:
                tokens.append(best)
                token, states, made = best, made[1], None
            given += 1
            frame += skip
            if skip:
                break
        if given == search.most:
            frame += 1
    return tokens


class TransducerSteps:
    """The flow both branches run: sound -> encoder -> greedy search -> text. A branch gives the sound's front end
    (`_read_sound`), its tensors on the card and in the dtype of the component that reads them (`_tokens`, `_zeros`,
    `_fed`), the scores read back as one numpy row (`_scores`), what gives the memory back (`_release`) and the text's
    back end (`_write_text`)."""

    def execute(self) -> Dict[str, Any]:
        from neurobrix.core.module.audio.stt_longform import refuse_unsupported_stt_language_task
        resolved = self.ctx.variable_resolver.resolved
        refuse_unsupported_stt_language_task(resolved, self.ctx.pkg.defaults, "rnnt")
        flow = self.ctx.pkg.topology["flow"]
        parts, search = transducer_of(flow), search_of(self.ctx.pkg.defaults)
        self._read_sound(flow["audio"], [parts.encoder])

        encoder = parts.encoder["component"]
        began = time.perf_counter()
        self._ensure_weights_loaded(encoder)
        self._execute_component(encoder, "forward", None)
        vectors = self._get_component_output(encoder)
        if vectors is None:
            raise RuntimeError(f"ZERO FALLBACK: {encoder!r} gave no vectors for the sound.")
        frames = valid_audio_length(parts.encoder, resolved, int(vectors.shape[2]))
        _log.debug("   [%s] %d frames in %.0fms", encoder, frames, (time.perf_counter() - began) * 1000)

        began = time.perf_counter()
        for name in (parts.decoder, parts.joint):
            self._ensure_weights_loaded(name)
        tokens = greedy_search(frames, search, self._start(parts),
                               lambda token, states: self._step(parts, token, states),
                               lambda frame, row: self._scored(parts, vectors, frame, row))
        _log.debug("   [%s] %d tokens in %.0fms", parts.decoder, len(tokens), (time.perf_counter() - began) * 1000)
        if not self.ctx.persistent_mode:
            for name in (encoder, parts.decoder, parts.joint):
                self._unload_component_weights(name)
            self._release()
        resolved["global.generated_token_ids"] = tokens
        self._write_text()
        return self.ctx.variable_resolver.resolve_all()

    def _start(self, parts: Transducer) -> Dict[str, Any]:
        """The decoder's first states: zeros of the shape its graph gives each input, for one sound."""
        dag = self.ctx.executors[parts.decoder].dag
        return {name: self._zeros(parts.decoder, one_sound(dag, name)) for name in parts.states}

    def _step(self, parts: Transducer, token: int, states: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """One run of the decoder's graph: its row, and what each state is at the next step."""
        made = ranked_outputs(self.ctx.executors[parts.decoder], {
            parts.token_input: self._tokens(parts.decoder, token), **states})
        beyond = {name: rank for name, rank in parts.states.items() if not 0 < rank < len(made)}
        if beyond:
            raise RuntimeError(f"ZERO FALLBACK: {parts.decoder!r} gives {len(made)} outputs, the container feeds its "
                               f"states from {beyond}.")
        return made[0], {name: made[rank] for name, rank in parts.states.items()}

    def _scored(self, parts: Transducer, vectors: Any, frame: int, row: Any) -> Any:
        """The joint network's scores of one frame beside one row."""
        made = ranked_outputs(self.ctx.executors[parts.joint], {
            parts.frame_input: self._fed(parts.joint, vectors[:, :, frame:frame + 1]),
            parts.row_input: self._fed(parts.joint, row)})
        return self._scores(made[0])


def one_sound(dag: Mapping[str, Any], name: str) -> Tuple[int, ...]:
    """The shape of the graph input `name` for one sound and one step: every axis the graph leaves open is one."""
    spec = dag["tensors"].get(f"input::{name}")
    if spec is None:
        raise RuntimeError(f"ZERO FALLBACK: the decoder's graph takes no input {name!r}, the container feeds it one "
                           f"(it takes {list(dag['input_tensor_ids'])}).")
    return tuple(1 if dim is None else dim for dim in declared_dims(spec))


def ranked_outputs(executor: Any, inputs: Mapping[str, Any]) -> Sequence[Any]:
    """The outputs of one run, in the order the graph gives them."""
    from neurobrix.core.runtime.graph_executor import output_key
    dag = executor.dag
    made = executor.run(dict(inputs))
    return [made[output_key(dag["tensors"][tid], tid)] for tid in dag["output_tensor_ids"]]
