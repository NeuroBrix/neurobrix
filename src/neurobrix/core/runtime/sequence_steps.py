"""The steps the compiled sequence (pytorch/core/runtime/graph/compiled_sequence.CompiledSequence) and the Triton one
(triton/sequence.TritonSequence) ran alike, body for body - written once. Torch-free at import: the Triton sequence
inherits it (R33); the arguments each compiles are its own types (`_compile_arg`).
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Tuple

from neurobrix.core.optim.passes import const_fold, cse
from neurobrix.core.optim.repeated_ops import merge_repeated_ops
from neurobrix.core.runtime.streamed_weights import StreamedWeights

_log = logging.getLogger(__name__)

# What the steps below leave in the dag for a later compile of the SAME graph; a graph cut from it plans its own.
SEQUENCE_KEYS = (const_fold.PLAN_KEY, "_merged_ops")


class SequenceSteps(StreamedWeights):
    """What both sequences share; each inherits it."""

    def _known_interceptors(self) -> Tuple[Dict[str, Callable], Dict[str, Callable]]:
        """(by op uid, by op type): the interceptors this compile knows."""
        return self._op_uid_interceptors, self._op_interceptors

    def _exact_passes_off(self) -> bool:
        """A calibration measures every op of the graph under its own name: it runs the graph as recorded."""
        from neurobrix.core.dtype.calibration import census_exists
        return census_exists(self.dag.get("component_name"))

    def _extract_const_fold_partition(
        self,
        tensors: Dict[str, Any],
        execution_order: List[str],
    ) -> None:
        """Take the const_fold partition out of the hot sequence.

        The planner (core/optim/passes/const_fold.py) runs at the graph's first compile; its plan stays in the
        dag, whose order loses the partition: a later compile applies the same one. Every frontier tensor is
        stamped `folded_const`, so slot categorization treats it as a weight: its producer no longer runs, the value
        arrives at bind time from `_execute_const_fold`.
        """
        if const_fold.PLAN_KEY not in self.dag:
            if self._exact_passes_off():
                return
            by_uid, by_type = self._known_interceptors()
            ops = self.dag.get("ops", {})
            self.dag[const_fold.PLAN_KEY] = const_fold.plan_const_fold(
                self.dag, lambda uid: uid in by_uid or ops[uid].get("op_type") in by_type)
            for meta in tensors.values():           # the stamp of a graph this one was cut from
                if isinstance(meta, dict):
                    meta.pop("folded_const", None)
        plan = self.dag[const_fold.PLAN_KEY]
        if not plan:
            return
        self._const_fold_plan = plan
        const_fold.keep_requested(plan, [*(self.dag.get("output_tensor_ids") or []),
                                         *(getattr(self, "_persistent_tensor_ids", None) or ())])
        for tid in plan["frontier_tids"]:
            tensors.setdefault(tid, {})["folded_const"] = True
        folded = set(plan["op_uids"]) - set(plan["hot_uids"])
        execution_order[:] = [u for u in execution_order if u not in folded]

    def _outside_inputs_of_the_fold(self, slot_of: Dict[str, int]) -> List[str]:
        """The tensors the const_fold partition reads and does not compute, each bound in this arena."""
        tids = const_fold.outside_inputs(self._const_fold_plan)
        missing = [t for t in tids if slot_of.get(t) is None or self._arena[slot_of[t]] is None]
        if missing:
            raise RuntimeError(f"const_fold: {len(missing)} tensors the folded ops read are not bound with the weights "
                               f"(e.g. {missing[:3]}): their constants cannot be computed.")
        return tids

    def _graph_of_the_fold(self) -> Dict[str, Any]:
        """The graph the nested sequence compiles for this one's const_fold partition. Its name says whose partition it
        is, in a log or an error, and is not the component's: a range census of that one does not count its run."""
        graph = const_fold.partition_dag(self.dag, self._const_fold_plan)
        component = self.dag.get("component_name")
        if component:
            graph["component_name"] = f"{component}::const_fold"
        return graph

    def run_the_fold(self, card: Any) -> None:
        """Run this sequence once as another's const_fold partition: no strategy primes it, so its ops are placed here.

        `card`: the outer sequence's, None on the host. Weights on several cards: each op runs on its weight's, as in
        the outer sequence (the Triton bind already said so: same answer). A weight on the host (zero3): its op and
        those without weight run on `card`, and every op aligns its operands: one may be a graph constant left on the
        host, or come from a weight held on another card."""
        self.compute_op_devices()
        if card is not None and self.mark_cpu_weighted_ops_for_transfer(card) > 0:
            self.override_weightless_op_devices(card)
            for op in self._ops:
                op.needs_transfer = True
        self.run()

    def _alias_repeated_ops(
        self,
        tensors: Dict[str, Any],
        execution_order: List[str],
        dtype_engine: Any,
    ) -> None:
        """Take out the ops whose output another tensor already holds (`merge_repeated_ops`): their readers read
        that tensor, and they leave the order.

        Planned AFTER the sequence's fusions: a chain whose links two layers share is no longer the private chain a
        fusion looks for. Under this compile's precision contract and its interceptors. `detach_rewire`
        carries each name taken out to the one that holds its value (a tensor protected or read by name),
        `dag["_merged_ops"]` each op to the one that computes for it (a plan's fp32 pin).
        """
        if self._exact_passes_off():
            return
        by_uid, by_type = self._known_interceptors()
        ops = self.dag.get("ops", {})
        functions: List[Callable] = []
        fp32, narrow = dtype_engine.fp32_op_uids, dtype_engine.narrow_op_uids

        def distinct(uid: str) -> Any:
            """What sets the op apart beyond the graph's record: who answers it, and its place in the contract. An
            interceptor by type on an op that computes nothing of its own (a creator, a view) is one function for
            all; on any other it may tell its ops apart."""
            op_type = str(ops[uid].get("op_type", ""))
            who: Any = None
            if uid in by_uid:
                who = uid
            elif op_type in by_type:
                function = by_type[op_type]
                if op_type not in cse.PURE_CLASS:
                    who = uid
                else:
                    if function not in functions:
                        functions.append(function)
                    who = functions.index(function)
            pinned = [uid in fp32, uid in narrow]
            return None if who is None and not any(pinned) else [who, *pinned]

        renamed, computed_by, dropped = merge_repeated_ops(self.dag, execution_order, distinct)
        self.dag.setdefault("_merged_ops", {}).update(computed_by)
        for name, count in dropped.items():
            _log.debug(f"[Optim] {name}: {count} ops left the sequence ({self.dag.get('component_name')})")
        if renamed:
            before = getattr(self, "detach_rewire", {})
            self.detach_rewire = {**{gone: renamed.get(kept, kept) for gone, kept in before.items()}, **renamed}

    def _compile_kwargs(self, kwargs: Dict[str, Any], tensors: Dict[str, Any]) -> Dict[str, Any]:
        """Pre-compile keyword arguments to typed objects."""
        return {k: self._compile_arg(v, tensors) for k, v in kwargs.items()}


def needs_pretranspose(tensor_id: str, tensor, pretranspose_ids) -> bool:
    """Return True when `tensor_id` requires pre-transposed binding."""
    return tensor_id in pretranspose_ids and (
        getattr(tensor, "ndim", None) == 2 or hasattr(tensor, "with_pretransposed")
    )
