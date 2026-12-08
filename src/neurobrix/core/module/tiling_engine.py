"""
The tiling plan both branches read — `OpLevelTilingPlan`, the compact spec Prism emits of which ops of a component are
intercepted with what tiling strategy. The tiling engines that carry it out are each branch's own:
`neurobrix.pytorch.core.module.tiling_engine` tiles torch's tensors, `neurobrix.triton.core.module.tiling_engine` the
library's. Their other names (`TilingEngine`, `OpLevelTilingEngine`, `conv3d_chunked`) are read through the branch door
from the branch this process runs.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


class OpLevelTilingPlan:
    """Compact spec emitted by Prism describing which ops in which
    component must be intercepted with what tiling strategy.

    A "fusion pair" is the most common case: an upsample whose output is
    too big for VRAM, immediately consumed by a conv. The fusion absorbs
    the upsample into the conv; the upsample interceptor returns a
    FusionUpsampleProxy and the conv interceptor reads it.
    """

    __slots__ = ("component_name", "fusion_pairs", "tiled_ops",
                 "inplace_adds", "inplace_unary", "residual_chains", "conv3d_chunks")

    def __init__(self, component_name: str):
        self.component_name = component_name
        # Each entry: (upsample_op_uid, conv_op_uid, tile_factor)
        self.fusion_pairs: List[Tuple[str, str, int]] = []
        # Each entry: (op_uid, op_type, tile_factor) — single-op tiling
        # without fusion (e.g. a standalone conv whose workspace OOMs).
        self.tiled_ops: List[Tuple[str, str, int]] = []
        # Each entry: (op_uid, reuse_input_index) — residual aten::add
        # ops where Prism's liveness analysis proved one input has its
        # last use at this op, so its buffer can be reused as output
        # (saves a 3rd allocation = output_size bytes per call).
        # P-SANA-4KPX-RUNTIME 2026-05-05 multi-branch fusion fix vector B.
        # A PLAN DECISION, taken by Prism at the request it prices
        # (`PrismSolver._identify_inplace_add_candidates_static`, sized by
        # `_request_shape_of`) and handed over with every plan it emits —
        # an empty list is "none at this request". None is "never decided":
        # the runtime refuses it by name (`register_into_graph_executor`)
        # instead of re-detecting at the DAG's built extents.
        self.inplace_adds: Optional[List[Tuple[str, int]]] = None
        # Each entry: dict {"fork_uid": str, "merge_uid": str,
        # "chain_uids": List[str], "tile_factor": int, "spatial_axis": int,
        # "halo": int, "shape": List[int]} — long residual chains where
        # fork→linear_chain≥3→merge has 3+ large intermediates co-resident.
        # Detected from the DAG; populated at register-time by
        # `_detect_residual_chains`. P-PRISM-NEVER-REFUSE v2 S5 2026-05-13.
        self.residual_chains: List[Dict[str, Any]] = []
        # Each entry: (op_uid, op_type) — element-wise UNARY ops whose only
        # input has its last use at this op, so the result is written into
        # that input's buffer instead of a second one of the same size.
        # Detected at register-time from the DAG by
        # `_detect_inplace_unary_candidates`.
        self.inplace_unary: List[Tuple[str, str]] = []
        # Each entry: a rank-5 convolution's op_uid whose one-shot peak exceeds the op's planned
        # budget (the branch's `tiling_sizes.conv3d_need`): it streams its temporal output in chunks. A PLAN
        # decision — it read the driver's free bytes inside the wrapper (decision 2, 2026-09-29).
        self.conv3d_chunks: List[str] = []

    def add_upsample_conv_fusion(self, upsample_uid: str, conv_uid: str,
                                  tile_factor: int) -> None:
        self.fusion_pairs.append((upsample_uid, conv_uid, max(1, int(tile_factor))))

    def add_tiled_op(self, op_uid: str, op_type: str, tile_factor: int) -> None:
        self.tiled_ops.append((op_uid, op_type, max(1, int(tile_factor))))

    def add_inplace_add(self, op_uid: str, reuse_input_index: int) -> None:
        if self.inplace_adds is None:
            self.inplace_adds = []
        self.inplace_adds.append((op_uid, int(reuse_input_index)))

    def add_residual_chain(self, spec: Dict[str, Any]) -> None:
        """Register a long-residual-chain spec. See `residual_chains`
        slot docstring for the expected dict shape."""
        self.residual_chains.append(dict(spec))

    def add_conv3d_chunk(self, op_uid: str) -> None:
        if op_uid not in self.conv3d_chunks:
            self.conv3d_chunks.append(op_uid)

    def drop_ops(self, uids) -> int:
        """Remove every PLANNED entry touching an op of `uids` (a fusion pair or a residual
        chain as a whole: their interceptors hand each other a value); returns how many entries
        went. Prism's coherence for a stretch run in slices of a token axis, whose ops it
        budgeted per slice (`solver`, after the component-tiling coherence)."""
        uids = set(uids)
        before = (len(self.fusion_pairs) + len(self.tiled_ops) + len(self.residual_chains)
                  + len(self.conv3d_chunks))
        self.fusion_pairs = [e for e in self.fusion_pairs if e[0] not in uids and e[1] not in uids]
        self.tiled_ops = [e for e in self.tiled_ops if e[0] not in uids]
        self.residual_chains = [
            sp for sp in self.residual_chains
            if not ({sp["fork_uid"], sp["merge_uid"], *sp.get("chain_uids", ())} & uids)]
        self.conv3d_chunks = [u for u in self.conv3d_chunks if u not in uids]
        return before - (len(self.fusion_pairs) + len(self.tiled_ops) + len(self.residual_chains)
                         + len(self.conv3d_chunks))

    def is_empty(self) -> bool:
        return (not self.fusion_pairs and not self.tiled_ops
                and not self.inplace_adds and not self.inplace_unary
                and not self.residual_chains and not self.conv3d_chunks)

    def __repr__(self) -> str:
        return (
            f"OpLevelTilingPlan(comp={self.component_name}, "
            f"fusion_pairs={len(self.fusion_pairs)}, "
            f"tiled_ops={len(self.tiled_ops)}, "
            f"residual_chains={len(self.residual_chains)})"
        )


# SEP-b scaffold: the tiling engines live in their branch copies (neurobrix.pytorch.core.module.tiling_engine,
# neurobrix.triton.core.module.tiling_engine), read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__)
