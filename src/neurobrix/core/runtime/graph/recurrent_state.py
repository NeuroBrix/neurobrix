"""Pure-stdlib recurrent / causal-conv1d state manager base class and spec re-exports.

Zero torch / numpy / nbxtensor imports — safe to import from both the PyTorch
(``core/``) and Triton zero-Torch (``triton/``) branches.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from neurobrix.core.state.recurrent_spec import (  # noqa: F401
    CausalConvSpec,
    GdrOpSpec,
    RecurrentGraphSpec,
    discover_recurrent_ops,
    recurrent_intercepted_op_uids,
)


class HybridRecurrentState:
    """The recurrent and causal-conv1d state of one sequence, kept across forward calls: the bookkeeping both branches
    share. Each branch's subclass (`recurrent_state_torch.TorchHybridRecurrentState`,
    `triton/recurrent_state.TritonHybridRecurrentState`) writes the three interceptors with its own tensor library."""

    def __init__(self, spec: RecurrentGraphSpec) -> None:
        self.spec = spec
        self.gdr_states: Dict[str, Any] = {}
        self.conv_states: Dict[str, Any] = {}
        self._gdr_seq_lens: Dict[str, int] = {}
        self._active_real_len: Optional[int] = None

    @property
    def seq_len(self) -> int:
        """Number of real tokens ingested into the recurrent state since reset."""
        if not self._gdr_seq_lens:
            return 0
        return min(self._gdr_seq_lens.values())

    def begin_chunk(self, real: Optional[int] = None) -> None:
        """Mark the number of non-padded tokens in the upcoming forward pass."""
        self._active_real_len = int(real) if real is not None else None

    def reset(self) -> None:
        """Clear all recurrent and causal-conv1d states (new sequence / failure)."""
        self.gdr_states.clear()
        self.conv_states.clear()
        self._gdr_seq_lens.clear()
        self._active_real_len = None

    def _make_gdr_interceptor(self, gspec: GdrOpSpec) -> Callable:
        raise NotImplementedError

    def _make_conv_pad_and_slice_interceptor(self, cspec: CausalConvSpec) -> Callable:
        raise NotImplementedError

    def _make_explicit_left_pad_interceptor(self, cspec: CausalConvSpec) -> Callable:
        raise NotImplementedError

    def get_interceptors(self) -> Dict[str, Callable]:
        """Return ``{op_uid: interceptor_callable}`` for all discovered ops."""
        interceptors: Dict[str, Callable] = {}
        for gspec in self.spec.gdr_ops:
            interceptors[gspec.op_uid] = self._make_gdr_interceptor(gspec)
        for cspec in self.spec.conv_ops:
            if cspec.mode == "pad_and_slice":
                interceptors[cspec.op_uid] = self._make_conv_pad_and_slice_interceptor(cspec)
            elif cspec.mode == "explicit_left_pad" and cspec.pad_op_uid:
                interceptors[cspec.pad_op_uid] = self._make_explicit_left_pad_interceptor(cspec)
        return interceptors


def reusable_prefix(start: int, state: Optional[HybridRecurrentState]) -> int:
    """The cached prefix a request may reuse: `start`, unless a hybrid recurrent state cannot rewind to it (its state
    holds another number of tokens), then none."""
    if start > 0 and state is not None and start != state.seq_len:
        return 0
    return start
