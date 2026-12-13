"""FirstBlockCache: skip a denoiser's repeated block stack on a step that looks like the last executed one.

One responsibility: decide, from the stream after the FIRST block, whether the remaining blocks may be replaced by
the residual they added on the last executed step (`tail_out - head_out`), and keep that residual. It decides; it
does not run anything. Each branch gives it three tensor callbacks (relative L1, subtract, add), so this module
imports no tensor library.

Contract. Opt-in only, from the same channels as the F1 step cache, with its own keys: `first_block_threshold` and
`first_block_max_skips` (registry `defaults.first_block_cache`, `--set global.first_block_*`, `NBX_FIRST_BLOCK_*`).
Absent = inactive. A threshold without a max (or the reverse) is refused by name. The threshold and the quality gate
(`first_block_psnr_floor`, the lowest PSNR the A/B proof accepted) are data in the container's defaults; nothing here
is a constant. Never the first or the last step, never more than `max_skips` skips in a row.
"""
import logging
import os
from typing import Any, Callable, Optional

_log = logging.getLogger(__name__)


class FirstBlockCache:
    def __init__(self, threshold: float, max_skips: int, total: int):
        self.threshold, self.max_skips, self.total = threshold, max_skips, total
        self.prev_head: Any = None          # the first block's output on the last executed step
        self.residual: Any = None           # tail_out - head_out on that step
        self.step = 0
        self.consec = 0
        self.skipped = 0
        self.executed = 0
        self.signal: Optional[float] = None
        self.signals: list = []             # the relative L1 read at each step that could skip (for the report)

    @classmethod
    def setup(cls, ctx, num_steps: int) -> Optional["FirstBlockCache"]:
        """The opted-in cache, or None when no channel asks for one; a partial config is refused by name."""
        cfg = dict(ctx.pkg.defaults.get("first_block_cache") or {})
        resolved = ctx.variable_resolver.resolved
        thr = resolved.get("global.first_block_threshold")
        thr = os.environ.get("NBX_FIRST_BLOCK_THRESHOLD") if thr is None else thr
        mx = resolved.get("global.first_block_max_skips")
        mx = os.environ.get("NBX_FIRST_BLOCK_MAX_SKIPS") if mx is None else mx
        if thr is not None:
            cfg["threshold"] = float(thr)
        if mx is not None:
            cfg["max_skips"] = int(mx)
        if not cfg:
            return None
        if "threshold" not in cfg or "max_skips" not in cfg:
            raise RuntimeError("ZERO FALLBACK: first_block_cache needs BOTH threshold and max_skips (registry "
                               "defaults.first_block_cache or --set global.first_block_*): no engine-side constants "
                               "for a drift-tier pass")
        return cls(float(cfg["threshold"]), int(cfg["max_skips"]), int(num_steps))

    def begin_step(self, step_idx: int) -> None:
        self.step = step_idx

    def decide(self, head, rel_l1: Callable[[Any, Any], float]) -> bool:
        """True when the tail may be replaced on this step (called with the first block's output)."""
        self.signal = None
        eligible = 0 < self.step < self.total - 1 and self.residual is not None and self.prev_head is not None
        if eligible and self.consec < self.max_skips:
            self.signal = rel_l1(head, self.prev_head)
            self.signals.append(round(self.signal, 5))
            if self.signal < self.threshold:
                self.consec += 1
                self.skipped += 1
                return True
        return False

    def stand_in(self, head, add: Callable[[Any, Any], Any]):
        """The tail's output on a skipped step: this step's first-block output plus the cached residual."""
        return add(head, self.residual)

    def record(self, head, tail_out, sub: Callable[[Any, Any], Any]) -> None:
        """After an executed step: keep its first-block output and the residual its tail added."""
        self.prev_head = head
        self.residual = sub(tail_out, head)
        self.consec = 0
        self.executed += 1

    def report(self) -> None:
        _log.info("[FirstBlockCache] skipped %d/%d steps (threshold=%s, max_consecutive=%d), signals %s",
                  self.skipped, self.total, self.threshold, self.max_skips, self.signals)
