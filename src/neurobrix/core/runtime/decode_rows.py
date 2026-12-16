"""A decode step of several new positions (a speculative or n-gram verify pass), the rule both branches' KV
interceptors share (`pytorch/core/runtime/graph/kv_cache_wrapper.KVCacheAttentionWrapper`,
`triton/kv_cache.TritonAttentionInterceptor`). No tensor is read here: the interceptor names its paged cache
(`self.cache`) and its own `set_decode_mode`; the cache declares the facts the rule reads."""


class DecodeRows:
    """The rows of the decode step under way: 1, or `n` between `begin_rows(n)` and `end_rows()`."""

    _rows = 1               # new positions the decode step under way brings (`begin_rows`)

    def rows_supported(self, n: int) -> bool:
        """Whether the cache takes a decode step of `n` new positions (`decode_rows` of the paged cache): one sequence,
        the fp cache, no host spill attached (a step's own reservation may spill past the check), `n` within what it
        declares."""
        c = self.cache
        return (1 < n <= c.max_decode_rows and c.batch == 1 and not c.spilled
                and c.host_spill is None and c.kv_quant == "none")

    def begin_rows(self, n: int) -> None:
        """The next run is a decode step of `n` new positions: it appends and attends at the cache's length like a
        one-token step, `n` rows at once - the same calls, the same captured step."""
        if not self.rows_supported(n):
            raise RuntimeError(f"ZERO FALLBACK: a decode step of {n} rows needs the fp, one-sequence paged cache with no host spill attached")
        self.set_decode_mode()
        self._rows = int(n)

    def end_rows(self) -> None:
        self._rows = 1                  # the position offset is the session's `set_decode_mode` after the run
