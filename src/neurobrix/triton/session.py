"""Triton LM Session - zero torch dependency.

Ported from GraphLMSession in core/flow/autoregressive.py.
Manages prefill/decode lifecycle with TritonSequence + KV cache.
All tensors are Tensor. No torch imports.
"""

import numpy as np
from typing import Dict, List, Optional

import nbxtensor as nt
from nbxtensor import Tensor, device as _nbx_device

from neurobrix.core.runtime.kv_mask_facts import CAUSAL
from neurobrix.core.state.price import spilled_chunk_rows, tail_chunk_rows


class TritonLMSession:
    """Encapsulates TritonSequence + KV cache lifecycle.

    Ported from GraphLMSession. Always uses KV cache (no O(n) fallback).
    All tensors are Tensor throughout.
    """
    certified_chunk = True      # every chunk runs the plan's rows, unless the plan says no certified time chose them

    def __init__(self, executor, kv_wrapper, hidden_dim: int,
                 graph_inputs: List[str], uses_embeds: bool,
                 uses_absolute_position: bool = False,
                 device_idx: int = 0,
                 position_ids_rank: int = 2,
                 visual_stub_specs: Optional[Dict[str, list]] = None,
                 recurrent_state=None,
                 chunked_prefill_tokens: int = 0, token_rows=None, certified_chunk: bool = True):
        self.executor = executor
        self.token_rows = token_rows        # the table that feeds a graph taking `inputs_embeds`, None for one of ids
        self.kv_wrapper = kv_wrapper
        self.recurrent_state = recurrent_state
        self.chunked_prefill_tokens = int(chunked_prefill_tokens or 0)
        # the plan's chunk was chosen from certified times: every chunk, the last included, runs its rows, the ones
        # whose keys are certified. Else the last chunk pads to a page multiple (price.tail_chunk_rows)
        self.certified_chunk = bool(certified_chunk)
        self.hidden_dim = hidden_dim
        self.graph_inputs = graph_inputs
        self.uses_embeds = uses_embeds
        self.uses_absolute_position = uses_absolute_position
        self.device_idx = device_idx
        self.position_ids_rank = position_ids_rank
        # R30 mirror of GraphLMSession.visual_stub_specs: DeepStack-lineage
        # graphs declare visual inputs a pure-text request never sets -
        # filled with empty stubs (all-False mask + zero-length embeds) at
        # every run site so the injection ops are exact no-ops.
        self.visual_stub_specs = visual_stub_specs or {}
        self._accumulated_ids: Optional[Tensor] = None
        # O(n)-fallback embeds accumulator (uses_embeds graphs - image-AR:
        # decode inputs are aligned VQ embeddings, NOT text tokens, so the
        # full-context re-run must replay the exact embedding stream).
        self._accumulated_embeds: Optional[Tensor] = None
        # the last prefill's rows: the request's (prefilled) and the planned chunk's padding (padded)
        self.prefilled_rows = 0
        self.padded_rows = 0

    def _add_visual_stubs(self, run_inputs: Dict[str, Tensor]) -> None:
        """R30 mirror of GraphLMSession._add_visual_stubs - numpy build is
        allowed CPU glue (the stubs are decode-control data, not compute)."""
        if not self.visual_stub_specs:
            return
        stream = run_inputs.get("inputs_embeds")
        if stream is None:
            stream = run_inputs.get("input_ids")
        if stream is None:
            return
        b, s = stream.shape[0], stream.shape[1]
        _nbx_device.select(self.device_idx)
        for name, spec_shape in self.visual_stub_specs.items():
            if name in run_inputs:
                continue
            if name == "visual_pos_masks":
                # RANK from the declared build shape (R30 mirror): flat
                # [B, S] where the model indexes with the mask, expanded
                # [B, S, H] for the masked_scatter contract.
                if len(spec_shape) == 2:
                    run_inputs[name] = Tensor.from_numpy(
                        np.zeros((b, s), dtype=bool))
                else:
                    h = (spec_shape[2] if len(spec_shape) == 3
                         else self.hidden_dim)
                    run_inputs[name] = Tensor.from_numpy(
                        np.zeros((b, s, h), dtype=bool))
            else:  # deepstack_visual_embeds.N - [0, H] zero-length embeds
                h = spec_shape[1] if len(spec_shape) == 2 else self.hidden_dim
                run_inputs[name] = Tensor.from_numpy(
                    np.zeros((0, h), dtype=np.float16))

    def _lift_positions(self, pos_np: 'np.ndarray') -> 'np.ndarray':
        """Lift [B, S] positions to the graph's declared rank.

        R30 mirror of the compiled GraphLMSession._shape_positions: M-RoPE
        graphs declare position_ids [3, B, S] (temporal/height/width
        planes); a pure-text stream feeds three IDENTICAL planes (vendor
        get_rope_index semantics). Rank comes from the graph input spec -
        data-driven, no family/model branch (R15).
        """
        if self.position_ids_rank == 3 and pos_np.ndim == 2:
            return np.ascontiguousarray(
                np.broadcast_to(pos_np, (3,) + pos_np.shape))
        return pos_np

    @staticmethod
    def _resolve_prefill_chunk(cache, plan_chunk: Optional[int], requested_tokens: int) -> Optional[int]:
        if plan_chunk is not None:
            eff = int(plan_chunk)
        else:
            eff = None
        if int(requested_tokens or 0) > 0:
            if cache is None:
                raise ValueError("ZERO FALLBACK: chunked prefill requested but no KV cache is active")
            pt = max(1, int(getattr(cache, "page_tokens", 1)))
            rounded = max(pt, (int(requested_tokens) // pt) * pt)
            eff = rounded if eff is None else min(eff, rounded)
        return eff

    def prefill(self, input_ids: Tensor, batch_size: int, start: int = 0, chunk: Optional[int] = None,
                ids: Optional[List[int]] = None, embeds: Optional[Tensor] = None) -> Tensor:
        """Run prefill pass, switch to decode mode, return hidden states.

        `start` > 0: the cache already holds the request's first `start` positions (a serving session's, matched by
        ids - core/state/kv_session.py) and only the rest is prefilled. `chunk`: the plan's prefill chunk
        (KVCachePlan.prefill_chunk). Either one (or `self.chunked_prefill_tokens` > 0 when prompt exceeds
        `eff_chunk`) takes the chunked path (`_prefill_chunks`), even when `start == 0`.
        `embeds`: the prompt's own rows (`_prompt_rows`)."""
        eff_chunk, chunked = self._prefill_plan(input_ids, start, chunk, ids)
        if chunked:
            return self._prefill_chunks(ids, batch_size, int(start), eff_chunk, embeds)
        return self._prefill_one_pass(input_ids, batch_size, embeds)

    def prefill_steps(self, input_ids: Tensor, batch_size: int, start: int = 0, chunk: Optional[int] = None,
                      ids: Optional[List[int]] = None):
        """`prefill` as a generator that yields after each chunk (`prefill_chunk_steps`) and returns the hidden states;
        the one-pass prefill is one unit that yields nothing (core/runtime/steps.drain runs it whole)."""
        eff_chunk, chunked = self._prefill_plan(input_ids, start, chunk, ids)
        if chunked:
            return (yield from self.prefill_chunk_steps(ids, batch_size, int(start), eff_chunk))
        return self._prefill_one_pass(input_ids, batch_size)

    def _prefill_plan(self, input_ids: Tensor, start: int, chunk: Optional[int], ids: Optional[List[int]]):
        """(chunk, chunked): the prefill's chunk once the request's own size is resolved, and whether it takes the
        chunked path (`start` > 0, a `chunk`, a one-pass prompt past a served card's pages, or a prompt over the
        requested chunk)."""
        cache = getattr(self.kv_wrapper, "cache", None)
        req_chunk = int(getattr(self, "chunked_prefill_tokens", 0) or 0)
        eff_chunk = self._resolve_prefill_chunk(cache, chunk, req_chunk)
        # a one-pass prompt past a served card's pages (its host spill beyond them) takes the chunked path, cut to them
        past_the_card = getattr(cache, "host_spill", None) is not None and \
            0 < int(getattr(cache, "card_pages", 0) or 0) * cache.page_tokens < int(input_ids.shape[1])
        chunk_needed = eff_chunk is not None and (int(input_ids.shape[1]) - int(start) > eff_chunk)
        if chunk_needed and req_chunk > 0:
            import logging as _logging
            _logging.getLogger(__name__).info(
                "[ChunkedPrefill] active: chunk_tokens=%d prompt_len=%d start=%d",
                eff_chunk, int(input_ids.shape[1]), int(start),
            )
        chunked = bool(start or chunk or past_the_card or chunk_needed)
        if chunked and ids is None:
            raise ValueError("ZERO FALLBACK: chunked/offset prefill requires explicit token ids")
        return eff_chunk, chunked

    def _prefill_one_pass(self, input_ids: Tensor, batch_size: int, embeds: Optional[Tensor] = None) -> Tensor:
        """The whole prompt in one run: reset the sequence, run it, switch to decode mode, return its hidden states."""
        if self.kv_wrapper is not None:
            self.kv_wrapper.reset()
        if self.recurrent_state is not None:
            self.recurrent_state.reset()

        seq_len = input_ids.shape[1]
        self.prefilled_rows, self.padded_rows = int(seq_len), 0

        # Position IDs: [0, 1, 2, ..., seq_len-1]
        pos_np = np.arange(seq_len, dtype=np.int64).reshape(1, seq_len)
        if batch_size > 1:
            pos_np = np.tile(pos_np, (batch_size, 1))
        _nbx_device.select(self.device_idx)
        position_ids = Tensor.from_numpy(self._lift_positions(pos_np))

        # Build inputs
        if self.uses_embeds:
            inputs_embeds = self._prompt_rows(input_ids, embeds)
            run_inputs = {"inputs_embeds": inputs_embeds}
            if "position_ids" in self.graph_inputs:
                run_inputs["position_ids"] = position_ids
        elif "position_ids" in self.graph_inputs:
            run_inputs = {"input_ids": input_ids, "position_ids": position_ids}
        else:
            run_inputs = {"input_ids": input_ids}

        # Mark the pre-lm_head tensor as persistent BEFORE first run so the
        # triton sequence's liveness analysis keeps its slot alive. Janus-
        # style image-AR graphs declare text-vocab logits (shape[-1]=vocab,
        # not hidden_dim) as the graph output; without this the session
        # would fall back to returning the logits as "hidden states" and
        # feed the wrong shape into gen_head.
        if hasattr(self.executor, "enable_hidden_states_capture"):
            self.executor.enable_hidden_states_capture()

        # Prefill: distinct per-op output slots for the full prompt,
        # kill_slots MUST fire during the forward pass. Pass False
        # explicitly to document the intent (default is also False now
        # that the shape-based is_decode heuristic is gone - see
        # graph_executor._run_triton_compiled).
        self._add_visual_stubs(run_inputs)
        outputs = self.executor.run(run_inputs, skip_kills=False)

        # Switch to decode mode / init O(n) accumulator
        if self.kv_wrapper is not None:
            self.kv_wrapper.set_decode_mode()
        elif self.recurrent_state is None:
            self._accumulated_ids = input_ids
            # uses_embeds graphs replay the embedding stream at O(n) decode
            # (image-AR feeds aligned VQ embeddings, not re-embedded ids).
            self._accumulated_embeds = (run_inputs.get("inputs_embeds")
                                        if self.uses_embeds else None)

        # Prefer the explicit pre-lm_head tensor via get_hidden_states;
        # fall back to the output-scan (graph output IS hidden states,
        # e.g. DeepSeek-MoE).
        hidden = None
        if hasattr(self.executor, "get_hidden_states"):
            hidden = self.executor.get_hidden_states(
                expected_hidden_dim=self.hidden_dim,
                expected_batch_size=batch_size,
            )
        if hidden is None:
            hidden = self._extract_hidden(outputs)
        if hidden is None:
            raise RuntimeError("Prefill could not extract hidden_states.")

        while hidden.ndim > 3:
            hidden = hidden.squeeze(0)

        return hidden

    def _run_prefill_chunk(self, run_inputs, start_pos: int, real: int):
        """Execute one Triton prefill chunk while keeping KV and recurrent state synchronized."""
        self.kv_wrapper.begin_chunk(start_pos, real, whole_pages=True)
        if self.recurrent_state is not None:
            self.recurrent_state.begin_chunk(real=real)
        outputs = self.executor.run(run_inputs, skip_kills=False)
        if self.recurrent_state is not None:
            self.recurrent_state.begin_chunk(real=None)
        return outputs

    def _prefill_chunks(self, ids: Optional[List[int]], batch_size: int, start: int,
                        chunk: Optional[int], embeds: Optional[Tensor] = None) -> Tensor:
        """`prefill_chunk_steps` run to its end: the whole prefill of positions [start, len(ids)), one chunk after the other."""
        from neurobrix.core.runtime.steps import drain
        return drain(self.prefill_chunk_steps(ids, batch_size, start, chunk, embeds))

    def prefill_chunk_steps(self, ids: Optional[List[int]], batch_size: int, start: int, chunk: Optional[int],
                            embeds: Optional[Tensor] = None):
        """The prefill of positions [start, len(ids)) in chunks, as a generator that yields after each chunk (the rows
        run so far) and returns the last chunk's real rows (core/runtime/steps.drain runs it whole).
        See docs/design/prism_kv.md §5bis: `chunk` rows each, the last (of a chunk no certified time chose, cut to the
        page multiple that holds what remains: `price.tail_chunk_rows`) completed with copies of its last real row (its
        token and position) whose K/V the next chunk or the
        decode overwrites - or, with no chunk planned, one chunk of the request's own rows; on a card bounded to its
        pages (a served session's host spill) each chunk is cut to what the card holds. Every chunk attends
        over the cache's keys gathered as whole pages (the interceptor's `begin_chunk`), so the bytes do not depend on
        where a turn boundary fell. Returns the last chunk's real rows' hidden states."""
        if self.kv_wrapper is None:
            raise RuntimeError("ZERO FALLBACK: a prefill from a cached position (or in planned chunks) needs the KV "
                               "cache path; this session runs without one")
        if batch_size != 1 or ids is None:
            raise RuntimeError(f"ZERO FALLBACK: a chunked prefill serves one sequence with its host ids (batch "
                               f"{batch_size}, ids {'given' if ids is not None else 'absent'})")
        total = len(ids)
        if not 0 <= start < total:
            raise RuntimeError(f"ZERO FALLBACK: a prefill from position {start} of a {total}-token request")
        cache = self.kv_wrapper.cache
        if chunk is not None and (int(chunk) <= 0 or int(chunk) % cache.page_tokens):
            raise RuntimeError(f"ZERO FALLBACK: the plan's prefill chunk {chunk} is not a whole number of the cache's "
                               f"{cache.page_tokens}-position pages")
        if start == 0:
            self.reset_for_new_sequence()
        else:
            cache.truncate(start)
        if hasattr(self.executor, "enable_hidden_states_capture"):
            self.executor.enable_hidden_states_capture()
        from nbxtensor.memory import chunk_rows
        rows_planned = int(chunk) if chunk else total - start
        outputs, s, rows_run = None, start, 0
        # a card bounded to its pages (a served session's host spill past them, nbxtensor memory/paged_kv): every whole
        # page already written spills before a chunk, so a chunk at s writes at most the card's pages less the part of
        # a page the card's positions already fill - cut there, the older pages spilling as the chunks write
        bound = cache.card_pages * cache.page_tokens if getattr(cache, "host_spill", None) is not None else 0
        windows = [mask.window for mask in set(self.kv_wrapper.masks) or {CAUSAL}]      # one mask a read pattern
        while s < total:
            rows = rows_planned
            if chunk and not self.certified_chunk:
                rows = tail_chunk_rows(cache.page_tokens, rows_planned, total - s)
            if bound and chunk and (cache.spilled or s + rows > bound):
                rows = min(rows, spilled_chunk_rows(rows_planned, cache.page_tokens, bound, windows))
            if bound:
                rows = min(rows, bound - (s - cache.spilled) % cache.page_tokens)
            (s, real, chunk_ids, pos), = chunk_rows(ids[:s + rows], s, rows, self.uses_absolute_position)
            _nbx_device.select(self.device_idx)
            input_ids = Tensor.from_numpy(np.asarray([chunk_ids], dtype=np.int64))
            position_ids = Tensor.from_numpy(self._lift_positions(np.asarray([pos], dtype=np.int64)))
            if self.uses_embeds:
                run_inputs = {"inputs_embeds": self._prompt_rows(input_ids, embeds, s)}
                if "position_ids" in self.graph_inputs:
                    run_inputs["position_ids"] = position_ids
            elif "position_ids" in self.graph_inputs:
                run_inputs = {"input_ids": input_ids, "position_ids": position_ids}
            else:
                run_inputs = {"input_ids": input_ids}
            self._add_visual_stubs(run_inputs)
            outputs = self._run_prefill_chunk(run_inputs, s, real)
            if real < rows:
                cache.truncate(s + real)
            s, rows_run = s + real, rows_run + rows
            if s >= total:       # the last chunk's rows are read in the unit that made them: the executor keeps only its last run
                last_rows = self._last_chunk_rows(outputs, rows, real)
            yield rows_run
        self.prefilled_rows, self.padded_rows = total - start, rows_run - (total - start)
        self.kv_wrapper.set_decode_mode()
        return last_rows

    def _last_chunk_rows(self, outputs, rows: int, real: int):
        """The hidden states of the chunk the executor ran last, its `real` rows (`rows` were run)."""
        hidden = None
        if hasattr(self.executor, "get_hidden_states"):
            hidden = self.executor.get_hidden_states(expected_hidden_dim=self.hidden_dim, expected_batch_size=1)
        if hidden is None:
            hidden = self._extract_hidden(outputs)
        if hidden is None:
            raise RuntimeError("Prefill could not extract hidden_states.")
        while hidden.ndim > 3:
            hidden = hidden.squeeze(0)
        if int(hidden.shape[1]) != rows:
            raise RuntimeError(f"ZERO FALLBACK: the last prefill chunk returned {int(hidden.shape[1])} rows of hidden "
                               f"states for a chunk of {rows}")
        return hidden.narrow(1, 0, real) if real < rows else hidden

    def decode_step(self, input_ids: Tensor,
                    inputs_embeds: Optional[Tensor] = None) -> Tensor:
        """Single decode step. O(1) with KV cache, O(n) without."""
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]

        if self.kv_wrapper is None and self.recurrent_state is None:
            # O(n) fallback: accumulate tokens and re-run full context.
            # inputs_embeds MUST thread through (image-AR decode input is
            # the aligned VQ embedding - dropping it here re-embedded the
            # SHIFTED token id through the text table and fed the LM a
            # different stream than the KV-cache path, R30 asymmetry).
            return self._decode_step_full_context(input_ids, inputs_embeds)

        if self.kv_wrapper is not None:
            self.kv_wrapper.update_position_offset()
            cache_len = self.kv_wrapper.get_cache_len()
        else:
            cache_len = self.recurrent_state.seq_len
        if self.recurrent_state is not None:
            self.recurrent_state.begin_chunk(real=None)

        # Position IDs
        if self.uses_absolute_position:
            pos_np = np.full((batch_size, seq_len), cache_len, dtype=np.int64)
        else:
            pos_np = np.zeros((batch_size, seq_len), dtype=np.int64)
        _nbx_device.select(self.device_idx)
        position_ids = Tensor.from_numpy(self._lift_positions(pos_np))

        # Build inputs
        if self.uses_embeds:
            embeds = inputs_embeds if inputs_embeds is not None else self._embed_from_ids(input_ids)
            run_inputs = {"inputs_embeds": embeds}
            if "position_ids" in self.graph_inputs:
                run_inputs["position_ids"] = position_ids
        elif "position_ids" in self.graph_inputs:
            run_inputs = {"input_ids": input_ids, "position_ids": position_ids}
        else:
            run_inputs = {"input_ids": input_ids}

        # Decode step with KV cache: same-size intermediates every
        # step, arena slots are always overwritten before being read,
        # kill_slots are redundant work - skip them. This is the
        # ONE legitimate skip_kills=True site in the triton runtime
        # (mirrored below for the O(n) fallback).
        self._add_visual_stubs(run_inputs)
        outputs = self._run_decode_step(run_inputs, skip_kills=True)

        hidden = None
        if hasattr(self.executor, "get_hidden_states"):
            hidden = self.executor.get_hidden_states(
                expected_hidden_dim=self.hidden_dim,
                expected_batch_size=batch_size,
            )
        if hidden is None:
            hidden = self._extract_hidden(outputs)
        if hidden is None:
            raise RuntimeError("Decode step could not extract hidden_states.")
        while hidden.ndim > 3:
            hidden = hidden.squeeze(0)
        return hidden

    def _run_decode_step(self, run_inputs, *, skip_kills: bool):
        """The executor's run with its `decode_step` flag set for that run alone (the PyTorch twin's `_run_marked`):
        the precision census counts the run as one decode step (`calibration.end_of_run`)."""
        self.executor.decode_step = True
        try:
            return self.executor.run(run_inputs, skip_kills=skip_kills)
        finally:
            self.executor.decode_step = False

    def decode_multi_step(self, token_ids: List[int]) -> Tensor:
        """Evaluate `n` tokens in ONE forward pass at the cache's end (a speculative verify): a decode step of `n` rows
        (`PagedKVCache.decode_rows`); a cache that cannot take it is refused by name (never a prefill chunk in its
        place); row i attends to the cache and rows 0..i. Returns the `[1, n, hidden]` states; the cache then holds `n` more positions - the caller truncates what
        it does not keep (`cache.truncate`)."""
        if self.kv_wrapper is None or self.recurrent_state is not None:
            raise RuntimeError("ZERO FALLBACK: a multi-token verify step needs the paged KV cache of a non-recurrent model")
        n = len(token_ids)
        start = int(self.kv_wrapper.get_cache_len())
        pos = list(range(start, start + n)) if self.uses_absolute_position else list(range(n))
        _nbx_device.select(self.device_idx)
        input_ids = Tensor.from_numpy(np.asarray([[int(t) for t in token_ids]], dtype=np.int64))
        position_ids = Tensor.from_numpy(self._lift_positions(np.asarray([pos], dtype=np.int64)))
        if self.uses_embeds:
            run_inputs = {"inputs_embeds": self._embed_from_ids(input_ids)}
            if "position_ids" in self.graph_inputs:
                run_inputs["position_ids"] = position_ids
        elif "position_ids" in self.graph_inputs:
            run_inputs = {"input_ids": input_ids, "position_ids": position_ids}
        else:
            run_inputs = {"input_ids": input_ids}
        self._add_visual_stubs(run_inputs)
        if self.kv_wrapper.rows_supported(n):
            self.kv_wrapper.begin_rows(n)           # a decode step of n rows: replayable, no page re-reserved per pass
            self.executor.decode_step = n           # counted as a decode step by the precision census, as a one-token step
            try:
                outputs = self.executor.run(run_inputs, skip_kills=False)
            finally:
                self.executor.decode_step = False
                self.kv_wrapper.end_rows()
        else:
            raise RuntimeError(f"ZERO FALLBACK: a verify pass of {n} rows needs a KV cache that takes a decode step of "
                               f"{n} rows (one sequence, no host spill attached, unquantised, max_decode_rows >= {n}); "
                               f"`--speculative ngram` refuses such a cache before it drafts")
        self.kv_wrapper.set_decode_mode()
        hidden = None
        if hasattr(self.executor, "get_hidden_states"):
            hidden = self.executor.get_hidden_states(expected_hidden_dim=self.hidden_dim, expected_batch_size=1)
        if hidden is None:
            hidden = self._extract_hidden(outputs)
        if hidden is None:
            raise RuntimeError("Speculative verify step could not extract hidden_states.")
        while hidden.ndim > 3:
            hidden = hidden.squeeze(0)
        return hidden

    def _to_session_device(self, t: Tensor) -> Tensor:
        """Move a tensor to the session device if it lives elsewhere
        (e.g. produced by a head/aligner executor pinned to another GPU,
        or a zero3 CPU-offloaded producer). `Tensor.to_device` returns
        `self` when already on the target device and handles H2D/D2D."""
        return t.to_device(self.device_idx)

    def _decode_step_full_context(self, new_token_ids: Tensor,
                                  new_embeds: Optional[Tensor] = None
                                  ) -> Tensor:
        """O(n) decode: concatenate all tokens and re-run full context.

        For uses_embeds graphs the full embedding sequence is accumulated
        and re-fed (image-AR: the decode input is the gen_embed→gen_aligner
        output for the sampled VQ code - re-embedding the shifted token id
        through the text table would diverge from the KV-cache path).
        """
        _nbx_device.select_for_launch(self.device_idx)
        if new_token_ids.ndim == 1:
            new_token_ids = new_token_ids.unsqueeze(0)
        # Ensure token is on the correct device (may be on wrong GPU after lm_head run)
        new_token_ids = self._to_session_device(new_token_ids)
        acc_ids = nt.cat([self._accumulated_ids, new_token_ids], dim=1)

        acc_embeds = None
        if self.uses_embeds:
            embeds = (new_embeds if new_embeds is not None
                      else self._embed_from_ids(new_token_ids))
            embeds = self._to_session_device(embeds)
            acc_embeds = nt.cat([self._accumulated_embeds, embeds],
                                       dim=1)

        # cat launches are ASYNC (raw kernel launch outside the dispatcher's
        # synchronous-dispatch contract) and rebinding the accumulator drops
        # the old buffer's last ref → free_device. Under the allocator pool the
        # block is handed back stream-ordered (the doctrine stated at the
        # deferred drain in sequence.py: a later op on the same legacy
        # stream cannot overtake the cat kernel), so this sync is
        # belt-and-braces on the op-by-op determinism reference path - one
        # sync per step is noise here and keeps the accumulator lifecycle
        # trivially auditable.
        _nbx_device.synchronize()
        self._accumulated_ids = acc_ids
        if self.uses_embeds:
            self._accumulated_embeds = acc_embeds

        seq_len = self._accumulated_ids.shape[1]
        batch_size = self._accumulated_ids.shape[0]
        pos_np = np.arange(seq_len, dtype=np.int64).reshape(1, seq_len)
        if batch_size > 1:
            pos_np = np.tile(pos_np, (batch_size, 1))
        position_ids = Tensor.from_numpy(self._lift_positions(pos_np))

        if self.uses_embeds:
            run_inputs = {"inputs_embeds": self._accumulated_embeds}
            if "position_ids" in self.graph_inputs:
                run_inputs["position_ids"] = position_ids
        elif "position_ids" in self.graph_inputs:
            run_inputs = {"input_ids": self._accumulated_ids,
                          "position_ids": position_ids}
        else:
            run_inputs = {"input_ids": self._accumulated_ids}

        # O(n) fallback decode (no KV cache). Logically a growing
        # prefill: the full context is re-run every step and the
        # per-op intermediates GROW with seq_len. skip_kills controls
        # ONLY intra-run liveness (whether kill_slots free dead
        # intermediates DURING the forward) - it does NOT affect the
        # cross-call slot-overwrite safety (output slots are rebound
        # at the start of each run regardless). The KV fast path above
        # can skip kills because its intermediates are fixed-size
        # (seq_len==1); here they are full-context and large, so
        # skipping kills retains every intermediate of the whole
        # forward and blows up VRAM as the context lengthens
        # (audit #2 F2). Run kills like prefill (skip_kills=False):
        # the deferred-drain sync still guarantees no UAF. A decode step all the same: counted as one by the
        # precision census (`_run_decode_step`), as the KV path's.
        self._add_visual_stubs(run_inputs)
        outputs = self._run_decode_step(run_inputs, skip_kills=False)
        # Prefer the explicit pre-lm_head capture (same cascade as prefill
        # and the KV-cache decode path - R30 symmetry; the former direct
        # _extract_hidden call skipped the capture and its first-output
        # fallback handed image-AR graphs their text-vocab logits).
        hidden = None
        if hasattr(self.executor, "get_hidden_states"):
            hidden = self.executor.get_hidden_states(
                expected_hidden_dim=self.hidden_dim,
                expected_batch_size=batch_size,
            )
        if hidden is None:
            hidden = self._extract_hidden(outputs)
        if hidden is None:
            raise RuntimeError("O(n) decode could not extract hidden_states.")
        while hidden.ndim > 3:
            hidden = hidden.squeeze(0)
        return hidden

    def _extract_hidden(self, outputs: dict) -> Optional[Tensor]:
        """Extract hidden states from run outputs.

        The graph output with last dim == hidden_dim is the hidden states, and nothing else
        is: no output of that width is None, which the callers refuse - as the compiled
        session refuses (R30). The "first output" this used to return instead was the
        text-vocab logits of an image-AR language model whose base had captured nothing (a
        streamed Janus-Pro-7B): handed to gen_head as the hidden, it was viewed as
        (102400 / 4096, 4096) and surfaced as a certified-key miss at M = 25, three
        components away from the cause.
        """
        for name, tensor in outputs.items():
            if hasattr(tensor, 'shape') and tensor.shape[-1] == self.hidden_dim:
                return tensor
        return None

    def _embed_from_ids(self, input_ids: Tensor) -> Tensor:
        """The declared table's rows for `input_ids`."""
        return self.token_rows(input_ids)

    def _prompt_rows(self, input_ids: Tensor, embeds: Optional[Tensor], start: int = 0) -> Tensor:
        """The rows of the prompt's `input_ids`, its positions from `start`: the declared table's, or those of `embeds`, the
        whole prompt's rows where some of its places hold more than a token (a voice); past its end, its last row again."""
        if embeds is None:
            return self._embed_from_ids(input_ids)
        if not self.uses_embeds:
            raise RuntimeError("ZERO FALLBACK: this language model reads token ids alone; a prompt's own rows have no input.")
        end = min(start + input_ids.shape[1], embeds.shape[1])
        rows, past = embeds[:, start:end], start + input_ids.shape[1] - end
        return nt.cat([rows, *[rows[:, -1:]] * past], 1) if past else rows.contiguous()

    # ── decode branches (two contexts on one LM, see kv_cache.KVBranch) ──
    def branch_state(self):
        if self.kv_wrapper is None:
            raise RuntimeError("ZERO FALLBACK: decode branches need the KV cache path (no KV wrapper on this session).")
        return self.kv_wrapper.branch_state()

    def new_branch(self):
        if self.kv_wrapper is None:
            raise RuntimeError("ZERO FALLBACK: decode branches need the KV cache path (no KV wrapper on this session).")
        return self.kv_wrapper.new_branch()

    def use_branch(self, st) -> None:
        self.kv_wrapper.use_branch(st)

    def set_decode_mode(self):
        """Switch from prefill to decode mode."""
        if self.kv_wrapper is not None:
            self.kv_wrapper.set_decode_mode()

    def reset_for_new_sequence(self):
        """Reset KV cache and hybrid recurrent state for new generation."""
        if self.kv_wrapper is not None:
            self.kv_wrapper.reset()
        if self.recurrent_state is not None:
            self.recurrent_state.reset()

    def get_cache_len(self) -> int:
        """Get current KV cache length for position tracking."""
        if self.kv_wrapper is not None:
            return self.kv_wrapper.get_cache_len()
        if self.recurrent_state is not None:
            return self.recurrent_state.seq_len
        return 0

    def cleanup(self, keep_cache: bool = False):
        """Release per-request resources. `keep_cache`: the cache's positions belong to a serving session and stay
        (core/state/kv_session.py); only the per-request state resets."""
        if self.kv_wrapper is not None:
            if keep_cache:
                self.kv_wrapper.end_request()
            else:
                self.kv_wrapper.reset()
        if self.recurrent_state is not None and not keep_cache:
            self.recurrent_state.reset()
        if self.executor is not None:
            self.executor.cleanup()
