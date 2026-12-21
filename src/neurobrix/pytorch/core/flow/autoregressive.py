"""
Autoregressive Flow Handler - Universal Loop

ZERO SEMANTIC: Executes token-by-token generation from topology.
ZERO HARDCODE: All configuration from NBX container.

Architecture (Strategy Pattern):
  AutoregressiveHandler            - universal loop
    ├── GraphLMSession             - executor + KV cache lifecycle
    └── GenerationStrategy (ABC)   - text/image differences
          ├── TextStrategy         - F.linear logits, F.embedding, no CFG
          └── ImageStrategy        - gen_head logits, gen_embed+aligner, CFG
"""
import os
import torch
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING
if TYPE_CHECKING:
    from neurobrix.pytorch.core.module.autoregressive.generator import AutoregressiveGenerator
from neurobrix.core.flow.base import FlowHandler, FlowContext, register_flow
from neurobrix.pytorch.core.flow.table_gather import gather_rows
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.core.state.kv_session import session_turn_steps   # a serving session's turn (pure Python)
from neurobrix.core.flow.decoder_cache import session_dag   # both branches read the session's DAG alike
from neurobrix.pytorch.core.runtime.card_handoff import to_card
from neurobrix.core.runtime.graph.recurrent_state import reusable_prefix
from neurobrix.pytorch.torch_dtypes import itemsize as _itemsize   # this branch's width reader
from neurobrix.pytorch.core.runtime.graph.sequence_graph import MAX_STEP_ROWS
from neurobrix.core.flow.autoregressive import claim_the_executor, build_generator_config, detect_int_arange_for_rope, get_graph_input_name, log, reset_recurrent_on_error  # this file's pure names: one object, shared state

#: tokens drafted per n-gram verify pass: a verify step brings its token and these, the rows a captured step key carries
#: at most (sequence_graph.MAX_STEP_ROWS); the Triton twin drafts as many (triton/flow/ngram_speculative.MAX_DRAFT)
MAX_DRAFT = MAX_STEP_ROWS - 1



# ═══════════════════════════════════════════════════════════════════════════════
# GraphLMSession - Executor + KV Cache Lifecycle
# ═══════════════════════════════════════════════════════════════════════════════

def _phase_mem_note() -> str:
    """The allocator baseline at a phase boundary (`NBX_PHASE_TRACE=1`, diagnostic only).

    Module-level rather than a closure inside `execute`, because the two stamps that
    matter most for a STREAMED plan - `flow.session.weights_ensured` and
    `flow.session.kv_ready` - are raised inside `_create_session`, where that closure
    was out of scope. They carried no baseline, so the only reading available before
    the first segment loaded was the one at `flow.session.created`, AFTER both, and
    the residency was a single number with nothing to decompose it into.

    Measured 2026-09-22 on DeepSeek-Coder-V2-Lite-Instruct under `layer_streaming`:
    `live=2160MB` at `session.created` against a plan that reserves 844.8 MB beside the
    streamed component. Which side of `weights_ensured` the remainder arrives on is
    exactly what these two stamps decide, and it could not be read.
    """
    if not torch.cuda.is_available():
        return ""
    a = torch.cuda.memory_allocated() / 2**20
    r = torch.cuda.memory_reserved() / 2**20
    free, _tot = torch.cuda.mem_get_info()
    return f"alloc={a:.0f}MB reserved={r:.0f}MB free={free / 2**20:.0f}MB"


class GraphLMSession:
    """
    Encapsulates GraphExecutor + KVCacheWrapper lifecycle.

    The main loop never touches the executor or KV cache directly.
    Handles both O(1) decode (with KV cache) and O(n) fallback (without).
    """

    def __init__(
        self,
        executor,
        kv_wrapper,
        hidden_dim: int,
        graph_inputs: List[str],
        uses_embeds: bool,
        uses_absolute_position: bool = False,
        position_ids_rank: int = 2,
        visual_stub_specs: Optional[Dict[str, list]] = None,
        recurrent_state: Optional[Any] = None,
        chunked_prefill_tokens: int = 0,
    ):
        self.executor = executor
        self.kv_wrapper = kv_wrapper
        self.recurrent_state = recurrent_state
        self.chunked_prefill_tokens = int(chunked_prefill_tokens or 0)
        self.hidden_dim = hidden_dim
        self.graph_inputs = graph_inputs
        self.uses_embeds = uses_embeds
        self.uses_absolute_position = uses_absolute_position
        self.position_ids_rank = position_ids_rank
        # DeepStack-lineage graphs (Qwen3-VL/omni) declare visual inputs
        # (visual_pos_masks + deepstack_visual_embeds.N) that a pure-text
        # request never populates: {input_name: declared build shape} from
        # the dag input spec, filled with empty stubs at run time
        # (all-False mask + zero-length embeds ⇒ the deepstack injection
        # ops are exact no-ops, matching the vendor's `is None` skip).
        self.visual_stub_specs = visual_stub_specs or {}
        # O(n) fallback state (models without SDPA / no KV cache)
        self._accumulated_ids: Optional[torch.Tensor] = None
        self._accumulated_embeds: Optional[torch.Tensor] = None
        # the last prefill's rows: the request's (prefilled) and the planned chunk's padding (padded)
        self.prefilled_rows = 0
        self.padded_rows = 0

    def _add_visual_stubs(self, run_inputs: Dict[str, torch.Tensor]) -> None:
        """Fill declared-but-unset visual inputs with empty stubs.

        Runs at every executor.run site. The batch/seq dims come from the
        actual stream tensor; the structural hidden dim from the declared
        build shape. No-op for graphs without visual inputs (text LLMs)
        and for stages that already set them (the vlm flow)."""
        if not self.visual_stub_specs:
            return
        stream = run_inputs.get("inputs_embeds")
        if stream is None:
            stream = run_inputs.get("input_ids")
        if stream is None:
            return
        b, s = stream.shape[0], stream.shape[1]
        for name, spec_shape in self.visual_stub_specs.items():
            if name in run_inputs:
                continue
            if name == "visual_pos_masks":
                # RANK follows the declared build shape: expanded
                # [B, S, H] (masked_scatter contract) or flat [B, S]
                # (models that index hidden_states with the mask).
                if len(spec_shape) == 2:
                    run_inputs[name] = torch.zeros(
                        b, s, dtype=torch.bool, device=stream.device)
                else:
                    h = (spec_shape[2] if len(spec_shape) == 3
                         else self.hidden_dim)
                    run_inputs[name] = torch.zeros(
                        b, s, h, dtype=torch.bool, device=stream.device)
            else:  # deepstack_visual_embeds.N - [0, H] zero-length embeds
                h = spec_shape[1] if len(spec_shape) == 2 else self.hidden_dim
                dt = (stream.dtype if torch.is_floating_point(stream)
                      else torch.float16)
                run_inputs[name] = torch.zeros(
                    0, h, dtype=dt, device=stream.device)

    def _shape_positions(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Lift [B, S] positions to the graph's declared rank.

        M-RoPE graphs (mrope_section text backbones - the GLM/Qwen-VL/omni
        lineage) declare position_ids [3, B, S]: temporal/height/width
        planes. For a pure-text stream the three planes are IDENTICAL to
        the text arange (vendor get_rope_index semantics); multimodal
        stages synthesize modality-specific planes upstream and pass 3-D
        positions directly (this lift is a no-op on already-3-D input).
        Rank comes from the graph's input spec - data-driven, no
        family/model branch (R15).
        """
        if self.position_ids_rank == 3 and position_ids.dim() == 2:
            return position_ids.unsqueeze(0).expand(3, -1, -1).contiguous()
        return position_ids

    def _reset_sequence_state(self):
        """Reset KV cache and hybrid recurrent state for a new sequence."""
        if self.kv_wrapper is not None:
            self.kv_wrapper.reset_for_new_sequence()
        if self.recurrent_state is not None:
            self.recurrent_state.reset()

    def _run_prefill_chunk(self, run_inputs, start_pos: int, real: int):
        """Execute one prefill chunk while keeping KV and recurrent state synchronized."""
        self.kv_wrapper.begin_chunk(start_pos, real, whole_pages=True)
        if self.recurrent_state is not None:
            self.recurrent_state.begin_chunk(real=real)
        self._run_marked(run_inputs, "prefill_step")
        if self.recurrent_state is not None:
            self.recurrent_state.begin_chunk(real=None)

    def _advance_stateful_decode(self) -> int:
        """Advance KV/recurrent decode offsets and return the current cache length."""
        if self.kv_wrapper is not None:
            self.kv_wrapper.update_position_offset()
            cache_len = self.kv_wrapper.get_cache_len()
        else:
            cache_len = self.recurrent_state.seq_len
        if self.recurrent_state is not None:
            self.recurrent_state.begin_chunk(real=None)
        return cache_len

    def _graph_device(self):
        """The device this session feeds its graph from (FGP may have distributed weights): the embedding's."""
        device = self.executor.device
        if hasattr(self.executor, '_weights') and self.executor._weights:
            for weight_key, weight_tensor in self.executor._weights.items():
                if 'embed' in weight_key:  # NeuroTax: token_embed.weight, embed.weight
                    return weight_tensor.device
            return next(iter(self.executor._weights.values())).device
        return device

    def _prefill_chunks(self, ids: List[int], batch_size: int, start: int, chunk: Optional[int]) -> torch.Tensor:
        """`prefill_chunk_steps` run to its end: the whole prefill of positions [start, len(ids)), one chunk after the other."""
        from neurobrix.core.runtime.steps import drain
        return drain(self.prefill_chunk_steps(ids, batch_size, start, chunk))

    def prefill_chunk_steps(self, ids: List[int], batch_size: int, start: int, chunk: Optional[int]):
        """The prefill of positions [start, len(ids)) in chunks, as a generator that yields after each chunk (the rows
        run so far) and returns the last chunk's real rows (core/runtime/steps.drain runs it whole).
        See docs/design/prism_kv.md §5bis (R30 mirror of
        triton/session.TritonLMSession.prefill_chunk_steps): `chunk` rows each, the last completed with copies of its last
        real row whose K/V the next chunk or the decode overwrites - or one chunk of the request's own rows; on a card
        bounded to its pages (a served session's host spill) each chunk is cut to what the card holds.
        Every chunk attends over the cache's keys gathered as whole pages. Returns the last chunk's real rows."""
        if self.kv_wrapper is None:
            raise RuntimeError("ZERO FALLBACK: a prefill from a cached position (or in planned chunks) needs the KV "
                               "cache path; this session runs without one")

        if batch_size != 1:
            raise RuntimeError(f"ZERO FALLBACK: a chunked prefill serves one sequence (batch {batch_size})")
        total = len(ids)
        if not 0 <= start < total:
            raise RuntimeError(f"ZERO FALLBACK: a prefill from position {start} of a {total}-token request")
        cache = self.kv_wrapper.cache
        if chunk is not None and (int(chunk) <= 0 or int(chunk) % cache.page_tokens):
            raise RuntimeError(f"ZERO FALLBACK: the plan's prefill chunk {chunk} is not a whole number of the cache's "
                               f"{cache.page_tokens}-position pages")
        if start == 0:
            self._reset_sequence_state()
        else:
            cache.truncate(start)
        device = self._graph_device()
        self.executor.enable_hidden_states_capture()
        from neurobrix.pytorch.kv_session import chunk_rows
        from neurobrix.core.state.price import tail_chunk_rows
        rows_planned = int(chunk) if chunk else total - start
        s, rows_run = start, 0
        # a card bounded to its pages (a served session's host spill past them, core/state/kv_tier.attach_spill): every
        # whole page already written spills before a chunk, so a chunk at s writes at most the card's pages less the
        # part of a page the card's positions already fill - cut there, the older pages spilling as the chunks write
        bound = cache.card_pages * cache.page_tokens if getattr(cache, "host_spill", None) is not None else 0
        while s < total:
            # the tail pads to a page multiple, never to the plan's whole chunk (price.tail_chunk_rows)
            rows_here = tail_chunk_rows(cache.page_tokens, rows_planned, total - s) if chunk else rows_planned
            rows = min(rows_here, bound - (s - cache.spilled) % cache.page_tokens) if bound else rows_here
            (s, real, ids_, pos), = chunk_rows(ids[:s + rows], s, rows, self.uses_absolute_position)
            chunk_ids = torch.tensor([ids_], dtype=torch.long, device=device)
            position_ids = torch.tensor([pos], dtype=torch.long, device=device)
            if self.uses_embeds:
                run_inputs = {"inputs_embeds": self._embed_from_ids(chunk_ids)}
                if 'position_ids' in self.graph_inputs:
                    run_inputs["position_ids"] = self._shape_positions(position_ids)
            elif 'position_ids' in self.graph_inputs:
                run_inputs = {"input_ids": chunk_ids, "position_ids": self._shape_positions(position_ids)}
            else:
                run_inputs = {"input_ids": chunk_ids}
            self._add_visual_stubs(run_inputs)
            self._run_prefill_chunk(run_inputs, s, real)
            if real < rows:
                cache.truncate(s + real)
            s, rows_run = s + real, rows_run + rows
            if s >= total:       # the last chunk's rows are read in the unit that made them: the executor keeps only its last run
                last_rows = self._last_chunk_rows(batch_size, rows, real)
            yield rows_run
        self.prefilled_rows, self.padded_rows = total - start, rows_run - (total - start)
        self.kv_wrapper.set_decode_mode(actual_seq_len=1)
        return last_rows

    def _last_chunk_rows(self, batch_size: int, rows: int, real: int):
        """The hidden states of the chunk the executor ran last, its `real` rows (`rows` were run)."""
        hidden_states = self.executor.get_hidden_states(expected_hidden_dim=self.hidden_dim,
                                                        expected_batch_size=batch_size)
        if hidden_states is None:
            raise RuntimeError("ZERO FALLBACK: Prefill could not extract hidden_states.")
        while hidden_states.dim() > 3:
            hidden_states = hidden_states.squeeze(0)
        if int(hidden_states.shape[1]) != rows:
            raise RuntimeError(f"ZERO FALLBACK: the last prefill chunk returned {int(hidden_states.shape[1])} rows of "
                               f"hidden states for a chunk of {rows}")
        return hidden_states[:, :real, :]

    def _resolve_prefill_chunk(self, cache, input_ids: torch.Tensor, start: int, chunk: Optional[int]) -> Optional[int]:
        cp_tokens = int(getattr(self, "chunked_prefill_tokens", 0) or getattr(self.executor, "chunked_prefill_tokens", 0) or 0)
        if cp_tokens <= 0 or cache is None:
            return chunk
        pt = max(1, int(cache.page_tokens))
        eff_chunk = max(pt, (cp_tokens // pt) * pt)
        if chunk is not None and int(chunk) > 0:
            eff_chunk = min(int(chunk), eff_chunk)
        import logging
        _ar_log = logging.getLogger(__name__)
        _ar_log.info(f"[ChunkedPrefill] configured: requested={cp_tokens} page_tokens={pt} eff_chunk={eff_chunk} prompt_len={int(input_ids.shape[1])} start={start}")
        cut = int(input_ids.shape[1]) - int(start) > eff_chunk
        if cut:
            _ar_log.info(f"[ChunkedPrefill] active: chunk_tokens={eff_chunk} prompt_len={int(input_ids.shape[1])} start={start}")
        # the requested size bounds every request, a tail shorter than it or a short first turn too: the plan's chunk
        # would pad it to the whole window (a 13-row tail ran a 32 768-row forward, 54 s on a V100); the Triton
        # session's `_resolve_prefill_chunk` returns the same min(plan chunk, requested). With no plan chunk there is
        # no window to pad to: a rest that fits runs as it is (`_prefill_chunks`, or the one-pass prefill from 0)
        return eff_chunk if cut or (chunk is not None and int(chunk) > 0) else chunk

    def _prefill_plan(self, input_ids: torch.Tensor, start: int, chunk: Optional[int]) -> Tuple[Optional[int], bool]:
        """(chunk, chunked): the prefill's chunk once the request's own size is resolved, and whether it takes the chunked
        path. `start` > 0 (the cache already holds the request's first positions), a `chunk`, or a one-pass prompt past a
        served card's pages (its host spill beyond them, cut to them) take it; otherwise the one-pass prefill runs."""
        cache = getattr(self.kv_wrapper, "cache", None)
        chunk = self._resolve_prefill_chunk(cache, input_ids, start, chunk)
        past_the_card = getattr(cache, "host_spill", None) is not None and \
            0 < int(cache.card_pages or 0) * cache.page_tokens < int(input_ids.shape[1])
        return chunk, bool(start or chunk or past_the_card)

    def prefill(self, input_ids: torch.Tensor, batch_size: int, start: int = 0,
                chunk: Optional[int] = None) -> torch.Tensor:
        """Reset cache → run prefill → switch to decode mode → return hidden_states.

        `start` > 0: the cache already holds the request's first `start` positions (a serving session's, matched by
        ids - core/state/kv_session.py) and only the rest is prefilled. `chunk`: the plan's prefill chunk
        (KVCachePlan.prefill_chunk). Either one takes the chunked path; neither keeps the one-pass prefill."""
        chunk, chunked = self._prefill_plan(input_ids, start, chunk)
        if chunked:
            return self._prefill_chunks([int(t) for t in input_ids[0].tolist()], batch_size, int(start), chunk)
        return self._prefill_one_pass(input_ids, batch_size)

    def prefill_steps(self, input_ids: torch.Tensor, batch_size: int, start: int = 0, chunk: Optional[int] = None):
        """`prefill` as a generator that yields after each chunk (`prefill_chunk_steps`) and returns the hidden states;
        the one-pass prefill is one unit that yields nothing (core/runtime/steps.drain runs it whole)."""
        chunk, chunked = self._prefill_plan(input_ids, start, chunk)
        if chunked:
            return (yield from self.prefill_chunk_steps([int(t) for t in input_ids[0].tolist()], batch_size, int(start), chunk))
        return self._prefill_one_pass(input_ids, batch_size)

    def _prefill_one_pass(self, input_ids: torch.Tensor, batch_size: int) -> torch.Tensor:
        """The whole prompt in one run: reset the sequence, run it, switch to decode mode, return its hidden states."""
        self._reset_sequence_state()

        # Find correct device from executor weights (FGP may have distributed weights)
        device = self.executor.device
        if hasattr(self.executor, '_weights') and self.executor._weights:
            for weight_key, weight_tensor in self.executor._weights.items():
                if 'embed' in weight_key:  # NeuroTax: token_embed.weight, embed.weight
                    device = weight_tensor.device
                    break
            else:
                first_weight = next(iter(self.executor._weights.values()))
                device = first_weight.device

        input_ids = input_ids.to(device)
        seq_len = input_ids.shape[1]
        self.prefilled_rows, self.padded_rows = int(seq_len), 0

        # Position IDs: absolute [0, 1, 2, ..., seq_len-1]
        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)

        # Enable hidden states capture BEFORE execution
        self.executor.enable_hidden_states_capture()

        # Build run inputs
        if self.uses_embeds:
            inputs_embeds = self._embed_from_ids(input_ids)
            run_inputs = {"inputs_embeds": inputs_embeds}
            if 'position_ids' in self.graph_inputs:
                run_inputs["position_ids"] = self._shape_positions(position_ids)
        elif 'position_ids' in self.graph_inputs:
            run_inputs = {"input_ids": input_ids,
                          "position_ids": self._shape_positions(position_ids)}
        else:
            run_inputs = {"input_ids": input_ids}

        self._add_visual_stubs(run_inputs)

        if self.kv_wrapper is not None or self.recurrent_state is not None:
            self._run_marked(run_inputs, "prefill_step")     # a stateful session's prefill, as its decode steps are marked
        else:
            self.executor.run(run_inputs)

        # Switch to decode mode after prefill
        if self.kv_wrapper is not None:
            self.kv_wrapper.set_decode_mode(actual_seq_len=1)

        # Extract hidden states
        hidden_states = self.executor.get_hidden_states(
            expected_hidden_dim=self.hidden_dim,
            expected_batch_size=batch_size,
        )
        if hidden_states is None:
            raise RuntimeError(
                "ZERO FALLBACK: Prefill could not extract hidden_states.\n"
                "get_hidden_states() returned None."
            )
        # Ensure 3D [batch, seq, hidden_dim]
        while hidden_states.dim() > 3:
            hidden_states = hidden_states.squeeze(0)

        if self.kv_wrapper is None and self.recurrent_state is None:
            # Init O(n) fallback accumulation
            if self.uses_embeds:
                if (self.executor.get_embed_tokens() is not None
                        or getattr(self.executor, "disk_stream_specs", None)):
                    self._accumulated_embeds = self._embed_from_ids(input_ids)
            else:
                self._accumulated_ids = input_ids.clone()

        return hidden_states

    def _run_stateful_decode_step(self, input_ids: torch.Tensor, inputs_embeds: Optional[torch.Tensor], batch_size: int, device) -> None:
        """Execute one O(1) decode step using KV cache and/or hybrid recurrent state."""
        # O(1) path: KV cache and/or hybrid recurrent state
        cache_len = self._advance_stateful_decode()
        seq_len = input_ids.shape[1]
        # Position IDs policy:
        # - Models with FLOAT arange (RoPE via interceptor): relative [[0]]
        #   The arange interceptor shifts float aranges by cache_len,
        #   so position_ids=[[0]] indexes row 0 of a shifted table → correct.
        # - Models with INT arange or image family: absolute [[cache_len]]
        #   INT aranges are NOT shifted by interceptor → needs explicit position.
        if self.uses_absolute_position:
            position_ids = torch.full((batch_size, seq_len), cache_len, dtype=torch.long, device=device)
        else:
            position_ids = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
        if self.uses_embeds:
            embeds_to_use = inputs_embeds if inputs_embeds is not None else self._embed_from_ids(input_ids)
            run_inputs = {"inputs_embeds": embeds_to_use}
            if 'position_ids' in self.graph_inputs:
                if embeds_to_use.shape[0] != batch_size:
                    position_ids = torch.zeros((embeds_to_use.shape[0], seq_len), dtype=torch.long, device=device)
                run_inputs["position_ids"] = self._shape_positions(position_ids)
        elif 'position_ids' in self.graph_inputs:
            run_inputs = {"input_ids": input_ids, "position_ids": self._shape_positions(position_ids)}
        else:
            run_inputs = {"input_ids": input_ids}
        self._add_visual_stubs(run_inputs)
        self._run_marked(run_inputs, "decode_step")

    def _run_marked(self, run_inputs, phase: str) -> None:
        """The executor's run with its `phase` flag ("decode_step": one token's step, "prefill_step": a prefill run)
        set for that run alone: the sequence may replay the run as its phase's sequence graph."""
        setattr(self.executor, phase, True)
        try:
            self.executor.run(run_inputs)
        finally:
            setattr(self.executor, phase, False)

    def _run_unstateful_decode_step(self, input_ids: torch.Tensor, inputs_embeds: Optional[torch.Tensor], device) -> int:
        """Execute one O(n) fallback decode step over the accumulated context."""
        # O(n) fallback: re-run full context
        # Accumulate token IDs / embeds
        if self._accumulated_embeds is not None:
            embed_to_add = inputs_embeds if inputs_embeds is not None else self._embed_from_ids(input_ids)
            # The new rows join the accumulated context where it lives
            # (prefill left it on the table's device) - the mirror of
            # the ids path below.
            embed_to_add = to_card(embed_to_add, self._accumulated_embeds.device)
            if embed_to_add.shape[0] != self._accumulated_embeds.shape[0]:
                embed_to_add = embed_to_add.expand(self._accumulated_embeds.shape[0], -1, -1).contiguous()
            self._accumulated_embeds = torch.cat([self._accumulated_embeds, embed_to_add], dim=1)
            accum, key = self._accumulated_embeds, "inputs_embeds"
        else:
            new_tok = to_card(input_ids, self._accumulated_ids.device)
            if new_tok.dim() == 1:
                new_tok = new_tok.unsqueeze(0)
            self._accumulated_ids = torch.cat([self._accumulated_ids, new_tok], dim=1)
            accum, key = self._accumulated_ids, "input_ids"
        run_inputs = {key: accum}
        if 'position_ids' in self.graph_inputs:
            pos_ids = torch.arange(accum.shape[1], dtype=torch.long, device=device).unsqueeze(0).expand(accum.shape[0], -1)
            run_inputs["position_ids"] = self._shape_positions(pos_ids)
        self._add_visual_stubs(run_inputs)
        self.executor.run(run_inputs)
        return accum.shape[0]

    def decode_multi_step(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Evaluate `n` tokens in ONE forward pass at the cache's end (a speculative verify): a decode step of `n` rows
        (the paged cache's `decode_rows`), replayed under its own step key like a one-token step
        (sequence_graph.SequenceGraph, its decode phase); a cache that cannot take it is refused by name (never a prefill chunk in
        its place). Row i attends to the cache and rows 0..i. Returns the `[1, n, hidden]` states; the cache then holds
        `n` more positions - the caller truncates what it does not keep (`cache.truncate`)."""
        if self.kv_wrapper is None or self.recurrent_state is not None:
            raise RuntimeError("ZERO FALLBACK: a multi-token verify step needs the paged KV cache of a non-recurrent model")
        device = input_ids.device
        batch_size, n = int(input_ids.shape[0]), int(input_ids.shape[1])
        if not self.kv_wrapper.rows_supported(n):
            raise RuntimeError(f"ZERO FALLBACK: a verify pass of {n} rows needs a KV cache that takes a decode step of "
                               f"{n} rows (one sequence, unspilled, unquantised, max_decode_rows >= {n}); "
                               f"`--speculative ngram` refuses such a cache before it drafts")
        start = self.kv_wrapper.get_cache_len()
        if self.uses_absolute_position:
            pos = torch.arange(start, start + n, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        else:
            pos = torch.arange(0, n, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        if self.uses_embeds:
            run_inputs = {"inputs_embeds": self._embed_from_ids(input_ids)}
        else:
            run_inputs = {"input_ids": input_ids}
        if "position_ids" in self.graph_inputs:
            run_inputs["position_ids"] = self._shape_positions(pos)
        self._add_visual_stubs(run_inputs)
        self.kv_wrapper.begin_rows(n)               # a decode step of n rows: replayable, no page re-reserved per pass
        self.executor.decode_step = n               # its own step key of the sequence graph, beside the one-token key
        try:
            self.executor.run(run_inputs)
        finally:
            self.executor.decode_step = False
            self.kv_wrapper.end_rows()
        self.kv_wrapper.set_decode_mode(actual_seq_len=1)
        hidden_states = self.executor.get_hidden_states(expected_hidden_dim=self.hidden_dim, expected_batch_size=batch_size)
        if hidden_states is None:
            raise RuntimeError("ZERO FALLBACK: Speculative verify step could not extract hidden_states.")
        while hidden_states.dim() > 3:
            hidden_states = hidden_states.squeeze(0)
        return hidden_states

    def decode_step(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single decode step. O(1) with KV cache, O(n) fallback."""
        batch_size = input_ids.shape[0]
        device = input_ids.device

        if self.kv_wrapper is not None or self.recurrent_state is not None:
            self._run_stateful_decode_step(input_ids, inputs_embeds, batch_size, device)
        else:
            batch_size = self._run_unstateful_decode_step(input_ids, inputs_embeds, device)

        # Extract hidden states
        hidden_states = self.executor.get_hidden_states(
            expected_hidden_dim=self.hidden_dim,
            expected_batch_size=batch_size,
        )
        if hidden_states is None:
            raise RuntimeError(
                "ZERO FALLBACK: Decode step could not extract hidden_states."
            )
        while hidden_states.dim() > 3:
            hidden_states = hidden_states.squeeze(0)
        return hidden_states

    def cleanup(self, keep_cache: bool = False):
        """Release per-request resources (KV cache, intermediates).

        Respects executor._persistent: when True, executor stays alive
        with weights in VRAM and compiled sequence cached. Only KV cache
        and per-request intermediates are cleared. `keep_cache`: the cache's
        positions belong to a serving session (core/state/kv_session.py) and
        stay, with the wrapper the session holds.
        """
        is_persistent = getattr(self.executor, '_persistent', False) if self.executor else False
        device = getattr(self.executor, 'device', 'cuda') if self.executor else 'cuda'

        if self.executor is not None:
            self.executor.cleanup()  # Respects _persistent flag internally
            if not is_persistent:
                self.executor = None  # Drop reference (executor lives in ctx.executors)

        if self.kv_wrapper is not None:
            if keep_cache:
                self.kv_wrapper.end_request()
            else:
                self.kv_wrapper.reset_for_new_sequence()
            self.kv_wrapper = None

        if self.recurrent_state is not None:
            if not keep_cache:
                self.recurrent_state.reset()
            self.recurrent_state = None

        if not is_persistent:
            release_flow_memory(device)

    # ── decode branches (two contexts on one LM, see kv_cache_wrapper.KVBranch) ──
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

    def _embed_from_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs via executor's embed_tokens weight (or stream its rows from disk when planned)."""
        specs = getattr(self.executor, "disk_stream_specs", None)
        strat = getattr(self.executor, "disk_stream_strategy", None)
        if specs and strat is not None:
            streamed = strat.run_disk_stream_embed(
                specs, input_ids, device=str(input_ids.device),
                compute_dtype=getattr(self.executor, "dtype", None),
            )
            if streamed is not None:
                return streamed
        embed_weight = self.executor.get_embed_tokens()
        if embed_weight is None:
            raise RuntimeError("ZERO FALLBACK: Graph expects inputs_embeds but no embedding weight found.")
        return gather_rows(embed_weight, input_ids, device=input_ids.device)


# ═══════════════════════════════════════════════════════════════════════════════
# GenerationStrategy - Text vs Image Differences
# ═══════════════════════════════════════════════════════════════════════════════

class GenerationStrategy(ABC):
    """Abstract strategy encapsulating text/image generation differences."""

    @abstractmethod
    def create_generator(self, defaults: Dict, resolver: Any, tokenizer: Any) -> 'AutoregressiveGenerator':
        """Create the appropriate AutoregressiveGenerator (`tokenizer`: the flow's runner, its contract facts)."""

    @abstractmethod
    def get_logits(self, last_hidden: torch.Tensor, step_idx: int) -> torch.Tensor:
        """Compute logits from last hidden state."""

    @abstractmethod
    def embed_token(self, next_token: torch.Tensor, step_idx: int) -> torch.Tensor:
        """Embed sampled token for next decode step."""

    @abstractmethod
    def prepare_decode_input(
        self, next_token: torch.Tensor, token_embed: torch.Tensor, batch_size: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prepare (input_ids, inputs_embeds) for the next decode step."""

    @abstractmethod
    def process_output(self, generated_tokens: torch.Tensor, ctx: FlowContext) -> None:
        """Process final generated tokens into output (text or image)."""


class TextStrategy(GenerationStrategy):
    """Strategy for pure text LLM generation (DeepSeek, Llama, etc.).

    DATA-DRIVEN: logits computed by running lm_head graph executor.
    The lm_head graph has symbolic seq_len - accepts any sequence length.
    """

    def __init__(self, lm_head_executor, session: GraphLMSession):
        self._lm_head_executor = lm_head_executor
        self._session = session

    def create_generator(self, defaults: Dict, resolver: Any, tokenizer: Any):
        from neurobrix.pytorch.core.module.autoregressive.generator import AutoregressiveGenerator
        from neurobrix.core.module.tokenizer.contract import facts_of
        # the stop: the tokenizer's EOS fact (contract 2.3); null at the creator ends on the length bound alone
        eos = facts_of(tokenizer, "autoregressive_text (compiled)").eos_token_id
        config = build_generator_config(defaults, resolver, gen_type="autoregressive_text", eos_token_id=eos)
        return AutoregressiveGenerator(config)

    def get_logits(self, last_hidden: torch.Tensor, step_idx: int) -> torch.Tensor:
        specs = getattr(self._lm_head_executor, "disk_stream_specs", None)
        strat = getattr(self._lm_head_executor, "disk_stream_strategy", None)
        if specs and strat is not None and any(s.get("kind") in ("linear", "lm_head") for s in specs.values()):
            B, S, H = last_hidden.shape
            out = strat.run_disk_stream_tensors(
                self._lm_head_executor.disk_stream_component, {"input": last_hidden.reshape(B * S, H)},
                device=str(last_hidden.device), compute_dtype=getattr(self._lm_head_executor, "dtype", None))
            return next(iter(out.values())).to(last_hidden.dtype).reshape(B, S, -1)
        outputs = self._lm_head_executor.run({"input": last_hidden})
        return outputs["output"]

    def embed_token(self, next_token: torch.Tensor, step_idx: int) -> torch.Tensor:
        # No-op for text: the graph handles embedding internally via aten::embedding.
        # prepare_decode_input returns (input_ids, None) - token_embed is unused.
        return next_token

    def prepare_decode_input(
        self, next_token: torch.Tensor, token_embed: torch.Tensor, batch_size: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        decode_ids = next_token.unsqueeze(1) if next_token.dim() == 1 else next_token
        return decode_ids, None

    def process_output(self, generated_tokens: torch.Tensor, ctx: FlowContext) -> None:
        ctx.variable_resolver.resolved["global.output_tokens"] = generated_tokens
        ctx.variable_resolver.resolved["output_tokens"] = generated_tokens

        # SNAC audio post-processing for TTS models (Orpheus)
        audio_output_type = ctx.pkg.defaults.get("audio_output_type")
        if audio_output_type == "snac_tokens":
            generated_ids = generated_tokens.tolist() if hasattr(generated_tokens, 'tolist') else list(generated_tokens)
            ctx.variable_resolver.resolved["global.generated_token_ids"] = generated_ids
            from neurobrix.pytorch.core.flow.audio_utils import postprocess_audio_output
            postprocess_audio_output(ctx)


class ImageStrategy(GenerationStrategy):
    """Strategy for VQ image generation (Janus, LlamaGen, etc.)."""

    def __init__(
        self,
        head_executor,
        embed_executor,
        aligner_executor,
        decoder_executor,
        output_extractor,
        ensure_weights_fn: Callable,
        cfg_weight: float,
        vq_token_offset: int,
        defaults: Dict,
    ):
        self._head = head_executor
        self._embed = embed_executor
        self._aligner = aligner_executor
        self._decoder = decoder_executor
        self._output_extractor = output_extractor
        self._ensure_weights = ensure_weights_fn
        self._cfg_weight = cfg_weight
        self._use_cfg = cfg_weight > 1.0
        self._vq_token_offset = vq_token_offset
        self._defaults = defaults

    def create_generator(self, defaults: Dict, resolver: Any, tokenizer: Any):
        """VQ image generator: fixed max_tokens = num_patches^2, no EOS (the Triton twin's rule)."""
        from neurobrix.pytorch.core.module.autoregressive.generator import VQImageGenerator
        config = build_generator_config(defaults, resolver, gen_type="autoregressive_image", eos_token_id=None)
        return VQImageGenerator(config)

    def get_logits(self, last_hidden: torch.Tensor, step_idx: int) -> torch.Tensor:
        if self._use_cfg and last_hidden.shape[0] >= 2:
            # Run head separately for cond/uncond (head built with batch=1)
            logits_cond = self._run_head(last_hidden[0:1, ...], step_idx)
            logits_uncond = self._run_head(last_hidden[1:2, ...], step_idx)
            # CFG guidance via the unified CFGEngine (single formula authority).
            # Identical to the prior inline `uncond + scale*(cond - uncond)`.
            # Lazy import avoids the cfg.engine<->flow circular import at load.
            from neurobrix.pytorch.core.cfg.engine import CFGEngine
            return CFGEngine.apply_guidance(logits_cond, logits_uncond, self._cfg_weight)
        return self._run_head(last_hidden, step_idx)

    def embed_token(self, next_token: torch.Tensor, step_idx: int) -> torch.Tensor:
        # gen_embed component
        input_name = get_graph_input_name(self._embed, "input_ids")
        embed_input = next_token
        output = self._embed.run({input_name: embed_input})
        token_embed = self._output_extractor.extract_embedding(output)
        if token_embed.dim() == 3 and token_embed.shape[1] > 1:
            token_embed = token_embed[:, 0:1, :]
        return token_embed

    def prepare_decode_input(
        self, next_token: torch.Tensor, token_embed: torch.Tensor, batch_size: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # gen_aligner: align VQ embedding to LM space
        input_name = get_graph_input_name(self._aligner, "x")
        aligner_output = self._aligner.run({input_name: token_embed})
        aligned_embed = self._output_extractor.extract_embedding(aligner_output)
        if aligned_embed.dim() == 3 and aligned_embed.shape[1] > 1:
            aligned_embed = aligned_embed[:, 0:1, :]

        # Offset token to LM vocab range
        decode_token = next_token + self._vq_token_offset
        if decode_token.dim() == 1:
            decode_token = decode_token.unsqueeze(0).unsqueeze(1)
        elif decode_token.dim() == 2 and decode_token.shape[0] == 1:
            pass

        # Duplicate for CFG batch
        if self._use_cfg:
            if aligned_embed.shape[0] == 1:
                aligned_embed = aligned_embed.expand(2, -1, -1).contiguous()
            decode_token = decode_token.expand(2, -1).contiguous()

        return decode_token, aligned_embed

    def process_output(self, generated_tokens: torch.Tensor, ctx: FlowContext) -> None:
        # Load decoder weights
        decoder_name = ctx.pkg.topology["flow"]["generation"].get("decoder_component", "gen_vision_model")
        if decoder_name in ctx.executors:
            self._ensure_weights(decoder_name)

        decoder = ctx.executors.get(decoder_name)
        if decoder is None:
            raise RuntimeError(f"ZERO FALLBACK: Decoder executor '{decoder_name}' not found.")

        # Get decode shape from generator config
        image_size = self._defaults.get("image_size")
        patch_size = self._defaults.get("patch_size")
        codebook_dim = self._defaults.get("codebook_dim")
        if not all((image_size, patch_size, codebook_dim)):
            raise RuntimeError(
                "ZERO FALLBACK: VQ decode requires image_size, patch_size, codebook_dim in defaults."
            )
        # Get decoder input name from graph
        decoder_dag = decoder._dag
        input_name = "input"
        if decoder_dag:
            input_tensor_ids = decoder_dag.get("input_tensor_ids", [])
            if input_tensor_ids:
                first_input = input_tensor_ids[0]
                if "::" in first_input:
                    input_name = first_input.split("::")[-1]

        decoder_output = decoder.run({input_name: generated_tokens})
        image = self._output_extractor.extract_image(decoder_output)

        ctx.variable_resolver.resolved["global.output_image"] = image
        ctx.variable_resolver.resolved["output_image"] = image

    def _run_head(self, hidden: torch.Tensor, step_idx: int) -> torch.Tensor:
        """Run gen_head component on hidden states."""
        input_name = get_graph_input_name(self._head, "x")
        output = self._head.run({input_name: hidden})
        logits = self._output_extractor.extract_logits(output)
        if logits.dim() == 3 and logits.shape[1] > 1:
            logits = logits[:, 0:1, :]
        return logits


# ═══════════════════════════════════════════════════════════════════════════════
# AutoregressiveHandler - Universal Loop
# ═══════════════════════════════════════════════════════════════════════════════


@register_flow("autoregressive_generation")
class AutoregressiveHandler(FlowHandler):
    """
    Universal autoregressive generation handler.

    Same ~40 line loop for ALL models (text LLM, VQ image).
    Strategy pattern encapsulates the 5 text/image differences.

    ZERO SEMANTIC: No domain knowledge beyond token generation.
    ZERO HARDCODE: Component names from topology.
    """

    def __init__(
        self,
        ctx: FlowContext,
        execute_component_fn: Callable[[str, str, Optional[torch.Tensor]], Optional[Any]],
        ensure_weights_fn: Callable[[str], None],
        unload_weights_fn: Callable[[str], None],
        input_resolver: Optional[Any] = None,
        input_synthesizer: Optional[Any] = None,
        output_extractor: Optional[Any] = None,
    ):
        super().__init__(ctx)
        self._execute_component = execute_component_fn
        self._ensure_weights_loaded = ensure_weights_fn
        self._unload_component_weights = unload_weights_fn
        self._input_resolver = input_resolver
        self._input_synthesizer = input_synthesizer
        self._output_extractor = output_extractor
        self._active_session: Optional[GraphLMSession] = None

    def _can_speculate_ngram(self, session, strategy, generator, batch_size: int) -> bool:
        if getattr(self.ctx, "speculative", "none") != "ngram":
            return False
        if batch_size != 1 or float(getattr(generator, "temperature", 1.0)) != 0.0:
            raise RuntimeError("ZERO FALLBACK: --speculative ngram requires batch_size == 1 and temperature == 0.0")
        if getattr(generator, "constraint", None) is not None:
            raise RuntimeError("ZERO FALLBACK: --speculative ngram is not supported with grammar constraints")
        if session.kv_wrapper is None or getattr(session.kv_wrapper, "cache", None) is None:
            raise RuntimeError("ZERO FALLBACK: --speculative ngram requires a paged KV cache")
        if not session.kv_wrapper.rows_supported(MAX_DRAFT + 1):
            raise RuntimeError(f"ZERO FALLBACK: --speculative ngram verifies up to {MAX_DRAFT + 1} rows a pass as a "
                               f"decode step, and this KV cache does not take one (one sequence, unspilled, "
                               f"unquantised, max_decode_rows >= {MAX_DRAFT + 1})")
        if session.recurrent_state is not None or not isinstance(strategy, TextStrategy):
            raise RuntimeError("ZERO FALLBACK: --speculative ngram requires a non-recurrent TextStrategy")
        return True

    def _speculate_verify_step(self, session, strategy, generator, next_token: torch.Tensor,
                               draft: List[int], step_idx: int, device) -> tuple:
        kv_before = session.kv_wrapper.cache.get_seq_len()
        verify_ids = torch.tensor([[int(next_token.item()), *draft]], dtype=torch.long, device=device)
        hidden_multi = session.decode_multi_step(verify_ids)
        logits_multi = strategy.get_logits(hidden_multi, step_idx)
        emitted_ids: List[int] = []
        acc = 0
        is_done = False
        last_tok = next_token
        for i in range(len(draft) + 1):
            tok_t, is_done = generator.step(logits_multi[:, i : i + 1, :], step_idx + i)
            tid = int(tok_t.item())
            emitted_ids.append(tid)
            last_tok = tok_t
            if i < len(draft) and tid == int(draft[i]):
                acc += 1
                if is_done:
                    break
                continue
            break
        if acc < len(draft):
            session.kv_wrapper.cache.truncate(kv_before + 1 + acc)
        return emitted_ids, acc, is_done, last_tok

    def _ngram_speculative_steps(self, session, strategy, generator, input_ids: torch.Tensor,
                                 hidden: torch.Tensor):
        """The n-gram speculative decode as a generator that yields after each draft-and-verify iteration (or plain
        step), so a scheduler can interleave it; core/runtime/steps.drain runs it whole."""
        from neurobrix.core.state.ngram_speculative import lookup_ngram_draft
        max_new = int(getattr(generator, "max_tokens", 0) or 0)
        if max_new <= 0:
            return
        device = input_ids.device
        logits = strategy.get_logits(hidden[:, -1:, :], 0)
        next_token, is_done = generator.step(logits, 0)
        context_tokens = [int(t) for t in input_ids[0].tolist()] + [int(next_token.item())]
        step_idx, drafted, accepted_total = 1, 0, 0
        max_new = int(getattr(generator, "max_tokens", 0) or 0)
        while not is_done and len(generator.get_generated_tokens()) < max_new:
            remaining = max_new - len(generator.get_generated_tokens())
            draft = lookup_ngram_draft(context_tokens, max_draft_tokens=min(MAX_DRAFT, remaining - 1)) if remaining > 1 else []
            if not draft:
                decode_ids, decode_embeds = strategy.prepare_decode_input(next_token, next_token, 1)
                h = session.decode_step(decode_ids, inputs_embeds=decode_embeds)
                logits = strategy.get_logits(h[:, -1:, :], step_idx)
                next_token, is_done = generator.step(logits, step_idx)
                context_tokens.append(int(next_token.item()))
                step_idx += 1
                yield step_idx
                continue
            emitted, acc, is_done, next_token = self._speculate_verify_step(
                session, strategy, generator, next_token, draft, step_idx, device,
            )
            drafted += len(draft)
            accepted_total += acc
            context_tokens.extend(emitted)
            step_idx += len(emitted)
            yield step_idx
        log.info(
            f"[Speculative] ngram: drafted={drafted} accepted={accepted_total} forward_passes_saved={accepted_total}"
        )

    def _request_steps(self, session, strategy, generator, input_ids: torch.Tensor,
                       batch_size: int, start: int, chunk, dev_sync, mem_note):
        """The request's prefill and token-by-token decode as one generator, a yield per chunk and per token step (owning
        the prefill hidden's lifetime); a speculating request (ngram) yields once per draft-and-verify iteration."""
        from neurobrix.core.runtime.phase_trace import mark as _phase_mark
        if start == 0:
            yield from self._measuring_prefix(session, strategy, generator, input_ids, batch_size, chunk)
        # ── PREFILL ────────────────────────────────────
        hidden = yield from session.prefill_steps(input_ids, batch_size, start=start, chunk=chunk)
        _phase_mark("flow.prefill.done", dev_sync, mem_note)
        if self._can_speculate_ngram(session, strategy, generator, batch_size):
            yield from self._ngram_speculative_steps(session, strategy, generator, input_ids, hidden)
            return
        steps = self.decode_steps(session, strategy, generator, hidden, batch_size)
        del hidden                     # the prefill's rows are the generator's alone: its first decode step frees them
        yield from steps

    def _measuring_prefix(self, session, strategy, generator, input_ids: torch.Tensor, batch_size: int, chunk):
        """A request that measures precision records (core/dtype/calibration.py: a first run with no usable record) runs
        its measurement first, on its own prefill and decode steps, and the request after it: a prefill, then greedy
        decode steps until every census that ran in it has ended (`calibration.settle`: a decode step that adds no op,
        then a component outside the decode step at its next pass that adds none), at most the request's own length
        (`generator.max_tokens`), where the censuses still running end there (`calibration.end_measurement`). Nothing
        of it reaches the request: no token is sampled, committed or emitted (the generator, its random stream and its
        constraint are untouched) and the request's own prefill resets the sequence, so the request runs the
        conservative path an unmeasured run runs, whose output it equals. Cost: one prefill and the decode steps the
        censuses need (one or two). A request that measures nothing does nothing here."""
        from neurobrix.core.dtype import calibration as cal
        before = cal.measured_passes()
        if not before:
            return
        hidden = yield from session.prefill_steps(input_ids, batch_size, start=0, chunk=chunk)
        step_idx = 0
        while True:
            logits = strategy.get_logits(hidden[:, -1:, :], step_idx)
            if not cal.measured_since(before) or step_idx + 1 >= int(generator.max_tokens):
                break
            token = (logits[:, -1, :] if logits.dim() == 3 else logits).argmax(dim=-1, keepdim=True)
            hidden = self._decode_next(session, strategy, token, step_idx, batch_size)
            step_idx += 1
        del hidden
        cal.end_measurement(before, getattr(session.executor, "mode", "compiled"))

    def decode_steps(self, session, strategy, generator, hidden: torch.Tensor, batch_size: int):
        """The token-by-token decode of a prefilled request, as a generator that yields after each token's step (the
        step index) and ends when the generator is done (core/runtime/steps.drain runs it whole). Where the request
        allows it (decode_run_ahead), from the second token on the step of the next token is queued before the token is
        read back, and the step that ran past the last token is rewound."""
        from neurobrix.pytorch.core.flow.decode_run_ahead import readback_for
        # ── DECODE LOOP ────────────────────────────────
        _debug_decode = os.environ.get("NBX_DEBUG_DECODE", "0") == "1"
        _dump_path = os.environ.get("NBX_DUMP_LOGITS")
        readback = None
        for step_idx in generator:
            logits = strategy.get_logits(hidden[:, -1:, :], step_idx)
            if _dump_path and step_idx == 0:
                import json as _json_dl
                flat = logits.detach().float().reshape(-1).cpu().tolist()
                idx_sorted = sorted(range(len(flat)), key=lambda i: -flat[i])[:10]
                with open(_dump_path, 'w', encoding="utf-8") as _f:
                    # PyTorch path dump tag (compiled or sequential mode);
                    # the matching triton-path dump in
                    # triton/flow/autoregressive.py uses "triton".
                    # Historical value "native" was renamed for vocabulary
                    # consistency - see project guidelines "Execution Modes".
                    # the whole first-token logits too: the identity proof of a prefill class (a row count
                    # keyed by its bucket vs exactly) compares them bit for bit (2026-10-19)
                    _json_dl.dump({"engine": "compiled", "vocab_size": len(flat),
                                   "top10": [(i, flat[i]) for i in idx_sorted],
                                   "argmax": idx_sorted[0], "logits": flat}, _f)
                log.debug(f"[NBX_DUMP_LOGITS] compiled dumped top10 to {_dump_path}")
            # `flow.first_token` is stamped inside the step, at the per-token
            # emit site every decoding flow shares (decode_progress.emit).
            next_token = generator.sample(logits, step_idx)
            if readback is not None and step_idx + 1 < generator.max_tokens:
                # run ahead: the token's readback is queued, then the next step, and only then is the token read
                readback.start(next_token)
                mark = session.kv_wrapper.cache.get_seq_len()
                hidden = self._decode_next(session, strategy, next_token, step_idx, batch_size)
                if generator.commit(next_token, step_idx, readback.token()):
                    session.kv_wrapper.cache.truncate(mark)       # the step past the last token is dropped
                    break
                yield step_idx
                continue
            is_done = generator.commit(next_token, step_idx)
            if _debug_decode and step_idx < 15:
                h_last = hidden[0, -1, :].float()
                l_last = logits[0, -1, :].float() if logits.dim() == 3 else logits[0, :].float()
                top5_p, top5_i = torch.topk(torch.softmax(l_last, dim=-1), 5)
                cache_info = session.kv_wrapper.get_cache_info() if session.kv_wrapper else {}
                log.debug(f"  [DBG] step={step_idx} token={next_token.item()} h_norm={h_last.norm():.1f} "
                          f"logit_max={l_last.max():.2f} top1_prob={top5_p[0]:.4f} top5={top5_i.tolist()} "
                          f"cache_seq={cache_info.get('seq_len', '?')} pos_off={cache_info.get('position_offset', '?')}")
            if is_done:
                break
            if step_idx == 0:
                # the first token is read before the first decode step (where its step is compiled and captured) is
                # queued, so the run-ahead starts at the second token and adds nothing to the time to the first
                readback = readback_for(session, batch_size, next_token, _debug_decode)
            hidden = self._decode_next(session, strategy, next_token, step_idx, batch_size)
            yield step_idx

    @staticmethod
    def _decode_next(session, strategy, next_token: torch.Tensor, step_idx: int, batch_size: int) -> torch.Tensor:
        """The decode step that feeds `next_token` back, its id never leaving the device."""
        token_embed = strategy.embed_token(next_token, step_idx)
        decode_ids, decode_embeds = strategy.prepare_decode_input(next_token, token_embed, batch_size)
        return session.decode_step(decode_ids, inputs_embeds=decode_embeds)

    def _finalize_execute(self, gen_info: Dict, session, strategy, generator, input_ids: torch.Tensor,
                          prompt_ids: List[int], kv_session, start: int) -> Dict[str, Any]:
        """Process generated tokens, release weights/cache per persistence, and record serving session."""
        generated_tokens = generator.get_generated_tokens()
        strategy.process_output(generated_tokens, self.ctx)
        # Zero Outsider (ZO-0): SNAC codec built into the .nbx → run it as a stage
        # (no vendor `snac`, no HF download).
        self._run_snac_codec_decoder(generated_tokens)
        cache_len = session.kv_wrapper.get_cache_len() if session.kv_wrapper is not None else 0
        if not self.ctx.persistent_mode:
            # R30 mirror of the Triton flow: a non-persistent executor releases its language model through the
            # strategy's own unload, its install (a lazy plan's pins and ratchet) uninstalled first - never the bare
            # weight release that left the strategy holding the previous request's load
            from neurobrix.core.runtime.lm_facts import session_lm_name as _lm_name
            self._unload_component_weights(_lm_name(gen_info, self.ctx.executors))
        _kv_cache = getattr(getattr(session, "kv_wrapper", None), "cache", None)
        from neurobrix.core.state.kv_tier import stateless_text_prefix_allowed as _allow_prefix
        if _allow_prefix(gen_info.get("type"), int(input_ids.shape[0])) and kv_session is None and self.ctx.kv_tier is not None and _kv_cache is not None and _kv_cache.paged:
            from neurobrix.pytorch.kv_session import held_ids
            generated = [int(t) for t in generated_tokens.flatten().tolist()] if hasattr(generated_tokens, "flatten") else [int(t) for t in generated_tokens]
            self.ctx.kv_tier.park(held_ids(prompt_ids, generated, cache_len), _kv_cache)
        session.cleanup(keep_cache=kv_session is not None)
        if kv_session is not None:
            from neurobrix.pytorch.kv_session import held_ids
            generated = [int(t) for t in generated_tokens.flatten().tolist()]                 if hasattr(generated_tokens, "flatten") else [int(t) for t in generated_tokens]
            kv_session.record(held_ids(prompt_ids, generated, cache_len), start, len(prompt_ids),
                              session.prefilled_rows, session.padded_rows)
        self._unload_non_lm_weights(gen_info)
        out = self._resolved_with_the_prefilled_ids(input_ids)
        if start:
            out["global.cached_tokens"] = int(start)
        return out

    def execute(self) -> Dict[str, Any]:
        """Execute autoregressive_generation flow - universal for all models: `execute_steps` run to its end, in the
        inference mode a request that owns the device runs in (a scheduler enters it around each unit instead)."""
        from neurobrix.core.runtime.steps import drain
        with torch.inference_mode():
            return drain(self.execute_steps())

    def unit_context(self):
        """The thread state each unit of `execute_steps` must run in (core/serving `Phase.around`): Torch's inference mode."""
        return torch.inference_mode()

    @session_turn_steps
    def execute_steps(self, kv_session):
        """`execute` as a generator, one yield per prefill chunk and per token step; it returns the flow's outputs. A serving
        session's request (`ctx.kv_session`, core/state/kv_session.py) that fails, or is closed early, leaves the session
        holding nothing."""
        # ── SETUP ──────────────────────────────────────────
        gen_info = self.ctx.pkg.topology.get("flow", {}).get("generation", {})
        if not gen_info:
            raise RuntimeError("ZERO FALLBACK: autoregressive_generation requires flow.generation info.")
        gen_type = gen_info.get("type")
        if kv_session is not None and gen_type != "autoregressive_text":
            raise RuntimeError(f"ZERO FALLBACK: a serving session keeps the KV cache of a text decode; this flow generates '{gen_type}'")
        # Serve TTFT reconciliation instrument (NBX_PHASE_TRACE=1): one
        # stamp per phase boundary; the prefill stamp waits for the GPU.
        from neurobrix.core.runtime.phase_trace import mark as _phase_mark

        def _dev_sync():  # every device the plan names (block_scatter rows span them), never another card
            from neurobrix.core.device_utils import sync_plan
            sync_plan(self.ctx.plan)

        _mem_note = _phase_mem_note      # module-level: the session stamps use it too
        session = self._create_session(gen_info)
        self._active_session = session
        _phase_mark("flow.session.created", _dev_sync, _mem_note)
        strategy = self._create_strategy(gen_info, session)
        generator: Any = strategy.create_generator(self.ctx.pkg.defaults, self.ctx.variable_resolver,
                                                       self.ctx.modules.get("tokenizer"))
        generator.constraint = self.ctx.constraint          # the request's decode constraint, or None
        claim_the_executor(self.ctx, session, generator)
        device = self._parse_device()
        generator.set_generation_params(device=torch.device(device))
        input_ids = self._tokenize(gen_info, device)
        batch_size = input_ids.shape[0]
        _phase_mark("flow.tokenized", None, _mem_note)
        # Pass prompt token IDs to generator for repetition penalty context.
        # HuggingFace penalizes tokens from BOTH prompt and generated text.
        prompt_ids = [int(t) for t in input_ids[0].tolist()]
        generator.set_prompt_ids(prompt_ids)
        _dev_sync()
        # A serving session's cache already holds the positions its ids match (core/state/kv_session.py); only the
        # rest is prefilled, in the plan's chunks when it plans one (KVCachePlan.prefill_chunk)
        # the plan's chunk is a SESSION's (its turns' bytes must not depend on where a turn ended); a one-shot request
        # prefills in one pass
        chunk = (
            getattr(getattr(self.ctx.plan, "kv_cache_plan", None), "prefill_chunk", None)
            if kv_session is not None else None
        )
        from neurobrix.core.state.kv_tier import stateless_text_prefix_allowed
        _kv_cache = getattr(getattr(session, "kv_wrapper", None), "cache", None)
        if kv_session is not None:
            if self.ctx.kv_tier is not None and hasattr(kv_session.cache, "tier_resume"):
                self.ctx.kv_tier.prepare(kv_session, kv_session.cache, prompt_ids, session.recurrent_state)   # a parked continuation restored
            start = reusable_prefix(kv_session.match(prompt_ids), session.recurrent_state)
        elif stateless_text_prefix_allowed(gen_type, batch_size) and self.ctx.kv_tier is not None and _kv_cache is not None and _kv_cache.paged and self._can_restore_prefix(_kv_cache, gen_info):
            start = self.ctx.kv_tier.restore_into(_kv_cache, prompt_ids, session.recurrent_state)
        else:
            start = 0
        with reset_recurrent_on_error(session):
            yield from self._request_steps(session, strategy, generator, input_ids, batch_size, start, chunk, _dev_sync, _mem_note)
        _dev_sync()
        # ── OUTPUT + CLEANUP ───────────────────────────────
        return self._finalize_execute(gen_info, session, strategy, generator, input_ids, prompt_ids, kv_session, start)

    def _resolved_with_the_prefilled_ids(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        """The flow's outputs (`resolve_all`), the contract's `global.input_ids` / `global.attention_mask` stated first as
        the ids this flow prefilled and their all-ones mask. Left unresolved, `resolve_all` called the tokenizer module
        on the container's default prompt padded to the tokenizer's max length: granite's vendor value (2**63 - 1)
        raised a MemoryError after the answer."""
        resolved = self.ctx.variable_resolver.resolved
        resolved["global.input_ids"] = input_ids
        resolved["global.attention_mask"] = torch.ones_like(input_ids)
        return self.ctx.variable_resolver.resolve_all()

    def _run_snac_codec_decoder(self, generated_tokens) -> None:
        """ZO-0: decode orpheus SNAC tokens through the BUILT `codec.decoder`
        component. Redistributes the 7-tokens/frame stream into the 3 SNAC
        codebooks (pure python) and runs the codec as a proper stage via
        `_execute_component` (so symbolic shapes + the in-graph NoiseBlock randn
        are set up correctly). No `snac` import."""
        defaults = self.ctx.pkg.defaults
        if defaults.get("audio_output_type") != "snac_tokens":
            return
        if "codec.decoder" not in self.ctx.executors:
            return
        from neurobrix.core.flow.audio_utils import redistribute_snac_codes
        gen_ids = (generated_tokens.tolist()
                   if hasattr(generated_tokens, "tolist") else list(generated_tokens))
        codes = redistribute_snac_codes(
            gen_ids, defaults["audio_token_start"], defaults["vocab_size"])
        if codes is None:
            return
        c0, c1, c2 = codes
        dev = self._parse_device()
        rv = self.ctx.variable_resolver.resolved
        for key, vals in (("c0", c0), ("c1", c1), ("c2", c2)):
            t = torch.tensor([vals], dtype=torch.long, device=dev)
            rv[f"codec.decoder.{key}"] = t
            rv[key] = t
        self._execute_component("codec.decoder", "forward", None)
        wav = rv.get("codec.decoder.output_0")
        if wav is not None:
            rv["global.output_audio"] = wav

    # ─── SETUP HELPERS ─────────────────────────────────────────────────────────

    def _parse_device(self) -> str:
        """Parse device from primary_device, handling compound strategy strings."""
        device_str = self.ctx.primary_device
        if ":" in device_str and device_str.split(":", 1)[0] in ("tp", "pp", "fgp", "zero3"):
            devices_part = device_str.split(":", 1)[1]
            return devices_part.split(",")[0]
        return device_str

    def _resolve_or_create_executor(self, lm_name: str, dag: Dict[str, Any]):
        """Fetch or instantiate the GraphExecutor for `lm_name` and propagate persistent mode."""
        from neurobrix.core.runtime.factory import ExecutorFactory
        executor = self.ctx.executors.get(lm_name)
        if executor is None:
            allocation = None
            if hasattr(self.ctx.plan, 'components') and self.ctx.plan.components:
                allocation = self.ctx.plan.components.get(lm_name)
            elif hasattr(self.ctx.plan, 'allocations'):
                allocation = next((a for a in self.ctx.plan.allocations if getattr(a, 'name', None) == lm_name), None)
            elif hasattr(self.ctx.plan, 'get_allocation'):
                allocation = self.ctx.plan.get_allocation(lm_name)
            if allocation is None:
                available = list(self.ctx.plan.components.keys()) if hasattr(self.ctx.plan, 'components') else []
                raise RuntimeError(f"ZERO FALLBACK: No Prism allocation for '{lm_name}'.\nAvailable: {available}")
            executor = ExecutorFactory.create(
                component=lm_name, allocation=allocation, nbx_path=str(self.ctx.pkg.root_path),
                dag=dag, mode=self.ctx.mode, skip_weights=True,
            )
            # FGP mode detection
            strategy = getattr(allocation, 'strategy', '')
            strategy_str = strategy.value if hasattr(strategy, 'value') else str(strategy)
            if 'fgp' in strategy_str.lower():
                executor._is_fgp_mode = True
            self.ctx.executors[lm_name] = executor
        # Propagate persistent mode from FlowContext to GraphExecutor
        # Must happen BEFORE first execute so cleanup() preserves weights
        if self.ctx.persistent_mode and hasattr(executor, '_persistent'):
            executor._persistent = True
        return executor

    def _place_kv_cache(self, executor, kv_wrapper, device) -> None:
        """Record placement device(s) on a paged KV cache from any kept primary cache's public layer map."""
        cache = getattr(kv_wrapper, "cache", None)
        if cache is None or not hasattr(cache, "place"):
            return
        from neurobrix.pytorch.core.runtime.executor import KV_MEMO
        layer_devs = None
        for kept in (executor.__dict__.get(KV_MEMO) or {}).values():
            kc = getattr(kept, "cache", None)
            if kc is not None and hasattr(kc, "get_layer_devices"):
                ld = kc.get_layer_devices()
                if ld:
                    layer_devs = ld
                    break
        cache.place(torch.device(device), layer_devs)

    def _can_restore_prefix(self, kv_cache, gen_info: Optional[Dict[str, Any]] = None) -> bool:
        """Return True when `kv_cache` has known device placement for every layer; skip with one log line on a
        split plan that has no complete layer map yet (never fail the request or place split layers on one card)."""
        from neurobrix.core.runtime.lm_facts import session_lm_name
        from neurobrix.core.state.kv_tier import is_split_lm_plan
        lm_name = session_lm_name(gen_info, self.ctx.executors) if (gen_info and getattr(self.ctx, "executors", None)) else None
        split = is_split_lm_plan(getattr(self.ctx, "plan", None), lm_name)
        if not kv_cache.placement_known(split=split):
            log.info("[KVTier] prefix reuse off: no layer map on a split cache")
            return False
        return True

    def _acquire_kv_wrapper(self, executor, kv_session, kv_wrapper, lm_config: Dict[str, Any], device: str, dtype, hardware):
        """Acquire or reuse the executor's single KV cache wrapper across stateless (prewarm/completions)
        and served-session (chat) requests, matching triton/flow/autoregressive.py so a prewarm cache in
        KV_MEMO never stays co-resident beside _kv_served_wrapper on the same device."""
        from dataclasses import astuple
        from neurobrix.pytorch.core.module.cache.factory import StateCacheFactory
        from neurobrix.pytorch.core.runtime.executor import KV_MEMO, KV_TAKEN
        alone = self.ctx.scope is None or self.ctx.scope.alone()
        served = executor.__dict__.get("_kv_served_wrapper")
        if kv_wrapper is None and served is not None and (kv_session is not None or alone):
            prev = served.cache.holder
            if self.ctx.kv_tier is not None and prev is not None and not served.cache.spilled and served.cache.tier_length():
                self.ctx.kv_tier.park(prev.token_ids, served.cache)
            served.reset_for_new_sequence()
            served.cache.holder = None
            kv_wrapper = served
        _key = astuple(StateCacheFactory.config(self.ctx, lm_config, hardware))
        _memo = executor.__dict__.setdefault(KV_MEMO, {})
        if kv_wrapper is None and alone:
            if kv_session is not None:
                # Promote an idle prewarm/stateless wrapper from KV_MEMO to _kv_served_wrapper and
                # release any other idle memo wrappers so two full KV caches never coexist on the card.
                kv_wrapper = _memo.pop(_key, None)
                if kv_wrapper is not None:
                    kv_wrapper.reset_for_new_sequence()
                for stale in list(_memo.values()):
                    if hasattr(getattr(stale, "cache", None), "release"):
                        stale.cache.release()
                _memo.clear()
                if kv_wrapper is not None:
                    self._bind_served_wrapper(executor, kv_wrapper, lm_config)
            else:
                kv_wrapper = _memo.get(_key)
                if kv_wrapper is not None:
                    kv_wrapper.reset_for_new_sequence()
                else:
                    kv_wrapper = _memo[_key] = StateCacheFactory.create(
                        self.ctx, lm_config, device, dtype, hardware=hardware,
                    )
                executor.__dict__[KV_TAKEN] = kv_wrapper
        if kv_wrapper is None:
            kv_wrapper = StateCacheFactory.create(self.ctx, lm_config, device, dtype, hardware=hardware)
            if kv_session is not None:
                self._bind_served_wrapper(executor, kv_wrapper, lm_config)
        return kv_wrapper

    def _bind_served_wrapper(self, executor, kv_wrapper, lm_config: Dict[str, Any]) -> None:
        """Attach host spill policy and record `kv_wrapper` as the executor's single served wrapper."""
        from neurobrix.core.state.kv_tier import attach_spill, session_chunk_reserve
        log.info(attach_spill(kv_wrapper.cache, self.ctx.kv_tier,
                              getattr(self.ctx.plan, 'kv_cache_plan', None),
                              int(lm_config.get("max_position_embeddings") or 0)))
        kv_wrapper.spill_scores_bytes = session_chunk_reserve(getattr(self.ctx.plan, "kv_cache_plan", None), _itemsize)
        executor.__dict__["_kv_served_wrapper"] = kv_wrapper

    def _setup_kv_cache(self, executor, lm_config: Dict[str, Any], dag: Dict[str, Any], device: str, dtype):
        """Configure SDPA KV cache wrapper (or recompute oracle) and register op interceptors."""
        import os as _os_kv
        from neurobrix.pytorch.core.module.cache.factory import StateCacheFactory
        sdpa_op_types = {
            "aten::scaled_dot_product_attention",
            "aten::_scaled_dot_product_efficient_attention",
            "aten::_scaled_dot_product_flash_attention",
            "aten::_scaled_dot_product_cudnn_attention",
        }
        has_sdpa = any(op.get("op_type") in sdpa_op_types for op in dag.get("ops", {}).values())
        # NBX_KV_RECOMPUTE=1 (diagnostic, §8): run the O(n) accumulation path
        # instead of the KV cache - every decode step re-feeds the whole
        # context, exactly what the op-by-op triton dispatcher does, so a
        # per-pass op dump (NBX_DUMP_TIDS_PASS) has SAME-SHAPE operands on
        # both sides (D-TSEQ-ORPHEUS-STEP110: the KV engines dump [1, 1, …]
        # at pass k where triton-sequential dumps [1, k+prompt, …]).
        kv_session = getattr(self.ctx, "kv_session", None)
        if not has_sdpa or _os_kv.environ.get("NBX_KV_RECOMPUTE") == "1":
            if kv_session is not None:
                raise RuntimeError("ZERO FALLBACK: a serving session keeps the KV cache between turns, and this decode runs without one (no attention in the graph, or NBX_KV_RECOMPUTE=1)")
            if has_sdpa:
                log.debug("   [autoregressive] NBX_KV_RECOMPUTE=1: KV cache OFF, O(n) recompute reference")
            return kv_session, None
        # The KV cache, behind the same gate as the Triton session (R30): a graph without
        # SDPA, or the recompute reference, never asks for one. A serving session keeps its
        # wrapper (and the positions its cache holds) from turn to turn on this executor.
        kv_wrapper = kv_session.held(executor) if kv_session is not None else None
        # A served session takes the executor's ONE served cache (R30 mirror of triton/flow/autoregressive.py's
        # executor-scoped cache): the conversation it held before is parked in the KV host tier first, when one
        # serves, then the cache is reset - so a conversation that left the cache can come back from the host (a
        # new cache per session parked nothing: the reference GPU host's device cell, 2026-11-10 11:41).
        _hardware = (getattr(executor, 'vendor', None), getattr(executor, 'arch', None))
        kv_wrapper = self._acquire_kv_wrapper(executor, kv_session, kv_wrapper, lm_config, device, dtype, _hardware)
        self._place_kv_cache(executor, kv_wrapper, device)
        if kv_session is not None:
            kv_session.bind(executor, kv_wrapper, kv_wrapper.cache)
        # Register interceptors
        if hasattr(executor, 'register_op_interceptors'):
            executor.register_op_interceptors(kv_wrapper.get_interceptors())
        elif hasattr(executor, 'register_op_interceptor'):
            for sdpa_op, interceptor in kv_wrapper.get_interceptors().items():
                executor.register_op_interceptor(sdpa_op, interceptor)
        return kv_session, kv_wrapper

    def _detect_session_graph_specs(self, dag: Dict[str, Any], lm_name: str):
        """Inspect graph input specs, M-RoPE position rank, visual stubs, position policy, and hidden_dim."""
        # Detect graph inputs
        input_ids_list = dag.get('input_tensor_ids', [])
        graph_inputs = [tid.replace('input::', '') for tid in input_ids_list if tid.startswith('input::')]
        uses_embeds = 'inputs_embeds' in graph_inputs
        # position_ids rank from the graph's input spec: M-RoPE text
        # backbones declare [3, B, S] (temporal/height/width planes) -
        # the session lifts its 2-D text positions to that rank
        # (GraphLMSession._shape_positions). Data-driven, R15.
        _pos_shape = dag.get('tensors', {}).get('input::position_ids', {}).get('shape')
        position_ids_rank = len(_pos_shape) if isinstance(_pos_shape, (list, tuple)) else 2
        # DeepStack-lineage visual inputs (Qwen3-VL/omni): declared build
        # shapes for visual_pos_masks / deepstack_visual_embeds.N so a
        # pure-text request feeds empty stubs (GraphLMSession._add_visual_
        # stubs). Empty dict for every other graph - zero blast radius.
        visual_stub_specs = {
            tid[len('input::'):]: (spec or {}).get('shape')
            for tid, spec in dag.get('tensors', {}).items()
            if ((tid == 'input::visual_pos_masks' or tid.startswith('input::deepstack_visual_embeds.'))
                and isinstance((spec or {}).get('shape'), (list, tuple)))
        }
        # Detect position_ids policy: absolute vs relative
        # VQ-image autoregressive paths (Janus pattern) need absolute position_ids
        # regardless of which family they're packaged under (legacy "image",
        # current "multimodal"). Detection is data-driven via the topology's
        # flow.generation.type - INT arange detection is a defensive fallback
        # for models without that field.
        if self.ctx.pkg.manifest.get("family") is None:
            raise RuntimeError("ZERO FALLBACK: 'family' missing from manifest.json. Reimport the model.")
        gen_type = self.ctx.pkg.topology.get("flow", {}).get("generation", {}).get("type", "")
        uses_absolute_position = (gen_type == "autoregressive_image") or detect_int_arange_for_rope(dag)
        # Get hidden_dim
        lm_extracted = self.ctx.pkg.topology.get("extracted_values", {}).get(lm_name, {})
        hidden_dim = lm_extracted.get("hidden_size") or self.ctx.pkg.defaults.get("lm_config", {}).get("hidden_size")
        if hidden_dim is None:
            raise RuntimeError(f"ZERO FALLBACK: 'hidden_size' not found for '{lm_name}'.")
        return graph_inputs, uses_embeds, position_ids_rank, visual_stub_specs, uses_absolute_position, hidden_dim

    def _create_session(self, gen_info: Dict) -> GraphLMSession:
        """Create GraphLMSession with executor, KV cache, and interceptors."""
        from neurobrix.core.runtime.lm_facts import lm_config_of, session_lm_name
        from neurobrix.core.runtime.phase_trace import mark as _phase_mark
        lm_name = session_lm_name(gen_info, self.ctx.executors)
        device = self._parse_device()
        # Get dtype from Prism allocation
        dtype = torch.float32
        if hasattr(self.ctx.plan, 'get_allocation'):
            comp_alloc = self.ctx.plan.get_allocation(lm_name)
            if comp_alloc and hasattr(comp_alloc, 'dtype'):
                from neurobrix.pytorch.core.dtype.config import get_torch_dtype
                dtype = get_torch_dtype(comp_alloc.dtype)
        # Get/create GraphExecutor
        graph_path = Path(self.ctx.pkg.cache_path) / "components" / lm_name / "graph.json"
        # The session reads the graph's input table (names, position_ids
        # rank, visual stubs, sdpa presence) from the executor's OWN parsed
        # DAG once it exists - never from the file again. The 244 MB
        # graph.json of a 30B MoE parses in 4 s on the NFS runtime cache;
        # re-parsed per request it was 8.3 s of the 44.7 s serve TTFT at
        # 8.3k context (2026-09-03 reconciliation, xlong int4 row).
        dag = session_dag(self.ctx.executors.get(lm_name), graph_path, lm_name)
        executor = self._resolve_or_create_executor(lm_name, dag)
        lm_config = lm_config_of(self.ctx.pkg.defaults, self.ctx.pkg.topology, lm_name)
        # MoE config - values MUST come from lm_config (built by the build toolchain from model_registry.yml)
        num_experts = lm_config.get("num_experts")
        if num_experts is not None and num_experts > 1:
            norm_topk = lm_config.get("norm_topk_prob")
            if norm_topk is None:
                raise RuntimeError("ZERO FALLBACK: norm_topk_prob missing from lm_config for MoE model.\nAdd to the build toolchain's model_registry.yml: moe.norm_topk_prob")
            executor.set_moe_config(norm_topk_prob=norm_topk)
        # The MoE is declared first: the load reads the graph that runs (a plan mapping the routed experts from
        # their files reads them off the FUSED graph - core/runtime/expert_files.expert_loader_keys).
        # Ensure weights loaded (serve TTFT reconciliation stamps - R30
        # mirror of the triton _create_session: weights_ensured / kv_ready)
        self._ensure_weights_loaded(lm_name)
        _phase_mark("flow.session.weights_ensured", None, _phase_mem_note)
        kv_session, kv_wrapper = self._setup_kv_cache(executor, lm_config, dag, device, dtype)
        graph_inputs, uses_embeds, position_ids_rank, visual_stub_specs, uses_absolute_position, hidden_dim = (
            self._detect_session_graph_specs(dag, lm_name)
        )
        return self._finalize_session(
            executor, dag, kv_session, kv_wrapper, hidden_dim, graph_inputs,
            uses_embeds, uses_absolute_position, position_ids_rank,
            visual_stub_specs, _phase_mark, _phase_mem_note,
        )

    def _finalize_session(
        self, executor, dag, kv_session, kv_wrapper, hidden_dim, graph_inputs,
        uses_embeds, uses_absolute_position, position_ids_rank,
        visual_stub_specs, phase_mark, phase_mem_note,
    ) -> GraphLMSession:
        """Attach optional hybrid recurrent state and construct GraphLMSession."""
        from neurobrix.pytorch.core.runtime.graph.recurrent_state_torch import attach_torch_recurrent_state
        recurrent_state = attach_torch_recurrent_state(executor, dag, kv_session, kv_wrapper)
        phase_mark("flow.session.kv_ready", None, phase_mem_note)
        return GraphLMSession(
            executor=executor, kv_wrapper=kv_wrapper, hidden_dim=hidden_dim,
            graph_inputs=graph_inputs, uses_embeds=uses_embeds,
            uses_absolute_position=uses_absolute_position,
            position_ids_rank=position_ids_rank, visual_stub_specs=visual_stub_specs,
            recurrent_state=recurrent_state,
            chunked_prefill_tokens=int(getattr(self.ctx, "chunked_prefill_tokens", 0) or 0),
        )

    def _create_strategy(self, gen_info: Dict, session: GraphLMSession) -> GenerationStrategy:
        """Create TextStrategy or ImageStrategy based on generation type."""
        gen_type = gen_info.get("type")
        defaults = self.ctx.pkg.defaults

        if gen_type == "autoregressive_text":
            # DATA-DRIVEN: the head component name comes from the topology's
            # generation info (wrapper-nested models name it e.g.
            # "thinker.lm_head" - Qwen3-Omni understanding branch); default
            # "lm_head" for the classic LLM layout. R30: the triton mirror
            # (triton/flow/autoregressive.py _create_strategy) already reads
            # head_component - this was the asymmetric side.
            head_name = gen_info.get("head_component", "lm_head")
            if head_name not in self.ctx.pkg.topology.get("components", {}):
                raise RuntimeError(
                    f"ZERO FALLBACK: head component '{head_name}' not found "
                    f"for text generation.")

            self._ensure_weights_loaded(head_name)
            lm_head_executor = self.ctx.executors.get(head_name)
            if lm_head_executor is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: head executor '{head_name}' not created.")

            # Propagate persistent mode - lm_head must survive cleanup between requests
            if self.ctx.persistent_mode and hasattr(lm_head_executor, '_persistent'):
                lm_head_executor._persistent = True

            # lm_head is a trivial Linear (4 ops). Disable AMP - logits are
            # scores, not activations. fp32 upcast would allocate vocab_size×hidden
            # (800MB+) for no quality benefit and cause OOM on memory-tight GPUs.
            # Prism prices the head by this line (FlowBindings.head_runs_without_amp): change both or neither.
            if hasattr(lm_head_executor, '_dtype_engine'):
                lm_head_executor._dtype_engine.amp_enabled = False

            return TextStrategy(lm_head_executor, session)

        elif gen_type == "autoregressive_image":
            # Get component executors
            head_name = gen_info.get("head_component", "gen_head")
            embed_name = gen_info.get("embed_component", "gen_embed")
            aligner_name = gen_info.get("aligner_component", "gen_aligner")

            for comp_name in [head_name, embed_name, aligner_name]:
                if comp_name in self.ctx.executors:
                    self._ensure_weights_loaded(comp_name)

            head_executor = self.ctx.executors.get(head_name)
            embed_executor = self.ctx.executors.get(embed_name)
            aligner_executor = self.ctx.executors.get(aligner_name)

            if not all((head_executor, embed_executor, aligner_executor)):
                missing = [n for n, e in [(head_name, head_executor), (embed_name, embed_executor), (aligner_name, aligner_executor)] if e is None]
                raise RuntimeError(f"ZERO FALLBACK: Missing VQ executors: {missing}")

            # CFG weight - MUST come from defaults (set by the build toolchain from model_registry.yml)
            cli_cfg = self.ctx.variable_resolver.get("global.guidance_scale", default=None)
            if cli_cfg is not None:
                cfg_weight = float(cli_cfg)
            else:
                cfg_weight = defaults.get("guidance_scale")
                if cfg_weight is None:
                    raise RuntimeError(
                        "ZERO FALLBACK: guidance_scale missing from defaults for autoregressive_image.\n"
                        "Add to the build toolchain's model_registry.yml: generation.guidance_scale"
                    )
                cfg_weight = float(cfg_weight)
            # VQ token offset
            lm_vocab_size = defaults.get("lm_vocab_size")
            codebook_size = defaults.get("codebook_size")
            if lm_vocab_size is None or codebook_size is None:
                raise RuntimeError(
                    "ZERO FALLBACK: lm_vocab_size or codebook_size not in defaults."
                )
            vq_token_offset = lm_vocab_size - codebook_size

            return ImageStrategy(
                head_executor=head_executor,
                embed_executor=embed_executor,
                aligner_executor=aligner_executor,
                decoder_executor=self.ctx.executors.get(gen_info.get("decoder_component", "gen_vision_model")),
                output_extractor=self._output_extractor,
                ensure_weights_fn=self._ensure_weights_loaded,
                cfg_weight=cfg_weight,
                vq_token_offset=vq_token_offset,
                defaults=defaults,
            )

        raise RuntimeError(f"ZERO FALLBACK: Unknown generation type '{gen_type}'.")

    def _tokenize(self, gen_info: Dict, device: str) -> torch.Tensor:
        """Tokenize prompt with optional CFG batching."""
        from neurobrix.pytorch.core.module.text.processor import TextProcessor

        # Priority 0: Pre-tokenized input (from serving chat path).
        # Token IDs already include chat template + special tokens - no re-tokenization.
        pre_tokenized = self.ctx.variable_resolver.get("global.input_token_ids", default=None)
        if pre_tokenized is not None:
            if isinstance(pre_tokenized, list):
                input_ids = torch.tensor([pre_tokenized], dtype=torch.long, device=device)
            else:
                input_ids = pre_tokenized.to(device)
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            if input_ids.numel() == 0:
                raise RuntimeError(
                    "ZERO FALLBACK: 'global.input_token_ids' is empty - "
                    "a zero-length prefill is never valid.")
            return input_ids

        prompt = self.ctx.variable_resolver.get("global.prompt")
        if prompt is None:
            raise RuntimeError("ZERO FALLBACK: autoregressive_generation requires 'global.prompt' or 'global.input_token_ids'.")
        _defs = self.ctx.pkg.defaults
        if _defs.get("tts_prompt_template") or _defs.get("voices"):
            from neurobrix.core.flow.audio_utils import apply_tts_template, request_voice_from_resolved
            prompt = apply_tts_template(
                prompt, _defs.get("tts_prompt_template"),
                voice=request_voice_from_resolved(self.ctx.variable_resolver.resolved),
                defaults=_defs,
            )

        if "tokenizer" not in self.ctx.modules:
            raise RuntimeError("ZERO FALLBACK: autoregressive_generation requires 'tokenizer' module.")

        tp = TextProcessor(
            tokenizer=self.ctx.modules["tokenizer"],
            defaults=self.ctx.pkg.defaults,
            topology=self.ctx.pkg.topology,
            variable_resolver=self.ctx.variable_resolver,
        )

        gen_type = gen_info.get("type")
        defaults = self.ctx.pkg.defaults

        # CFG check (image only)
        use_cfg = False
        if gen_type == "autoregressive_image":
            cli_cfg = self.ctx.variable_resolver.get("global.guidance_scale", default=None)
            if cli_cfg is not None:
                cfg_weight = float(cli_cfg)
            else:
                cfg_weight = defaults.get("guidance_scale")
                if cfg_weight is None:
                    raise RuntimeError(
                        "ZERO FALLBACK: guidance_scale missing from defaults.json for image model. "
                        "Add it to the build toolchain's model_registry.yml and rebuild."
                    )
                cfg_weight = float(cfg_weight)
            use_cfg = cfg_weight > 1.0

        input_ids_cond = tp.tokenize(prompt, device, is_unconditional=False)

        if use_cfg:
            input_ids_uncond = tp.tokenize(prompt, device, is_unconditional=True)
            input_ids = torch.cat([input_ids_cond, input_ids_uncond], dim=0)
        else:
            input_ids = input_ids_cond

        return input_ids

    def _unload_non_lm_weights(self, gen_info: Dict) -> None:
        """Unload component weights after generation."""
        comp_names = [
            gen_info.get("head_component", "gen_head"),
            gen_info.get("embed_component", "gen_embed"),
            gen_info.get("aligner_component", "gen_aligner"),
            gen_info.get("decoder_component", "gen_vision_model"),
        ]
        for comp_name in comp_names:
            if comp_name in self.ctx.executors:
                self._unload_component_weights(comp_name)

        release_flow_memory(self.ctx.primary_device)
