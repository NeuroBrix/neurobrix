"""Triton Flow Handler - zero torch autoregressive generation.

Ported from core/flow/autoregressive.py. Complete separation:
native mode uses torch tensors, triton mode uses Tensor throughout.

No torch imports in this file.
"""

import os
import numpy as np
from pathlib import Path
from typing import Optional, Any, Callable, Dict, List, Tuple

import nbxtensor
from nbxtensor import DType, Tensor
from nbxtensor.dtype import parse_dtype
from nbxtensor.memory import parse_device_idx, transfer_tensor

from neurobrix.core.runtime.steps import drain
from neurobrix.triton.generator import TritonGenerator
from neurobrix.triton.session import TritonLMSession
from neurobrix.core.state.kv_session import session_turn_steps   # a serving session's turn (pure Python)

# The rule and its history live in core.runtime_values.
from neurobrix.core.runtime_values import max_tokens_of
from neurobrix.core.cfg_steps import cfg_formula_of   # contract 2.2: a guidance combination is the component's fact
# the LM facts and the session's LM: one reader for the plan and both engines' sessions (core/runtime/lm_facts.py)
from neurobrix.core.runtime.lm_facts import lm_config_of as session_lm_config, session_lm_name
# the guidance scale and decision: one cascade for both engines and Prism (core/guidance_cascade.py)
from neurobrix.core.guidance_cascade import guidance_cascade
from neurobrix.core.flow.autoregressive import claim_the_executor, image_ar_component
from neurobrix.core.flow.decoder_cache import session_dag   # both branches read the session's DAG alike
# the prompt as the flow tokenizes it: one rule for the flow, the plan and the derived census (pure Python)
from neurobrix.core.runtime.prompt_length import (
    _flatten_tokenizer_output, declared_chat_mode, prompt_token_ids, sft_generation_ids,
)
from neurobrix.core.runtime.graph.recurrent_state import reusable_prefix
import logging
from neurobrix.triton.flow import ngram_speculative as _ngram   # `--speculative ngram`: the verify loop
from nbxtensor import device as _nbx_device, memory as _nbx_memory
from neurobrix.triton import census as _triton_census   # the shadow's pace and extent walk (the Triton branch's census)
_log = logging.getLogger(__name__)


def _build_generator_config(defaults: Dict, resolver: Any, eos_token_id: Any) -> Dict[str, Any]:
    """Build generator config from defaults.json - pure Python. `eos_token_id`: the tokenizer's contract fact (2.3)."""
    # The request's token budget first, the container's only when the request carries none (core.runtime_values).
    config = {
        "max_tokens": max_tokens_of(getattr(resolver, 'resolved', {}), defaults),
        "eos_token_id": eos_token_id,
        "_class_name": "TritonGenerator",
    }
    # The sampling, resolved the one way every decode of both branches resolves it (request > container > family) -
    # the repetition penalty included, which this table used to leave at the container's whatever the request said.
    from neurobrix.core.module.sampling_contract import resolve_sampling
    config.update(resolve_sampling(resolver, defaults, "autoregressive_text (triton)"))
    return config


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
    import os as _os
    d = _nbx_device.current()
    live = _nbx_memory.bytes_in_use(d) / 2**20
    pooled = _nbx_memory.pool_cached_bytes(d) / 2**20
    free = _nbx_memory.device_free_bytes() / 2**20
    note = f"live={live:.0f}MB pool={pooled:.0f}MB free={free:.0f}MB"
    if _os.environ.get("NBX_PHASE_BLOCKS") == "1":
        # The blocks BEHIND the number. A single `live=` reading says a plan and an
        # execution disagree; it never says which allocation is the difference. The
        # sizes do: a weight is recognisable by its byte count.
        blocks = _nbx_memory.blocks_in_use(d)
        from collections import Counter as _C
        hist = _C(blocks.values())
        top = "; ".join(f"{n}x{sz / 2**20:.2f}MB={n * sz / 2**20:.0f}MB"
                        for sz, n in sorted(hist.items(), key=lambda kv: -kv[0] * kv[1])[:6])
        note += f" | {len(blocks)} live blocks: {top}"
    return note


def image_token_count(defaults: Dict) -> int:
    """The VQ image's token count - the image-AR generator's fixed length: (image / patch)^2."""
    num_patches = defaults["image_size"] // defaults["patch_size"]
    return num_patches * num_patches


def session_kv_params(kv_plan, window: int, decode_budget: int) -> Dict[str, Any]:
    """The session KV cache's parameters: the Prism plan's cache. The derived census keys the decode
    from the same. A plan without a cache for a decoding flow is refused by name: Prism prices
    every cache a flow opens (`core.runtime.lm_facts`), so a missing one is a plan that did not
    see this flow - the constant-sized cache that stood here (22 layers, 32 heads, float16) ran
    VibeVoice's decoder unplanned (2026-09-29)."""
    if kv_plan is None:
        raise RuntimeError(
            "ZERO FALLBACK: the plan carries no KV cache for this decode session. Prism plans the "
            "cache of every flow that decodes (core/runtime/lm_facts.decode_lm_component); a plan "
            "without one did not see this flow - re-plan, never size the cache from constants.")
    from neurobrix.core.state.price import effective_kv_window
    return dict(
        num_layers=kv_plan.num_layers,
        num_kv_heads=kv_plan.num_kv_heads,
        k_head_dim=kv_plan.k_head_dim,
        v_head_dim=kv_plan.v_head_dim,
        max_cache_len=kv_plan.max_cache_len,
        dtype=parse_dtype(kv_plan.dtype),
        window_ceiling=effective_kv_window(window, getattr(kv_plan, "max_context", None)),
        decode_budget=decode_budget,
        # Serve plans carry a small initial size (the compiled
        # cache honours it; the triton cache now does too -
        # the serve prefill lever, 2026-09-03).
        initial_cache_len=int(getattr(kv_plan, "initial_cache_len", 0) or 0),
    )


def paged_kv_cache(kv_params: Dict[str, Any], kv_plan, hardware=None):
    """The session's KV cache: the state engine's paged cache (step 2, nbxtensor.memory.paged_kv) over the plan's cache,
    its page size and release rule derived by core/state/price.paged_cache_params from the executing card's vendor
    file (the derivation the compiled engine takes too); a reallocation of its pools retires the replay plans
    recorded against the old addresses (`triton/replay`)."""
    from neurobrix.core.config.loader import get_vendor_config
    from neurobrix.core.state.price import paged_cache_params
    from nbxtensor.dtype.itemsize import itemsize
    from nbxtensor.device import device_files
    from nbxtensor import tuning as _tuning
    if hardware is not None:
        vendor_memory = get_vendor_config(*hardware).get("memory")
    else:
        prof = device_files().in_force() or {}
        vendor_memory = prof.get("memory") or {}
        if ("state_page_granule_bytes" not in vendor_memory or "async_release" not in vendor_memory) and prof.get("_vendor") and prof.get("_profile"):
            vendor_memory = get_vendor_config(prof["_vendor"], prof["_profile"]).get("memory")
    PAGED_DECODE_TILE_CANDIDATES = _tuning.tiling_sizes().PAGED_DECODE_TILE_CANDIDATES
    from nbxtensor.memory import PagedKVCache
    tokens, async_release = paged_cache_params(
        kv_params["num_kv_heads"], kv_params["k_head_dim"], kv_params["v_head_dim"], kv_params["dtype"].name,
        vendor_memory, int(getattr(kv_plan, "memory_bytes", 0) or 0),
        PAGED_DECODE_TILE_CANDIDATES, itemsize)
    cache = PagedKVCache(page_tokens=tokens, async_release=async_release, **kv_params)
    cache.on_reallocate = retire_replay_plans
    return cache


def retire_replay_plans(uid: int, generation: int) -> None:
    """A paged cache's pools were reallocated: every replay plan recorded against its previous generation retires."""
    from neurobrix.triton import replay as _replay
    from neurobrix.triton.flow.private_cache import retire_predicate
    _replay.drop_plans_by_contribution(retire_predicate(uid, generation))


from contextlib import contextmanager, nullcontext


@contextmanager
def _reset_triton_recurrent_on_error(session):
    """Reset Triton hybrid recurrent state if prefill or decode aborts mid-request."""
    try:
        yield
    except BaseException:
        if session.recurrent_state is not None:
            session.recurrent_state.reset()
        raise


def _dump_first_logits(logits, path: str) -> None:
    """`NBX_DUMP_LOGITS`: the first token's logits (top 10, argmax, the whole row) as one JSON record - the identity proof
    of a prefill class compares them bit for bit. Both decode loops (one-token and speculative) write it."""
    import json as _json_dl
    # logits shape may be (B, V) or (B, S, V); flatten to (V,)
    arr = logits
    if hasattr(arr, '_shape'):
        flat = arr
        while flat.ndim > 1:
            flat = flat[0]
        vals = flat.to(DType.float32).numpy().reshape(-1).tolist()
    else:
        # Triton logits are always Tensor (the branch above). A
        # non-NBX tensor here would mean a wiring bug, not a torch
        # path - skip the diagnostic rather than import torch (R33).
        vals = []
    # top-10
    idx_sorted = sorted(range(len(vals)), key=lambda i: -vals[i])[:10]
    top10 = [(i, vals[i]) for i in idx_sorted]
    with open(path, 'w', encoding="utf-8") as _f:
        # the whole first-token logits too: the identity proof of a prefill class (a row count
        # keyed by its bucket vs exactly) compares them bit for bit (2026-10-19)
        _json_dl.dump({"engine": "triton", "vocab_size": len(vals),
                       "top10": top10,
                       "argmax": idx_sorted[0],
                       "logits": vals}, _f)
    _log.debug(f"[NBX_DUMP_LOGITS] triton dumped top10 to {path}")


def _first_logits_sink(path):
    """The callback that writes the first logits to `path` (`NBX_DUMP_LOGITS`), or None when no dump is asked."""
    return (lambda logits: _dump_first_logits(logits, path)) if path else None


def _start_speculation(ctx, session, strategy, generator, prompt_ids, hidden, batch_size, dump_path):
    """`--speculative ngram`: the verify loop's steps when it was asked for, handing it the first-logits dump; else None."""
    return _ngram.steps_if_asked(ctx, session, strategy, generator, TritonTextStrategy, prompt_ids, hidden, batch_size,
                               _first_logits_sink(dump_path))


class TritonAutoregressiveHandler:
    """Zero-torch autoregressive generation handler.

    Coordinates: tokenize → prefill → decode loop → output.
    All tensors are Tensor. Sampling uses Triton kernels.
    """

    def __init__(self, ctx, execute_component_fn: Callable,
                 ensure_weights_fn: Callable, unload_weights_fn: Callable,
                 input_resolver=None, input_synthesizer=None,
                 output_extractor=None):
        self.ctx = ctx
        self._execute_component = execute_component_fn
        self._ensure_weights_loaded = ensure_weights_fn
        self._unload_component_weights = unload_weights_fn
        self._input_resolver = input_resolver
        self._input_synthesizer = input_synthesizer
        self._output_extractor = output_extractor
        self._active_session = None
        self._private_kv = None          # the KV cache this request owns beside another request (private_cache.py)
        self._primary_kv_cache = None    # primary cache ref used only to place a concurrent private cache

    def execute(self) -> Dict[str, Any]:
        """Execute autoregressive generation - zero torch hot path: `execute_steps` run to its end."""
        return drain(self.execute_steps())

    def unit_context(self):
        """The thread state each unit of `execute_steps` must run in (core/serving `Phase.around`): none on this branch."""
        return nullcontext()

    @session_turn_steps
    def execute_steps(self, kv_session):
        """`execute` as a generator, one yield per prefill chunk and per token step; it returns the flow's outputs. A
        serving session's request (`ctx.kv_session`, core/state/kv_session.py) that fails, or is closed early, leaves
        the session holding nothing: the cache's contents are no longer known to be its."""
        gen_info = self.ctx.pkg.topology.get("flow", {}).get("generation", {})
        if not gen_info:
            raise RuntimeError("autoregressive_generation requires flow.generation info.")
        if kv_session is not None and gen_info.get("type") != "autoregressive_text":
            raise RuntimeError(f"ZERO FALLBACK: a serving session keeps the KV cache of a text decode; this flow "
                               f"generates '{gen_info.get('type')}'")

        # Arm the run-scoped RNG stream for the Triton random wrappers
        # (Gumbel-max multinomial sampling draws one seed per step). Same
        # data-driven cascade as the other triton flows (CLI global.seed
        # override, else defaults.seed) - R30 mirror of the compiled
        # engine's torch.manual_seed / sampling_generator. Without this the
        # sampler fell back to the unseeded random.randint stream and
        # --seed had NO effect on triton AR sampling (text or image):
        # triton vs triton_sequential produced different tokens at the
        # same seed. Seedless runs keep the unseeded fallback.
        # The run's random stream is armed by RuntimeExecutor.execute() for every flow.

        # Serve TTFT reconciliation instrument (NBX_PHASE_TRACE=1): one
        # stamp per phase boundary; the prefill stamp waits for the GPU.
        # R30 mirror of core/flow/autoregressive.py.
        from neurobrix.core.runtime.phase_trace import mark as _phase_mark
        from nbxtensor.memory import parse_device_idxs as _pdi

        def _dev_sync():  # every device of the (possibly compound) primary device
            prev = _nbx_device.current()
            for _i in _pdi(self.ctx.primary_device):
                _nbx_device.select(_i)
                _nbx_device.synchronize()
            _nbx_device.select(prev)

        _mem_note = _phase_mem_note      # module-level: the session stamps use it too

        self._private_kv = None
        self._primary_kv_cache = None
        session = self._create_session(gen_info)
        self._active_session = session
        _phase_mark("flow.session.created", _dev_sync, _mem_note)
        strategy = self._create_strategy(gen_info, session)
        generator = strategy.create_generator(
            self.ctx.pkg.defaults, self.ctx.variable_resolver, self.ctx.modules.get("tokenizer"))
        generator.constraint = self.ctx.constraint          # the request's decode constraint, or None
        claim_the_executor(self.ctx, session, generator)

        device_idx = parse_device_idx(self.ctx.primary_device)
        generator.set_generation_params(device_idx=device_idx)

        input_ids = self._tokenize(gen_info, device_idx)
        batch_size = input_ids.shape[0]
        _phase_mark("flow.tokenized", None, _mem_note)

        prompt_ids = [int(t) for t in self._read_ids_to_list(input_ids)]
        generator.set_prompt_ids(prompt_ids)
        self._refuse_oversized_reservation(len(prompt_ids))

        # Prefill: a serving session's cache already holds the positions its ids match (core/state/kv_session.py);
        # only the rest is prefilled, in the plan's chunks when it plans one (KVCachePlan.prefill_chunk)
        kv_plan = getattr(self.ctx.plan, "kv_cache_plan", None)
        # the plan's chunk is a SESSION's (its turns' bytes must not depend on where a turn ended); a one-shot request
        # prefills in one pass
        chunk = getattr(kv_plan, "prefill_chunk", None) if kv_session is not None else None
        start = self._restore_prefix(kv_session, session, prompt_ids, batch_size, gen_info.get("type"), gen_info)
        with _reset_triton_recurrent_on_error(session):
            # the host ids always: a prompt past a served card's pages takes the chunked path too (TritonLMSession.prefill)
            hidden = yield from session.prefill_steps(input_ids, batch_size, start=start, chunk=chunk, ids=prompt_ids)
            _phase_mark("flow.prefill.done", _dev_sync, _mem_note)
            self._park_prefix_after_prefill(kv_session, session, prompt_ids, batch_size, gen_info.get("type"))

            # Teacher-forced scoring mode (quant-ppl-scoring, tier row
            # clause 2): --set global.score_mode=1 turns the request into
            # ONE prefill + head over ALL positions + per-token NLL vs the
            # shifted prompt ids - no decode loop, no sampling. The output
            # text is a JSON record the ppl harness aggregates. R30 mirror:
            # core/flow/autoregressive.py.
            if self.ctx.variable_resolver.resolved.get("global.score_mode"):
                if kv_session is not None:
                    raise RuntimeError("ZERO FALLBACK: a scoring request (global.score_mode) is not a session turn")
                self._execute_score(strategy, hidden, input_ids)
                session.cleanup()
                return {"status": "success",
                        "global.transcription": self.ctx.variable_resolver.resolved["global.transcription"],
                        "output_tokens": []}

            # Decode loop (core/runtime/steps: the token-by-token generator, run whole by a request that owns the device)
            steps = self._decode_steps(session, strategy, generator, hidden, batch_size, prompt_ids)
            del hidden                 # the prefill's rows are the generator's alone: its first decode step frees them
            yield from steps

        self._primary_kv_cache = None
        self._private_kv = None
        return self._finalize_execute(gen_info, session, strategy, generator, input_ids, prompt_ids, kv_session, start)

    def _finalize_execute(self, gen_info, session, strategy, generator, input_ids, prompt_ids, kv_session, start):
        """The request's end: free the language model's memory for a post-loop component, hand the tokens to the strategy,
        run the codec stage, release what a non-persistent run holds, and record the turn in the serving session."""
        # Free LM + KV cache VRAM before the VQ decoder runs.  Janus's
        # language_model alone is ~13 GB bf16; adding the 249-op conv
        # decoder on top OOMs a 32 GB V100 unless the LM's arena is
        # released first. Text generation keeps the LM loaded (there is
        # no post-loop component), so this cleanup only triggers when
        # the strategy actually owns one.
        is_image = isinstance(strategy, TritonImageStrategy)
        if is_image:
            gen_info = self.ctx.pkg.topology.get("flow", {}).get(
                "generation", {})
            lm_name = gen_info.get("lm_component", "language_model")
            session.cleanup()
            self._unload_component_weights(lm_name)

        # Output
        generated_tokens = generator.get_generated_tokens()
        strategy.process_output(generated_tokens, self.ctx)

        # Zero Outsider (ZO-0): SNAC codec built into the .nbx → run it as a
        # stage with Tensor codes (R30 mirror of the compiled path; no `snac`).
        self._run_snac_codec_decoder(generated_tokens, generator.max_tokens)

        if not is_image:
            if not self.ctx.persistent_mode:
                # A non-persistent executor (a run, a cold-serving plan) releases its language model at the request's
                # end through the strategy's own unload (`_unload_component_weights`: the strategy's install - a lazy
                # plan's zero3 pins and ratchet - uninstalled first, then the weights and their sequence): the
                # session's bare `cleanup()` released the weight dict and left the strategy holding the old load, so
                # every later request pinned a second copy (deepseek-moe-16b-chat, `run --turns`: 30 -> 60 GB of
                # pinned host, killed in turn 3; DeepSeek-Coder-V2-Lite on 32 GB: a device OOM in turn 2, 2026-11-08)
                self._unload_component_weights(session_lm_name(gen_info, self.ctx.executors))
            _kv_cache = getattr(getattr(session, "kv_wrapper", None), "cache", None)
            from neurobrix.core.state.kv_tier import stateless_text_prefix_allowed as _allow_prefix
            if _allow_prefix(gen_info.get("type"), int(input_ids.shape[0])) and kv_session is None and self.ctx.kv_tier is not None and _kv_cache is not None and _kv_cache.paged:
                from nbxtensor.memory import held_ids
                self.ctx.kv_tier.park(held_ids(prompt_ids, generated_tokens, session.get_cache_len()), _kv_cache)
            session.cleanup(keep_cache=kv_session is not None)
        if kv_session is not None:
            from nbxtensor.memory import held_ids
            kv_session.record(held_ids(prompt_ids, generated_tokens, session.get_cache_len()), start,
                              len(prompt_ids), session.prefilled_rows, session.padded_rows)
        out = self._resolved_with_the_prefilled_ids(input_ids)
        if start:
            out["global.cached_tokens"] = int(start)
        return out

    def _decode_steps(self, session, strategy, generator, hidden, batch_size: int, prompt_ids):
        """The token-by-token decode of a prefilled request, as a generator that yields after each token's step (the
        step index) and ends when the generator is done (core/runtime/steps.drain runs it whole)."""
        _dump_path = os.environ.get("NBX_DUMP_LOGITS")
        speculation = _start_speculation(self.ctx, session, strategy, generator, prompt_ids, hidden, batch_size, _dump_path)
        if speculation is not None:
            yield from speculation       # `--speculative ngram`: the verify loop is the decode, a yield per iteration
            return
        for step_idx in generator:
            logits = strategy.get_logits(hidden, step_idx)
            if _dump_path and step_idx == 0:
                _dump_first_logits(logits, _dump_path)
            # `flow.first_token` is stamped inside the step, at the per-token
            # emit site every decoding flow shares (decode_progress.emit).
            next_token, is_done = generator.step(logits, step_idx)
            # A census shadow walks the decode by bucket classes of the cache length, not by
            # tokens (triton/census.py::pace, 0 on a live run): the positions up to the
            # current bucket's top would produce this step's keys, so the cache's counters
            # move past them at once and the sampled token stands for them.
            _kvw = getattr(session, "kv_wrapper", None)
            if _kvw is not None and not is_done:
                _skip = _triton_census.pace(int(_kvw.get_cache_len()) + 1)
                _gen_n = len(getattr(getattr(generator, "_state", None), "generated_tokens", None) or [])
                _skip = min(_skip, max(0, int(getattr(generator, "max_tokens", _gen_n + _skip)) - _gen_n))
                if _skip:
                    _kvw.skip_positions(_skip)
                    _gen = getattr(getattr(generator, "_state", None), "generated_tokens", None)
                    if _gen:
                        _gen.extend([_gen[-1]] * _skip)

            # Per-step token diagnostic (mirrors the compiled flow's NBX_DEBUG_DECODE)
            # for triton-seq-vs-sequential decode parity: the first id, read through the library.
            if os.environ.get("NBX_DEBUG_DECODE") == "1" and step_idx < 15:
                _log.debug(f"  [DBG-TRITON] step={step_idx} token={int(next_token.numpy().reshape(-1)[0])}")

            if is_done:
                break

            token_embed = strategy.embed_token(next_token, step_idx)
            decode_ids, decode_embeds = strategy.prepare_decode_input(
                next_token, token_embed, batch_size)
            hidden = session.decode_step(decode_ids, inputs_embeds=decode_embeds)
            yield step_idx

    def _resolved_with_the_prefilled_ids(self, input_ids: Tensor) -> Dict[str, Any]:
        """The flow's outputs (`resolve_all`), the contract's `global.input_ids` / `global.attention_mask` stated first as
        the ids this flow prefilled and their all-ones mask. Left unresolved, `resolve_all` called the tokenizer module
        on the container's default prompt padded to the tokenizer's max length: granite's vendor value (2**63 - 1)
        raised a MemoryError after the answer."""
        resolved = self.ctx.variable_resolver.resolved
        resolved["global.input_ids"] = input_ids
        resolved["global.attention_mask"] = Tensor.from_numpy(np.ones(tuple(input_ids.shape), dtype=np.int64))
        return self.ctx.variable_resolver.resolve_all()

    def _run_snac_codec_decoder(self, generated_tokens, max_tokens: int) -> None:
        """ZO-0 (triton): decode orpheus SNAC tokens through the BUILT
        codec.decoder, Tensor end-to-end. Redistributes the 7-tokens/frame
        stream into the 3 SNAC codebooks (pure python) and runs the codec as a
        stage via _execute_component. No `snac` import."""
        defaults = self.ctx.pkg.defaults
        if defaults.get("audio_output_type") != "snac_tokens":
            return
        if "codec.decoder" not in self.ctx.executors:
            return
        from neurobrix.core.flow.audio_utils import redistribute_snac_codes, audio_token_span
        from neurobrix.kernels import census as _census
        start, vocab = audio_token_span(defaults, self.ctx.pkg.topology, self.ctx.executors,
                                       self.ctx.pkg.manifest.get("model_name") or "")
        rv = self.ctx.variable_resolver.resolved

        def _decode(gen_ids) -> bool:
            codes = redistribute_snac_codes(list(gen_ids), start, vocab)
            if codes is None:
                return False
            for key, vals in (("c0", codes[0]), ("c1", codes[1]), ("c2", codes[2])):
                t = Tensor.from_numpy(np.array([vals], dtype=np.int64))
                rv[f"codec.decoder.{key}"] = t
                rv[key] = t
            # triton loads component weights on demand - load codec.decoder before
            # running it (else the in-graph codebook embedding weight is None).
            self._ensure_weights_loaded("codec.decoder")
            self._execute_component("codec.decoder", "forward", None)
            return True

        if _census.walks_extents():
            # The codec's extent is the number of generated tokens inside the audio range - a
            # value filter a shadow cannot pass (its draws fall below audio_token_start, no
            # frame survives, and the codec never ran: orpheus's 22 misses, 2026-09-28). The
            # census meets every key class of that extent up to the request's token bound.
            _triton_census.walk_extent(1, max_tokens, lambda n: _decode([start] * n),
                                       name="codec.decoder audio tokens")
        elif not _decode(generated_tokens):
            return
        wav = rv.get("codec.decoder.output_0")
        if wav is not None:
            rv["global.output_audio"] = wav

    # ─── SETUP ────────────────────────────────────────────────────────

    def _tokenize(self, gen_info: Dict, device_idx: int) -> Tensor:
        """Tokenize prompt → Tensor of token IDs.

        Priority cascade mirrors native TextProcessor.tokenize:
          1. SFT format (Janus-style image AR)   - defaults.sft_format set
          2. HuggingFace chat_template            - LLM chat path
          3. Basic encode                         - fallback

        Image-AR models (gen_type == "autoregressive_image") NEVER go
        through chat_template even when the tokenizer exposes
        apply_chat_template - Janus's underlying DeepSeek tokenizer has the
        method but no template configured. Detection is data-driven via
        topology gen_type, independent of which family the model is
        packaged under (legacy "image" or current "multimodal").
        """
        # Priority 0: Pre-tokenized input (from the serving chat/complete
        # path). Token IDs already include chat template + special tokens -
        # no re-tokenization, no tokenizer module needed. Exact mirror of
        # core/flow/autoregressive.py _tokenize Priority 0 (R30).
        _NO_PRETOKENIZED = object()
        pre_tokenized = self.ctx.variable_resolver.resolved.get(
            "global.input_token_ids", _NO_PRETOKENIZED)
        if pre_tokenized is not _NO_PRETOKENIZED:
            token_ids = _flatten_tokenizer_output(pre_tokenized)
            if not token_ids:
                raise RuntimeError(
                    "ZERO FALLBACK: 'global.input_token_ids' is empty - "
                    "a zero-length prefill is never valid.")
            ids_np = np.array([token_ids], dtype=np.int64)
            _nbx_device.select(device_idx)
            return Tensor.from_numpy(ids_np)

        if "tokenizer" not in self.ctx.modules:
            raise RuntimeError("autoregressive_generation requires 'tokenizer' module.")
        tokenizer = self.ctx.modules["tokenizer"]
        prompt = self.ctx.variable_resolver.resolved.get("global.prompt")
        if prompt is None:
            raise RuntimeError(
                "ZERO FALLBACK: autoregressive_generation requires "
                "'global.prompt' or 'global.input_token_ids'.")
        defaults = self.ctx.pkg.defaults
        gen_type = gen_info.get("type")
        is_image_ar = (gen_type == "autoregressive_image")

        # Resolve chat_mode (CLI override > defaults > False) - mirrors the
        # compiled TextProcessor.tokenize. Models with chat_mode=False (e.g. the
        # orpheus / openaudio TTS LMs, whose prompt is the bare templated text)
        # MUST NOT go through apply_chat_template: that wraps the text in the
        # full HF chat template (system prompt + role markers), producing a
        # ~10x longer prompt (orpheus: 39 vs 4 tokens) and a completely
        # different prefill → garbage decode. Was the orpheus triton bug.
        chat_mode = declared_chat_mode(defaults, self.ctx.variable_resolver.resolved.get("global.chat_mode"))

        if defaults.get("tts_prompt_template") or defaults.get("voices"):
            from neurobrix.core.flow.audio_utils import apply_tts_template, request_voice_from_resolved
            prompt = apply_tts_template(
                prompt, defaults.get("tts_prompt_template"),
                voice=request_voice_from_resolved(self.ctx.variable_resolver.resolved),
                defaults=defaults,
            )
        enable_thinking = self.ctx.variable_resolver.resolved.get("global.enable_thinking")
        token_ids = prompt_token_ids(
            tokenizer, prompt, defaults, is_image_ar, chat_mode, enable_thinking=enable_thinking
        )
        token_ids = _flatten_tokenizer_output(token_ids)
        ids_np_cond = np.array([token_ids], dtype=np.int64)

        # CFG branch (image-AR only): tokenize unconditional variant and
        # concat → batch=2. Mirrors core/flow/autoregressive.py _tokenize:
        # graphs for Janus's gen_head/gen_embed/gen_aligner were built at
        # batch=2 and the LM's RoPE bmm was built at batch=2 as well, so
        # prefill MUST run at batch=2 for shapes to bind correctly.
        use_cfg = False
        if is_image_ar:
            _, use_cfg = guidance_cascade(self.ctx.pkg.topology, defaults, self.ctx.variable_resolver.resolved,
                                          self.ctx.pkg.cache_path)

        if use_cfg:
            token_ids_un = sft_generation_ids(tokenizer, prompt, defaults, is_unconditional=True)
            token_ids_un = _flatten_tokenizer_output(token_ids_un)
            ids_np_uncond = np.array([token_ids_un], dtype=np.int64)
            if ids_np_uncond.shape[1] != ids_np_cond.shape[1]:
                raise RuntimeError(
                    f"CFG cond/uncond token length mismatch: "
                    f"{ids_np_cond.shape[1]} vs {ids_np_uncond.shape[1]}")
            ids_np = np.concatenate([ids_np_cond, ids_np_uncond], axis=0)
        else:
            ids_np = ids_np_cond

        _nbx_device.select(device_idx)
        return Tensor.from_numpy(ids_np)

    def _execute_score(self, strategy, hidden, input_ids) -> None:
        """Teacher-forced scoring (quant-ppl-scoring): head over ALL
        prefill positions, per-token NLL against the shifted prompt
        ids, JSON record through the text output path (the ppl
        harness aggregates windows). fp64 log-sum-exp at the numpy
        evaluation boundary."""
        import json as _json
        logits = strategy.get_logits_all(hidden)
        la = logits.float().numpy()
        la = la[0].astype(np.float64)          # [T, V]
        ids = np.asarray(self._read_ids_to_list(input_ids),
                         dtype=np.int64)       # [T] (batch 1 contract)
        if la.shape[0] != len(ids):
            raise RuntimeError(
                f"ZERO FALLBACK: score-mode logits T={la.shape[0]} != "
                f"prompt tokens {len(ids)}.")
        targets = ids[1:]
        la = la[:-1]
        la -= la.max(axis=-1, keepdims=True)
        logz = np.log(np.exp(la).sum(axis=-1))
        nll = logz - la[np.arange(len(targets)), targets]
        record = {"score_mode": True, "tokens": int(len(targets)),
                  "nll_sum": float(nll.sum()),
                  "ppl_window": float(np.exp(nll.mean()))}
        rv = self.ctx.variable_resolver.resolved
        rv["global.transcription"] = _json.dumps(record)
        rv["global.output_tokens"] = []
        rv["output_tokens"] = []

    def _read_ids_to_list(self, input_ids: Tensor) -> List[int]:
        """Read token IDs from GPU to Python list (small transfer)."""
        return list(input_ids.numpy().reshape(-1))

    def _create_session(self, gen_info: Dict) -> TritonLMSession:
        """Create TritonLMSession with executor and KV cache."""
        # Resolve the LM component name against the live executor map, NOT
        # `pkg.components`. `pkg.components` is populated only from component
        # dirs that ship a `runtime.json` (loader.py:72-77) - a build-side
        # artefact that is partial/empty for orpheus-class TTS builds: the
        # 2-component build yields {} (no override, so lm_name stays "model"
        # by luck) while the 3-component SNAC build yields {"codec.decoder"}.
        # The old fallback then iterated that partial dict, skipped only
        # "lm_head", and picked "codec.decoder" as the LM → prefill ran the
        # SNAC codec graph (inputs c0/c1/c2), so its first aten::embedding
        # received input::input_ids=None. `self.ctx.executors` is keyed by
        # EVERY neural component (built from topology.components in
        # RuntimeExecutor._setup_executors), so membership + fallback against
        # it is robust regardless of which components carry a runtime.json.
        # Mirrors the native path (core/flow/autoregressive.py), which never
        # consults pkg.components for this. (R30: triton + triton_sequential.)
        lm_name = session_lm_name(gen_info, self.ctx.executors)

        device_idx = parse_device_idx(self.ctx.primary_device)

        # Load weights via lifecycle (same as native mode).
        # In triton mode, load_weights() routes to _load_weights_triton
        # which loads as Tensor directly. Same lifecycle, different format.
        from neurobrix.core.runtime.phase_trace import mark as _phase_mark

        # Get executor from context
        executor = self.ctx.executors.get(lm_name)
        if executor is None:
            raise RuntimeError(f"No executor for '{lm_name}'. "
                               f"Available: {list(self.ctx.executors.keys())}")

        # Get LM config for KV cache setup
        lm_config = session_lm_config(self.ctx.pkg.defaults, lm_name)

        # MoE config - propagate norm_topk_prob to the executor BEFORE the
        # TritonSequence compiles. Mirror of core/flow/autoregressive.py:667-676.
        # Without this, detect_and_fuse_moe (run during executor.__init__ /
        # load_graph_from_dict) used the default True and the fused op's attrs
        # were never patched, so DeepSeek (norm_topk_prob=False) silently ran
        # with True → expert contributions normalized incorrectly → gibberish
        # output. top_k / num_experts are extracted from the build by the
        # fusion pass itself, so only norm_topk_prob needs propagating.
        if lm_config:
            num_experts = lm_config.get("num_experts")
            if num_experts is not None and num_experts > 1:
                norm_topk = lm_config.get("norm_topk_prob")
                if norm_topk is None:
                    raise RuntimeError(
                        "ZERO FALLBACK: norm_topk_prob missing from lm_config "
                        "for MoE model.\n"
                        "Add to the model registry: moe.norm_topk_prob")
                executor.set_moe_config(norm_topk_prob=norm_topk)

        # The MoE is declared first: the load reads the graph that runs (a plan mapping the routed experts from
        # their files reads them off the FUSED graph - core/runtime/expert_files.expert_loader_keys).
        self._ensure_weights_loaded(lm_name)
        _phase_mark("flow.session.weights_ensured", None, _phase_mem_note)
        hidden_dim = lm_config.get("hidden_size")
        num_heads = lm_config.get("num_heads")
        if not hidden_dim or not num_heads:
            raise RuntimeError(
                f"ZERO FALLBACK: 'hidden_size' / 'num_heads' not found for '{lm_name}' "
                f"(R30: the compiled session refuses the same way).")

        # Graph inputs - from the executor's OWN parsed DAG (R30 mirror of
        # the compiled _session_dag rule): the 244 MB graph.json of a 30B
        # MoE parses in 4 s; re-read per request it was 8.3 s of the
        # 44.7 s serve TTFT at 8.3k context (2026-09-03 reconciliation).
        cache_path = Path(self.ctx.pkg.cache_path)
        graph_path = cache_path / "components" / lm_name / "graph.json"
        dag = session_dag(executor, graph_path, lm_name)

        graph_inputs = []
        for tid in dag.get("input_tensor_ids", []):
            name = tid.replace("input::", "")
            graph_inputs.append(name)

        uses_embeds = "inputs_embeds" in graph_inputs

        # position_ids rank from the graph input spec (M-RoPE backbones
        # declare [3, B, S]) - R30 mirror of the compiled _create_session;
        # the session lifts its 2-D positions to this rank.
        _pos_shape = (dag.get("tensors", {})
                      .get("input::position_ids", {})
                      .get("shape"))
        position_ids_rank = (len(_pos_shape)
                             if isinstance(_pos_shape, (list, tuple)) else 2)

        # DeepStack-lineage visual inputs - R30 mirror of the compiled
        # _create_session: declared build shapes so a pure-text request
        # feeds empty stubs (TritonLMSession._add_visual_stubs).
        visual_stub_specs = {
            tid[len("input::"):]: (spec or {}).get("shape")
            for tid, spec in dag.get("tensors", {}).items()
            if ((tid == "input::visual_pos_masks"
                 or tid.startswith("input::deepstack_visual_embeds."))
                and isinstance((spec or {}).get("shape"), (list, tuple)))
        }
        # All LLMs with position_ids input use absolute positions (RoPE, learnable).
        # Default True when graph has position_ids - the graph field is optional.
        uses_abs_pos = dag.get("uses_absolute_position",
                               "position_ids" in graph_inputs)

        # Detect SDPA ops in graph
        sdpa_types = {
            "aten::scaled_dot_product_attention",
            "aten::_scaled_dot_product_efficient_attention",
            "aten::_scaled_dot_product_flash_attention",
            "aten::_scaled_dot_product_cudnn_attention",
        }
        graph_ops = dag.get("ops", {})
        has_sdpa = any(op.get("op_type") in sdpa_types for op in graph_ops.values())

        # Create KV cache from Prism plan (data-driven, zero hardcode), in
        # BOTH Triton modes, as the PyTorch flow does in both of its modes
        # (core/flow/autoregressive.py). triton-sequential used to decode by
        # re-running the whole context every token while its PyTorch oracle
        # used the cache (R30). NBX_KV_RECOMPUTE=1 keeps the O(n) path as the
        # same-shape reference, the compiled flow's diagnostic, mirrored.
        kv_session = getattr(self.ctx, "kv_session", None)
        kv_interceptor = self._setup_kv_interceptor(
            executor, lm_config, num_heads, uses_abs_pos, has_sdpa, sdpa_types, kv_session
        )

        return self._finalize_session(
            executor, dag, kv_session, kv_interceptor,
            hidden_dim, graph_inputs, uses_embeds,
            uses_abs_pos, device_idx, position_ids_rank,
            visual_stub_specs, _phase_mark, _phase_mem_note,
        )

    def _setup_kv_interceptor(
        self, executor, lm_config, num_heads, uses_abs_pos, has_sdpa, sdpa_types, kv_session
    ):
        """Validate KV cache mode and wire PagedKVCache + SDPA/RoPE interceptors."""
        import os as _os_kv
        kv_quant_mode = getattr(self.ctx, "kv_quant", "none")
        use_paged_kv = (
            has_sdpa and self.ctx.mode in ("triton", "triton_sequential")
            and _os_kv.environ.get("NBX_KV_RECOMPUTE") != "1"
        )
        if not use_paged_kv and kv_quant_mode != "none":
            raise ValueError(
                f"ZERO FALLBACK: kv_quant={kv_quant_mode!r} requires an active paged KV cache "
                "(cannot run on recompute or no-SDPA path)"
            )
        if kv_session is not None and not use_paged_kv:
            raise RuntimeError("ZERO FALLBACK: a serving session keeps the KV cache between turns, and this decode "
                               "runs without one (no attention in the graph, or NBX_KV_RECOMPUTE=1)")
        if not use_paged_kv:
            return None
        kv_cache = self._get_or_create_kv_cache(executor, lm_config, kv_quant_mode, kv_session)
        from neurobrix.core.runtime.kv_mask_facts import layer_masks
        masks = layer_masks(lm_config, kv_cache.num_layers, "runtime/defaults.json 'lm_config'")
        return self._register_kv_interceptors(executor, kv_cache, num_heads, uses_abs_pos, sdpa_types, masks)

    def _restore_prefix(
        self, kv_session, session, prompt_ids, batch_size: int,
        gen_type: Optional[str] = "autoregressive_text",
        gen_info: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Restore any reusable prefix for a session or single-sequence stateless text request before prefill."""
        from neurobrix.core.state.kv_tier import stateless_text_prefix_allowed
        kv_cache = getattr(getattr(session, "kv_wrapper", None), "cache", None)
        if kv_session is not None:
            if self.ctx.kv_tier is not None and hasattr(kv_session.cache, "tier_resume"):
                self.ctx.kv_tier.prepare(kv_session, kv_session.cache, prompt_ids, session.recurrent_state)
            return reusable_prefix(kv_session.match(prompt_ids), session.recurrent_state)
        if stateless_text_prefix_allowed(gen_type, batch_size) and self.ctx.kv_tier is not None and kv_cache is not None and kv_cache.paged:
            if not self._place_private_cache_for_restore(kv_cache, session.executor, gen_info):
                return 0
            return self.ctx.kv_tier.restore_into(kv_cache, prompt_ids, session.recurrent_state)
        return 0

    def _park_prefix_after_prefill(
        self, kv_session, session, prompt_ids, batch_size: int,
        gen_type: Optional[str] = "autoregressive_text",
    ) -> None:
        """Park freshly prefilled pages of a single-sequence stateless text request so concurrent requests can reuse them."""
        from neurobrix.core.state.kv_tier import stateless_text_prefix_allowed
        kv_cache = getattr(getattr(session, "kv_wrapper", None), "cache", None)
        if stateless_text_prefix_allowed(gen_type, batch_size) and kv_session is None and self.ctx.kv_tier is not None and kv_cache is not None and kv_cache.paged:
            self.ctx.kv_tier.park(prompt_ids, kv_cache)

    def _place_private_cache_for_restore(
        self, kv_cache, executor, gen_info: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Allocate a fresh private paged KV cache's layer pools so `KVTier.restore_into` can restore a parked
        prefix into a concurrent request before its first prefill. Returns False (skipping restore cleanly) when a
        multi-device split has no complete primary layer map yet.

        `nbxtensor.memory.PagedKVCache` exposes no standalone public `allocate()` method, so each layer's pool is
        materialized through the public `prefill(li, zk, zv, real=1)` call on the primary cache's own pool device
        (backend-agnostic: CUDA, ROCm, or Metal), followed immediately by `PagedKVCache.clear()` which frees every
        table page and resets `length` and `spilled` to 0 while keeping `k_pools`/`v_pools` allocated in place."""
        from neurobrix.core.runtime.lm_facts import session_lm_name
        from neurobrix.core.state.kv_tier import is_split_lm_plan
        primary = self._primary_kv_cache
        self._primary_kv_cache = None
        if not any(p is None for p in kv_cache.k_pools):
            return True
        import nbxtensor as _nbx
        layer_k_dims: Optional[List[int]] = None
        layer_v_dims: Optional[List[int]] = None
        if primary is not None and len(primary.k_pools) == kv_cache.num_layers and all(kp is not None for kp in primary.k_pools):
            layer_devs = [kp.device for kp in primary.k_pools]
            layer_k_dims = [int(kp.shape[-1]) for kp in primary.k_pools]
            layer_v_dims = [int(vp.shape[-1]) for vp in primary.v_pools]
        else:
            lm_name = session_lm_name(gen_info, self.ctx.executors) if (gen_info and getattr(self.ctx, "executors", None)) else None
            is_split = is_split_lm_plan(getattr(self.ctx, "plan", None), lm_name)
            exec_dev = getattr(executor, "device", None)
            if exec_dev is None or is_split:
                _log.info("[KVPrivate] prefix reuse off: no layer map on a split cache")
                return False
            layer_devs = [exec_dev] * kv_cache.num_layers
            dag = getattr(executor, "dag", None) or getattr(executor, "_dag", None) or getattr(executor, "graph", None)
            if isinstance(dag, dict):
                from neurobrix.core.flow.decoder_kv import decoder_self_attention_plan
                attn_plan = decoder_self_attention_plan(dag)
                if attn_plan and len(attn_plan.get("layer_k_dims") or ()) == kv_cache.num_layers:
                    layer_k_dims = [int(d) or kv_cache.k_head_dim for d in attn_plan["layer_k_dims"]]
                    layer_v_dims = [int(d) or kv_cache.v_head_dim for d in attn_plan["layer_v_dims"]]
        for li, dev in enumerate(layer_devs):
            kd = layer_k_dims[li] if layer_k_dims is not None else kv_cache.k_head_dim
            vd = layer_v_dims[li] if layer_v_dims is not None else kv_cache.v_head_dim
            zk = _nbx.zeros((1, kv_cache.num_kv_heads, 1, kd), dtype=kv_cache.dtype, device=dev)
            zv = _nbx.zeros((1, kv_cache.num_kv_heads, 1, vd), dtype=kv_cache.dtype, device=dev)
            kv_cache.prefill(li, zk, zv, real=1)
        kv_cache.clear()
        _log.info(
            "[KVPrivate] placed %d layer pools for restore (post-clear len=%d, pools_ready=%s)",
            kv_cache.num_layers,
            kv_cache.tier_length(),
            all(p is not None for p in kv_cache.k_pools),
        )
        return True

    def _refuse_oversized_reservation(self, prompt_len: int) -> None:
        """A request that owns a cache beside another reserves what admission priced, or is refused before its prefill."""
        if self._private_kv is not None:
            from neurobrix.triton.flow import private_cache
            private_cache.refuse_beyond_price(self.ctx.plan.kv_cache_plan, self._private_kv, prompt_len)

    def _get_or_create_kv_cache(self, executor, lm_config, kv_quant_mode, kv_session):
        """Initialize or reuse executor-scoped PagedKVCache for this request."""
        # Prompt-aware sizing inputs (S1 finding TINYLLAMA-KVCAP):
        # the model window bounds the cache and the decode budget
        # sizes the first-prefill allocation when the prompt
        # exceeds the plan's margin - both data-driven, read here
        # and consumed by the paged cache when it sizes its pools at the prefill.
        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        _window = int(lm_config.get("max_position_embeddings") or 0)
        # Decode budget mirrors the generator's resolver cascade
        # (R30 - the compiled generator honors global.max_tokens):
        # a CLI --max-tokens larger than defaults must size the
        # cache too, not just the loop.
        _mt = max_tokens_of(getattr(self.ctx.variable_resolver, "resolved", {}), self.ctx.pkg.defaults)
        _decode_budget = decode_bound(int(_mt))
        kv_params = session_kv_params(getattr(self.ctx.plan, 'kv_cache_plan', None),
                                      _window, _decode_budget)
        kv_params["kv_quant"] = kv_quant_mode

        # EXECUTOR-scoped cache persistence: the KV BUFFERS must
        # outlive the per-request session - warm serving creates a
        # session (and interceptor) per request, but replay plans
        # record the cache buffers' device addresses into frozen
        # launch tuples. A per-request cache would silently split
        # the state (prefill writes the new buffers, replayed
        # decode appends to the old - measured on the warm N=5
        # row) and churns ~0.6 GB of alloc/free per request. The
        # interceptor stays per-request (its _is_prefill /
        # call-count state is request-local); the buffers persist
        # and clear() resyncs their device state in place.
        # Memo key = STRUCTURAL params only. window_ceiling and
        # decode_budget are per-request sizing inputs (the budget
        # follows the resolver cascade): keying on them would mint
        # a NEW cache when a warm request changes --max-tokens -
        # buffers the recorded replay tuples do not point at (the
        # silently-split-state failure the comment above records).
        # The FIRST request's cache stands for the executor's
        # lifetime; a later longer need REPLACES the layers' buffers
        # at that request's prefill and retires the replay plans of
        # the previous generation (D-SERVE-WARM-KV-GROWTH-ASYMMETRY,
        # closed 2026-09-03 with the serve initial-size fix).
        key = tuple(sorted(
            (k, str(v)) for k, v in kv_params.items()
            if k not in ("window_ceiling", "decode_budget")))
        # A request that starts while another is alive on this executor (core/serving/request_scope.py) cannot take the
        # memoised cache: the other holds its positions, and this one's prefill would clear them. It owns a cache of its
        # own for its life; the memo stays for a request that runs alone.
        alone = self.ctx.scope is None or self.ctx.scope.alone()
        from neurobrix.triton.core.runtime.executor import KV_MEMO      # what the executor releases (`release_kept_kv_caches`)
        memo = executor.__dict__.setdefault(KV_MEMO, {})
        kv_cache = memo.get(key) if alone else None
        if kv_cache is None:
            if not alone:
                from neurobrix.triton.flow import private_cache
                private_cache.admit(getattr(self.ctx.plan, 'kv_cache_plan', None), private_cache.live_caches(executor, memo),
                                    private_cache.lm_headroom(self.ctx.plan, executor, self.ctx.executors))
            kv_cache = paged_kv_cache(kv_params, getattr(self.ctx.plan, 'kv_cache_plan', None))
            if alone:
                memo[key] = kv_cache
            else:
                private_cache.keep_until_end(self.ctx.scope, executor, kv_cache)
                self._private_kv = kv_cache
                self._primary_kv_cache = next(
                    (c for c in memo.values()
                     if getattr(c, "k_pools", None) and all(kp is not None for kp in c.k_pools)),
                    None,
                )
            from neurobrix.core.state.kv_tier import attach_spill
            _log.info(attach_spill(kv_cache, self.ctx.kv_tier, getattr(self.ctx.plan, 'kv_cache_plan', None),
                                   _window))
        else:
            # Warm hit: the per-request sizing inputs follow THIS
            # request (a larger --max-tokens must size the need the
            # replacement rule measures at the prefill - gardien
            # 2026-09-03), then the contents reset in place.
            kv_cache.decode_budget = int(kv_params.get("decode_budget") or 0)
            kv_cache.window_ceiling = int(kv_params.get("window_ceiling") or 0)
            # a serving session's positions stay while it holds the cache (core/state/kv_session.py); every
            # other request starts empty
            if kv_session is None or kv_session.held(executor) is not kv_cache:
                prev = kv_cache.holder           # the conversation the clear drops, parked first when a tier serves
                if self.ctx.kv_tier is not None and prev is not None and kv_cache.tier_length():
                    self.ctx.kv_tier.park(prev.token_ids, kv_cache)
                kv_cache.clear()
        if kv_session is not None:
            kv_session.bind(executor, kv_cache, kv_cache)
        else:
            kv_cache.holder = None

        return kv_cache

    def _register_kv_interceptors(self, executor, kv_cache, num_heads, uses_abs_pos, sdpa_types, masks):
        """Create TritonAttentionInterceptor and register SDPA/RoPE interceptors on executor."""
        from neurobrix.triton.kv_cache import TritonAttentionInterceptor
        if getattr(kv_cache, "kv_quant", "none") != "none":
            _log.info("[KVQuant] PagedKVCache active: mode=%s", kv_cache.kv_quant)
        kv_interceptor = TritonAttentionInterceptor(cache=kv_cache, num_heads=num_heads, masks=masks)

        # Register interceptor on executor (applied when triton sequence compiles).
        # Per-variant: the efficient/cudnn/flash ATen ops have shifted positional
        # signatures (extra compute_log_sumexp / return_debug_mask arg) vs plain
        # SDPA; route each to its matching remap so is_causal / scale bind
        # correctly (else intercept() raises "multiple values for 'scale'").
        _variant_intercept = {
            "aten::_scaled_dot_product_efficient_attention": kv_interceptor.intercept_efficient,
            "aten::_scaled_dot_product_cudnn_attention": kv_interceptor.intercept_efficient,
            "aten::_scaled_dot_product_flash_attention": kv_interceptor.intercept_flash,
        }
        interceptors = {st: _variant_intercept.get(st, kv_interceptor.intercept)
                        for st in sdpa_types}
        # RoPE position fix for position_ids-LESS models (e.g. orpheus): RoPE
        # positions come from an internal aten::arange(0, seq_len), which at
        # decode (seq_len=1) yields [0] every step → every token encoded at
        # position 0 → KV cache fills with mis-rotated keys → garbage ramble.
        # Shift the arange by cache_len during decode. Models WITH a
        # position_ids input (TinyLlama, chatterbox t3, MoE LLMs) drive RoPE
        # from that input and MUST NOT have their aranges shifted (R23). This
        # mirrors the compiled-core kv_cache_wrapper, which registers
        # intercept_arange - the missing R30 half on the triton side.
        if not uses_abs_pos:
            interceptors["aten::arange"] = kv_interceptor.intercept_arange
        executor.register_triton_interceptors(interceptors)

        return kv_interceptor

    def _finalize_session(
        self, executor, dag, kv_session, kv_interceptor,
        hidden_dim, graph_inputs, uses_embeds,
        uses_abs_pos, device_idx, position_ids_rank,
        visual_stub_specs, phase_mark, phase_mem_note,
    ):
        """Attach optional Triton hybrid recurrent state and construct TritonLMSession."""
        from neurobrix.triton.recurrent_state import attach_triton_recurrent_state
        recurrent_state = attach_triton_recurrent_state(executor, dag, kv_session, kv_interceptor)
        phase_mark("flow.session.kv_ready", None, phase_mem_note)
        return TritonLMSession(
            executor=executor, kv_wrapper=kv_interceptor, hidden_dim=hidden_dim,
            graph_inputs=graph_inputs, uses_embeds=uses_embeds,
            uses_absolute_position=uses_abs_pos, device_idx=device_idx,
            position_ids_rank=position_ids_rank, visual_stub_specs=visual_stub_specs,
            recurrent_state=recurrent_state,
            chunked_prefill_tokens=int(getattr(self.ctx, "chunked_prefill_tokens", 0) or 0),
        )

    def _create_strategy(self, gen_info: Dict,
                         session: TritonLMSession):
        """Create TextStrategy or ImageStrategy based on gen_type.

        Mirrors core/flow/autoregressive.py::_create_strategy.
        """
        gen_type = gen_info.get("type")
        defaults = self.ctx.pkg.defaults

        if gen_type == "autoregressive_image":
            head_name = image_ar_component(gen_info, "head_component")
            embed_name = image_ar_component(gen_info, "embed_component")
            aligner_name = image_ar_component(gen_info, "aligner_component")
            decoder_name = image_ar_component(gen_info, "decoder_component")

            for cn in (head_name, embed_name, aligner_name):
                if cn in self.ctx.executors:
                    self._ensure_weights_loaded(cn)

            head_exec = self.ctx.executors.get(head_name)
            embed_exec = self.ctx.executors.get(embed_name)
            aligner_exec = self.ctx.executors.get(aligner_name)
            if not all((head_exec, embed_exec, aligner_exec)):
                missing = [n for n, e in (
                    (head_name, head_exec),
                    (embed_name, embed_exec),
                    (aligner_name, aligner_exec)) if e is None]
                raise RuntimeError(
                    f"autoregressive_image requires executors: missing {missing}")

            # the request's guidance weight, else the container's, and the head's own decision (its contract 2.2
            # guidance_mode and formula's neutral scale, amendment 14): the one cascade both engines and Prism ask
            cfg_weight, guided = guidance_cascade(self.ctx.pkg.topology, defaults, self.ctx.variable_resolver.resolved,
                                                  self.ctx.pkg.cache_path)

            lm_vocab_size = defaults.get("lm_vocab_size")
            codebook_size = defaults.get("codebook_size")
            if lm_vocab_size is None or codebook_size is None:
                raise RuntimeError(
                    "lm_vocab_size or codebook_size missing from defaults.json "
                    "for autoregressive_image.")
            vq_token_offset = lm_vocab_size - codebook_size

            return TritonImageStrategy(
                head_executor=head_exec,
                embed_executor=embed_exec,
                aligner_executor=aligner_exec,
                decoder_name=decoder_name,
                ctx=self.ctx,
                ensure_weights_fn=self._ensure_weights_loaded,
                cfg_weight=cfg_weight,
                guided=guided,
                cfg_formula=cfg_formula_of(self.ctx.pkg.cache_path, head_name),   # contract 2.2, the head's own
                vq_token_offset=vq_token_offset,
                defaults=defaults,
                device_idx=parse_device_idx(self.ctx.primary_device),
            )

        # Default: text strategy (TinyLlama, Qwen3, DeepSeek-MoE, ...)
        head_name = gen_info.get("head_component", "lm_head")
        self._ensure_weights_loaded(head_name)
        head_executor = self.ctx.executors.get(head_name)
        return TritonTextStrategy(head_executor, session)

    def _unload_non_lm_weights(self, gen_info: Dict):
        """Unload non-persistent component weights after generation."""
        lm_name = gen_info.get("lm_component", "language_model")
        head_name = gen_info.get("head_component", "lm_head")
        for comp_name in list(self.ctx.executors.keys()):
            if comp_name not in (lm_name, head_name):
                self._unload_component_weights(comp_name)


class TritonTextStrategy:
    """Text LLM generation strategy - zero torch.

    Runs lm_head executor to get logits, prepares decode inputs.
    """

    def __init__(self, lm_head_executor, session: TritonLMSession):
        self._head = lm_head_executor
        self._session = session
        # Cache lm_head device index for D2D transfer in get_logits.
        # Canonical FIRST-ordinal parse via the single triton-side helper -
        # a compound placement ("fgp:cuda:0,cuda:1") must resolve to the
        # component's own device (cuda:0), matching parse_device_idx at the
        # other three sites in this file and the compiled mirror; the former
        # last-ordinal split yielded cuda:1 and sent the logits D2D transfer
        # to the wrong GPU on a sharded head.
        dev_str = getattr(lm_head_executor, 'device', 'cuda:0')
        self._head_device_idx = parse_device_idx(dev_str)

    def create_generator(self, defaults: Dict, resolver, tokenizer) -> TritonGenerator:
        from neurobrix.core.module.tokenizer.contract import facts_of
        # the stop: the tokenizer's EOS fact (contract 2.3); null at the creator ends on the length bound alone
        eos = facts_of(tokenizer, "autoregressive_text (triton)").eos_token_id
        config = _build_generator_config(defaults, resolver, eos)
        return TritonGenerator(config)

    def get_logits_all(self, hidden: Tensor) -> Tensor:
        """Run lm_head over ALL positions ([B, T, H] -> [B, T, V]) -
        the teacher-forced scoring entry (quant-ppl-scoring). Same
        device dance as get_logits, no last-position select."""
        hdev = getattr(hidden, "device", None)
        hidden_dev = hdev.index if hdev is not None and hdev.index is not None else 0
        head_dev = self._head_device_idx
        if hidden_dev != head_dev:      # the library's card-to-card copy (a strided view materialised, source synced)
            hidden = transfer_tensor(hidden, head_dev)
        outputs = self._head.run({"input": hidden})
        for _k, val in outputs.items():
            return val
        raise RuntimeError("lm_head produced no output.")

    def get_logits(self, hidden: Tensor, step_idx: int) -> Tensor:
        """Run lm_head to get logits from last hidden state."""
        last_hidden = hidden.select(1, hidden.shape[1] - 1).unsqueeze(1)

        # Transfer hidden to lm_head's device if different (pipeline parallel)
        ldev = getattr(last_hidden, "device", None)
        hidden_dev = ldev.index if ldev is not None and ldev.index is not None else 0
        head_dev = self._head_device_idx
        if hidden_dev != head_dev:      # a [B>1] select() is a strided view: the library's copy materialises it
            last_hidden = transfer_tensor(last_hidden, head_dev)

        outputs = self._head.run({"input": last_hidden})
        # Find the output tensor
        for key, val in outputs.items():
            return val
        raise RuntimeError("lm_head produced no output.")

    def embed_token(self, next_token: Tensor, step_idx: int) -> None:
        """Text path: graph embeds token_ids internally → no separate embed step."""
        return None

    def prepare_decode_input(self, next_token: Tensor,
                             token_embed,
                             batch_size: int) -> Tuple[Tensor, None]:
        """Prepare input_ids for decode step (text: no embeds).

        Returns (decode_ids, None) - the None signals the session to
        embed inside the graph via its embed_tokens weight.
        """
        if next_token.ndim == 1:
            decode_ids = next_token.unsqueeze(1)
        else:
            decode_ids = next_token
        return decode_ids, None

    def process_output(self, generated_tokens: List[int], ctx) -> None:
        """Store generated tokens in variable resolver."""
        ctx.variable_resolver.resolved["global.output_tokens"] = generated_tokens
        ctx.variable_resolver.resolved["output_tokens"] = generated_tokens

        # SNAC audio post-processing for TTS models
        audio_output_type = ctx.pkg.defaults.get("audio_output_type")
        if audio_output_type == "snac_tokens":
            ctx.variable_resolver.resolved["global.generated_token_ids"] = generated_tokens
            from neurobrix.triton.core.flow.audio_utils import postprocess_audio_output
            postprocess_audio_output(ctx)


def _graph_input_name(executor, fallback: str) -> str:
    """Resolve the single graph input name from executor._dag."""
    dag = getattr(executor, '_dag', None)
    if not dag:
        return fallback
    for tid in dag.get("input_tensor_ids", []):
        if isinstance(tid, str) and "::" in tid:
            return tid.split("::", 1)[-1]
    return fallback


class TritonImageStrategy:
    """VQ autoregressive image strategy - zero torch.

    Mirrors core/flow/autoregressive.py::ImageStrategy for the triton path.
    Runs gen_head with CFG-split inputs, uses gen_embed→gen_aligner to
    build decode-time inputs_embeds, and feeds the VQ sequence through
    gen_vision_model.decode_code at the end.
    """

    def __init__(self, head_executor, embed_executor, aligner_executor,
                 decoder_name: str, ctx, ensure_weights_fn: Callable,
                 cfg_weight: float, guided: bool, cfg_formula: str, vq_token_offset: int,
                 defaults: Dict, device_idx: int):
        self._head = head_executor
        self._cfg_formula = cfg_formula
        self._embed = embed_executor
        self._aligner = aligner_executor
        self._decoder_name = decoder_name
        self._ctx = ctx
        self._ensure_weights = ensure_weights_fn
        self._cfg_weight = cfg_weight
        self._use_cfg = guided
        self._vq_token_offset = vq_token_offset
        self._defaults = defaults
        self._device_idx = device_idx
        self._head_in = _graph_input_name(head_executor, "x")
        self._embed_in = _graph_input_name(embed_executor, "input")
        self._aligner_in = _graph_input_name(aligner_executor, "x_or_tuple")

    def create_generator(self, defaults: Dict, resolver, tokenizer) -> TritonGenerator:
        """VQ image generator: fixed max_tokens = num_patches², no EOS."""
        max_tokens = image_token_count(defaults)
        config = {
            "max_tokens": max_tokens,
            "eos_token_id": None,
            "_class_name": "TritonVQImageGenerator",
        }
        from neurobrix.core.module.sampling_contract import resolve_sampling
        config.update(resolve_sampling(resolver, defaults, "autoregressive_image (triton)"))
        return TritonGenerator(config)

    def get_logits(self, hidden: Tensor, step_idx: int) -> Tensor:
        """Run gen_head on last hidden position, CFG-combine if enabled.

        Head was built with batch=2 (CFG). Unlike the PyTorch mirror (which
        still splits cond/uncond into two batch=1 calls), the Triton branch
        intentionally runs the batched [2, 1, D] slice in a single _run_head
        pass and narrows cond/uncond logits for TritonCFGEngine.apply_guidance.
        """
        last = hidden.select(1, hidden.shape[1] - 1).unsqueeze(1)  # (B, 1, D)
        if self._use_cfg and last.shape[0] >= 2:
            head_in = (last if last.shape[0] == 2 else last.narrow(0, 0, 2)).contiguous()
            logits = self._run_head(head_in)
            l_cond = logits.narrow(0, 0, 1)
            l_uncond = logits.narrow(0, 1, 1)
            # CFG guidance via the unified TritonCFGEngine (single formula
            # authority - R30 mirror of the compiled ImageStrategy, which
            # routes through CFGEngine.apply_guidance). Lazy import avoids
            # the cfg.engine↔flow circular import at load.
            from neurobrix.triton.cfg.engine import TritonCFGEngine
            return TritonCFGEngine.apply_guidance(
                l_cond, l_uncond, self._cfg_weight, self._cfg_formula)
        return self._run_head(last)

    def _run_head(self, hidden: Tensor) -> Tensor:
        outputs = self._head.run({self._head_in: hidden})
        for val in outputs.values():
            logits = val
            if logits.ndim == 3 and logits.shape[1] > 1:
                logits = logits.narrow(1, 0, 1)
            return logits
        raise RuntimeError("gen_head produced no output.")

    def embed_token(self, next_token: Tensor, step_idx: int) -> Tensor:
        """Look up VQ codebook embedding via gen_embed.

        gen_embed graph is one op (aten::embedding) built with input shape
        (2, 1). The codebook is (16384, 8). We pass the raw sampled token
        without the LM-vocab offset - gen_embed indexes the VQ codebook.
        """
        tok = next_token
        if tok.ndim == 0:
            # Shouldn't happen with current sampler, but guard anyway.
            raise RuntimeError("Unexpected scalar next_token from sampler.")
        if tok.ndim == 1:
            tok = tok.unsqueeze(0) if tok.shape[0] == 1 else tok.unsqueeze(1)
        # Now tok is at least 2D (B, 1) - embed graph handles it.
        outputs = self._embed.run({self._embed_in: tok})
        for val in outputs.values():
            emb = val
            if emb.ndim == 3 and emb.shape[1] > 1:
                emb = emb.narrow(1, 0, 1)
            return emb
        raise RuntimeError("gen_embed produced no output.")

    def prepare_decode_input(self, next_token: Tensor,
                             token_embed: Tensor,
                             batch_size: int) -> Tuple[Tensor, Tensor]:
        """Align VQ embedding to LM hidden dim, shift token to LM vocab range.

        Returns (decode_token_ids, aligned_embeds).  The session feeds
        aligned_embeds as inputs_embeds; decode_token_ids is kept for
        bookkeeping / repetition_penalty context on the generator side.
        """
        outputs = self._aligner.run({self._aligner_in: token_embed})
        aligned = None
        for val in outputs.values():
            aligned = val
            break
        if aligned is None:
            raise RuntimeError("gen_aligner produced no output.")
        if aligned.ndim == 3 and aligned.shape[1] > 1:
            aligned = aligned.narrow(1, 0, 1)

        # Shift token into LM vocab range (VQ index → LM token id).
        decode_token = nbxtensor.add(next_token, self._vq_token_offset)
        if decode_token.ndim == 1:
            decode_token = decode_token.unsqueeze(0)  # → (1, S)
        if decode_token.ndim == 2 and decode_token.shape[1] != 1:
            decode_token = decode_token.narrow(1, 0, 1)

        if self._use_cfg:
            if aligned.shape[0] == 1:
                aligned = aligned.expand(2, -1, -1).contiguous()
            if decode_token.shape[0] == 1:
                decode_token = decode_token.expand(2, -1).contiguous()

        return decode_token, aligned

    def process_output(self, generated_tokens: List[int], ctx) -> None:
        """Decode the VQ token sequence into pixels via gen_vision_model."""
        ctx.variable_resolver.resolved["global.output_tokens"] = generated_tokens
        ctx.variable_resolver.resolved["output_tokens"] = generated_tokens

        self._ensure_weights(self._decoder_name)
        decoder = ctx.executors.get(self._decoder_name)
        if decoder is None:
            raise RuntimeError(
                f"Decoder '{self._decoder_name}' not found in executors.")

        num_tokens = len(generated_tokens)
        ids_np = np.array(generated_tokens, dtype=np.int64)
        _nbx_device.select(self._device_idx)
        code_b = Tensor.from_numpy(ids_np)

        decoder_in = _graph_input_name(decoder, "code_b")
        decoder_output = decoder.run({decoder_in: code_b})

        image = None
        for val in decoder_output.values():
            if hasattr(val, 'shape') and val.ndim == 4:
                image = val
                break
        if image is None:
            for val in decoder_output.values():
                image = val
                break
        if image is None:
            raise RuntimeError(
                f"gen_vision_model produced no output (ran on {num_tokens} tokens).")

        ctx.variable_resolver.resolved["global.output_image"] = image
        ctx.variable_resolver.resolved["output_image"] = image
