"""Triton VLMEngine - zero-torch vision-conditioned LLM flow.

R33-pure mirror of pytorch/core/flow/vlm.py (VLMEngine). Pattern:
vision_encoder(pixel_values, grid_thw) → merge with text embeddings at
the image-placeholder span → LLM(inputs_embeds, mrope position_ids) →
text.

All compute is Tensor + kernel wrappers; ZERO torch on the compute
path. Boundary notes (same doctrine as triton/flow/audio_llm.py):
- The request's image or video arrives prepared in numpy
  (core/module/vision/visual.py), the sound as its path; vlm_placed.py
  turns them into Tensors and runs their towers.
- Reading the sampled token id is a decode-control boundary read (the
  `.item()` class); the compute that produced every tensor stays on
  the Triton path.
- The tokenizer (ctx.modules) is pure text/ids - no tensors.

M-RoPE position_ids [3, 1, S] are built in numpy (allowed CPU glue)
per the vendor get_rope_index contract: text segments advance all
three planes sequentially from the running offset; an image segment of
llm-grid t×h×w gets t/h/w meshgrid indices + offset; each segment
starts at max(previous) + 1.

Second contract handled by the same engine - the STAGED-SPLICE chain
(MiniCPM-o class), detected data-driven from the vision graph's declared
inputs (input::all_pixel_values): vision tower → projection component →
LM with the modality splice IN-GRAPH (bool-mask masked_scatter over
placeholder-token runs), plain 1-D positions. R30 mirror of
pytorch/core/flow/vlm.py:_execute_staged_splice.

ZERO SEMANTIC / ZERO HARDCODE: everything reads topology.flow.vlm and
defaults.json.
"""

import json
import os
import time
import numpy as np
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from neurobrix import decode_progress, decode_stop
from neurobrix.core.module.tokenizer.contract import facts_of   # every special id a decode reads (contract 2.3)
import nbxtensor
from nbxtensor import DType, Tensor
from nbxtensor.memory import needs_move, parse_device_idx, release_flow_memory, transfer_tensor
from neurobrix.triton.flow.audio_llm import (
    TritonAudioLLMEngine,   # its dtype, embedding and output helpers, the same
)
from neurobrix.triton.samplers import CombinedSampler, sample_next_id
from neurobrix.core.module.sampling_contract import NoRepeatedRun, sampler_config
from neurobrix.core.flow.shared_steps import effective_sampling as _effective_sampling   # both branches read the sampling alike
from neurobrix.core.module.sampling_contract import enforce_sampling_support, SAMPLER_IMPLEMENTS
from neurobrix.core.flow.base import requests_speech, tts_template
from neurobrix.core.flow.shared_steps import VLMSteps, bind_inputs, keep_hidden_tap   # the steps both branches share
from neurobrix.core.config.container_contract import read_fact, read_member
from neurobrix.core.flow.placed_prompt import LM_CONFIG, SIGHT, placed_prompt, read_request
from neurobrix.core.flow.reference_turn import reference_turn
from neurobrix.core.flow.sound_passes import MASKED, POSED, READERS, STAGED, WHOLE, form_of
from neurobrix.core.flow.three_planes import on_three_planes
from neurobrix.core.runtime.decode_bound import decode_bound
from neurobrix.core.runtime_values import max_tokens_of, window_bound   # a decode's bound: request, container, else the window
from neurobrix.core.runtime.lm_facts import head_component, lm_component, per_layer_token_table, token_table
from .logits_head import LogitsHead
from .table_gather import TokenRows, align_to_device
from .vlm_placed import placed_vectors, sound_vectors, visual_vectors
from neurobrix.triton.flow.prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.flow.base import ComponentFlowHandler   # the executor's four component callables, both branches
import logging
from nbxtensor import device as _nbx_device
_log = logging.getLogger(__name__)


def _maybe_log_topk(logits, step: int) -> None:
    """NBX_DECODE_TOPK=<jsonl>: per-step top-4 logits + top-2 margin.

    R33-clean mirror of the torch-side helper (pytorch/core/flow/vlm.py):
    Tensor crosses to numpy at the diagnostic boundary (CPU glue,
    allowed), top-4 via argpartition. Default-off; records pair with
    the torch engine's by (step) on identical inputs.
    """
    path = os.environ.get("NBX_DECODE_TOPK")
    if not path:
        return
    arr = np.asarray(logits.numpy()).reshape(-1).astype(np.float32)
    idx = np.argpartition(arr, -4)[-4:]
    order = idx[np.argsort(-arr[idx])]
    vals = [float(arr[i]) for i in order]
    rec = {"engine": "triton", "step": int(step),
           "ids": [int(i) for i in order],
           "vals": [round(v, 6) for v in vals],
           "margin12": round(vals[0] - vals[1], 6)}
    with open(path, "a", encoding="utf-8") as f:
        json.dump(rec, f)
        f.write("\n")


def _joined_tap(rows, cat):
    """The kept tap rows, concatenated; refuses when no forward exposed one."""
    if not rows:
        raise RuntimeError(
            "ZERO FALLBACK: the LM graph exposes no hidden_tap "
            "output - rebuild the container with the speech contract (R15 "
            "registry-driven tap).")
    return rows.joined(cat)


def _keep_forward_rows(rows, resolved, output, from_start) -> None:
    """Keep this forward's hidden rows for the speech leg, when the request asks for speech."""
    if requests_speech(resolved.get("global.mode")):
        rows.keep(output, from_start)


def _source_rows(steps, rows, spans, stub):
    """The vectors of an image or of a sound the run under way binds: all of `rows`, except on a chunk of a cut question
    (`DecodeSteps`), which reads its own - `stub`, one row no position takes, when it holds none."""
    if steps.chunk is None:
        return rows
    here = steps.rows_here(rows, spans)
    return stub if here is None else here


def _span_mask(steps, length: int, width: int, spans) -> Tensor:
    """[1, length, width]: true on the rows of the run under way (`DecodeSteps`) the `spans` of the question take."""
    mask = np.zeros((1, length, width), dtype=bool)
    for lo, hi in steps.spans_here(spans):
        mask[0, lo:hi, :] = True
    return Tensor.from_numpy(mask)


class _ContextEmbedsBuffer:
    """Pre-allocated `[B, init_len + max_tokens, D]` buffer eliminating O(S^2) cat copies in decode."""

    def __init__(self, initial: Tensor, max_tokens: int) -> None:
        if int(max_tokens) < 0:
            raise ValueError(f"_ContextEmbedsBuffer max_tokens must be non-negative, got {max_tokens}")
        b, init_len, d = int(initial.shape[0]), int(initial.shape[1]), int(initial.shape[2])
        self._len = init_len
        self._cap = init_len + int(max_tokens)
        self._buf = nbxtensor.zeros(
            [b, self._cap, d], dtype=initial.dtype, device=initial.device
        )
        if init_len > 0:
            self._buf[:, :init_len, :] = initial

    @property
    def seq_len(self) -> int:
        return self._len

    def view(self) -> Tensor:
        return self._buf.narrow(1, 0, self._len)

    def last(self) -> Tensor:
        return self._buf.narrow(1, self._len - 1, 1)

    def append(self, token_embed: Tensor) -> None:
        step = int(token_embed.shape[1])
        if self._len + step > self._cap:
            raise ValueError(
                f"_ContextEmbedsBuffer capacity {self._cap} exceeded by append of {step} at len {self._len}"
            )
        self._buf[:, self._len:self._len + step, :] = align_to_device(token_embed, self._buf)
        self._len += step


class _PerLayerRows:
    """The per-layer embedding rows of the context, one entry a forward, kept so a forward over the whole context reads
    them all again."""

    def __init__(self, read: Callable[[List[int]], Tensor], pad_id: int) -> None:
        self._read = read                       # token ids -> their rows, [1, S, *per-layer shape]
        self.pad_id = pad_id
        self._history: List[Tensor] = []

    def append(self, tok_ids: List[int]) -> None:
        self._history.append(self._read(tok_ids))

    def feed(self, steps) -> Tensor:
        """The rows of the run under way (`DecodeSteps`): the last entry's when it runs one token, else every row so far,
        or the chunk's own of them."""
        if steps.one_token:
            return self._history[-1]
        return steps.feed(nbxtensor.cat(self._history, dim=1) if len(self._history) > 1 else self._history[0], None)


class TritonVLMEngine(StatesThePrefilledIds, VLMSteps, ComponentFlowHandler):
    """Vision-conditioned LLM (R33): encode image → merge embeds →
    mrope decode. Mirror of pytorch/core/flow/vlm.py VLMEngine."""

    # ─── main ────────────────────────────────────────────────────────

    def _dispatch_alt_vlm_contract(self, vlm: Dict[str, Any], lm_name: str) -> Optional[Dict[str, Any]]:
        """The outputs of the flow whose graphs splice the vectors themselves, or read them at stated patches; None for
        a language model handed its whole context."""
        def tensors(component: str) -> Dict[str, Any]:
            return read_member(Path(self.ctx.pkg.cache_path) / "components" / component / "graph.json")["tensors"]
        form = form_of(vlm, lm_name, tensors, self.ctx.pkg.cache_path)
        if form == STAGED:
            return self._execute_staged_splice(vlm)
        if form == MASKED:
            return self._execute_mrope_masked_splice(vlm, tensors(lm_name))
        return self._execute_patch_pos_ple_vlm(vlm, tensors(lm_name)) if form == POSED else None

    def _context_of(self, turn, token_rows, vectors: Dict[str, Tensor], dtype) -> Tensor:
        """The context [1, S, width] of `turn`: the row of each token of the text, and at the places of a sense the
        `vectors` [1, N, width] of that sense."""
        parts = [token_rows([turn.ids[start:end]], dtype=dtype) if sense == "text"
                 else vectors[sense][:, start:end].to(dtype) for sense, start, end in turn.pieces()]
        return nbxtensor.cat([align_to_device(p, parts[0]) for p in parts], dim=1) if len(parts) > 1 else parts[0]

    def _configure_moe(self, defaults: Dict[str, Any], lm_exec) -> Dict[str, Any]:
        """Read optional `lm_config` via `read_fact` and configure MoE normalization on `lm_exec` when declared."""
        lm_cfg = (
            read_fact(defaults, "lm_config", where="runtime/defaults.json", kind=dict)
            if "lm_config" in defaults else {}
        )
        n_exp = (
            read_fact(lm_cfg, "num_experts", where=LM_CONFIG, kind=int, nullable=True)
            if "num_experts" in lm_cfg else None
        )
        if n_exp is not None and n_exp > 1 and lm_exec is not None:
            norm_topk = read_fact(lm_cfg, "norm_topk_prob", where=LM_CONFIG, kind=bool)
            lm_exec.set_moe_config(norm_topk_prob=norm_topk)
        return lm_cfg

    def execute(self) -> Dict[str, Any]:
        vlm = self.ctx.pkg.topology.get("flow", {}).get("vlm", {})
        if not vlm:
            raise RuntimeError(
                "ZERO FALLBACK: vlm flow requires topology.flow.vlm.")
        defaults, resolved = self.ctx.pkg.defaults, self.ctx.variable_resolver.resolved

        if resolved.get("global.duplex") or resolved.get("duplex"):
            return self._execute_offline_duplex(resolved)

        lm_name, token_rows, logits_of = self._decoder()
        alt = self._dispatch_alt_vlm_contract(vlm, lm_name)
        if alt is not None:
            return alt

        dtype = self.ctx.compute_dtype(lm_name)      # the decoder's context; a tower is fed at its own

        # ── Step 1: the request (its images or videos, or its sounds, in its turns; or the text alone) ──
        request = read_request(self.ctx, vlm)

        # ── DeepStack detection (data-driven from the LM graph spec) ──
        # R30 mirror of pytorch/core/flow/vlm.py: a Qwen3-VL/omni-lineage LM graph
        # declares visual_pos_masks + deepstack_visual_embeds.N inputs -
        # the vision tower's multi-scale features are injected into its
        # first N decoder layers. GLM-class graphs keep the legacy path.
        _lm_graph_path = (Path(self.ctx.pkg.cache_path) / "components"
                          / lm_name / "graph.json")
        with open(_lm_graph_path, "r", encoding="utf-8") as _f:
            _lm_dag_tensors = json.load(_f).get("tensors", {})
        has_deepstack = "input::visual_pos_masks" in _lm_dag_tensors
        ds_input_names = sorted(
            (tid[len("input::"):] for tid in _lm_dag_tensors
             if tid.startswith("input::deepstack_visual_embeds.")),
            key=lambda n: int(n.rsplit(".", 1)[1]))
        if has_deepstack and not ds_input_names:
            raise RuntimeError(
                "ZERO FALLBACK: LM graph declares visual_pos_masks but no "
                "deepstack_visual_embeds.N inputs - inconsistent container graph.")

        # ── Step 2: the vectors of the images, the videos or the sounds, and the prompt that holds their places ──
        vectors: Dict[str, Tensor] = {}
        deepstack_embeds: List[Tensor] = []
        if request.visuals:
            seen = visual_vectors(self, vlm, request.visuals, len(ds_input_names))
            vectors[SIGHT] = seen.main
            deepstack_embeds = [level.to(dtype) for level in seen.levels]
        heard, counts = sound_vectors(self, vlm, request.sounds, READERS[WHOLE]) if request.sounds else (None, [])
        if heard is not None:
            vectors["audio"] = heard
        turn = placed_prompt(self.ctx, vlm, request.messages, request.visuals, counts)

        # ── Step 4: LM decode with merged embeds + mrope positions ──
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > refusal - core/module/sampling_contract.resolve_sampling); what it does not implement (min_p)
        # is refused when asked, reported when inherited.
        sampler = self._request_sampler(defaults)
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "vlm (triton)").require("eos_token_id")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple))
                      else [eos_token_id])

        # Declared-MoE fusion - R30 mirror of the compiled vlm flow (the
        # Stage-1 wall-5 class: without it only build-fired experts run
        # and logits go near-uniform ⇒ degenerate repetition).
        self._configure_moe(self.ctx.pkg.defaults, self.ctx.executors.get(lm_name))
        # The MoE is declared first: the load reads the graph that runs (an expert-files plan reads the routed
        # experts off the FUSED graph - Qwen3-Omni on unified memory, 2026-10-14).
        self._ensure_weights_loaded(lm_name)

        context_embeds = self._context_of(turn, token_rows, vectors, dtype)
        # The bound: the request's global.max_tokens, else the container's max_tokens; a null (the creator fixes no
        # number, contract 2.7.3, amendment 15) is the window the prompt leaves.
        max_tokens = decode_bound(max_tokens_of(
            resolved, defaults, open_bound=lambda: window_bound(defaults, len(turn.ids), plan=self.ctx.plan, active_window=resolved.get("global.active_window"))))

        # Positions in the form the LM graph declares - R30 mirror of the
        # compiled flow (rank 2: one index per token; rank 3: M-RoPE planes).
        _pos_rank = self._lm_position_rank(_lm_dag_tensors)
        if _pos_rank == 3:
            base_positions_np, next_pos = on_three_planes(turn.segments())
        else:
            next_pos = int(context_embeds.shape[1])
            base_positions_np = np.arange(next_pos, dtype=np.int64).reshape(1, -1)

        _log.debug(f"   [{lm_name}] Generating (max={max_tokens}, "
                   f"context={context_embeds.shape[1]})...")
        start = time.perf_counter()
        generated_ids: List[int] = []

        if not request.visuals:
            # Audio requests on a DeepStack graph feed the empty-stub
            # form (all-False mask + zero-length embeds) - R30 mirror.
            _h_ds = context_embeds.shape[2]
            # Stub dtype follows the resolved compute dtype (engine
            # authority), mirroring the compiled flow's
            # context_embeds.dtype - zero-element, but the declared
            # input dtype must match on bf16/fp32 builds.
            deepstack_embeds = [
                Tensor.from_numpy(
                    np.zeros((0, _h_ds), dtype=np.float32)).to(dtype)
                for _ in ds_input_names]
        from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache
        from neurobrix.core.flow.decoder_cache import KeptRows
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        # The tap rows of every position the LM has run, kept as each forward happens (the speech leg reads
        # the whole context, and a cached step covers one position): the prefill's rows, then one row per
        # cached step, in position order.
        _tap_rows = KeptRows()
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)
        for _step in range(max_tokens):
            n_gen = len(generated_ids)
            if n_gen:
                gen = np.arange(next_pos, next_pos + n_gen, dtype=np.int64)
                gen = (np.broadcast_to(gen.reshape(1, 1, -1), (3, 1, n_gen)) if _pos_rank == 3
                       else gen.reshape(1, -1))
                pos_np = np.concatenate([base_positions_np, gen], axis=-1)
            else:
                pos_np = base_positions_np
            # One pass, or the chunks of a question longer than the cache's share of the card (`DecodeSteps.passes`).
            for _ in _steps.passes(_ctx_buf.seq_len):
                # A cached step hands the LM the one new token at its absolute position; the prefill
                # (and the recompute oracle) the whole context - triton/flow/decoder_cache.DecodeSteps.
                feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
                feed_pos = _steps.feed(pos_np, pos_np[..., -1:], axis=pos_np.ndim - 1)
                position_ids = Tensor.from_numpy(
                    np.ascontiguousarray(feed_pos))

                bind_inputs(resolved, inputs_embeds=feed_embeds, position_ids=position_ids)
                if has_deepstack:
                    # Expanded [B, S, H] masked_scatter form (the graph
                    # reduces it via [..., 0]); True exactly over the IMAGE
                    # span (all-False for audio), generated tokens extend
                    # with False - the per-step full re-forward matches
                    # vendor semantics. numpy build = allowed CPU glue.
                    _s = feed_embeds.shape[1]
                    # Mask RANK follows the graph's declared input (R30 mirror
                    # of the compiled flow): expanded [B,S,H] for the omni
                    # masked_scatter contract, flat [B,S] where the text model
                    # indexes with the mask directly.
                    _mask_rank = len(_lm_dag_tensors["input::visual_pos_masks"]["shape"])
                    _mask_np = (np.zeros((1, _s), dtype=bool) if _mask_rank == 2
                                else np.zeros((1, _s, context_embeds.shape[2]),
                                              dtype=bool))
                    for _lo, _hi in _steps.spans_here(turn.spans("image", "video")):
                        _mask_np[0, _lo:_hi] = True
                    _mask = Tensor.from_numpy(_mask_np)
                    bind_inputs(resolved, visual_pos_masks=_mask)
                    for _i, _t in enumerate(deepstack_embeds):
                        _here = _steps.rows_here(_t, turn.spans("image", "video"))
                        _t = (Tensor.from_numpy(np.zeros((0, _t.shape[-1]), dtype=np.float32)).to(_t.dtype)
                              if _here is None else _here)   # no visual row lands in a decoded token
                        bind_inputs(resolved, **{f"deepstack_visual_embeds.{_i}": _t})

                with _steps:
                    self._execute_component(lm_name, "forward", None)
                output = self._get_component_output(lm_name)
                if output is None:
                    break
                keep_hidden_tap(_tap_rows, resolved, lm_name, _steps.from_start)
            if output is None:
                break

            logits = logits_of(output[:, -1:, :])
            _maybe_log_topk(logits, len(generated_ids))
            next_token = sample_next_id(sampler, logits, generated_ids, constraint=self.ctx.constraint)
            generated_ids.append(next_token)
            # In-process per-token event (same site as the autoregressive
            # generators): feeds the daemon's streaming RPC for real TTFT.
            # decode_progress is stdlib-only (R33-safe by design).
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            token_embed = token_rows([[next_token]], dtype=dtype)
            _ctx_buf.append(token_embed)
            if os.environ.get("NBX_VLM_STEP_SYNC"):
                # Binary race probe: force the flow's async tail (logits
                # projection on the head device, sampler, next-token
                # embedding, cat) to complete on EVERY device before the
                # next executor.run's rebind/transfers (current-device
                # sync alone is blind to the scattered placement).
                _prev_d = _nbx_device.current()
                try:
                    for _d in range(8):
                        try:
                            _nbx_device.select(_d)
                            _nbx_device.synchronize()
                        except Exception:
                            break
                finally:
                    _nbx_device.select(_prev_d)

        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in "
                   f"{(time.perf_counter() - start) * 1000:.0f}ms")
        context_embeds = _ctx_buf.view()
        self._lm_generated(lm_name, generated_ids)

        # ── Generative-speech leg (P-OMNI-GEN §1) - R30 mirror ──
        # Activates on the request mode + the container's declared
        # contract (topology.flow.speech) - data only, no model names.
        # Runs BEFORE the LM unload: the leg reads the thinker embed
        # weight and the hidden_tap rows kept from each forward.
        if requests_speech(resolved.get("global.mode")):
            if not self.ctx.pkg.topology.get("flow", {}).get("speech"):
                raise RuntimeError(
                    "ZERO FALLBACK: --mode audio on a build without "
                    "topology.flow.speech (P-OMNI-GEN speech leg).")
            _tap = _joined_tap(_tap_rows, nbxtensor.cat)
            from neurobrix.triton.flow.speech import SpeechLeg
            SpeechLeg(self).run({
                "prompt": turn,
                "generated_ids": generated_ids,
                "context_embeds": context_embeds,
                "hidden_tap": _tap,
            })

        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        # ── Step 5: decode tokens → text (BOUNDARY: tokenizer) ──
        self._postprocess_reply_text()
        return self._resolved_with_the_prefilled_ids(turn.ids)

    # ─── staged-splice contract (MiniCPM-o class; R30 mirror) ─────────

    def _run_cfm_speech_leg(self, kept_rows, ids, generated_ids, **extra) -> None:
        """The CFM-class speech leg, when the request asks for speech: refuses a build without the speech contract
        or a condition_type this splice class has no leg for; else conditions the leg on the kept hidden rows."""
        resolved = self.ctx.variable_resolver.resolved
        if not requests_speech(resolved.get("global.mode")):
            return
        _sp_c = self.ctx.pkg.topology.get("flow", {}).get("speech")
        if not _sp_c:
            raise RuntimeError(
                "ZERO FALLBACK: --mode audio on a build without "
                "topology.flow.speech (P-OMNI-GEN speech leg).")
        if str(_sp_c.get("condition_type") or "") != "hidden_text_merge":
            raise RuntimeError(
                "ZERO FALLBACK: this splice class has no leg for "
                f"condition_type={_sp_c.get('condition_type')!r} - "
                "the tap+chatml class rides the M-RoPE branch.")
        if not kept_rows:
            raise RuntimeError(
                "ZERO FALLBACK: no decode forward output to "
                "condition the speech leg on.")
        from neurobrix.triton.flow.speech_cfm import SpeechCFMLeg
        SpeechCFMLeg(self).run({
            "full_ids": list(ids) + list(generated_ids),
            "lm_hidden": kept_rows.joined(nbxtensor.cat),
            **extra,
        })

    def _talk(self, text: str, condition: Optional[Tensor]) -> None:
        """The talker leg of a whole prompt says `text`, conditioned on `condition` [1, S, width] or on nothing."""
        from neurobrix.triton.flow.speech_talker import TalkerLeg
        TalkerLeg(self).run({"text": text, "condition": condition, "device": parse_device_idx(self.ctx.primary_device)})

    def _posed(self, turn, token_rows, seen: Optional[Tensor], heard: Optional[Tensor], hidden: Tensor, dtype) -> Tensor:
        """The question [1, S, width] with the vectors [n, width] `seen` and `heard` at their places, in fp32, where the
        `hidden` rows are."""
        vectors = {sense: rows.reshape((1, *rows.shape)) for sense, rows in ((SIGHT, seen), ("audio", heard))
                   if rows is not None}
        posed = self._context_of(turn, token_rows, vectors, dtype).to(DType.float32)
        return transfer_tensor(posed, hidden.device.index) if needs_move(posed, hidden.device.index) else posed

    def _let_the_decoder_go(self) -> None:
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_component(self.ctx.pkg.topology))
            release_flow_memory(self.ctx.primary_device)

    def _execute_staged_splice(self, vlm: Dict[str, Any]) -> Dict[str, Any]:
        """R33-pure mirror of core VLMEngine._execute_staged_splice.

        Staged VLM contract (grounded on the MiniCPM-o-4_5 build):
        vision tower (all_pixel_values / patch_attention_mask /
        tgt_sizes) → projection (perceiver resampler) → LM with the
        modality splice IN-GRAPH via bool-mask masked_scatter; audio:
        mel → apm (chunked additive encoder mask) →
        audio_projection_layer (avg-pool in-graph). Plain 1-D positions
        [B, S] (no M-RoPE) - gated on the LM graph's declared
        position_ids rank.

        All host-side tensor builds (masks, positions, mel) are numpy
        (allowed CPU glue); every device tensor is Tensor."""
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved

        lm_name, token_rows, logits_of = self._decoder()
        dtype = self.ctx.compute_dtype(lm_name)      # the decoder's context; a tower is fed at its own

        # Positions discriminator (R30 mirror): plain [B, S] positions
        # only - an M-RoPE LM graph (rank-3 position_ids) needs its own
        # builder.
        _lm_graph_path = (Path(self.ctx.pkg.cache_path) / "components"
                          / lm_name / "graph.json")
        with open(_lm_graph_path, "r", encoding="utf-8") as _f:
            _lm_tensors = json.load(_f).get("tensors", {})
        _pos_rank = len((_lm_tensors.get("input::position_ids", {})
                         .get("shape")) or [])
        if _pos_rank != 2:
            raise RuntimeError(
                "ZERO FALLBACK: staged splice expects plain 1-D positions "
                f"(position_ids rank 2 [B, S]); this LM graph declares rank "
                f"{_pos_rank} - an M-RoPE staged variant needs its own "
                "position builder.")

        # ── Stage 1: the vectors of the image, the video or the sound; stage 2: the prompt that holds their places ──
        request = read_request(self.ctx, vlm)
        # a request for speech opens with the voice it speaks in: its sound is the first the model hears
        voice = reference_turn(self.ctx.pkg.topology, self.ctx.pkg.cache_path, resolved)
        vis_src = aud_src = None                     # [n, width], as the graph's masked_scatter reads them
        if request.visuals:
            vis_src = visual_vectors(self, vlm, request.visuals).main.to(dtype)
            vis_src = vis_src.reshape(-1, vis_src.shape[-1])
        sounds = [*([] if voice is None else voice.sounds), *request.sounds]
        heard, counts = sound_vectors(self, vlm, sounds, READERS[STAGED]) if sounds else (None, [])
        if heard is not None:
            aud_src = heard.reshape(-1, heard.shape[-1]).to(dtype)
        turn = placed_prompt(self.ctx, vlm, request.messages, request.visuals, counts, voice)

        # ── Stage 3: LM decode (full re-forward, in-graph splice) ──
        # The bound: the request's global.max_tokens, else the container's max_tokens; a null (the creator fixes no
        # number, contract 2.7.3, amendment 15) is the window the prompt leaves.
        max_tokens = decode_bound(max_tokens_of(
            resolved, defaults, open_bound=lambda: window_bound(defaults, len(turn.ids), plan=self.ctx.plan, active_window=resolved.get("global.active_window"))))
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > refusal - core/module/sampling_contract.resolve_sampling); what it does not implement (min_p)
        # is refused when asked, reported when inherited.
        sampler = self._request_sampler(defaults)
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "vlm (triton)").require("eos_token_id")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple))
                      else [eos_token_id])

        # Declared-MoE fusion mirror (data-driven; no-op on dense builds).
        self._configure_moe(defaults, self.ctx.executors.get(lm_name))
        # The MoE is declared first: the load reads the graph that runs (an expert-files plan reads the routed
        # experts off the FUSED graph - Qwen3-Omni on unified memory, 2026-10-14).
        self._ensure_weights_loaded(lm_name)

        # The speech contract's tts template (`core.flow.base.tts_template`): the tts-bos marker ends the assistant
        # prefix on a request for speech or carrying audio, and a text answer to audio ends at the tts-eos marker.
        _tts_tail, _tts_stops = tts_template(self.ctx.pkg.topology.get("flow", {}).get("speech") or {},
                                             resolved.get("global.mode"), None if aud_src is None else "audio")
        ids = [*turn.ids, *_tts_tail]
        eos_ids |= _tts_stops

        # Placeholder rows are overwritten IN-GRAPH by masked_scatter -
        # the context embeds the full ids, placeholders included.
        context_embeds = token_rows([ids], dtype=dtype)
        hidden_size = context_embeds.shape[2]
        _zero_stub = Tensor.from_numpy(
            np.zeros((1, hidden_size), dtype=np.float32)).to(dtype)
        vis_src = _zero_stub if vis_src is None else vis_src
        aud_src = _zero_stub if aud_src is None else aud_src

        _log.debug(f"   [{lm_name}] Generating (max={max_tokens}, "
                   f"context={context_embeds.shape[1]})...")
        start = time.perf_counter()
        generated_ids: List[int] = []
        from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache
        from neurobrix.core.flow.decoder_cache import KeptRows
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        # The hidden rows of every position the LM has run, kept as each forward happens (the speech leg
        # reads the whole tts span, and a cached step covers one position): the prefill's rows, then one
        # row per cached step, in position order.
        _kept_rows = KeptRows()
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)
        for _step in range(max_tokens):
            S = _ctx_buf.seq_len
            # One pass, or the chunks of a question longer than the cache's share of the card (`DecodeSteps.passes`).
            for _first, _past in _steps.passes(S):
                # A cached step hands the LM the one new token at its absolute position S - 1, no
                # modal span in it; the prefill (and the recompute oracle) the whole context.
                feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
                _s = int(feed_embeds.shape[1])
                vis_mask = _span_mask(_steps, _s, hidden_size, turn.spans("image", "video"))
                aud_mask = _span_mask(_steps, _s, hidden_size, turn.spans("audio"))
                position_ids = Tensor.from_numpy(
                    np.arange(_first, _past, dtype=np.int64).reshape(1, -1))
                bind_inputs(resolved, **{
                    "inputs_embeds": feed_embeds,
                    "position_ids": position_ids,
                    "visual_pos_masks": vis_mask,
                    "audio_pos_masks": aud_mask,
                    "vision_hidden_states": _source_rows(_steps, vis_src, turn.spans("image", "video"), _zero_stub),
                    "audio_hidden_states": _source_rows(_steps, aud_src, turn.spans("audio"), _zero_stub),
                })

                with _steps:
                    self._execute_component(lm_name, "forward", None)
                output = self._get_component_output(lm_name)
                if output is None:
                    break
                _keep_forward_rows(_kept_rows, resolved, output, _steps.from_start)
            if output is None:
                break
            logits = logits_of(output[:, -1:, :])
            _maybe_log_topk(logits, len(generated_ids))
            next_token = sample_next_id(sampler, logits, generated_ids, constraint=self.ctx.constraint)
            generated_ids.append(next_token)
            # In-process per-token event (same site as the autoregressive
            # generators): feeds the daemon's streaming RPC for real TTFT.
            # decode_progress is stdlib-only (R33-safe by design).
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            token_embed = token_rows([[next_token]], dtype=dtype)
            _ctx_buf.append(token_embed)

        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in "
                   f"{(time.perf_counter() - start) * 1000:.0f}ms")
        self._lm_generated(lm_name, generated_ids)

        # ── Generative-speech leg, CFM class (P-OMNI-GEN model 3/3) ──
        # R30/R33 mirror of pytorch/core/flow/vlm.py: activates on the request
        # mode + the container's declared contract; condition_type
        # dispatches the leg VARIANT - data only, no model names.
        # `_kept_rows` are the hidden rows kept from each forward
        # (prefill + one per cached step), concatenated to [1, S, H]:
        # causal ⇒ row p equals the vendor's per-step hidden at p.
        self._run_cfm_speech_leg(_kept_rows, ids, generated_ids)

        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        self._postprocess_reply_text()
        return self._resolved_with_the_prefilled_ids(ids)

    # ─── M-RoPE masked-splice contract (bailingmm class; R30 mirror) ──

    def _translate_image_gen_turn(self, vlm, defaults, request, counts, lm_name, token_rows, dtype, logits_of, eos_ids, hidden_size, _zero_stub, turn):
        from neurobrix.core.flow.image_gen import prompt_translation_spec, translate_messages_text
        from neurobrix.triton.core.runtime.executor import release_decoder_kv_on_executor
        release_decoder_kv_on_executor(self.ctx.executors.get(lm_name))
        resolved = self.ctx.variable_resolver.resolved
        spec = prompt_translation_spec(defaults)
        def _translate_one(tr_prompt: str) -> str:
            tr_turn = placed_prompt(self.ctx, vlm, [{"role": "user", "content": tr_prompt}], (), [])
            tr_held, tr_next = on_three_planes(tr_turn.segments())
            tr_cur, tr_gen = token_rows([list(tr_turn.ids)], dtype=dtype), []
            for _ in range(spec["limit"]):
                ng = len(tr_gen)
                pos_np = (np.concatenate([tr_held, np.broadcast_to(np.arange(tr_next, tr_next + ng, dtype=np.int64)[None, None, :], (3, 1, ng))], axis=2)
                          if ng else tr_held)
                fp = Tensor.from_numpy(np.ascontiguousarray(pos_np))
                zmask = Tensor.from_numpy(np.zeros((1, int(tr_cur.shape[1]), hidden_size), dtype=bool))
                for k, v in (("inputs_embeds", tr_cur), ("position_ids", fp), ("image_pos_masks", zmask),
                             ("audio_pos_masks", zmask), ("image_embeds", _zero_stub), ("audio_embeds", _zero_stub)):
                    resolved[k] = resolved[f"global.{k}"] = v
                self._execute_component(lm_name, "forward", None)
                h_tr = self._get_component_output(lm_name)
                tok = int(np.argmax(logits_of(h_tr.narrow(1, int(h_tr.shape[1]) - 1, 1).contiguous()).float().numpy()[0, -1, :]))
                if tok in eos_ids:
                    break
                tr_gen.append(tok)
                tr_cur = nbxtensor.cat([tr_cur, align_to_device(token_rows([[tok]], dtype=dtype), tr_cur)], dim=1)
            return self.ctx.modules["tokenizer"].decode(tr_gen, skip_special_tokens=True)
        new_msgs = translate_messages_text(request.messages, spec, _translate_one)
        return placed_prompt(self.ctx, vlm, new_msgs, request.visuals, counts) if new_msgs != request.messages else turn

    def _run_image_gen_splice(self, vlm, defaults, request, counts, lm_name, lm_cfg, token_rows, logits_of, eos_ids, hidden_size, img_embeds, aud_src, _zero_stub, dtype, turn):
        resolved = self.ctx.variable_resolver.resolved
        ig_c = self.ctx.pkg.topology.get("flow", {}).get("image_gen")
        if not ig_c:
            raise RuntimeError("ZERO FALLBACK: --mode image on a build without topology.flow.image_gen (P-OMNI-GEN image leg).")
        from neurobrix.core.flow.image_gen import build_image_gen_spans, require as _ig_req
        from neurobrix.triton.flow.image_gen import ImageGenLeg
        _scales = [int(s) for s in _ig_req(ig_c, "img_gen_scales", "condition layout")]
        _ptok, _stok, _etok = (read_fact(lm_cfg, f"image{_n}_token_id", where=LM_CONFIG, kind=int) for _n in ("", "_start", "_end"))
        _qtp = str(_ig_req(ig_c, "query_tokens_constant", "query tokens"))
        from neurobrix.triton.core.runtime.executor import release_decoder_kv_on_executor
        release_decoder_kv_on_executor(self.ctx.executors.get(lm_name))
        if resolved.get("global.translate_prompt"):
            turn = self._translate_image_gen_turn(vlm, defaults, request, counts, lm_name, token_rows, dtype, logits_of, eos_ids, hidden_size, _zero_stub, turn)
        _gen_ids, _gen_pos, _segments = build_image_gen_spans(turn.ids, turn, _scales, _ptok, _stok, _etok)
        _ctx_ig = token_rows([_gen_ids], dtype=dtype)
        _S_ig, _leg = int(_ctx_ig.shape[1]), ImageGenLeg(self)
        _qts = _leg._load_query_tokens_np()
        try:
            _img_src_np = np.concatenate([np.ascontiguousarray(_qts[f"{_qtp}.{_s}x{_s}"]) for _s in _scales], axis=0)
        except KeyError as _ke:
            raise RuntimeError(f"ZERO FALLBACK: query-token constant {_ke} absent from the container asset.") from _ke
        _q_embeds = Tensor.from_numpy(_img_src_np).to(dtype)
        _img_src_ig = nbxtensor.cat([img_embeds, align_to_device(_q_embeds, img_embeds)], dim=0) if img_embeds is not None else _q_embeds
        _img_mask_np = np.zeros((1, _S_ig, hidden_size), dtype=bool)
        for _lo, _hi in turn.spans("image", "video"):
            _img_mask_np[0, _lo:_hi, :] = True
        _img_mask_np[0, np.asarray(_gen_pos, dtype=np.int64), :] = True
        _aud_mask_np = np.zeros((1, _S_ig, hidden_size), dtype=bool)
        _pos_np = on_three_planes(_segments).held
        for _k, _v in (("inputs_embeds", _ctx_ig), ("position_ids", Tensor.from_numpy(np.ascontiguousarray(_pos_np))),
                       ("image_pos_masks", Tensor.from_numpy(_img_mask_np)), ("audio_pos_masks", Tensor.from_numpy(_aud_mask_np)),
                       ("image_embeds", _img_src_ig), ("audio_embeds", aud_src)):
            resolved[_k] = resolved[f"global.{_k}"] = _v
        self._execute_component(lm_name, "forward", None)
        _lm_out = self._get_component_output(lm_name)
        if _lm_out is None:
            raise RuntimeError("ZERO FALLBACK: the condition LM produced no output on the image-gen encoder pass.")
        _last_s = _scales[-1]
        _last_pos0 = _gen_pos[-_last_s * _last_s]
        _gen_hidden = _lm_out.narrow(1, _last_pos0, _last_s * _last_s).contiguous().to(dtype)
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)
        _leg.run({"gen_hidden": _gen_hidden})
        return self._resolved_with_the_prefilled_ids(_gen_ids)

    def _execute_mrope_masked_splice(self, vlm: Dict[str, Any],
                                     lm_tensors: Dict[str, Any]
                                     ) -> Dict[str, Any]:
        """R33-pure mirror of core VLMEngine._execute_mrope_masked_splice.

        Two projection chains (vision->linear_proj, audio tower->
        linear_proj_audio, both with an in-graph F.normalize tail), TWO
        in-graph modality mask/embed pairs spliced by masked_scatter, and
        3-D M-RoPE positions. See the compiled docstring for the graph
        contracts quoted from the built DAGs.

        Every host-side build (masks, positions, mel, ids) is numpy
        (allowed CPU glue); every device tensor is Tensor."""
        if self._says_the_prompt():
            return self._resolved_with_the_prefilled_ids([])
        talks = self._talks()
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved

        lm_name, token_rows, logits_of = self._decoder()
        dtype = self.ctx.compute_dtype(lm_name)      # the decoder's context; a tower is fed at its own

        _missing = [n for n in ("inputs_embeds", "position_ids",
                                "image_pos_masks", "image_embeds",
                                "audio_pos_masks", "audio_embeds")
                    if f"input::{n}" not in lm_tensors]
        if _missing:
            raise RuntimeError(
                "ZERO FALLBACK: the M-RoPE masked-splice LM graph must "
                f"declare all six splice inputs - missing {_missing}.")
        _pos_rank = len((lm_tensors["input::position_ids"].get("shape")) or [])
        if _pos_rank != 3:
            raise RuntimeError(
                "ZERO FALLBACK: this contract expects M-RoPE positions "
                f"(position_ids rank 3 [3, B, S]); the graph declares rank "
                f"{_pos_rank}.")

        # ── Stage 1: the vectors of the image or video and of the sound; stage 2: the prompt that holds their places ──
        request = read_request(self.ctx, vlm)
        img_embeds = aud_embeds = None               # [n, width], as the graph's masked_scatter reads them
        if request.visuals:
            img_embeds = visual_vectors(self, vlm, request.visuals).main.to(dtype)
            img_embeds = img_embeds.reshape(-1, img_embeds.shape[-1])
        heard, counts = sound_vectors(self, vlm, request.sounds, READERS[MASKED]) if request.sounds else (None, [])
        if heard is not None:
            aud_embeds = heard.to(dtype)
            aud_embeds = aud_embeds.reshape(-1, aud_embeds.shape[-1])
        turn = placed_prompt(self.ctx, vlm, request.messages, request.visuals, counts)
        ids = turn.ids

        # ── Stage 3: LM decode (full re-forward, in-graph splice) ──
        # The bound: the request's global.max_tokens, else the container's max_tokens; a null (the creator fixes no
        # number, contract 2.7.3, amendment 15) is the window the prompt leaves.
        max_tokens = decode_bound(max_tokens_of(resolved, defaults, open_bound=lambda: window_bound(defaults, len(ids), plan=self.ctx.plan, active_window=resolved.get("global.active_window"))))
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > refusal - core/module/sampling_contract.resolve_sampling); what it does not implement (min_p)
        # is refused when asked, reported when inherited.
        sampler = self._request_sampler(defaults)
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "vlm (triton)").require("eos_token_id")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])

        # Declared-MoE fusion mirror (data-driven; no-op on dense builds).
        lm_cfg = self._configure_moe(defaults, self.ctx.executors.get(lm_name))
        # The MoE is declared first: the load reads the graph that runs (an expert-files plan reads the routed
        # experts off the FUSED graph - Qwen3-Omni on unified memory, 2026-10-14).
        self._ensure_weights_loaded(lm_name)

        context_embeds = token_rows([ids], dtype=dtype)
        hidden_size = int(context_embeds.shape[2])
        _zero_stub = Tensor.from_numpy(np.zeros((1, hidden_size), dtype=np.float32)).to(dtype)
        img_src = img_embeds if img_embeds is not None else _zero_stub
        aud_src = aud_embeds if aud_embeds is not None else _zero_stub

        # ── Generative-image leg (P-OMNI-GEN model 2/3) - R30 mirror ──
        # --mode image on a build declaring topology.flow.image_gen:
        # the condition rides THE SPLICE CONTRACT ITSELF - per-scale
        # gen spans [start, patch×s², end] append to the ids, the
        # QUERY-TOKEN CONSTANTS enter as image_embeds (the graph's
        # masked_scatter splices them), positions extend with
        # per-scale visual strips, ONE encoder pass replaces the
        # decode, and the R33 diffusion leg (connector →
        # FlowMatchEuler + 2-chunk CFG → vae) produces the image.
        # Byte-mirror of the compiled branch; host builds are numpy,
        # device tensors Tensor.
        if str(resolved.get("global.mode") or "") == "image":
            return self._run_image_gen_splice(vlm, defaults, request, counts, lm_name, lm_cfg, token_rows, logits_of, eos_ids, hidden_size, img_embeds, aud_src, _zero_stub, dtype, turn)

        base_positions_np, next_pos = on_three_planes(turn.segments())

        _log.debug(f"   [{lm_name}] Generating (max={max_tokens}, context={context_embeds.shape[1]})...")
        start = time.perf_counter()
        generated_ids: List[int] = []
        from neurobrix.core.flow.decoder_cache import KeptRows
        from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)
        _runs, _question_rows = NoRepeatedRun(defaults, ids, "vlm (triton)"), KeptRows()
        for _step in range(max_tokens):
            n_gen = len(generated_ids)
            if n_gen:
                gen = np.arange(next_pos, next_pos + n_gen, dtype=np.int64)
                gen = np.broadcast_to(gen.reshape(1, 1, -1), (3, 1, n_gen))
                pos_np = np.concatenate([base_positions_np, gen], axis=2)
            else:
                pos_np = base_positions_np
            # One pass, or the chunks of a question longer than the cache's share of the card (`DecodeSteps.passes`).
            for _ in _steps.passes(_ctx_buf.seq_len):
                # A cached step hands the LM the one new token at its absolute position, no modal span
                # in it; the prefill (and the recompute oracle) the whole context.
                feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
                feed_pos = _steps.feed(pos_np, pos_np[..., -1:], axis=pos_np.ndim - 1)
                _s = int(feed_embeds.shape[1])
                position_ids = Tensor.from_numpy(np.ascontiguousarray(feed_pos))
                img_mask = _span_mask(_steps, _s, hidden_size, turn.spans("image", "video"))
                aud_mask = _span_mask(_steps, _s, hidden_size, turn.spans("audio"))
                bind_inputs(resolved, **{
                    "inputs_embeds": feed_embeds,
                    "position_ids": position_ids,
                    "image_pos_masks": img_mask,
                    "audio_pos_masks": aud_mask,
                    "image_embeds": _source_rows(_steps, img_src, turn.spans("image", "video"), _zero_stub),
                    "audio_embeds": _source_rows(_steps, aud_src, turn.spans("audio"), _zero_stub),
                })

                with _steps:
                    self._execute_component(lm_name, "forward", None)
                output = self._get_component_output(lm_name)
                if output is None:
                    break
                if not generated_ids:
                    _question_rows.keep(output, _steps.from_start)
            if output is None:
                break
            logits = logits_of(output[:, -1:, :])
            _maybe_log_topk(logits, len(generated_ids))
            next_token = sample_next_id(sampler, logits, generated_ids, _runs.refused(generated_ids), constraint=self.ctx.constraint)
            generated_ids.append(next_token)
            # In-process per-token event (same site as the autoregressive
            # generators): feeds the daemon's streaming RPC for real TTFT.
            # decode_progress is stdlib-only (R33-safe by design).
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            _ctx_buf.append(token_rows([[next_token]], dtype=dtype))

        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in {(time.perf_counter() - start) * 1000:.0f}ms")
        self._lm_generated(lm_name, generated_ids)

        if talks:
            asked = _question_rows.joined(nbxtensor.cat)
            self._say_the_answer(self._posed(turn, token_rows, img_embeds, aud_embeds, asked, dtype), asked.to(DType.float32), generated_ids)
        else:
            self._let_the_decoder_go()

        self._postprocess_reply_text()
        return self._resolved_with_the_prefilled_ids(ids)

    # ─── helpers (Tensor mirrors) ───────────────────────────────────

    _get_component_output = TritonAudioLLMEngine._get_component_output

    def _decoder(self):
        """(the language model, its token rows, its logits) as the container declares them (`lm_facts`)."""
        topology = self.ctx.pkg.topology
        lm_name = lm_component(topology)
        return (lm_name, TokenRows(self.ctx, self._ensure_weights_loaded, token_table(topology, lm_name)),
                LogitsHead(self.ctx, self._ensure_weights_loaded, head_component(topology)))

    def _request_sampler(self, defaults: Dict[str, Any]) -> CombinedSampler:
        """The sampler of the request, its settings read from the request then the container; a setting this decode does not
        implement is refused by name."""
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "vlm (triton)"))
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support("vlm (triton)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)
        return sampler

    def _per_layer_rows(self, lm_name: str, lm_tensors: Dict[str, Any], dtype) -> Optional[_PerLayerRows]:
        """The rows every layer of the decoder reads beside its embeddings, from the container's per-layer token table;
        None when it declares none."""
        ple_table = per_layer_token_table(self.ctx.pkg.topology, lm_name)
        if ple_table is None:
            return None
        ple_rows = TokenRows(self.ctx, self._ensure_weights_loaded, ple_table)
        ple_pad = facts_of(self.ctx.modules.get("tokenizer"), "vlm (triton)").require_one("pad_token_id")
        ple_shape = [int(extent) for extent in lm_tensors["input::per_layer_inputs"]["shape"][2:]]

        def _embed_ple(tok_ids: List[int]) -> Tensor:
            return ple_rows([tok_ids], dtype=dtype).reshape(1, len(tok_ids), *ple_shape)

        return _PerLayerRows(_embed_ple, ple_pad)

    def _bind_step(self, feed_embeds: Tensor, first: int, ple: Optional[Tensor]) -> None:
        """Hand the decoder one forward's inputs: its embeddings, their positions from `first` on, and the per-layer
        rows `ple` when it reads them."""
        resolved = self.ctx.variable_resolver.resolved
        _s = int(feed_embeds.shape[1])
        position_ids = Tensor.from_numpy(np.arange(first, first + _s, dtype=np.int64).reshape(1, -1))
        resolved["inputs_embeds"] = feed_embeds
        resolved["global.inputs_embeds"] = feed_embeds
        resolved["position_ids"] = position_ids
        resolved["global.position_ids"] = position_ids
        if ple is not None:
            resolved["per_layer_inputs"] = ple
            resolved["global.per_layer_inputs"] = ple

    def _execute_patch_pos_ple_vlm(
        self, vlm: Dict[str, Any], lm_tensors: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Data-driven patch-position vision, sound and optional Per-Layer Embeddings (PLE) VLM flow: the vectors of
        an image and of a sound are read at places of the prompt (`vlm_placed`, `placed_prompt`), the sound causally.

        Run for a container whose images are patches at stated positions (`places_patches_and_sounds`). Zero Torch.
        """
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved

        lm_name, token_rows, logits_of = self._decoder()
        dtype = self.ctx.compute_dtype(lm_name)

        request = read_request(self.ctx, vlm)
        placed, heard = placed_vectors(self, vlm, request.visuals, request.sounds)
        turn = placed_prompt(self.ctx, vlm, request.messages, request.visuals, heard)
        ids = turn.ids

        # The bound: the request's global.max_tokens, else the container's max_tokens; a null (the creator fixes no
        # number, contract 2.7.3, amendment 15) is the window the prompt leaves. `max_new_tokens` is an alias the
        # contract deletes, and 128 was a number of the engine.
        max_tokens = decode_bound(max_tokens_of(resolved, defaults, open_bound=lambda: window_bound(defaults, len(ids), plan=self.ctx.plan, active_window=resolved.get("global.active_window"))))
        sampler = self._request_sampler(defaults)
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "vlm (triton)").require("eos_token_id")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])

        self._ensure_weights_loaded(lm_name)

        ple = self._per_layer_rows(lm_name, lm_tensors, dtype)
        context_embeds = self._context_of(turn, token_rows, placed, dtype)
        if ple is not None:
            ple.append(turn.row_ids(ple.pad_id))

        generated_ids: List[int] = []
        from neurobrix.triton.flow.decoder_cache import DecodeSteps, open_decoder_cache
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens,
                                                image_spans=turn.spans("image", "video")))
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)

        for _step in range(max_tokens):
            # One pass, or the chunks of a question longer than the cache's share of the card (`DecodeSteps.passes`).
            for _first, _ in _steps.passes(_ctx_buf.seq_len):
                feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
                self._bind_step(feed_embeds, _first, None if ple is None else ple.feed(_steps))

                with _steps:
                    self._execute_component(lm_name, "forward", None)
                output = self._get_component_output(lm_name)
                if output is None:
                    break
            if output is None:
                break
            logits = logits_of(output[:, -1:, :])
            _maybe_log_topk(logits, len(generated_ids))
            next_token = sample_next_id(sampler, logits, generated_ids, constraint=self.ctx.constraint)
            generated_ids.append(next_token)
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            _ctx_buf.append(token_rows([[next_token]], dtype=dtype))
            if ple is not None:
                ple.append([next_token])

        resolved["global.generated_token_ids"] = generated_ids
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        self._postprocess_reply_text()
        return self._resolved_with_the_prefilled_ids(ids)

    def _postprocess_reply_text(self) -> None:
        from neurobrix.triton.audio_frontend import postprocess_text_output_np as postprocess_text_output
        self.ctx.variable_resolver.resolved["global.text_from_tokens"] = True
        postprocess_text_output(self.ctx)

    def duplex_runner(self):
        """Return (and cache) the branch-native DuplexRunner for this VLM flow."""
        runner = getattr(self, "_duplex_runner", None)
        if runner is None:
            from neurobrix.triton.flow.duplex import DuplexRunner
            runner = DuplexRunner(self)
            self._duplex_runner = runner
        return runner

    def duplex_decoder_spec(self):
        """Return (lm_name, token_rows, logits_of, lm_dtype) for DuplexRunner."""
        lm_name, token_rows, logits_of = self._decoder()
        return lm_name, token_rows, logits_of, self.ctx.compute_dtype(lm_name)

    def open_component_kv(self, comp: str, max_ctx: int):
        """Ensure component weights are loaded and open its paged KV cache."""
        from neurobrix.triton.flow.decoder_cache import open_decoder_cache
        from neurobrix.core.flow.base import secondary_decoder_ctx
        self._ensure_weights_loaded(comp)
        kv = open_decoder_cache(secondary_decoder_ctx(self.ctx, comp), comp, max_ctx)
        if kv is None:
            raise RuntimeError(f"ZERO FALLBACK: could not open paged KV cache for '{comp}'.")
        return kv

    def run_component_forward(self, comp: str, inputs: Optional[Dict[str, Any]] = None) -> Any:
        """Load weights, optionally bind inputs, run forward, and return the primary output."""
        self._ensure_weights_loaded(comp)
        if inputs:
            resolved = self.ctx.variable_resolver.resolved
            for name, val in inputs.items():
                resolved[f"{comp}.{name}"] = val
                resolved[f"global.{name}"] = val
        self._execute_component(comp, "forward", None)
        out = self._get_component_output(comp)
        if out is None:
            raise RuntimeError(f"ZERO FALLBACK: component '{comp}' produced no output.")
        return out

    def _execute_offline_duplex(self, resolved: Dict[str, Any]) -> Dict[str, Any]:
        if resolved.get("global.duplex_open_runner"):
            return {"duplex_runner": self.duplex_runner()}
        input_path = (
            resolved.get("global.duplex_input")
            or resolved.get("global.input_path")
            or resolved.get("global.video_path")
            or resolved.get("global.audio_path")
            or resolved.get("duplex_input")
            or resolved.get("input_path")
        )
        output_path = (
            resolved.get("global.duplex_output")
            or resolved.get("global.output_path")
            or resolved.get("duplex_output")
            or resolved.get("output_path")
        )
        if not input_path or not output_path:
            raise RuntimeError(
                "ZERO FALLBACK: offline duplex execution requires both input_path and output_path."
            )
        ref_audio = (
            resolved.get("global.ref_audio_path")
            or resolved.get("global.reference_audio")
            or resolved.get("ref_audio_path")
        )
        system_prompt = resolved.get("global.system_prompt") or resolved.get("system_prompt")
        overrides = resolved.get("global.duplex_overrides") or resolved.get("duplex_overrides")
        seed = resolved.get("global.seed") if "global.seed" in resolved else resolved.get("seed")
        result = self.duplex_runner().run_offline_duplex(
            input_path=str(input_path),
            output_path=str(output_path),
            ref_audio_path=str(ref_audio) if ref_audio else None,
            system_prompt=str(system_prompt) if system_prompt is not None else None,
            overrides=overrides,
            seed=seed,
        )
        resolved["global.duplex_result"] = result
        return resolved
