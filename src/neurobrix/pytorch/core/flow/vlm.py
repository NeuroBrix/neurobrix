"""
VLMEngine - Vision-Conditioned LLM Flow (image+text → text)

Handles models where an image is patch-encoded and fed as embeddings to an
autoregressive LLM decoder alongside text: GLM-4.1V, Qwen-VL lineage.

Pattern: vision_encoder(pixel_values, grid_thw) → merge with text embeds
         at the image-placeholder span → LLM(inputs_embeds, mrope
         position_ids) → text

The context holds the row of each token of the text and, at the places the prompt
keeps for them (core/flow/placed_prompt.py), the vectors of the image, the video
or the sound (vlm_placed.py) - what the vendor's masked_scatter writes there.

M-RoPE position_ids (the get_rope_index contract, re-implemented
NeuroBrix-internal per R34): positions have 3 planes [3, B, S]
(temporal/height/width). Text segments advance all three planes
sequentially from the running offset; an image segment of llm-grid
t×h×w (its patch grid with h,w divided by the merge size) gets
t/h/w meshgrid indices + the running offset; each following segment
starts at max(previous positions) + 1.

Second contract handled by the same engine - the STAGED-SPLICE chain
(MiniCPM-o class), detected data-driven from the vision graph's declared
inputs (input::all_pixel_values): vision tower → projection component →
LM whose modality splice is IN-GRAPH (bool-mask masked_scatter over
placeholder-token runs), with plain 1-D positions (no M-RoPE). See
_execute_staged_splice.

ZERO SEMANTIC: no model-name knowledge - everything reads topology.flow.vlm.
ZERO FALLBACK: missing schema fields raise.
"""

import os
import time
import os as _os_vlm
import torch
from typing import Any, Callable, Dict, List, Optional

from .prefilled_ids import StatesThePrefilledIds   # this branch's stored-ids method
from neurobrix.core.flow.base import register_flow, requests_speech, tts_template
from neurobrix.core.module.tokenizer.contract import facts_of   # every special id a decode reads (contract 2.3)
from neurobrix.pytorch.core.flow.base import TorchComponentFlowHandler   # its components' outputs read as torch tensors
from neurobrix.pytorch.core.flow.table_gather import TokenRows
from neurobrix import decode_progress, decode_stop
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.core.flow.shared_steps import VLMSteps, bind_inputs, keep_hidden_tap   # the steps both branches share
from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.flow.placed_prompt import (
    LM_CONFIG, SIGHT, placed_prompt, read_request)
from neurobrix.core.flow.reference_turn import reference_turn
from neurobrix.core.flow.sound_passes import MASKED, POSED, READERS, STAGED, WHOLE, form_of
from neurobrix.core.flow.three_planes import on_three_planes
from neurobrix.core.runtime.decode_bound import decode_bound
from neurobrix.core.module.sampling_contract import NoRepeatedRun
from neurobrix.core.runtime_values import max_tokens_of, window_bound   # a decode's bound: request, container, else the window
from neurobrix.core.runtime.lm_facts import head_component, lm_component, per_layer_token_table, token_table
from .logits_head import LogitsHead
from .vlm_placed import placed_vectors, sound_vectors, visual_vectors
from neurobrix.core.flow.shared_steps import effective_sampling as _effective_sampling   # both branches read the sampling alike
import logging
_log = logging.getLogger(__name__)


def _maybe_log_topk(logits, step: int) -> None:
    """NBX_DECODE_TOPK=<jsonl>: per-step top-4 logits + top-2 margin.

    The measuring tool for the greedy first-token flip class: at every
    cross-engine token divergence, the top-2 margin says near-tie
    (legitimate rank flip within numeric drift) vs large-margin flip
    (a real bug). Default-off diagnostic, NBX_DECODE_PROGRESS class;
    buffer-immune append per step. Mirrored in the triton vlm flow so
    engine records pair by (step) on identical inputs.
    """
    path = os.environ.get("NBX_DECODE_TOPK")
    if not path:
        return
    import json as _json
    _l = logits.reshape(-1).float()
    _top = torch.topk(_l, 4)
    vals = [float(x) for x in _top.values]
    rec = {"engine": "torch", "step": int(step),
           "ids": [int(i) for i in _top.indices],
           "vals": [round(v, 6) for v in vals],
           "margin12": round(vals[0] - vals[1], 6)}
    with open(path, "a", encoding="utf-8") as f:
        _json.dump(rec, f)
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


def _span_mask(steps, length: int, width: int, spans, device) -> torch.Tensor:
    """[1, length, width]: true on the rows of the run under way (`DecodeSteps`) the `spans` of the question take."""
    mask = torch.zeros(1, length, width, dtype=torch.bool, device=device)
    for lo, hi in steps.spans_here(spans):
        mask[0, lo:hi, :] = True
    return mask


class _ContextEmbedsBuffer:
    """Pre-allocated `[B, init_len + max_tokens, D]` buffer eliminating O(S^2) cat copies in decode.

    The torch twin of the triton flow's buffer: the context is written once into a buffer sized by the
    decode bound, each new token embed lands in its slice, and the LM reads a narrow view; the bytes it
    reads are the bytes a cat of the whole context would have built.
    """

    def __init__(self, initial: torch.Tensor, max_tokens: int) -> None:
        if int(max_tokens) < 0:
            raise ValueError(f"_ContextEmbedsBuffer max_tokens must be non-negative, got {max_tokens}")
        b, init_len, d = int(initial.shape[0]), int(initial.shape[1]), int(initial.shape[2])
        self._len = init_len
        self._cap = init_len + int(max_tokens)
        self._buf = torch.zeros(
            (b, self._cap, d), dtype=initial.dtype, device=initial.device
        )
        if init_len > 0:
            self._buf[:, :init_len, :] = initial

    @property
    def seq_len(self) -> int:
        return self._len

    def view(self) -> torch.Tensor:
        return self._buf.narrow(1, 0, self._len)

    def last(self) -> torch.Tensor:
        return self._buf.narrow(1, self._len - 1, 1)

    def append(self, token_embed: torch.Tensor) -> None:
        step = int(token_embed.shape[1])
        if self._len + step > self._cap:
            raise ValueError(
                f"_ContextEmbedsBuffer capacity {self._cap} exceeded by append of {step} at len {self._len}"
            )
        self._buf.narrow(1, self._len, step).copy_(token_embed)
        self._len += step


class _PerLayerRows:
    """The per-layer embedding rows of the context, one entry a forward, kept so a forward over the whole context reads
    them all again."""

    def __init__(self, read: Callable[[List[int]], torch.Tensor], pad_id: int) -> None:
        self._read = read                       # token ids -> their rows, [1, S, *per-layer shape]
        self.pad_id = pad_id
        self._history: List[torch.Tensor] = []

    def append(self, tok_ids: List[int]) -> None:
        self._history.append(self._read(tok_ids))

    def feed(self, steps) -> torch.Tensor:
        """The rows of the run under way (`DecodeSteps`): the last entry's when it runs one token, else every row so far,
        or the chunk's own of them."""
        if steps.one_token:
            return self._history[-1]
        return steps.feed(torch.cat(self._history, dim=1) if len(self._history) > 1 else self._history[0], None)


@register_flow("vlm")
class VLMEngine(StatesThePrefilledIds, VLMSteps, TorchComponentFlowHandler):
    """Vision-conditioned LLM: encode image → merge embeds → decode text.

    topology.flow.vlm: the request's variables (image_variable, prompt_variable), the components of each sense
    (vision_component, audio_component and their projections) and the order of the turn (prompt_order).
    topology.flow.generation: {lm_component, head_component}
    """

    # ─── main ────────────────────────────────────────────────────────────

    def _dispatch_alt_vlm_contract(self, vlm: Dict[str, Any], lm_name: str) -> Optional[Dict[str, Any]]:
        """The outputs of the flow whose graphs splice the vectors themselves, or read them at stated patches; None for
        a language model handed its whole context."""
        def tensors(component: str) -> Dict[str, Any]:
            return self.ctx.executors[component]._dag["tensors"]
        form = form_of(vlm, lm_name, tensors, self.ctx.pkg.cache_path)
        if form == STAGED:
            return self._execute_staged_splice(vlm)
        if form == MASKED:
            return self._execute_mrope_masked_splice(vlm)
        return self._execute_patch_pos_ple_vlm(vlm, tensors(lm_name)) if form == POSED else None

    def _context_of(self, turn, embed, vectors: Dict[str, torch.Tensor], device, dtype) -> torch.Tensor:
        """The context [1, S, width] of `turn`: the row of each token of the text (`embed`), and at the places of a
        sense the `vectors` [1, N, width] of that sense."""
        parts = [embed(turn.ids[start:end]) if sense == "text"
                 else vectors[sense][:, start:end].to(device=device, dtype=dtype) for sense, start, end in turn.pieces()]
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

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
            raise RuntimeError("ZERO FALLBACK: vlm flow requires topology.flow.vlm.")
        defaults, resolved = self.ctx.pkg.defaults, self.ctx.variable_resolver.resolved

        if resolved.get("global.duplex") or resolved.get("duplex"):
            return self._execute_offline_duplex(resolved)

        lm_name, token_rows, logits_of = self._decoder()
        alt = self._dispatch_alt_vlm_contract(vlm, lm_name)
        if alt is not None:
            return alt

        dtype = self.ctx.compute_dtype(lm_name)      # the decoder's context; a tower is fed at its own
        device = self.ctx.primary_device

        # ── Step 1: the request (its images or videos, or its sounds, in its turns; or the text alone) ──
        request = read_request(self.ctx, vlm)

        # ── DeepStack detection (data-driven from the LM graph spec) ──
        # A Qwen3-VL/omni-lineage LM graph declares visual_pos_masks +
        # deepstack_visual_embeds.N as inputs: the vision encoder's
        # multi-scale features are injected into the first N decoder
        # layers via bool-mask indexing. Read the DAG input spec - no
        # family/model branch (R15); GLM-class graphs (no such inputs)
        # keep the legacy path bit-for-bit.
        lm_exec = self.ctx.executors.get(lm_name)
        _dag_tensors = (getattr(lm_exec, "_dag", None) or {}).get("tensors", {})
        has_deepstack = "input::visual_pos_masks" in _dag_tensors
        ds_input_names = sorted(
            (tid[len("input::"):] for tid in _dag_tensors
             if tid.startswith("input::deepstack_visual_embeds.")),
            key=lambda n: int(n.rsplit(".", 1)[1]))
        if has_deepstack and not ds_input_names:
            raise RuntimeError(
                "ZERO FALLBACK: LM graph declares visual_pos_masks but no "
                "deepstack_visual_embeds.N inputs - inconsistent container graph.")

        # ── Step 2: the vectors of the images, the videos or the sounds, and the prompt that holds their places ──
        vectors: Dict[str, torch.Tensor] = {}
        deepstack_embeds: List[torch.Tensor] = []
        if request.visuals:
            seen = visual_vectors(self, vlm, request.visuals, len(ds_input_names))
            vectors[SIGHT] = seen.main
            deepstack_embeds = [level.to(device=device, dtype=dtype) for level in seen.levels]
        heard, counts = sound_vectors(self, vlm, request.sounds, READERS[WHOLE]) if request.sounds else (None, [])
        if heard is not None:
            vectors["audio"] = heard
        turn = placed_prompt(self.ctx, vlm, request.messages, request.visuals, counts)

        # ── Step 4: LM decode with merged embeds + mrope positions ──
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > refusal - core/module/sampling_contract.resolve_sampling).
        from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler, sample_next_id
        from neurobrix.core.module.sampling_contract import sampler_config
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "vlm (compiled)"))
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "vlm (compiled)").require("eos_token_id")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple))
                      else [eos_token_id])

        # Sampling-parameter contract: the sampler implements temperature, top-k, top-p and the repetition penalty;
        # anything else configured (min_p) is refused when asked, reported when inherited (core/module/sampling_contract).
        from neurobrix.core.module.sampling_contract import (
            enforce_sampling_support, SAMPLER_IMPLEMENTS)
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support(
            "vlm (compiled)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)

        # Declared-MoE fusion (mirror of the AR flow's setup - the Stage-1
        # wall-5 class: without it only the build-fired experts of a
        # 128-expert MoE run and the logits go near-uniform ⇒ degenerate
        # single-token repetition; proven again on the first vlm-path run).
        self._configure_moe(self.ctx.pkg.defaults, lm_exec)
        # The MoE is declared first: the load reads the graph that runs (an expert-files plan reads the routed
        # experts off the FUSED graph - Qwen3-Omni on unified memory, 2026-10-14).
        self._ensure_weights_loaded(lm_name)

        def _embed(tok_ids: List[int]) -> torch.Tensor:
            return token_rows([tok_ids], device=device, dtype=dtype)

        context_embeds = self._context_of(turn, _embed, vectors, device, dtype)
        # The bound: the request's global.max_tokens, else the container's max_tokens; a null (the creator fixes no
        # number, contract 2.7.3, amendment 15) is the window the prompt leaves.
        max_tokens = decode_bound(max_tokens_of(
            resolved, defaults, open_bound=lambda: window_bound(defaults, len(turn.ids), plan=self.ctx.plan, active_window=resolved.get("global.active_window"))))

        # The positions take the form the LM graph declares (rank 2: one
        # index per token over the whole context; rank 3: the M-RoPE planes).
        _pos_rank = self._lm_position_rank(_dag_tensors)
        if _pos_rank == 3:
            held, next_pos = on_three_planes(turn.segments())
            base_positions = torch.from_numpy(held).to(device)
        else:
            next_pos = int(context_embeds.shape[1])
            base_positions = torch.arange(next_pos, dtype=torch.long, device=device).view(1, -1)

        _log.debug(f"   [{lm_name}] Generating (max={max_tokens}, "
                   f"context={context_embeds.shape[1]})...")
        start = time.perf_counter()
        generated_ids: List[int] = []

        if not request.visuals:
            # Audio (and any non-visual) requests on a DeepStack graph
            # feed the empty-stub form: all-False mask + zero-length
            # embeds - the injection ops become exact no-ops (the vendor
            # `is None` skip; visual_pos_masks is the IMAGE mask only).
            _h_ds = context_embeds.shape[2]
            deepstack_embeds = [
                torch.zeros(0, _h_ds, dtype=context_embeds.dtype,
                            device=device)
                for _ in ds_input_names]
        from neurobrix.core.flow.decoder_cache import DecodeSteps, KeptRows, open_decoder_cache
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        # The tap rows of every position the LM has run, kept as each forward happens (the speech leg reads
        # the whole context, and a cached step covers one position): the prefill's rows, then one row per
        # cached step, in position order.
        _tap_rows = KeptRows()
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)
        for step in range(max_tokens):
            n_gen = len(generated_ids)
            if n_gen:
                gen_pos = torch.arange(next_pos, next_pos + n_gen, dtype=torch.long, device=device)
                gen_pos = (gen_pos.view(1, 1, -1).expand(3, 1, -1) if _pos_rank == 3
                           else gen_pos.view(1, -1))
                position_ids = torch.cat([base_positions, gen_pos], dim=-1)
            else:
                position_ids = base_positions

            # One pass, or the chunks of a question longer than the cache's share of the card (`DecodeSteps.passes`).
            for _ in _steps.passes(_ctx_buf.seq_len):
                # A cached step hands the LM the one new token at its absolute position; the prefill
                # (and the recompute oracle) the whole context - core/flow/decoder_cache.DecodeSteps.
                feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
                feed_positions = _steps.feed(position_ids, position_ids[..., -1:], axis=position_ids.ndim - 1)
                if _os_vlm.environ.get("NBX_DEBUG") == "1":
                    _log.debug(f"[vlm] handing the LM inputs_embeds {tuple(feed_embeds.shape)} "
                               f"position_ids {tuple(feed_positions.shape)} (step {step})")
                bind_inputs(resolved, inputs_embeds=feed_embeds, position_ids=feed_positions)
                if has_deepstack:
                    # visual_pos_masks travels in the wrapper's expanded
                    # [B, S, H] masked_scatter form (the graph reduces it via
                    # [..., 0]). True exactly over the IMAGE span (all-False
                    # for audio requests); generated tokens extend the mask
                    # with False, so the per-step full re-forward matches
                    # vendor semantics (deepstack adds only at visual
                    # positions).
                    _s = feed_embeds.shape[1]
                    _mask2d = torch.zeros(1, _s, dtype=torch.bool, device=device)
                    for _lo, _hi in _steps.spans_here(turn.spans("image", "video")):
                        _mask2d[0, _lo:_hi] = True
                    # Mask RANK follows the graph's declared input: the omni
                    # wrapper takes the expanded [B, S, H] masked_scatter form,
                    # the Qwen3-VL-MoE text model indexes with a flat [B, S]
                    # mask. Read the contract, never assume it.
                    _mask_rank = len(_dag_tensors["input::visual_pos_masks"]["shape"])
                    _mask_in = (_mask2d if _mask_rank == 2
                                else _mask2d.unsqueeze(-1).expand(
                                    -1, -1, context_embeds.shape[2]).contiguous())
                    bind_inputs(resolved, visual_pos_masks=_mask_in)
                    for _i, _t in enumerate(deepstack_embeds):
                        _here = _steps.rows_here(_t, turn.spans("image", "video"))
                        _t = _t[:0] if _here is None else _here   # no visual row lands in a decoded token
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
            if step == 0 and os.environ.get("NBX_DEBUG"):
                _l = logits.reshape(-1).float()
                _top = torch.topk(_l, 5)
                _ds_norms = [round(float(t.float().norm()), 3)
                             for t in deepstack_embeds]
                _log.debug(f"   [vlm-diag] context_norm="
                           f"{float(context_embeds.float().norm()):.4f} "
                           f"hidden_norm={float(output.float().norm()):.4f} "
                           f"ds_norms={_ds_norms} "
                           f"pos_head={position_ids[..., :3].tolist()} "
                           f"top5_ids={_top.indices.tolist()} "
                           f"top5_logits={[round(float(x), 3) for x in _top.values]}")
            next_token = sample_next_id(sampler, logits, generated_ids, constraint=self.ctx.constraint)
            generated_ids.append(next_token)
            # In-process per-token event (same site as the autoregressive
            # generators): feeds the daemon's streaming RPC for real TTFT.
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            _ctx_buf.append(_embed([next_token]).to(device=device))

        elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in {elapsed:.0f}ms")
        self._lm_generated(lm_name, generated_ids)

        # ── Generative-speech leg (P-OMNI-GEN §1) ──
        # Activates on the request mode + the container's declared
        # contract (topology.flow.speech) - data only, no model names.
        # Runs BEFORE the LM unload: the leg reads the thinker embed
        # weight and the hidden_tap rows kept from each forward.
        if requests_speech(resolved.get("global.mode")):
            if not self.ctx.pkg.topology.get("flow", {}).get("speech"):
                raise RuntimeError(
                    "ZERO FALLBACK: --mode audio on a build without "
                    "topology.flow.speech (P-OMNI-GEN speech leg).")
            _tap = _joined_tap(_tap_rows, torch.cat)
            from neurobrix.pytorch.core.flow.speech import SpeechLeg
            SpeechLeg(self).run({
                "prompt": turn,
                "generated_ids": generated_ids,
                "context_embeds": _ctx_buf.view(),
                "hidden_tap": _tap,
            })

        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        # ── Step 5: decode tokens to text ──
        self._postprocess_reply_text()
        return self._resolved_with_the_prefilled_ids(turn.ids)

    # ─── staged-splice contract (MiniCPM-o class) ────────────────────────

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
        from neurobrix.pytorch.core.flow.speech_cfm import SpeechCFMLeg
        SpeechCFMLeg(self).run({
            "full_ids": list(ids) + list(generated_ids),
            "lm_hidden": kept_rows.joined(torch.cat),
            **extra,
        })

    def _talk(self, text: str, condition: Optional[torch.Tensor]) -> None:
        """The talker leg of a whole prompt says `text`, conditioned on `condition` [1, S, width] or on nothing."""
        from neurobrix.pytorch.core.flow.speech_talker import TalkerLeg
        TalkerLeg(self).run({"text": text, "condition": condition, "device": self.ctx.primary_device})

    def _posed(self, turn, embed, seen: Optional[torch.Tensor], heard: Optional[torch.Tensor], device, dtype) -> torch.Tensor:
        """The question [1, S, width] with the vectors [n, width] `seen` and `heard` at their places, in fp32."""
        vectors = {sense: rows[None] for sense, rows in ((SIGHT, seen), ("audio", heard)) if rows is not None}
        return self._context_of(turn, embed, vectors, device, dtype).float()

    def _let_the_decoder_go(self) -> None:
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_component(self.ctx.pkg.topology))
            release_flow_memory(self.ctx.primary_device)

    def _execute_staged_splice(self, vlm: Dict[str, Any]) -> Dict[str, Any]:
        """Staged VLM contract: vision tower → projection chain, audio
        tower → projection chain, LM with IN-GRAPH bool-mask splice.

        Grounded on the MiniCPM-o-4_5 build (first consumer) - graph
        input contracts read from the built DAGs:
          vpm(all_pixel_values [1,N,588] , patch_attention_mask [1,1,N]
              bool, tgt_sizes [[gh,gw]] int32) → [1, N, 1152]
          resampler(x [1,N,1152], tgt_sizes) → [1, 64, 4096]
          apm(input_features [1,80,L], attention_mask [1,1,S,S] additive
              chunked, S=(L-1)//2+1) → [1, S, 1024]
          audio_projection_layer(audio_features [1,S,1024]) →
              [1, (S-pool)//pool+1, 4096] (avg-pool in-graph)
          llm.model(inputs_embeds [B,S,4096], position_ids [B,S] int64
              (plain 1-D - no M-RoPE), visual_pos_masks /
              audio_pos_masks [B,S,4096] bool expanded,
              vision_hidden_states / audio_hidden_states [n,4096]
              flattened) → hidden → llm.lm_head.

        One modality per request (an image or a video, or a sound) plus the text alone; a sense the request does not
        carry feeds an all-False mask and one zero source row (masked_scatter consumes no row, and the graph keeps its
        n >= 1 symbol constraint).
        """
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved
        device = self.ctx.primary_device

        lm_name, token_rows, logits_of = self._decoder()
        dtype = self.ctx.compute_dtype(lm_name)      # the decoder's context; a tower is fed at its own

        # Positions discriminator (data-driven, the mandate's gate): the
        # staged builder emits plain [B, S] positions; an M-RoPE LM graph
        # declares rank-3 position_ids and needs its own builder.
        lm_exec = self.ctx.executors.get(lm_name)
        _lm_tensors = (getattr(lm_exec, "_dag", None) or {}).get("tensors", {})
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
            vis_src = visual_vectors(self, vlm, request.visuals).main.to(device=device, dtype=dtype)
            vis_src = vis_src.reshape(-1, vis_src.shape[-1])
        sounds = [*([] if voice is None else voice.sounds), *request.sounds]
        heard, counts = sound_vectors(self, vlm, sounds, READERS[STAGED]) if sounds else (None, [])
        if heard is not None:
            aud_src = heard.reshape(-1, heard.shape[-1]).to(device=device, dtype=dtype)
        turn = placed_prompt(self.ctx, vlm, request.messages, request.visuals, counts, voice)

        # ── Stage 3: LM decode (full re-forward, in-graph splice) ──
        # The bound: the request's global.max_tokens, else the container's max_tokens; a null (the creator fixes no
        # number, contract 2.7.3, amendment 15) is the window the prompt leaves.
        max_tokens = decode_bound(max_tokens_of(
            resolved, defaults, open_bound=lambda: window_bound(defaults, len(turn.ids), plan=self.ctx.plan, active_window=resolved.get("global.active_window"))))
        # The decode's sampler: the branch's one CombinedSampler, its parameters resolved the one way (request >
        # container > refusal - core/module/sampling_contract.resolve_sampling).
        from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler, sample_next_id
        from neurobrix.core.module.sampling_contract import sampler_config
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "vlm (compiled)"))
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "vlm (compiled)").require("eos_token_id")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple))
                      else [eos_token_id])

        # Sampling-parameter contract: the sampler implements temperature, top-k, top-p and the repetition penalty;
        # anything else configured (min_p) is refused when asked, reported when inherited (core/module/sampling_contract).
        from neurobrix.core.module.sampling_contract import (
            enforce_sampling_support, SAMPLER_IMPLEMENTS)
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support(
            "vlm (compiled)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)

        # Declared-MoE fusion mirror (data-driven; no-op on dense builds).
        self._configure_moe(defaults, lm_exec)
        # The MoE is declared first: the load reads the graph that runs (an expert-files plan reads the routed
        # experts off the FUSED graph - Qwen3-Omni on unified memory, 2026-10-14).
        self._ensure_weights_loaded(lm_name)

        def _embed(tok_ids: List[int]) -> torch.Tensor:
            return token_rows([tok_ids], device=device, dtype=dtype)

        # The speech contract's tts template (`core.flow.base.tts_template`): the tts-bos marker ends the assistant
        # prefix on a request for speech or carrying audio, and a text answer to audio ends at the tts-eos marker.
        _tts_tail, _tts_stops = tts_template(self.ctx.pkg.topology.get("flow", {}).get("speech") or {},
                                             resolved.get("global.mode"), None if aud_src is None else "audio")
        ids = [*turn.ids, *_tts_tail]
        eos_ids |= _tts_stops

        # The placeholder rows of the context embedding are overwritten
        # IN-GRAPH by masked_scatter - the vendor embeds the full ids
        # (placeholders included) and scatters over them.
        context_embeds = _embed(ids)
        hidden_size = context_embeds.shape[2]
        _zero_stub = torch.zeros(1, hidden_size, dtype=dtype, device=device)
        vis_src = _zero_stub if vis_src is None else vis_src
        aud_src = _zero_stub if aud_src is None else aud_src

        _log.debug(f"   [{lm_name}] Generating (max={max_tokens}, "
                   f"context={context_embeds.shape[1]})...")
        start = time.perf_counter()
        generated_ids: List[int] = []
        from neurobrix.core.flow.decoder_cache import DecodeSteps, KeptRows, open_decoder_cache
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        # The hidden rows of every position the LM has run, kept as each forward happens (the speech leg
        # reads the whole tts span, and a cached step covers one position): the prefill's rows, then one
        # row per cached step, in position order.
        _kept_rows = KeptRows()
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)
        for step in range(max_tokens):
            S = _ctx_buf.seq_len
            # One pass, or the chunks of a question longer than the cache's share of the card (`DecodeSteps.passes`).
            for _first, _past in _steps.passes(S):
                # A cached step hands the LM the one new token at its absolute position S - 1, no
                # modal span in it; the prefill (and the recompute oracle) the whole context.
                feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
                _s = feed_embeds.shape[1]
                vis_mask = _span_mask(_steps, _s, hidden_size, turn.spans("image", "video"), device)
                aud_mask = _span_mask(_steps, _s, hidden_size, turn.spans("audio"), device)
                position_ids = torch.arange(
                    _first, _past, dtype=torch.long, device=device).view(1, -1)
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
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            _ctx_buf.append(_embed([next_token]))

        elapsed = (time.perf_counter() - start) * 1000
        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens "
                   f"in {elapsed:.0f}ms")
        self._lm_generated(lm_name, generated_ids)

        # ── Generative-speech leg, CFM class (P-OMNI-GEN model 3/3) ──
        # Activates on the request mode + the container's declared
        # contract; the condition_type key dispatches the leg VARIANT
        # (hidden_text_merge = additive last-hidden merge + token2wav
        # CFM) - data only, no model names. `_kept_rows` are the
        # hidden rows kept from each forward (prefill + one per cached
        # step), concatenated to [1, S, H]: causal ⇒ row p equals
        # the vendor's per-step hidden for the token at p.
        self._run_cfm_speech_leg(_kept_rows, ids, generated_ids, device=device)

        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)

        self._postprocess_reply_text()
        return self._resolved_with_the_prefilled_ids(ids)

    # ─── M-RoPE masked-splice contract (bailingmm class) ─────────────────

    def _translate_image_gen_turn(self, vlm, defaults, request, counts, lm_name, _embed, logits_of, eos_ids, hidden_size, _zero_stub, device, turn):
        from neurobrix.core.flow.image_gen import prompt_translation_spec, translate_messages_text
        from neurobrix.pytorch.core.runtime.executor import release_decoder_kv_on_executor
        release_decoder_kv_on_executor(self.ctx.executors.get(lm_name))
        resolved = self.ctx.variable_resolver.resolved
        spec = prompt_translation_spec(defaults)
        def _translate_one(tr_prompt: str) -> str:
            tr_turn = placed_prompt(self.ctx, vlm, [{"role": "user", "content": tr_prompt}], (), [])
            tr_held, tr_next = on_three_planes(tr_turn.segments())
            tr_base = torch.from_numpy(tr_held).to(device)
            tr_gen: List[int] = []
            tr_buf = _ContextEmbedsBuffer(_embed(list(tr_turn.ids)), spec["limit"])
            for _ in range(spec["limit"]):
                ng = len(tr_gen)
                pos = (torch.cat([tr_base, torch.arange(tr_next, tr_next + ng, dtype=torch.long, device=device).view(1, 1, -1).expand(3, 1, -1)], dim=2)
                       if ng else tr_base)
                fe = tr_buf.view()
                zmask = torch.zeros(1, fe.shape[1], hidden_size, dtype=torch.bool, device=device)
                for k, v in (("inputs_embeds", fe), ("position_ids", pos), ("image_pos_masks", zmask),
                             ("audio_pos_masks", zmask), ("image_embeds", _zero_stub), ("audio_embeds", _zero_stub)):
                    resolved[k] = resolved[f"global.{k}"] = v
                self._execute_component(lm_name, "forward", None)
                tok = int(logits_of(self._get_component_output(lm_name)[:, -1:, :])[0, -1, :].argmax().item())
                if tok in eos_ids:
                    break
                tr_gen.append(tok)
                tr_buf.append(_embed([tok]))
            return self.ctx.modules["tokenizer"].decode(tr_gen, skip_special_tokens=True)
        new_msgs = translate_messages_text(request.messages, spec, _translate_one)
        return placed_prompt(self.ctx, vlm, new_msgs, request.visuals, counts) if new_msgs != request.messages else turn

    def _run_image_gen_splice(self, vlm, defaults, request, counts, lm_name, lm_cfg, _embed, logits_of, eos_ids, hidden_size, img_embeds, aud_src, _zero_stub, dtype, device, turn):
        resolved = self.ctx.variable_resolver.resolved
        ig_c = self.ctx.pkg.topology.get("flow", {}).get("image_gen")
        if not ig_c:
            raise RuntimeError("ZERO FALLBACK: --mode image on a build without topology.flow.image_gen (P-OMNI-GEN image leg).")
        from neurobrix.core.flow.image_gen import build_image_gen_spans, require as _ig_req
        from neurobrix.pytorch.core.flow.image_gen import ImageGenLeg
        _scales = [int(s) for s in _ig_req(ig_c, "img_gen_scales", "condition layout")]
        _ptok, _stok, _etok = (read_fact(lm_cfg, f"image{_n}_token_id", where=LM_CONFIG, kind=int) for _n in ("", "_start", "_end"))
        _qtp = str(_ig_req(ig_c, "query_tokens_constant", "query tokens"))
        from neurobrix.pytorch.core.runtime.executor import release_decoder_kv_on_executor
        release_decoder_kv_on_executor(self.ctx.executors.get(lm_name))
        if resolved.get("global.translate_prompt"):
            turn = self._translate_image_gen_turn(vlm, defaults, request, counts, lm_name, _embed, logits_of, eos_ids, hidden_size, _zero_stub, device, turn)
        _gen_ids, _gen_pos, _segments = build_image_gen_spans(turn.ids, turn, _scales, _ptok, _stok, _etok)
        _ctx_ig = _embed(_gen_ids)
        _S_ig, _leg = int(_ctx_ig.shape[1]), ImageGenLeg(self)
        _qts = _leg._load_query_tokens()
        try:
            _q_embeds = torch.cat([_qts[f"{_qtp}.{_s}x{_s}"].to(device=device, dtype=dtype) for _s in _scales], dim=0)
        except KeyError as _ke:
            raise RuntimeError(f"ZERO FALLBACK: query-token constant {_ke} absent from the container asset.") from _ke
        _img_src_ig = torch.cat([img_embeds, _q_embeds], dim=0) if img_embeds is not None else _q_embeds
        _m2d = torch.zeros(1, _S_ig, dtype=torch.bool, device=device)
        for _lo, _hi in turn.spans("image", "video"):
            _m2d[0, _lo:_hi] = True
        _m2d[0, torch.tensor(_gen_pos, device=device)] = True
        _img_mask_ig = _m2d.unsqueeze(-1).expand(-1, -1, hidden_size).contiguous()
        _aud_mask_ig = torch.zeros(1, _S_ig, hidden_size, dtype=torch.bool, device=device)
        _pos_ig = torch.from_numpy(on_three_planes(_segments).held).to(device)
        for _k, _v in (("inputs_embeds", _ctx_ig), ("position_ids", _pos_ig), ("image_pos_masks", _img_mask_ig),
                       ("audio_pos_masks", _aud_mask_ig), ("image_embeds", _img_src_ig), ("audio_embeds", aud_src)):
            resolved[_k] = resolved[f"global.{_k}"] = _v
        self._execute_component(lm_name, "forward", None)
        _lm_out = self._get_component_output(lm_name)
        if _lm_out is None:
            raise RuntimeError("ZERO FALLBACK: the condition LM produced no output on the image-gen encoder pass.")
        _last_s = _scales[-1]
        _last_pos0 = _gen_pos[-_last_s * _last_s]
        _gen_hidden = _lm_out[:, _last_pos0:_last_pos0 + _last_s * _last_s].to(dtype)
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(self.ctx.primary_device)
        _leg.run({"gen_hidden": _gen_hidden, "device": device})
        return self._resolved_with_the_prefilled_ids(_gen_ids)

    def _execute_mrope_masked_splice(self, vlm: Dict[str, Any]) -> Dict[str, Any]:
        """Third staged contract: two projection chains, TWO in-graph
        modality mask/embed pairs, 3-D M-RoPE positions.

        Grounded on the Ming-Lite-Omni-1.5 build (first consumer) - the
        built DAG contracts, quoted from the graphs:

          vision(hidden_states [n_patch, C*Tp*P*P], grid_thw [1, 3])
              -> [t*(h/2)*(w/2), vision_out_hidden]
          linear_proj(image_embeds [n, vision_out_hidden])
              -> [n, H]                     (in-graph F.normalize)
          audio(x [1, T_mel, n_mels])
              -> [1, (T_mel-1)//2+1, d_audio]
          linear_proj_audio(audio_feats [1, L1, d_audio])
              -> [1, (L1-1)//2+1, H]        (ds conv k3 s2 + in-graph
                                             F.normalize)
          model.model(inputs_embeds [B, S, H],
                      position_ids [3, B, S] int64,
                      image_pos_masks / audio_pos_masks [B, S, H] bool,
                      image_embeds / audio_embeds [n, H])
              -> hidden -> lm_head

        The LM graph's first two ops are
        `masked_scatter(inputs_embeds, image_pos_masks, image_embeds)`
        then the same for audio, and `select(mask, dim=2, index=0)`
        rebuilds the [B, S] router masks that gate the per-modality MoE
        gates - so the expanded [B, S, H] mask form is the contract, not
        a convenience. Absent modalities feed an all-False mask plus ONE
        zero source row (masked_scatter consumes zero rows - inert, and
        it keeps the graph's n >= 1 symbol constraint), exactly the
        deepstack/staged stub pattern.

        Positions follow the vendor get_rope_index: text runs advance the
        three planes together from the running offset, a visual run gets
        the t/h/w meshgrid of the llm grid (h, w divided by
        spatial_merge_size, no temporal scaling - the vendor calls
        get_rope_index without second_per_grid_ts), audio runs are
        text-like on all three planes, and every run starts at
        max(previous) + 1. The [16, 24, 24] section split is applied
        IN-GRAPH by the built rotary; the flow only supplies positions.

        ZERO FALLBACK: every id, token count and template comes from the
        topology / the request; a missing one raises by name.
        """
        if self._says_the_prompt():
            return self._resolved_with_the_prefilled_ids([])
        talks = self._talks()
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved
        device = self.ctx.primary_device

        lm_name, token_rows, logits_of = self._decoder()
        dtype = self.ctx.compute_dtype(lm_name)      # the decoder's context; a tower is fed at its own

        lm_exec = self.ctx.executors.get(lm_name)
        lm_tensors = (getattr(lm_exec, "_dag", None) or {}).get("tensors", {})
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
            img_embeds = visual_vectors(self, vlm, request.visuals).main.to(device=device, dtype=dtype)
            img_embeds = img_embeds.reshape(-1, img_embeds.shape[-1])
        heard, counts = sound_vectors(self, vlm, request.sounds, READERS[MASKED]) if request.sounds else (None, [])
        if heard is not None:
            aud_embeds = heard.to(device=device, dtype=dtype)
            aud_embeds = aud_embeds.reshape(-1, aud_embeds.shape[-1])
        turn = placed_prompt(self.ctx, vlm, request.messages, request.visuals, counts)
        ids = turn.ids

        # ── Stage 3: LM decode (full re-forward, in-graph splice) ──
        # The bound: the request's global.max_tokens, else the container's max_tokens; a null (the creator fixes no
        # number, contract 2.7.3, amendment 15) is the window the prompt leaves.
        max_tokens = decode_bound(max_tokens_of(
            resolved, defaults, open_bound=lambda: window_bound(defaults, len(ids), plan=self.ctx.plan, active_window=resolved.get("global.active_window"))))
        from neurobrix.pytorch.core.module.autoregressive.samplers import sample_next_id
        sampler = self._request_sampler(defaults)
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "vlm (compiled)").require("eos_token_id")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple))
                      else [eos_token_id])

        # Declared-MoE fusion (data-driven; no-op on dense builds) - same
        # call as every other branch of this engine.
        lm_cfg = self._configure_moe(defaults, lm_exec)
        # The MoE is declared first: the load reads the graph that runs (an expert-files plan reads the routed
        # experts off the FUSED graph - Qwen3-Omni on unified memory, 2026-10-14).
        self._ensure_weights_loaded(lm_name)

        def _embed(tok_ids: List[int]) -> torch.Tensor:
            return token_rows([tok_ids], device=device, dtype=dtype)

        # Placeholder rows are overwritten IN-GRAPH by masked_scatter -
        # the context embeds the full ids, placeholders included.
        context_embeds = _embed(ids)
        hidden_size = int(context_embeds.shape[2])
        _zero_stub = torch.zeros(1, hidden_size, dtype=dtype, device=device)
        img_src = img_embeds if img_embeds is not None else _zero_stub
        aud_src = aud_embeds if aud_embeds is not None else _zero_stub

        # ── Generative-image leg (P-OMNI-GEN model 2/3) ──
        # --mode image on a build declaring topology.flow.image_gen:
        # the condition rides THE SPLICE CONTRACT ITSELF - per-scale
        # gen spans [start, patch×s², end] append to the ids, the
        # QUERY-TOKEN CONSTANTS enter as image_embeds (the graph's
        # masked_scatter splices them - the vendor
        # get_condition_embeds path verbatim), positions extend with
        # per-scale visual strips (grid rows [1, 2, s·s·2] → llm
        # 1×1×s²), ONE encoder pass replaces the decode, and the
        # diffusion leg (connector → FlowMatchEuler + 2-chunk CFG →
        # vae) produces the image.
        if str(resolved.get("global.mode") or "") == "image":
            return self._run_image_gen_splice(vlm, defaults, request, counts, lm_name, lm_cfg, _embed, logits_of, eos_ids, hidden_size, img_embeds, aud_src, _zero_stub, dtype, device, turn)

        held, next_pos = on_three_planes(turn.segments())
        base_positions = torch.from_numpy(held).to(device)

        _log.debug(f"   [{lm_name}] Generating (max={max_tokens}, "
                   f"context={context_embeds.shape[1]})...")
        start = time.perf_counter()
        generated_ids: List[int] = []
        from neurobrix.core.flow.decoder_cache import DecodeSteps, KeptRows, open_decoder_cache
        _steps = DecodeSteps(open_decoder_cache(self.ctx, lm_name, max_tokens))
        _ctx_buf = _ContextEmbedsBuffer(context_embeds, max_tokens)
        _runs, _question_rows = NoRepeatedRun(defaults, ids, "vlm (compiled)"), KeptRows()
        for _step in range(max_tokens):
            n_gen = len(generated_ids)
            if n_gen:
                gen_pos = torch.arange(next_pos, next_pos + n_gen,
                                       dtype=torch.long, device=device)\
                    .view(1, 1, -1).expand(3, 1, -1)
                position_ids = torch.cat([base_positions, gen_pos], dim=2)
            else:
                position_ids = base_positions
            # One pass, or the chunks of a question longer than the cache's share of the card (`DecodeSteps.passes`).
            for _ in _steps.passes(_ctx_buf.seq_len):
                # A cached step hands the LM the one new token at its absolute position, no modal span
                # in it; the prefill (and the recompute oracle) the whole context.
                feed_embeds = _steps.feed(_ctx_buf.view(), _ctx_buf.last())
                feed_positions = _steps.feed(position_ids, position_ids[..., -1:], axis=position_ids.ndim - 1)
                _s = feed_embeds.shape[1]
                img_mask = _span_mask(_steps, _s, hidden_size, turn.spans("image", "video"), device)
                aud_mask = _span_mask(_steps, _s, hidden_size, turn.spans("audio"), device)
                bind_inputs(resolved, **{
                    "inputs_embeds": feed_embeds,
                    "position_ids": feed_positions,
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
            # The stop seam (Studio request 3, decode_stop): ends the decode
            # here as if its length were reached. stdlib-only (R33).
            _stop = next_token not in eos_ids and decode_stop.requested(len(generated_ids))
            decode_progress.emit(len(generated_ids) - 1, len(generated_ids),
                                 int(next_token), next_token in eos_ids or _stop)
            if next_token in eos_ids or _stop:
                break
            _ctx_buf.append(_embed([next_token]))

        _log.debug(f"   [{lm_name}] Generated {len(generated_ids)} tokens in "
                   f"{(time.perf_counter() - start) * 1000:.0f}ms")
        self._lm_generated(lm_name, generated_ids)

        if talks:
            self._say_the_answer(self._posed(turn, _embed, img_embeds, aud_embeds, device, dtype),
                                 _question_rows.joined(torch.cat).float().to(device), generated_ids)
        else:
            self._let_the_decoder_go()

        self._postprocess_reply_text()
        return self._resolved_with_the_prefilled_ids(ids)

    # ─── helpers (mirrors of audio_llm) ──────────────────────────────────

    def _decoder(self):
        """(the language model, its token rows, its logits) as the container declares them (`lm_facts`)."""
        topology = self.ctx.pkg.topology
        lm_name = lm_component(topology)
        return (lm_name, TokenRows(self.ctx, self._ensure_weights_loaded, token_table(topology, lm_name)),
                LogitsHead(self.ctx, self._ensure_weights_loaded, head_component(topology)))

    def _request_sampler(self, defaults: Dict[str, Any]):
        """The sampler of the request, its settings read from the request then the container; a setting this decode does not
        implement is refused by name."""
        from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler
        from neurobrix.core.module.sampling_contract import (
            sampler_config, enforce_sampling_support, SAMPLER_IMPLEMENTS,
        )
        sampler = CombinedSampler(sampler_config(self.ctx.variable_resolver, defaults, "vlm (compiled)"))
        _samp_cfg, _samp_explicit = _effective_sampling(self.ctx, defaults)
        enforce_sampling_support("vlm (compiled)", SAMPLER_IMPLEMENTS, _samp_cfg, explicit=_samp_explicit)
        return sampler

    def _per_layer_rows(self, lm_name: str, lm_tensors: Dict[str, Any], device, dtype) -> Optional[_PerLayerRows]:
        """The rows every layer of the decoder reads beside its embeddings, from the container's per-layer token table;
        None when it declares none."""
        ple_table = per_layer_token_table(self.ctx.pkg.topology, lm_name)
        if ple_table is None:
            return None
        ple_rows = TokenRows(self.ctx, self._ensure_weights_loaded, ple_table)
        ple_pad = facts_of(self.ctx.modules.get("tokenizer"), "vlm (compiled)").require_one("pad_token_id")
        ple_shape = [int(extent) for extent in lm_tensors["input::per_layer_inputs"]["shape"][2:]]

        def _embed_ple(tok_ids: List[int]) -> torch.Tensor:
            return ple_rows([tok_ids], device=device, dtype=dtype).reshape(1, len(tok_ids), *ple_shape)

        return _PerLayerRows(_embed_ple, ple_pad)

    def _bind_step(self, feed_embeds: torch.Tensor, first: int, ple: Optional[torch.Tensor]) -> None:
        """Hand the decoder one forward's inputs: its embeddings, their positions from `first` on, and the per-layer
        rows `ple` when it reads them."""
        resolved = self.ctx.variable_resolver.resolved
        _s = int(feed_embeds.shape[1])
        position_ids = torch.arange(first, first + _s, dtype=torch.long, device=self.ctx.primary_device).unsqueeze(0)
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

        PyTorch twin of TritonVLMEngine._execute_patch_pos_ple_vlm.
        """
        defaults = self.ctx.pkg.defaults
        resolved = self.ctx.variable_resolver.resolved
        device = self.ctx.primary_device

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
        from neurobrix.pytorch.core.module.autoregressive.samplers import sample_next_id
        sampler = self._request_sampler(defaults)
        eos_token_id = facts_of(self.ctx.modules.get("tokenizer"), "vlm (compiled)").require("eos_token_id")
        eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])

        self._ensure_weights_loaded(lm_name)

        def _embed(tok_ids: List[int]) -> torch.Tensor:
            return token_rows([tok_ids], device=device, dtype=dtype)

        ple = self._per_layer_rows(lm_name, lm_tensors, device, dtype)
        context_embeds = self._context_of(turn, _embed, placed, device, dtype)
        if ple is not None:
            ple.append(turn.row_ids(ple.pad_id))

        generated_ids: List[int] = []
        from neurobrix.core.flow.decoder_cache import DecodeSteps, open_decoder_cache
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
            _ctx_buf.append(_embed([next_token]))
            if ple is not None:
                ple.append([next_token])

        resolved["global.generated_token_ids"] = generated_ids
        if not self.ctx.persistent_mode:
            self._unload_component_weights(lm_name)
            release_flow_memory(device)

        self._postprocess_reply_text()
        return self._resolved_with_the_prefilled_ids(ids)

    def _postprocess_reply_text(self) -> None:
        from neurobrix.pytorch.core.flow.audio_utils import postprocess_text_output
        self.ctx.variable_resolver.resolved["global.text_from_tokens"] = True
        postprocess_text_output(self.ctx)

    def duplex_runner(self):
        """Return (and cache) the branch-native DuplexRunner for this VLM flow."""
        runner = getattr(self, "_duplex_runner", None)
        if runner is None:
            from neurobrix.pytorch.core.flow.duplex import DuplexRunner
            runner = DuplexRunner(self)
            self._duplex_runner = runner
        return runner

    def duplex_decoder_spec(self):
        """Return (lm_name, token_rows, logits_of, lm_dtype) for DuplexRunner."""
        lm_name, token_rows, logits_of = self._decoder()
        return lm_name, token_rows, logits_of, self.ctx.compute_dtype(lm_name)

    def open_component_kv(self, comp: str, max_ctx: int):
        """Ensure component weights are loaded and open its paged KV cache."""
        from neurobrix.core.flow.decoder_cache import open_decoder_cache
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
