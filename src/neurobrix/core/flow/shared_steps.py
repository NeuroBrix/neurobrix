"""Flow steps the compiled and the Triton handlers ran alike, body for body - written once (Hocine Benkelaya 2026-10-29 22:39).

One mixin per flow (VLM, audio, RNN-T, static graph), inherited by both of its handlers. Torch-free at import (the
Triton branch inherits them: R33); the tensors they touch are each branch's own.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from neurobrix import branch_door as _branch_door


class ForwardPassSteps:
    """The step the compiled `ForwardPassHandler` and the Triton `TritonForwardPassHandler` ran alike
    (pytorch/core/flow/forward_pass.py, triton/flow/forward_pass.py). Each handler gives its tensors' three
    conversions: `_is_tensor(v)`, `_host(v)` (a float32 host array) and `_like(arr, ref)` (`arr` in the container,
    device and dtype of `ref`)."""

    def _run_over_patches(self, comp_name: str, patches: dict) -> None:
        """The upscaler's creator runs its network over patches (`core/module/vision/upscale_patches.py`): each patch
        is bound to the component's input and run, the outputs put back side by side and bound as the component's
        output, the input restored. The component's output is the one tensor the call made under its name."""
        from neurobrix.core.module.vision.input_processor import find_upscale_input_variable
        from neurobrix.core.module.vision.upscale_patches import run_over_patches
        from neurobrix.core.runtime.output_dispatch import container_upscale_factor
        res = self.ctx.variable_resolver.resolved
        key = find_upscale_input_variable(self.ctx.pkg.topology)
        x, made = res[key], {}

        def run(tile):
            res[key] = self._like(tile, x)
            before = {k: id(v) for k, v in res.items()}
            self._execute_component(comp_name, "forward", None)
            new = [k for k, v in res.items()
                   if k.startswith(comp_name + ".") and self._is_tensor(v) and before.get(k) != id(v)]
            if len({id(res[k]) for k in new}) != 1:
                raise RuntimeError(f"ZERO FALLBACK: a patch run of {comp_name!r} made {new}; one output is stitched.")
            made["keys"], made["ref"] = new, res[new[0]]
            return self._host(res[new[0]])

        out = run_over_patches(self._host(x), patches, container_upscale_factor(self.ctx.pkg), run)
        res[key] = x
        stitched = self._like(out, made["ref"])
        for out_key in made["keys"]:
            res[out_key] = stitched


class VLMSteps:
    """The steps the compiled `VLMEngine` and the Triton `TritonVLMEngine` ran alike (core/flow/vlm.py, triton/flow/vlm.py)."""

    @staticmethod
    def _lm_position_rank(lm_tensors: Dict[str, Any]) -> int:
        """The language model's position contract, read from its graph's declared `position_ids` input: rank 2
        `[B, S]` is one index per token (rotary over the sequence), rank 3 `[3, B, S]` the three M-RoPE planes. The
        flow builds the form the graph declares, never the one a model family is known for; a graph that declares
        neither is refused by name."""
        decl = lm_tensors.get("input::position_ids")
        rank = len((decl or {}).get("shape") or [])
        if rank not in (2, 3):
            raise RuntimeError(
                "ZERO FALLBACK: the vlm flow feeds the language model its positions as the graph declares them - "
                "rank 2 [B, S] or rank 3 [3, B, S]; this LM graph declares "
                + ("no input::position_ids" if decl is None else f"position_ids of rank {rank}") + ".")
        return rank

    def _lm_generated(self, lm_name: str, generated_ids: Any) -> None:
        """The language model's loop is over: its tokens said to the flow, its work in this request ended."""
        self.ctx.variable_resolver.resolved["global.generated_token_ids"] = generated_ids
        self.ctx.component_ended(lm_name)

    def _says_the_prompt(self) -> bool:
        """Whether this request has a text said in the voice of a sound: the voice says the prompt and nothing else of this
        flow runs (`_talk(text, None)`, each branch's talker leg)."""
        from neurobrix.core.flow.spoken_prompt import says_a_given_text
        resolved = self.ctx.variable_resolver.resolved
        if not says_a_given_text((self.ctx.pkg.topology.get("flow") or {}).get("speech"), resolved):
            return False
        if not resolved.get("global.prompt"):
            raise RuntimeError("ZERO FALLBACK: a voice says a text: pass --prompt <text>.")
        self._talk(str(resolved["global.prompt"]), None)
        return True

    def _talks(self) -> bool:
        """Whether the answer of this request is spoken by a talker conditioned on the whole question; a request for speech
        of a model whose talker reads anything else, or that has none, is refused by name."""
        from neurobrix.core.flow.base import requests_speech
        from neurobrix.core.flow.spoken_prompt import CONDITION, answers_a_whole_prompt
        speech = (self.ctx.pkg.topology.get("flow") or {}).get("speech")
        if not requests_speech(self.ctx.variable_resolver.resolved.get("global.mode")):
            return False
        if not answers_a_whole_prompt(speech):
            raise RuntimeError(f"ZERO FALLBACK: --mode audio on this language model asks for a topology.flow.speech of "
                               f"condition_type '{CONDITION}'; this build declares {(speech or {}).get('condition_type')!r}.")
        return True

    def _say_the_answer(self, posed, hidden, generated_ids: List[int]) -> None:
        """The answer, spoken: its talker hears the question as the language model read it (`posed` [1, S, width], the
        vectors of an image and of a sound at their places) plus the `hidden` rows its first run ended with. The language
        model is let go first."""
        from neurobrix.core.flow.spoken_prompt import spoken_answer
        if tuple(hidden.shape) != tuple(posed.shape):
            raise RuntimeError(f"ZERO FALLBACK: the language model gave hidden rows {tuple(hidden.shape)} for a question of "
                               f"{tuple(posed.shape)}; its talker hears every one of them.")
        condition = posed + hidden
        self._let_the_decoder_go()
        self._talk(spoken_answer(self.ctx.modules["tokenizer"], generated_ids), condition)


def valid_audio_length(stage: Dict[str, Any], resolved: Dict[str, Any], extent: int) -> int:
    """How many of the `extent` audio vectors of `stage` its creator reads: the count its own graph gives, at the output
    rank `length_output` states (contract, amendment 28), or all of them where that fact is null. Never a formula of
    the engine's; a stage without the fact, a count the graph did not give or cannot be is refused by name."""
    from neurobrix.core.config.container_contract import read_fact
    comp = stage["component"]
    rank = read_fact(stage, "length_output", kind=int, nullable=True, where=f"topology.json flow.audio.stages[{comp}]")
    if rank is None:
        return extent
    counts = resolved.get(f"{comp}.output_{rank}")
    if counts is None:
        raise RuntimeError(f"ZERO FALLBACK: {comp!r} states its valid length as output {rank}, which its graph did not "
                           f"give.")
    n = int(counts.reshape(-1)[0].item())
    if not 0 < n <= extent:
        raise RuntimeError(f"ZERO FALLBACK: {comp!r} counts {n} valid audio vectors out of {extent}.")
    return n


def bind_inputs(resolved: Dict[str, Any], **values: Any) -> None:
    """Hand a component its inputs by name, under both keys an executor resolves a graph input from."""
    for name, value in values.items():
        resolved[name] = resolved[f"global.{name}"] = value


class AudioLLMSteps:
    """The steps the compiled `AudioLLMEngine` and the Triton `TritonAudioLLMEngine` ran alike (core/flow/audio_llm.py,
    triton/flow/audio_llm.py)."""

    def _audio_vectors(self, forward_stages: List[Dict]):
        """The audio vectors [1, n, hidden] the last forward stage gave, cut to the length its creator reads."""
        if not forward_stages:
            raise RuntimeError("ZERO FALLBACK: the audio_llm flow declares no forward stage to give the audio vectors.")
        stage = forward_stages[-1]
        comp = stage["component"]
        vectors = self._get_component_output(comp)
        if vectors is None:
            raise RuntimeError(f"ZERO FALLBACK: the audio_llm flow reads its audio vectors from {comp!r}, which gave "
                               f"no output.")
        return vectors[:, :valid_audio_length(stage, self.ctx.variable_resolver.resolved, int(vectors.shape[1]))]

    def _run_decoder(self, steps, lm_name: str, context, positions):
        """One step of the decoder over `context`, the rows so far: the whole question at the prefill, in chunks past the
        cache's share of the card, then the one new token (`DecodeSteps`). `positions(first, past)` is the branch's
        tensor of those positions; the output is the last pass's, None when the decoder left none."""
        for first, past in steps.passes(int(context.shape[1])):
            bind_inputs(self.ctx.variable_resolver.resolved, inputs_embeds=steps.feed(context, context[:, -1:]),
                        position_ids=positions(first, past))
            with steps:
                self._execute_component(lm_name, "forward", None)
            output = self._get_component_output(lm_name)
            if output is None:
                return None
        return output


class StaticGraphSteps:
    """The steps the compiled `StaticGraphHandler` and the Triton `TritonStaticGraphHandler` ran alike (core/flow/static_graph.py, triton/flow/static_graph.py)."""

    def execute(self) -> Dict[str, Any]:
        """
        Execute static graph (no loop).

        Executes all components in order: pre_loop + loop.components + post_loop

        Returns:
            Dict of resolved variables/outputs
        """
        flow = self.ctx.pkg.topology.get("flow", {})

        # Execute all components in topological order
        all_components = (
            flow.get("pre_loop", []) +
            flow.get("loop", {}).get("components", []) +
            flow.get("post_loop", [])
        )

        for comp_name in all_components:
            self._execute_component(comp_name, "static", None)

            # Unload after each component
            self._unload_component(comp_name)

        return self.ctx.variable_resolver.resolve_all()


# The sampling a decode runs with, read alike by every LLM-headed handler of both branches (audio_llm, encoder_decoder,
# tts_llm, vlm; Triton audio_llm, encoder_decoder).
SAMPLING_PARAMS = ("temperature", "top_k", "top_p",
                   "repetition_penalty", "min_p")


def effective_sampling(ctx, defaults):
    """Effective sampling config, and which parts the USER asked for.

    The registry's `defaults` is only half the story: a CLI flag or a
    serving request lands as a `global.*` variable in the resolver, and
    the autoregressive flow's own override table reads it from there.
    A guard that inspected `defaults` alone would miss exactly the case
    it exists to catch - whisper carries no `top_k` at all, so
    `--top-k 20` is invisible in `defaults` and visible only here.

    Returns (config, explicit) where config is defaults overlaid with
    the overrides, and explicit names the overridden parameters.
    """
    config = {k: defaults.get(k) for k in SAMPLING_PARAMS}
    explicit = set()
    resolver = getattr(ctx, "variable_resolver", None)
    if resolver is None:
        return config, explicit
    for name in SAMPLING_PARAMS:
        val = resolver.get(f"global.{name}", None)
        if val is None:
            continue
        config[name] = val
        # EXPLICIT means the value DIFFERS from the container's default,
        # not merely that the resolver holds one. The configuration
        # pipeline populates `global.*` from defaults too, so presence
        # alone classifies every inherited field as a user request - the
        # first version did exactly that and refused MiniCPM-o for a
        # top_k=20 nobody had asked for. Re-requesting the default value
        # lands in the inherited branch, which is harmless: it is the
        # same value that was going to be ignored either way.
        ref = defaults.get(name)
        same = False
        if ref is not None:
            try:
                same = float(val) == float(ref)
            except (TypeError, ValueError):
                same = val == ref
        if not same:
            explicit.add(name)
    return config, explicit


def require_contract(flow: str, block: Dict[str, Any], key: str, where: str):
    """The value `key` of a topology.flow.<flow> contract block, or a refusal naming it (the image_gen and speech
    legs of both branches)."""
    val = block.get(key)
    if val is None:
        raise RuntimeError(
            f"ZERO FALLBACK: topology.flow.{flow} is missing '{key}' "
            f"({where}) - re-emit the {flow} contract from the registry.")
    return val


# next_token_diffusion, both branches
def sole_input_name(executor: Any, component: str) -> str:
    """The name the component's graph gives its one input; a graph of several inputs is refused by name."""
    tensors = executor._dag["tensors"]
    names = [tensors[t]["input_name"] for t in executor._dag["input_tensor_ids"] if str(t).startswith("input::")]
    if len(names) != 1:
        raise RuntimeError(f"ZERO FALLBACK: {component!r} is fed one tensor and its graph reads {names}.")
    return names[0]


def sole_output(outputs: Any, component: str) -> Any:
    """The one tensor the component's graph gives; several are refused by name, none too."""
    found = list(outputs.values()) if isinstance(outputs, dict) else [outputs]
    if len(found) != 1 or not hasattr(found[0], "shape"):
        raise RuntimeError(f"ZERO FALLBACK: {component!r} is read for one tensor and its graph gives "
                           f"{sorted(outputs) if isinstance(outputs, dict) else type(outputs).__name__}.")
    return found[0]


def stage_execution(stage: Dict[str, Any]) -> str:
    """How the topology says a stage of the flow runs."""
    from neurobrix.core.config.container_contract import read_fact
    return read_fact(stage, "execution", where=f"topology.json flow.stages[{stage.get('component')!r}]", kind=str)


def _require_default(defaults: Dict[str, Any], key: str) -> Any:
    """ZERO FALLBACK read of a semantic key from the .nbx defaults.json (both next_token_diffusion handlers).

    These keys encode model semantics (guidance scale, latent scale/bias,
    scheduler shape); a silently-invented value yields plausible-but-wrong
    audio. Absent key = malformed/incomplete .nbx → crash naming the key
    (engine audit #2 2026-07-05, P-ZERO-FALLBACK-SWEEP - the sibling
    encoder_decoder flow is the reference pattern).
    """
    val = defaults.get(key)
    if val is None:
        raise RuntimeError(
            f"ZERO FALLBACK: '{key}' missing from defaults.json - "
            f"next_token_diffusion refuses to invent a value; rebuild the "
            f".nbx with '{key}' in its runtime defaults."
        )
    return val


def speech_latent_facts(cache_path: Any, acoustic: str, where: str) -> Tuple[int, float, float]:
    """(latent width, scaling factor, bias factor) of a next-token-diffusion speech model: the acoustic tokenizer's
    `config.latent_channels`, `config.speech_scaling_factor` and `config.speech_bias_factor` (contract 2.2,
    amendment 17: the defaults' `acoustic_vae_dim` and factor copies are gone). Each refused by name when absent."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    config, site = component_config(cache_path, acoustic, where)
    return (read_fact(config, "latent_channels", kind=int, where=site),
            float(read_fact(config, "speech_scaling_factor", kind=float, where=site)),
            float(read_fact(config, "speech_bias_factor", kind=float, where=site)))


def declared_scheduler_config(cache_path: Any, model: str) -> Tuple[Dict[str, Any], str]:
    """(the scheduler's whole configuration as the container declares it, its place for a refusal):
    `modules/scheduler/scheduler_config.json`, contract 2.4, read key by key by `scheduler_facts`."""
    from neurobrix.core.config.container_contract import read_member
    member = "modules/scheduler/scheduler_config.json"
    return read_member(Path(str(cache_path)) / member), f"{model} {member}"


def encode_nopad(tok, text: str, add_special: bool = False) -> List[int]:
    """The tokenizer's ids for `text`, unpadded, whichever encode signature it offers.

    The prompt is assembled piece by piece, so each piece is encoded unpadded and untruncated."""
    ids = None
    try:
        ids = tok.encode(text, add_special_tokens=add_special, padding=False)
    except TypeError:
        try:
            ids = tok.encode(text, add_special_tokens=add_special)
        except TypeError:
            ids = tok.encode(text)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


# encoder_decoder, both branches
def maybe_log_topk(row, step: int, engine: str, stage: str) -> None:
    """NBX_DECODE_TOPK=<jsonl>: per-step top-4 ids/values + top-2 margin
    of one logits row (numpy), `stage` = "raw" (model logits) or
    "rules" (after the vendor logit rules). Same record shape as the
    vlm flows so engine records pair by (step, stage). Default-off."""
    import os as _os
    path = _os.environ.get("NBX_DECODE_TOPK")
    if not path:
        return
    import json as _json
    import numpy as _np
    r = _np.asarray(row, dtype=_np.float64).reshape(-1)
    top = _np.argsort(-r)[:4]
    vals = [float(r[i]) for i in top]
    rec = {"engine": engine, "stage": stage, "step": int(step),
           "ids": [int(i) for i in top], "vals": [round(v, 6) for v in vals],
           "margin12": round(vals[0] - vals[1], 6)}
    with open(path, "a", encoding="utf-8") as f:
        _json.dump(rec, f)
        f.write("\n")


# The Triton dual_ar and tts_llm handlers' tensor test (an NBXTensor, or anything shaped and typed).
def _is_tensor(val) -> bool:
    """Check if val is any tensor type."""
    if _branch_door.side() == "triton" and _branch_door.module("core", "flow.shared_steps", mode="triton").is_nbx_value(val):
        return True
    return hasattr(val, "shape") and hasattr(val, "dtype")


def keep_hidden_tap(rows, resolved, lm_name, from_start) -> None:
    """Keep this forward's hidden_tap rows for the speech leg, when the request asks for speech."""
    from neurobrix.core.flow.base import requests_speech
    if not requests_speech(resolved.get("global.mode")):
        return
    tap = resolved.get(f"{lm_name}.hidden_tap")
    if tap is None:
        raise RuntimeError(
            "ZERO FALLBACK: the LM graph exposes no hidden_tap "
            "output - rebuild the container with the speech contract (R15 "
            "registry-driven tap).")
    rows.keep(tap, from_start)


def streams_its_weight(executor: Any) -> bool:
    """Whether the plan reads this head's weight from disk chunk by chunk instead of holding it."""
    return any(spec.get("kind") == "lm_head" for spec in (getattr(executor, "disk_stream_specs", None) or {}).values())


def run_head_executor(executor: Any, hidden: Any) -> Any:
    """`hidden` through a head component's graph, which takes one tensor and gives one."""
    inputs = [name for name in executor.dag["input_tensor_ids"]]
    if len(inputs) != 1:
        raise RuntimeError(f"ZERO FALLBACK: a head's graph takes the decoder's hidden rows alone, this one takes {inputs}.")
    outputs = executor.run({inputs[0].partition("::")[2]: hidden})
    if len(outputs) != 1:
        raise RuntimeError(f"ZERO FALLBACK: a head's graph gives the logits alone, this one gives {sorted(outputs)}.")
    return next(iter(outputs.values()))
