"""
Flow Handler Base Classes

ZERO SEMANTIC: Flow handlers execute mechanically based on topology.json.
ZERO HARDCODE: All configuration comes from NBX container.

This module provides:
- FlowContext: Immutable context shared by all flow handlers
- FlowHandler: Abstract base class for execution flows
- ComponentFlowHandler: a FlowHandler driven through the executor's four component callables
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TYPE_CHECKING
from neurobrix import branch_door
from neurobrix.core.flow.audio_utils import audio_code_stages
from neurobrix.core.flow.autoregressive import image_ar_component
from neurobrix.core.runtime.lm_facts import answers_in_words, decoder_names

if TYPE_CHECKING:
    from neurobrix.core.runtime.loader import RuntimePackage
    from neurobrix.core.runtime.resolution.variable_resolver import VariableResolver
    from neurobrix.core.runtime.graph_executor import GraphExecutor


@dataclass
class FlowContext:
    """
    Immutable context passed to flow handlers.

    Contains all shared state needed for execution without
    requiring flow handlers to access executor internals.
    """
    # Core NBX package (immutable)
    pkg: 'RuntimePackage'

    # Prism execution plan with device allocations
    plan: Any

    # Variable resolver for dynamic binding
    variable_resolver: 'VariableResolver'

    # Component executors (GraphExecutor instances)
    executors: Dict[str, 'GraphExecutor']

    # Loaded modules (scheduler, tokenizer, etc.)
    modules: Dict[str, Any]

    # Execution strategy from Prism: the branch's ExecutionStrategy (`neurobrix.<side>.strategies`, the branch door's)
    strategy: Any

    # Pre-indexed connections: {comp_name: {input_name: [sources]}}
    connections_index: Dict[str, Dict[str, List[str]]]

    # Loop identifier from variables contract
    loop_id: str

    # Path to NBX cache for weight loading
    nbx_path_str: str

    # Execution mode: "compiled" (default), "sequential" (PyTorch eager debug),
    # "triton" (Triton-pure compiled), "triton_sequential" (Triton-pure debug)
    mode: str = "compiled"

    # Persistent mode: when True, GraphExecutors mark themselves _persistent
    # so cleanup() preserves weights in VRAM. Set by serving layer for warm strategies.
    persistent_mode: bool = False

    # Primary device string - ALWAYS derived from Prism allocation (executor.py:_get_primary_device)
    primary_device: str = ""

    # A component's temporal stream, open for a flow that makes its input a chunk at a time (the executor's
    # `open_stream(component, (first chunk's frames, each later chunk's))`, a context manager)
    open_stream: Any = None

    # Reload a component from its source graph under its current precision contract (and replan if its
    # layer-streaming graph or tiling plan changed). Provided by RuntimeExecutor on both branches.
    reload_component_contract: Any = None

    # Before a component fed a length made while the request runs: Prism's plan taken at that length where the plan in
    # force covers a shorter one (`core/runtime/replan.cover_the_length_made`). Provided by RuntimeExecutor on both branches.
    cover_the_length_made: Any = None

    # Say that a component ended its work in this request (the language model of a spoken answer, its text written): it
    # runs no more, holds no state a re-plan must keep, and no live request holds its KV cache. Provided by
    # RuntimeExecutor on both branches.
    component_ended: Any = None

    # Resolution binning (`resolution.resolution_binning.BinnedRequest`): set when the request
    # runs at a trained bin instead of its own size; the flow restores the requested size after
    # the decoder. None when the request is not binned.
    binned_request: Any = None

    # The request's scope on its executor (core/serving/request_scope.RequestScope): what a flow that cannot share the
    # executor with another live request demands by name (`demand_alone`), and what it asks to know whether it is alone.
    # None for a request run outside the executor's steps.
    scope: Any = None

    # A serving session's KV cache record (pytorch/kv_session.KVSession or nbxtensor.memory.kv_session.KVSession): the autoregressive flows keep the
    # session's positions between its turns and prefill only what they do not hold. None for every other request.
    kv_session: Any = None
    # The serving daemon's KV host tier (core/state/kv_tier.KVTier), or None: a conversation that leaves the cache is
    # parked in host memory and restored when it comes back
    kv_tier: Any = None
    # The request's decode constraint (core/state/constraint.Constraint), or None: both generators mask each step by it
    constraint: Any = None
    kv_quant: str = "none"
    chunked_prefill_tokens: int = 0
    speculative: str = "none"

    def compute_dtype(self, component: str) -> 'Any':
        """The dtype `component` computes in under this request's plan, as this branch's own dtype: a torch.dtype, or
        the library's DType. A tensor a flow makes is made at the dtype of the component that reads it: two components
        of one model compute in different dtypes whenever their creator runs them so, and a tensor rounded to the
        narrower one before the wider reads it has lost what the wider was asked for."""
        name = planned_dtype(self.plan, component)
        if self.mode in branch_door.TRITON_MODES:
            return branch_door.module("dtype", mode=self.mode).DType[name]
        return branch_door.module("core", "dtype.config", mode=self.mode).get_torch_dtype(name)


def planned_dtype(plan, component: str) -> str:
    """The dtype name the plan gives `component` - the only place a flow's dtype comes from. The container's build
    dtype is not an answer (a bfloat16 container computes in float16 on a card with no bfloat16), nor is another
    component's: a component the plan does not place is refused by name."""
    allocation = (getattr(plan, "components", None) or {}).get(component)
    dtype = getattr(allocation, "dtype", None)
    if not dtype:
        raise RuntimeError(f"ZERO FALLBACK: the plan states no compute dtype for component {component!r}; "
                           "a flow cannot make its tensors.")
    return str(dtype)


class FlowHandler(ABC):
    """
    Abstract base class for execution flow handlers.

    Each flow type (iterative_process, static_graph, forward_pass,
    autoregressive_generation) is implemented as a separate FlowHandler.

    ZERO SEMANTIC: FlowHandlers don't know about model semantics.
    They execute the flow mechanically based on topology.
    """

    def __init__(self, ctx: FlowContext):
        """
        Initialize flow handler with context.

        Args:
            ctx: FlowContext containing all execution state
        """
        self.ctx = ctx

    @abstractmethod
    def execute(self) -> Dict[str, Any]:
        """
        Execute the flow and return final outputs.

        Returns:
            Dict of resolved variables/outputs from execution
        """
        pass



class ComponentFlowHandler(FlowHandler):
    """A flow handler that runs components through the executor's callables: execute one, resolve its
    inputs, load and unload its weights. The forward-pass, audio, encoder-decoder, audio-LLM, VLM, DualAR,
    TTS-LLM, next-token-diffusion and RNNT handlers of BOTH branches are built this way (torch-free: the Triton
    handlers inherit it, R33). A handler that reads its components' outputs defines `_get_component_output` in its
    own branch (the PyTorch ones through `neurobrix.pytorch.core.flow.base.TorchComponentFlowHandler`)."""

    def __init__(
        self,
        ctx: FlowContext,
        execute_component_fn: Callable[[str, str, Optional["Any"]], Any],
        resolve_inputs_fn: Callable[[str], Dict[str, Any]],
        ensure_weights_fn: Callable[[str], None],
        unload_weights_fn: Callable[[str], None],
    ):
        super().__init__(ctx)
        self._execute_component = execute_component_fn
        self._resolve_component_inputs = resolve_inputs_fn
        self._ensure_weights_loaded = ensure_weights_fn
        self._unload_component_weights = unload_weights_fn

    def unload_component_weights(self, comp_name: str) -> None:
        self._unload_component_weights(comp_name)

    def run_component(self, comp_name: str, inputs: Dict[str, Any]) -> Any:
        """`comp_name` loaded and run once on `inputs`, each bound as `global.<name>` and `<comp_name>.<name>`: its
        primary output, refused by name when it makes none."""
        self._ensure_weights_loaded(comp_name)
        resolved = self.ctx.variable_resolver.resolved
        for name, value in inputs.items():
            resolved[f"global.{name}"] = resolved[f"{comp_name}.{name}"] = value
        self._execute_component(comp_name, "forward", None)
        output = self._get_component_output(comp_name)
        if output is None:
            raise RuntimeError(f"ZERO FALLBACK: '{comp_name}' produced no output.")
        return output


class FlowLeg:
    """A leg a handler runs inside its own flow (the VLM handler's image_gen, speech and CFM speech legs): its engine's
    ctx, resolver and component plumbing, one lifecycle."""

    def __init__(self, engine):
        self.engine = engine
        self.ctx = engine.ctx
        self.resolved = engine.ctx.variable_resolver.resolved

    def _at_component_dtype(self, comp: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """`inputs` with every floating tensor at the dtype `comp` computes in (the one place a leg casts what it
        feeds); ids, masks and plain values as they are."""
        served = self.ctx.compute_dtype(comp)
        return {name: val.to(served) if hasattr(val, "is_floating_point") and val.is_floating_point() else val
                for name, val in inputs.items()}

    def _loaded(self, comp: str):
        """The executor of `comp`, its weights loaded (None when it has none)."""
        self.engine._ensure_weights_loaded(comp)
        return self.ctx.executors.get(comp)

    def _run(self, comp: str, **inputs):
        """Run one component on `inputs` (dual-written to `<comp>.<name>` and `global.<name>`), its primary output
        moved to the leg's device: multi-GPU placements put components on different devices and a leg concatenates
        across calls."""
        self._loaded(comp)
        for name, val in self._at_component_dtype(comp, inputs).items():
            self.resolved[f"{comp}.{name}"] = val
            self.resolved[f"global.{name}"] = val
        self.engine._execute_component(comp, "forward", None)
        out = self.engine._get_component_output(comp)
        if out is None:
            raise RuntimeError(f"ZERO FALLBACK: {comp} produced no output.")
        return out.to(self._device) if hasattr(out, "to") else out


# Flow type registry for factory pattern
class _FlowRegistry(dict):
    """The flow registry. SEP-b scaffold: a compiled flow whose module is split between the engine's branches registers
    when its branch copy is imported; a lookup that misses such a flow asks the branch door for the copy of the branch
    this process runs (at lookup time, never at import), whose `register_flow` then fills the entry."""

    def __missing__(self, flow_type: str) -> type:
        import importlib
        name = COMPILED_FLOW_MODULES.get(flow_type)
        if name is None:
            raise KeyError(flow_type)
        door = getattr(importlib.import_module(name), "__getattr__", None)
        if getattr(door, "__module__", None) != "neurobrix.branch_door":
            raise KeyError(flow_type)
        from neurobrix import branch_door
        branch_door.module(name[len("neurobrix."):])
        if not dict.__contains__(self, flow_type):
            raise KeyError(flow_type)
        return dict.__getitem__(self, flow_type)


FLOW_REGISTRY: Dict[str, type] = _FlowRegistry()

# flow type -> the module of its compiled (ATen) handler. Imported on demand
# by get_flow_handler; the Triton branch has its mirrors under
# neurobrix.triton.flow and never loads these (R33).
COMPILED_FLOW_MODULES: Dict[str, str] = {
    "iterative_process": "neurobrix.pytorch.core.flow.iterative_process",
    "static_graph": "neurobrix.pytorch.core.flow.static_graph",
    "forward_pass": "neurobrix.pytorch.core.flow.forward_pass",
    "autoregressive_generation": "neurobrix.pytorch.core.flow.autoregressive",
    "audio": "neurobrix.pytorch.core.flow.audio",
    "encoder_decoder": "neurobrix.pytorch.core.flow.encoder_decoder",
    "audio_llm": "neurobrix.pytorch.core.flow.audio_llm",
    "vlm": "neurobrix.pytorch.core.flow.vlm",
    "dual_ar": "neurobrix.pytorch.core.flow.dual_ar",
    "tts_llm": "neurobrix.pytorch.core.flow.tts_llm",
    "next_token_diffusion": "neurobrix.pytorch.core.flow.next_token_diffusion",
    "rnnt": "neurobrix.pytorch.core.flow.rnnt",
}


def _iterative_phases(flow: Dict[str, Any], engine: Optional[str] = None, served: bool = False) -> List[set]:
    # Both engines' iterative handlers (core/flow/iterative_process.py, triton/flow/iterative_process.py)
    # force-unload each pre_loop component after it runs, and the loop's and pre_loop's before post_loop,
    # even in eager mode: each pre_loop component is alone, the loop's components are together, the
    # post_loop's are together. The post_loop's are unloaded when the request ends, so the phases hold
    # for every request of a session.
    pre = list(flow.get("pre_loop") or [])
    loop = list((flow.get("loop") or {}).get("components") or [])
    post = list(flow.get("post_loop") or [])
    return [{c} for c in pre] + ([set(loop)] if loop else []) + ([set(post)] if post else [])


def _autoregressive_phases(flow: Dict[str, Any], engine: Optional[str] = None,
                           served: bool = False) -> Optional[List[set]]:
    # An IMAGE decode (`generation.type: autoregressive_image`), read in both handlers:
    #   * the language model, its head, its token embedding and its aligner are loaded for the whole
    #     decode (`_create_session`, `_create_strategy`), with the KV cache;
    #   * triton/flow/autoregressive.py `execute` then releases the language model's weights
    #     (`session.cleanup()` -> `executor.cleanup()`) BEFORE `process_output` loads the decoder - two
    #     phases, on the FIRST request of a process. The handler never unloads the decoder, the head,
    #     the embedding or the aligner (`_unload_non_lm_weights` is not called there), so from the
    #     second request of a session they are loaded during the decode: a SERVED plan has one phase;
    #   * core/flow/autoregressive.py `execute` runs `process_output` (which loads the decoder) with
    #     the language model and its cache still loaded, and unloads after - one phase.
    # THE CACHE IS IN NO PHASE: `session.cleanup()` resets it and keeps its buffers
    # (triton/kv_cache.py `clear`: dropping them would invalidate every recorded replay plan), memoised
    # on the executor. Whoever prices a phase adds the cache to it, whether or not the phase holds the
    # language model.
    # An engine that is not named is held to the wider (compiled) set. A component none of these keys
    # names (an understanding tower the generation never calls) is in no phase: Prism holds it
    # concurrent with every other, nothing says it is unloaded.
    # A TEXT decode declares no phases: its head, and a codec stage where the flow has one, run beside
    # the loaded model in both engines (`_decode_audio_tokens` precedes `session.cleanup()`).
    gen = flow.get("generation") or {}
    if gen.get("type") != "autoregressive_image":
        return None
    lm, decoder = decoder_names(flow)[0], image_ar_component(gen, "decoder_component")
    beside = {image_ar_component(gen, role) for role in ("head_component", "embed_component", "aligner_component")}
    if engine == "triton" and not served:
        return [{lm} | beside, beside | {decoder}]
    return [{lm, decoder} | beside]


def _duplex_stream_components(flow: Dict[str, Any]) -> set:
    """Set of component names declared under `flow.duplex.components`, empty when absent."""
    comps = ((flow.get("duplex") or {}).get("components") or {}).values()
    return {c for c in comps if isinstance(c, str) and c}


def _vlm_phases(flow: Dict[str, Any], engine: Optional[str] = None, served: bool = False, duplex: bool = False) -> Optional[List[set]]:
    # Both engines' VLM handlers (core/flow/vlm.py, triton/flow/vlm.py), in each of their three paths
    # (the legacy splice, the staged splice, the M-RoPE masked splice), run every modality tower and
    # every projection ONCE, before the language model, and unload it right after
    # (`_unload_component_weights`; the compiled engine then `release_flow_memory`) unless the
    # session is persistent - which
    # only an EAGER served plan is (serving/engine.py `_warm_serving`), and an eager plan reads no
    # phases (Prism keeps the sum where nothing loads on demand). Each tower and projection is
    # therefore alone. The language model and its head decode together (register 104: their pair is
    # what the decode holds). The generative-speech leg loads its talker groups beside the
    # still-loaded model (the CFM leg unloads the model after it) or right after releasing it (the
    # deepstack leg): one phase holds the model, its head and every speech component - the bound for
    # both legs. A request that runs no leg never loads a speech component (`_vlm_unloaded`), and
    # Prism prices none of them for it. NEITHER ENGINE EVER UNLOADS THE HEAD OR A SPEECH
    # COMPONENT: `LogitsHead` loads the head and nothing releases it, and the speech legs
    # (speech.py, speech_cfm.py, both engines) unload only the model. A single run ends there; a
    # SERVED session that loads on demand is not persistent, so from its second request every tower
    # and projection loads beside the head and the speech components left loaded by the request
    # before - a served plan's tower phases hold them too. A component no key names is in no phase:
    # Prism holds it concurrent with every other.
    vlm = flow.get("vlm") or {}
    lm, head = decoder_names(flow)
    towers = [vlm.get(k) for k in ("vision_component", "vision_projection_component",
                                   "audio_component", "audio_projection_component")]
    for st in (vlm.get("stages") or []):
        if isinstance(st, dict) and st.get("execution") == "forward":
            comp = st.get("component")
            if isinstance(comp, str) and comp and comp not in towers:
                towers.append(comp)
    speech = {c for c in ((flow.get("speech") or {}).get("components") or {}).values() if isinstance(c, str)}
    decode = {lm} | ({head} if head else set()) | speech
    left = (decode - {lm}) if served else set()   # what a request leaves loaded for the next
    phases = [{t} | left for t in towers if t and t not in decode] + [decode]
    img_gen = {
        c for c in ((flow.get("image_gen") or {}).get("components") or {}).values()
        if isinstance(c, str) and c not in decode and c not in towers
    }
    if duplex and flow.get("duplex"):
        active_towers = {t for t in towers if t}
        return [decode | active_towers | _duplex_stream_components(flow)]
    if img_gen:
        phases.append(img_gen | left)
    return phases


def _audio_llm_phases(flow: Dict[str, Any], engine: Optional[str] = None, served: bool = False) -> Optional[List[set]]:
    # Both engines' audio_llm handlers (core/flow/audio_llm.py, triton/flow/audio_llm.py) run the forward stages
    # (encoder, projection) of every window of the recording, unload each at the last window unless persistent, then load
    # the language model: a recording of several windows holds the forward stages together, the decode holds none of
    # them. The head stays loaded after a request (`LogitsHead`), so a served session holds it beside the forward stages
    # of the next. A component no phase names (a token table of its own) is held beside every other.
    lm, head = decoder_names(flow)
    forward = {stage["component"] for stage in flow["audio"]["stages"] if stage["execution"] == "forward"}
    left = {head} if served and head else set()
    return [forward | left, {lm} | ({head} if head else set())]


#: The request mode whose output is speech (the multimodal family's `modes.supported`): the only mode
#: on which the VLM handlers of both engines run their generative-speech leg - `requests_speech`, read
#: by the handlers' gates and by Prism alike, one statement of the rule.
SPEECH_MODE = "audio"


def requests_speech(mode: Optional[str]) -> bool:
    """True when a request of output `mode` runs a declared generative-speech leg."""
    return str(mode or "") == SPEECH_MODE


def tts_template(speech: Dict[str, Any], mode: Optional[str], span_kind: Optional[str]) -> Tuple[List[int], Set[int]]:
    """The tts template of a `hidden_text_merge` speech contract (`flow.speech`), for both engines' VLM handlers:
    (ids appended to the assistant prefix, ids that end a text answer). The vendor's chat ends the assistant prefix
    with the tts-bos marker when it asks for speech AND whenever the request carries audio: a text answer to an
    audio input is generated inside the speakable span and closes it with the tts-eos marker, where the vendor cuts
    it. Without the marker the model answers an audio input from outside that span (a transcription request came back
    as the single word "I"). A request for speech keeps its span to the end: its leg reads the span the answer
    holds. Any other contract, or a request with neither, gets nothing."""
    if str((speech or {}).get("condition_type") or "") != "hidden_text_merge":
        return [], set()
    if requests_speech(mode):
        return [int(speech["tts_bos_token_id"])], set()
    if span_kind == "audio":
        return [int(speech["tts_bos_token_id"])], {int(speech["tts_eos_token_id"])}
    return [], set()


def hears_its_voice(speech: Dict[str, Any], mode: Optional[str]) -> bool:
    """True when a request of output `mode` opens with the sound of the voice it speaks in, heard by the language model
    (a `hidden_text_merge` speech contract, `core/flow/reference_turn`)."""
    return requests_speech(mode) and str((speech or {}).get("condition_type") or "") == "hidden_text_merge"


#: The request input each modality tower of a VLM flow reads (the `flow.vlm` keys `resident_together` names): a
#: request that carries none of a tower's inputs never runs it, in either engine's VLM handler (core/flow/vlm.py and
#: triton/flow/vlm.py run a tower on the request's images, video or sound alone, `placed_prompt.read_request`; a
#: request with none is the text alone).
TOWER_INPUTS = {
    "vision_component": ("image", "video"),
    "vision_projection_component": ("image", "video"),
    "audio_component": ("audio",),
    "audio_projection_component": ("audio",),
}


def _vlm_unloaded(flow: Dict[str, Any], mode: Optional[str], served: bool,
                  inputs: Optional[frozenset] = None) -> set:
    # The speech components (`flow.speech.components`) are loaded by the speech legs alone
    # (core/flow/speech.py, speech_cfm.py and their triton mirrors), and both engines' VLM handlers
    # run a leg only on a request that `requests_speech`; weights load on demand, when a component is
    # run (`ensure_weights_fn`). A single request of another mode never loads them. A SERVED session
    # may take a speech request later, and a request whose mode is not known may be one: both hold
    # the leg (the bound of `_vlm_phases`).
    is_duplex = bool(inputs is not None and "duplex" in inputs)
    if is_duplex and flow.get("duplex"):
        out = set(image_gen_owned_components(flow))
        if not served and inputs is not None and "voice" not in inputs:
            parts = (flow.get("speech") or {}).get("components") or {}
            out |= {parts[role] for role in ("speaker_encoder", "speech_tokenizer") if isinstance(parts.get(role), str)}
        return out
    out = _duplex_stream_components(flow)
    if served:
        return out
    # The modality towers (`TOWER_INPUTS`): a single request whose inputs are known and carry none of a tower's never
    # loads it. A text request on a vlm container: the vision tower's activations were walked at a height the request
    # never named and the plan refused (MissingRuntimeValue s1, 2026-11-17). `inputs` None:
    # not known, every tower is priced. A component the decode also reads (the language model, the head) stays.
    if inputs is not None:
        vlm = flow.get("vlm") or {}
        if hears_its_voice(flow.get("speech"), mode) or "voice_heard" in inputs:
            inputs = {*inputs, "audio"}                  # the voice itself, whatever else the request gives
        decode = set(decoder_names(flow))
        out |= {vlm[k] for k, needs in TOWER_INPUTS.items()
                if isinstance(vlm.get(k), str) and vlm[k] not in decode and not set(needs) & set(inputs)}
        # The encoders a voice is copied by run on the request's own sound alone (`_encode_reference_audio` of the CFM
        # speech legs): a voice of the container is read from its constants.
        if "voice" not in inputs:
            parts = (flow.get("speech") or {}).get("components") or {}
            out |= {parts[role] for role in ("speaker_encoder", "speech_tokenizer") if isinstance(parts.get(role), str)}
    if mode is None:
        return out
    if not requests_speech(mode):
        out |= {c for c in ((flow.get("speech") or {}).get("components") or {}).values() if isinstance(c, str)}
    # The generative-image leg (`flow.image_gen`, P-OMNI-GEN) runs on `--mode image` alone, in both engines' VLM
    # handlers (core/flow/vlm.py and triton/flow/vlm.py: `global.mode == "image"`); its own components load nowhere
    # else. The language model it conditions on is the VLM's own and stays. Ming-Lite-Omni-1.5 native, a text request
    # on a V100-16GB: its image denoiser (10 982 MB stored fp32) and connector (5 913 MB) were priced in every phase and
    # sent the plan from lazy to zero3, twice as slow (lot gate 2026-10-28).
    if str(mode) != "image":
        out |= set(image_gen_owned_components(flow))
    return out


def _named_outside_image_gen(flow: Dict[str, Any]) -> set:
    """Every component name the flow's other sections carry (the VLM's towers and language model, the text generation's
    model and head, the speech leg), read as the strings they are."""
    names = set()

    def walk(v):
        if isinstance(v, str):
            names.add(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
    for k, v in flow.items():
        if k != "image_gen":
            walk(v)
    return names


def image_gen_owned_components(flow: Dict[str, Any]) -> Tuple[str, ...]:
    """Components owned by `flow.image_gen.components`, excluding every component named in another section of `flow`
    (`_named_outside_image_gen`: the condition LM, head, modality towers, and speech leg). Order-preserving and
    deduplicated; matches the image-gen phase Prism prices."""
    comps = ((flow.get("image_gen") or {}).get("components") or {}).values()
    if not comps:
        return ()
    outside = _named_outside_image_gen(flow)
    return tuple(dict.fromkeys(c for c in comps if isinstance(c, str) and c and c not in outside))


def _autoregressive_unloaded(flow: Dict[str, Any], mode: Optional[str], served: bool,
                            inputs: Optional[frozenset] = None) -> set:
    # An autoregressive decode (`autoregressive_image` or `autoregressive_text`): both engines' handlers load, on
    # demand, only the components its `generation` block names (plus the codec, the stage that carries `audio_codes`, of a
    # container that speaks) - in core/flow/autoregressive.py and triton/flow/autoregressive.py alike, whatever the mode and on
    # every request of a session. Any other component in `flow.order` (e.g. a VLM vision tower / projector carried by
    # an autoregressive_text container such as Devstral-Small-2-24B or Qwen3.8-27B, or an understanding tower in
    # Janus-Pro-7B) is never loaded.
    gen = flow.get("generation") or {}
    gtype = gen.get("type")
    if gtype == "autoregressive_image":
        if flow.get("vlm"):
            if served:
                return set()
            if answers_in_words({"flow": flow}, mode):
                vlm_out = _vlm_unloaded(flow, mode, served, inputs)
                vlm_blk = flow.get("vlm") or {}
                vlm_names = {v for v in vlm_blk.values() if isinstance(v, str)}
                img_only_keys = ("decoder_component", "head_component", "embed_component", "aligner_component")
                img_only = {image_ar_component(gen, role) for role in img_only_keys} - vlm_names
                return vlm_out | img_only
        keys = ("lm_component", "decoder_component", "head_component", "embed_component", "aligner_component")
        named = {image_ar_component(gen, role) for role in keys}
    elif gtype == "autoregressive_text":
        named = set(decoder_names(flow)) | {s["component"] for s in audio_code_stages(flow)}
    else:
        return set()
    return {c for c in (flow.get("order") or []) if isinstance(c, str) and c not in named}


def _audio_unloaded(flow: Dict[str, Any], mode: Optional[str], served: bool,
                    inputs: Optional[frozenset] = None) -> set:
    # A voice that reads phonemes: one network names the words of a text, the request's choice of two; none does where the
    # phonemes are given. A request for the phonemes alone runs no stage (core/flow/spoken_text.py).
    front = flow.get("text_front_end")
    if front is None or served or inputs is None:
        return set()
    taggers = {front.get("tagger"), front.get("transformer_tagger")}
    names_words = front.get("transformer_tagger" if "transformer_tagger" in inputs else "tagger")
    out = taggers - (set() if "phonemes" in inputs else {names_words}) - {None}
    if "phonemes_only" in inputs:
        out |= {stage.get("component") for stage in (flow.get("audio") or {}).get("stages") or ()}
    return out


def _speech_unloaded(flow: Dict[str, Any], mode: Optional[str], served: bool,
                     inputs: Optional[frozenset] = None) -> set:
    # The speech models the request did not choose, all of them for a sound said again in another voice
    # (`speech_model.as_asked`, which writes them in the flow it gives the plan).
    return set() if served else set(flow.get("not_run") or ())


#: flow type -> the components a request of a given mode NEVER loads, for a single request or a
#: served session. Prism prices none of them - not in a phase, not beside a streamed component, not in
#: a sum. A flow type not here declares nothing: every component may be loaded.
UNLOADED_BY_REQUEST = {
    "vlm": _vlm_unloaded,
    "autoregressive_generation": _autoregressive_unloaded,
    "audio": _audio_unloaded,
    "tts_llm": _speech_unloaded,
    "voice_conversion": _speech_unloaded,
}


def unloaded_by_request(topology: Dict[str, Any], mode: Optional[str] = None, served: bool = False,
                        inputs: Optional[frozenset] = None, duplex: bool = False) -> set:
    """The components a request of output `mode` carrying the input modalities `inputs` ("image", "video",
    "audio", "voice" for a sound to imitate, "phonemes", "phonemes_only", "transformer_tagger" for what a voice that reads
    phonemes is asked; None: not known) never loads (`UNLOADED_BY_REQUEST`); empty when its flow
    type declares none, or for a served session."""
    flow = (topology or {}).get("flow") or {}
    rule = UNLOADED_BY_REQUEST.get(flow.get("type"))
    if not rule:
        return set()
    if rule is _vlm_unloaded and duplex and flow.get("duplex"):
        eff_inputs = (frozenset(inputs) | {"duplex"}) if inputs is not None else frozenset({"duplex", "voice"})
        return set(rule(flow, mode, served, eff_inputs))
    return set(rule(flow, mode, served, inputs))


#: flow type -> the sets of components its handlers hold loaded AT THE SAME TIME, from the topology's
#: flow, for an engine ("compiled" or "triton"; the two handlers of a flow need not release at the same
#: point) and for a single request or a served session (what a handler leaves loaded when a request
#: ends is loaded during the next). Torch-free: Prism reads it to know what sits beside a component it
#: streams and what a plan that loads on demand holds at once. A flow type not here - or a flow whose
#: function returns None - declares no phases, and any of its components may be co-resident with any
#: other.
RESIDENT_PHASES = {
    "iterative_process": _iterative_phases,
    "autoregressive_generation": _autoregressive_phases,
    "vlm": _vlm_phases,
    "audio_llm": _audio_llm_phases,
}


def resident_together(topology: Dict[str, Any], engine: Optional[str] = None, served: bool = False, duplex: bool = False):
    """The components a flow holds loaded together on `engine`, as a list of sets, or None when its
    type declares no phases. `served`: the plan is a session's (several requests in one process)."""
    flow = (topology or {}).get("flow") or {}
    phases = RESIDENT_PHASES.get(flow.get("type"))
    if phases is _vlm_phases:
        return phases(flow, engine, served, duplex=duplex)
    return phases(flow, engine, served) if phases else None


def _autoregressive_saved(flow: Dict[str, Any]) -> Optional[set]:
    # An image decode saves what its decoder returns (`process_output`, both engines); the language
    # model's own graph output (its logits over the whole sequence) is an activation, never saved.
    gen = flow.get("generation") or {}
    if gen.get("type") == "autoregressive_image" and gen.get("decoder_component"):
        return {gen["decoder_component"]}
    return None


def holds_every_component(topology: Dict[str, Any], engine: Optional[str], components) -> bool:
    """True when a served session of this flow holds every one of `components` loaded together during a request: the
    flow declares no phases (each component is held beside every other - what Prism prices then, the SUM), or one of
    its served phases names them all. A daemon whose plan holds them together releases nothing between requests that
    the next one does not load again: it serves warm (serving/engine.py)."""
    phases = resident_together(topology, engine, served=True)
    if phases is None:
        return True
    wanted = set(components)
    return any(wanted <= set(p) for p in phases)


#: flow type -> the components whose graph output the flow hands to the output boundary (the tensor
#: the run saves). Prism prices the boundary's host bytes from the largest output among them; a flow
#: type not here declares nothing and the largest output of ANY component bounds it.
SAVED_OUTPUT_COMPONENTS = {
    "autoregressive_generation": _autoregressive_saved,
}


def saved_output_components(topology: Dict[str, Any]) -> Optional[set]:
    """The components whose output the flow saves, or None when its type does not declare them."""
    flow = (topology or {}).get("flow") or {}
    saved = SAVED_OUTPUT_COMPONENTS.get(flow.get("type"))
    return saved(flow) if saved else None


def register_flow(flow_type: str):
    """
    Decorator to register flow handler classes.

    Usage:
        @register_flow("iterative_process")
        class IterativeProcessHandler(FlowHandler):
            ...
    """
    def decorator(cls):
        FLOW_REGISTRY[flow_type] = cls
        return cls
    return decorator


def get_flow_handler(flow_type: str, ctx: FlowContext) -> FlowHandler:
    """
    Factory function to create flow handler by type.

    Args:
        flow_type: Flow type string
        ctx: FlowContext for handler

    Returns:
        Instantiated FlowHandler

    Raises:
        RuntimeError: If flow_type not registered (ZERO FALLBACK)
    """
    if flow_type not in FLOW_REGISTRY and flow_type in COMPILED_FLOW_MODULES:
        # The handler registers itself at import; imported here, on the
        # compiled branch's request, never at package import (R33).
        import importlib
        importlib.import_module(COMPILED_FLOW_MODULES[flow_type])
    if flow_type not in FLOW_REGISTRY:
        try:
            FLOW_REGISTRY[flow_type]        # SEP-b: a split flow module registers through the branch door
        except KeyError:
            pass
    if flow_type not in FLOW_REGISTRY:
        available = sorted(set(FLOW_REGISTRY) | set(COMPILED_FLOW_MODULES))
        raise RuntimeError(
            f"ZERO FALLBACK: Unknown flow type '{flow_type}'.\n"
            f"Available: {available}"
        )

    handler_class = FLOW_REGISTRY[flow_type]
    return handler_class(ctx)


class _SecondaryKVCtx:
    """Proxy FlowContext carrying a secondary decoder's KV cache plan from `topology.state`."""

    def __init__(self, ctx, plan):
        self._base = ctx
        self.plan = plan

    def __getattr__(self, name: str):
        return getattr(self._base, name)


def secondary_decoder_ctx(ctx, comp: str):
    """Return a FlowContext whose `plan.kv_cache_plan` matches `topology.state[comp]` when `comp`
    is a secondary decoder (e.g. `tts.model` in duplex); otherwise return `ctx` unchanged."""
    from dataclasses import replace as _dc_replace
    from types import SimpleNamespace
    plan = getattr(ctx, "plan", None)
    base_kv = getattr(plan, "kv_cache_plan", None) if plan is not None else None
    topo = getattr(getattr(ctx, "pkg", None), "topology", None) or {}
    entries = (topo.get("state") or {}).get(comp) if isinstance(topo, dict) else None
    if base_kv is None or not isinstance(entries, list) or not entries:
        return ctx
    st = next((e for e in entries if isinstance(e, dict) and e.get("kind") == "kv"), None)
    if st is None:
        return ctx
    layers, kv_heads = int(st["layers"]), int(st["kv_heads"])
    k_dim, v_dim = int(st["k_dim"]), int(st["v_dim"])
    if (int(base_kv.num_layers), int(base_kv.num_kv_heads), int(base_kv.k_head_dim), int(base_kv.v_head_dim)) == (
        layers, kv_heads, k_dim, v_dim
    ):
        return ctx
    window = int(st["window"])
    sec_kv = _dc_replace(
        base_kv,
        num_layers=layers,
        num_kv_heads=kv_heads,
        k_head_dim=k_dim,
        v_head_dim=v_dim,
        max_cache_len=window,
        served=False,
    )
    return _SecondaryKVCtx(ctx, SimpleNamespace(kv_cache_plan=sec_kv))
