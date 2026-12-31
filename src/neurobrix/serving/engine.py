"""
InferenceEngine - Persistent model serving for NeuroBrix.

Load once, serve many. Weights stay in VRAM between requests.
Works for ALL families: LLM, image, audio, video.

Strategy-aware:
  Warm strategies (single_gpu eager, pipeline, tp, fgp):
    Weights persist in VRAM across requests. Near-zero latency after first request.
  Cold strategies (lazy, zero3, pp_lazy):
    Weights reload per request (model too large for VRAM). Setup + context still persist.

ZERO SEMANTIC: Family-aware only for output formatting, not for execution.
ZERO HARDCODE: All config from NBX container + Prism hardware profile.
"""

import os
import time
import json
from neurobrix.core.device_utils import device_empty_cache, device_sync, device_seed, device_memory_stats
from neurobrix.core.module.vision.visual_detail import asked_detail
from neurobrix.core.runtime.speech_model import ASKED, OPTIONS as SPEECH
from neurobrix.core.flow.spoken_request import OPTIONS as SPOKEN
from neurobrix.core.state.residency_tier import WARM_RESIDENCY_TIERS
from pathlib import Path
from typing import Any, Dict, Optional

from neurobrix.serving.session import ConversationSession, compaction_policy, fit_conversation, play_turn, reuse_folds
import logging
from neurobrix import branch_door as _branch_door
from neurobrix.nbx.completeness import whole_manifest
_log = logging.getLogger(__name__)


# Warm serving is now determined by loading_mode from Prism solver.
# loading_mode="eager" → weights stay in VRAM (warm serving)
# loading_mode="lazy"  → weights reload per request (cold serving)
# No manual strategy set needed - Prism is the single source of truth.


def daemon_identity() -> Dict[str, Any]:
    """What a client needs to know before it sends a request: the engine's
    version, the protocol's, where the daemon listens, and the operations the
    dispatcher answers - read from the engine's own sources (Studio request 1),
    the same record `neurobrix info --json` carries."""
    from neurobrix import __version__
    from neurobrix.serving.protocol import PROTOCOL_RANGE, PROTOCOL_VERSION, endpoint
    return {"engine": __version__, "protocol": PROTOCOL_VERSION, "protocol_range": list(PROTOCOL_RANGE),
            "endpoint": endpoint(),
            "operations": ["generate", "chat", "complete", "template", "new_chat", "status", "cancel",
                           "shutdown"]}



class _ReadKeys(dict):
    """A request's params that remember which keys the handler looked at, so a
    key nobody read is refused instead of silently ignored: the accepted set
    is what the handler reads, never a list beside it."""

    def __init__(self, params) -> None:
        super().__init__(params)
        self.read = set()

    def __contains__(self, key) -> bool:
        self.read.add(key)
        return super().__contains__(key)

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)

    def pop(self, key, *default):
        self.read.add(key)
        return super().pop(key, *default)

    def refuse_unread(self, also_read=()) -> None:
        unread = sorted(set(self) - self.read)
        if unread:
            reads = ", ".join(sorted(self.read | set(also_read)))
            raise ValueError(f"params key {unread[0]!r} is not read by this engine; it reads: {reads}")


def _temporal_axis(cached_defaults, cache_path):
    """The temporal axis, from the container as a run reads it (`run.request_input_config`): the frame count from
    runtime/defaults.json, the compression from the VAE components' `config.temporal_compression_ratio`. Absent is
    the answer for a model without one; a model that has one and declares none is refused at the plan, by name."""
    from neurobrix.core.runtime_values import resolve as _resolve_runtime
    from neurobrix.core.runtime.resolution.container_size import vae_temporal_ratio
    return (_resolve_runtime("num_frames", container=cached_defaults, default=None), vae_temporal_ratio(cache_path))


class InferenceEngine:
    """
    Persistent inference engine - load once, serve many.

    Wraps RuntimeExecutor and keeps it alive across requests.
    For warm strategies: GraphExecutor weights persist in VRAM via _persistent flag.
    For cold strategies: weights reload per request but setup is reused.

    For LLM models: manages ConversationSession for multi-turn chat.
    For image/audio/video: each generate() call is independent.
    """

    def __init__(self, model_name: str, hardware_id: str, mode: str = "compiled",
                 max_context: Optional[int] = None, rope_factor: Optional[float] = None, accept_slow: bool = False,
                 defer_slow_consent: bool = False, ssd_stream_budget_mb: int = 0,
                 kv_quant: str = "none", hicache_l2_mb: int = 0,
                 hicache_l3_dir: Optional[str] = None, chunked_prefill_tokens: int = 0,
                 speculative: str = "none", quantize_weights: str = "none", drop_original_weights: bool = False,
                 no_compact: bool = False):
        from neurobrix.core.state.price import validate_max_context
        self.model_name = model_name
        self._one_name: Optional[str] = None     # the served name, bound to the artefact this engine loads (one_name)
        self.hardware_id = hardware_id
        self.mode = mode
        self.max_context = validate_max_context(max_context)
        from neurobrix.core.runtime.long_context import validate_rope_factor
        self._rope_factor = validate_rope_factor(rope_factor) if rope_factor is not None else None
        self.ssd_stream_budget_mb = int(ssd_stream_budget_mb or 0)
        if self.ssd_stream_budget_mb < 0:
            raise ValueError(f"--ssd-stream-budget-mb must be >= 0, got {self.ssd_stream_budget_mb}")
        _branch_door.choose(mode)               # the daemon runs one branch: common code asks the door for its side
        from neurobrix.core.state.price import validate_kv_runtime_options
        self._kv_opts = validate_kv_runtime_options(execution_mode=mode, kv_quant=kv_quant, hicache_l2_mb=hicache_l2_mb, hicache_l3_dir=hicache_l3_dir, chunked_prefill_tokens=chunked_prefill_tokens, no_compact=no_compact)
        from neurobrix.core.state.price import validate_speculative_option, validate_weight_quant_option
        self._speculative = validate_speculative_option(speculative, execution_mode=mode)
        self._quantize_weights = validate_weight_quant_option(quantize_weights)
        self._drop_original_weights = bool(drop_original_weights)
        if self._drop_original_weights and self._quantize_weights == "none":
            raise ValueError("ZERO FALLBACK: --drop-original-weights requires --quantize-weights (e.g. int8)")

        self._pkg = None           # RuntimePackage (immutable)
        self._plan = None          # ExecutionPlan (immutable)
        self._executor = None      # RuntimeExecutor (persistent, setup once)
        self._container = None     # NBXContainer
        self._family = None        # "llm", "image", "audio", "video"
        self._session = None       # ConversationSession (LLM only)
        self._agent_kv = None      # the agent path's KV cache record (complete: one per engine)
        self._agent_folds = []     # the histories the agent path compacted (serving/session.reuse_folds)
        self._is_loaded = False
        self._capabilities = None
        self._warm_serving = False  # True if strategy supports persistent weights
        self._topo_path = None     # the container's topology: its flow's phases decide warm serving
        self._device = None        # Primary device string (set during load)
        # slow-plan consent (the owner's rule 11): the daemon's own (`--accept-slow`) consents to every plan and every
        # descent; a consent to the LOADED plan's pending question (`grant_slow_consent`) covers that plan only, while
        # it stays loaded (`_plan_loaded` clears it); a new descent needs the request's own (`request_consent`)
        self._accept_slow = bool(accept_slow)
        self._slow_consent_granted = False
        self._defer_slow_consent = bool(defer_slow_consent)
        self._slow_plan_assessment = None       # the loaded plan's slow-plan assessment (`_plan_loaded`)
        self._prewarm_deferred = False


    def _build_kv_tier(self, hw_profile, triton_engines):
        from neurobrix.core.state.kv_tier import kv_tier_for
        return kv_tier_for(
            self._plan, hw_profile, backend=_branch_door.module("kv_host_tier"),
            hicache_l2_mb=self._kv_opts["hicache_l2_mb"] or None,
            hicache_l3_dir=self._kv_opts["hicache_l3_dir"],
            engine="triton" if self.mode in triton_engines else "compiled",
            lm_config=(self._pkg.defaults or {}).get("lm_config"),
        )

    def _attach_kv_tier(self, hw_profile, triton_engines) -> str:
        """Attach the KV host tier to `self._executor` and sync it to the executor's active RoPE regime."""
        self._executor.kv_tier, tier_note = self._build_kv_tier(hw_profile, triton_engines)
        if self._executor.kv_tier is not None:
            self._executor.kv_tier.set_rope_regime(getattr(self._executor, "yarn_plan", None))
        return tier_note

    def _build_serving_executor(self, RuntimeExecutor):
        executor = RuntimeExecutor(self._pkg, self._plan, mode=self.mode, keep_host_tier=True)
        executor.kv_quant = self._kv_opts["kv_quant"]
        executor.chunked_prefill_tokens = self._kv_opts["chunked_prefill_tokens"]
        if self._speculative != "none" or self._quantize_weights != "none" or self._drop_original_weights:
            if self.mode == "sequential" or not hasattr(executor, "speculative"):
                raise ValueError(
                    f"ZERO FALLBACK: --speculative / --quantize-weights / --drop-original-weights "
                    f"are not supported in mode {self.mode!r}"
                )
            if self._drop_original_weights and not hasattr(executor, "drop_original_weights"):
                raise ValueError(
                    f"ZERO FALLBACK: --drop-original-weights is not supported in mode {self.mode!r}"
                )
            executor.speculative = self._speculative
            executor.quantize_weights = self._quantize_weights
            if self._drop_original_weights:
                executor.drop_original_weights = True
        return executor

    def _solve_served(self, hw_profile, input_config, request=None):
        """(plan, input config) of this session at `input_config`, by the served planner: at the load, and for a request
        whose axes are not the plan's (`_plan_for`), `request` what it brings. Refused for want of a measurement, it is
        measured once by a process apart (`core/runtime/first_measure`): nothing of the model is on the card here."""
        from neurobrix.core.runtime import first_measure
        from neurobrix.core.state.price import require_ssd_stream_support
        from neurobrix.serving.client import MEASURES_FOR
        from neurobrix.serving.request_plan import request_of
        solve_served = _branch_door.names("prism", "served_prefill", "solve_served")[0]
        kw = require_ssd_stream_support(solve_served, self.mode, self.ssd_stream_budget_mb)
        return first_measure.planned(
            lambda: solve_served(self._container, hw_profile, input_config, mode=self.mode, **kw),
            lambda names: first_measure.measured_for(
                self._container, self.mode, names, input_config, request_of(request or {}), hardware=self.hardware_id,
                accept_slow=self._slow_consented(), env={**os.environ, MEASURES_FOR: str(os.getpid())}))

    def _plan_and_gate_slow(self, hw_profile, input_config):
        from neurobrix.core.slow_consent import SlowPlanConsentRequired
        plan, resolved_cfg = self._solve_served(hw_profile, input_config)
        try:
            self._plan_loaded(self._gate_slow(plan, hw_profile))
        except SlowPlanConsentRequired as asked:
            self._plan_loaded(asked.assessment)
            if not self._defer_slow_consent:
                raise
            self._prewarm_deferred = True
        return plan, resolved_cfg

    def _plan_loaded(self, assessment) -> None:
        """The daemon now holds a plan whose slow-plan assessment is `assessment` (None: no plan, unloaded): loaded,
        reloaded, or re-planned after a device out-of-memory (`_adopt_plan`). A consent given to the plan it replaces
        covered that plan only: it is cleared, and a slow plan asks again (`slow_plan_consent_pending`)."""
        self._slow_plan_assessment, self._slow_consent_granted = assessment, False

    def _gate_slow(self, plan, hw_profile):
        """The slow-plan consent of `plan` (the one served at load, or one a request's re-plan gives, `Replan.consent`):
        returns its assessment when it needs none or the user gave it, else raises `SlowPlanConsentRequired`, the named
        question. A new plan is a new descent: the consent given to the plan loaded before it does not cover it."""
        from neurobrix.core.slow_consent import SlowPlanConsentRequired
        stamp_plan = _branch_door.names("prism", "slow_plan", "stamp_plan")[0]
        assessment = stamp_plan(plan, hw_profile)
        if assessment.requires_slow_consent and not self._slow_consented():
            raise SlowPlanConsentRequired(self.model_name, assessment)
        return assessment

    def _slow_consented(self) -> bool:
        """Whether a NEW slow plan may run now (a descent: a plan loaded, or one a re-plan gives): the daemon started
        with `--accept-slow`, or the consent of the request running on this thread (`core.slow_consent.request_consent`).
        A consent given to the loaded plan's pending question (`grant_slow_consent`) covers that plan only: before, it
        stayed session-wide, and after one consenting request every later request that ran out of device memory
        descended to a slower plan unasked."""
        from neurobrix.core.slow_consent import request_consented
        return self._accept_slow or request_consented()

    def _maybe_prewarm(self) -> None:
        if not self._prewarm_deferred:
            self._prewarm()

    def slow_plan_consent_pending(self):
        assessment = self._slow_plan_assessment
        if (assessment is not None and assessment.requires_slow_consent
                and not (self._accept_slow or self._slow_consent_granted)):
            return assessment
        return None

    def slow_plan_label(self) -> Optional[str]:
        """The label of the slow plan the daemon serves now (its strategy as the consent names it), else None: every
        response it serves carries it (`core.slow_consent.SLOW_PLAN_HEADER`), consented or not."""
        assessment = self._slow_plan_assessment
        return str(assessment.strategy_label) if assessment is not None and assessment.requires_slow_consent else None

    def grant_slow_consent(self, asked) -> bool:
        """Consent to the pending slow plan the caller was asked about (`asked`: the assessment its
        `slow_plan_consent_pending` check returned): it covers that plan while it stays loaded (`_plan_loaded`). Run on
        the daemon's engine thread, the one a re-plan is adopted on (`_adopt_plan`), so the plan cannot change under it.
        Granted only while `asked` is still the loaded plan's assessment (each plan loaded is stamped anew:
        `stamp_plan`); a plan adopted since the check is a new descent, which this consent never covers: False, nothing
        granted, and that plan asks for its own consent."""
        if asked is None or asked is not self._slow_plan_assessment:
            return False
        self._slow_consent_granted = True
        if self._prewarm_deferred:
            self._prewarm_deferred = False
            self._prewarm()
        return True

    def _served_input_config(self, manifest: dict, cached_defaults: dict, cache_path: Path):
        """The request the session's plan is solved for: one that names nothing, at the container's own output size and
        frame count, with the facts of its flow and the session's own choices (context, weight width, speculation)."""
        InputConfig = _branch_door.names("prism", "", "InputConfig")[0]
        # Same cascade as the CLI, same refusal. 1024/1024/8 stood here and made
        # the serving path plan for a request nobody sent - and it is the SAME
        # InputConfig the CLI now fills from the request.
        # The container's own output size, as the executor renders it (one authority).
        _topo_path = self._topo_path
        _topology = json.load(open(_topo_path, encoding="utf-8")) if _topo_path.exists() else {}
        # by the rule each request is sized with (serving/request_plan.py), of a request that names nothing
        from neurobrix.cli.commands.run import planned_size
        from neurobrix.core.runtime.resolution.container_size import vae_scale_factor
        height, width = planned_size(None, cached_defaults, cache_path)
        vae_scale = vae_scale_factor(cache_path)
        num_frames, temporal_compression = _temporal_axis(cached_defaults, cache_path)

        # the flow's per-component facts, as a run's plan reads them (`run.request_input_config`): the generation
        # head's one row, the generating model's prompt rows
        FlowBindings = _branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
        # the batch (one item a request; doubled where the container's guidance is in force), by the rule a run
        # plans with
        served_plan_fields = _branch_door.names("prism", "request_config", "served_plan_fields")[0]
        from neurobrix.core.components.text_to_phonemes import longest_segment
        return InputConfig(
            seq_len=longest_segment(_topology, cache_path),
            **served_plan_fields(cached_defaults, _topology, cache_path),
            height=height,
            width=width,
            vae_scale=vae_scale,
            num_frames=num_frames,
            temporal_compression=temporal_compression,
            flow=(FlowBindings(json.load(open(_topo_path, encoding="utf-8")), cache_path, manifest.get("model_name"))
                  if _topo_path.exists() else None),
            # the weights `--quantize-weights` casts, priced at the width the served model holds them in, and the
            # captured decode steps a speculating session keeps
            max_context=self.max_context, rope_factor=getattr(self, '_rope_factor', None), quantize_weights=self._quantize_weights, speculative=self._speculative,
            kv_quant=self._kv_opts["kv_quant"],
        )

    def load(self) -> None:
        """
        One-time setup: container -> Prism -> RuntimeExecutor.setup().

        After this call, the engine is ready to serve requests.
        First request loads weights into VRAM. For warm strategies,
        weights persist across all subsequent requests.
        """
        from neurobrix.nbx import NBXContainer
        from neurobrix.core.runtime.loader import NBXRuntimeLoader
        from neurobrix.cli.utils import find_model

        t_start = time.time()

        # 1. Find model
        nbx_path = find_model(self.model_name)

        # 2. Load container
        self._container = NBXContainer.load(str(nbx_path))
        manifest = whole_manifest(self._container)        # a partial install is refused by name before any plan
        self._family = manifest.get("family")

        # 3. Solve Prism allocation, on the profile every launch plans with (the first-launch measurements asked)
        cache_path = self._container._cache_path
        launch_profile = _branch_door.names("prism", "loader", "launch_profile")[0]
        hw_profile = launch_profile(self.hardware_id, self.mode, container_dir=cache_path)
        defaults_path = cache_path / "runtime" / "defaults.json"
        cached_defaults = json.loads(defaults_path.read_text(encoding="utf-8")) if defaults_path.exists() else {}

        self._hw_profile = hw_profile
        self._topo_path = cache_path / "topology.json"    # its flow's phases decide warm serving
        input_config = self._input_config = self._served_input_config(manifest, cached_defaults, cache_path)
        self._pkg = NBXRuntimeLoader().load(str(nbx_path))

        # A model whose input size only a request brings (an upscaler's photo) has no plan to ask for yet: its first
        # request is planned at its own size, before its first step (`_plan_for`).
        from neurobrix.serving.request_plan import waits_for_a_request
        waits = waits_for_a_request(input_config, cache_path)
        if not waits:
            self._stand_up(input_config, self._plan_and_gate_slow)

        t_load = time.time() - t_start
        self._one_name = self._name_on_disk()          # the name of the artefact just loaded, bound with it
        self._is_loaded = True
        from neurobrix.core.workspace import weight_reader_said
        launch_lines = _branch_door.names("prism", "", "launch_lines")[0]
        _read = weight_reader_said()
        if _read is not None:                # a cold-serving plan reads at its first request: said there by its loads
            launch_lines.say("loaded", _read)

        if waits:
            _log.info(f"[NeuroBrix] {self.model_name} is ready: the plan is made at the size of the first image")
            return
        _log.debug(f"[NeuroBrix] {self.model_name} | {self.hardware_id} | {self._plan.strategy} | Ready in {t_load:.2f}s")

        if not self._warm_serving:
            _log.debug("[NeuroBrix] Cold serving - weights reload per request, setup/context persists")

    def _stand_up(self, input_config, plan_at) -> None:
        """The plan at `input_config` (`plan_at`: the load's planner or a request's) and the executor that serves under
        it, its weights loaded where the plan keeps them. Nothing is built when the plan is refused."""
        hw_profile = self._hw_profile
        # the session's plan, its prefill chunk raised while the plan holds (pytorch/prism/served_prefill.py)
        self._plan, self._input_config = plan_at(hw_profile, input_config)

        # Resolve primary device from plan
        self._device = self._plan.primary_device

        # Apply CPU optimizations from hardware profile
        if hw_profile.cpu:
            apply_cpu_config = _branch_door.names("prism", "cpu_config", "apply_cpu_config")[0]
            apply_cpu_config(cpu=hw_profile.cpu, strategy=self._plan.strategy, device_count=hw_profile.device_count,
                             mode=self.mode)

        # Determine warm serving compatibility
        # loading_mode is set by Prism solver based on strategy type:
        #   eager = weights stay in VRAM (single_gpu, pp, fgp, tp)
        #   lazy  = weights reload per request (pp_lazy, lazy_sequential, zero3)
        self._warm_serving = self._resolve_warm_serving(self._plan, self._topo_path)

        # Create RuntimeExecutor and run one-time setup
        # Data-driven hardware capability surface for Triton kernel wrappers. Gated on the Triton
        # engines (the solver's own set), as `cli/commands/run.py` gates on the mode: the ATen path never touches it, and it reads the Triton
        # branch's fp64 key, which refuses a device-less or mixed profile.
        TRITON_ENGINES = _branch_door.names("prism", "runtime_widths", "TRITON_ENGINES")[0]
        if self.mode in TRITON_ENGINES:
            _branch_door.module("dtype", mode="triton").declare_hardware_profile(hw_profile)
        from neurobrix.cli.commands.run import growth_baseline
        self._growth = growth_baseline(self.mode, hw_profile)        # read before the executor exists, as `run` does
        self._executor = self._build_serving_executor(
            _branch_door.module("core.runtime", "executor").RuntimeExecutor)
        tier_note = self._attach_kv_tier(hw_profile, TRITON_ENGINES)
        _log.debug(f"[NeuroBrix] {tier_note}")
        if self.holds_decode_session():
            reach, source = self.session_reach()
            _log.info(f"[NeuroBrix] served context: up to {reach} positions a session ({source})")
            if self.context_line():
                _log.info(f"[NeuroBrix] {self.context_line()}")

        # Set persistent mode BEFORE setup/execute so GraphExecutors get the flag
        if self._warm_serving:
            self._executor.hold_components(True)

        self._executor.setup()

        # Pre-warm weights for warm strategies (deferred when waiting for HTTP slow-plan consent)
        self._maybe_prewarm()

    def _prewarm(self) -> None:
        """Step 7 of `load`: a warm strategy loads its weights into VRAM now, not on the first request."""
        # Only LLM family benefits from a tiny text warmup. Other families
        # (tts, stt, audio_llm, vlm, multimodal, image, upscaler, video) need
        # real-modality inputs (audio, image, etc.) or have multi-step paths
        # that don't respond to "warmup" + max_tokens=1 - skip warmup for them.
        from neurobrix.core.runtime.output_dispatch import family_uses_text_warmup
        if self._warm_serving and family_uses_text_warmup(self._family or ""):
            warmup_inputs = {
                "global.prompt": "warmup",
                "global.max_tokens": 1,
                "global.chat_mode": True,
            }
            # The warmup is no request of the user's: it measures no precision record (the first real request does).
            from neurobrix.core.dtype import calibration as _cal
            with _cal.unmeasured_request():
                self._executor.execute(warmup_inputs)

    def generate(self, prompt: str = "", **kwargs) -> Dict[str, Any]:
        """
        Single-shot generation. Reused executor, fresh variable resolution.

        Works for ALL families. Returns structured result dict. It is `generate_steps` run to its end.
        """
        from neurobrix.core.runtime.steps import drain
        return drain(self.generate_steps(prompt, **kwargs))

    #: A request key that rides to the executor as the input of the same name; a key left out of the request is not sent.
    _GENERATE_INPUTS = {"steps": "global.num_inference_steps", "height": "global.height", "width": "global.width",
                        "cfg": "global.guidance_scale", "temperature": "global.temperature",
                        "repetition_penalty": "global.repetition_penalty", "presence_penalty": "global.presence_penalty", "top_k": "global.top_k", "top_p": "global.top_p", "min_p": "global.min_p",
                        "max_tokens": "global.max_tokens", "mode": "global.mode", "speaker": "global.speaker", "no_voice": "global.no_voice",
                        **{name: f"global.{name}" for name in (*SPOKEN, *SPEECH, *ASKED)},
                        "reference_audio": "global.reference_audio", "reference_text": "global.reference_text",
                        "num_frames": "global.num_frames", "fps": "global.fps", "negative_prompt": "global.negative_prompt",
                        "cfg_2": "global.guidance_scale_2", "image_cfg": "global.image_guidance_scale", "reference_guidance": "global.reference_guidance", "translate_prompt": "global.translate_prompt", "control_scale": "global.control_scale",
                        "enable_thinking": "global.enable_thinking", "system": "global.system",
                        "rope_factor": "global.rope_factor", "word_timestamps": "global.word_timestamps", "output_format": "global.output_format",
                        "beam_size": "global.beam_size", "best_of": "global.best_of", "patience": "global.patience",
                        "length_penalty": "global.length_penalty",
                        "condition_on_previous_text": "global.condition_on_previous_text",
                        "compression_ratio_threshold": "global.compression_ratio_threshold",
                        "logprob_threshold": "global.logprob_threshold", "no_speech_threshold": "global.no_speech_threshold",
                        "clip_timestamps": "global.clip_timestamps",
                        "hallucination_silence_threshold": "global.hallucination_silence_threshold",
                        "suppress_tokens": "global.suppress_tokens", "carry_initial_prompt": "global.carry_initial_prompt",
                        "prepend_punctuations": "global.prepend_punctuations", "append_punctuations": "global.append_punctuations",
                        "decoding_strategy": "global.decoding_strategy", "score_norm": "global.score_norm",
                        "softmax_temperature": "global.softmax_temperature", "maes_num_steps": "global.maes_num_steps",
                        "maes_prefix_alpha": "global.maes_prefix_alpha", "maes_expansion_gamma": "global.maes_expansion_gamma",
                        "maes_expansion_beta": "global.maes_expansion_beta", "segment_gap_threshold": "global.segment_gap_threshold", "ngram_lm_model": "global.ngram_lm_model", "ngram_lm_alpha": "global.ngram_lm_alpha", "from_cli": "global.from_cli",
                        "documents": "global.documents", "controls": "global.controls", "chat_template_kwargs": "global.chat_template_kwargs",
                        "num_images": "global.num_images", "pag_scale": "global.pag_scale",
                        "guidance_mode": "global.guidance_mode", "decoder": "global.decoder",
                        "scheduler": "global.scheduler", "flow_shift": "global.flow_shift",
                        "guidance_type": "global.guidance_type", "apg_mode": "global.apg_mode",
                        "stg_scale": "global.stg_scale", "stg_layers": "global.stg_layers",
                        "step_spacing": "global.step_spacing", "motion_score": "global.motion_score", "lora_path": "global.lora_path", "lora_scale": "global.lora_scale",
                        "style": "global.style", "cfg_normalization": "global.cfg_normalization",
                        "cfg_truncation": "global.cfg_truncation", "guidance_interval": "global.guidance_interval",
                        "interval_guidance": "global.guidance_interval", "reference_image": "global.reference_image",
                        "outscale": "global.outscale", "alpha_upsampler": "global.alpha_upsampler",
                        "ext": "global.ext", "tile": "global.tile", "tile_pad": "global.tile_pad",
                        "tile_overlap": "global.tile_overlap", "pre_pad": "global.pre_pad",
                        "patches_size": "global.patches_size", "padding": "global.padding",
                        "pad_size": "global.pad_size", "batch_image_index": "global.batch_image_index",
                        "mask_path": "global.mask_path", "input_video": "global.input_video", "duplex": "global.duplex", "duplex_window": "global.duplex_window", "duplex_input": "global.duplex_input", "duplex_output": "global.duplex_output"}
    #: What a request to a model that answers about what it sees or hears states beside: its turns, and the functions it may call.
    _CONVERSATION_INPUTS = {"messages": "global.messages", "tools": "global.tools"}

    def _converses(self) -> bool:
        """The served model answers about what it sees or hears."""
        flow = (getattr(self._pkg, "topology", None) or {}).get("flow") or {}
        return bool(flow.get("vlm")) or flow.get("type") == "audio_llm"

    def has_duplex_support(self) -> bool:
        """True when the loaded container declares `topology.json :: flow.duplex`."""
        pkg = getattr(self, "_pkg", None)
        if pkg is None or not getattr(pkg, "topology", None):
            return False
        from neurobrix.core.config.duplex_contract import has_duplex_contract
        return has_duplex_contract(pkg.topology)

    def get_duplex_runner(self, *, duplex_window: Optional[str] = None):
        """Return the active flow's duplex runner, replanning with `duplex=True` when needed."""
        if not self.has_duplex_support():
            raise ValueError(
                f"Model {self.one_name()!r} does not declare flow.duplex in its container topology."
            )
        params: Dict[str, Any] = {"duplex": True}
        if duplex_window is not None:
            params["duplex_window"] = duplex_window
        if self._input_config is not None:
            self._plan_for(params)
        flow = getattr(self, "_flow", None)
        if flow is not None and callable(getattr(flow, "duplex_runner", None)):
            return flow.duplex_runner()
        executor = getattr(self, "_executor", None)
        if executor is not None and callable(getattr(executor, "duplex_runner", None)):
            return executor.duplex_runner()
        cached = getattr(self, "_duplex_runner", None)
        if cached is not None and getattr(self, "_duplex_executor", None) is executor:
            return cached
        if executor is None:
            raise RuntimeError("Duplex runner requested before the serving executor was initialized.")
        inputs: Dict[str, Any] = {"global.duplex": True, "global.duplex_open_runner": True}
        if duplex_window is not None:
            inputs["global.duplex_window"] = duplex_window
        opened = executor.execute(inputs)
        runner = opened.get("duplex_runner") if isinstance(opened, dict) else None
        if runner is None:
            raise RuntimeError("Flow executor did not return a duplex_runner for global.duplex_open_runner.")
        self._duplex_runner = runner
        self._duplex_executor = executor
        return runner

    def _settle(self, prompt: str, kwargs, asked=None) -> Optional[str]:
        """Take what the served model does not read off the request, said in one line, and refuse the image it cannot do
        without; `asked`, the request as its plan reads it, takes the values it runs as; returns the mode it runs as (`core/runtime/request_options`, the command line's own reader)."""
        from neurobrix.core.runtime.request_options import model_of, refuse_a_missing_input, settle
        pkg = self._pkg
        model = model_of(self._container._cache_path, pkg.manifest, pkg.topology, pkg.defaults)
        settled = settle(model, {**kwargs, "prompt": prompt}, mode_required=False)
        for name in settled.unread:
            kwargs.pop(name, None)
            if asked is not None:
                asked.pop(name, None)
        kwargs.update(settled.runs_as)
        if asked is not None:
            asked.update(settled.runs_as)
        if settled.said:
            _log.info(settled.said)
        refuse_a_missing_input(model, {"prompt": prompt, **kwargs}, settled.mode)
        return settled.mode

    def _request_inputs(self, prompt: str, kwargs, asked=None):
        """The executor inputs of a `generate` request (the same structure `cmd_run` builds) and the upscaler's original
        size, when its image rides. An option the model does not read is dropped (`_settle`); a key that is no option of the
        engine is refused before the model runs."""
        mode = self._settle(prompt, kwargs, asked)
        inputs = {} if mode is None else {"global.mode": mode}
        prompt = kwargs.pop("prompt", prompt)                   # the turns of a conversation say it in its place
        if prompt:
            inputs["global.prompt"] = prompt
        if "audio_path" in kwargs and kwargs["audio_path"]:
            inputs["global.audio_path"] = kwargs.pop("audio_path")
        cache_path = self._container._cache_path
        video_path, mask_path = kwargs.pop("video_path", None), kwargs.pop("mask_path", None)
        detail = asked_detail(kwargs)
        _upscale_orig_hw = None
        if video_path or any(kwargs.get(name) for name in ("image_path", "last_image_path")):
            # Image input through the shared CLI/daemon brick - single source of truth (output_dispatch pattern,
            # R30-agnostic: preprocessing is boundary I/O feeding both engines).
            from neurobrix.core.module.vision.input_processor import prepare_image_inputs
            from neurobrix.core.runtime_values import resolve
            inputs.update(prepare_image_inputs(
                self._pkg.topology, self._pkg.manifest.get("model_name"),
                kwargs.pop("image_path", None), cache_path,
                height=kwargs.get("height"), width=kwargs.get("width"),
                num_frames=resolve("num_frames", None, self._pkg.defaults,
                                   extra=[("the request", kwargs.get("num_frames"))], default=None),
                last_image_path=kwargs.pop("last_image_path", None), video_path=video_path,
                video_at=kwargs.pop("video_at", None), video_frames=kwargs.pop("video_frames", None), detail=detail,
                mode=kwargs.get("mode")))
            # Upscaler metadata, not a runtime input: rides on the result so save_output can crop to exactly orig x scale
            # (D-UPSCALE-SERVING-CROP).
            _upscale_orig_hw = inputs.pop("_upscale_orig_hw", None)
        if kwargs.get("strength") is not None:
            from neurobrix.core.flow.latent_conditioning import validate_strength
            from neurobrix.core.flow.picture_start import zero_is_a_strength
            inputs["global.strength"] = validate_strength(kwargs["strength"], zero=zero_is_a_strength(
                self._container.cache_path, self._pkg.topology, self._pkg.manifest["model_name"]))
        for key, name in {**self._GENERATE_INPUTS, **(self._CONVERSATION_INPUTS if self._converses() else {})}.items():
            if key in kwargs and kwargs[key] is not None:
                inputs[name] = kwargs[key]
        if inputs.get("global.messages"):
            from neurobrix.core.module.vision.input_processor import conversation_visuals
            inputs.update(conversation_visuals(self._pkg.topology, cache_path, inputs["global.messages"], detail,
                                               mode=inputs.get("global.mode"), model_name=self._pkg.manifest.get("model_name")))
        if "chat_mode" in kwargs:
            inputs["global.chat_mode"] = kwargs["chat_mode"]
        if "seed" in kwargs and kwargs["seed"] is not None:
            inputs["global.seed"] = kwargs["seed"]
        from neurobrix.core.module.vision.vace_inputs import prepare_vace_inputs
        _defaults = self._pkg.defaults or {}
        _h = inputs.get("global.height", _defaults.get("height"))
        _w = inputs.get("global.width", _defaults.get("width"))
        _nf = inputs.get("global.num_frames", _defaults.get("num_frames"))
        _ref_imgs = kwargs.get("reference_images") or kwargs.get("reference_image")
        edited = prepare_vace_inputs(cache_path, self._pkg.topology, _defaults, self._pkg.manifest.get("model_name") or "the container",
                                     inputs, height=_h, width=_w, num_frames=_nf, video_path=video_path, mask_path=mask_path, reference_images=_ref_imgs)
        if edited is None and mask_path is not None:        # no video edited under a mask: the denoiser's own mask
            inputs["global.mask_path"] = mask_path
        self._apply_request_extras(inputs, kwargs, cache_path, detail)
        kwargs.refuse_unread(also_read=("prompt",))
        return inputs, _upscale_orig_hw

    def _apply_request_extras(self, inputs: dict, kwargs, cache_path, detail) -> None:
        """Apply VLM video inputs, `--no-resolution-binning`, and `--set` overrides onto executor inputs."""
        if kwargs.get("input_video") and not kwargs.get("duplex") and (self._pkg.topology.get("flow") or {}).get("vlm"):
            from neurobrix.core.module.vision.input_processor import prepare_video_inputs
            inputs.update(prepare_video_inputs(
                self._pkg.topology, self._pkg.manifest.get("model_name"), kwargs["input_video"], cache_path, detail))
        if kwargs.pop("no_resolution_binning", False):
            from neurobrix.core.runtime.resolution.resolution_binning import REQUEST_FLAG
            inputs[REQUEST_FLAG] = False
        set_items = kwargs.pop("set", None)
        if set_items:
            from neurobrix.serving.request_plan import parse_set_overrides
            inputs.update(parse_set_overrides(set_items))

    def _plan_for(self, params: Dict[str, Any]) -> None:
        """The plan of a request, before its first step: the one in force when the request's axes are its own, else the
        one the served planner gives at the request's (`serving/request_plan`), or its refusal by name. Such a request
        runs alone (`batchable`), so no other one reads the plan it replaces."""
        from neurobrix.serving import request_plan
        from neurobrix.core.runtime.lm_facts import decode_lm_component
        cache_path, topology = self._container._cache_path, self._pkg.topology
        decodes = self.holds_decode_session() or decode_lm_component(topology) is not None
        kv_plan = getattr(self._plan, "kv_cache_plan", None) if self._plan is not None else None
        raw_mcl = getattr(kv_plan, "max_cache_len", None)
        max_cache_len = int(raw_mcl) if raw_mcl is not None else None
        asked = request_plan.input_config_of(params, self._input_config, self._pkg.defaults or {}, topology, cache_path,
                                             decodes, max_cache_len=max_cache_len)
        if asked is None and self._executor is not None:
            return
        asked = asked or self._input_config
        if asked.flow is not None:
            refuse_a_state = _branch_door.names("prism", "loop_state", "refuse_a_state_the_loop_cannot_keep")[0]
            refuse_a_state(asked.flow.topology, asked.flow.graph, asked, self.model_name)
        if self._executor is None:              # the load had no size to plan at (`request_plan.waits_for_a_request`)
            self._stand_up(asked, self._plan_asked)
            _log.info(f"[NeuroBrix] planned for this request: {request_plan.said(asked)}")
            return
        if decodes:                             # the histories kept beside the executors a new plan rebuilds
            self.new_conversation()
            self._agent_kv, self._agent_folds = None, []
            self._executor.release_kept_kv_caches()
        solved = {}

        def solve():
            plan, solved["config"] = self._plan_asked(self._hw_profile, asked, params)
            return plan
        changed = self._executor.replan_between_requests(
            solve, persistent=lambda plan: self._resolve_warm_serving(plan, self._topo_path))
        self._input_config = solved["config"]
        _log.info(f"[NeuroBrix] planned again for this request: {request_plan.said(asked)}"
                  + (f"; re-placed {', '.join(changed)}" if changed else "; every component stays as it was placed"))
        self._adopt_plan(self._executor.plan)

    def _plan_asked(self, hw_profile, asked, request=None):
        """(plan, input config) of a request at its own axes `asked`, or its refusal by name before anything runs: no plan
        holds it, the plan's execution door is closed, or it is slow and the user has not consented."""
        from neurobrix.serving import request_plan
        try:
            plan, config = self._solve_served(hw_profile, asked, request)
        except RuntimeError as refusal:
            before = (":" if self._plan is None else
                      f" is not the size the daemon planned ({request_plan.said(self._input_config)}"
                      f"{request_plan.said_beyond(asked, self._input_config, self._pkg.topology)}), and planned again")
            raise RuntimeError(f"this request ({request_plan.said(asked)}){before} no plan holds it; nothing ran:\n"
                               f"{refusal}") from refusal
        if getattr(plan, "execution_door", None):
            raise RuntimeError(f"this request ({request_plan.said(asked)}) does not fit; nothing ran:\n"
                               f"{plan.execution_door}")
        assessment = self._gate_slow(plan, hw_profile)
        if self._plan is None:
            self._plan_loaded(assessment)
        return plan, config

    def _maybe_run_http_upscaler_advanced(self, inputs: Dict[str, Any], asked: Dict[str, Any]):
        """Run shared `upscale_pipeline` for HTTP upscaler requests (preserves alpha/gray/16-bit/outscale/video/faces, B1/B2/B10)."""
        if self._family != "upscaler":
            return None
        from pathlib import Path
        import tempfile
        from neurobrix.core.module.vision.upscale_patches import tiling_of
        from neurobrix.core.module.vision.upscale_pipeline import (
            container_upscale_scale, extract_upscale_options, extract_upscaler_output_np, run_upscale_path,
        )
        src = asked.get("input_video") or asked.get("image_path")
        if not src:
            return None
        opts = extract_upscale_options(asked)
        adv_keys = ("outscale", "alpha_upsampler", "ext", "input_video", "fps", "pre_pad", "pad_size")
        needs_adv = any(opts.get(k) is not None for k in adv_keys) or bool((tiling_of(self._pkg.cache_path) or {}).get("pre_pad"))
        if not needs_adv and Path(str(src)).is_file():
            from neurobrix.core.module.vision.upscale_io import image_needs_advanced_io
            needs_adv = image_needs_advanced_io(Path(str(src)))
        if not needs_adv:
            return None
        from neurobrix.cli.commands.upscale import find_input_variable
        input_var = find_input_variable(self._pkg.topology)
        def _run_arr(arr_nchw, tile_ov):
            res = self._executor.execute({input_var: arr_nchw, **tile_ov})
            return extract_upscaler_output_np(res, self._executor, self._pkg)
        scale = container_upscale_scale(self._pkg.cache_path, self._pkg.topology)
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / ("out.mp4" if asked.get("input_video") else "out.png")
            saved = run_upscale_path(Path(str(src)), out_p, self._pkg.cache_path, scale, _run_arr, opts, topology=self._pkg.topology)
            return {"_prebuilt_bytes": saved[0].read_bytes(), "_prebuilt_ext": saved[0].suffix}

    def generate_steps(self, prompt: str = "", **kwargs):
        """`generate` as the units of its request (a generator that returns the result dict): what a worker that
        interleaves requests drives (serving/worker.py)."""
        if not self._is_loaded:
            raise RuntimeError("ZERO FALLBACK: Engine not loaded. Call load() first.")
        constraint = self._constraint_of(kwargs.pop("grammar", None))
        asked, kwargs = {**kwargs, "prompt": prompt}, _ReadKeys(kwargs)
        inputs, _upscale_orig_hw = self._request_inputs(prompt, kwargs, asked)
        self._check_generate_context(prompt, asked, inputs)
        self._plan_for(asked)
        if "global.seed" in inputs:
            device_seed(self._device, inputs["global.seed"])        # on the device of the plan the request runs under

        # Execute
        from neurobrix.core.runtime.phase_trace import mark as _phase_mark
        from neurobrix.core.runtime import run_timings as _run_timings
        _run_timings.reset()  # one ledger per request (core/runtime/run_timings.py)
        t_start = time.time()
        device_sync(self._device)
        _phase_mark("engine.execute.begin")

        self.__dict__["_live_step_requests"] = self.__dict__.get("_live_step_requests", 0) + 1
        try:
            adv_up = self._maybe_run_http_upscaler_advanced(inputs, asked)
            outputs = adv_up if adv_up is not None else (yield from self._execute_steps(inputs, **({"constraint": constraint} if constraint is not None else {})))
        finally:
            self.__dict__["_live_step_requests"] = max(0, self.__dict__.get("_live_step_requests", 1) - 1)
            self._release_cold_request()

        device_sync(self._device)
        _phase_mark("engine.execute.end")
        t_total = time.time() - t_start

        # Build result - DATA-DRIVEN by family output_format
        extract_result = _branch_door.module("core.runtime", "output_dispatch").extract_result
        result = {"timing": {"total_s": round(t_total, 3)}, "family": self._family}
        if isinstance(outputs, dict) and "global.duplex_result" in outputs:
            dr = outputs["global.duplex_result"]
            result["duplex_result"] = dr
            if isinstance(dr, dict):
                result["output_path"] = dr.get("output_path")
                result["duplex_json"] = dr.get("sidecar_path")
                result["duplex_units"] = dr.get("units", [])
        elif isinstance(outputs, dict) and "_prebuilt_bytes" in outputs:
            result["outputs"] = outputs
        else:
            result.update(extract_result(outputs, self._family or "",
                                         self._executor,
                                         mode=inputs.get("global.mode") or kwargs.get("mode")))
        if result.get("token_ids"):
            result.update(self._reply_of(inputs, result["token_ids"]))
        if _upscale_orig_hw is not None:
            # Metadata for save_output's exact-size crop
            # (D-UPSCALE-SERVING-CROP) - the server passes it back.
            result["_upscale_orig_hw"] = _upscale_orig_hw
        return result

    def _reply_of(self, inputs: Dict[str, Any], ids: list) -> Dict[str, Any]:
        """What a request's answer `ids` says beside its text: the bound they were decoded under, and for a conversation
        whose model reasons, its answer (`content`) apart from its reasoning (`reasoning_content`)."""
        bound = self._max_tokens(inputs)
        said = {} if bound is None else {"max_tokens": int(bound)}
        if inputs.get("global.messages"):
            from neurobrix.serving.openai_api.turn import marks_of_a_request, read_reply
            tokenizer = self._executor.modules.get("tokenizer")
            marks, opens = marks_of_a_request(self._pkg, tokenizer, inputs)
            if marks is not None:
                turn = read_reply(tokenizer, ids, marks, opens)
                said.update(content=turn.content, reasoning_content=turn.reasoning)
        return said

    def _constraint_of(self, grammar):
        """The decode constraint of a request's grammar (core/state/constraint.constraint_for), None for none; its
        vocabulary is kept from one request to the next."""
        from neurobrix.core.state.constraint import constraint_for
        return constraint_for(grammar, self._executor.modules["tokenizer"] if grammar is not None else None,
                              self.__dict__.setdefault("_grammar_vocabs", {}))

    @staticmethod
    def _decode_inputs(params: Dict[str, Any]) -> Dict[str, Any]:
        """The decode settings of a chat or complete request, as executor
        inputs; a params key not read here is refused before anything runs."""
        params = _ReadKeys(params)
        inputs: Dict[str, Any] = {}
        if "temperature" in params and params["temperature"] is not None:
            inputs["global.temperature"] = params["temperature"]
        if "repetition_penalty" in params and params["repetition_penalty"] is not None:
            inputs["global.repetition_penalty"] = params["repetition_penalty"]
        if "presence_penalty" in params and params["presence_penalty"] is not None:
            inputs["global.presence_penalty"] = params["presence_penalty"]
        if "top_k" in params and params["top_k"] is not None:
            inputs["global.top_k"] = params["top_k"]
        if "top_p" in params and params["top_p"] is not None:
            inputs["global.top_p"] = params["top_p"]
        if "min_p" in params and params["min_p"] is not None:
            inputs["global.min_p"] = params["min_p"]
        if "max_tokens" in params and params["max_tokens"] is not None:
            inputs["global.max_tokens"] = params["max_tokens"]
        if "seed" in params and params["seed"] is not None:
            inputs["global.seed"] = params["seed"]
        if "enable_thinking" in params and params["enable_thinking"] is not None:
            inputs["global.enable_thinking"] = bool(params["enable_thinking"])
        if "rope_factor" in params and params["rope_factor"] is not None:
            inputs["global.rope_factor"] = float(params["rope_factor"])
        params.refuse_unread()
        return inputs

    @staticmethod
    def _carry_thinking(decode: Dict[str, Any], ctk: Optional[Dict[str, Any]]) -> None:
        """Carry `enable_thinking` from `chat_template_kwargs` into `decode` so `without_thinking` (Amendment 60) activates."""
        if ctk and ctk.get("enable_thinking") is not None and "global.enable_thinking" not in decode:
            decode["global.enable_thinking"] = bool(ctk["enable_thinking"])

    def _ensure_yarn_for(self, prompt_tokens: int, request_max_tokens: Optional[int],
                         rope_factor: Optional[float]) -> "tuple[Optional[str], Optional[int]]":
        """ONE decision for every served door: chooses YaRN plan & active window, raises MustWait if a live sibling
        holds a different table, else rebuilds component and clears KV on switch. No-op without `long_context`."""
        from neurobrix.core.runtime.long_context import parse_long_context, resolve_yarn_turn
        if parse_long_context(self._pkg.defaults) is None:
            return None, None
        eff_rf = rope_factor if rope_factor is not None else getattr(self, "_rope_factor", None)
        plan, active_window = resolve_yarn_turn(
            self._pkg.defaults, prompt_tokens, request_max_tokens,
            rope_factor=eff_rf, max_context=getattr(self, "max_context", None),
        )
        prev = getattr(self._executor, "yarn_plan", None)
        if plan != prev:
            if self._has_live_requests():
                from neurobrix.core.serving.request_scope import MustWait
                raise MustWait(
                    f"ZERO FALLBACK: long-context RoPE table switch ({getattr(prev, 'factor', None)} -> "
                    f"{getattr(plan, 'factor', None)}) must wait for live requests on this executor to finish"
                )
        setter = getattr(self._executor, "set_yarn_plan", None)
        if setter is None or not setter(plan):
            return None, active_window
        if self._agent_kv is not None:
            self._agent_kv.forget()
        if self._session is not None:
            self._session.kv.forget()
        if plan is None:
            return f"context back in native window; rebuilt '{prev.component}' with native RoPE and re-prefilled conversation", active_window
        return f"long context active (YaRN factor={plan.factor}, window={plan.window}); rebuilt '{plan.component}' and re-prefilled conversation", active_window

    def _generate_from_token_ids(self, token_ids: list, decode: Dict[str, Any], kv_session=None,
                                 constraint=None) -> Dict[str, Any]:
        """The chat path's generation from token ids, run to its end (`_generate_from_token_ids_steps` drained)."""
        from neurobrix.core.runtime.steps import drain
        return drain(self._generate_from_token_ids_steps(token_ids, decode, kv_session=kv_session, constraint=constraint))

    def _generate_from_token_ids_steps(self, token_ids: list, decode: Dict[str, Any], kv_session=None, constraint=None):
        """
        Generate from pre-tokenized token IDs (chat path).

        Bypasses TextProcessor entirely - token IDs already include chat template,
        special tokens, and generation prompt. No double-BOS possible.
        `decode` is what `_decode_inputs` built from the request. `kv_session`: the
        session whose KV cache the request continues (core/state/kv_session.py).
        """
        if not self._is_loaded:
            raise RuntimeError("ZERO FALLBACK: Engine not loaded. Call load() first.")

        # Build inputs with pre-tokenized IDs instead of string prompt
        reach, source = (kv_session.ceiling, kv_session.source) if kv_session is not None else self.session_reach()
        inputs = {
            "global.input_token_ids": token_ids,
            "global.chat_mode": False,  # Template already applied
            **decode,
            # the decode bound the request or container declares, else the reach left after this prompt
            "global.max_tokens": self._decode_bound(decode, len(token_ids), reach, source),
        }
        if "global.seed" in inputs:
            device_seed(self._device, inputs["global.seed"])

        # Execute
        from neurobrix.core.runtime.phase_trace import mark as _phase_mark
        from neurobrix.core.runtime import run_timings as _run_timings
        _run_timings.reset()  # one ledger per request (core/runtime/run_timings.py)
        t_start = time.time()
        device_sync(self._device)
        _phase_mark("engine.execute.begin")

        try:
            outputs = yield from self._execute_steps(inputs, kv_session=kv_session,
                                                     **({"constraint": constraint} if constraint is not None else {}))
        finally:
            self._release_cold_request()

        device_sync(self._device)
        _phase_mark("engine.execute.end")
        t_total = time.time() - t_start

        result = {"timing": {"total_s": round(t_total, 3)}, "family": self._family,
                  "cached_tokens": int(outputs.get("global.cached_tokens", 0))}
        result.update(self._extract_llm_output(outputs))
        return result

    def _window(self, rope_factor: Optional[float] = None) -> int:
        """The model's largest served context window (native or YaRN ceiling, capped by --max-context)."""
        from neurobrix.core.runtime.long_context import max_long_context_window
        eff_rf = rope_factor if rope_factor is not None else getattr(self, "_rope_factor", None)
        return max_long_context_window(self._pkg.defaults, self.max_context, rope_factor=eff_rf) or 0

    def _check_generate_context(self, prompt: str, asked: Dict[str, Any], inputs: Dict[str, Any]) -> None:
        """Refuse a `generate` request whose full prompt (text, system, expanded image/video/audio positions, voice)
        exceeds the model's context window (`lm_config.max_position_embeddings`), before planning or execution."""
        from neurobrix.core.runtime.lm_facts import answers_in_words, defaults_of_the_request
        from neurobrix.core.runtime.prompt_length import model_context_window, refuse_past_window, run_prompt_tokens
        defaults = getattr(self._pkg, "defaults", None) or {}
        if model_context_window(defaults, self.max_context) is None:
            return
        cache_path = getattr(getattr(self, "_container", None), "_cache_path", None)
        topology = getattr(self._pkg, "topology", None) or {}
        if cache_path is None or not topology:
            raise RuntimeError(
                "ZERO FALLBACK: cannot verify the model context window (lm_config.max_position_embeddings) "
                "without the container cache_path and topology."
            )
        gen_type = ((topology.get("flow") or {}).get("generation") or {}).get("type")
        is_image_creation = gen_type == "autoregressive_image" and not answers_in_words(topology, inputs.get("global.mode"))
        seq_len: Optional[int] = None
        if self._converses() and not is_image_creation:
            from neurobrix.serving import request_plan
            flow = request_plan.flow_of(asked, topology, cache_path, (getattr(self._pkg, "manifest", None) or {}).get("model_name"))
            seq_len = flow.prompt_rows(inputs)
            asked[request_plan.READ] = (flow, seq_len)          # its media are read once: the plan sizes them from here
        elif prompt:
            voice = {f"global.{name}": asked[name] for name in ("speaker", "reference_audio", "reference_text", "no_voice", *ASKED)
                     if asked.get(name) is not None}
            if "global.mode" in inputs:
                voice["global.mode"] = inputs["global.mode"]
            tok = getattr(getattr(self, "_executor", None), "modules", {}).get("tokenizer")
            seq_len = run_prompt_tokens(
                cache_path, prompt, defaults, inputs.get("global.max_tokens"),
                enable_thinking=inputs.get("global.enable_thinking"), system=inputs.get("global.system"),
                voice=voice, chat_mode=inputs.get("global.chat_mode"),
                max_context=self.max_context, tokenizer=tok, check_window=False,
                documents=inputs.get("global.documents"), controls=inputs.get("global.controls"),
                chat_template_kwargs=inputs.get("global.chat_template_kwargs"),
            )
        if seq_len is None:
            return
        _eff_rf = asked.get("rope_factor") if asked.get("rope_factor") is not None else getattr(self, "_rope_factor", None)
        if is_image_creation:
            self._check_image_creation_context(seq_len, defaults, asked, _eff_rf)
            return
        req_defaults = defaults_of_the_request(defaults, topology, inputs)
        if self.holds_decode_session():
            from neurobrix.core.runtime.prompt_length import decode_bound
            _max_win = self._window(rope_factor=_eff_rf)
            if _max_win:
                decode_bound(seq_len, _max_win, "its context window; shorten the prompt or lower --max-tokens", None)
            reach, source = self._reach_for(asked.get("rope_factor"))
            _, active_window = self._ensure_yarn_for(seq_len, asked.get("max_tokens"), asked.get("rope_factor"))
            eff_reach = min(reach, active_window) if active_window is not None else reach
            inputs["global.max_tokens"] = self._decode_bound(inputs, seq_len, eff_reach, source)
        else:
            _, active_window = self._ensure_yarn_for(seq_len, asked.get("max_tokens"), asked.get("rope_factor"))
            refuse_past_window(seq_len, req_defaults, asked.get("max_tokens"), max_context=self.max_context,
                               rope_factor=_eff_rf)
            from neurobrix.core.runtime.long_context import clamp_turn_max_tokens
            clamped = clamp_turn_max_tokens(req_defaults, seq_len, asked.get("max_tokens"), active_window)
            if clamped is not None:
                inputs["global.max_tokens"] = clamped

    def _check_image_creation_context(self, seq_len: int, defaults: Dict[str, Any], asked: Dict[str, Any],
                                      eff_rf: Optional[float]) -> None:
        """Verify `seq_len + image_token_count(defaults)` against window/session reach without injecting `global.max_tokens`."""
        from neurobrix.core.flow.autoregressive import image_token_count
        from neurobrix.core.runtime.prompt_length import refuse_past_reach, refuse_past_window
        img_tokens = image_token_count(defaults)
        if self.holds_decode_session():
            _max_win = self._window(rope_factor=eff_rf)
            if _max_win:
                refuse_past_reach("this prompt needs", seq_len, img_tokens, "the model", _max_win,
                                  "its context window; shorten the prompt")
            reach, source = self._reach_for(asked.get("rope_factor"))
            _, active_window = self._ensure_yarn_for(seq_len, img_tokens, asked.get("rope_factor"))
            eff_reach = min(reach, active_window) if active_window is not None else reach
            refuse_past_reach("this prompt needs", seq_len, img_tokens, "the session", eff_reach, source)
        else:
            self._ensure_yarn_for(seq_len, img_tokens, asked.get("rope_factor"))
            refuse_past_window(seq_len, defaults, asked.get("max_tokens"), max_context=self.max_context,
                               rope_factor=eff_rf, fixed_decode_tokens=img_tokens)

    def holds_decode_session(self) -> bool:
        """The plan carries a KV cache for a decode session (a flow that decodes); an image or audio model does not."""
        return getattr(self._plan, "kv_cache_plan", None) is not None

    def session_reach(self, rope_factor: Optional[float] = None) -> "tuple[int, str]":
        """The positions a served session may hold and their source: core/state/kv_tier.served_reach (the card, then
        the host spill's reach when it is on)."""
        from neurobrix.core.state.kv_tier import served_reach
        return served_reach(getattr(self._plan, "kv_cache_plan", None), self._executor.kv_tier,
                            (self._window(rope_factor=rope_factor) if rope_factor is not None else self._window()))

    def _compacts(self) -> bool:
        """A conversation past the session's reach is compacted (the default), or refused (`--no-compact`)."""
        return not self.__dict__.get("_kv_opts", {}).get("no_compact", False)

    def context_line(self) -> Optional[str]:
        """What the user reads at start-up of the context this machine serves (serving/session.context_line); None for a
        model that keeps no conversation."""
        if not self.holds_decode_session() or not ((self._pkg.defaults or {}).get("context") or {}).get("keeps"):
            return None
        from neurobrix.serving.session import context_line
        return context_line(self.session_reach()[0], self._window(), self._compacts())

    def _has_live_requests(self) -> bool:
        return bool(self.__dict__.get("_live_step_requests", 0) > 0 or getattr(self._executor, "has_live_requests", False))

    def _reach_for(self, rope_factor: Optional[float] = None) -> "tuple[int, str]":
        if rope_factor is not None and getattr(self, "_input_config", None) is not None:
            from neurobrix.serving import request_plan
            asked = request_plan.input_config_of(
                {"rope_factor": float(rope_factor)}, self._input_config, self._pkg.defaults or {},
                self._pkg.topology, getattr(self._pkg, "cache_path", None) or getattr(getattr(self, "_container", None), "_cache_path", None), self.holds_decode_session(),
            )
            if asked is not None:
                if self._has_live_requests():
                    from neurobrix.core.serving.request_scope import MustWait
                    raise MustWait("ZERO FALLBACK: replanning KV cache for rope_factor waits for live requests to finish")
                self._plan_for({"rope_factor": float(rope_factor)})
        return self.session_reach(rope_factor=rope_factor) if rope_factor is not None else self.session_reach()

    def check_context(self, messages: list, tools: Optional[list] = None, chat_template_kwargs: Optional[Dict[str, Any]] = None, **kwargs) -> Optional[str]:
        """Before a completion over `messages` runs. A history past the session's reach is compacted by the turn itself
        (`complete_turn`, serving/session.fit_conversation): its note, if any, comes with the turn's result, and only
        what no compaction makes room for is refused here (the system messages and the last message alone). Otherwise
        the note of a decode bound trimmed to the context end (the real rendered prompt against the session's reach;
        None when it fits). A prompt that alone fills the reach is refused (ContextLengthExceeded: the OpenAI door's 400
        context_length_exceeded); a max_tokens past it never is."""
        decode = self._decode_inputs(kwargs)
        from neurobrix.core.runtime.prompt_length import bound_note, declared_context_keeps
        if sum(m.get("role") != "system" for m in messages) > 1:     # the request carries its history: before it runs
            declared_context_keeps(self._pkg.defaults, "a request with its history")
        _rf = kwargs.get("rope_factor")
        reach, source = self.session_reach(rope_factor=_rf) if _rf is not None else self.session_reach()
        if _rf is not None:
            _prospective = self._window(rope_factor=_rf)
            if _prospective > reach and reach >= self._window():
                reach = _prospective
        render = lambda m: self._rendered(m, tools, chat_template_kwargs=chat_template_kwargs)   # noqa: E731
        messages, _ = reuse_folds(list(messages), self.__dict__.get("_agent_folds", []))
        _, pending = fit_conversation(messages, render, reach, source, self._max_tokens(decode), None,
                                      lambda: compaction_policy(self._pkg.defaults, self._family),
                                      compact=self._compacts())
        if pending is not None:                   # the turn compacts first: its note comes with its result
            return None
        rendered = len(render(messages))
        return bound_note(rendered, reach, source, self._max_tokens(decode), self._decode_bound(decode, rendered, reach, source))

    def _rendered(self, messages: list, tools: Optional[list], chat_template_kwargs: Optional[Dict[str, Any]] = None) -> list:
        """`messages` as a completion prefills them: the embedded chat template's ids, its tools contract when given -
        the template's own, or for a template that declares no tool-call format the one its family declares: the tools
        written into the system message, past calls and their results written in that format, given or not
        (serving/tool_calls/parsers.select_parser)."""
        tokenizer = self._executor.modules.get("tokenizer")
        if tokenizer is None:
            raise RuntimeError("ZERO FALLBACK: No tokenizer module in executor.")
        from neurobrix.core.runtime.prompt_length import _flatten_tokenizer_output
        tpl_kwargs: Dict[str, Any] = dict(chat_template_kwargs or {})
        if tools or any(m.get("tool_calls") or m.get("role") == "tool" for m in messages):
            from neurobrix.serving.tool_calls.parsers import select_parser
            parser = select_parser(self.chat_template_text(), self._family)
            if parser is not None and parser.declared is not None:
                messages = parser.with_declared_tools(messages, tools)
            elif tools:
                tpl_kwargs["tools"] = tools
        return [int(t) for t in _flatten_tokenizer_output(tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **tpl_kwargs))]

    def _max_tokens(self, decode: Dict[str, Any]) -> Optional[int]:
        """The decode bound the request declares, else the container's (for the request's mode/kind via
        `defaults_of_the_request`), else None: the session's reach left after the prompt bounds it
        (`prompt_length.decode_bound`, where the prompt's length is known)."""
        asked = decode.get("global.max_tokens")
        if asked is not None:
            return int(asked)
        defaults = getattr(self._pkg, "defaults", None) or {}
        topology = getattr(self._pkg, "topology", None) or {}
        if topology.get("flow"):
            from neurobrix.core.runtime.lm_facts import defaults_of_the_request
            defaults = defaults_of_the_request(defaults, topology, decode)
        return defaults.get("max_tokens")

    def _decode_bound(self, decode: Dict[str, Any], rendered: int, reach: int, source: str) -> int:
        from neurobrix.core.runtime.prompt_length import decode_bound
        return decode_bound(rendered, reach, source, self._max_tokens(decode))

    def _execute(self, inputs: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """One request through the executor, run to its end: `_execute_steps` drained."""
        from neurobrix.core.runtime.steps import drain
        return drain(self._execute_steps(inputs, **kwargs))

    def _execute_steps(self, inputs: Dict[str, Any], **kwargs):
        """One request through the executor as units (`executor.execute_steps`), with `run`'s recovery armed
        (cli/commands/run.py arm_replan): a device out-of-memory at a component re-plans once and re-enters there, the new
        plan served warm or cold as this daemon decides (`_resolve_warm_serving`, applied before the executor rebuilds a
        component); it then serves under it. Returns the executor's outputs."""
        from neurobrix.cli.commands.run import arm_replan, compiled_sampler
        sampler = compiled_sampler(self.mode)
        arm_replan(self._executor, self.mode, self._container, self._hw_profile, self._input_config,
                   self._container._cache_path, sampler, self._growth,
                   persistent=lambda plan: self._resolve_warm_serving(plan, getattr(self, "_topo_path", None)),
                   consented=self._slow_consented,
                   consent=lambda plan: self._gate_slow(plan, self._hw_profile))
        try:
            outputs = yield from self._executor.execute_steps(inputs, **kwargs)
            self._record_growth()
            return outputs
        finally:
            if sampler is not None:
                sampler.stop()
            if self._executor.plan is not self._plan:
                self._adopt_plan(self._executor.plan)

    def _record_growth(self) -> None:
        """The runtime's growth once the first request a plan served is over, recorded for Prism as `run` records its
        own: a daemon's is larger (a 7B's 236 MB served, 156 MB over a run), and it was read after an out-of-memory only."""
        if self._growth is None or getattr(self, "_growth_read_under", None) is self._executor.plan:
            return
        from neurobrix.cli.commands.run import record_process_growth
        self._growth_read_under = self._executor.plan
        record_process_growth(self._growth, self._container.cache_path, self._hw_profile)

    def _resolve_warm_serving(self, plan, topo_path: Optional[Path] = None) -> bool:
        """Warm serving - the executor persistent, the flow releasing nothing between its phases - only where the plan
        holds its components together: an eager plan, or a plan that loads on demand whose flow holds every component
        during a request (`holds_every_component`, the phases Prism priced it by). A residency tier that streams from
        disk is cold. A plan that loads on demand was priced phase by phase (`_phase_peak`): each zero3 component's
        resident blocks granted the room its own phase leaves. Served warm because its residency tier was host_pinned,
        Sana on a V100-16GB another process held 12 390 MB of kept the text encoder's 2 610 MB of resident blocks
        beside the transformer's 2 614 MB with 3 452 MB free, out of memory on both engines. Without the topology
        (a stub plan) the residency tier decides, as it did. A tier outside `WARM_RESIDENCY_TIERS` streams from disk
        and is cold: `disk_stream`, and `host_partial`, whose card part streams exactly as `disk_stream`'s; the pieces
        it holds in host RAM are kept by their own rule (`RuntimeExecutor.keep_host_tier`), not by warm serving."""
        residency = getattr(plan, "residency_plan", None)
        if residency is not None and residency.residency_tier not in WARM_RESIDENCY_TIERS:
            return False
        if getattr(plan, "loading_mode", "lazy") == "eager":
            return True
        if topo_path is not None and topo_path.exists():
            from neurobrix.core.flow.base import holds_every_component
            engine_of = _branch_door.names("prism", "host_footprint", "engine_of")[0]
            return bool(holds_every_component(json.load(open(topo_path, encoding="utf-8")), engine_of(self.mode), plan.components))
        return residency is not None

    def _adopt_plan(self, plan) -> None:
        """The plan a request re-planned to becomes the daemon's (after a device out-of-memory, or for its size): its
        device, warm or cold serving (the executor's, decided at the re-plan before it rebuilt a component), and its
        status."""
        old, self._plan, self._device = self._plan.strategy, plan, plan.primary_device
        stamp_plan = _branch_door.names("prism", "slow_plan", "stamp_plan")[0]
        self._plan_loaded(stamp_plan(plan, self._hw_profile))   # the consent to the plan it replaces covered that plan
        self._warm_serving = bool(self._executor._persistent_mode)
        self._duplex_flow = None
        self._duplex_runner = None
        self._duplex_executor = None
        if plan.strategy != old:
            _log.warning(f"[NeuroBrix] the daemon now serves {self.model_name} under the re-planned {plan.strategy} "
                         f"(was {old}; {'warm' if self._warm_serving else 'cold'} serving)")

    def _release_cold_request(self) -> None:
        """Cold serving (`disk_stream`, `host_partial` / legacy lazy): at the end of a request every component's
        host copy leaves, so the daemon holds ONE copy at a time. Warm residency tiers (`WARM_RESIDENCY_TIERS`:
        `vram_resident`, `remote_vram_spill`, `host_pinned`) keep their corresponding tier resident between requests.
        The streamed pieces a plan holds in host RAM stay either way (the strategy's `context.keep_host_tier`)."""
        residency = getattr(getattr(self, "_plan", None), "residency_plan", None)
        if residency is not None:
            if residency.residency_tier in WARM_RESIDENCY_TIERS:
                return
        elif self._warm_serving:
            return
        if self._executor is None:
            return
        strategy = getattr(self._executor, "strategy", None)
        uninstall = getattr(strategy, "uninstall_for_executor", None)
        for name, executor in self._executor.executors.items():
            # The executor's own release, whatever the flow's cleanup marked: the same steps as
            # RuntimeExecutor._unload_component_weights (uninstall first, then the weights, the context, the arena and
            # the one-shot device classification), which returns early once the flow marked the weights unloaded.
            if uninstall is not None:
                uninstall(name, executor)
            if hasattr(executor, "unload_weights"):
                executor.unload_weights()
            executor._weights_loaded = False
            if hasattr(executor, "_devices_computed"):
                executor._devices_computed = False
            executor.__dict__.pop("_pinned_host_block", None)
        import gc
        gc.collect()

    @property
    def last_chat_notes(self) -> list:
        """Info notes from the latest `chat()` turn (ignored template kwargs / controls / long-context switches)."""
        return list(getattr(self, "_last_chat_notes", ()))

    def chat(self, message: str, **kwargs) -> str:
        """
        Multi-turn chat for LLM models. The session owns the KV cache: turn n prefills only
        the tokens its cache does not already hold (serving/session.play_turn). Before the
        plan's ceiling the conversation is compacted, announced (`self._session.last_compaction`).
        """
        if self._family != "llm":
            raise RuntimeError(
                f"ZERO FALLBACK: chat() requires LLM family, got '{self._family}'."
            )
        from neurobrix.core.runtime.prompt_length import declared_context_keeps
        declared_context_keeps(self._pkg.defaults, "a chat session")
        ctk = kwargs.pop("chat_template_kwargs", None)
        self._last_chat_notes = []
        if ctk:
            from neurobrix.core.module.tokenizer.chat_template import resolve_template_kwargs, validate_session_template_kwargs
            _known = {k: v for k, v in ctk.items() if k in ("enable_thinking", "clear_thinking", "documents", "controls")}
            _other = {k: v for k, v in ctk.items() if k not in _known}
            ctk, _notes = validate_session_template_kwargs(_known, self.chat_template_text()) if _known else ({}, [])
            if _other:
                _res_other, _other_notes = resolve_template_kwargs(_other, self.chat_template_text(), defaults=self._pkg.defaults)
                ctk.update(_res_other)
                _notes = [*_notes, *_other_notes]
            self._last_chat_notes = list(_notes)
            for _n in _notes:
                _log.info(_n)
        system_prompt = kwargs.pop("system", None)
        set_items = kwargs.pop("set", None)
        decode = self._decode_inputs(kwargs)
        if set_items:
            from neurobrix.serving.request_plan import parse_set_overrides
            decode.update(parse_set_overrides(set_items))

        _had_history = self._session is not None and bool(getattr(self._session, "messages", None))
        if self._session is None or kwargs.get("rope_factor") is not None:
            ceiling, source = self._reach_for(kwargs.get("rope_factor"))
        if self._session is None:
            if _had_history:
                _reset_note = f"long-context replan for rope_factor={kwargs.get('rope_factor')} reset the conversation"
                self._last_chat_notes.append(_reset_note)
                _log.info(_reset_note)
            tokenizer = self._executor.modules.get("tokenizer")
            if tokenizer is None:
                raise RuntimeError("ZERO FALLBACK: No tokenizer module in executor.")
            self._session = ConversationSession(tokenizer=tokenizer, ceiling=ceiling, ceiling_source=source,
                                                policy=lambda: compaction_policy(self._pkg.defaults, self._family),
                                                chat_template_kwargs=ctk, compact=self._compacts())
            if system_prompt:
                self._session.messages.append({"role": "system", "content": system_prompt})
        else:
            if kwargs.get("rope_factor") is not None:
                self._session.ceiling, self._session.ceiling_source = ceiling, source
            if ctk:
                self._session.chat_template_kwargs.update(ctk)
        self._carry_thinking(decode, self._session.chat_template_kwargs)

        def _run_chat_gen(ids, kv, bound):
            y_note, active_window = self._ensure_yarn_for(len(ids), kwargs.get("max_tokens"), kwargs.get("rope_factor"))
            if y_note:
                self._last_chat_notes.append(y_note)
            if active_window is not None and kwargs.get("max_tokens") is None:
                bound = min(bound, max(1, active_window - len(ids)))
            self.__dict__["_live_step_requests"] = self.__dict__.get("_live_step_requests", 0) + 1
            try:
                return self._generate_from_token_ids(ids, {**decode, "global.max_tokens": bound}, kv_session=kv)
            finally:
                self.__dict__["_live_step_requests"] = max(0, self.__dict__.get("_live_step_requests", 1) - 1)

        result = play_turn(self._session, message, self._max_tokens(decode), _run_chat_gen)
        return result.get("text", "")

    def complete(self, messages: list, tools: Optional[list] = None, **kwargs) -> str:
        """
        Completion over caller-managed messages (agent path).

        The caller owns the conversation - message dicts including
        role="tool" results; the embedded chat template renders it (with
        the tools contract when given) and one decode returns the raw
        assistant text, its tool-call dialect's markers kept (a marker that
        is a special token survives: `complete_turn`). The engine keeps the KV
        cache of the last call (one record for the agent path): the ids its
        cache holds are matched against the new rendering, so a fixed system
        prompt and tools contract are prefilled once, and only what changed is
        prefilled.
        """
        return self.complete_turn(messages, tools=tools, **kwargs)["text"]

    def _summary_text(self, request: list, bound: int, decode: Dict[str, Any],
                      chat_template_kwargs: Optional[Dict[str, Any]]) -> str:
        """A compaction's summary, written on the agent path's own cache without the tools contract (plain text). Its
        tokens are the engine's own, never the reply: withheld from the request's listener (a stream never carries
        them, nor opens on them) and from the run's tally (its first token is not the reply's)."""
        from neurobrix.decode_progress import withheld
        summary_ids = self._rendered(request, None, chat_template_kwargs=chat_template_kwargs)
        self._ensure_yarn_for(len(summary_ids), bound, decode.get("global.rope_factor"))
        with withheld():
            return self._generate_from_token_ids(
                summary_ids, {**decode, "global.max_tokens": bound}, kv_session=self._agent_kv).get("text", "")

    def complete_turn(self, messages: list, tools: Optional[list] = None, grammar=None, chat_template_kwargs: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
        """`complete`, with what a caller that reads the turn itself needs: `text` (decoded with the special
        tokens skipped except the template's dialect markers), `token_ids` (the generated ids) and
        `prompt_tokens` (the rendered prompt's length)."""
        from neurobrix.core.config import get_family_config
        try:
            supported = (get_family_config(self._family or "").get("modes")
                         or {}).get("supported", [])
        except Exception:
            supported = []
        if "agent" not in supported:
            raise RuntimeError(
                f"ZERO FALLBACK: complete() requires a family declaring "
                f"'agent' in modes.supported; family '{self._family}' "
                f"declares {supported or 'none'}."
            )
        if sum(m.get("role") != "system" for m in messages) > 1:     # the request carries its history
            from neurobrix.core.runtime.prompt_length import declared_context_keeps
            declared_context_keeps(self._pkg.defaults, "a request with its history")
        decode = self._decode_inputs(kwargs)
        self._carry_thinking(decode, chat_template_kwargs)
        tokenizer = self._executor.modules["tokenizer"]
        from neurobrix.core.runtime.prompt_length import bound_note
        if self._agent_kv is None or kwargs.get("rope_factor") is not None:
            ceiling, source = self._reach_for(kwargs.get("rope_factor"))
        if self._agent_kv is None:
            KVSession = _branch_door.names("kv_session", "", "KVSession")[0]
            self._agent_kv = KVSession(ceiling, source)
        elif kwargs.get("rope_factor") is not None:
            self._agent_kv.ceiling, self._agent_kv.source = ceiling, source
        # a history this door already folded is folded again with the same summary (a client that re-sends what it was
        # told to replace: reuse_folds, no generation); a history past the session's reach is compacted first
        # (serving/session.fit_conversation), announced in the result; the summary is written on the agent path's own
        # cache, without the tools contract (plain text)
        folds = self.__dict__.setdefault("_agent_folds", [])
        messages, reused = reuse_folds(list(messages), folds)
        messages, compaction = fit_conversation(
            messages, lambda m: self._rendered(m, tools, chat_template_kwargs=chat_template_kwargs),
            self._agent_kv.ceiling, self._agent_kv.source, self._max_tokens(decode),
            lambda request, bound: self._summary_text(request, bound, decode, chat_template_kwargs),
            lambda: compaction_policy(self._pkg.defaults, self._family), compact=self._compacts())
        if compaction is not None:
            folds.append(compaction)
        compaction = compaction or reused
        token_ids = self._rendered(messages, tools, chat_template_kwargs=chat_template_kwargs)
        yarn_note, active_window = self._ensure_yarn_for(len(token_ids), kwargs.get("max_tokens"), kwargs.get("rope_factor"))
        eff_reach = min(self._agent_kv.ceiling, active_window) if active_window is not None else self._agent_kv.ceiling
        max_tokens = self._decode_bound(decode, len(token_ids), eff_reach, self._agent_kv.source)
        b_note = bound_note(len(token_ids), eff_reach, self._agent_kv.source, self._max_tokens(decode), max_tokens)
        note = '; '.join(n for n in (yarn_note, b_note) if n) or None
        constraint = self._constraint_of(grammar)
        self.__dict__["_live_step_requests"] = self.__dict__.get("_live_step_requests", 0) + 1
        try:
            result = self._generate_from_token_ids(token_ids, {**decode, "global.max_tokens": max_tokens},
                                                   kv_session=self._agent_kv, constraint=constraint)
        finally:
            self.__dict__["_live_step_requests"] = max(0, self.__dict__.get("_live_step_requests", 1) - 1)
        turn = self._agent_kv.last_turn or {}
        return self._turn_reply(result, tools, tokenizer, token_ids, max_tokens, note, int(turn.get("matched", 0)), compaction)

    def _turn_reply(self, result, tools, tokenizer, token_ids, max_tokens, note, cached, compaction) -> Dict[str, Any]:
        """The reply of one `complete` turn from its generation `result` (the agent path's and the stateless one's alike)."""
        generated = result.get("token_ids") or []
        from neurobrix.serving.tool_calls.parsers import select_parser
        from neurobrix.core.runtime.reply_marks import MarkerDecoder
        parser = select_parser(self.chat_template_text(), self._family if tools else None)   # the family's: tools given
        keep = list(parser.kept_markers()) if parser is not None else []
        from neurobrix.core.runtime.reply_boundary import reply_gap
        text = (MarkerDecoder(tokenizer, keep, gap=reply_gap(tokenizer)).decode(generated) if keep
                else result.get("text", ""))
        return {"text": text, "token_ids": list(generated), "prompt_tokens": len(token_ids),
                "cached_tokens": int(cached), "max_tokens": max_tokens, **({"note": note} if note else {}),
                "compaction": compaction.as_reply() if compaction else None}

    def batchable(self, method: str, params: Dict[str, Any]) -> bool:
        """Whether a request may run beside others (serving/worker.py, `--max-concurrent`): a stateless text decode on a
        warm model - `generate` or `complete` of a text-decoding family, greedy (a temperature the request or the
        container sets to 0), no seed, no grammar, no speculation, no weight quantisation. Everything else (a chat on the
        session, a sampled decode, a cold plan, another family) runs alone, in its place in the queue. What this cannot
        see - a recurrent state, a cache that is not paged, a decoder cache hooking uids, a history that needs compacting -
        is refused or handed to the agent path by the request itself when it starts beside another."""
        if not self._is_loaded or not self._warm_serving or self._family != "llm":
            return False
        if method not in ("generate", "complete") or self._speculative != "none" or self._quantize_weights != "none":
            return False
        if params.get("seed") is not None or params.get("grammar") is not None or params.get("stream_options") is not None:
            return False
        temperature = params.get("temperature")
        if temperature is None and "temperature" in self._pkg.defaults:
            from neurobrix.core.config.container_contract import read_fact
            temperature = read_fact(
                self._pkg.defaults, "temperature",
                where="runtime/defaults.json", kind=(int, float), nullable=True,
            )
        try:
            return temperature is not None and float(temperature) == 0.0
        except (TypeError, ValueError):
            return False                          # not a number: the request runs as one call, which refuses it by name

    def complete_turn_steps(self, messages: list, tools: Optional[list] = None, grammar=None,
                            chat_template_kwargs: Optional[Dict[str, Any]] = None, **kwargs):
        """`complete_turn` as the units of a request that keeps no state between calls (a generator returning the same
        reply): no agent cache - the prompt is prefilled whole - so it can run beside other requests. A history that
        must be compacted first is the agent path's work: it runs there, as one unit, which needs the executor to itself
        (a request that starts beside another waits, `MustWait`)."""
        from neurobrix.core.config import get_family_config
        supported = (get_family_config(self._family or "").get("modes") or {}).get("supported", [])
        if "agent" not in supported:
            raise RuntimeError(f"ZERO FALLBACK: complete() requires a family declaring 'agent' in modes.supported; "
                               f"family '{self._family}' declares {supported or 'none'}.")
        if sum(m.get("role") != "system" for m in messages) > 1:
            from neurobrix.core.runtime.prompt_length import declared_context_keeps
            declared_context_keeps(self._pkg.defaults, "a request with its history")
        decode = self._decode_inputs(kwargs)
        self._carry_thinking(decode, chat_template_kwargs)
        ceiling, source = self._reach_for(kwargs.get("rope_factor"))

        class _NeedsAgentPath(Exception):
            pass

        def _no_summary(request, bound):
            raise _NeedsAgentPath()
        messages, reused = reuse_folds(list(messages), self.__dict__.get("_agent_folds", []))   # read only: this path keeps no state
        try:
            fitted, compaction = fit_conversation(
                messages, lambda m: self._rendered(m, tools, chat_template_kwargs=chat_template_kwargs),
                ceiling, source, self._max_tokens(decode), _no_summary,
                lambda: compaction_policy(self._pkg.defaults, self._family), compact=self._compacts())
        except _NeedsAgentPath:
            return self.complete_turn(messages, tools=tools, grammar=grammar, chat_template_kwargs=chat_template_kwargs, **kwargs)
        token_ids = self._rendered(fitted, tools, chat_template_kwargs=chat_template_kwargs)
        yarn_note, active_window = self._ensure_yarn_for(len(token_ids), kwargs.get("max_tokens"), kwargs.get("rope_factor"))
        eff_reach = min(ceiling, active_window) if active_window is not None else ceiling
        max_tokens = self._decode_bound(decode, len(token_ids), eff_reach, source)
        from neurobrix.core.runtime.prompt_length import bound_note
        b_note = bound_note(len(token_ids), eff_reach, source, self._max_tokens(decode), max_tokens)
        note = "; ".join(n for n in (yarn_note, b_note) if n) or None
        tokenizer = self._executor.modules["tokenizer"]
        self.__dict__["_live_step_requests"] = self.__dict__.get("_live_step_requests", 0) + 1
        try:
            result = yield from self._generate_from_token_ids_steps(token_ids, {**decode, "global.max_tokens": max_tokens}, kv_session=None)
        finally:
            self.__dict__["_live_step_requests"] = max(0, self.__dict__.get("_live_step_requests", 1) - 1)
        return self._turn_reply(result, tools, tokenizer, token_ids, max_tokens, note, int(result.get("cached_tokens", 0)), compaction or reused)

    def reply_gap(self, chat_mode=None) -> str:
        """The template's gap before a reply (core/runtime/reply_boundary) for a request that runs in chat mode: the
        request's own flag, else the container's. '' for a request that is not rendered by the template."""
        from neurobrix.core.runtime.reply_boundary import reply_gap
        from neurobrix.core.runtime.prompt_length import declared_chat_mode
        asked = declared_chat_mode(self._pkg.defaults, chat_mode)
        tokenizer = self._executor.modules.get("tokenizer") if self._executor else None
        return reply_gap(tokenizer) if asked else ""

    def chat_template_text(self) -> str:
        """The embedded chat template's text ('' when absent)."""
        tokenizer = self._executor.modules.get("tokenizer") if self._executor else None
        if tokenizer is None:
            return ""
        getter = getattr(tokenizer, "chat_template_text", None)
        if callable(getter):
            text = getter()
            return text if isinstance(text, str) else ""
        template = getattr(getattr(tokenizer, "_tokenizer", None), "chat_template", None)
        return template if isinstance(template, str) else ""

    def new_conversation(self) -> None:
        """Start a new conversation, clearing history."""
        if self._session is not None:
            self._session.clear()

    def close(self) -> None:
        """What a stop owes before its process ends: the KV host tier's disk store closed. The weights, the host pieces
        and the KV caches are the process's own, given back by the driver and the system at its end; releasing them
        component by component is `unload`'s work, for a process that lives on."""
        if self._executor is not None and getattr(self._executor, "kv_tier", None) is not None:
            self._executor.kv_tier.close()

    def unload(self) -> None:
        """Release all VRAM. Engine can be re-loaded later."""
        self.close()
        # Clear persistent flags so weights can actually be freed
        if self._executor is not None:
            self._executor.hold_components(False)
            for name in list(self._executor.executors.keys()):
                self._executor._unload_component_weights(name)
            self._executor.release_host_tiers()     # the streamed pieces held in host RAM, kept across requests
            self._executor.release_kept_kv_caches()     # the KV caches kept between requests: the card's, all of it

        # Memory Manager doctrine order: refs dropped above, then a
        # cycle collection so NBXTensor/arena finalizers actually run
        # (executor graphs are cyclic - without this the freed weights
        # wait for an eventual gc pass and sequential load/unload in
        # one process accumulates VRAM; caught by the 2026-08-26 warm
        # sweep: 26.7 GB live by the 6th family), then empty-cache.
        import gc
        gc.collect()
        device_empty_cache(self._device)

        self._is_loaded = False
        self._capabilities = None
        self._plan_loaded(None)                 # a consent to the unloaded plan covered that plan only

    def sync_devices(self) -> None:
        """Wait until every device the plan holds has drained its queued work.

        The serving dispatcher calls it after a generation returns and BEFORE
        it acknowledges a cancel (Studio request 3): an acknowledged stop means
        no kernel of that generation is still running anywhere. Every device of
        every component allocation, through `device_sync` (the device utility
        both engines share - the ATen branch when it is loaded, the NBX
        allocator otherwise, R33)."""
        if self._plan is None:
            return
        devices = set()
        for alloc in self._plan.components.values():
            devices.update(getattr(alloc, "devices", None) or [alloc.device])
        for device in sorted(devices):
            device_sync(device)

    def get_status(self) -> Dict[str, Any]:
        """Return engine status info."""
        status = {
            "model": self.model_name,
            "name": self.one_name(),            # the model's one name, what a user reads (`model`: the cache entry)
            "hardware": self.hardware_id,
            "family": self._family,
            "loaded": self._is_loaded,
            "mode": self.mode,
            "max_context": self.max_context,
            "rope_factor": getattr(self, "_rope_factor", None),
            "warm_serving": self._warm_serving,
            "speculative": getattr(self, "_speculative", "none"),
            "quantize_weights": getattr(self, "_quantize_weights", "none"),
            "drop_original_weights": bool(getattr(self, "_drop_original_weights", False)),
            "kv_quant": self.__dict__.get("_kv_opts", {}).get("kv_quant", "none"),
            "no_compact": not self._compacts(),
            "defaults": dict(self._pkg.defaults) if isinstance(getattr(getattr(self, "_pkg", None), "defaults", None), dict) else None,
            **daemon_identity(),
        }

        if self._plan is not None:
            status["strategy"] = self._plan.strategy
            residency = getattr(self._plan, "residency_plan", None)
            if residency is not None:
                status["residency_plan"] = residency.to_dict()
                status["residency_tier"] = residency.residency_tier

        if self._is_loaded and self._device:
            stats = device_memory_stats(self._device)
            if stats["allocated_mb"] > 0:
                status["vram_used_gb"] = round(stats["allocated_mb"] / 1024, 2)

        if self._session is not None:
            status["context"] = self._session.get_context_info()

        tier = getattr(self._executor, "kv_tier", None)
        if tier is not None:
            status["kv_prefix"] = tier.status()       # the host tier's pages and the prefix reuse the requests got

        return status

    def one_name(self) -> str:
        """The model's one name (its recorded hub name; nbx/names.py), the served cache entry's otherwise. Read once
        and bound to the engine (again when `load` loads the artefact): a later edit of the name on disk does not
        rename a loaded model, so what the daemon advertises and what it admits stay the artefact it serves."""
        if self._one_name is None:
            self._one_name = self._name_on_disk()
        return self._one_name

    def _name_on_disk(self) -> str:
        """The name the served cache entry has now."""
        from neurobrix.core.paths import cache_dir
        from neurobrix.nbx.names import name_of
        return name_of(cache_dir(), self.model_name)

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    package = property(lambda self: self._pkg, doc="The loaded container's RuntimePackage (its cache path, defaults).")

    def capabilities(self) -> Dict[str, Any]:
        """Return cached container capabilities (built once per loaded model)."""
        if self._capabilities is not None:
            return self._capabilities
        from neurobrix.core.runtime.capabilities import describe_container_capabilities
        pkg = self._pkg
        cache_path = getattr(pkg, "cache_path", None) or getattr(pkg, "path", None) or "."
        tpl = self.chat_template_text() if getattr(self, "_executor", None) is not None else None
        tok = getattr(self, "_tokenizer", None)
        if tok is None and pkg is not None:
            tok = (getattr(pkg, "modules", None) or {}).get("tokenizer")
        caps = describe_container_capabilities(
            cache_path,
            manifest=getattr(pkg, "manifest", None),
            topology=getattr(pkg, "topology", None),
            defaults=getattr(pkg, "defaults", None),
            chat_template_text=tpl,
            tokenizer=tok,
            execution_mode=getattr(self, "mode", None),
            hw_profile=getattr(self, "_hw_profile", None),
        )
        if self._is_loaded:
            self._capabilities = caps
        return caps

    @property
    def family(self) -> Optional[str]:
        return self._family

    @property
    def tokenizer(self):
        """The loaded container's tokenizer module, or None before a load."""
        if self._executor is None:
            return None
        return self._executor.modules.get("tokenizer")

    def save_output(self, outputs: Dict[str, Any], output_path: str,
                    mode: Optional[str] = None, orig_hw=None) -> str:
        """
        Save non-text output (image/audio/video) to file. Returns saved path.
        Delegates to data-driven output_dispatch.save_output. `mode` is the
        request's generation mode - multimodal-strict families resolve
        their output extension from it (the CLI cold path passes it;
        the warm path must too, same single source of truth).
        """
        if isinstance(outputs, dict) and "_prebuilt_bytes" in outputs:
            from pathlib import Path
            target = Path(output_path)
            ext = str(outputs.get("_prebuilt_ext") or "")
            if ext and target.suffix.lower() != ext.lower():
                target = target.with_suffix(ext)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(outputs["_prebuilt_bytes"])
            return str(target)
        save_output = _branch_door.module("core.runtime", "output_dispatch").save_output
        # Strip any "waveform" alias so save_output finds global.output_audio.
        wf = outputs.get("waveform")
        if wf is not None and "global.output_audio" not in outputs:
            outputs = {**outputs, "global.output_audio": wf}
        tx = outputs.get("transcription")
        if tx is not None and "global.transcription" not in outputs:
            outputs = {**outputs, "global.transcription": tx}
        return save_output(
            outputs, output_path, self._family or "", self._executor,
            self._pkg, mode=mode, orig_hw=orig_hw,
        )

    def _extract_llm_output(self, outputs: Dict[str, Any]) -> Dict[str, Any]:
        """Extract text from LLM generation outputs."""
        output_tokens = outputs.get("output_tokens")
        if output_tokens is None:
            output_tokens = outputs.get("global.output_tokens")
        if output_tokens is None:
            return {"text": "", "tokens": 0}

        # Engine-boundary adapter (R30): the compiled flow emits a tensor,
        # the triton flow emits a plain List[int] (R33 - no tensor type
        # leaks out of triton/). Accept both output contracts here.
        if hasattr(output_tokens, "flatten"):
            token_ids = output_tokens.flatten().tolist()
        else:
            token_ids = [int(t) for t in output_tokens]
        text = ""

        tokenizer = self._executor.modules.get("tokenizer")
        if tokenizer is not None and hasattr(tokenizer, 'decode'):
            from neurobrix.core.runtime.reply_boundary import reply_gap
            from neurobrix.core.runtime.reply_marks import ReplyText
            text = ReplyText(tokenizer, reply_gap(tokenizer)).of(token_ids)

        return {
            "text": text,
            "tokens": len(token_ids),
            "token_ids": token_ids,
        }
