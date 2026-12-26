"""The CFG cascade's guidance scale and guidance decision - the ONE reader for the CFG engines and for Prism.

Torch-free (R33): Prism counts the sequences a guided decode keeps in its cache on the Triton branch too
(`core/runtime/lm_facts.decode_sequences`), and the cascade sat in `core/cfg/engine.py`, which imports torch - a
`--triton` chatterbox run loaded torch at its plan, and the shared unload then synchronised an NBX device through
`torch.cuda` (Mac, 2026-10-23: "Torch not compiled with CUDA enabled").
"""
from __future__ import annotations
import logging
import numpy as np

log = logging.getLogger(__name__)

from typing import List, Sequence, Any, Dict, Mapping, Optional, Tuple

from neurobrix.core.cfg_steps import (
    DIFFUSION_FLOW, component_guides, guidance_mode_of, guidance_passes_of, guided_decode_component)
from neurobrix.core.runtime_values import set_value


#: the names a door gives each scale of a request, beside its `--set <variable>=`
SCALES = {"global.guidance_scale": ("cfg", "guidance_scale"), "global.guidance_scale_2": ("cfg_2",),
          "global.pag_scale": ("pag_scale",), "global.stg_scale": ("stg_scale",)}
#: what else a request says that decides how a step is guided, by the door's name
CHOICES = {"global.guidance_mode": "guidance_mode", "global.guidance_type": "guidance_type",
           "global.negative_prompt": "negative_prompt"}


def asked_guidance(request: Any) -> Dict[str, Any]:
    """What a request states of its guidance, by the engine's variable, under the names the doors give it (`SCALES`,
    `CHOICES`); what it does not state is absent."""
    given = request if isinstance(request, Mapping) else vars(request) if request is not None else {}
    said = {variable: next((value for value in (set_value(given, variable), *map(given.get, names)) if value is not None), None)
            for variable, names in SCALES.items()}
    choices = {variable: given.get(name) for variable, name in CHOICES.items()}
    return {**{variable: float(scale) for variable, scale in said.items() if scale is not None},
            **{variable: choice for variable, choice in choices.items() if choice}}


def engine_guidance(resolver: Any, defaults: Mapping[str, Any]) -> Dict[str, Any]:
    """`asked_guidance` as a running engine reads it, from its variables, with the images it holds. A model guided two
    ways (`guidances`) has a scale for each: the one its variables carry counts only when the request gave it."""
    from neurobrix.core.runtime.resolution.i2v_spec import PLACES
    asked = {name: resolver.get(name, default=None) for name in (*SCALES, *CHOICES, *PLACES.values())}
    said = getattr(resolver, "explicit_keys", None)
    given = asked["global.guidance_scale"] != defaults.get("guidance_scale") if said is None else "global.guidance_scale" in said
    if two_pass_guidance(defaults) and not given:
        asked["global.guidance_scale"] = None
    return asked


def two_pass_guidance(defaults: Mapping[str, Any]) -> bool:
    """Whether a model whose scale is an input of one pass can be guided by two passes instead (Flex.1-alpha)."""
    guidances = defaults.get("guidances")
    return isinstance(guidances, Mapping) and guidances.get("default") == "embedded" and \
        isinstance(guidances.get("classifier_free"), Mapping)


def _skips_attention(defaults: Mapping[str, Any], resolved: Mapping[str, Any]) -> bool:
    """Whether a guided step makes a third pass whose self-attention is skipped (Sana's perturbed attention)."""
    from neurobrix.core.module.vision.image_guidance import resolve_pag_config
    return "skipped_attention" in (defaults.get("guidances") or {}) and resolve_pag_config(defaults, resolved) is not None


def diffusion_passes(cache_path: Any, topology: Mapping[str, Any], defaults: Mapping[str, Any],
                     resolved: Mapping[str, Any], image: bool) -> int:
    """The passes a diffusion step makes at the scales of `resolved`, then the container's: the count of the engines, of
    their plans and of what a request may say (`cfg_steps.guidance_passes_of`)."""
    if two_pass_guidance(defaults):
        from neurobrix.core.module.vision.image_guidance import resolve_embedded_or_cfg_guidance
        return 2 if resolve_embedded_or_cfg_guidance(defaults, resolved)["do_cfg"] else 1
    scale = resolved.get("global.guidance_scale")
    passes = guidance_passes_of(cache_path, topology, defaults.get("guidance_scale") if scale is None else scale, image,
                                low_noise_scale_of(cache_path, topology, defaults, resolved))
    # Skipped-attention guidance (`guidance_type == "skipped_attention"`): g==1 & a==0 -> 1, g==1 & a!=0 -> 2, g!=1 & a!=0 -> 3
    guidances = defaults.get("guidances")
    if isinstance(guidances, Mapping):
        from neurobrix.core.config.container_contract import read_fact
        g_default = read_fact(guidances, "default", where="runtime/defaults.json guidances", kind=str)
        stg = guidances.get("skipped_attention")
        if (resolved.get("global.guidance_type") or g_default) == "skipped_attention" and isinstance(stg, Mapping):
            req_a = resolved.get("global.stg_scale")
            a = float(read_fact(stg, "scale", where="runtime/defaults.json guidances.skipped_attention", kind=float)) if req_a is None else float(req_a)
            g = float(defaults.get("guidance_scale") if scale is None else scale)
            if a == 0.0:
                return 1 if g == 1.0 else 2
            return 2 if g == 1.0 else 3
    # the pass whose self-attention is skipped guides whatever the text's scale, its neutral one included (skipped-attention guidance)
    return max(passes, 3) if _skips_attention(defaults, resolved) else passes


def low_noise_scale_of(cache_path: Any, topology: Mapping[str, Any], defaults: Mapping[str, Any],
                       resolved: Mapping[str, Any]) -> Optional[float]:
    """`low_noise_guidance_scale` where the denoisers guide by passes of their own; None everywhere else."""
    if (topology.get("flow") or {}).get("type") != DIFFUSION_FLOW or guidance_mode_of(cache_path, topology) != "cfg":
        return None
    return low_noise_guidance_scale(topology, defaults, resolved)


def guidance_cascade(topology: Mapping[str, Any], defaults: Mapping[str, Any],
                     resolved: Optional[Mapping[str, Any]] = None,
                     cache_path: Any = None) -> Tuple[Optional[float], bool]:
    """(guidance_scale, guided) of the CFG cascade - the ONE reader for the engine and for Prism, which counts the
    sequences a guided decode keeps in its cache (`lm_facts.decode_sequences`).

    The scale: the request's `global.guidance_scale`, else the container's `runtime/defaults.json` `guidance_scale`;
    None when neither declares one.
    Guided (more than one pass): a diffusion flow counts its passes (`cfg_steps.guidance_passes_of`, read from
    `cache_path`) at this scale and with the images `resolved` holds. A guided decode (Janus' image head, chatterbox's speech LM:
    `cfg_steps.guided_decode_component`) guides when its component's `guidance_mode` is `cfg` and the scale is not its
    formula's neutral one (amendment 14, `cfg_steps.component_guides`). Any other flow guides nothing."""
    scale = (resolved or {}).get("global.guidance_scale")
    if scale is None:
        scale = defaults.get("guidance_scale")
    scale = None if scale is None else float(scale)
    if (topology.get("flow") or {}).get("type") == DIFFUSION_FLOW:
        from neurobrix.core.runtime.resolution.i2v_spec import PLACES
        image = any((resolved or {}).get(variable) is not None for variable in PLACES.values())
        guided = diffusion_passes(cache_path, topology, defaults, resolved or {}, image) > 1
        if two_pass_guidance(defaults):
            from neurobrix.core.module.vision.image_guidance import resolve_embedded_or_cfg_guidance
            two_passes = resolve_embedded_or_cfg_guidance(defaults, resolved or {})
            scale = two_passes["guidance_scale"] if two_passes["mode"] == "classifier_free" else scale
        return scale, guided
    component = guided_decode_component(topology)
    return scale, component is not None and component_guides(cache_path, component, scale)


def low_noise_guidance_scale(
    topology: Mapping[str, Any],
    defaults: Mapping[str, Any],
    resolved: Optional[Mapping[str, Any]] = None,
) -> Optional[float]:
    """Guidance scale for the low-noise expert of a dual-denoiser model (Wan2.2, `t < boundary`), or None for a
    single-denoiser model. Resolution order (creator `wan/image2video.py:257-258`, diffusers `pipeline_wan_i2v.py:640-641`):
    request `global.guidance_scale_2` > request `global.guidance_scale` (given alone, applies to both experts) >
    container `runtime/defaults.json` `guidance_scale_2` (refused by name if absent)."""
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.runtime.request_runs import denoiser_experts
    loop = list(((topology.get("flow") or {}).get("loop") or {}).get("components") or ())
    if len(loop) < 2 or denoiser_experts(topology, defaults, loop) is None:
        return None
    res = resolved or {}
    if res.get("global.guidance_scale_2") is not None:
        return float(res["global.guidance_scale_2"])
    if res.get("global.guidance_scale") is not None:
        return float(res["global.guidance_scale"])
    return float(read_fact(defaults or {}, "guidance_scale_2", where="runtime/defaults.json", kind=float))


GUIDANCE_TYPES = ("classifier_free", "adaptive_projected", "skipped_attention")
APG_AXIS_MAP = {"channels": 1, "time": 2, "height": 3, "width": 4}


def parse_stg_layers(raw: Any, default_layers: Sequence[int], num_layers: int) -> List[int]:
    """Parse `--stg-layers` (int list or comma-separated string) and validate every layer in `[0, num_layers)`."""
    if raw is None or raw == "":
        layers = [int(x) for x in default_layers]
    elif isinstance(raw, str):
        layers = [int(p.strip()) for p in raw.split(",") if p.strip()]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        layers = [int(x) for x in raw]
    else:
        raise ValueError(f"--stg-layers must be a list of integers, got {raw!r}")
    for idx in layers:
        if idx < 0 or idx >= int(num_layers):
            raise ValueError(f"ZERO FALLBACK: --stg-layers contains layer {idx}, out of range [0, {num_layers}).")
    return layers


def _parse_apg_spec(spec: Mapping[str, Any], resolved: Mapping[str, Any], wspec: str) -> Dict[str, Any]:
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    extra = set(spec) - {"schedulers", "axes_choices", "axes", "momentum", "norm_threshold", "parallel_scale", "time_scale", "source"}
    if extra:
        raise ContractRefusal(f"ZERO FALLBACK: unknown key(s) {sorted(extra)} in {wspec}.")
    axes_choices = read_fact(spec, "axes_choices", where=wspec, kind=dict)
    req_mode = resolved.get("global.apg_mode")
    mode = str(req_mode) if req_mode is not None else read_fact(spec, "axes", where=wspec, kind=str)
    if mode not in axes_choices:
        raise ContractRefusal(f"ZERO FALLBACK: unknown --apg-mode {mode!r}; expected one of {sorted(axes_choices)}.")
    return {
        "type": "adaptive_projected",
        "mode": mode,
        "axes": tuple(APG_AXIS_MAP[str(a)] for a in axes_choices[mode]),
        "momentum": float(read_fact(spec, "momentum", where=wspec, kind=float)),
        "norm_threshold": float(read_fact(spec, "norm_threshold", where=wspec, kind=float)),
        "parallel_scale": float(read_fact(spec, "parallel_scale", where=wspec, kind=float)),
        "time_scale": dict(read_fact(spec, "time_scale", where=wspec, kind=dict)),
    }


def resolve_projected_or_skipped_guidance(
    defaults: Mapping[str, Any],
    resolved: Mapping[str, Any],
    *,
    scheduler_name: str,
    is_i2v: bool,
    num_layers: Optional[int] = None,
    emit_info: bool = True,
) -> Dict[str, Any]:
    """Resolve active video guidance (`classifier_free`, `adaptive_projected`, `skipped_attention`) from
    `generation.guidances` and request options (Amendment 58 B)."""
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    guidances = defaults.get("guidances")
    req_type = resolved.get("global.guidance_type")
    if not isinstance(guidances, Mapping):
        if req_type and req_type != "classifier_free":
            raise ContractRefusal(f"ZERO FALLBACK: container declares no `generation.guidances` for --guidance-type {req_type!r}.")
        return {"type": "classifier_free"}

    extra_g = set(guidances) - {"default", "from_a_picture", "adaptive_projected", "skipped_attention", "source"}
    if extra_g:
        raise ContractRefusal(f"ZERO FALLBACK: unknown key(s) {sorted(extra_g)} in runtime/defaults.json guidances.")
    gtype = str(req_type) if req_type is not None else read_fact(guidances, "default", where="runtime/defaults.json guidances", kind=str)
    if gtype not in GUIDANCE_TYPES:
        raise ContractRefusal(f"ZERO FALLBACK: unknown --guidance-type {gtype!r}; expected one of {GUIDANCE_TYPES}.")
    if gtype == "classifier_free":
        return {"type": "classifier_free"}

    if is_i2v:
        allowed_i2v = list(read_fact(guidances, "from_a_picture", where="runtime/defaults.json guidances", kind=list))
        if gtype not in allowed_i2v:
            if emit_info:
                log.info("Guidance %r is not in from_a_picture %s for image-to-video; using classifier_free.", gtype, allowed_i2v)
            return {"type": "classifier_free"}

    spec = guidances.get(gtype)
    if not isinstance(spec, Mapping):
        raise ContractRefusal(f"ZERO FALLBACK: container does not support --guidance-type {gtype!r}.")

    wspec = f"runtime/defaults.json guidances.{gtype}"
    schedulers = list(read_fact(spec, "schedulers", where=wspec, kind=list))
    if schedulers and scheduler_name and scheduler_name not in schedulers:
        if emit_info:
            log.info("Guidance %r is not supported by scheduler %r (supported: %s); using classifier_free.", gtype, scheduler_name, schedulers)
        return {"type": "classifier_free"}

    if gtype == "adaptive_projected":
        return _parse_apg_spec(spec, resolved, wspec)

    # skipped_attention (STG)
    extra_stg = set(spec) - {"schedulers", "scale", "layers", "unguided_text", "unguided_mask", "from_time", "source"}
    if extra_stg:
        raise ContractRefusal(f"ZERO FALLBACK: unknown key(s) {sorted(extra_stg)} in {wspec}.")
    req_scale = resolved.get("global.stg_scale")
    scale = float(read_fact(spec, "scale", where=wspec, kind=float)) if req_scale is None else float(req_scale)
    default_layers = read_fact(spec, "layers", where=wspec, kind=list)
    req_layers = resolved.get("global.stg_layers")
    layers = parse_stg_layers(req_layers, default_layers, num_layers if num_layers is not None else 10**9)
    return {
        "type": "skipped_attention",
        "scale": scale,
        "layers": layers,
        "unguided_text": read_fact(spec, "unguided_text", where=wspec, kind=str, allowed=("positive", "negative")),
        "unguided_mask": read_fact(spec, "unguided_mask", where=wspec, kind=str, allowed=("positive", "negative")),
    }


class APGState:
    """Per-request Adaptive Projected Guidance momentum state (Amendment 58 B, 2.7.4.1).
    Projection runs strictly in `float64`, returning to the latent dtype."""

    def __init__(self) -> None:
        self._momentum_buf: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._momentum_buf = None

    def apply(
        self,
        v_c: np.ndarray,
        v_u: np.ndarray,
        x: np.ndarray,
        sigma: float,
        guidance_scale: float,
        *,
        scheduler_name: str,
        apg_cfg: Mapping[str, Any],
    ) -> np.ndarray:
        """Return guided velocity `(x - x_g) / T` (for `flow_euler`) or guided velocity whose `x - sigma*v == x_g`
        (for `flow_dpm_solver`, where `time_scale == 1.0` so `T == sigma`)."""
        orig_dtype = x.dtype
        g = float(guidance_scale)
        if g == 1.0:
            return v_c
        t_scale_map = apg_cfg["time_scale"]
        if scheduler_name not in t_scale_map:
            from neurobrix.core.config.container_contract import ContractRefusal
            raise ContractRefusal(f"ZERO FALLBACK: adaptive_projected.time_scale has no entry for scheduler {scheduler_name!r}.")
        T = float(t_scale_map[scheduler_name]) * float(sigma)
        x_f = x.astype(np.float32, copy=False)
        vc_f = v_c.astype(np.float32, copy=False)
        vu_f = v_u.astype(np.float32, copy=False)
        x_c = x_f - np.float32(T) * vc_f
        x_u = x_f - np.float32(T) * vu_f
        diff = x_c - x_u
        beta = float(apg_cfg["momentum"])
        if self._momentum_buf is None or self._momentum_buf.shape != diff.shape:
            self._momentum_buf = diff.copy()
        else:
            self._momentum_buf = diff + np.float32(beta) * self._momentum_buf
        d = self._momentum_buf
        axes = tuple(apg_cfg["axes"])
        thresh = float(apg_cfg["norm_threshold"])
        if thresh > 0.0:
            d_norm = np.sqrt(np.sum(d * d, axis=axes, keepdims=True))
            scale_factor = np.minimum(np.float32(1.0), np.float32(thresh) / np.maximum(d_norm, np.float32(1e-12)))
            d = d * scale_factor
        # Strict float64 orthogonal / parallel projection (Contract 2.7.4.1 step 4)
        d64 = d.astype(np.float64)
        xc64 = x_c.astype(np.float64)
        xc_norm = np.maximum(np.sqrt(np.sum(xc64 * xc64, axis=axes, keepdims=True)), 1e-12)
        u = xc64 / xc_norm
        p = np.sum(d64 * u, axis=axes, keepdims=True) * u
        o = d64 - p
        p_cast = p.astype(orig_dtype)
        o_cast = o.astype(orig_dtype)
        par_scale = float(apg_cfg["parallel_scale"])
        x_g = x_c.astype(orig_dtype) + np.asarray(g - 1.0, dtype=orig_dtype) * (o_cast + np.asarray(par_scale, dtype=orig_dtype) * p_cast)
        if T == 0.0:
            return v_c
        return ((x.astype(np.float32) - x_g.astype(np.float32)) / np.float32(T)).astype(orig_dtype)

