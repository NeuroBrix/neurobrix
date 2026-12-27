"""What the compiled CFG engine (core/cfg/engine.CFGEngine) and the Triton one (triton/cfg/engine.TritonCFGEngine) ran
alike, body for body - written once. Torch-free at import (the Triton engine inherits it, R33; the core/cfg package
loads torch); the tensors `apply_guidance` combines are each branch's own.
"""
from __future__ import annotations

import math
from enum import Enum, auto
from typing import Any, Callable, Optional

import numpy as np

#: contract 2.2 `config.cfg_formula`: how a component's two guidance branches combine (closed set)
CFG_FORMULAS = ("uncond_plus_scale_diff", "pos_plus_scale_diff")
#: contract 2.2 `config.guidance_mode` of a diffusion denoiser (closed set): `cfg` runs the two guidance passes
#: [uncond, cond], `embedded` takes the scale as an input of one pass (Flux-style), `none` runs one unguided pass
GUIDANCE_MODES = ("cfg", "embedded", "none")
#: contract 2.2 `config.guidance_schedule`: what the guidance scale is at each step of the loop (closed set)
GUIDANCE_SCHEDULES = ("constant", "cogvideox_cosine_pow5", "opensora_oscillation_10")
#: contract 2.2 `config.image_guidance_schedule`: how strongly the image pulls at each step and frame (closed set)
IMAGE_GUIDANCE_SCHEDULES = ("opensora_oscillation_10_ramp",)
#: the same of a given video, contract 2.2 `clip_latent_conditioning.image_guidance_schedule` (closed set)
CLIP_GUIDANCE_SCHEDULES = ("opensora_oscillation_10",)
#: the flow whose loop components are the diffusion denoisers contract 2.2 gives a `guidance_mode`
DIFFUSION_FLOW = "iterative_process"


def _component_fact(cache_path: Any, component: str, key: str, allowed: tuple) -> str:
    """Contract 2.2 `config.<key>` of `component` (`components/<component>/profile.json`), in its closed set, or a
    refusal naming the component and the key. (The contract reader is imported here: this module loads standalone,
    with no package import, test-proved.)"""
    from neurobrix.core.config.container_contract import component_config, read_fact
    config, where = component_config(cache_path, component)
    return read_fact(config, key, where=where, kind=str, allowed=allowed)


def cfg_formula_of(cache_path: Any, component: str) -> str:
    """Contract 2.2 `config.cfg_formula` of `component`: a guidance combination is the creator's fact, never
    assumed."""
    return _component_fact(cache_path, component, "cfg_formula", CFG_FORMULAS)


def guidance_schedule_of(cache_path: Any, component: str) -> str:
    """Contract 2.2 `config.guidance_schedule` of `component`: how its creator moves the guidance scale step by step."""
    return _component_fact(cache_path, component, "guidance_schedule", GUIDANCE_SCHEDULES)


def step_guidance_scale(schedule: str, scale: float, step: int, timestep: float, steps: int) -> float:
    """The guidance scale of one step, as the creator named by `schedule` computes it. `step` counts from 0 over the
    `steps` of the request, `timestep` is the scheduler's raw value (what the creator's formula reads, a value of the
    training schedule and not the step's number)."""
    if schedule == "constant":
        return scale
    if schedule == "cogvideox_cosine_pow5":
        return 1 + scale * ((1 - math.cos(math.pi * ((steps - timestep) / steps) ** 5.0)) / 2)
    if schedule == "opensora_oscillation_10":
        return scale if step < 10 or step % 2 == 0 else 1.0
    from neurobrix.core.config.container_contract import ContractRefusal
    raise ContractRefusal(f"ZERO FALLBACK (red line 23): guidance_schedule {schedule!r} is not in {GUIDANCE_SCHEDULES}.")


def image_guidance_schedule_of(cache_path: Any, component: str) -> Optional[str]:
    """Contract 2.2 `config.image_guidance_schedule` of `component`, None for a denoiser its creator guides by the
    prompt alone."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    config, where = component_config(cache_path, component)
    if "image_guidance_schedule" not in config:
        return None
    return read_fact(config, "image_guidance_schedule", where=where, kind=str, allowed=IMAGE_GUIDANCE_SCHEDULES)


def guidance_passes_of(cache_path: Any, topology: dict, scale: Optional[float], image: bool,
                       low_noise_scale: Optional[float] = None) -> int:
    """The passes one diffusion step makes, the ONE count of the engines and of their plans: one where no denoiser guides
    by two passes, or where `scale` leaves the prompt's prediction as it is (`guides_at`); [negative, prompt] elsewhere;
    and before them the negative one without the image when an image is given to a denoiser its creator guides by the
    image too, which pulls whatever the prompt's scale. With no scale at all the step is counted guided: the engine
    refuses it by name before it runs. `low_noise_scale`: the scale of the expert of the low noise, in a model that
    switches denoiser along its schedule; its steps are counted by the expert that makes the most passes."""
    if guidance_mode_of(cache_path, topology) != "cfg":
        return 1
    denoisers = topology["flow"]["loop"]["components"]
    if image and any([image_guidance_schedule_of(cache_path, c) for c in denoisers]):
        return 3
    if scale is None:
        return 2
    low_noise = [c for c in denoisers if low_noise_scale is not None
                 and topology["components"][c].get("role") == "denoiser_low_noise"]
    return 2 if any([guides_at(cache_path, c, low_noise_scale if c in low_noise else scale) for c in denoisers]) else 1


def _linspace(start: float, end: float, count: int) -> np.ndarray:
    """`torch.linspace(start, end, count)` in float32, as it computes it: from the start up to the middle, from the end
    after it."""
    start, end = np.float32(start), np.float32(end)
    if count == 1:
        return np.asarray([start], dtype=np.float32)
    step, i = np.float32((end - start) / np.float32(count - 1)), np.arange(count, dtype=np.float32)
    return np.where(i < count // 2, start + step * i, end - step * (np.float32(count - 1) - i)).astype(np.float32)


def image_guidance_factors(schedule: str, scale: float, step: int, steps: int, frames: int) -> np.ndarray:
    """How strongly the image pulls at `step` (from 0, over the `steps` of the request) on each of the `frames` latent
    frames, float32, as the creator named by `schedule` computes it: at a step that guides above one, a ramp from 1.0 at
    the first frame up to a bound that falls to 1.0 with the steps, or the same pull on every frame where a video is
    given (hpcaitech/Open-Sora@7ad6a96a `opensora/utils/sampling.py:120-133,206-216,691-693`)."""
    if schedule not in IMAGE_GUIDANCE_SCHEDULES + CLIP_GUIDANCE_SCHEDULES:
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): image_guidance_schedule {schedule!r} is not in "
                              f"{IMAGE_GUIDANCE_SCHEDULES + CLIP_GUIDANCE_SCHEDULES}.")
    factor = step_guidance_scale("opensora_oscillation_10", scale, step, 0.0, steps)
    if factor > 1.0 and schedule in IMAGE_GUIDANCE_SCHEDULES:
        return _linspace(1.0, _linspace(factor, 1.0, steps + 1)[step], frames)
    return np.full(frames, factor, dtype=np.float32)


#: the scale at which each contract 2.2 `cfg_formula` gives back its conditioned branch alone, so one pass suffices
#: (amendment 14: the neutral factor comes from the formula, never a fixed number of the engine). Arithmetic of the
#: formula, not a model value: neg + 1 * (pos - neg) = pos; pos + 0 * (pos - neg) = pos.
NEUTRAL_SCALE = {"uncond_plus_scale_diff": 1.0, "pos_plus_scale_diff": 0.0}


def neutral_scale_of(cache_path: Any, component: str) -> float:
    """The scale at which `component`'s own guidance combination (contract 2.2 `config.cfg_formula`) is its
    conditioned branch alone."""
    return NEUTRAL_SCALE[cfg_formula_of(cache_path, component)]


def guides_at(cache_path: Any, component: str, scale: float) -> bool:
    """Whether `component` makes its second pass at `scale`: above contract 2.2 `config.cfg_active_above` where its
    creator writes such a bound, off its formula's neutral scale (`neutral_scale_of`) everywhere else."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    config, where = component_config(cache_path, component)
    if "cfg_active_above" in config:
        return float(scale) > read_fact(config, "cfg_active_above", where=where, kind=float)
    return float(scale) != neutral_scale_of(cache_path, component)


def guided_decode_component(topology: dict) -> Any:
    """The component whose contract 2.2 `config.guidance_mode` decides a token decode's guidance (amendment 14): an
    image-AR generation's `flow.generation.head_component` (Janus `gen_head`), a speech LM's autoregressive stage
    (chatterbox `t3_cfg`). None for a flow that guides no decode (an LLM, an STT, an upscaler)."""
    from neurobrix.core.config.container_contract import ContractRefusal
    flow = topology.get("flow") or {}
    kind = flow.get("type")
    if kind == "autoregressive_generation" and (flow.get("generation") or {}).get("type") == "autoregressive_image":
        head = (flow.get("generation") or {}).get("head_component")
        if not head:
            raise ContractRefusal("ZERO FALLBACK (red line 23): topology.json flow.generation names no "
                                  "head_component; contract 2.2 reads the image decode's config.guidance_mode from it.")
        return head
    if kind == "tts_llm":
        for st in flow.get("stages") or []:
            if st.get("execution") == "autoregressive" and st.get("component"):
                return st["component"]
        raise ContractRefusal("ZERO FALLBACK (red line 23): topology.json flow.stages of the tts_llm flow name no "
                              "autoregressive component; contract 2.2 reads its config.guidance_mode from it.")
    return None


def component_guides(cache_path: Any, component: str, scale: Any) -> bool:
    """Whether a guided decode component runs its two passes (amendment 14): its contract 2.2 `config.guidance_mode`
    is `cfg` and the scale guides (`guides_at`). `embedded` and `none` run one pass
    whatever the scale; `cfg` with no scale is refused by name."""
    from neurobrix.core.config.container_contract import ContractRefusal
    if _component_fact(cache_path, component, "guidance_mode", GUIDANCE_MODES) != "cfg":
        return False
    if scale is None:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): '{component}' declares config.guidance_mode cfg and "
                              f"neither the request nor runtime/defaults.json gives a guidance_scale.")
    return guides_at(cache_path, component, scale)


def guidance_mode_of(cache_path: Any, topology: dict) -> str:
    """Contract 2.2 `config.guidance_mode` of a diffusion flow's denoisers (`topology.flow.loop.components`), or a
    refusal by name: a flow with no loop component, a denoiser that declares none, two denoisers that disagree (one
    run takes one guidance decision for its whole loop)."""
    from neurobrix.core.config.container_contract import ContractRefusal
    denoisers = list(((topology.get("flow") or {}).get("loop") or {}).get("components") or [])
    if not denoisers:
        raise ContractRefusal("ZERO FALLBACK (red line 23): topology.json flow.loop.components names no denoiser; "
                              "contract 2.2 reads config.guidance_mode from each.")
    modes = {c: _component_fact(cache_path, c, "guidance_mode", GUIDANCE_MODES) for c in denoisers}
    if len(set(modes.values())) != 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the denoisers declare different config.guidance_mode "
                              f"{modes}; one run guides its whole loop one way.")
    return next(iter(modes.values()))


class CFGMode(Enum):
    """CFG execution mode."""
    DISABLED = auto()     # One pass (guidance_mode embedded or none, or a scale that guides nothing)
    BATCHED = auto()      # Batch [cond, uncond] together (default)
    SEQUENTIAL = auto()   # Run cond/uncond separately (TP strategy)


class CFGSteps:
    """The CFG engine's state and the steps both branches share; each engine inherits it."""

    def __init__(
        self,
        ctx,
        execute_component_fn: Callable[[str, str], Any],
        extract_primary_output_fn: Callable[[str, Any], Any],
        guidance_scale: float = 7.5,
        mode: CFGMode = CFGMode.BATCHED,
        guidance_scale_2: Optional[float] = None,
    ):
        self._ctx = ctx
        self._execute_component = execute_component_fn
        self._extract_primary_output = extract_primary_output_fn
        self.guidance_scale = guidance_scale
        self.guidance_scale_2 = guidance_scale_2
        self.mode = mode
        self._cfg_formulas: dict = {}

    def _cfg_formula(self, comp_name: str) -> str:
        """The loop component's declared guidance combination (`cfg_formula_of`), read once per engine."""
        if comp_name not in self._cfg_formulas:
            self._cfg_formulas[comp_name] = cfg_formula_of(self._ctx.pkg.cache_path, comp_name)
        return self._cfg_formulas[comp_name]

    @property
    def is_enabled(self) -> bool:
        """Check if CFG is enabled (two guidance passes)."""
        return self.mode != CFGMode.DISABLED

    def _split_components(self) -> frozenset:
        """The loop components the plan runs one guidance branch at a time - the plan's decision
        (`ExecutionPlan.cfg_split_components`), never this engine's."""
        return frozenset(getattr(self._ctx.plan, "cfg_split_components", None) or ())

    def combined_passes(
        self, comp_name: str, passes, guidance_scale: float, pull,
        pag_scale: Optional[float] = None, apg_ctx=None, stg_g_is_one: bool = False,
    ):
        """(uncond, cond, the step's prediction) from the predictions of its passes:
        - [cond, stg] when `stg_g_is_one` is True (2-pass STG at g==1: v_c + a*(v_c - v_p)),
        - [uncond, cond, pag] when `pag_scale` is set (C9 Sana PAG / C29 STG 3-pass),
        - [uncond, cond] with `apg_ctx` (C29 APG in float64),
        - [blank, uncond, cond] when `pull` is set (image guidance),
        - [uncond, cond] by the denoiser's declared formula + optional Z-Image cfg_normalization (C28)."""
        if stg_g_is_one and pag_scale is not None and len(passes) == 2:
            cond, pag = passes
            return cond, cond, cond + float(pag_scale) * (cond - pag)
        if pag_scale is not None and len(passes) == 3:
            from neurobrix.core.module.vision.image_guidance import combine_pag_guidance
            uncond, cond, pag = passes
            return uncond, cond, combine_pag_guidance(uncond, cond, pag, guidance_scale=guidance_scale, pag_scale=float(pag_scale))
        if apg_ctx is not None and len(passes) == 2:
            uncond, cond = passes
            apg_state, x_t, sigma, sched_name, apg_cfg = apg_ctx
            is_torch = hasattr(cond, "detach") and hasattr(cond, "cpu")
            vc_np = cond.detach().float().cpu().numpy() if is_torch else cond.float().numpy()
            vu_np = uncond.detach().float().cpu().numpy() if is_torch else uncond.float().numpy()
            x_np = x_t.detach().float().cpu().numpy() if is_torch else x_t.float().numpy()
            out_np = apg_state.apply(vc_np, vu_np, x_np, sigma, guidance_scale, scheduler_name=sched_name, apg_cfg=apg_cfg)
            if is_torch:
                pred = cond.new_tensor(out_np).to(device=cond.device, dtype=cond.dtype)
            else:
                dev = getattr(cond.device, "index", cond.device)
                pred = type(cond).from_numpy(np.ascontiguousarray(out_np, dtype=np.float32), device=dev)
                if hasattr(pred, "to") and hasattr(cond, "dtype") and pred.dtype != cond.dtype:
                    pred = pred.to(cond.dtype)
            return uncond, cond, pred
        *blank, uncond, cond = passes
        if blank:
            return uncond, cond, self.apply_image_guidance(cond, uncond, blank[0], guidance_scale, pull)
        sched = self._ctx.modules.get("scheduler") if hasattr(self._ctx, "modules") else None
        gc = getattr(getattr(sched, "solver", None), "guided_channels", None)
        if gc is not None and int(gc) > 0 and len(cond.shape) >= 2 and int(cond.shape[1]) > int(gc):
            pred = self._apply_partial_channel_guidance(cond, uncond, guidance_scale, self._cfg_formula(comp_name), int(gc))
        else:
            pred = self.apply_guidance(cond, uncond, guidance_scale, self._cfg_formula(comp_name))
        defaults = getattr(self._ctx.pkg, "defaults", None) or {}
        cfg_norm = self._ctx.variable_resolver.resolved.get("global.cfg_normalization", defaults.get("cfg_normalization"))
        if cfg_norm is not None and float(cfg_norm) > 0.0:
            pred = self.apply_cfg_norm_clamp(pred, cond, float(cfg_norm))
        return uncond, cond, pred

    def _apply_partial_channel_guidance(self, cond, uncond, guidance_scale: float, formula: str, gc: int):
        """Guide only the first `gc` channels (`IDDPM` guided_channels=3); keep remaining channels from `cond`."""
        c_rest = int(cond.shape[1]) - gc
        guided_head = self.apply_guidance(cond.narrow(1, 0, gc), uncond.narrow(1, 0, gc), guidance_scale, formula)
        return self._cat_channel_dim(guided_head, cond.narrow(1, gc, c_rest))

    def _stage_pag_skip(
        self, batched: dict, pag_skip_spec, make_tensor_fn,
        comp_name: str | None = None, n: int | None = None, extra_restore: dict | None = None,
    ) -> None:
        if pag_skip_spec is not None:
            name, arr = pag_skip_spec
            t = make_tensor_fn(arr)
            key = name if "." in name else f"global.{name}"
            batched[key] = t
            self._ctx.variable_resolver.set(key, t)
            if key != name:
                batched[name] = t
                self._ctx.variable_resolver.set(name, t)
        if comp_name is not None and n is not None and extra_restore is not None:
            self._collect_staged_branch_switches(comp_name, n, batched, extra_restore)

    def _collect_staged_branch_switches(self, comp_name: str, n: int, batched: dict, extra_restore: dict) -> None:
        """Register 1D [n] per-branch switch tensors staged on the resolver for `comp_name` graph inputs so
        `by_branch()` splits them [0..n-1] and `_restore_batched_cfg_state` restores them afterwards."""
        executors = getattr(self._ctx, "executors", None) or {}
        dag = getattr(executors.get(comp_name), "_dag", None) or {}
        vr_resolved = self._ctx.variable_resolver.resolved
        for spec in dag.get("tensors", {}).values():
            name = spec.get("input_name")
            if not name:
                continue
            for key in (f"{comp_name}.{name}", f"global.{name}"):
                if key in batched or key in extra_restore or key not in vr_resolved:
                    continue
                val = vr_resolved[key]
                shape = getattr(val, "shape", None)
                if shape is not None and len(shape) == 1 and int(shape[0]) == n:
                    batched[key] = val
                    extra_restore[key] = val
                    if key == f"global.{name}" and name in vr_resolved and name not in batched:
                        batched[name] = vr_resolved[name]
                        extra_restore[name] = vr_resolved[name]
                    break

    @staticmethod
    def _batch_guidance_tensors(neg_hidden, pos_hidden, current_state, unguided_state, n: int, pag_scale, cat_fn, stg_spec=None):
        if stg_spec is not None:
            if stg_spec.get("g_is_one"):
                return cat_fn([pos_hidden, pos_hidden], dim=0), cat_fn([current_state] * 2, dim=0)
            u_text = pos_hidden if stg_spec.get("unguided_text") == "positive" else neg_hidden
            return cat_fn([u_text, pos_hidden, pos_hidden], dim=0), cat_fn([current_state] * 3, dim=0)
        if pag_scale is not None:
            return cat_fn([neg_hidden, pos_hidden, pos_hidden], dim=0), cat_fn([current_state] * 3, dim=0)
        bh = cat_fn([neg_hidden] * (n - 1) + [pos_hidden], dim=0)
        bs = cat_fn([unguided_state, current_state], dim=0) if (unguided_state is not None and n == 2) else cat_fn([current_state] * n, dim=0)
        return bh, bs

    def _batch_guidance_masks(self, neg_mask, pos_mask, n: int, pag_scale, cat_fn, ones_fn, stg_spec=None):
        mods = getattr(self._ctx, "modules", None) or {}
        solver_tm = getattr(getattr(mods.get("scheduler"), "solver", None), "text_mask", None)
        if solver_tm is False:
            return cat_fn([ones_fn(pos_mask)] * n, dim=0)
        if solver_tm is True:
            return cat_fn([pos_mask] * n, dim=0)
        if stg_spec is not None:
            if stg_spec.get("g_is_one"):
                return cat_fn([pos_mask, pos_mask], dim=0)
            u_mask = pos_mask if stg_spec.get("unguided_mask") == "positive" else neg_mask
            return cat_fn([u_mask, pos_mask, pos_mask], dim=0)
        return cat_fn(([neg_mask, pos_mask, pos_mask] if pag_scale is not None else [neg_mask] * (n - 1) + [pos_mask]), dim=0)

    @staticmethod
    def apply_cfg_norm_clamp(pred, cond, max_norm_ratio: float):
        """Clamp L2 norm of guided prediction via `image_guidance.apply_truncated_norm_cfg` (C28 Z-Image-Turbo)."""
        import numpy as np
        from neurobrix.core.module.vision.image_guidance import apply_truncated_norm_cfg
        is_torch = hasattr(pred, "detach")
        p_np = pred.detach().float().cpu().numpy() if is_torch else pred.float().numpy()
        c_np = cond.detach().float().cpu().numpy() if is_torch else cond.float().numpy()
        normed = apply_truncated_norm_cfg(c_np, p_np, guidance_scale=0.0, cfg_normalization=max_norm_ratio, cfg_truncation=1.0, t_norm=0.0)
        ori_n, new_n = float(np.linalg.norm(c_np)), float(np.linalg.norm(p_np))
        limit = ori_n * max_norm_ratio
        return (pred * (limit / new_n)) if (new_n > limit and new_n > 1e-8 and normed is not None) else pred

    @staticmethod
    def apply_image_guidance(cond_output, uncond_output, blank_output, guidance_scale: float, image_scale):
        """The three passes of a step guided by the prompt and by an image: `blank_output` is the negative prompt without
        the image, `image_scale` the pull of the image on each position. blank + image_scale * (uncond - blank) +
        guidance_scale * (cond - uncond) (hpcaitech/Open-Sora@7ad6a96a `opensora/utils/sampling.py:219`)."""
        return (blank_output + image_scale * (uncond_output - blank_output)
                + guidance_scale * (cond_output - uncond_output))

    @staticmethod
    def apply_guidance(cond_output, uncond_output, guidance_scale: float, formula: str):
        """The two guidance branches combined by the component's declared formula (`cfg_formula_of`):
        `uncond_plus_scale_diff` = uncond + scale * (cond - uncond), `pos_plus_scale_diff` = cond + scale * (cond -
        uncond). Pure arithmetic on whatever the branch hands in (torch, nbxtensor or numpy)."""
        if formula == "uncond_plus_scale_diff":
            return uncond_output + guidance_scale * (cond_output - uncond_output)
        if formula == "pos_plus_scale_diff":
            return cond_output + guidance_scale * (cond_output - uncond_output)
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): cfg_formula {formula!r} is not in {CFG_FORMULAS}.")

    @staticmethod
    def apply_reference_guidance(passes: dict, formula: str, guidance_scale: float, image_scale: float):
        """Combine the passes of a denoiser declaring `config.reference_guidance` (contract 2.2.3, Amendment 62).
        `passes` maps each declared pass name ("none", "image", "text", "both") to its denoiser prediction.
        Pure arithmetic on whatever tensor type the branch hands in (torch, nbxtensor or numpy)."""
        if formula == "image_then_text":
            u, i, f = passes["none"], passes["image"], passes["both"]
            return u + image_scale * (i - u) + guidance_scale * (f - i)
        if formula == "image_only":
            u, i = passes["none"], passes["image"]
            return u + image_scale * (i - u)
        if formula == "image_after_text":
            t, f = passes["text"], passes["both"]
            return t + image_scale * (f - t)
        if formula == "text_only":
            u, t = passes["none"], passes["text"]
            return u + guidance_scale * (t - u)
        if formula == "text_after_image":
            i, f = passes["image"], passes["both"]
            return i + guidance_scale * (f - i)
        if formula == "image_plus_text":
            u, i, t = passes["none"], passes["image"], passes["text"]
            return u + guidance_scale * (t - u) + image_scale * (i - u)
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): reference_guidance formula {formula!r} is not in {REFERENCE_GUIDANCE_FORMULAS}."
        )


REFERENCE_GUIDANCE_PASSES = ("none", "image", "text", "both")
REFERENCE_GUIDANCE_FORMULAS = (
    "image_then_text",
    "image_only",
    "image_after_text",
    "text_only",
    "text_after_image",
    "image_plus_text",
)


def reference_guidance_spec(cache_path, component: str) -> dict:
    """Contract 2.2.3 `config.reference_guidance` of `component` (Amendment 62): `active_above`, `passes`, `formulas`,
    and `default`, every key required and refused by name when absent or unknown."""
    from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact
    config, where = component_config(cache_path, component)
    rg = read_fact(config, "reference_guidance", where=where, kind=dict)
    sub = f"{where} reference_guidance"
    active_above = float(read_fact(rg, "active_above", where=sub, kind=float))
    passes = list(read_fact(rg, "passes", where=sub, kind=list))
    if tuple(passes) != REFERENCE_GUIDANCE_PASSES:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {sub} passes={passes!r}; expected {list(REFERENCE_GUIDANCE_PASSES)!r}."
        )
    formulas = read_fact(rg, "formulas", where=sub, kind=dict)
    unknown = sorted(k for k in formulas if k not in REFERENCE_GUIDANCE_FORMULAS)
    if not formulas or unknown:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {sub} formulas has invalid keys {unknown or list(formulas)!r}; "
            f"allowed: {list(REFERENCE_GUIDANCE_FORMULAS)!r}."
        )
    default = read_fact(rg, "default", where=sub, kind=str)
    if default not in formulas:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {sub} default={default!r} is not in declared formulas {sorted(formulas)!r}."
        )
    return {"active_above": active_above, "passes": passes, "formulas": dict(formulas), "default": default}


def guidance_embedding_component(topology: dict):
    """The first loop component that takes a `guidance` input (a guidance-embedding model, Flux-style): the
    scale is embedded. None when no loop component declares one. It says nothing of the passes a step makes,
    which the container's `guidance_mode` states (`guidance_passes_of`). Both Prism twins and the guidance
    conditioning spec ask it."""
    loop_components = topology.get("flow", {}).get("loop", {}).get("components", [])
    components_data = topology.get("components", {})
    for comp_name in loop_components:
        if "guidance" in components_data.get(comp_name, {}).get("interface", {}).get("inputs", []):
            return comp_name
    return None
