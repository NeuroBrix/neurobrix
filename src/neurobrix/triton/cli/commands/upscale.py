"""`nbx upscale` - image super-resolution subcommand.

Loads an input image, runs it through an upscaler container
(family=upscaler) on the chosen execution mode, and writes the
high-resolution output image.

DATA-DRIVEN (R34): no per-model branching. The graph input
variable is read from `topology.connections` (the unique
`global.*` source). Image preprocessing (rescale factor, pad
alignment) is read from the container's embedded
`modules/processor/preprocessor_config.json`. Output
denormalisation is handled by the shared family-aware
`output_dispatch.save_image`.
"""
from __future__ import annotations
import json
import sys
import time
from neurobrix import branch_door as _branch_door
import logging
from neurobrix.core.module.vision.input_processor import (
    find_upscale_input_variable as find_input_variable,
    load_upscale_image as load_and_preprocess_image,
)
log = logging.getLogger("neurobrix.cli.commands.upscale")


def _drain_device() -> None:
    """The Triton engine drains its device around the timed run, through the allocator's runtime (R33: a --triton
    process never loads torch)."""
    from neurobrix.triton.device_ops import drain_current
    drain_current()


def _solve_upscale_plan(args, execution_mode: str, cli_ops):
    """Load the upscaler container, preprocess the input image, and solve the execution plan."""
    from neurobrix.nbx import NBXContainer

    PrismSolver, InputConfig = _branch_door.names("prism", "", "PrismSolver", "InputConfig")   # the chosen branch's Prism
    get_or_create_default_profile = _branch_door.names("prism", "autodetect", "get_or_create_default_profile")[0]
    launch_profile = _branch_door.names("prism", "loader", "launch_profile")[0]

    args.model = cli_ops["resolve_model_arg"](args.model)
    nbx_path = cli_ops["find_model"](args.model)

    log.debug("[1/4] Loading container...")
    container = NBXContainer.load(str(nbx_path))
    manifest = container.get_manifest() or {}
    family = manifest.get("family")
    if family != "upscaler":
        log.error(f"Error: model '{args.model}' is family='{family}', not 'upscaler'. Use `nbx run` for non-upscaler models.")
        sys.exit(1)

    cache_path = container._cache_path
    assert cache_path is not None, "Container cache path must be set"
    with open(cache_path / "topology.json", encoding="utf-8") as f:
        input_var = find_input_variable(json.load(f))

    log.debug("[2/4] Solving hardware allocation...")
    hw_profile = launch_profile(args.hardware or get_or_create_default_profile(), execution_mode, container_dir=cache_path)
    log.debug(f"   Profile: {hw_profile.id} ({hw_profile.total_vram_gb:.1f} GB)")

    log.debug("[3/4] Preprocessing input image...")
    from neurobrix.core.module.vision.upscale_pipeline import probe_upscale_input
    pixel_values, origin = probe_upscale_input(args.input, cache_path)
    _, _, in_h, in_w = pixel_values.shape
    log.debug(f"   Input tensor: {tuple(pixel_values.shape)} (original {origin.h}×{origin.w}, border {origin.border}, padded {in_h}×{in_w})")

    from neurobrix.core.module.vision.upscale_pipeline import compute_upscale_plan_hw, extract_upscale_options
    plan_h, plan_w = compute_upscale_plan_hw(in_h, in_w, cache_path, extract_upscale_options(args))
    execution_plan = PrismSolver().solve_smart(container, hw_profile, InputConfig(batch_size=1, height=plan_h, width=plan_w), mode=execution_mode)
    log.debug(f"   Strategy: {execution_plan.strategy}")
    # The choice, said out loud. Prism scores every viable strategy and takes
    # the fastest - invisible unless printed, and an engine that decides
    # without saying so is indistinguishable from one that decides badly.
    if cli_ops["plan_why_unsaid"](execution_plan):
        log.debug(f"   Why:      {cli_ops['plan_why_unsaid'](execution_plan)}")
    _cards = sorted({d for a in execution_plan.components.values() for d in (getattr(a, "devices", None) or [])})
    if _cards:
        log.debug(f"   Devices:  {', '.join(_cards)}  ({execution_plan.total_memory_mb:.0f} MB planned)")
    if getattr(execution_plan, "host_footprint", None):
        _host_summary = _branch_door.names("prism", "host_footprint", "summary")[0]
        log.debug(f"   Host:     {_host_summary(execution_plan.host_footprint)}")
    return nbx_path, family, hw_profile, execution_plan, input_var, pixel_values, origin


def cmd_upscale(args, execution_mode: str, cli_ops):
    """The upscale of an engine mode of this branch, chosen and checked by the common entry
    (`neurobrix.cli.commands.upscale.cmd_upscale`)."""
    from neurobrix.core.runtime.loader import NBXRuntimeLoader
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor
    from neurobrix.triton.core.runtime.output_dispatch import save_image

    nbx_path, family, hw_profile, execution_plan, input_var, pixel_values, origin = _solve_upscale_plan(args, execution_mode, cli_ops)
    pkg = NBXRuntimeLoader().load(str(nbx_path))
    from neurobrix.triton.dtype import declare_hardware_profile
    declare_hardware_profile(hw_profile)        # the Triton branch's declaration only where a Triton kernel runs
    executor = RuntimeExecutor(pkg, execution_plan, mode=execution_mode)

    from pathlib import Path as _Path
    from neurobrix.core.module.vision.upscale_pipeline import VIDEO_EXTENSIONS, extract_tile_overrides, extract_upscale_options, face_enhance_active, run_upscale_path
    _up_opts = extract_upscale_options(args)
    _up_opts["mode"] = execution_mode
    _up_opts["hardware_id"] = getattr(hw_profile, "id", None) or getattr(args, "hardware", None)
    _in_p = _Path(args.input)
    from neurobrix.core.module.vision.upscale_io import image_needs_advanced_io as _needs_adv_io
    from neurobrix.core.module.vision.upscale_patches import tiling_of as _tiling_of
    _use_adv = (
        _in_p.is_dir() or _in_p.suffix.lower() in VIDEO_EXTENSIONS
        or bool((_tiling_of(pkg.cache_path) or {}).get("pre_pad"))
        or any(_up_opts.get(k) is not None for k in ("outscale", "alpha_upsampler", "ext", "fps", "input_video", "pre_pad", "pad_size"))
        or face_enhance_active(pkg.topology, _up_opts)[0]
        or (_in_p.is_file() and _needs_adv_io(_in_p))
    )
    log.debug(f"[4/4] Running upscale ({execution_mode})...")
    outputs = None
    try:
        _drain_device()
        t0 = time.time()
        if not _use_adv:
            outputs = executor.execute({input_var: pixel_values, **extract_tile_overrides(_up_opts)})
        _drain_device()
        wall = time.time() - t0
    except Exception as e:
        cli_ops["fail"](e, what="the upscale failed: ")

    log.info(f"[Timing] Total execution: {wall:.2f}s")
    # The contract is input x scale exactly. The scale lookup and the
    # crop live in save_image - ONE point of truth for both entry
    # points (D-UPSCALE-SERVING-CROP); this caller only passes the
    # original size it owns.
    if _use_adv:
        from neurobrix.core.module.vision.upscale_pipeline import container_upscale_scale, extract_upscaler_output_np
        def _run_arr(arr_nchw, tile_ov):
            res = executor.execute({input_var: arr_nchw, **tile_ov})
            return extract_upscaler_output_np(res, executor, pkg)
        _scale = container_upscale_scale(pkg.cache_path, pkg.topology)
        saved_list = run_upscale_path(_in_p, _Path(args.output), pkg.cache_path, _scale, _run_arr, _up_opts, topology=pkg.topology)
        for _sp in saved_list:
            print(f"SAVED: {_sp}")
    else:
        saved = save_image(outputs, args.output, family, executor, pkg, orig_hw=origin)
        print(f"SAVED: {saved}")
    return 0
