"""`nbx upscale` — image super-resolution subcommand.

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


def cmd_upscale(args, execution_mode: str, cli_ops=None):
    """The upscale of an engine mode of this branch, chosen and checked by the common entry
    (`neurobrix.cli.commands.upscale.cmd_upscale`)."""
    if cli_ops is None:
        raise RuntimeError("ZERO FALLBACK: cli_ops must be supplied by neurobrix.cli.commands.upscale.")
    from neurobrix.nbx import NBXContainer
    from neurobrix.core.runtime.loader import NBXRuntimeLoader
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor
    from neurobrix.triton.core.runtime.output_dispatch import save_image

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
        log.error(
            f"Error: model '{args.model}' is family='{family}', not "
            f"'upscaler'. Use `nbx run` for non-upscaler models.")
        sys.exit(1)

    cache_path = container._cache_path
    assert cache_path is not None, "Container cache path must be set"
    with open(cache_path / "topology.json", encoding="utf-8") as f:
        topology = json.load(f)
    input_var = find_input_variable(topology)

    log.debug("[2/4] Solving hardware allocation...")
    hw_profile = launch_profile(args.hardware or get_or_create_default_profile(), execution_mode,
                                container_dir=cache_path)
    log.debug(f"   Profile: {hw_profile.id} ({hw_profile.total_vram_gb:.1f} GB)")

    log.debug("[3/4] Preprocessing input image...")
    pixel_values, (orig_h, orig_w) = load_and_preprocess_image(
        args.input, cache_path)
    _, _, in_h, in_w = pixel_values.shape
    log.debug(f"   Input tensor: {tuple(pixel_values.shape)} "
              f"(original {orig_h}×{orig_w}, padded {in_h}×{in_w})")

    input_config = InputConfig(
        batch_size=1, height=in_h, width=in_w, dtype="float32",
    )
    solver = PrismSolver()
    execution_plan = solver.solve_smart(container, hw_profile, input_config,
                                        mode=execution_mode)
    log.debug(f"   Strategy: {execution_plan.strategy}")
    # The choice, said out loud. Prism scores every viable strategy and takes
    # the fastest — invisible unless printed, and an engine that decides
    # without saying so is indistinguishable from one that decides badly.
    if cli_ops["plan_why_unsaid"](execution_plan):
        log.debug(f"   Why:      {cli_ops['plan_why_unsaid'](execution_plan)}")
    _cards = sorted({
        d for a in execution_plan.components.values()
        for d in (getattr(a, "devices", None) or [])
    })
    if _cards:
        log.debug(f"   Devices:  {', '.join(_cards)}"
                  f"  ({execution_plan.total_memory_mb:.0f} MB planned)")
    if getattr(execution_plan, "host_footprint", None):
        _host_summary = _branch_door.names("prism", "host_footprint", "summary")[0]
        log.debug(f"   Host:     {_host_summary(execution_plan.host_footprint)}")

    loader = NBXRuntimeLoader()
    pkg = loader.load(str(nbx_path))

    from neurobrix.triton.dtype import declare_hardware_profile
    declare_hardware_profile(hw_profile)        # the Triton branch's declaration only where a Triton kernel runs
    executor = RuntimeExecutor(pkg, execution_plan, mode=execution_mode)

    log.debug(f"[4/4] Running upscale ({execution_mode})...")
    inputs = {input_var: pixel_values}
    try:
        _drain_device()
        t0 = time.time()
        outputs = executor.execute(inputs)
        _drain_device()
        wall = time.time() - t0
    except Exception as e:
        cli_ops["fail"](e, what="the upscale failed: ")

    log.info(f"[Timing] Total execution: {wall:.2f}s")

    # The contract is input x scale exactly. The scale lookup and the
    # crop live in save_image — ONE point of truth for both entry
    # points (D-UPSCALE-SERVING-CROP); this caller only passes the
    # original size it owns.
    saved = save_image(outputs, args.output, family, executor, pkg,
                       orig_hw=(orig_h, orig_w))
    print(f"SAVED: {saved}")
    return 0
