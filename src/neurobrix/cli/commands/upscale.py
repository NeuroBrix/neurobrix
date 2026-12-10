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

import logging
import sys
from pathlib import Path

from neurobrix import branch_door as _branch_door

log = logging.getLogger(__name__)


def cmd_upscale(args):
    """Image super-resolution via an upscaler container. The arguments are checked and the engine is chosen here, as
    `run` chooses it (cli/engine_choice.py): no flag = the default engine; a Triton mode's backend checked; a PyTorch
    mode without torch refused by name. Then the chosen branch's own upscale runs
    (`neurobrix.<branch>.cli.commands.upscale`): the PyTorch branch receives `cmd_upscale(args, mode)`,
    while the Triton branch receives `cmd_upscale(args, mode, cli_ops)` with the four CLI helpers
    (`resolve_model_arg`, `find_model`, `plan_why_unsaid`, `fail`), so the Triton branch reads nothing
    of `neurobrix.cli`. Nothing of either branch is read before the choice."""
    if not args.model or not args.input or not args.output:
        log.error("Error: --model, --input and --output are required.")
        sys.exit(1)
    input_path = Path(args.input)
    if not input_path.exists():
        log.error(f"Error: input image not found: {input_path}")
        sys.exit(1)
    from neurobrix.cli.engine_choice import choose_engine
    if (execution_mode := choose_engine(mode_as_flag(args), log)) is None:
        sys.exit(1)
    mod = _branch_door.module("cli.commands", "upscale")
    if _branch_door.side_of(execution_mode) == "triton":
        from neurobrix.cli import fail
        from neurobrix.cli.utils import find_model, plan_why_unsaid, resolve_model_arg
        return mod.cmd_upscale(
            args,
            execution_mode,
            {
                "resolve_model_arg": resolve_model_arg,
                "find_model": find_model,
                "plan_why_unsaid": plan_why_unsaid,
                "fail": fail,
            },
        )
    return mod.cmd_upscale(args, execution_mode)


def mode_as_flag(args):
    """`--mode X` is the engine flag `--X` (one rule, cli/engine_choice.py): set here, so passing both is refused
    there like two flags."""
    if getattr(args, "mode", None):
        setattr(args, args.mode.replace("-", "_"), True)     # the same choice said twice stays one
    return args


# Input-variable discovery and image preprocessing moved to the shared
# CLI/daemon brick (core/module/vision/input_processor.py) so the
# serving warm path takes the IDENTICAL preparation — the warm path
# previously fell through to the video contract and the family broke
# on serve warm, both engines (S3_FINDING_SERVE_UPSCALER_WARM,
# 2026-08-26). Thin aliases keep this module's call sites readable.
def find_input_variable(topology: dict) -> str:
    from neurobrix.core.module.vision.input_processor import (
        find_upscale_input_variable,
    )
    return find_upscale_input_variable(topology)


def load_and_preprocess_image(image_path: str, cache_path: Path):
    from neurobrix.core.module.vision.input_processor import (
        load_upscale_image,
    )
    return load_upscale_image(image_path, cache_path)
