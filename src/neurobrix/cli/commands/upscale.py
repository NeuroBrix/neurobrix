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
from pathlib import Path

log = logging.getLogger(__name__)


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


# SEP-b scaffold: the names of this file bound to a library live in its branch copies (neurobrix.pytorch.cli.commands.upscale, neurobrix.triton.cli.commands.upscale),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__)
