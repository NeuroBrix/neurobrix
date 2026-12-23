"""The seed of a run: the request's, else the container's (`runtime/defaults.json` `seed`, contract 2.7.4). A container
that declares null leaves it to chance as its creator does: one is drawn for the request, and the run records it."""
from __future__ import annotations

import logging
import secrets
from typing import Any, Mapping, Optional

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

_log = logging.getLogger(__name__)


def run_seed(inputs: Mapping[str, Any], defaults: Mapping[str, Any]) -> Optional[int]:
    """The seed this request runs under; None for a container that declares none (a text model's decode takes the
    request's or draws unseeded), whose every draw that needs one refuses by name."""
    asked = inputs.get("global.seed")
    if asked is not None:
        return int(asked)
    if "seed" not in defaults:
        return None
    declared = read_fact(defaults, "seed", where="runtime/defaults.json", kind=int, nullable=True)
    if declared is not None:
        return declared
    drawn = secrets.randbelow(2 ** 32)
    _log.info("[Seed] neither the request nor the model names a seed: this request runs under %d "
              "(ask for seed %d to make the same output again)", drawn, drawn)
    return drawn


def seed_of(resolved: Mapping[str, Any]) -> int:
    """The seed the executor recorded for this run (`global.seed`), refused by name when the run has none."""
    seed = resolved.get("global.seed")
    if seed is None:
        raise ContractRefusal("ZERO FALLBACK (red line 23): this flow draws at random, and neither the request "
                              "(--seed) nor the container (runtime/defaults.json 'seed') declares a seed.")
    return int(seed)
