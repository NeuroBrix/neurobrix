#!/usr/bin/env python3
"""The request a tool runs a model at, DERIVED from the current container's build - one place.

Two tools must ask a model for the SAME request: the regression matrix, whose cells are the
verification, and the certification census, whose keys are what the verification is served
from. On 2026-09-28 they did not. Sana_1600M_1024px_MultiLing was rebuilt (its build moved to
960x1088); the census took its request from a static table written from the OLD container
(768x1024) while the matrix derived 704x1088 from the new one. 72 keys were certified for a
request the verification never makes, and the zero-miss verification met 42 uncertified keys.
The rule (supervisor, 2026-09-28, restating the owner): after any rebuild, a model's census is
re-run on the NEW container at the request derived from the new build - never a stale table.

So the derivation lives here and both tools import it:

* `off_trace_size(model, family)` - for an image or video request, the container's own size
  (`resolution.container_size`, the executor's and the plan's one authority) scaled by the
  family's `confirmation.size_fraction`, then the height taken to three quarters, on the family's
  lattice (64 pixels for an image, 32 for a video): a smaller, non-square request away from the
  build, the one class that catches a swapped or frozen spatial axis. None for the families whose judged request is already away
  from its build extents (a prompt is not 23 tokens, a clip is not the build clip).
* `derived_request(model, family)` - the family's judged request (`precision_zoo_campaign.
  request_args`: its calibration section, its media, its bound) with the family's `confirmation:`
  values (the owner's method, 2026-09-28: the smallest request that still judges), at that size.
* `model_confirmation(family, manifest)` - those values for ONE model: the family's, with the
  container's own (manifest.json `validation.confirmation`, contract 2.8 amendment 16, written by the build from the
  registry with its source) over them. The supervisor, 2026-10-04 00:33: a model is judged at the
  smallest request where the vendor's own pipeline gives a correct output - Allegro's vendor is
  blank at the video family's 4 steps and recognisable at 10. The model carries its value; no
  model is named here.
* `gate_request(model, family)` - the request a GATE cell runs (the validation regime, Hocine Benkelaya 2026-10-13 14:20,
  rule 2): the derived request with the model's gate values (`model_gate`: the container's own
  manifest.json `validation.gate`, written by the build from the registry with its source) over it -
  the fewest steps, frames and pixels that still exercise the path, a gate run lasting at most ten minutes.
  A gate proves rc 0, zero certified miss and the arms' agreement; quality is judged once per model and branch at
  the derived (judging) request, recorded in docs/reference/judgments.jsonl. A model whose container states no
  gate value is gated at its judging request.
* `requested_size(request)` - the (height, width) a request asks for, as the CLI reads it.

The container is read through `core.paths.cache_dir()` at call time - the same door the engine
run reads - so a derivation and the run it describes can never look at two different caches.

Writing a request table (for a tool that takes one, e.g. `certified_census.py --requests-json`)
from the containers as they are NOW:

    python tools/container_request.py --models A,B --out requests.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "src"))

import precision_zoo_campaign as Z  # noqa: E402  the judged request (request_args), the family

#: The spatial lattice an off-build size is taken on, per family whose request names a size.
LATTICE = {"image": 64, "video": 32}
#: The request flags that carry a spatial size - what a request table must agree on.
SIZE_FLAGS = ("--height", "--width")


def confirmation(family: str) -> dict:
    """The family's `confirmation:` section (config/families/<family>.yml): the smallest request that
    still judges a model of the family - the owner's method, 2026-09-28: a matrix or gate cell
    CONFIRMS a certified model, it does not render for quality ({} when the family's own stimulus
    already is that). Data, so the values are changed in the YAML, never here."""
    from neurobrix.core.config import get_family_config
    return dict(get_family_config(family).get("confirmation") or {})


#: The key of a carried value that is its citation, never a request value.
SOURCE = "source"


def container_manifest(model: str) -> dict:
    """The container's manifest.json, through the one door the run reads (`core.paths.cache_dir()`), opened as the
    run opens it: a container whose graphs were not written at the symbolic fixed point (one built before the
    contract) is refused by name here as at load (`nbx.fixed_point.refuse_unstamped`), so its missing contract
    blocks are never read as values it declares none of."""
    from neurobrix.core.paths import cache_dir
    from neurobrix.nbx.fixed_point import refuse_unstamped
    path = cache_dir() / model / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{model}: no container at {path.parent} - a request is derived from the "
                                f"container the run will read")
    topology = path.parent / "topology.json"
    refuse_unstamped(path.parent, json.loads(topology.read_text()) if topology.exists() else {})
    return json.loads(path.read_text())


#: contract 2.8 (amendment 16) manifest.json `validation`: what a validation run of the model is derived from
VALIDATION_KEYS = ("tiling_probe", "envelope", "confirmation", "gate")


def validation_value(manifest: dict, key: str, model: str = "the container") -> Optional[dict]:
    """manifest.json `validation.<key>` (contract 2.8, amendment 16: every key optional, each with its `source`), or
    None when the container declares none - said plainly on stderr, never filled in. The block itself is carried
    only by the models whose registry declares one of its keys: no block is no key declared, not a refusal."""
    block = manifest.get("validation")
    if block is None:
        block = {}
    if not isinstance(block, dict):
        raise ValueError(f"{model}: manifest.json validation is {type(block).__name__} {block!r}, not a mapping "
                         f"(contract 2.8, amendment 16)")
    value = block.get(key)
    if value is None:
        print(f"[{model}] manifest.json validation.{key}: not declared", file=sys.stderr)
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{model}: manifest.json validation.{key} is {type(value).__name__} {value!r}, not a "
                         f"mapping with its source")
    return value


def model_confirmation(family: str, manifest: dict, model: str = "the container") -> dict:
    """The confirmation values of ONE model: the family's section, with the container's own values
    (manifest.json validation.confirmation, `validation_value`) over them - the model carries its value, the
    family's is kept for every key the container does not declare, and for a container that
    declares none. A container key the family's section does not name is refused by name: a request
    value is first named in the family's YAML (a typo here would otherwise reach the run as a flag)."""
    fam = confirmation(family)
    own = validation_value(manifest, "confirmation", model)
    if own is None:
        return fam
    values = {k: v for k, v in own.items() if k != SOURCE}
    unknown = sorted(set(values) - set(fam))
    if unknown:
        raise ValueError(f"{model}: manifest.json validation.confirmation names {unknown}: the {family} family's "
                         f"confirmation section knows {sorted(fam)} (config/families/{family}.yml) - a "
                         f"request value is named there first")
    return {**fam, **values}


def model_gate(family: str, manifest: dict, model: str = "the container") -> dict:
    """The gate values of ONE model: the container's own (manifest.json validation.gate), each a key the
    family's confirmation section names ({} when the container states none). A key the family does not name is
    refused by name; half a size is refused by `gate_request`."""
    own = validation_value(manifest, "gate", model)
    # the family's gate values (config/families/<family>.yml `gate:`), the container's own over them: a video cell
    # ran its judging request (40-50 steps, hours a cell) where the gate proves rc 0, zero miss and the agreement
    # (Hocine Benkelaya 2026-10-21 02:47: a gate run lasts at most ten minutes, quality is judged once per model)
    from neurobrix.core.config import get_family_config
    values = {k: v for k, v in (get_family_config(family).get("gate") or {}).items() if v is not None}
    values.update({k: v for k, v in (own or {}).items() if k != SOURCE})
    if not values:
        return {}
    fam = confirmation(family)
    unknown = sorted(set(values) - (set(fam) - {"size_fraction"}))
    if unknown:
        raise ValueError(f"the container's _global.gate names {unknown}: a gate value is one of the {family} "
                         f"family's request values {sorted(set(fam) - {'size_fraction'})} (config/families/"
                         f"{family}.yml)")
    return values


def gate_request(model: str, family: Optional[str] = None) -> list:
    """The request a gate cell runs: the derived (judging) request with the model's gate values over it - the
    model's floor (rule 2 of the validation regime). The derived request when the container states none."""
    family = family or Z.family_of(model)
    req = derived_request(model, family)
    values = model_gate(family, container_manifest(model), model)
    if not values:
        return req
    req = _with_flags(req, {k: v for k, v in values.items() if k not in ("height", "width") and v is not None})
    size = (values.get("height"), values.get("width"))
    if any(v is not None for v in size):
        if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size):
            raise ValueError(f"{model}: the container's gate states height {size[0]!r} and width {size[1]!r} - a "
                             "gate size names both, as positive integers")
        req = _with_flags(req, {"height": size[0], "width": size[1]})
    return req


def off_build_size(model: str, family: str) -> Optional[Tuple[int, int]]:
    """(height, width) for an image or video request: the container's own size scaled by the
    family's `confirmation.size_fraction`, then the height at three quarters, both on the family's
    lattice - a smaller, NON-SQUARE request away from the build, the one class that catches a
    swapped or frozen spatial axis, at the cost of a confirmation. Never the built size itself.
    None for the families whose judged request is already away from the build, or when the
    container states no size (said in the row)."""
    if family not in LATTICE:
        return None
    if confirmation(family).get("size_fraction") is None:
        raise ValueError(f"family {family!r} has a lattice but its YAML names no confirmation.size_fraction")
    from neurobrix.core.paths import cache_dir
    from neurobrix.core.runtime.loader import NBXRuntimeLoader
    from neurobrix.core.runtime.resolution.container_size import container_output_size
    pkg = NBXRuntimeLoader().load(str(cache_dir() / model))
    frac = model_confirmation(family, pkg.manifest, model)["size_fraction"]
    size = container_output_size(pkg.manifest, pkg.defaults,
                                 pkg.topology.get("components", {}) or {}, pkg.components)
    if size is None:
        # The container states no size: no request is derived from it (no family file holds one, red line 23).
        return None
    h, w = (int(v) for v in size)
    step = LATTICE[family]
    h2 = max(step, (int(h * float(frac)) * 3 // 4) // step * step)
    w2 = max(step, int(w * float(frac)) // step * step)
    if (h2, w2) == (h, w):
        h2 = max(step, h - step)
    return inside_envelope((h2, w2), pkg.manifest, model)


def inside_envelope(size: Tuple[int, int], manifest: dict, model: str = "the container") -> Tuple[int, int]:
    """`size` when it is inside the model's documented envelope, else the envelope's minimum.

    The container carries the envelope (manifest.json validation.envelope, written by the
    build from the registry with its citation): `min`, the smallest size the vendor states the
    model supports, or None when it states none (the supervisor, 2026-09-29 15:20, reading (b)).
    A half size under that minimum judged nothing (CogVideoX at 160x352: flat orange; Wan2.2-I2V
    at 32x32: colour fields), so the confirmation moves up to it; inside, the half size is kept -
    its keys and its judged results with it. Compared by pixel count, whatever the orientation.
    A container without the value keeps the half size."""
    env = validation_value(manifest, "envelope", model) or {}
    lo = env.get("min")
    if lo and size[0] * size[1] < int(lo["height"]) * int(lo["width"]):
        return (int(lo["height"]), int(lo["width"]))
    return size


def _with_flags(req: list, flags: dict) -> list:
    """`req` with each `--<flag> <value>` set to the given value (replaced when present, added when not)."""
    req = list(req)
    for k, v in flags.items():
        flag = "--" + k.replace("_", "-")
        if flag in req:
            req[req.index(flag) + 1] = str(v)
        else:
            req += [flag, str(v)]
    return req


def derived_request(model: str, family: Optional[str] = None) -> list:
    """The request a model is run at - the matrix's confirmation cell and the census that must cover
    it: the family's own judged request with the model's confirmation values (the family's
    `confirmation:` section, the container's own over it - `model_confirmation`), at the
    confirmation size (no size flag for a family that has none)."""
    family = family or Z.family_of(model)
    values = model_confirmation(family, container_manifest(model), model)
    # a null value is a key the family names and no one states: never a flag
    req = _with_flags(Z.request_args(model, family, []),
                      {k: v for k, v in values.items() if k not in ("size_fraction", "height", "width") and v is not None})
    own = (values.get("height"), values.get("width"))
    if any(v is not None for v in own):
        # THE MODEL'S OWN JUDGING SIZE (registry, with its source): the vendor renders only there -
        # mochi-1-preview at 480x848 (2026-10-13) - so it replaces the off-build size; its frame
        # count (or step count) is what keeps the request away from the build. Half a size is refused.
        if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in own):
            raise ValueError(f"{model}: the container's confirmation states height {own[0]!r} and width {own[1]!r} - "
                             "a judging size names both, as positive integers")
        return req + ["--height", str(own[0]), "--width", str(own[1])]
    size = off_build_size(model, family)
    if size is not None:
        req = req + ["--height", str(size[0]), "--width", str(size[1])]
    return req


def requested_size(request: list) -> Optional[Tuple[Optional[int], Optional[int]]]:
    """(height, width) a request asks for - the LAST occurrence of each flag, as argparse reads
    it; a flag the request does not carry is None; None when it carries neither."""
    got = {}
    for i, a in enumerate(request):
        if a in SIZE_FLAGS:
            if i + 1 >= len(request):
                raise ValueError(f"request ends on {a} with no value: {request}")
            got[a] = int(request[i + 1])
    if not got:
        return None
    return got.get("--height"), got.get("--width")


def size_text(size) -> str:
    """A size for a message: `704x1088`, `none` when the request names no size."""
    if size is None:
        return "none"
    return "x".join("?" if v is None else str(v) for v in size)


def main() -> int:
    ap = argparse.ArgumentParser(description="Write the request table derived from the containers as they are now.")
    ap.add_argument("--models", required=True, help="comma-separated container names")
    ap.add_argument("--out", required=True, help='requests.json: {"<model>": [[flags...]]}')
    a = ap.parse_args()
    table = {m: [derived_request(m)] for m in (x.strip() for x in a.models.split(",")) if m}
    Path(a.out).write_text(json.dumps(table, indent=1))
    for m, (req,) in table.items():
        print(f"[container_request] {m}: {size_text(requested_size(req))}  {' '.join(req)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
