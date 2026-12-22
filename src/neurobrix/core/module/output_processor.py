"""The image and video output brick: the decoded array, from the model's range to the file's integers, by the
container's facts (contract 2.7, `runtime/defaults.json`): `output_range` and `output_processing` (clamp before the
normalisation and its range, the normalisation, the gamma, the rounding to integers). Every value is the model's,
read by the container contract and refused by name when absent (red line 23); the engine holds none of its own.

Pure numpy, one copy for both engines (owner rule 08/12: a brick on host arrays)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

if TYPE_CHECKING:
    from neurobrix.core.runtime.loader import RuntimePackage

#: contract 2.7 `output_processing.rounding` (amendment 12): how the creator turns [0, 1] into integers
ROUNDINGS = ("nearest_even", "half_up", "floor")


def _pair(member: Mapping[str, Any], key: str, where: str) -> Tuple[float, float]:
    v = read_fact(member, key, where=where, kind=list)
    if len(v) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) or v[0] >= v[1]:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' = {v!r} is not [min, max] with min < max.")
    return float(v[0]), float(v[1])


@dataclass(frozen=True)
class OutputProcessor:
    """The container's output facts and the steps they name."""
    output_range: Tuple[float, float]
    clamp_before_normalize: bool
    clamp_range: Tuple[float, float]
    normalize: bool
    gamma_correction: float
    rounding: str

    @classmethod
    def from_defaults(cls, defaults: Mapping[str, Any], where: str) -> "OutputProcessor":
        """The facts of one container's `runtime/defaults.json` (`where` names it in a refusal)."""
        proc = read_fact(defaults, "output_processing", where=where, kind=dict)
        pwhere = f"{where} output_processing"
        gamma = read_fact(proc, "gamma_correction", where=pwhere, kind=float)
        if gamma <= 0:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {pwhere} 'gamma_correction' = {gamma!r} is not > 0.")
        return cls(output_range=_pair(defaults, "output_range", where),
                   clamp_before_normalize=read_fact(proc, "clamp_before_normalize", where=pwhere, kind=bool),
                   clamp_range=_pair(proc, "clamp_range", pwhere),
                   normalize=read_fact(proc, "normalize", where=pwhere, kind=bool),
                   gamma_correction=float(gamma),
                   rounding=read_fact(proc, "rounding", where=pwhere, kind=str, allowed=ROUNDINGS))

    @classmethod
    def from_package(cls, pkg: "RuntimePackage") -> "OutputProcessor":
        name = (getattr(pkg, "manifest", None) or {}).get("model_name") or "?"
        return cls.from_defaults(pkg.defaults or {}, f"{name} runtime/defaults.json")

    def process_array(self, arr) -> np.ndarray:
        """The decoded array to [0, 1], in float32: the clamp the creator runs before the normalisation, the
        normalisation from `output_range`, the gamma, then the [0, 1] bound every creator's conversion takes."""
        arr = np.asarray(arr, dtype=np.float32)
        if self.clamp_before_normalize:
            arr = np.clip(arr, np.float32(self.clamp_range[0]), np.float32(self.clamp_range[1]))
        if self.normalize:
            lo, hi = self.output_range
            arr = (arr - np.float32(lo)) / np.float32(hi - lo)
        if self.gamma_correction != 1.0:
            arr = np.power(np.clip(arr, 0, None), np.float32(1.0 / self.gamma_correction))
        return np.clip(arr, 0, 1)

    def to_integers(self, arr01: np.ndarray, bits: int) -> np.ndarray:
        """[0, 1] floats to unsigned integers of `bits` (8 or 16) by the creator's rounding: `nearest_even` is numpy's
        and torch's round (halves to even), `half_up` adds 0.5 and truncates (torchvision `save_image`), `floor`
        truncates."""
        if bits not in (8, 16):
            raise RuntimeError(f"ZERO FALLBACK: an image is written with 8 or 16 bits, not {bits}.")
        top = np.float32(255 if bits == 8 else 65535)
        scaled = np.asarray(arr01, dtype=np.float32) * top
        if self.rounding == "nearest_even":
            scaled = np.rint(scaled)
        elif self.rounding == "half_up":
            scaled = np.floor(scaled + np.float32(0.5))
        else:
            scaled = np.floor(scaled)
        return np.clip(scaled, 0, top).astype(np.uint8 if bits == 8 else np.uint16)
