"""A portable kernel may not call one vendor's device library.

`tl.extra.CUDA.libdevice.*` is NVIDIA's device library. Any other backend fails
to lower it AT COMPILE TIME, so a kernel that calls it runs on exactly one
vendor's hardware however portable the rest of it is. It would fail on AMD for
the same reason it fails on Apple.

Measured on triton-ext, 2026-09-17, with bare kernels containing no engine code
(`repro_pow_libdevice_cuda_namespace.py`):

    tl.extra.cuda.libdevice.pow   FAILED   PassManager::run failed
    portable exp/log/sign         COMPILED max rel err 2.522e-07

Kokoro-82M walked into this four times in a row — aten.pow, aten.round,
aten.angle, each a different intrinsic — and could not run at all until every
one was replaced. Triton 3.8.0 exposes no portable `pow`, `round`, `rint`,
`nearbyint` or `atan2`, so the semantics are built in our kernels and checked
against numpy.

The vendored reference tree is exempt: `triton_kernels_ref/**/nvidia/**` is
third-party code in an explicitly NVIDIA-named directory, and is not what the
engine dispatches on a Metal device.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

#: the kernel files: the engine's still to move and the tensor library's (nbxtensor/ops, M1)
import nbxtensor as _nt
OPS_DIRS = (pathlib.Path(_nt.__file__).resolve().parent / "_impl" / "ops",
            pathlib.Path(importlib.util.find_spec("nbxtensor").origin).parent / "_impl" / "_impl" / "ops")


def _ops_files(pattern="*.py"):
    return sorted((p for d in OPS_DIRS for p in d.glob(pattern)), key=lambda p: p.name)


def _op_file(name):
    found = [d / name for d in OPS_DIRS if (d / name).exists()]
    assert len(found) == 1, (name, found)
    return found[0]


def test_no_ops_kernel_calls_the_cuda_device_library():
    offenders = []
    for f in _ops_files("**/*.py"):
        text = f.read_text()
        for n, line in enumerate(text.splitlines(), 1):
            if "tl.extra.cuda.libdevice." in line and not line.lstrip().startswith("#"):
                offenders.append(f"{f}:{n}: {line.strip()[:90]}")
    assert not offenders, (
        "these kernels call NVIDIA's device library and cannot compile on any "
        "other backend:\n  " + "\n  ".join(offenders))


@pytest.mark.parametrize("name", ["pow", "floor", "atan2", "vector_norm"])
def test_the_replaced_kernels_still_exist(name):
    """Guard against a 'fix' that deletes the op rather than porting it."""
    assert _op_file(f"{name}.py").exists()
