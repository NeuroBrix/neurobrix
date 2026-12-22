"""A dtype name the byte table does not carry is refused, never given a width.

A miss used to weigh 4 bytes, so a short name (`bf16`, `fp16`) doubled the memory of whatever it named, and a complex
tensor weighed half of what it holds. The one table (`nbxtensor.dtype.itemsize`) refuses the name, and every dtype the
containers state, component by component and tensor by tensor, is in it."""
from __future__ import annotations

import pytest

from nbxtensor.dtype.itemsize import itemsize_table
from neurobrix.core.paths import cache_dir

BYTES_MAP = itemsize_table()   # the one table (dtypes.yml), read through the PyTorch reader
from nbxtensor.dtype.itemsize import itemsize


# ─────────────────────────── the defect, as it was ───────────────────────────

@pytest.mark.parametrize("name", ["bf16", "fp16", "fp32", "half", "", "float4"])
def test_a_name_the_map_does_not_carry_is_REFUSED(name):
    with pytest.raises(ValueError, match="unknown"):
        itemsize(name)


# ─────────────────────────── what must keep working ───────────────────────────

@pytest.mark.parametrize("name", sorted(BYTES_MAP))
def test_every_name_the_map_carries_still_resolves(name):
    assert itemsize(name) == BYTES_MAP[name]


def test_a_torch_spelling_resolves_to_its_name():
    """The one table reads a dtype as the code passes it: "torch.float16" IS float16 (the
    old private map refused it; the readers strip the torch spelling, never guess a width)."""
    assert itemsize("torch.float16") == 2


def test_every_dtype_in_this_cache_resolves():
    """The claim the refusal rests on, as an assertion rather than a sentence."""
    import glob, json, os
    cache = str(cache_dir())  # the CONFIGURED cache (NEUROBRIX_CACHE / config), never the literal home path
    if not glob.glob(os.path.join(cache, "*", "manifest.json")):
        pytest.skip(f"no container in the configured cache {cache}")
    seen = set()
    for model in os.listdir(cache):
        mp = os.path.join(cache, model, "manifest.json")
        if not os.path.exists(mp):
            continue
        try:
            man = json.load(open(mp))
        except Exception:
            continue
        if man.get("dtype"):
            seen.add(str(man["dtype"]))
        for _c, ci in (man.get("components") or {}).items():
            if isinstance(ci, dict) and ci.get("dtype"):
                seen.add(str(ci["dtype"]))
    assert seen, "the census read no dtype at all - it proves nothing"
    unknown = sorted(s for s in seen if s not in BYTES_MAP)
    assert not unknown, f"these would now refuse instead of halving: {unknown}"


def test_an_absent_dtype_is_refused_like_a_name_the_table_does_not_carry():
    with pytest.raises((ValueError, TypeError, KeyError)):
        itemsize(None)


def test_a_component_is_never_profiled_without_the_width_it_computes_in():
    from neurobrix.pytorch.prism.profiler import ActivationProfiler as P
    from neurobrix.triton.prism.profiler import ActivationProfiler as T
    from tests.unit.prism.test_profile_says_which_request_it_is_about import _graph
    for profiler in (P, T):
        with pytest.raises(TypeError, match="dtype_bytes"):
            profiler(_graph(3, 1)).estimate_peak_memory()


# ─────────── the granularity that let complex64 through ───────────
# The first safety census for the refusal above asked `get_dominant_dtype()` - a
# COMPONENT's dtype - across 188 components, and every one resolved. The PROFILER asks
# `get_dtype_bytes_per_element` per TENSOR, and Kokoro-82M's iSTFT vocoder carries complex
# spectra. So the refusal, which was right, made the model unplannable:
#
#     activation profiling failed for component 'decoder'
#     (ValueError: unknown dtype dtype 'complex64')
#
# The map was incomplete and the old silent `.get(dtype, 4)` had been hiding it by sizing a
# complex64 tensor at 4 bytes rather than 8 - HALF. Checking the wrong granularity is the
# defect; this cell checks the right one.

def test_every_TENSOR_dtype_in_this_cache_resolves():
    """Per-tensor, not per-component. Counted 2026-09-22 across every cached graph:
    complex128 338 tensors, complex64 10, and nothing else missing."""
    import glob, json, os, collections
    cache = str(cache_dir())  # the CONFIGURED cache (NEUROBRIX_CACHE / config), never the literal home path
    if not glob.glob(os.path.join(cache, "*", "manifest.json")):
        pytest.skip(f"no container in the configured cache {cache}")
    if not os.path.isdir(cache):
        pytest.skip("no cache on this machine")
    seen = collections.Counter()
    for g in glob.glob(os.path.join(cache, "*", "components", "*", "graph.json")):
        try:
            d = json.load(open(g))
        except Exception:
            continue
        for t in (d.get("tensors") or {}).values():
            if t.get("dtype"):
                seen[str(t["dtype"])] += 1
    assert seen, "no tensor dtype was read - this cell would pass on an empty cache"
    unknown = sorted(k for k in seen if k not in BYTES_MAP)
    assert not unknown, (
        f"these tensor dtypes appear in cached graphs and the byte map does not carry them, "
        f"so any plan that touches them REFUSES: {unknown}")


@pytest.mark.parametrize("name,width", [("complex64", 8), ("complex128", 16)])
def test_the_complex_widths_are_the_real_ones(name, width):
    """complex64 is two fp32, complex128 two fp64. Pinned because the old default sized
    both at 4 bytes, which under-counts a complex128 activation by four times."""
    assert itemsize(name) == width
