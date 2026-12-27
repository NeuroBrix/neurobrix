"""A census shadow walks a request loop by the KEY CLASSES it produces, never iteration by
iteration (the owner, 2026-09-21 23:31): a decode of 2 048 tokens costs 2 048 shadow steps
where the bucketed key changes only at the ladder's tops. `census.pace(length)` answers how
many positions a loop may skip to land on the current bucket's top; outside the shadow it
answers 0 so no served path moves.

Measured on chatterbox (16 GB profile, 2 048 speech tokens): 541.7 s unpaced, 37.9 s paced,
the decode's keys identical; what differed was the vocoder's value-filtered length, a class
the shadow enumerates on its own.

The probe runs behind the census door in a subprocess, bound to the Volta profile the way the
census tool binds it. The skip ends at the nearest top of every ladder a length may enter, and since the ladders of
the batched product and of a convolution's output width set the multiples of 16 apart (their optimum changes there), the
nearest top is never past the length before the next multiple of 16. Shapes: 9, below 16, is exact as a width (0: every
width from 11 to 16 was once never met); the position after 64 is 65, and 68 the top of its conv_patches 1/16th-octave class (3 to skip); from 65,
66 to 68 (2); the position after 255 is 256, a multiple, its own class (0); after 256 and after 1 024, 15 lengths of
one class (14) - a pace blind to the split would skip 31 and 127 there and never meet the multiples.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[3]

PROBE = textwrap.dedent("""
    import json
    from neurobrix.kernels import census as census_state
    from neurobrix.triton import census
    census.install(hardware="v100-16g")      # a committed V100 profile (Tesla V100-SXM2-16GB, 7.0), as the run names it
    paced = {n: census.pace(n) for n in (9, 64, 65, 255, 256, 1024)}
    census_state._ACTIVE["census"] = False
    live = {n: census.pace(n) for n in (64, 1024)}
    from neurobrix.triton import kv_cache as kvc
    # the interceptor asks its cache to skip (the cache protocol, triton/kv_cache.py): the paged cache's length moves
    from nbxtensor.memory.paged_kv import PagedKVCache
    from nbxtensor import DType
    w = kvc.TritonAttentionInterceptor.__new__(kvc.TritonAttentionInterceptor)
    cache = PagedKVCache(2, 2, 8, 8, 1024, DType.float16, page_tokens=16, async_release=False)
    cache.length = 5
    w.cache = cache
    w.skip_positions(12)
    print(json.dumps({"paced": paced, "live": live, "kv": [cache.get_cache_len(), w.get_cache_len()]}))
""")


def _probe() -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "NBX_CENSUS": "1", "NBX_CENSUS_DEVICES": "1",
           "PYTHONPATH": os.pathsep.join([str(REPO / "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p])}
    out = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.cardless
def test_the_pace_lands_the_next_position_on_its_buckets_top_and_nothing_moves_live():
    got = _probe()
    assert got["paced"] == {"9": 0, "64": 3, "65": 2, "255": 0, "256": 14, "1024": 14}, got
    assert got["live"] == {"64": 0, "1024": 0}, got
    assert got["kv"] == [17, 17], got
